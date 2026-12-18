"""Groq Whisper を使った文字起こし (single / multitrack 両モード)。"""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    Groq,
    InternalServerError,
    RateLimitError,
)

from .audio import (
    Track,
    extract_tracks,
    map_segment_times,
    prepare_track_chunks,
)
from .config import (
    MAX_RATE_LIMIT_WAIT_SECONDS,
    WHISPER_FALLBACK_MODEL,
    WHISPER_MODEL,
)
from .util import log

# RPM など短い 429 待機ならフォールバックモデルへ切り替えずそのまま待つ
_SHORT_WAIT_THRESHOLD = 15.0
_MAX_TRANSIENT_RETRIES = 3
_MAX_RATE_LIMIT_WAITS = 5

_TRY_AGAIN_RE = re.compile(
    r"try again in\s+"
    r"(?:(?P<h>\d+)h)?"
    r"(?:(?P<m>\d+)m(?!s))?"
    r"(?:(?P<s>\d+(?:\.\d+)?)s)?"
    r"(?:(?P<ms>\d+(?:\.\d+)?)ms)?",
    re.IGNORECASE,
)


@dataclass
class Segment:
    start: float  # 録音開始からの絶対秒
    end: float
    speaker: str
    text: str


def _attr(obj, key, default=None):
    """SDK レスポンスが dict でも Pydantic モデルでもアクセスできるよう吸収。"""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def parse_retry_after_seconds(err: RateLimitError, default: float = 60.0) -> float:
    """RateLimitError のヘッダまたはエラー本文から待機秒数を読み取る。"""
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        raw_ms = headers.get("retry-after-ms")
        if raw_ms is not None:
            try:
                val = float(raw_ms) / 1000.0
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass
        raw_sec = headers.get("retry-after")
        if raw_sec is not None:
            try:
                val = float(raw_sec)
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass

    m = _TRY_AGAIN_RE.search(str(err))
    if m and any(m.group(k) for k in ("h", "m", "s", "ms")):
        total = 0.0
        if m.group("h"):
            total += float(m.group("h")) * 3600.0
        if m.group("m"):
            total += float(m.group("m")) * 60.0
        if m.group("s"):
            total += float(m.group("s"))
        if m.group("ms"):
            total += float(m.group("ms")) / 1000.0
        if total > 0:
            return total

    return default


def _format_wait(seconds: float) -> str:
    sec = max(1, round(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}時間{m}分{s}秒"
    if m:
        return f"{m}分{s}秒"
    return f"{s}秒"


class _WhisperCaller:
    """モデル別のレート制限クールダウンを保持し、429 時のフォールバックと待機リトライを制御する。"""

    def __init__(
        self,
        groq: Groq,
        *,
        models: list[str] | None = None,
        max_wait_seconds: float | None = None,
        sleep_fn=time.sleep,
        clock_fn=time.monotonic,
    ) -> None:
        self._client = (
            groq.with_options(max_retries=0)
            if hasattr(groq, "with_options")
            else groq
        )
        if models is None:
            candidates = [WHISPER_MODEL]
            if WHISPER_FALLBACK_MODEL and WHISPER_FALLBACK_MODEL != WHISPER_MODEL:
                candidates.append(WHISPER_FALLBACK_MODEL)
            self._models = candidates
        else:
            self._models = list(models)
        self._max_wait = (
            float(MAX_RATE_LIMIT_WAIT_SECONDS)
            if max_wait_seconds is None
            else float(max_wait_seconds)
        )
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._cooldown_until: dict[str, float] = {}

    def _pick_model(self) -> tuple[str, float]:
        """今すぐ使える優先モデルを返す。全モデルがクールダウン中なら最短復帰モデルと待機秒を返す。"""
        now = self._clock()
        for model in self._models:
            if self._cooldown_until.get(model, 0.0) <= now:
                return model, 0.0
        model = min(self._models, key=lambda m: self._cooldown_until.get(m, 0.0))
        wait = max(0.0, self._cooldown_until[model] - now)
        return model, wait

    def create(self, params: dict):
        transient_errors = 0
        rate_limit_waits = 0
        last_rate_limit_err: RateLimitError | None = None

        while True:
            model, wait = self._pick_model()
            if wait > 0:
                if wait > self._max_wait or rate_limit_waits >= _MAX_RATE_LIMIT_WAITS:
                    detail = f": {last_rate_limit_err}" if last_rate_limit_err else ""
                    sys.exit(
                        f"Groq Whisper のレート制限を超過しました"
                        f" (待機目安: {_format_wait(wait)}){detail}"
                    )
                rate_limit_waits += 1
                log(
                    f"      ⏳ レート制限のため {_format_wait(wait)} 待機して"
                    f" {model} で再試行します..."
                )
                self._sleep(wait)

            req_params = {**params, "model": model}
            try:
                return self._client.audio.transcriptions.create(**req_params)
            except RateLimitError as err:
                last_rate_limit_err = err
                retry_after = parse_retry_after_seconds(err)
                # 短い待機 (RPM など) はモデルを変えずに待って再試行
                if retry_after <= _SHORT_WAIT_THRESHOLD:
                    if rate_limit_waits >= _MAX_RATE_LIMIT_WAITS:
                        sys.exit(f"Groq Whisper のレート制限が解消されませんでした: {err}")
                    rate_limit_waits += 1
                    log(
                        f"      ⏳ {model} がレート制限のため {_format_wait(retry_after)} 待機します..."
                    )
                    self._sleep(retry_after)
                    continue

                self._cooldown_until[model] = self._clock() + retry_after + 1.0
                next_model, next_wait = self._pick_model()
                if next_model != model and next_wait == 0.0:
                    log(
                        f"      ↪ {model} がレート制限 (待機目安: {_format_wait(retry_after)})"
                        f" のため {next_model} に切り替えます"
                    )
                continue
            except APIStatusError as err:
                if err.status_code == 413:
                    sys.exit(
                        "Groq Whisper の 1 リクエスト上限 (413) を超過しました。"
                        "SHIORI_MAX_CHUNK_SECONDS を小さくして再試行してください: "
                        f"{err}"
                    )
                if isinstance(err, InternalServerError) or err.status_code >= 500:
                    transient_errors += 1
                    if transient_errors <= _MAX_TRANSIENT_RETRIES:
                        backoff = float(2**transient_errors)
                        log(
                            f"      ⏳ Groq API エラー ({err.status_code}) のため"
                            f" {backoff:.0f}秒後に再試行します..."
                        )
                        self._sleep(backoff)
                        continue
                raise
            except (APIConnectionError, APITimeoutError) as err:
                transient_errors += 1
                if transient_errors <= _MAX_TRANSIENT_RETRIES:
                    backoff = float(2**transient_errors)
                    log(
                        f"      ⏳ Groq API 接続エラー ({type(err).__name__}) のため"
                        f" {backoff:.0f}秒後に再試行します..."
                    )
                    self._sleep(backoff)
                    continue
                raise


def transcribe(
    audio: Path,
    groq: Groq,
    language: str | None,
    prompt: str | None,
    *,
    _caller: _WhisperCaller | None = None,
) -> str:
    caller = _caller or _WhisperCaller(groq)
    with open(audio, "rb") as f:
        data = f.read()
    params: dict = {
        "file": (audio.name, data, "audio/flac"),
        "response_format": "text",
        "temperature": 0,
    }
    if language:
        params["language"] = language
    if prompt:
        params["prompt"] = prompt
    result = caller.create(params)
    if isinstance(result, str):
        return result.strip()
    return getattr(result, "text", str(result)).strip()


def transcribe_all(chunks: list[Path], groq: Groq, language: str | None) -> str:
    caller = _WhisperCaller(groq)
    transcripts: list[str] = []
    prev_tail: str | None = None
    for i, chunk in enumerate(chunks, 1):
        log(f"  - チャンク {i}/{len(chunks)} を Whisper に送信中...")
        text = transcribe(chunk, groq, language, prompt=prev_tail, _caller=caller)
        transcripts.append(text)
        # 文脈ヒント用に直近の末尾を次チャンクへ渡す (最大 200 文字)
        prev_tail = text[-200:] if text else None
    return "\n".join(transcripts).strip()


def transcribe_track_verbose(
    track: Track,
    groq: Groq,
    language: str | None,
    workdir: Path,
    no_speech_threshold: float = 0.6,
    *,
    _caller: _WhisperCaller | None = None,
) -> list[Segment]:
    """トラックの無音区間を除去してチャンク化し、verbose_json のセグメントを元時刻へ復元する。"""
    caller = _caller or _WhisperCaller(groq)
    chunks, orig_dur, packed_dur = prepare_track_chunks(track.source_path, workdir)
    if not chunks:
        log(f"    無音トラックのためスキップ ({orig_dur:.0f}s)")
        return []

    log(f"    無音カット: {orig_dur:.0f}s → {packed_dur:.0f}s ({len(chunks)} チャンク)")

    segments: list[Segment] = []
    for i, chunk in enumerate(chunks, 1):
        log(
            f"    - {track.speaker}: チャンク {i}/{len(chunks)} を Whisper に送信中"
            f" ({chunk.path.stat().st_size/1e6:.1f}MB, {chunk.duration:.0f}s)"
        )
        with open(chunk.path, "rb") as f:
            data = f.read()
        params: dict = {
            "file": (chunk.path.name, data, "audio/flac"),
            "response_format": "verbose_json",
            "temperature": 0,
        }
        if language:
            params["language"] = language
        result = caller.create(params)

        sub_segments = _attr(result, "segments") or []
        kept = 0
        for seg in sub_segments:
            text = (_attr(seg, "text") or "").strip()
            if not text:
                continue
            # マルチトラックは「自分が喋っていない時間」が長いので
            # no_speech_prob が高いセグメントは捨てる (幻聴対策)
            no_speech = _attr(seg, "no_speech_prob")
            if no_speech is not None and float(no_speech) > no_speech_threshold:
                continue
            mapped = map_segment_times(
                float(_attr(seg, "start", 0.0)),
                float(_attr(seg, "end", 0.0)),
                chunk.spans,
            )
            if mapped is None:
                continue
            orig_start, orig_end = mapped
            segments.append(Segment(
                start=orig_start,
                end=orig_end,
                speaker=track.speaker,
                text=text,
            ))
            kept += 1
        log(f"      → セグメント {kept}/{len(sub_segments)} 採用")
    return segments


def _format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _format_transcript(segments: list[Segment]) -> str:
    segments.sort(key=lambda x: x.start)
    return "\n".join(
        f"[{_format_timestamp(seg.start)}] {seg.speaker}: {seg.text}"
        for seg in segments
    )


def run_multitrack(zip_path: Path, groq: Groq, language: str | None, workdir: Path) -> str:
    """マルチトラック ZIP を話者付き文字起こし文字列に変換する。

    各トラックの無音区間をカットして秒数上限 (既定 600s) 以内のチャンクに詰め、
    Whisper の verbose_json で文字起こしした後に元録音の絶対秒へ復元して時系列マージする。
    """
    tracks = extract_tracks(zip_path, workdir)
    caller = _WhisperCaller(groq)
    all_segments: list[Segment] = []
    for t in tracks:
        log(f"  - トラック {t.index} ({t.speaker}) を処理中")
        segs = transcribe_track_verbose(t, groq, language, workdir, _caller=caller)
        log(f"    トラック合計 {len(segs)} セグメント")
        all_segments.extend(segs)
    if not all_segments:
        sys.exit("どのトラックからも発話を検出できませんでした")
    return _format_transcript(all_segments)
