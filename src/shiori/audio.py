"""ffmpeg / ffprobe を使った音声操作と、Craig マルチトラック ZIP の解析。"""

from __future__ import annotations

import contextlib
import math
import re
import subprocess
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .config import (
    MAX_CHUNK_BYTES,
    MAX_CHUNK_SECONDS,
    PACKED_GAP_SECONDS,
    SILENCE_MIN_DURATION,
    SILENCE_NOISE_DB,
    SPEECH_PAD_SECONDS,
    TRACK_NAME_RE,
)
from .util import log

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2  # 16-bit signed little-endian mono PCM
_COPY_BLOCK_BYTES = 1024 * 1024

_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")


@dataclass
class Track:
    index: int
    speaker: str
    source_path: Path  # ZIP から展開した元ファイル
    audio_path: Path | None = None  # to_whisper_friendly 後のパス


@dataclass(frozen=True)
class TimeSpan:
    """無音カット後に詰めたチャンク内時刻と、元録音の絶対時刻の対応区間。"""

    packed_start: float
    packed_end: float
    orig_start: float
    orig_end: float

    @property
    def duration(self) -> float:
        return self.orig_end - self.orig_start


@dataclass(frozen=True)
class PackedChunk:
    """Whisper 送信用の 1 チャンクと、そのタイムスタンプ復元マップ。"""

    path: Path
    duration: float
    spans: tuple[TimeSpan, ...]


def to_whisper_friendly(src: Path, workdir: Path) -> Path:
    """16kHz / モノラル / FLAC に変換し、サイズと帯域を抑える。

    Groq Whisper API が推奨する 16kHz モノラル FLAC を使う。
    FFmpeg 9.1 のネイティブ AAC エンコーダは 16kHz モノラル音声で
    無限ループする不具合があるため、ロスレスかつ高速な FLAC を採用する。
    """
    out = workdir / f"{src.stem}.whisper.flac"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src),
            "-vn",
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-c:a", "flac",
            str(out),
        ],
        check=True,
    )
    return out


def audio_duration_seconds(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]).decode().strip()
    return float(out)


def _extract_flac_chunk(
    audio: Path, start: float, length: float, out: Path
) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(start), "-t", str(length),
            "-i", str(audio),
            "-c:a", "flac",
            str(out),
        ],
        check=True,
    )


def _split_range(
    audio: Path,
    start: float,
    length: float,
    workdir: Path,
    tag: str,
) -> list[tuple[Path, float]]:
    """指定区間を FLAC で切り出し、発話の偏りで上限を超えた場合は二分して再分割する。"""
    chunk = workdir / f"{audio.stem}_{tag}.flac"
    _extract_flac_chunk(audio, start, length, chunk)
    if chunk.stat().st_size <= MAX_CHUNK_BYTES or length <= 60:
        return [(chunk, start)]
    chunk.unlink(missing_ok=True)
    half = length / 2
    return (
        _split_range(audio, start, half, workdir, f"{tag}a")
        + _split_range(audio, start + half, length - half, workdir, f"{tag}b")
    )


def split_if_large(
    path: Path,
    workdir: Path,
    *,
    max_chunk_seconds: float = MAX_CHUNK_SECONDS,
) -> list[Path]:
    """サイズ上限または秒数上限を超える場合だけ時間ベースで分割する。"""
    return [
        chunk
        for chunk, _ in split_with_offsets(
            path, workdir, max_chunk_seconds=max_chunk_seconds
        )
    ]


def split_with_offsets(
    audio: Path,
    workdir: Path,
    *,
    max_chunk_seconds: float = MAX_CHUNK_SECONDS,
) -> list[tuple[Path, float]]:
    """サイズ上限 (24MB) または秒数上限 (既定 600s) を超える場合に分割し、
    (チャンクパス, 録音開始からの開始秒) を返す。
    """
    size = audio.stat().st_size
    duration = audio_duration_seconds(audio)
    if size <= MAX_CHUNK_BYTES and duration <= max_chunk_seconds:
        return [(audio, 0.0)]

    chunk_seconds = int(max_chunk_seconds)
    if size > MAX_CHUNK_BYTES and duration > 0:
        size_based = max(60, int(duration * MAX_CHUNK_BYTES / size) - 5)
        chunk_seconds = min(chunk_seconds, size_based)
    chunk_seconds = max(60, chunk_seconds)

    n = math.ceil(duration / chunk_seconds)
    log(
        f"    {size/1e6:.1f}MB / {duration:.0f}s あるため {n} 分割"
        f" (約 {chunk_seconds}s/chunk)"
    )
    out: list[tuple[Path, float]] = []
    for i in range(n):
        start = float(i * chunk_seconds)
        length = min(float(chunk_seconds), duration - start)
        if length <= 0:
            continue
        out.extend(_split_range(audio, start, length, workdir, f"part{i:03d}"))
    return out


def parse_silence_intervals(
    stderr: str, duration: float
) -> list[tuple[float, float]]:
    """ffmpeg silencedetect の標準エラー出力から無音区間 [(start, end), ...] を抽出する。"""
    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in stderr.splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            cur_start = max(0.0, float(m_start.group(1)))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end:
            end = min(duration, max(0.0, float(m_end.group(1))))
            start = 0.0 if cur_start is None else cur_start
            if end > start:
                silences.append((start, end))
            cur_start = None
    if cur_start is not None and duration > cur_start:
        silences.append((cur_start, duration))
    silences.sort()
    return silences


def speech_intervals_from_silences(
    silences: Sequence[tuple[float, float]],
    duration: float,
    *,
    pad: float = SPEECH_PAD_SECONDS,
    merge_gap: float = PACKED_GAP_SECONDS,
) -> list[tuple[float, float]]:
    """無音区間の補集合から発話区間を求め、前後マージン付与と近接区間の結合を行う。"""
    if duration <= 0:
        return []

    raw: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in sorted(silences):
        s_start = max(0.0, min(duration, s_start))
        s_end = max(0.0, min(duration, s_end))
        if s_start > cursor:
            raw.append((cursor, s_start))
        cursor = max(cursor, s_end)
    if duration > cursor:
        raw.append((cursor, duration))

    if not raw:
        return []

    merged: list[tuple[float, float]] = []
    for start, end in raw:
        padded_start = max(0.0, start - pad)
        padded_end = min(duration, end + pad)
        if padded_end - padded_start <= 0.01:
            continue
        if merged and padded_start <= merged[-1][1] + merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], padded_end))
        else:
            merged.append((padded_start, padded_end))
    return merged


def pack_speech_intervals(
    intervals: Sequence[tuple[float, float]],
    *,
    max_chunk_seconds: float = MAX_CHUNK_SECONDS,
    gap_seconds: float = PACKED_GAP_SECONDS,
) -> list[list[tuple[float, float]]]:
    """発話区間列を 1 チャンクあたり max_chunk_seconds 以内に収まるグループへまとめる。"""
    pieces: list[tuple[float, float]] = []
    for start, end in intervals:
        cur = start
        while end - cur > max_chunk_seconds:
            pieces.append((cur, cur + max_chunk_seconds))
            cur += max_chunk_seconds
        if end - cur > 0.01:
            pieces.append((cur, end))

    groups: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    current_dur = 0.0
    for start, end in pieces:
        length = end - start
        extra_gap = gap_seconds if current else 0.0
        if current and current_dur + extra_gap + length > max_chunk_seconds:
            groups.append(current)
            current = [(start, end)]
            current_dur = length
        else:
            current.append((start, end))
            current_dur += extra_gap + length
    if current:
        groups.append(current)
    return groups


def map_segment_times(
    start: float, end: float, spans: Sequence[TimeSpan]
) -> tuple[float, float] | None:
    """無音カット済みチャンク内の (start, end) を元録音の絶対秒へ逆変換する。

    挿入した無音ギャップ内だけに閉じた区間 (幻聴など) は None を返す。
    """
    if not spans:
        return None
    end = max(start, end)
    if start == end:
        overlapping = [
            s for s in spans if s.packed_start <= start <= s.packed_end
        ]
    else:
        overlapping = [
            s for s in spans if s.packed_end > start and s.packed_start < end
        ]
    if not overlapping:
        return None

    first = overlapping[0]
    last = overlapping[-1]
    orig_start = first.orig_start + max(
        0.0, min(start - first.packed_start, first.duration)
    )
    orig_end = last.orig_start + max(
        0.0, min(end - last.packed_start, last.duration)
    )
    return orig_start, max(orig_start, orig_end)


def _decode_to_pcm(src: Path, pcm_path: Path) -> int:
    """音声ファイルを 16kHz / モノラル / s16le の生 PCM へ展開し、総サンプル数を返す。"""
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(src),
            "-vn",
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-f", "s16le",
            str(pcm_path),
        ],
        check=True,
    )
    return pcm_path.stat().st_size // BYTES_PER_SAMPLE


def _detect_silences_pcm(pcm_path: Path, duration: float) -> list[tuple[float, float]]:
    """生 PCM に対して ffmpeg silencedetect を実行し、無音区間を返す。"""
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner",
            "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
            "-i", str(pcm_path),
            "-af", f"silencedetect=n={SILENCE_NOISE_DB}:d={SILENCE_MIN_DURATION}",
            "-f", "null", "-",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    return parse_silence_intervals(proc.stderr, duration)


def _encode_packed_chunk(
    pcm_path: Path,
    total_samples: int,
    intervals: Sequence[tuple[float, float]],
    out_path: Path,
    *,
    gap_seconds: float = PACKED_GAP_SECONDS,
) -> PackedChunk:
    """生 PCM から指定の発話区間群だけを切り出して連結し、16kHz モノラル FLAC を出力する。"""
    gap_samples = round(gap_seconds * SAMPLE_RATE)
    gap_bytes = b"\x00" * (gap_samples * BYTES_PER_SAMPLE)

    spans: list[TimeSpan] = []
    packed_samples = 0

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
            "-i", "pipe:0",
            "-c:a", "flac",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    try:
        with open(pcm_path, "rb") as src_f:
            for orig_start, orig_end in intervals:
                s_sample = max(0, min(total_samples, round(orig_start * SAMPLE_RATE)))
                e_sample = max(s_sample, min(total_samples, round(orig_end * SAMPLE_RATE)))
                n_samples = e_sample - s_sample
                if n_samples <= 0:
                    continue
                if spans and gap_samples > 0:
                    proc.stdin.write(gap_bytes)
                    packed_samples += gap_samples

                src_f.seek(s_sample * BYTES_PER_SAMPLE)
                remaining = n_samples * BYTES_PER_SAMPLE
                while remaining > 0:
                    buf = src_f.read(min(_COPY_BLOCK_BYTES, remaining))
                    if not buf:
                        break
                    proc.stdin.write(buf)
                    remaining -= len(buf)

                spans.append(TimeSpan(
                    packed_start=packed_samples / SAMPLE_RATE,
                    packed_end=(packed_samples + n_samples) / SAMPLE_RATE,
                    orig_start=s_sample / SAMPLE_RATE,
                    orig_end=e_sample / SAMPLE_RATE,
                ))
                packed_samples += n_samples
    finally:
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, proc.args)

    return PackedChunk(
        path=out_path,
        duration=packed_samples / SAMPLE_RATE,
        spans=tuple(spans),
    )


def _build_packed_chunks_from_group(
    pcm_path: Path,
    total_samples: int,
    intervals: Sequence[tuple[float, float]],
    workdir: Path,
    stem: str,
    tag: str,
    max_chunk_seconds: float,
) -> list[PackedChunk]:
    """1 グループを FLAC 化し、サイズ上限 (24MB) を超えた場合だけ時間上限を半分にして再分割する。"""
    out_path = workdir / f"{stem}_{tag}.flac"
    chunk = _encode_packed_chunk(pcm_path, total_samples, intervals, out_path)
    if chunk.path.stat().st_size <= MAX_CHUNK_BYTES or max_chunk_seconds <= 60:
        return [chunk]
    out_path.unlink(missing_ok=True)
    smaller_limit = max(60.0, max_chunk_seconds / 2)
    sub_groups = pack_speech_intervals(
        intervals, max_chunk_seconds=smaller_limit, gap_seconds=PACKED_GAP_SECONDS
    )
    if len(sub_groups) <= 1:
        # これ以上分割できない場合はそのまま返す
        return [_encode_packed_chunk(pcm_path, total_samples, intervals, out_path)]
    result: list[PackedChunk] = []
    for idx, sub in enumerate(sub_groups):
        result.extend(
            _build_packed_chunks_from_group(
                pcm_path,
                total_samples,
                sub,
                workdir,
                stem,
                f"{tag}_{idx}",
                smaller_limit,
            )
        )
    return result


def prepare_track_chunks(
    src: Path,
    workdir: Path,
    *,
    max_chunk_seconds: float = MAX_CHUNK_SECONDS,
) -> tuple[list[PackedChunk], float, float]:
    """マルチトラック音声から無音区間を除去し、サイズ・秒数上限内に詰めた FLAC チャンク群を返す。

    戻り値: (チャンク一覧, 元トラック秒数, 無音除去後の合計秒数)
    """
    pcm_path = workdir / f"{src.stem}.pcm"
    try:
        total_samples = _decode_to_pcm(src, pcm_path)
        duration = total_samples / SAMPLE_RATE
        if total_samples == 0:
            return [], 0.0, 0.0

        silences = _detect_silences_pcm(pcm_path, duration)
        speech = speech_intervals_from_silences(silences, duration)
        if not speech:
            return [], duration, 0.0

        groups = pack_speech_intervals(
            speech,
            max_chunk_seconds=max_chunk_seconds,
            gap_seconds=PACKED_GAP_SECONDS,
        )
        chunks: list[PackedChunk] = []
        for i, group in enumerate(groups):
            chunks.extend(
                _build_packed_chunks_from_group(
                    pcm_path,
                    total_samples,
                    group,
                    workdir,
                    src.stem,
                    f"chunk{i:03d}",
                    max_chunk_seconds,
                )
            )
        packed_total = sum(c.duration for c in chunks)
        return chunks, duration, packed_total
    finally:
        pcm_path.unlink(missing_ok=True)


def is_multitrack_source(path: Path) -> bool:
    """ZIP 内に Craig 命名規則のトラックがあればマルチトラック (1 人だけの録音も ZIP で届くため 1 個でも扱う)。"""
    if path.suffix.lower() != ".zip":
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            tracks = [n for n in zf.namelist() if TRACK_NAME_RE.match(Path(n).name)]
        return len(tracks) >= 1
    except zipfile.BadZipFile:
        return False


def extract_tracks(zip_path: Path, workdir: Path) -> list[Track]:
    """ZIP を展開して Craig トラック群を Track のリストとして返す。"""
    extract_dir = workdir / "tracks"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)

    tracks: list[Track] = []
    for p in sorted(extract_dir.rglob("*")):
        if not p.is_file():
            continue
        m = TRACK_NAME_RE.match(p.name)
        if not m:
            continue
        tracks.append(Track(
            index=int(m.group("idx")),
            speaker=m.group("name"),
            source_path=p,
        ))

    if not tracks:
        sys.exit(f"ZIP からマルチトラックを検出できませんでした: {zip_path}")
    tracks.sort(key=lambda t: t.index)
    log(f"  検出トラック: {', '.join(f'{t.index}={t.speaker}' for t in tracks)}")
    return tracks
