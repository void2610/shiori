"""audio.py (無音除去・秒数分割・時刻復元) と whisper.py (レート制限対応) のテスト。"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import httpx
from groq import APIStatusError, RateLimitError

from shiori.audio import (
    TimeSpan,
    audio_duration_seconds,
    map_segment_times,
    pack_speech_intervals,
    parse_silence_intervals,
    prepare_track_chunks,
    speech_intervals_from_silences,
    split_with_offsets,
)
from shiori.whisper import (
    _WhisperCaller,
    parse_retry_after_seconds,
    run_multitrack,
)


def _make_rate_limit_error(
    message: str,
    headers: dict[str, str] | None = None,
) -> RateLimitError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/audio/transcriptions")
    resp = httpx.Response(429, headers=headers or {}, request=req, text=message)
    return RateLimitError(message, response=resp, body=None)


def _make_413_error(message: str) -> APIStatusError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/audio/transcriptions")
    resp = httpx.Response(413, request=req, text=message)
    return APIStatusError(message, response=resp, body=None)


def _gen_tone_with_silences(out: Path, segments: list[tuple[str, float]]) -> None:
    """ffmpeg で ('tone' | 'silence', 秒数) の並びから FLAC 音声を生成する。"""
    inputs: list[str] = []
    for kind, dur in segments:
        if kind == "tone":
            inputs += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={dur}"]
        else:
            inputs += ["-f", "lavfi", "-i", f"anullsrc=channel_layout=mono:sample_rate=16000:d={dur}"]
    concat = "".join(f"[{i}:a]" for i in range(len(segments))) + f"concat=n={len(segments)}:v=0:a=1[a]"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            *inputs,
            "-filter_complex", concat,
            "-map", "[a]",
            "-ac", "1", "-ar", "16000", "-c:a", "flac",
            str(out),
        ],
        check=True,
    )


class TestSilenceAndPacking(unittest.TestCase):
    def test_parse_silence_intervals_handles_leading_middle_trailing(self):
        stderr = "\n".join([
            "[Parsed_silencedetect_0 @ 0x1] silence_start: -0.001",
            "[Parsed_silencedetect_0 @ 0x1] silence_end: 5.0 | silence_duration: 5.0",
            "[Parsed_silencedetect_0 @ 0x1] silence_start: 10.5",
            "[Parsed_silencedetect_0 @ 0x1] silence_end: 20.0 | silence_duration: 9.5",
            "[Parsed_silencedetect_0 @ 0x1] silence_start: 25.0",
        ])
        self.assertEqual(
            parse_silence_intervals(stderr, duration=30.0),
            [(0.0, 5.0), (10.5, 20.0), (25.0, 30.0)],
        )

    def test_speech_intervals_pad_and_merge(self):
        silences = [(0.0, 5.0), (10.0, 11.0), (15.0, 30.0)]
        # (5,10) と (11,15) は前後 0.4s パディングで [4.6, 10.4] と [10.6, 15.4] になり、
        # 間隔 0.2s <= merge_gap(0.5s) なので 1 つに結合される
        speech = speech_intervals_from_silences(silences, duration=30.0, pad=0.4, merge_gap=0.5)
        self.assertEqual(len(speech), 1)
        self.assertAlmostEqual(speech[0][0], 4.6, places=3)
        self.assertAlmostEqual(speech[0][1], 15.4, places=3)

    def test_speech_intervals_all_silent_returns_empty(self):
        self.assertEqual(speech_intervals_from_silences([(0.0, 60.0)], duration=60.0), [])

    def test_pack_speech_intervals_splits_long_interval(self):
        groups = pack_speech_intervals([(0.0, 1500.0)], max_chunk_seconds=600.0, gap_seconds=0.5)
        self.assertEqual(groups, [[(0.0, 600.0)], [(600.0, 1200.0)], [(1200.0, 1500.0)]])

    def test_map_segment_times_restores_original_and_drops_gap_only(self):
        spans = (
            TimeSpan(packed_start=0.0, packed_end=10.0, orig_start=100.0, orig_end=110.0),
            TimeSpan(packed_start=10.5, packed_end=20.5, orig_start=500.0, orig_end=510.0),
        )
        # 1 つ目の区間内
        self.assertEqual(map_segment_times(2.0, 5.0, spans), (102.0, 105.0))
        # ギャップから 2 つ目の区間へ食い込む場合
        self.assertEqual(map_segment_times(10.2, 13.0, spans), (500.0, 502.5))
        # 1 つ目の区間からギャップへはみ出す場合
        self.assertEqual(map_segment_times(8.0, 10.3, spans), (108.0, 110.0))
        # ギャップ内だけに閉じた幻聴は None
        self.assertIsNone(map_segment_times(10.1, 10.4, spans))


class TestFfmpegIntegration(unittest.TestCase):
    def test_prepare_track_chunks_strips_silence_and_maps_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            src = workdir / "1-alice.flac"
            # 10s 無音 + 2s 音声(10..12) + 15s 無音 + 2s 音声(27..29) + 10s 無音 = 合計 39s
            _gen_tone_with_silences(
                src,
                [("silence", 10), ("tone", 2), ("silence", 15), ("tone", 2), ("silence", 10)],
            )
            chunks, orig_dur, packed_dur = prepare_track_chunks(src, workdir, max_chunk_seconds=600)
            self.assertAlmostEqual(orig_dur, 39.0, delta=0.2)
            # 2 つの発話区間 (各 ~2.8s) + 0.5s ギャップ ≈ 6.1s で大幅に短縮される
            self.assertLess(packed_dur, 10.0)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(len(chunks[0].spans), 2)
            self.assertAlmostEqual(chunks[0].spans[0].orig_start, 9.6, delta=0.15)
            self.assertAlmostEqual(chunks[0].spans[1].orig_start, 26.6, delta=0.15)
            # 実際の FLAC 長さも packed_dur と一致
            self.assertAlmostEqual(audio_duration_seconds(chunks[0].path), packed_dur, delta=0.1)
            # 一時 PCM は削除されている
            self.assertFalse((workdir / "1-alice.pcm").exists())

    def test_prepare_track_chunks_skips_fully_silent_track(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            src = workdir / "2-silent.flac"
            _gen_tone_with_silences(src, [("silence", 6)])
            chunks, orig_dur, packed_dur = prepare_track_chunks(src, workdir)
            self.assertEqual(chunks, [])
            self.assertAlmostEqual(orig_dur, 6.0, delta=0.2)
            self.assertEqual(packed_dur, 0.0)

    def test_split_with_offsets_splits_by_duration_even_when_small_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            src = workdir / "long_silent.flac"
            # 130 秒の小さな FLAC (< 1MB) でも max_chunk_seconds=60 で 3 分割される
            _gen_tone_with_silences(src, [("silence", 130)])
            parts = split_with_offsets(src, workdir, max_chunk_seconds=60)
            self.assertEqual(len(parts), 3)
            self.assertEqual([offset for _, offset in parts], [0.0, 60.0, 120.0])

    def test_run_multitrack_end_to_end_with_fake_groq(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            t1 = workdir / "1-alice.flac"
            t2 = workdir / "2-bob.flac"
            _gen_tone_with_silences(t1, [("silence", 5), ("tone", 2), ("silence", 10)])
            _gen_tone_with_silences(t2, [("silence", 12), ("tone", 2), ("silence", 3)])

            zip_path = workdir / "rec.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.write(t1, t1.name)
                zf.write(t2, t2.name)

            groq = MagicMock()
            groq.with_options.return_value = groq
            groq.audio.transcriptions.create.side_effect = [
                {"segments": [{"start": 0.4, "end": 2.0, "text": "こんにちは", "no_speech_prob": 0.1}]},
                {"segments": [{"start": 0.4, "end": 2.0, "text": "よろしくお願いします", "no_speech_prob": 0.1}]},
            ]

            transcript = run_multitrack(zip_path, groq, "ja", workdir / "run")
            lines = transcript.splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn("[00:05] alice: こんにちは", lines[0])
            self.assertIn("[00:12] bob: よろしくお願いします", lines[1])


class TestRateLimitHandling(unittest.TestCase):
    def test_parse_retry_after_header_and_body(self):
        err_header = _make_rate_limit_error("rate limit", headers={"retry-after": "125"})
        self.assertEqual(parse_retry_after_seconds(err_header), 125.0)

        err_ms = _make_rate_limit_error("rate limit", headers={"retry-after-ms": "2500"})
        self.assertEqual(parse_retry_after_seconds(err_ms), 2.5)

        err_body = _make_rate_limit_error("Rate limit reached. Please try again in 1h2m3.5s.")
        self.assertAlmostEqual(parse_retry_after_seconds(err_body), 3723.5)

        err_min = _make_rate_limit_error("Please try again in 24m10s.")
        self.assertAlmostEqual(parse_retry_after_seconds(err_min), 1450.0)

    def test_switches_to_fallback_model_on_long_429_and_remembers_cooldown(self):
        now = [0.0]
        sleeps: list[float] = []

        groq = MagicMock()
        groq.with_options.return_value = groq
        called_models: list[str] = []

        def fake_create(**kwargs):
            model = kwargs["model"]
            called_models.append(model)
            if model == "whisper-large-v3":
                raise _make_rate_limit_error("Please try again in 20m0s.", headers={"retry-after": "1200"})
            return {"text": "ok"}

        groq.audio.transcriptions.create.side_effect = fake_create
        caller = _WhisperCaller(
            groq,
            models=["whisper-large-v3", "whisper-large-v3-turbo"],
            sleep_fn=sleeps.append,
            clock_fn=lambda: now[0],
        )

        # 1 回目: v3 が 429 → turbo へ切替 (待機なし)
        self.assertEqual(caller.create({"file": ("a.flac", b"", "audio/flac")}), {"text": "ok"})
        # 2 回目: v3 がクールダウン中なので直接 turbo を使う
        self.assertEqual(caller.create({"file": ("b.flac", b"", "audio/flac")}), {"text": "ok"})
        self.assertEqual(called_models, ["whisper-large-v3", "whisper-large-v3-turbo", "whisper-large-v3-turbo"])
        self.assertEqual(sleeps, [])

    def test_sleeps_when_all_models_rate_limited(self):
        now = [100.0]
        sleeps: list[float] = []

        def fake_sleep(sec: float) -> None:
            sleeps.append(sec)
            now[0] += sec

        groq = MagicMock()
        groq.with_options.return_value = groq
        attempts = [0]

        def fake_create(**kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                raise _make_rate_limit_error("v3 limit", headers={"retry-after": "120"})
            if attempts[0] == 2:
                raise _make_rate_limit_error("turbo limit", headers={"retry-after": "60"})
            return {"text": "recovered"}

        groq.audio.transcriptions.create.side_effect = fake_create
        caller = _WhisperCaller(
            groq,
            models=["whisper-large-v3", "whisper-large-v3-turbo"],
            max_wait_seconds=300,
            sleep_fn=fake_sleep,
            clock_fn=lambda: now[0],
        )

        self.assertEqual(caller.create({}), {"text": "recovered"})
        # 最短クールダウンの turbo (60s + 1s バッファ) を待って再試行
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 61.0, places=3)

    def test_exits_fast_when_wait_exceeds_max_wait(self):
        groq = MagicMock()
        groq.with_options.return_value = groq
        groq.audio.transcriptions.create.side_effect = _make_rate_limit_error(
            "ASPD exhausted", headers={"retry-after": "43200"}
        )
        caller = _WhisperCaller(
            groq,
            models=["whisper-large-v3"],
            max_wait_seconds=3700,
            sleep_fn=lambda _: self.fail("should not sleep"),
            clock_fn=lambda: 0.0,
        )
        with self.assertRaises(SystemExit) as ctx:
            caller.create({})
        self.assertIn("レート制限を超過", str(ctx.exception))

    def test_413_exits_with_helpful_message(self):
        groq = MagicMock()
        groq.with_options.return_value = groq
        groq.audio.transcriptions.create.side_effect = _make_413_error("Request too large")
        caller = _WhisperCaller(groq, models=["whisper-large-v3"])
        with self.assertRaises(SystemExit) as ctx:
            caller.create({})
        self.assertIn("SHIORI_MAX_CHUNK_SECONDS", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
