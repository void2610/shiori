from __future__ import annotations

import subprocess
import sys

import pytest

from shiori.summarize import summarize_with_claude


def test_long_japanese_transcript_reaches_claude_via_stdin(monkeypatch):
    # This exceeds Linux's single-argument limit, even though it fits in a pipe.
    transcript = (
        "[00:01] Alice: " + "テスト発話" * 10_000 + "\n[59:59] Bob: 最後の決定事項"
    )
    run = subprocess.run

    def fake_claude(args, **kwargs):
        assert args == ["claude", "-p"]
        return run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; data = sys.stdin.buffer.read().decode('utf-8'); "
                    "assert '固有名詞: カラーリコレクション' in data; "
                    "assert data.count('テスト発話') == 10000; "
                    "assert data.endswith('[59:59] Bob: 最後の決定事項\\n'); "
                    "sys.stdout.buffer.write('## 概要\\n- 完了'.encode('utf-8'))"
                ),
            ],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "run", fake_claude)
    assert (
        summarize_with_claude(
            transcript, "claude", True, "固有名詞: カラーリコレクション"
        )
        == "## 概要\n- 完了"
    )


def test_cli_failure_still_reports_stdout_and_stderr(monkeypatch):
    def fake_claude(args, **kwargs):
        return subprocess.CompletedProcess(args, 1, "auth failed\n", "login required\n")

    monkeypatch.setattr(subprocess, "run", fake_claude)
    with pytest.raises(SystemExit, match="auth failed\nlogin required"):
        summarize_with_claude("短い発言", "claude", False)
