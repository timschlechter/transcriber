"""ffmpeg must be on PATH and detectable by the tool (ticket 01)."""

from __future__ import annotations

import pytest

from transcriber import ffmpeg


def test_finds_ffmpeg_on_path(tmp_path, monkeypatch):
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert ffmpeg.find_ffmpeg() == fake


def test_missing_ffmpeg_raises_a_clear_error(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(ffmpeg.FFmpegNotFound, match="ffmpeg not found on PATH"):
        ffmpeg.find_ffmpeg()