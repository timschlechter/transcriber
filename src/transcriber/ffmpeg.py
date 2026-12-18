"""ffmpeg detection.

The tool needs ffmpeg on PATH: it extracts the intermediate WAV from a
recording, and pyannote reads audio through torchcodec, which uses ffmpeg.
"""

from __future__ import annotations

import shutil
from pathlib import Path


class FFmpegNotFound(RuntimeError):
    """Raised when ffmpeg is not on PATH."""


def find_ffmpeg() -> Path:
    """Return the path of ffmpeg on PATH; raise FFmpegNotFound if absent."""
    path = shutil.which("ffmpeg")
    if path is None:
        raise FFmpegNotFound(
            "ffmpeg not found on PATH — install it (e.g. `brew install "
            "ffmpeg`) before transcribing"
        )
    return Path(path)