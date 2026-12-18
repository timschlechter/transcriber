"""Audio extraction: recording -> the intermediate WAV (ticket 02).

A recording — an MP4/MOV video or an audio file — is reduced to the 16 kHz,
single-channel intermediate WAV the models consume, written next to the
input. The same code path handles a video and an audio file alike; once the
intermediate WAV exists, the two are indistinguishable.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from transcriber.ffmpeg import find_ffmpeg

TARGET_SAMPLE_RATE = 16000
"""The intermediate WAV's sample rate: what the models consume."""

WAV_SUFFIX = ".intermediate.wav"
"""Appended to the recording's stem; the WAV lands next to the input."""


class AudioExtractionError(RuntimeError):
    """Raised when audio cannot be extracted from the recording."""


class NoAudioStreamError(AudioExtractionError):
    """Raised when the recording has no usable audio stream."""


@contextmanager
def extract_intermediate_wav(
    recording: Path | str, *, keep: bool = False
) -> Iterator[Path]:
    """Extract the intermediate WAV from ``recording``; yield its path.

    The WAV is written next to the recording. It is ephemeral: when the
    block ends it is deleted, unless ``keep`` is set — the intermediate WAV
    is retained only when the user asks (ticket 02).
    """
    recording = Path(recording)
    if not recording.is_file():
        raise AudioExtractionError(f"recording not found: {recording}")
    wav_path = recording.with_name(recording.stem + WAV_SUFFIX)
    command = [
        str(find_ffmpeg()),
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(recording),
        "-vn",  # video streams cannot go into a WAV anyway
        "-ac", "1",  # single channel
        "-ar", str(TARGET_SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    # check=False: a non-zero returncode is handled explicitly below, where
    # ffmpeg's stderr is translated into project-specific errors.
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        wav_path.unlink(missing_ok=True)  # drop any partial output
        stderr = proc.stderr.strip()
        if "does not contain any stream" in stderr.lower():
            raise NoAudioStreamError(
                f"{recording} has no usable audio stream — there is nothing "
                "to extract. A recording with speech or music is required."
            )
        raise AudioExtractionError(
            f"ffmpeg could not extract audio from {recording}:\n{stderr}"
        )
    try:
        yield wav_path
    finally:
        if not keep:
            wav_path.unlink(missing_ok=True)
