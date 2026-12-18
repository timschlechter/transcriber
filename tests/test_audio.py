"""Audio extraction: a recording becomes the 16 kHz mono intermediate WAV (ticket 02)."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import pytest

from transcriber import audio


def _generate(target: Path, *ffmpeg_args: str) -> None:
    """Generate a synthetic recording with ffmpeg, for tests."""
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *ffmpeg_args, str(target)],
        check=True,
        capture_output=True,
    )


@pytest.fixture(scope="session")
def audio_only_recording(tmp_path_factory) -> Path:
    """A plain compressed-audio recording, no video at all."""
    target = tmp_path_factory.mktemp("recordings") / "conversation.m4a"
    _generate(
        target,
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:a", "aac",
    )
    return target


@pytest.fixture(scope="session")
def video_without_audio(tmp_path_factory) -> Path:
    """A video recording with no audio stream at all."""
    target = tmp_path_factory.mktemp("recordings") / "silent_film.mp4"
    _generate(
        target,
        "-f", "lavfi", "-i", "color=c=red:size=320x240:rate=10",
        "-t", "1",
        "-an",
    )
    return target


@pytest.fixture(scope="session")
def video_with_audio(tmp_path_factory) -> Path:
    """A short video with a sine-audio track (the ticket's first case)."""
    target = tmp_path_factory.mktemp("recordings") / "speech.mp4"
    _generate(
        target,
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "aac",
        "-shortest",
    )
    return target


def test_video_recording_yields_16khz_mono_intermediate_wav(video_with_audio):
    with audio.extract_intermediate_wav(video_with_audio, keep=True) as wav:
        assert wav.parent == video_with_audio.parent
        assert wav.name == "speech.intermediate.wav"
        with wave.open(str(wav)) as handle:
            assert handle.getframerate() == 16000
            assert handle.getnchannels() == 1
            assert handle.getsampwidth() == 2  # 16-bit PCM
            duration = handle.getnframes() / handle.getframerate()
            assert 1.5 <= duration <= 2.5  # the tone, not silence
    assert wav.exists()  # retained when the user asks


def test_audio_file_goes_through_the_same_code_path(audio_only_recording):
    with audio.extract_intermediate_wav(audio_only_recording) as wav:
        assert wav.parent == audio_only_recording.parent
        assert wav.name == "conversation.intermediate.wav"
        with wave.open(str(wav)) as handle:
            assert handle.getframerate() == 16000
            assert handle.getnchannels() == 1
            duration = handle.getnframes() / handle.getframerate()
            assert 1.5 <= duration <= 2.5


def test_recording_without_audio_stream_fails_clearly(video_without_audio):
    with (
        pytest.raises(audio.NoAudioStreamError, match="no usable audio stream"),
        audio.extract_intermediate_wav(video_without_audio),
    ):
        pass  # never reached


def test_intermediate_wav_is_deleted_by_default(video_with_audio):
    with audio.extract_intermediate_wav(video_with_audio) as wav:
        assert wav.exists()
    assert not wav.exists()  # ephemeral unless the user asks


def test_intermediate_wav_is_retained_when_kept(video_with_audio):
    with audio.extract_intermediate_wav(video_with_audio, keep=True) as wav:
        assert wav.exists()
    assert wav.exists()


def test_missing_recording_fails_clearly(tmp_path):
    missing = tmp_path / "nowhere.mp4"
    with (
        pytest.raises(audio.AudioExtractionError, match="not found"),
        audio.extract_intermediate_wav(missing),
    ):
        pass  # never reached
