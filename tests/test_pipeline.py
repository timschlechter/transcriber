"""End-to-end pipeline (ticket 06): the whole slice, through the seam.

The model-backed stages are injected with fixed words and turns — no
models load, nothing downloads — while the audio extraction and the file
I/O run for real (ffmpeg, as the rest of the suite already assumes).
Together these tests prove the ticket's key property: the pipeline, the
merge, the rendering, the artifact writing, the cleanup and the summary
are all demonstrable without a single model being loaded.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from transcriber import asr, diarize, merge, pipeline


class FakeStages:
    """The model-backed stages, injected: fixed words and turns, no models.

    Returns the fixed transcription and turns, and records what it was
    called with, so tests can prove the knobs reach the stages.
    """

    def __init__(self) -> None:
        self.transcribe_calls: list[tuple[str, str, str]] = []
        self.diarize_calls: list[tuple[str, int | None, object]] = []

    def transcribe(self, wav_path, *, language, model):
        self.transcribe_calls.append((str(wav_path), language, model))
        return asr.Transcription(
            language=language,
            text="Hallo daar hoi",
            segments=(
                asr.Segment(
                    start=0.4,
                    end=1.9,
                    text="Hallo daar hoi",
                    words=_fixed_words(),
                ),
            ),
        )

    def load_pipeline(self):
        return object()  # a sentinel standing in for the pyannote pipeline

    def diarize(self, wav_path, num_speakers=None, *, pipeline):
        self.diarize_calls.append((str(wav_path), num_speakers, pipeline))
        return _fixed_turns()


def _synthesize_recording(target: Path) -> Path:
    """A short sine recording for extraction (real ffmpeg, no models)."""
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:a", "aac",
            str(target),
        ],
        check=True,
        capture_output=True,
    )
    return target


def _fixed_words() -> tuple[asr.Word, ...]:
    """Fixed transcribed words: one segment, straddling a speaker change."""
    return (
        asr.Word(text="Hallo", start=0.4, end=0.9),
        asr.Word(text="daar", start=0.9, end=1.4),
        asr.Word(text="hoi", start=1.5, end=1.9),
    )


def _fixed_turns() -> list[diarize.Turn]:
    """Fixed exclusive diarization turns: two speakers, boundary at 1.4 s."""
    return [
        diarize.Turn(start=0.0, end=1.4, speaker="SPEAKER_00"),
        diarize.Turn(start=1.4, end=2.0, speaker="SPEAKER_01"),
    ]


def test_the_stages_use_the_merge_modules_word_and_turn_types():
    # One canonical word and turn type (repo-hygiene 02): a word and a
    # diarization turn are defined once, in the pure merge module, and
    # the stage modules use those same types. Pinned by identity — the
    # old asr.Word carried the same fields in a different order, and a
    # future reintroduction of a lookalike stage type would reopen the
    # positional-swap hazard silently.
    assert asr.Word is merge.Word
    assert diarize.Turn is merge.Turn


def test_stage_source_passes_words_and_turns_straight_across_the_seam():
    # One canonical word and turn type across the stages: the stages emit
    # the merge module's own types, so the adapter has nothing to convert —
    # the words and turns the seam consumes are exactly the ones the
    # stages produced.
    source = pipeline.StageSource(words=_fixed_words(), turns=_fixed_turns())

    assert source.words() == [
        merge.Word(start=0.4, end=0.9, text="Hallo"),
        merge.Word(start=0.9, end=1.4, text="daar"),
        merge.Word(start=1.5, end=1.9, text="hoi"),
    ]
    assert source.turns() == [
        merge.Turn(start=0.0, end=1.4, speaker="SPEAKER_00"),
        merge.Turn(start=1.4, end=2.0, speaker="SPEAKER_01"),
    ]


def test_the_slice_runs_end_to_end_through_the_seam_with_fixed_words_and_turns(
    tmp_path, capsys
):
    # The ticket's key property, proven: the whole slice — extraction,
    # both stages behind the seam, merge, rendering, artifact writing and
    # cleanup — runs with injected fixed words and turns. No model is
    # loaded, nothing downloads; only ffmpeg (extraction) is real.
    recording = _synthesize_recording(tmp_path / "meeting.m4a")
    stages = FakeStages()

    summary = pipeline.transcribe_recording(
        recording,
        transcribe_stage=stages.transcribe,
        load_pipeline=stages.load_pipeline,
        diarize_stage=stages.diarize,
    )

    # The three artifacts land next to the input, named after it:
    txt = (tmp_path / "meeting.transcript.txt").read_text()
    srt = (tmp_path / "meeting.transcript.srt").read_text()
    words = json.loads((tmp_path / "meeting.transcript.json").read_text())
    # ... carrying exactly the utterances the fixed words and turns
    # dictate (the first two words share one turn, the third is a
    # second speaker — a speaker change inside one segment):
    assert txt == (
        "[00:00:00.400] SPEAKER_00: Hallo daar\n"
        "[00:00:01.500] SPEAKER_01: hoi\n"
    )
    assert srt == (
        "1\n"
        "00:00:00,400 --> 00:00:01,400\n"
        "SPEAKER_00: Hallo daar\n"
        "\n"
        "2\n"
        "00:00:01,500 --> 00:00:01,900\n"
        "SPEAKER_01: hoi\n"
    )
    assert words == {
        "words": [
            {"text": "Hallo", "start": 0.4, "end": 0.9, "speaker": "SPEAKER_00"},
            {"text": "daar", "start": 0.9, "end": 1.4, "speaker": "SPEAKER_00"},
            {"text": "hoi", "start": 1.5, "end": 1.9, "speaker": "SPEAKER_01"},
        ]
    }
    # The intermediate WAV was ephemeral:
    assert not (tmp_path / "meeting.intermediate.wav").exists()
    # ... and the run summary reports the run:
    assert summary.speakers == 2
    assert summary.utterances == 2
    assert summary.duration == pytest.approx(2.0, abs=0.3)
    assert summary.elapsed >= 0
    printed = capsys.readouterr().out
    assert "2 speakers" in printed
    assert "2 utterances" in printed
    assert "elapsed" in printed


def test_the_speaker_count_and_language_reach_the_stages(tmp_path):
    recording = _synthesize_recording(tmp_path / "meeting.m4a")
    stages = FakeStages()

    pipeline.transcribe_recording(
        recording,
        num_speakers=2,
        language="en",
        transcribe_stage=stages.transcribe,
        load_pipeline=stages.load_pipeline,
        diarize_stage=stages.diarize,
    )

    # The knobs the user set reach the stages they configure:
    assert stages.transcribe_calls == [
        (str(tmp_path / "meeting.intermediate.wav"), "en", asr.DEFAULT_MODEL)
    ]
    assert stages.diarize_calls[0][1] == 2


def test_an_existing_artifact_is_an_error_before_any_stage_runs(tmp_path):
    recording = _synthesize_recording(tmp_path / "meeting.m4a")
    (tmp_path / "meeting.transcript.txt").write_text("stale")
    stages = FakeStages()

    with pytest.raises(pipeline.OutputExistsError, match="meeting.transcript.txt"):
        pipeline.transcribe_recording(
            recording,
            transcribe_stage=stages.transcribe,
            load_pipeline=stages.load_pipeline,
            diarize_stage=stages.diarize,
        )

    # Refused before any heavy stage ran, and nothing was touched:
    assert stages.transcribe_calls == []
    assert (tmp_path / "meeting.transcript.txt").read_text() == "stale"


def test_force_replaces_existing_artifacts(tmp_path):
    recording = _synthesize_recording(tmp_path / "meeting.m4a")
    for suffix in (".txt", ".srt", ".json"):
        (tmp_path / f"meeting.transcript{suffix}").write_text("stale")
    stages = FakeStages()

    summary = pipeline.transcribe_recording(
        recording,
        force=True,
        transcribe_stage=stages.transcribe,
        load_pipeline=stages.load_pipeline,
        diarize_stage=stages.diarize,
    )

    assert summary.utterances == 2
    assert (tmp_path / "meeting.transcript.txt").read_text() == (
        "[00:00:00.400] SPEAKER_00: Hallo daar\n"
        "[00:00:01.500] SPEAKER_01: hoi\n"
    )
    assert (tmp_path / "meeting.transcript.json").read_text() != "stale"


def test_artifacts_go_to_the_chosen_output_directory(tmp_path):
    recording = _synthesize_recording(tmp_path / "meeting.m4a")
    out_dir = tmp_path / "artifacts"  # does not exist yet: the run creates it
    stages = FakeStages()

    pipeline.transcribe_recording(
        recording,
        output_dir=out_dir,
        transcribe_stage=stages.transcribe,
        load_pipeline=stages.load_pipeline,
        diarize_stage=stages.diarize,
    )

    for suffix in (".txt", ".srt", ".json"):
        assert (out_dir / f"meeting.transcript{suffix}").is_file()
    # Nothing was written next to the input:
    assert not (tmp_path / "meeting.transcript.txt").exists()


def test_the_intermediate_wav_is_kept_when_asked(tmp_path):
    recording = _synthesize_recording(tmp_path / "meeting.m4a")
    stages = FakeStages()

    pipeline.transcribe_recording(
        recording,
        keep_wav=True,
        transcribe_stage=stages.transcribe,
        load_pipeline=stages.load_pipeline,
        diarize_stage=stages.diarize,
    )

    # The intermediate WAV outlives the run when the user asks for it:
    assert (tmp_path / "meeting.intermediate.wav").is_file()
