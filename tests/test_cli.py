"""CLI (ticket 06): thin parsing and delegation to the pipeline.

The pipeline itself is exercised through the seam in ``test_pipeline.py``;
these tests pin the CLI's half: every flag parses, the defaults are the
spec's (Dutch, no speaker count, never overwriting, artifacts next to the
input, ephemeral intermediate WAV), and the pipeline is delegated to —
with a clean message and a low exit code when a run is refused.
"""

from __future__ import annotations

import pytest

from transcriber import cli, pipeline


@pytest.fixture
def pipeline_calls(monkeypatch):
    """Replace the pipeline with a recorder: the CLI's seam is delegation."""
    calls: list[tuple[str, dict]] = []

    def fake_transcribe_recording(recording, **kwargs):
        calls.append((recording, kwargs))
        return pipeline.RunSummary(
            duration=2.0, speakers=2, utterances=2, elapsed=0.5
        )

    monkeypatch.setattr(pipeline, "transcribe_recording", fake_transcribe_recording)
    return calls


def test_cli_delegates_every_flag_to_the_pipeline(pipeline_calls, tmp_path):
    code = cli.main(
        [
            str(tmp_path / "meeting.m4a"),
            "--speakers", "2",
            "--language", "en",
            "--force",
            "--output-dir", str(tmp_path / "out"),
            "--keep-wav",
        ]
    )

    assert code == 0
    recording, kwargs = pipeline_calls[0]
    assert recording == str(tmp_path / "meeting.m4a")
    assert kwargs == {
        "num_speakers": 2,
        "language": "en",
        "force": True,
        "output_dir": str(tmp_path / "out"),
        "keep_wav": True,
    }


def test_cli_defaults_are_the_specs_defaults(pipeline_calls, tmp_path):
    # Dutch by default, no speaker count, never overwriting, artifacts
    # next to the input, intermediate WAV ephemeral.
    cli.main([str(tmp_path / "meeting.m4a")])

    _, kwargs = pipeline_calls[0]
    assert kwargs == {
        "num_speakers": None,
        "language": "nl",
        "force": False,
        "output_dir": None,
        "keep_wav": False,
    }


def test_cli_reports_a_refused_run_cleanly(tmp_path, monkeypatch, capsys):
    def refusing(recording, **kwargs):
        raise pipeline.OutputExistsError(
            "transcript artifacts already exist: meeting.transcript.txt — "
            "pass --force to overwrite"
        )

    monkeypatch.setattr(pipeline, "transcribe_recording", refusing)

    code = cli.main([str(tmp_path / "meeting.m4a")])

    assert code == 1
    err = capsys.readouterr().err
    assert "already exist" in err
    assert "meeting.transcript.txt" in err