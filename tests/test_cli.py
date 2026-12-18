"""CLI (tickets 06, 07): thin parsing and delegation.

The pipeline itself is exercised through the seam in ``test_pipeline.py``;
these tests pin the CLI's half: every flag parses, the defaults are the
spec's (Dutch, no speaker count, never overwriting, artifacts next to the
input, ephemeral intermediate WAV), the one-time-download flag is the only
opt-out of offline mode, and the pipeline is delegated to — with a clean
message and a low exit code when a run is refused. The ``rename``
subcommand (ticket 07) is pinned here too: it delegates to the rename
operation and reports refusals the same way.
"""

from __future__ import annotations

import os

import pytest

from transcriber import cli, pipeline, rename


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


@pytest.fixture
def rename_calls(monkeypatch):
    """Replace the rename operation with a recorder: delegation again."""
    calls: list[tuple[str, str, str, list]] = []

    def fake_rename_speakers(txt, srt, transcript_json, pairs):
        calls.append((str(txt), str(srt), str(transcript_json), list(pairs)))

    monkeypatch.setattr(rename, "rename_speakers", fake_rename_speakers)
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


def test_cli_download_models_flag_lowers_offline_mode_before_the_run(
    pipeline_calls, monkeypatch, tmp_path
):
    # The explicit first-run flag: the CLI puts HF_HUB_OFFLINE=0 in the
    # environment — before anything imports huggingface_hub, which is why
    # the pipeline is imported lazily — and the contract check permits the
    # one-time download through the flag-tied allowance.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    code = cli.main([str(tmp_path / "meeting.m4a"), "--download-models"])

    assert code == 0
    assert os.environ["HF_HUB_OFFLINE"] == "0"
    assert len(pipeline_calls) == 1


def test_cli_refuses_an_ambient_offline_opt_out_without_the_flag(
    pipeline_calls, monkeypatch, tmp_path, capsys
):
    # Without the flag the contract stays strict: even an exported
    # HF_HUB_OFFLINE=0 is refused with a clean one-line report pointing
    # at --download-models — and nothing of the pipeline runs.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    code = cli.main([str(tmp_path / "meeting.m4a")])

    assert code == 1
    err = capsys.readouterr().err
    assert "--download-models" in err
    assert "Traceback" not in err
    assert pipeline_calls == []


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


def test_cli_rename_delegates_to_the_rename_operation(rename_calls, tmp_path):
    # The rename subcommand locates the artifacts next to the recording and
    # delegates the LABEL=NAME pairs to the rename operation.
    code = cli.main(
        ["rename", str(tmp_path / "meeting.m4a"), "SPEAKER_00=Tim", "SPEAKER_01=Sara"]
    )

    assert code == 0
    txt, srt, json_path, pairs = rename_calls[0]
    assert txt == str(tmp_path / "meeting.transcript.txt")
    assert srt == str(tmp_path / "meeting.transcript.srt")
    assert json_path == str(tmp_path / "meeting.transcript.json")
    assert pairs == ["SPEAKER_00=Tim", "SPEAKER_01=Sara"]


def test_cli_rename_honours_the_output_dir(rename_calls, tmp_path):
    # With --output-dir the artifacts are located there, not next to the input.
    code = cli.main(
        [
            "rename",
            str(tmp_path / "meeting.m4a"),
            "SPEAKER_00=Tim",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )

    assert code == 0
    txt, _, json_path, _ = rename_calls[0]
    assert txt == str(tmp_path / "out" / "meeting.transcript.txt")
    assert json_path == str(tmp_path / "out" / "meeting.transcript.json")


def test_cli_rename_reports_a_refusal_cleanly(tmp_path, monkeypatch, capsys):
    # A refused rename gets a clean one-line report and a low exit code,
    # never a traceback.
    def refusing(txt, srt, transcript_json, pairs):
        raise rename.RenameError(
            "unknown speaker label 'SPEAKER_99' — this transcript has: "
            "SPEAKER_00, SPEAKER_01"
        )

    monkeypatch.setattr(rename, "rename_speakers", refusing)

    code = cli.main(["rename", str(tmp_path / "meeting.m4a"), "SPEAKER_99=Tim"])

    assert code == 1
    err = capsys.readouterr().err
    assert "SPEAKER_99" in err
    assert "Traceback" not in err