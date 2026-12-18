"""Speaker rename (ticket 07): the sidecar and the human-artifact rewrite.

The operation is pure JSON/string work: no models, no stages, no network.
The fixtures are the artifacts exactly as a transcribe run would have left
them (the same fixed words and turns as ``test_pipeline.py``), so the
expected renderings are independent literals — the .json stays the source
of truth, byte for byte, while the .txt and .srt are rewritten with the
speaker names from the sidecar.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from transcriber import rename

# The transcript source of truth: three words, two machine speaker labels
# (a speaker change inside one segment — the same fixture as test_pipeline).
_TRANSCRIPT_JSON = """\
{
  "words": [
    {"text": "Hallo", "start": 0.4, "end": 0.9, "speaker": "SPEAKER_00"},
    {"text": "daar", "start": 0.9, "end": 1.4, "speaker": "SPEAKER_00"},
    {"text": "hoi", "start": 1.5, "end": 1.9, "speaker": "SPEAKER_01"}
  ]
}"""

# The human-facing artifacts as the transcribe run wrote them (machine
# speaker labels), and what they become once SPEAKER_00 is named Tim.
_TXT_WITH_LABELS = (
    "[00:00:00.400] SPEAKER_00: Hallo daar\n"
    "[00:00:01.500] SPEAKER_01: hoi\n"
)
_SRT_WITH_LABELS = (
    "1\n"
    "00:00:00,400 --> 00:00:01,400\n"
    "SPEAKER_00: Hallo daar\n"
    "\n"
    "2\n"
    "00:00:01,500 --> 00:00:01,900\n"
    "SPEAKER_01: hoi\n"
)
_TXT_WITH_NAME = (
    "[00:00:00.400] Tim: Hallo daar\n"
    "[00:00:01.500] SPEAKER_01: hoi\n"
)
_SRT_WITH_NAME = (
    "1\n"
    "00:00:00,400 --> 00:00:01,400\n"
    "Tim: Hallo daar\n"
    "\n"
    "2\n"
    "00:00:01,500 --> 00:00:01,900\n"
    "SPEAKER_01: hoi\n"
)


def _write_transcript(tmp_path):
    """The three artifacts, exactly as a transcribe run would leave them."""
    txt = tmp_path / "meeting.transcript.txt"
    srt = tmp_path / "meeting.transcript.srt"
    json_path = tmp_path / "meeting.transcript.json"
    txt.write_text(_TXT_WITH_LABELS, encoding="utf-8")
    srt.write_text(_SRT_WITH_LABELS, encoding="utf-8")
    json_path.write_text(_TRANSCRIPT_JSON, encoding="utf-8")
    return txt, srt, json_path


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_rename_rewrites_the_human_artifacts_and_persists_the_sidecar(tmp_path):
    # The ticket's core: renaming a machine speaker label rewrites only
    # the human-facing .txt and .srt, from the .json source of truth,
    # with the mapping persisted in the sidecar. The .json — the machine
    # speaker labels — is untouched, byte for byte.
    txt, srt, json_path = _write_transcript(tmp_path)
    json_before = _sha256(json_path)

    rename.rename_speakers(txt, srt, json_path, ["SPEAKER_00=Tim"])

    # The human-facing artifacts now carry the speaker name; the machine
    # label the user did not rename stays a machine label:
    assert txt.read_text(encoding="utf-8") == _TXT_WITH_NAME
    assert srt.read_text(encoding="utf-8") == _SRT_WITH_NAME
    # The source of truth is not modified — byte-identical before/after:
    assert _sha256(json_path) == json_before
    assert json_path.read_text(encoding="utf-8") == _TRANSCRIPT_JSON
    # The sidecar persists the mapping next to the artifacts:
    sidecar = tmp_path / "meeting.transcript.speakers.json"
    assert sidecar.is_file()


def test_repeated_renames_accumulate_in_the_sidecar(tmp_path):
    # The sidecar persists across invocations: a second rename adds to
    # the mapping rather than replacing it, and the rendering shows both
    # speaker names.
    txt, srt, json_path = _write_transcript(tmp_path)

    rename.rename_speakers(txt, srt, json_path, ["SPEAKER_00=Tim"])
    rename.rename_speakers(txt, srt, json_path, ["SPEAKER_01=Sara"])

    sidecar = tmp_path / "meeting.transcript.speakers.json"
    assert json.loads(sidecar.read_text(encoding="utf-8")) == {
        "SPEAKER_00": "Tim",
        "SPEAKER_01": "Sara",
    }
    assert txt.read_text(encoding="utf-8") == (
        "[00:00:00.400] Tim: Hallo daar\n"
        "[00:00:01.500] Sara: hoi\n"
    )
    assert srt.read_text(encoding="utf-8") == (
        "1\n"
        "00:00:00,400 --> 00:00:01,400\n"
        "Tim: Hallo daar\n"
        "\n"
        "2\n"
        "00:00:01,500 --> 00:00:01,900\n"
        "Sara: hoi\n"
    )


def test_renaming_the_same_label_again_updates_its_entry(tmp_path):
    # An update, not an addition: the sidecar keeps one entry per label.
    txt, srt, json_path = _write_transcript(tmp_path)

    rename.rename_speakers(txt, srt, json_path, ["SPEAKER_00=Tim"])
    rename.rename_speakers(txt, srt, json_path, ["SPEAKER_00=Timus"])

    sidecar = tmp_path / "meeting.transcript.speakers.json"
    assert json.loads(sidecar.read_text(encoding="utf-8")) == {"SPEAKER_00": "Timus"}
    assert txt.read_text(encoding="utf-8") == (
        "[00:00:00.400] Timus: Hallo daar\n"
        "[00:00:01.500] SPEAKER_01: hoi\n"
    )


def test_re_rendering_without_names_reproduces_the_transcript(tmp_path):
    # Fidelity: re-rendering the same .json with an empty name map
    # reproduces the machine-labelled transcript exactly — the rewrite is
    # faithful to the source of truth, names or no names.
    txt, srt, json_path = _write_transcript(tmp_path)

    rename.rename_speakers(txt, srt, json_path, [])

    assert txt.read_text(encoding="utf-8") == _TXT_WITH_LABELS
    assert srt.read_text(encoding="utf-8") == _SRT_WITH_LABELS


def test_an_unknown_speaker_label_is_a_clear_error(tmp_path):
    # The label must exist in the transcript; the error names the label
    # and the labels the transcript does have.
    txt, srt, json_path = _write_transcript(tmp_path)

    with pytest.raises(rename.RenameError) as excinfo:
        rename.rename_speakers(txt, srt, json_path, ["SPEAKER_99=Tim"])

    message = str(excinfo.value)
    assert "SPEAKER_99" in message
    assert "SPEAKER_00" in message and "SPEAKER_01" in message


def test_a_refused_rename_writes_nothing(tmp_path):
    # Validation happens before any write: a refused rename leaves the
    # artifacts and the sidecar exactly as they were.
    txt, srt, json_path = _write_transcript(tmp_path)
    txt_before, srt_before = txt.read_bytes(), srt.read_bytes()
    sidecar = tmp_path / "meeting.transcript.speakers.json"

    with pytest.raises(rename.RenameError):
        rename.rename_speakers(txt, srt, json_path, ["SPEAKER_00=Tim", "SPEAKER_99=X"])

    assert txt.read_bytes() == txt_before
    assert srt.read_bytes() == srt_before
    assert not sidecar.exists()


def test_a_malformed_rename_is_a_clear_error(tmp_path):
    # LABEL=NAME is the only accepted shape: a pair without '=', or with
    # an empty label or name, is refused with the shape spelled out.
    txt, srt, json_path = _write_transcript(tmp_path)

    for bad in ("Tim", "SPEAKER_00", "SPEAKER_00=", "=Tim"):
        with pytest.raises(rename.RenameError, match="LABEL=NAME"):
            rename.rename_speakers(txt, srt, json_path, [bad])


def test_a_missing_transcript_points_to_running_transcribe_first(tmp_path):
    # No .json source of truth: the error points the user at the run that
    # creates it, rather than failing obscurely.
    txt = tmp_path / "meeting.transcript.txt"
    srt = tmp_path / "meeting.transcript.srt"
    txt.write_text("stale", encoding="utf-8")
    srt.write_text("stale", encoding="utf-8")
    json_path = tmp_path / "meeting.transcript.json"  # never created

    with pytest.raises(rename.RenameError, match="transcribe"):
        rename.rename_speakers(txt, srt, json_path, ["SPEAKER_00=Tim"])

    # The stale artifacts were not touched:
    assert txt.read_text(encoding="utf-8") == "stale"
    assert srt.read_text(encoding="utf-8") == "stale"


def test_a_corrupt_transcript_is_a_clear_error(tmp_path):
    # The .json is the source of truth; if it is not the transcript shape,
    # the operation refuses instead of guessing.
    txt = tmp_path / "meeting.transcript.txt"
    srt = tmp_path / "meeting.transcript.srt"
    json_path = tmp_path / "meeting.transcript.json"
    txt.write_text("stale", encoding="utf-8")
    srt.write_text("stale", encoding="utf-8")
    json_path.write_text('{"not": "a transcript"}', encoding="utf-8")

    with pytest.raises(rename.RenameError):
        rename.rename_speakers(txt, srt, json_path, ["SPEAKER_00=Tim"])

    assert txt.read_text(encoding="utf-8") == "stale"


def test_a_corrupt_sidecar_is_a_clear_error(tmp_path):
    txt, srt, json_path = _write_transcript(tmp_path)
    sidecar = tmp_path / "meeting.transcript.speakers.json"
    sidecar.write_text("[1, 2, 3]", encoding="utf-8")  # not a label→name map

    with pytest.raises(rename.RenameError, match="sidecar"):
        rename.rename_speakers(txt, srt, json_path, ["SPEAKER_00=Tim"])


def test_the_rename_reports_what_it_did(tmp_path, capsys):
    # The operation reports precisely: what was renamed, where the names
    # were saved, and that the human-facing artifacts were rewritten from
    # the .json — which itself was not modified.
    txt, srt, json_path = _write_transcript(tmp_path)

    rename.rename_speakers(txt, srt, json_path, ["SPEAKER_00=Tim"])

    printed = capsys.readouterr().out
    assert "renamed SPEAKER_00 to 'Tim'" in printed
    assert "meeting.transcript.speakers.json" in printed
    assert "meeting.transcript.txt" in printed and "meeting.transcript.srt" in printed
    assert "meeting.transcript.json" in printed
    assert "2 utterances" in printed
    assert "unchanged" in printed