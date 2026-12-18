"""Merge + render (ticket 05): pure, model-free, exercised through the seam.

Every test injects fixed words and turns through ``transcriber.merge``'s
``TranscriptSource`` seam — the single boundary between the pipeline and the
pure assembly module — and asserts the assembled result. No models, no
network, no file I/O; the whole suite runs in milliseconds.
"""

from __future__ import annotations

import json
import re

import pytest

from transcriber.merge import Turn, Utterance, Word, assemble


class FakeSource:
    """The seam's test double: fixed words and turns, nothing else."""

    def __init__(self, words: list[Word], turns: list[Turn]) -> None:
        self._words = words
        self._turns = turns

    def words(self) -> list[Word]:
        return self._words

    def turns(self) -> list[Turn]:
        return self._turns


def test_a_single_word_inside_a_turn_merges_into_one_utterance():
    source = FakeSource(
        words=[Word(start=1.0, end=1.5, text="Hallo")],
        turns=[Turn(start=0.5, end=2.0, speaker="SPEAKER_00")],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_00", start=1.0, end=1.5, text="Hallo")
    ]


def test_consecutive_words_of_the_same_speaker_group_into_one_utterance():
    source = FakeSource(
        words=[
            Word(start=0.0, end=1.0, text="Hallo"),
            Word(start=1.0, end=2.0, text="daar"),
        ],
        turns=[Turn(start=0.0, end=2.0, speaker="SPEAKER_00")],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_00", start=0.0, end=2.0, text="Hallo daar")
    ]


def test_adjacent_words_from_different_speakers_split_into_two_utterances():
    source = FakeSource(
        words=[
            Word(start=0.0, end=1.0, text="Hallo"),
            Word(start=1.0, end=2.0, text="hoi"),
        ],
        turns=[
            Turn(start=0.0, end=1.0, speaker="SPEAKER_00"),
            Turn(start=1.0, end=2.0, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_00", start=0.0, end=1.0, text="Hallo"),
        Utterance(speaker="SPEAKER_01", start=1.0, end=2.0, text="hoi"),
    ]


def test_a_speaker_change_inside_one_segment_splits_the_utterances():
    # A single segment can contain a run of words that straddles a speaker
    # change: per-word merge (ADR-0003) splits it at the change instead of
    # labelling the whole run with a single speaker.
    source = FakeSource(
        words=[
            Word(start=0.0, end=0.8, text="Hallo"),
            Word(start=0.8, end=1.6, text="daar"),
            Word(start=1.6, end=2.4, text="hoi"),
        ],
        turns=[
            Turn(start=0.0, end=1.6, speaker="SPEAKER_00"),
            Turn(start=1.6, end=2.4, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_00", start=0.0, end=1.6, text="Hallo daar"),
        Utterance(speaker="SPEAKER_01", start=1.6, end=2.4, text="hoi"),
    ]


def test_word_tokens_carrying_whitespace_render_with_single_spacing():
    # Whisper word tokens often carry a leading space (" wel"); joined onto a
    # joiner space they would double-space the human-facing text, and a first
    # token's leading space would double the space after the speaker label.
    # The utterance text collapses runs to single spaces and starts clean;
    # the .json keeps the raw token text (source of truth).
    source = FakeSource(
        words=[
            Word(start=0.0, end=0.5, text=" Wel"),
            Word(start=0.5, end=1.0, text=" zijn"),
            Word(start=1.0, end=1.5, text="hier"),
        ],
        turns=[Turn(start=0.0, end=2.0, speaker="SPEAKER_00")],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_00", start=0.0, end=1.5, text="Wel zijn hier")
    ]
    assert result.txt == "[00:00:00.000] SPEAKER_00: Wel zijn hier\n"
    assert "SPEAKER_00: Wel zijn hier\n" in result.srt
    assert '"text": " Wel"' in result.json


def test_human_facing_artifacts_never_carry_a_spacing_defect():
    # Guard for the acceptance-run bug class: Whisper word tokens carry
    # surrounding whitespace (" wel"), and any join or rendering change that
    # stops normalising would double-space the human-facing artifacts —
    # between words, and after the speaker label. The invariant is asserted
    # on the rendered artifacts themselves, so the guard bites whatever the
    # tokens look like.
    source = FakeSource(
        words=[
            Word(start=0.0, end=0.5, text="  Wel  "),
            Word(start=0.5, end=1.0, text=" zijn"),
            Word(start=1.0, end=1.5, text="hier "),
            # A speaker change starts a new utterance; its first token
            # carries a leading space too.
            Word(start=1.5, end=2.0, text=" hoi"),
        ],
        turns=[
            Turn(start=0.0, end=1.5, speaker="SPEAKER_00"),
            Turn(start=1.5, end=2.0, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    # The utterances carry the normalised text — the artifacts are not
    # vacuously clean...
    assert [u.text for u in result.utterances] == ["Wel zijn hier", "hoi"]
    # ...and neither human-facing artifact carries a double space between
    # words nor two or more whitespace after the speaker label.
    for kind, artifact in (("txt", result.txt), ("srt", result.srt)):
        assert "  " not in artifact, f"{kind} carries a double space:\n{artifact}"
        assert not re.search(
            r"SPEAKER_\w+:[ \t]{2}", artifact
        ), f"{kind} carries two or more whitespace after the speaker label:\n{artifact}"


def test_a_word_straddling_a_turn_boundary_goes_to_the_turn_it_overlaps_most():
    # The word straddles the boundary at 2.4 s; it overlaps both turns but
    # lies more inside SPEAKER_01, which must win.
    source = FakeSource(
        words=[Word(start=2.0, end=3.0, text="hoi")],
        turns=[
            Turn(start=0.0, end=2.4, speaker="SPEAKER_00"),
            Turn(start=2.4, end=5.0, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_01", start=2.0, end=3.0, text="hoi")
    ]


def test_a_word_overlapping_two_turns_is_resolved_by_max_overlap():
    # Exclusive diarization turns never overlap each other, so a word that
    # overlaps two of them must straddle their shared boundary; the turn
    # covering the most of the word wins, whoever comes first in the list.
    source = FakeSource(
        words=[Word(start=1.0, end=2.0, text="goedemorgen")],
        turns=[
            Turn(start=0.0, end=1.6, speaker="SPEAKER_00"),
            Turn(start=1.6, end=3.0, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    # Overlap with SPEAKER_00 is 0.6 s, with SPEAKER_01 only 0.4 s.
    assert result.utterances == [
        Utterance(speaker="SPEAKER_00", start=1.0, end=2.0, text="goedemorgen")
    ]


def test_a_word_outside_every_turn_uses_the_nearest_turn():
    # The word sits in a gap between the two turns: no turn overlaps it, so
    # the nearest turn wins (nearer midpoint: 2.25 s vs 3.75 s from the
    # word's midpoint).
    source = FakeSource(
        words=[Word(start=3.0, end=3.5, text="eh")],
        turns=[
            Turn(start=0.0, end=2.0, speaker="SPEAKER_00"),
            Turn(start=6.0, end=8.0, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_00", start=3.0, end=3.5, text="eh")
    ]


def test_a_nearest_turn_tie_uses_the_later_turn():
    # The word's midpoint (3.0 s) is equidistant from both turn midpoints
    # (1.0 s and 5.0 s); on a tie the later turn wins.
    source = FakeSource(
        words=[Word(start=2.5, end=3.5, text="uhm")],
        turns=[
            Turn(start=0.0, end=2.0, speaker="SPEAKER_00"),
            Turn(start=4.0, end=6.0, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_01", start=2.5, end=3.5, text="uhm")
    ]


def test_a_word_overlapping_two_turns_equally_uses_the_later_turn():
    # Equal overlap with both turns (0.5 s each); the spec's only tie-break
    # rule — the later turn — applies here too.
    source = FakeSource(
        words=[Word(start=1.0, end=2.0, text="ja")],
        turns=[
            Turn(start=0.0, end=1.5, speaker="SPEAKER_00"),
            Turn(start=1.5, end=3.0, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_01", start=1.0, end=2.0, text="ja")
    ]


def test_txt_renders_speaker_and_timestamp_per_utterance():
    source = FakeSource(
        words=[
            Word(start=1.234, end=2.0, text="Hallo"),
            Word(start=2.0, end=2.5, text="daar"),
            Word(start=3.0, end=3.5, text="hoi"),
        ],
        turns=[
            Turn(start=0.0, end=2.5, speaker="SPEAKER_00"),
            Turn(start=3.0, end=3.5, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    assert result.txt == (
        "[00:00:01.234] SPEAKER_00: Hallo daar\n"
        "[00:00:03.000] SPEAKER_01: hoi\n"
    )


def test_srt_renders_cues_with_speaker_labels():
    source = FakeSource(
        words=[
            Word(start=1.234, end=2.0, text="Hallo"),
            Word(start=2.0, end=2.5, text="daar"),
            Word(start=3.0, end=3.5, text="hoi"),
        ],
        turns=[
            Turn(start=0.0, end=2.5, speaker="SPEAKER_00"),
            Turn(start=3.0, end=3.5, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    assert result.srt == (
        "1\n"
        "00:00:01,234 --> 00:00:02,500\n"
        "SPEAKER_00: Hallo daar\n"
        "\n"
        "2\n"
        "00:00:03,000 --> 00:00:03,500\n"
        "SPEAKER_01: hoi\n"
    )


def test_json_lists_words_with_times_and_speaker_labels():
    source = FakeSource(
        words=[
            Word(start=1.234, end=2.0, text="Hallo"),
            Word(start=2.0, end=2.5, text="daar"),
            Word(start=3.0, end=3.5, text="hoi"),
        ],
        turns=[
            Turn(start=0.0, end=2.5, speaker="SPEAKER_00"),
            Turn(start=3.0, end=3.5, speaker="SPEAKER_01"),
        ],
    )

    result = assemble(source)

    # The .json is the machine-readable source of truth: every word with its
    # times and the speaker label the merge assigned it.
    assert json.loads(result.json) == {
        "words": [
            {"text": "Hallo", "start": 1.234, "end": 2.0, "speaker": "SPEAKER_00"},
            {"text": "daar", "start": 2.0, "end": 2.5, "speaker": "SPEAKER_00"},
            {"text": "hoi", "start": 3.0, "end": 3.5, "speaker": "SPEAKER_01"},
        ]
    }


def test_empty_words_produce_empty_artifacts():
    source = FakeSource(words=[], turns=[Turn(start=0.0, end=5.0, speaker="SPEAKER_00")])

    result = assemble(source)

    assert result.utterances == []
    assert result.txt == ""
    assert result.srt == ""
    assert json.loads(result.json) == {"words": []}


def test_empty_words_and_turns_produce_empty_artifacts_not_an_error():
    source = FakeSource(words=[], turns=[])

    result = assemble(source)

    assert result.utterances == []
    assert result.txt == ""
    assert result.srt == ""
    assert json.loads(result.json) == {"words": []}


def test_words_without_turns_raise_a_clear_error():
    # Every word must be assigned to a turn; with no turns there is nothing
    # to assign, and silently dropping the words would lose the transcript.
    source = FakeSource(
        words=[Word(start=0.0, end=1.0, text="Hallo")],
        turns=[],
    )

    with pytest.raises(ValueError, match="no diarization turns"):
        assemble(source)


def test_turns_out_of_order_still_merge_by_time():
    # The turns are listed latest-first. Assignment is by time, and the
    # nearest-turn tie-break ("the later turn") follows time, not list
    # position: the word's midpoint is equidistant from both turn midpoints.
    source = FakeSource(
        words=[Word(start=2.5, end=3.5, text="uhm")],
        turns=[
            Turn(start=4.0, end=6.0, speaker="SPEAKER_01"),
            Turn(start=0.0, end=2.0, speaker="SPEAKER_00"),
        ],
    )

    result = assemble(source)

    assert result.utterances == [
        Utterance(speaker="SPEAKER_01", start=2.5, end=3.5, text="uhm")
    ]


def test_importing_the_merge_module_pulls_in_no_models():
    # The pure module must stay model-free: importing it may never drag in
    # transcription or diarization models (the whole suite runs in
    # milliseconds without GPU or network). Checked in a fresh interpreter:
    # pytest itself autoloads plugins (huggingface_hub registers one), so
    # sys.modules of the test process is not a clean witness.
    import subprocess
    import sys

    code = (
        "import sys, transcriber.merge; "
        "heavy = [n for n in sys.modules if n.split('.')[0].startswith("
        "('torch', 'pyannote', 'mlx', 'huggingface_hub'))]; "
        "assert not heavy, heavy"
    )
    # check=False: the returncode is asserted below, with stderr as message.
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr