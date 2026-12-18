"""Pure assembly + merge (ticket 05): words x turns -> utterances + artifacts.

Model-free and I/O-free: this module imports no transcription or diarization
models and touches no file. The seam is ``TranscriptSource`` — the pipeline
injects it with the transcriber's words and the diarizer's turns; ``assemble``
returns the utterances and the rendered artifacts as strings. Writing them to
disk is the pipeline's job (ticket 06).

The merge is per word, not per segment (ADR-0003): each word is assigned to
the diarization turn that overlaps it most; when no turn overlaps the word,
the nearest turn is used (nearer midpoint wins; on a tie, the later turn).
Consecutive words assigned to the same speaker group into one utterance.

The join is whitespace-normalized: Whisper word tokens carry surrounding
whitespace (" wel"), so the human-facing text collapses whitespace runs to
single spaces and trims the ends. The .json keeps the raw token text —
it is the source of truth.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Word:
    """The smallest unit Whisper produces: a token of text with times.

    ``text`` is kept exactly as the transcription stage emitted it (which
    may include a leading space or attached punctuation); ``start``/``end``
    are seconds from the start of the recording. Whitespace is collapsed
    and trimmed only when rendering the human-facing text.
    """

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Turn:
    """A time span from pyannote's *exclusive* diarization, one speaker.

    (GLOSSARY: diarization turn)
    """

    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Utterance:
    """The finished, human-facing unit: a run of words with one speaker."""

    speaker: str
    start: float
    end: float
    text: str


class TranscriptSource(Protocol):
    """The seam: what the pipeline injects into this module.

    The pipeline depends on the assembly module through this interface — it
    returns the transcriber's words and the diarizer's turns. Tests inject
    fixed words and turns (no models, no I/O) and exercise the entire
    non-I/O behavior through it.
    """

    def words(self) -> Sequence[Word]:
        """The transcriber's words, with word-level timestamps."""
        ...

    def turns(self) -> Sequence[Turn]:
        """The diarizer's exclusive diarization turns."""
        ...


@dataclass(frozen=True)
class Assembly:
    """The result of one merge: utterances and the rendered artifacts."""

    utterances: list[Utterance]
    txt: str
    srt: str
    json: str


def merge(words: Sequence[Word], turns: Sequence[Turn]) -> list[Utterance]:
    """Assign each word to a turn, then group runs of the same speaker."""
    if words and not turns:
        raise ValueError(
            "cannot merge: no diarization turns to assign the "
            f"{len(words)} transcribed word(s) to"
        )
    utterances: list[Utterance] = []
    for word in words:
        turn = _assigned_turn(word, turns)
        # Whisper word tokens carry surrounding whitespace (" wel"): collapse
        # runs to single spaces and trim, so the join below never doubles up.
        text = " ".join(word.text.split())
        if utterances and utterances[-1].speaker == turn.speaker:
            last = utterances[-1]
            utterances[-1] = Utterance(
                speaker=last.speaker,
                start=last.start,
                end=word.end,
                text=" ".join(part for part in (last.text, text) if part),
            )
        else:
            utterances.append(
                Utterance(
                    speaker=turn.speaker,
                    start=word.start,
                    end=word.end,
                    text=text,
                )
            )
    return utterances


def _overlap_seconds(word: Word, turn: Turn) -> float:
    """How much of the word's time span lies inside the turn."""
    return max(0.0, min(word.end, turn.end) - max(word.start, turn.start))


def _assigned_turn(word: Word, turns: Sequence[Turn]) -> Turn:
    """The turn the word is assigned to.

    The turn that overlaps the word most; when no turn overlaps it, the turn
    whose midpoint is nearest the word's midpoint. On any tie the later turn
    wins. Callers must not pass an empty ``turns`` with words to assign.
    """
    overlapping = [
        (turn, _overlap_seconds(word, turn))
        for turn in turns
        if _overlap_seconds(word, turn) > 0
    ]
    if overlapping:
        best, _ = max(overlapping, key=lambda item: (item[1], item[0].start))
        return best
    # No turn overlaps the word: fall back to the turn whose midpoint is
    # nearest the word's midpoint; on a tie the later turn wins.
    word_mid = (word.start + word.end) / 2
    return min(
        turns,
        key=lambda turn: (
            abs((turn.start + turn.end) / 2 - word_mid),
            -turn.start,
        ),
    )


def assemble(source: TranscriptSource) -> Assembly:
    """Merge the seam's words and turns into the assembly result."""
    words = source.words()
    turns = source.turns()
    utterances = merge(words, turns)
    return Assembly(
        utterances=utterances,
        txt=_render_txt(utterances),
        srt=_render_srt(utterances),
        json=_render_json(words, turns),
    )


def _render_json(words: Sequence[Word], turns: Sequence[Turn]) -> str:
    """The machine-readable source of truth: words, their times, speakers."""
    entries = [
        {
            "text": word.text,
            "start": word.start,
            "end": word.end,
            "speaker": _assigned_turn(word, turns).speaker,
        }
        for word in words
    ]
    return json.dumps({"words": entries}, indent=2, ensure_ascii=False)


def _render_srt(utterances: Sequence[Utterance]) -> str:
    """One numbered cue per utterance, with the speaker label in the text."""
    blocks = [
        f"{index}\n"
        f"{_format_timestamp(u.start, ',')} --> "
        f"{_format_timestamp(u.end, ',')}\n"
        f"{u.speaker}: {u.text}"
        for index, u in enumerate(utterances, start=1)
    ]
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def _render_txt(utterances: Sequence[Utterance]) -> str:
    """One line per utterance: timestamp, speaker, text."""
    lines = [
        f"[{_format_timestamp(u.start)}] {u.speaker}: {u.text}\n"
        for u in utterances
    ]
    return "".join(lines)


def _format_timestamp(seconds: float, separator: str = ".") -> str:
    """HH:MM:SSmmm with the given separator — '.' for .txt, ',' for .srt."""
    total_ms = round(seconds * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{ms:03d}"