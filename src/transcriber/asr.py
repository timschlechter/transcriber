"""Transcription stage: an intermediate WAV in, words out (ticket 03).

The model-backed half of the pipeline: this stage owns the mlx-whisper model
and the intermediate WAV it reads, and returns a plain :class:`Transcription`
— words with start/end times, grouped into segments — for the pure merge
stage (ticket 06) to consume across the spec's seam.

Model choice (spec, *Implementation Decisions > Model choice*; ADR-0002):

- The default is ``mlx-community/whisper-large-v3-turbo``. The
  ``mlx-whisper`` package defaults to a *tiny* model, which is never used —
  we always pass an explicit model.
- ``mlx-community/whisper-large-v3-mlx`` (``FALLBACK_MODEL``) is the manual
  fallback to reach for when the Dutch text produced by the turbo model
  disappoints. It is larger (≈3.1 GB) and may be more accurate; switching to
  it is a deliberate, manual decision, not automatic.

Language defaults to Dutch (``nl``) and is a parameter, so the same tool can
transcribe other languages.

Hallucination is reduced by *not* conditioning on previous text
(``condition_on_previous_text=False``): Whisper otherwise feeds its own prior
output back in, which is how invented text around silence and music spreads.
A silence-based threshold (``hallucination_silence_threshold``) can be added
if repeats persist; it is intentionally not on by default.

Everything runs on the Mac GPU through MLX; nothing is sent anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import mlx_whisper

#: Default Whisper model. The ``mlx-whisper`` package defaults to a tiny
#: model; that default is never used here — a model is always passed.
DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"

#: Manual fallback when Dutch quality from ``DEFAULT_MODEL`` disappoints:
#: the full (non-turbo) large-v3, larger but potentially more accurate.
FALLBACK_MODEL = "mlx-community/whisper-large-v3-mlx"

#: Transcription language; Dutch by default, overridable per run.
DEFAULT_LANGUAGE = "nl"


@dataclass(frozen=True)
class Word:
    """The smallest unit Whisper produces: a token of text with a time.

    ``text`` is kept exactly as Whisper emitted it (which may include a
    leading space or attached punctuation); ``start``/``end`` are seconds
    from the start of the recording. Joining or trimming for rendering is
    the merge stage's job, not this stage's.
    """

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Segment:
    """A run of words that Whisper emits together as one unit.

    A segment is a Whisper construct, not a speaker turn (see GLOSSARY).
    """

    start: float
    end: float
    text: str
    words: tuple[Word, ...]


@dataclass(frozen=True)
class Transcription:
    """The structured result of the transcription stage."""

    language: str
    text: str
    segments: tuple[Segment, ...]

    @property
    def words(self) -> tuple[Word, ...]:
        """All words, in order, flattened across segments."""
        return tuple(word for seg in self.segments for word in seg.words)


def transcribe(
    wav_path: Union[str, Path],
    *,
    language: str = DEFAULT_LANGUAGE,
    model: str = DEFAULT_MODEL,
) -> Transcription:
    """Transcribe a 16 kHz mono intermediate WAV to words on the GPU.

    ``wav_path`` is the intermediate WAV produced by the extraction stage.
    ``language`` defaults to Dutch and is overridable; ``model`` defaults to
    the turbo model and may be set to ``FALLBACK_MODEL`` if Dutch quality
    disappoints. Word-level timestamps are always requested, and the model is
    never conditioned on previous text (hallucination reduction).
    """
    raw = mlx_whisper.transcribe(
        str(wav_path),
        path_or_hf_repo=model,
        language=language,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    return _parse(raw)


def _parse(raw: dict) -> Transcription:
    """Convert a raw mlx-whisper result dict into a :class:`Transcription`.

    Segments with no words (instantaneous or silence windows mlx-whisper
    emits with empty text) are dropped: a segment is a run of words.
    """
    segments = tuple(
        parsed
        for parsed in (_parse_segment(seg) for seg in raw["segments"])
        if parsed.words
    )
    return Transcription(
        language=raw["language"],
        text=raw["text"],
        segments=segments,
    )


def _parse_segment(raw_segment: dict) -> Segment:
    words = tuple(
        Word(text=w["word"], start=float(w["start"]), end=float(w["end"]))
        for w in raw_segment.get("words", [])
    )
    return Segment(
        start=float(raw_segment["start"]),
        end=float(raw_segment["end"]),
        text=raw_segment["text"],
        words=words,
    )