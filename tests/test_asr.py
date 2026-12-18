"""Contract of the transcription stage (ticket 03).

Model-free and network-free by design: ``mlx_whisper.transcribe`` is
stubbed, so these tests run in milliseconds and never download or load a
model. The raw result dicts below are shaped exactly like the real
mlx-whisper output (segments with a ``words`` list of per-word dicts).
"""

from __future__ import annotations

from transcriber import asr


class FakeMLXWhisper:
    """Stub of the mlx-whisper module: records calls, replays a fixed raw."""

    def __init__(self, raw: dict):
        self._raw = raw
        self.calls: list[tuple[str, dict]] = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return self._raw


def _raw_result() -> dict:
    """A raw mlx-whisper result, shaped exactly like the real one."""
    return {
        "text": " Hallo, everyone. ",
        "language": "nl",
        "segments": [
            {
                "id": 0,
                "start": 0.32,
                "end": 1.7,
                "text": " Hallo, everyone. ",
                "words": [
                    {"word": " Hallo", "start": 0.32, "end": 0.88, "probability": 0.98},
                    {"word": ",", "start": 0.88, "end": 0.9, "probability": 0.97},
                    {"word": " everyone", "start": 0.9, "end": 1.6, "probability": 0.95},
                    {"word": ".", "start": 1.6, "end": 1.7, "probability": 0.99},
                ],
            },
        ],
    }


def test_transcribe_calls_mlx_whisper_with_the_gpu_contract(monkeypatch):
    fake = FakeMLXWhisper(_raw_result())
    monkeypatch.setattr(asr.mlx_whisper, "transcribe", fake.transcribe)

    asr.transcribe("intermediate.wav")

    assert len(fake.calls) == 1
    audio, kwargs = fake.calls[0]
    assert audio == "intermediate.wav"
    # The package's tiny default must never be used: the turbo model is the
    # default (spec, Implementation Decisions > Model choice).
    assert kwargs["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo"
    # Dutch by default, word-level timestamps on, no conditioning on
    # previous text (hallucination reduction, ADR-0002 / ticket 03).
    assert kwargs["language"] == "nl"
    assert kwargs["word_timestamps"] is True
    assert kwargs["condition_on_previous_text"] is False


def test_transcribe_returns_words_grouped_in_segments(monkeypatch):
    # Two segments, so the flat word list must interleave them in order.
    raw = {
        "text": " Eerste. Tweede. ",
        "language": "nl",
        "segments": [
            {
                "id": 0,
                "start": 0.5,
                "end": 2.0,
                "text": " Eerste. ",
                "words": [
                    {"word": " Eerste", "start": 0.5, "end": 1.2, "probability": 0.9},
                    {"word": ".", "start": 1.2, "end": 1.3, "probability": 0.9},
                ],
            },
            {
                "id": 1,
                "start": 3.0,
                "end": 4.5,
                "text": " Tweede. ",
                "words": [
                    {"word": " Tweede", "start": 3.0, "end": 3.8, "probability": 0.8},
                    {"word": ".", "start": 3.8, "end": 3.9, "probability": 0.9},
                ],
            },
        ],
    }
    fake = FakeMLXWhisper(raw)
    monkeypatch.setattr(asr.mlx_whisper, "transcribe", fake.transcribe)

    result = asr.transcribe("intermediate.wav")

    assert isinstance(result, asr.Transcription)
    assert result.language == "nl"
    assert len(result.segments) == 2

    # Words keep their text exactly as Whisper emitted it, in order, each
    # with a start and end time (GLOSSARY: word).
    first, second = result.segments
    assert [(w.text, w.start, w.end) for w in first.words] == [
        (" Eerste", 0.5, 1.2),
        (".", 1.2, 1.3),
    ]
    assert [(w.text, w.start, w.end) for w in second.words] == [
        (" Tweede", 3.0, 3.8),
        (".", 3.8, 3.9),
    ]
    assert all(isinstance(w, asr.Word) for w in first.words + second.words)
    assert all(isinstance(s, asr.Segment) for s in result.segments)

    # The flat word list is the segments' words concatenated, in order.
    assert [w.text for w in result.words] == [" Eerste", ".", " Tweede", "."]
    assert [w.start for w in result.words] == [0.5, 1.2, 3.0, 3.8]


def test_language_defaults_to_dutch_and_is_overridable(monkeypatch):
    fake = FakeMLXWhisper(_raw_result())
    monkeypatch.setattr(asr.mlx_whisper, "transcribe", fake.transcribe)

    assert asr.DEFAULT_LANGUAGE == "nl"

    asr.transcribe("intermediate.wav")
    assert fake.calls[0][1]["language"] == "nl"

    asr.transcribe("intermediate.wav", language="en")
    assert fake.calls[1][1]["language"] == "en"


def test_model_defaults_to_turbo_and_fallback_is_available(monkeypatch):
    fake = FakeMLXWhisper(_raw_result())
    monkeypatch.setattr(asr.mlx_whisper, "transcribe", fake.transcribe)

    # The package's tiny default must never leak through: the turbo repo is
    # the default, and the manual fallback is a clearly named constant.
    assert asr.DEFAULT_MODEL == "mlx-community/whisper-large-v3-turbo"
    assert asr.FALLBACK_MODEL == "mlx-community/whisper-large-v3-mlx"

    asr.transcribe("intermediate.wav")
    assert fake.calls[0][1]["path_or_hf_repo"] == asr.DEFAULT_MODEL

    asr.transcribe("intermediate.wav", model=asr.FALLBACK_MODEL)
    assert fake.calls[1][1]["path_or_hf_repo"] == asr.FALLBACK_MODEL


def test_segments_without_words_are_not_returned(monkeypatch):
    # mlx-whisper emits instantaneous/silence segments with empty text and
    # no words; a segment is a *run of words* (GLOSSARY), so they are dropped.
    raw = {
        "text": " Hi. ",
        "language": "nl",
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 0.0,
                "text": "",
                "words": [],
            },
            {
                "id": 1,
                "start": 1.0,
                "end": 1.5,
                "text": " Hi. ",
                "words": [
                    {"word": " Hi", "start": 1.0, "end": 1.4, "probability": 0.9},
                    {"word": ".", "start": 1.4, "end": 1.5, "probability": 0.9},
                ],
            },
        ],
    }
    fake = FakeMLXWhisper(raw)
    monkeypatch.setattr(asr.mlx_whisper, "transcribe", fake.transcribe)

    result = asr.transcribe("intermediate.wav")

    assert len(result.segments) == 1
    assert [w.text for w in result.words] == [" Hi", "."]