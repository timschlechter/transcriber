"""End-to-end pipeline (ticket 06): the model-backed stages + all file I/O.

The pipeline owns the heavy stages — audio extraction, transcription,
diarization — and every byte of file I/O. It reaches the pure assembly
module (``transcriber.merge``) across the spec's single seam: a
``TranscriptSource`` implementation (``StageSource`` below) adapts the
stages' own word and turn shapes to the seam's, so neither the stages
nor the pure module change shape.

The model-backed stages are injectable (``transcribe_stage``,
``load_pipeline``, ``diarize_stage``) so the whole slice — merge,
rendering, artifact writing, cleanup, summary — is developable and
demonstrable with injected fixed words and turns, without downloading
models. The defaults are the real stages; the first real run — with the
gated community-1 download — belongs to the human first-run ticket.
"""

from __future__ import annotations

import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from transcriber import asr, audio, diarize, merge

TRANSCRIPT_MARK = ".transcript"
"""Marker between the recording's stem and the artifact suffixes.

The artifacts are ``<stem>.transcript.txt/.srt/.json`` — the repo's
.gitignore already ignores ``*.transcript.*``, so generated artifacts
never dirty ``git status``.
"""

class OutputExistsError(RuntimeError):
    """Raised when a target artifact exists and overwriting was not forced."""


@dataclass(frozen=True)
class Artifacts:
    """The three transcript artifacts: one unit, named by role.

    The triple always travels together — the pipeline writes it, the CLI
    locates it, the rename rewrites two of its members from the ``.json`` —
    so it travels as one value with names, never as a positional tuple.
    """

    txt: Path
    srt: Path
    json: Path


@dataclass(frozen=True)
class RunSummary:
    """What a finished run reports: duration, speakers, utterances, elapsed."""

    duration: float
    speakers: int
    utterances: int
    elapsed: float


class StageSource:
    """The pipeline's ``TranscriptSource``: adapts the stages to the seam.

    ``transcriber.asr`` and ``transcriber.diarize`` emit their own shapes:
    ``asr.Word`` is ``(text, start, end)`` while ``merge.Word`` is
    ``(start, end, text)``, and the two ``Turn`` classes are structurally
    identical but distinct — dataclass equality is class-scoped. The seam
    consumes ``transcriber.merge``'s types, so this adapter converts by
    attribute: the stage modules and the pure module stay untouched.
    """

    def __init__(
        self,
        words: Sequence[asr.Word],
        turns: Sequence[diarize.Turn],
    ) -> None:
        self._words = words
        self._turns = turns

    def words(self) -> list[merge.Word]:
        """The transcribed words, adapted to the seam's ``Word`` type."""
        # TRAP: the two Word dataclasses carry the SAME fields in
        # DIFFERENT order — asr.Word(text, start, end) vs merge.Word
        # (start, end, text). Positional construction across the two
        # compiles and runs but silently mis-times everything; convert by
        # attribute, never positionally.
        return [
            merge.Word(start=word.start, end=word.end, text=word.text)
            for word in self._words
        ]

    def turns(self) -> list[merge.Turn]:
        """The diarization turns, adapted to the seam's ``Turn`` type."""
        return [
            merge.Turn(start=turn.start, end=turn.end, speaker=turn.speaker)
            for turn in self._turns
        ]


def transcribe_recording(
    recording: Path | str,
    *,
    num_speakers: int | None = None,
    language: str = asr.DEFAULT_LANGUAGE,
    model: str = asr.DEFAULT_MODEL,
    force: bool = False,
    output_dir: Path | str | None = None,
    keep_wav: bool = False,
    extract: Callable = audio.extract_intermediate_wav,
    transcribe_stage: Callable = asr.transcribe,
    load_pipeline: Callable = diarize.load_pipeline,
    diarize_stage: Callable = diarize.diarize,
) -> RunSummary:
    """Transcribe ``recording`` end to end and write the three artifacts.

    Flow: extract the intermediate WAV → transcribe → diarize → assemble
    across the seam (``StageSource``) → write the artifacts → clean up —
    the extraction context manager deletes the intermediate WAV at the
    block's end.

    The model-backed stages are injectable (the defaults are the real
    ones), each with the stage's own signature: ``transcribe_stage`` is
    ``asr.transcribe``, ``load_pipeline`` is ``diarize.load_pipeline``,
    ``diarize_stage`` is ``diarize.diarize``. Injecting them makes the
    whole slice demonstrable with fixed words and turns — no models, no
    downloads (ticket 06).
    """
    started = time.perf_counter()
    recording = Path(recording)
    targets = artifact_paths(recording, output_dir)
    _refuse_existing(targets, force=force)
    with extract(recording, keep=keep_wav) as wav_path:
        transcription = transcribe_stage(wav_path, language=language, model=model)
        turns = diarize_stage(wav_path, num_speakers, pipeline=load_pipeline())
        duration = _duration(wav_path, transcription, turns)
        assembly = merge.assemble(StageSource(transcription.words, turns))
        _write_artifacts(targets, assembly, output_dir=output_dir)
    summary = RunSummary(
        duration=duration,
        speakers=len({turn.speaker for turn in turns}),
        utterances=len(assembly.utterances),
        elapsed=time.perf_counter() - started,
    )
    print(_format_summary(summary))
    return summary


def artifact_paths(
    recording: Path | str, output_dir: Path | str | None = None
) -> Artifacts:
    """The three artifact targets, as one unit.

    Next to the input by default; in ``output_dir`` when one is chosen.
    """
    recording = Path(recording)
    base = Path(output_dir) if output_dir is not None else recording.parent
    stem = f"{recording.stem}{TRANSCRIPT_MARK}"
    return Artifacts(
        txt=base / f"{stem}.txt",
        srt=base / f"{stem}.srt",
        json=base / f"{stem}.json",
    )


def _refuse_existing(targets: Artifacts, *, force: bool) -> None:
    """Refuse to run when a target artifact already exists, unless forced.

    An existing target is an error (spec, *Output contract*): a previous
    transcript is never silently replaced — only an explicit ``--force``
    replaces it. The check runs before any heavy stage, so a refused run
    costs nothing.
    """
    if force:
        return
    existing = [
        str(path)
        for path in (targets.txt, targets.srt, targets.json)
        if path.exists()
    ]
    if existing:
        raise OutputExistsError(
            f"transcript artifacts already exist: {', '.join(existing)} — "
            "pass --force to overwrite"
        )


def _write_artifacts(
    targets: Artifacts,
    assembly: merge.Assembly,
    *,
    output_dir: Path | str | None = None,
) -> None:
    """Write the assembled artifacts to disk; the pipeline owns this I/O.

    The output directory is created if the user chose one that does not
    exist yet.
    """
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    targets.txt.write_text(assembly.txt, encoding="utf-8")
    targets.srt.write_text(assembly.srt, encoding="utf-8")
    targets.json.write_text(assembly.json, encoding="utf-8")


def _duration(
    wav_path: Path,
    transcription: asr.Transcription,
    turns: Sequence[diarize.Turn],
) -> float:
    """The intermediate WAV's duration — the audio the models consumed.

    Falls back to the transcript's own span when the WAV cannot be read
    (e.g. an injected stand-in in tests).
    """
    try:
        with wave.open(str(wav_path), "rb") as handle:
            return handle.getnframes() / handle.getframerate()
    except (OSError, wave.Error):
        ends = [word.end for word in transcription.words] + [
            turn.end for turn in turns
        ]
        return max(ends, default=0.0)


def _format_summary(summary: RunSummary) -> str:
    """The short run summary: duration, speakers, utterances, elapsed."""
    return (
        f"transcribed {_format_duration(summary.duration)}: "
        f"{summary.speakers} {_plural(summary.speakers, 'speaker')}, "
        f"{summary.utterances} {_plural(summary.utterances, 'utterance')}, "
        f"{summary.elapsed:.1f}s elapsed"
    )


def _format_duration(seconds: float) -> str:
    """Human-readable duration: ``2h03m``, ``1m41.2s`` or ``41.2s``."""
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{int(hours)}h{int(minutes):02d}m"
    if minutes:
        return f"{int(minutes)}m{secs:04.1f}s"
    return f"{secs:.1f}s"


def _plural(count: int, noun: str) -> str:
    return noun if count == 1 else noun + "s"