"""Thin CLI: parses arguments and delegates (tickets 06, 07).

The pipeline (ticket 06) owns the model-backed stages, the merge and all
file I/O; this entrypoint only parses arguments, enforces the environment
contract, and delegates. The run summary the pipeline prints is the
user-facing result of a successful run.

Two operations share this entrypoint:

- ``transcribe <recording> [options]`` — the end-to-end run; with
  ``--download-models`` it is the one-time first run that downloads the
  models (the only sanctioned online moment);
- ``transcribe rename <recording> LABEL=NAME ...`` — the ticket-07 speaker
  rename: it rewrites only the human-facing artifacts from the ``.json``
  source of truth, loading no model and touching no network. The rename
  path therefore has no privacy surface to verify (it imports no stage
  module and reaches no model); the privacy wiring still applies to the
  package import, which precedes everything.

Import order is load-bearing: importing the ``transcriber`` package wires
the privacy contract (ADR-0001) before anything heavy loads. This module
deliberately keeps its top-level imports free of the pipeline: the
pipeline's chain (``asr`` → ``mlx_whisper`` → ``huggingface_hub``) reads
``HF_HUB_OFFLINE`` once, when the hub imports, so the pipeline is imported
lazily inside the commands — *after* ``--download-models`` has put
``HF_HUB_OFFLINE=0`` in the environment when the user asked for it.
"""

from __future__ import annotations

import argparse
import os
import sys

from transcriber import audio, ffmpeg, privacy, rename

RENAME_SUBCOMMAND = "rename"
"""The subcommand word that selects the speaker-rename operation."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description=(
            "Transcribe a recording with speaker labels, entirely on this "
            "machine — no audio leaves the Mac."
        ),
        epilog=(
            "Rename a speaker on an existing transcript without "
            "re-transcribing: transcribe rename <recording> SPEAKER_00=Tim"
        ),
    )
    parser.add_argument(
        "recording", help="path to the recording (video or audio file)"
    )
    parser.add_argument(
        "--speakers",
        type=int,
        default=None,
        metavar="N",
        help="number of speakers, if known (improves diarization)",
    )
    parser.add_argument(
        "--language",
        default="nl",
        help="transcription language (default: nl, Dutch)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing transcript artifacts instead of refusing",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help="write the artifacts here instead of next to the input",
    )
    parser.add_argument(
        "--keep-wav",
        action="store_true",
        help="keep the intermediate WAV instead of deleting it after the run",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help=(
            "one-time first run: go online to download the models "
            "(the only sanctioned online moment)"
        ),
    )
    return parser


def build_rename_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe rename",
        description=(
            "Rename machine speaker labels to speaker names on an existing "
            "transcript. The .json source of truth is not modified; the "
            "human-facing .txt and .srt are rewritten from it, and the "
            "names persist in a speaker-name sidecar. No transcription or "
            "diarization is re-run."
        ),
    )
    parser.add_argument(
        "recording", help="path to the recording the transcript belongs to"
    )
    parser.add_argument(
        "renames",
        metavar="LABEL=NAME",
        nargs="+",
        help="speaker label(s) to rename, e.g. SPEAKER_00=Tim",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help="the transcript artifacts live here instead of next to the input",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == [RENAME_SUBCOMMAND]:
        return _main_rename(argv[1:])
    return _main_transcribe(argv)


def _enable_first_run_download() -> None:
    """The one-time first-run opt-out, tied to the ``--download-models`` flag.

    huggingface_hub reads ``HF_HUB_OFFLINE`` once, at its own import, so
    this must run before anything imports the hub — which is why the
    pipeline (and through it ``asr`` → ``mlx_whisper`` →
    ``huggingface_hub``) is imported lazily, after this. The allowance is
    tied to the explicit flag, never to an ambient env value; the rest of
    the contract is still enforced by ``privacy.verify()``.
    """
    os.environ["HF_HUB_OFFLINE"] = "0"


def _main_transcribe(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)

    # The first-run opt-out must be in the environment BEFORE anything
    # imports huggingface_hub (it reads HF_HUB_OFFLINE once, at its own
    # import) — hence the lazy pipeline import below.
    if args.download_models:
        _enable_first_run_download()

    try:
        # Lazy: importing the pipeline pulls in asr → mlx_whisper →
        # huggingface_hub, so this follows the flag step above — and it
        # comes first in the block so the except clause below can name
        # the pipeline's errors.
        from transcriber import pipeline

        # Enforced before any real work: the contract must be in force,
        # and ffmpeg must be present for both extraction and diarization.
        privacy.verify(download_models=args.download_models)
        ffmpeg.find_ffmpeg()
        pipeline.transcribe_recording(
            args.recording,
            num_speakers=args.speakers,
            language=args.language,
            force=args.force,
            output_dir=args.output_dir,
            keep_wav=args.keep_wav,
        )
    except (
        privacy.PrivacyViolation,
        ffmpeg.FFmpegNotFound,
        pipeline.OutputExistsError,
        audio.AudioExtractionError,
    ) as exc:
        # Expected failures get a clean one-line report, not a traceback.
        print(f"transcribe: {exc}", file=sys.stderr)
        return 1
    return 0


def _main_rename(argv: list[str]) -> int:
    args = build_rename_parser().parse_args(argv)

    # No privacy.verify() here on purpose: the rename operation loads no
    # model and touches no network — it is pure JSON/string work — so
    # there is no privacy surface for it to enforce.
    try:
        # Lazy for the same reason as in _main_transcribe: the CLI module
        # must not pull the hub in before the commands can act.
        from transcriber import pipeline

        txt, srt, transcript_json = pipeline.artifact_paths(
            args.recording, args.output_dir
        )
        rename.rename_speakers(txt, srt, transcript_json, args.renames)
    except rename.RenameError as exc:
        # Expected failures get a clean one-line report, not a traceback.
        print(f"transcribe: {exc}", file=sys.stderr)
        return 1
    return 0