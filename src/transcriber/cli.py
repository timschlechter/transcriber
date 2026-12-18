"""Thin CLI: parses arguments and delegates to the pipeline (ticket 06).

The pipeline (ticket 06) owns the model-backed stages, the merge and all
file I/O; this entrypoint only parses arguments, enforces the environment
contract, and delegates. The run summary the pipeline prints is the
user-facing result of a successful run.

Import order is load-bearing: importing the ``transcriber`` package wires
the privacy contract (ADR-0001) before anything heavy loads.
"""

from __future__ import annotations

import argparse
import sys

from transcriber import audio, ffmpeg, pipeline, privacy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description=(
            "Transcribe a recording with speaker labels, entirely on this "
            "machine — no audio leaves the Mac."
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Enforced before any real work: the contract must be in force, and
    # ffmpeg must be present for both extraction and diarization.
    try:
        privacy.verify()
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