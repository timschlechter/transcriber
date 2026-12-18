"""Thin CLI: parses arguments and delegates to the pipeline.

The pipeline (model-backed stages, merge, output) arrives in a later ticket;
until then this entrypoint proves the environment resolves, the privacy
contract is in force and ffmpeg is detectable, then stops.

Import order is load-bearing: importing the ``transcriber`` package wires
the privacy contract (ADR-0001) before anything heavy loads.
"""

from __future__ import annotations

import argparse
import sys

from transcriber import ffmpeg, privacy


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Enforced before any real work: the contract must be in force, and
    # ffmpeg must be present for both transcription and diarization.
    privacy.verify()
    ffmpeg.find_ffmpeg()

    print(
        f"transcribe: pipeline not yet implemented — this scaffold accepts "
        f"'{args.recording}' (speakers={args.speakers}, "
        f"language={args.language}) and stops here.",
        file=sys.stderr,
    )
    return 1