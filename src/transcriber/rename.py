"""Speaker rename (ticket 07): the sidecar map and the human-artifact rewrite.

The machine **speaker labels** in the ``.json`` artifact stay the source of
truth; a **speaker name** sidecar — ``<stem>.transcript.speakers.json`` —
maps labels to the human-readable names a user chooses. The rename
operation rewrites only the human-facing ``.txt`` and ``.srt`` from the
``.json``, re-rendering across the merge seam (``transcriber.merge``) with
a name-substituted source, so the rendering logic stays in one place.

The operation is model-free and fast: it imports no stage module (nothing
transcribes or diarizes), loads no model, touches no network — it is pure
JSON and string work. The ``.json`` is never written by this module.

Naming caveat: when two machine labels are mapped onto the *same* speaker
name, adjacent turns render as one utterance — the names, not the labels,
are what the human-facing artifacts speak in. The ``.json`` keeps the
machine truth either way.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from transcriber import merge

if TYPE_CHECKING:
    # Type-only on purpose: a runtime import of the pipeline would drag
    # the model-backed stages into this model-free module.
    from transcriber.pipeline import Artifacts

SIDECAR_SUFFIX = ".speakers.json"
"""The sidecar suffix: ``<stem>.transcript`` + ``.speakers.json``.

The repo's .gitignore already ignores ``*.transcript.*``, so the sidecar —
like the artifacts it sits beside — never dirties ``git status``.
"""


class RenameError(RuntimeError):
    """Base for expected rename failures (clean one-line report, no traceback)."""


@dataclass(frozen=True)
class RenameResult:
    """What a rename operation reports."""

    names: dict[str, str]
    """The full sidecar mapping after the rename."""

    utterances: int
    """The utterances in the rewritten human-facing artifacts."""

    txt: Path
    srt: Path
    sidecar: Path


def sidecar_path(transcript_json: Path | str) -> Path:
    """The speaker-name sidecar for a transcript: ``*.transcript.speakers.json``."""
    transcript_json = Path(transcript_json)
    return transcript_json.with_name(transcript_json.stem + SIDECAR_SUFFIX)


def load_speaker_names(sidecar: Path) -> dict[str, str]:
    """The sidecar's label→name map; empty when the sidecar does not exist yet."""
    if not sidecar.exists():
        return {}
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RenameError(f"the speaker-name sidecar is not readable: {sidecar}") from exc
    if not isinstance(data, dict) or not all(
        isinstance(label, str) and isinstance(name, str)
        for label, name in data.items()
    ):
        raise RenameError(f"the speaker-name sidecar is not a label→name map: {sidecar}")
    return data


def save_speaker_names(sidecar: Path, names: Mapping[str, str]) -> None:
    """Write the sidecar: sorted keys, two-space indent, trailing newline."""
    sidecar.write_text(
        json.dumps(dict(sorted(names.items())), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _parse_renames(pairs: Sequence[str]) -> dict[str, str]:
    """Parse ``LABEL=NAME`` arguments into a mapping (last one wins)."""
    updates: dict[str, str] = {}
    for pair in pairs:
        label, separator, name = pair.partition("=")
        if not separator or not label or not name:
            raise RenameError(f"expected LABEL=NAME, got '{pair}' — e.g. SPEAKER_00=Tim")
        updates[label] = name
    return updates


def _load_entries(transcript_json: Path) -> list[dict]:
    """The ``.json`` word entries, validated to the source-of-truth shape."""
    try:
        data = json.loads(transcript_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RenameError(f"the transcript is not readable JSON: {transcript_json}") from exc
    entries = data.get("words") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not all(
        isinstance(entry, dict)
        and {"text", "start", "end", "speaker"} <= entry.keys()
        for entry in entries
    ):
        raise RenameError(
            f"the transcript is not a source of truth: {transcript_json} — "
            'expected {"words": [{text, start, end, speaker}, ...]}'
        )
    return entries


def _validate_labels(entries: Sequence[dict], updates: Mapping[str, str]) -> None:
    """Every label to rename must exist in the transcript.

    Validated before anything is written, so a refused rename changes no
    file. The error names the unknown label and the labels that exist.
    """
    known = sorted({entry["speaker"] for entry in entries})
    for label in updates:
        if label not in known:
            raise RenameError(
                f"unknown speaker label '{label}' — this transcript has: "
                + (", ".join(known) if known else "no speaker labels")
            )


class _JsonSource:
    """The merge seam's ``TranscriptSource``, reconstructed from the ``.json``.

    The ``.json`` records each word's assigned machine speaker label, so
    both the words and the turns they group into are recoverable:
    consecutive words with the same label form one turn. The turn's
    speaker is the speaker name where one is mapped, else the machine
    label — so the merge renders names while the words stay exactly as
    the source of truth recorded them.
    """

    def __init__(self, entries: Sequence[dict], names: Mapping[str, str]) -> None:
        self._entries = entries
        self._names = names

    def words(self) -> list[merge.Word]:
        return [
            merge.Word(start=entry["start"], end=entry["end"], text=entry["text"])
            for entry in self._entries
        ]

    def turns(self) -> list[merge.Turn]:
        groups: list[list[dict]] = []
        for entry in self._entries:
            if groups and groups[-1][-1]["speaker"] == entry["speaker"]:
                groups[-1].append(entry)
            else:
                groups.append([entry])
        return [
            merge.Turn(
                start=group[0]["start"],
                end=group[-1]["end"],
                speaker=self._names.get(group[0]["speaker"], group[0]["speaker"]),
            )
            for group in groups
        ]


def _format_report(
    result: RenameResult, updates: Mapping[str, str], transcript_json: Path
) -> str:
    """The operation's report: what was renamed, what was written, what was not."""
    lines = [
        f"renamed {label} to '{name}'" for label, name in updates.items()
    ]
    lines.append(f"saved speaker names: {result.sidecar.name}")
    lines.append(
        f"rewrote {result.txt.name} and {result.srt.name} from "
        f"{transcript_json.name} ({result.utterances} utterances; "
        "the .json is unchanged)"
    )
    return "\n".join(lines)


def rename_speakers(artifacts: Artifacts, pairs: Sequence[str]) -> RenameResult:
    """Apply ``LABEL=NAME`` renames to an existing transcript's artifacts.

    ``artifacts`` is the artifact triple — ``.txt``, ``.srt`` and the
    ``.json`` source of truth — as one unit (``pipeline.Artifacts``).
    Rewrites only the human-facing ``txt`` and ``srt``, re-rendered from
    the ``transcript_json`` source of truth (which is never written) with
    the speaker-name sidecar applied and persisted. Model-free and fast:
    no stage runs, no model loads, no network.
    """
    txt, srt, transcript_json = (
        Path(artifacts.txt),
        Path(artifacts.srt),
        Path(artifacts.json),
    )
    if not transcript_json.exists():
        raise RenameError(
            f"no transcript found at {transcript_json} — "
            "run 'transcribe <recording>' first to create the artifacts"
        )
    entries = _load_entries(transcript_json)
    updates = _parse_renames(pairs)
    _validate_labels(entries, updates)
    sidecar = sidecar_path(transcript_json)
    names = load_speaker_names(sidecar)
    names.update(updates)
    assembly = merge.assemble(_JsonSource(entries, names))
    txt.write_text(assembly.txt, encoding="utf-8")
    srt.write_text(assembly.srt, encoding="utf-8")
    save_speaker_names(sidecar, names)
    result = RenameResult(
        names=dict(names),
        utterances=len(assembly.utterances),
        txt=txt,
        srt=srt,
        sidecar=sidecar,
    )
    print(_format_report(result, updates, transcript_json))
    return result