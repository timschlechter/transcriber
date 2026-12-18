"""The local-only privacy contract (ADR-0001). Load-bearing — do not remove.

The recording must never leave this machine. These settings are wired at
import time of the ``transcriber`` package — *before* pyannote (or anything
else heavy) can be imported — so a later refactor cannot silently lose them:

- ``PYANNOTE_METRICS_ENABLED=0``: pyannote telemetry is on by default and
  phones file duration and speaker counts to otel.pyannote.ai. It is forced
  here unconditionally; an ambient value in the environment never wins,
  because this is an enforced contract, not a default to re-consider.
- ``HF_HUB_OFFLINE=1``: once the models are cached the tool runs fully
  offline. It is set by default; the one-time first-run model download
  (the gated community-1 pipeline, deferred to the first-run ticket) is
  opted into *explicitly*, with the CLI's ``--download-models`` flag: the
  CLI puts ``HF_HUB_OFFLINE=0`` in the environment before anything imports
  huggingface_hub, and ``verify()`` permits it only through an allowance
  tied to that flag — never to an ambient env value. An exported
  ``HF_HUB_OFFLINE=0`` without the flag is still refused.
- ``HF_HUB_DISABLE_TELEMETRY=1``: huggingface_hub telemetry is on by
  default, and both mlx-whisper and pyannote depend on it. Forced here for
  the same reason as pyannote's: nothing leaves the machine.

The locally-hosted ``pyannote/speaker-diarization-community-1`` pipeline is
the only pipeline this project may load. ``precision-2`` shares its API but
processes audio on pyannoteAI's servers, and is banned (ADR-0001).
"""

from __future__ import annotations

import os

# Forced, not defaulted: an ambient value is never honoured.
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# Offline by default. The one-time model download opts in explicitly, via
# the CLI's --download-models flag (see verify's download_models allowance)
# — never via an ambient env value.
os.environ.setdefault("HF_HUB_OFFLINE", "1")


class PrivacyViolation(RuntimeError):
    """Raised when the local-only contract is not in force."""


def verify(*, download_models: bool = False) -> dict[str, str]:
    """Check the contract is in force; return the enforced settings.

    Model-free and network-free: never imports pyannote or touches the hub,
    so it is safe to run anywhere — import time, CLI start-up or CI — without
    downloading anything.

    ``download_models`` is the explicit first-run allowance, tied to the
    CLI's ``--download-models`` flag — never to an ambient env value: with
    it ``HF_HUB_OFFLINE=0`` is permitted for the one-time model download.
    Without it the offline setting is strict — even an exported
    ``HF_HUB_OFFLINE=0`` is refused, the message pointing at the flag. The
    telemetry settings are enforced in both directions.
    """
    enforced = {
        "PYANNOTE_METRICS_ENABLED": os.environ.get("PYANNOTE_METRICS_ENABLED"),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "HF_HUB_DISABLE_TELEMETRY": os.environ.get("HF_HUB_DISABLE_TELEMETRY"),
    }
    problems = []
    if enforced["PYANNOTE_METRICS_ENABLED"] != "0":
        problems.append(
            "PYANNOTE_METRICS_ENABLED is not '0': pyannote telemetry would "
            "phone home to otel.pyannote.ai (ADR-0001)"
        )
    if enforced["HF_HUB_DISABLE_TELEMETRY"] != "1":
        problems.append(
            "HF_HUB_DISABLE_TELEMETRY is not '1': huggingface_hub telemetry "
            "would phone home (ADR-0001)"
        )
    if download_models:
        # The allowance: the one-time download step is online by design;
        # only an explicit '0' (the flag's own value) or '1' (still
        # offline) is a coherent state — anything else is a violation.
        if enforced["HF_HUB_OFFLINE"] not in ("0", "1"):
            problems.append(
                "HF_HUB_OFFLINE is not '0' or '1': the download allowance "
                "(--download-models) expects an explicit value (ADR-0001)"
            )
    elif enforced["HF_HUB_OFFLINE"] != "1":
        problems.append(
            "HF_HUB_OFFLINE is not '1': the tool would run online "
            "(ADR-0001) — the one-time model download must be opted into "
            "explicitly with --download-models"
        )
    if problems:
        raise PrivacyViolation("; ".join(problems))
    return enforced