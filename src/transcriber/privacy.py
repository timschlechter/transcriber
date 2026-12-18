"""The local-only privacy contract (ADR-0001). Load-bearing — do not remove.

The recording must never leave this machine. These settings are wired at
import time of the ``transcriber`` package — *before* pyannote (or anything
else heavy) can be imported — so a later refactor cannot silently lose them:

- ``PYANNOTE_METRICS_ENABLED=0``: pyannote telemetry is on by default and
  phones file duration and speaker counts to otel.pyannote.ai. It is forced
  here unconditionally; an ambient value in the environment never wins,
  because this is an enforced contract, not a default to re-consider.
- ``HF_HUB_OFFLINE=1``: once the models are cached the tool runs fully
  offline. It is set by default; the one-time first-run model download (the
  gated community-1 pipeline, deferred to the first-run ticket) opts out by
  exporting ``HF_HUB_OFFLINE=0`` for that single step.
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

# Offline by default; explicit opt-out for the one-time model download.
os.environ.setdefault("HF_HUB_OFFLINE", "1")


class PrivacyViolation(RuntimeError):
    """Raised when the local-only contract is not in force."""


def verify() -> dict[str, str]:
    """Check the contract is in force; return the enforced settings.

    Model-free and network-free: never imports pyannote or touches the hub,
    so it is safe to run anywhere — import time, CLI start-up or CI — without
    downloading anything.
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
    if enforced["HF_HUB_OFFLINE"] != "1":
        problems.append(
            "HF_HUB_OFFLINE is not '1': the tool would run online "
            "(ADR-0001)"
        )
    if problems:
        raise PrivacyViolation("; ".join(problems))
    return enforced