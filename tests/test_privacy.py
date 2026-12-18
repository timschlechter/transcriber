"""The privacy contract (ADR-0001) is wired at import time and enforced.

Model-free and network-free by design: these tests only exercise the
environment wiring, never pyannote, mlx or the hub.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

from transcriber import privacy

#: Env vars the contract owns; stripped so subprocesses start from a
#: known-clean state and the wiring is what puts them there.
_CONTRACT_VARS = (
    "PYANNOTE_METRICS_ENABLED",
    "HF_HUB_OFFLINE",
    "HF_HUB_DISABLE_TELEMETRY",
)


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in _CONTRACT_VARS:
        env.pop(key, None)
    return env


def _run_fresh(code: str) -> subprocess.CompletedProcess[str]:
    """Run code in a fresh interpreter so import-time wiring is observable."""
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_clean_env(),
        check=False,  # callers assert the returncode and inspect stderr
    )


def test_importing_transcriber_disables_pyannote_telemetry():
    result = _run_fresh(
        "import os, transcriber; "
        "assert os.environ['PYANNOTE_METRICS_ENABLED'] == '0', "
        "os.environ.get('PYANNOTE_METRICS_ENABLED')"
    )
    assert result.returncode == 0, result.stderr


def test_importing_transcriber_wires_offline_mode():
    result = _run_fresh(
        "import os, transcriber; "
        "assert os.environ.get('HF_HUB_OFFLINE') == '1', "
        "os.environ.get('HF_HUB_OFFLINE')"
    )
    assert result.returncode == 0, result.stderr


def test_importing_transcriber_disables_huggingface_hub_telemetry():
    # huggingface_hub telemetry is on by default; both mlx-whisper and
    # pyannote depend on it, so the local-only contract covers it too.
    result = _run_fresh(
        "import os, transcriber; "
        "assert os.environ.get('HF_HUB_DISABLE_TELEMETRY') == '1', "
        "os.environ.get('HF_HUB_DISABLE_TELEMETRY')"
    )
    assert result.returncode == 0, result.stderr


def test_telemetry_is_forced_even_when_ambient_value_is_hostile(monkeypatch):
    # ADR-0001: enforced settings, not defaults — an ambient '1' must not win.
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "0")
    importlib.reload(privacy)
    assert os.environ["PYANNOTE_METRICS_ENABLED"] == "0"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"


def test_verify_passes_without_models_or_network():
    enforced = privacy.verify()
    assert enforced["PYANNOTE_METRICS_ENABLED"] == "0"
    assert enforced["HF_HUB_OFFLINE"] == "1"
    assert enforced["HF_HUB_DISABLE_TELEMETRY"] == "1"