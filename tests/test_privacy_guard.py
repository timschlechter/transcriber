"""The privacy-contract guard suite (ticket 08): the "nothing leaves the
machine" contract (ADR-0001), enforced by test rather than by documentation
alone, so the load-bearing settings cannot be lost in a future cleanup or
refactor.

Where tests/test_privacy.py checks that the import-time wiring puts the
right values into the environment, this suite pins the invariants that must
survive any refactor:

1. telemetry is disabled *at the moment pyannote is imported* — pyannote
   reads ``PYANNOTE_METRICS_ENABLED`` at its own import time, so a value
   that is only correct afterwards is too late;
2. the locally-hosted ``community-1`` pipeline is what this project selects,
   and the server-processed ``precision-2`` pipeline never appears in the
   project's own source;
3. the offline setting is honored — by the hub library at its import, and by
   the documented one-time-download opt-out;
4. ``privacy.verify()`` bites: it raises when the contract is broken
   in-process, so removing a wiring line fails this suite loudly instead of
   letting the contract slip away unnoticed.

The whole suite is model-free and network-free: pyannote is never really
imported (an import hook stubs it out at the observed moment), no models,
tokens or downloads are involved, and nothing touches the network.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from transcriber import diarize, privacy

#: Env vars the privacy contract owns; stripped so subprocesses start from
#: a known-clean state and the wiring is what puts them there.
_CONTRACT_VARS = (
    "PYANNOTE_METRICS_ENABLED",
    "HF_HUB_OFFLINE",
    "HF_HUB_DISABLE_TELEMETRY",
)

#: The banned server-processed pipeline ID, assembled here so this guard
#: file does not trip its own source scan. The bare word "precision-2"
#: legitimately appears in privacy.py's docstring (which explains the ban)
#: and in tests/test_diarize.py's absence test; what must never appear in
#: the source is the full ID that would actually select the server
#: pipeline.
_BANNED_SERVER_PIPELINE = "pyannote/speaker-diarization-" + "precision-2"

# The probe program, run in a fresh interpreter: a meta-path finder stubs
# out the pyannote import — the real package is heavy and gated, and this
# guard must stay model-free — and records the privacy settings at the
# moment pyannote could be imported. The finder is installed before
# ``transcriber`` is imported, so it would also catch a regression where
# the package itself imports pyannote before the wiring runs.
_PYANNOTE_IMPORT_PROBE = """\
import importlib.abc
import importlib.machinery
import os
import sys
import types

observed = {}


class _StubLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return types.ModuleType(spec.name)

    def exec_module(self, module):
        pass


class _PyannoteProbe(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "pyannote" and not fullname.startswith("pyannote."):
            return None
        observed[fullname] = {
            "PYANNOTE_METRICS_ENABLED": os.environ.get("PYANNOTE_METRICS_ENABLED"),
            "HF_HUB_DISABLE_TELEMETRY": os.environ.get("HF_HUB_DISABLE_TELEMETRY"),
        }
        spec = importlib.machinery.ModuleSpec(fullname, _StubLoader())
        if fullname == "pyannote":
            spec.submodule_search_locations = []  # a package, so submodules resolve
        return spec


sys.meta_path.insert(0, _PyannoteProbe())

import transcriber  # noqa: E402  — the package import wires the contract
import pyannote.audio  # noqa: E402, F401  — stubbed; the probe records the moment

assert observed, "the pyannote import probe never fired"
for name, seen in observed.items():
    assert seen["PYANNOTE_METRICS_ENABLED"] == "0", (name, seen)
    assert seen["HF_HUB_DISABLE_TELEMETRY"] == "1", (name, seen)
"""


def _clean_env(**overrides: str) -> dict[str, str]:
    env = dict(os.environ)
    for key in _CONTRACT_VARS:
        env.pop(key, None)
    env.update(overrides)
    return env


def _run_fresh(code: str, **overrides: str) -> subprocess.CompletedProcess[str]:
    """Run code in a fresh interpreter so import-time wiring is observable."""
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_clean_env(**overrides),
    )


def test_pyannote_telemetry_is_off_at_the_moment_pyannote_is_imported():
    # Ticket 08 / ADR-0001: pyannote's telemetry is on by default and it
    # reads PYANNOTE_METRICS_ENABLED at its own import time — so the
    # contract must be in force *before* pyannote is imported, not merely
    # correct after the fact. The probe proves the wiring is in force at
    # that moment (together with the huggingface_hub telemetry setting,
    # which the same load-bearing lines force).
    result = _run_fresh(_PYANNOTE_IMPORT_PROBE)
    assert result.returncode == 0, result.stderr


def test_the_locally_hosted_community_1_pipeline_is_the_selected_pipeline():
    # Ticket 08 / ADR-0001: the locally-hosted community-1 pipeline is the
    # only pipeline this project may load; it is what the diarization
    # stage selects.
    assert diarize.PIPELINE_ID == "pyannote/speaker-diarization-community-1"


def test_the_server_processed_pipeline_never_appears_in_project_source():
    # Ticket 08 / ADR-0001: an absence invariant pinned at the source
    # level, scoped to the project's own source tree (src/, tests/) — the
    # server-processed pipeline legitimately exists inside the installed
    # pyannote package, but no file of this project may name it, so no
    # later edit can quietly switch the selection to it.
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for directory in ("src", "tests"):
        for path in sorted((root / directory).rglob("*.py")):
            if _BANNED_SERVER_PIPELINE in path.read_text():
                offenders.append(str(path.relative_to(root)))
    assert not offenders, (
        "ADR-0001 bans the server-processed pipeline, but it is "
        f"referenced in: {offenders}"
    )


def test_offline_mode_is_in_force_when_the_hub_is_imported():
    # Ticket 08 / ADR-0001: HF_HUB_OFFLINE must be in force by the time
    # huggingface_hub is imported — the hub reads it once, at its own
    # import time — so the tool demonstrably runs offline. Importing
    # transcriber first proves the wiring precedes the hub.
    result = _run_fresh(
        "import transcriber, huggingface_hub.constants; "
        "assert huggingface_hub.constants.HF_HUB_OFFLINE, "
        "'HF_HUB_OFFLINE was not in force when the hub was imported'"
    )
    assert result.returncode == 0, result.stderr


def test_a_deliberate_one_time_download_can_opt_out_of_offline_mode():
    # HF_HUB_OFFLINE is defaulted (setdefault), not forced: the one-time
    # gated model download opts out with HF_HUB_OFFLINE=0 for that single
    # step. The forced telemetry settings must still be in force then.
    result = _run_fresh(
        "import os, transcriber; "
        "assert os.environ['HF_HUB_OFFLINE'] == '0', "
        "os.environ.get('HF_HUB_OFFLINE'); "
        "assert os.environ['PYANNOTE_METRICS_ENABLED'] == '0'; "
        "assert os.environ['HF_HUB_DISABLE_TELEMETRY'] == '1'",
        HF_HUB_OFFLINE="0",
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("setting", "broken_value"),
    [
        ("PYANNOTE_METRICS_ENABLED", "1"),  # pyannote telemetry re-enabled
        ("HF_HUB_DISABLE_TELEMETRY", "0"),  # hub telemetry re-enabled
        ("HF_HUB_OFFLINE", "0"),  # back online
    ],
)
def test_verify_raises_when_the_contract_is_broken_in_process(
    monkeypatch, setting, broken_value
):
    # Ticket 08: the guard bites. With any single setting broken, verify()
    # must refuse to pass and name the broken setting — so a refactor that
    # quietly removes a wiring line leaves this enforcement to fail loudly
    # instead of letting the contract slip away.
    monkeypatch.setenv(setting, broken_value)
    with pytest.raises(privacy.PrivacyViolation) as excinfo:
        privacy.verify()
    assert setting in str(excinfo.value)