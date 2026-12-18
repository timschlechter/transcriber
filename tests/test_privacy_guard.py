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
   pinned to a frozen revision, and the server-processed ``precision-2``
   pipeline never appears in the project's own source;
3. the offline setting is honored — by the hub library at its import — and
   the one-time-download opt-out is the explicit ``--download-models``
   flag: with it ``HF_HUB_OFFLINE=0`` is allowed, and without it even an
   exported ``HF_HUB_OFFLINE=0`` is still refused;
4. ``privacy.verify()`` bites: it raises when the contract is broken
   in-process, so removing a wiring line fails this suite loudly instead of
   letting the contract slip away unnoticed.

The whole suite is model-free and network-free: pyannote is never really
imported (an import hook stubs it out at the observed moment), no models,
tokens or downloads are involved, and nothing touches the network.
"""

from __future__ import annotations

import os
import re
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

#: The flag-path probe, run in a fresh interpreter: the CLI's first-run
#: step lowers HF_HUB_OFFLINE *before* anything imports huggingface_hub,
#: which reads the setting once, at its own import. The probe imports the
#: CLI module first — which must stay free of the hub — then runs the flag
#: step, then imports the hub and reads the setting back.
_DOWNLOAD_FLAG_PROBE = """\
import os
from transcriber import cli

cli._enable_first_run_download()

import huggingface_hub.constants

assert not huggingface_hub.constants.HF_HUB_OFFLINE, (
    "HF_HUB_OFFLINE=0 was not in force when the hub was imported"
)
assert os.environ["PYANNOTE_METRICS_ENABLED"] == "0"
assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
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
        check=False,  # callers assert the returncode and inspect stderr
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


def test_the_pipeline_is_pinned_to_a_frozen_revision():
    # Supply-chain hardening alongside the privacy contract: pyannote
    # checkpoints are pickles (pytorch_model.bin) that pyannote itself
    # deserializes with weights_only=False — torch's weights_only=True
    # default does not guard that path — and community-1 ships no
    # safetensors. The pin is what keeps the loaded artifact from silently
    # changing: a full 40-hex-digit commit SHA, not a branch name.
    assert re.fullmatch(r"[0-9a-f]{40}", diarize.PIPELINE_REVISION)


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


def test_the_one_time_download_opt_out_is_the_flag_not_the_ambient_env(monkeypatch):
    # The one-time gated download is opted into explicitly — the CLI's
    # --download-models flag — and privacy.verify() permits HF_HUB_OFFLINE=0
    # only through that flag-tied allowance. Without it the contract stays
    # strict: even an exported HF_HUB_OFFLINE=0 is refused, the message
    # pointing at the flag. The forced telemetry settings stay in force in
    # both directions.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    enforced = privacy.verify(download_models=True)
    assert enforced["HF_HUB_OFFLINE"] == "0"
    assert enforced["PYANNOTE_METRICS_ENABLED"] == "0"
    assert enforced["HF_HUB_DISABLE_TELEMETRY"] == "1"

    with pytest.raises(privacy.PrivacyViolation) as excinfo:
        privacy.verify()
    assert "--download-models" in str(excinfo.value)


def test_the_flag_lowers_offline_mode_before_the_hub_is_imported():
    # The hub reads HF_HUB_OFFLINE once, at its own import. The flag path
    # must put HF_HUB_OFFLINE=0 in the environment before anything imports
    # the hub — which is why the CLI imports the pipeline (and through it
    # asr -> mlx_whisper -> huggingface_hub) only after acting on the
    # flag. The probe proves the env value at the hub-import moment, in a
    # fresh interpreter: no model, no network, no token.
    result = _run_fresh(_DOWNLOAD_FLAG_PROBE)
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