"""The diarization stage (ticket 04): intermediate WAV → diarization turns.

The real pyannote pipeline is gated and needs a Hugging Face token, so the
first real model run belongs to the human acceptance ticket (09). These tests
stub pyannote at the system boundary — a fake pipeline injected through the
``pipeline=`` seam — and verify the stage's behaviour with no models and no
network. The fake's output uses a real ``pyannote.core.Annotation`` so the
iteration protocol the stage relies on is the real one.
"""

from __future__ import annotations

import os
import struct
import wave
from collections.abc import Mapping
from types import SimpleNamespace

import pytest
import torch
from pyannote.core import Annotation, Segment

from transcriber import diarize
from transcriber.diarize import Turn


def _write_wav(path, *, sample_rate=16000, n_frames=8000, amplitude=16384):
    """Write a small 16-bit mono PCM WAV — the shape of the intermediate WAV.

    A constant amplitude of 16384 (half of int16 full scale) normalises to
    exactly 0.5, which the in-memory waveform fallback must preserve.
    """
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(struct.pack("<h", amplitude) * n_frames)
    return path


def _diarize_output(exclusive, overlapping=()):
    """Build a DiarizeOutput stand-in with the real attribute names.

    ``exclusive`` and ``overlapping`` are lists of ``(start, end, speaker)``.
    """

    def _annotation(triples):
        annotation = Annotation()
        for start, end, speaker in triples:
            annotation[Segment(start, end)] = speaker
        return annotation

    return SimpleNamespace(
        exclusive_speaker_diarization=_annotation(exclusive),
        speaker_diarization=_annotation(overlapping),
    )


class _FakePipeline:
    """Stands in for ``pyannote.audio.Pipeline`` at the system boundary.

    Records every call — the input, the kwargs, and the value of
    ``PYTORCH_ENABLE_MPS_FALLBACK`` at call time — plus the devices passed to
    ``.to()``, so the degrade ladder is observable without models.
    """

    def __init__(self, output, failures=0, failure=None):
        self.output = output
        self._failures_left = failures
        self._failure = (
            failure if failure is not None else RuntimeError("simulated failure")
        )
        self.calls = []
        self.fallback_at_call = []
        self.devices = []

    def to(self, device):
        self.devices.append(device)
        return self

    def __call__(self, file, **kwargs):
        self.calls.append((file, kwargs))
        self.fallback_at_call.append(
            os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
        )
        if self._failures_left:
            self._failures_left -= 1
            raise self._failure
        return self.output


@pytest.fixture(autouse=True)
def _clean_mps_fallback_env():
    """Keep the degrade-path env var from leaking between tests."""
    previous = os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
    yield
    if previous is None:
        os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
    else:
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = previous


def test_diarize_returns_turns_from_the_exclusive_output(tmp_path):
    # The exclusive output is what the stage must consume: the overlapping
    # variant may contain turns that overlap in time (2.0–3.0 vs 1.5–4.0),
    # the exclusive one never does, and only the exclusive one is returned.
    output = _diarize_output(
        exclusive=[(0.0, 1.5, "SPEAKER_00"), (1.5, 4.0, "SPEAKER_01")],
        overlapping=[(0.0, 3.0, "SPEAKER_00"), (1.5, 4.0, "SPEAKER_01")],
    )
    wav = tmp_path / "intermediate.wav"
    wav.write_bytes(b"placeholder")  # never read on the happy path

    turns = diarize.diarize(wav, pipeline=_FakePipeline(output))

    assert turns == [
        Turn(start=0.0, end=1.5, speaker="SPEAKER_00"),
        Turn(start=1.5, end=4.0, speaker="SPEAKER_01"),
    ]
    assert all(isinstance(turn, Turn) for turn in turns)


def test_speaker_count_is_forwarded_when_given(tmp_path):
    # Tim optionally knows the number of speakers; passing it improves
    # accuracy, so it must reach the pipeline unchanged.
    wav = tmp_path / "intermediate.wav"
    wav.write_bytes(b"placeholder")
    pipeline = _FakePipeline(_diarize_output([(0.0, 1.0, "SPEAKER_00")]))

    diarize.diarize(wav, num_speakers=2, pipeline=pipeline)

    assert pipeline.calls[0][1] == {"num_speakers": 2}


def test_speaker_count_is_omitted_when_unknown(tmp_path):
    # When the speaker count is unknown the tool handles an arbitrary
    # recording: the kwarg is omitted entirely, not passed as None.
    wav = tmp_path / "intermediate.wav"
    wav.write_bytes(b"placeholder")
    pipeline = _FakePipeline(_diarize_output([(0.0, 1.0, "SPEAKER_00")]))

    diarize.diarize(wav, pipeline=pipeline)

    assert pipeline.calls[0][1] == {}


def test_codec_failure_falls_back_to_in_memory_waveform(tmp_path):
    # pyannote decodes a file path through torchcodec; when that fails the
    # stage must retry with an in-memory waveform tensor plus its sample
    # rate — pyannote's documented alternative — instead of the file path.
    wav = tmp_path / "intermediate.wav"
    _write_wav(wav)
    codec_error = RuntimeError(
        "torchcodec is not available. Cannot read audio file. "
        "Please install torchcodec or provide audio as a waveform dictionary: "
        "{'waveform': (channel, time) torch.Tensor, 'sample_rate': int}"
    )
    pipeline = _FakePipeline(
        _diarize_output([(0.0, 0.5, "SPEAKER_00")]),
        failures=1,
        failure=codec_error,
    )

    turns = diarize.diarize(wav, pipeline=pipeline)

    assert len(pipeline.calls) == 2
    first_input, second_input = pipeline.calls[0][0], pipeline.calls[1][0]
    assert first_input == str(wav)  # first attempt: the file path
    assert isinstance(second_input, Mapping)  # retry: in-memory waveform
    assert set(second_input) == {"waveform", "sample_rate"}
    assert second_input["sample_rate"] == 16000
    assert isinstance(second_input["waveform"], torch.Tensor)
    assert second_input["waveform"].shape == (1, 8000)  # mono, 0.5 s at 16 kHz
    # the int16 PCM written above must be normalised to [-1, 1] floats
    assert float(second_input["waveform"][0, 100]) == pytest.approx(0.5)
    # the optional speaker count is forwarded on the retry, too
    assert pipeline.calls[1][1] == {}
    assert turns == [Turn(start=0.0, end=0.5, speaker="SPEAKER_00")]


def test_unsupported_gpu_op_degrades_via_mps_fallback_then_cpu(tmp_path):
    # When an op has no MPS kernel, torch raises a RuntimeError pointing at
    # PYTORCH_ENABLE_MPS_FALLBACK. The ladder, in ticket order: enable the
    # MPS fallback env first; if the op is still unsupported, move the
    # pipeline to the CPU and retry.
    wav = tmp_path / "intermediate.wav"
    _write_wav(wav)
    gpu_error = RuntimeError(
        "The operator 'aten::index_put_' is not currently implemented for "
        "the MPS device. As a temporary fix, you can set the environment "
        "variable `PYTORCH_ENABLE_MPS_FALLBACK=1` to use the CPU as a "
        "fallback for this op."
    )
    pipeline = _FakePipeline(
        _diarize_output([(0.0, 0.5, "SPEAKER_00")]),
        failures=2,
        failure=gpu_error,
    )

    turns = diarize.diarize(wav, num_speakers=2, pipeline=pipeline)

    assert len(pipeline.calls) == 3
    # attempt 1: the file path, fallback env not yet set
    assert pipeline.calls[0][0] == str(wav)
    assert pipeline.fallback_at_call[0] is None
    # attempt 2: the file path again, MPS fallback enabled
    assert pipeline.calls[1][0] == str(wav)
    assert pipeline.fallback_at_call[1] == "1"
    # attempt 3: the pipeline was moved to the CPU
    assert pipeline.devices == [torch.device("cpu")]
    assert pipeline.calls[2][1] == {"num_speakers": 2}
    assert turns == [Turn(start=0.0, end=0.5, speaker="SPEAKER_00")]


def test_mps_fallback_env_alone_can_be_enough(tmp_path):
    # The ladder stops as soon as a step succeeds: when the MPS fallback
    # env alone resolves the unsupported op, the pipeline stays on MPS and
    # is never moved to the CPU.
    wav = tmp_path / "intermediate.wav"
    _write_wav(wav)
    gpu_error = RuntimeError(
        "The operator 'aten::index_put_' is not currently implemented for "
        "the MPS device. As a temporary fix, you can set the environment "
        "variable `PYTORCH_ENABLE_MPS_FALLBACK=1` to use the CPU as a "
        "fallback for this op."
    )
    pipeline = _FakePipeline(
        _diarize_output([(0.0, 0.5, "SPEAKER_00")]),
        failures=1,
        failure=gpu_error,
    )

    diarize.diarize(wav, pipeline=pipeline)

    assert len(pipeline.calls) == 2
    assert pipeline.fallback_at_call == [None, "1"]
    assert pipeline.devices == []


def test_load_pipeline_uses_the_locally_hosted_pipeline_on_mps(monkeypatch):
    # The loading path is the privacy-critical seam: it must load exactly
    # the locally-hosted community-1 pipeline — never the server-processed
    # variant — pinned to the frozen revision, with no HF token, and place
    # it on torch's MPS backend. pyannote.audio is faked here so no model
    # or network is touched.
    import sys
    import types

    calls = []

    class _RecordingPipeline:
        @staticmethod
        def from_pretrained(checkpoint, **kwargs):
            calls.append(("from_pretrained", checkpoint, kwargs))
            return _RecordingPipeline()

        def to(self, device):
            calls.append(("to", device))
            return self

    fake_module = types.ModuleType("pyannote.audio")
    fake_module.Pipeline = _RecordingPipeline
    monkeypatch.setitem(sys.modules, "pyannote.audio", fake_module)

    pipeline = diarize.load_pipeline()

    assert calls == [
        (
            "from_pretrained",
            "pyannote/speaker-diarization-community-1",
            {"revision": diarize.PIPELINE_REVISION},
        ),
        ("to", torch.device("mps")),
    ]
    assert pipeline is not None


def test_the_module_never_references_the_server_pipeline():
    # ADR-0001/0002 ban the server-processed pipeline: it shares the API
    # but processes audio on pyannoteAI's servers. This is an absence
    # invariant, so it is pinned at the source level: the diarization
    # module must not name it — not in a string or comment a later edit
    # could turn into a call — nor import its SDK package.
    import inspect

    source = inspect.getsource(diarize)
    assert "precision-2" not in source
    assert "pyannoteai" not in source


def test_running_the_stage_leaves_the_privacy_contract_in_force(tmp_path):
    # ADR-0001: telemetry off and offline-after-caching are enforced
    # settings, not defaults to re-consider. Running the diarization stage
    # must leave them exactly as the package wired them at import.
    wav = tmp_path / "intermediate.wav"
    _write_wav(wav)
    keys = (
        "PYANNOTE_METRICS_ENABLED",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_OFFLINE",
    )
    before = {key: os.environ.get(key) for key in keys}

    diarize.diarize(
        wav,
        pipeline=_FakePipeline(_diarize_output([(0.0, 1.0, "SPEAKER_00")])),
    )

    after = {key: os.environ.get(key) for key in keys}
    assert after == before  # the stage changed nothing
    # the two forced settings are in force in this process (privacy.py)
    assert before["PYANNOTE_METRICS_ENABLED"] == "0"
    assert before["HF_HUB_DISABLE_TELEMETRY"] == "1"