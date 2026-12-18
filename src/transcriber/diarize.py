"""Diarization stage: intermediate WAV → diarization turns (ticket 04).

The stage decides who speaks when, entirely on this machine (ADR-0001):
pyannote's locally-hosted ``community-1`` pipeline runs on torch's MPS
backend, and only its *exclusive* diarization output is consumed — the raw
"who speaks when" signal that the merge (ticket 05) turns into utterances.
The server-processed pipeline variant that shares this API is banned by
ADR-0001 and ADR-0002 and is never referenced here; the telemetry-off and
offline settings are wired at import time of the ``transcriber`` package
and this module never undoes them.
"""

from __future__ import annotations

import os

from transcriber.merge import Turn

#: The only pipeline this project may load: locally hosted (ADR-0001,
#: ADR-0002). The server-processed variant is banned and never used.
PIPELINE_ID = "pyannote/speaker-diarization-community-1"

#: The pipeline is pinned to a frozen commit, not tracking ``main``.
#: Supply-chain hardening: pyannote checkpoints are pickles
#: (``pytorch_model.bin``) that pyannote itself deserializes with
#: ``weights_only=False``, so torch's ``weights_only=True`` default does
#: not guard that path, and the community-1 repo offers no safetensors.
#: The pin makes the tool load a known-good artifact instead of whatever
#: the hub happens to serve. To update: review the new commit at
#: hf.co/pyannote/speaker-diarization-community-1, bump this hash, and
#: keep the guard suite green.
PIPELINE_REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"


def load_pipeline():
    """Load the locally-hosted community-1 pipeline onto the Mac's GPU.

    This is the only pipeline this project may load (ADR-0001, ADR-0002):
    the locally-hosted ``community-1`` on torch's MPS backend, with no HF
    token — the models are served from the local cache with
    ``HF_HUB_OFFLINE=1`` in force, pinned to ``PIPELINE_REVISION``. The
    one-time gated download belongs to the human first-run ticket.
    """
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(PIPELINE_ID, revision=PIPELINE_REVISION)
    return pipeline.to(torch.device("mps"))


def diarize(wav_path, num_speakers=None, *, pipeline) -> list[Turn]:
    """Diarize the intermediate WAV into exclusive diarization turns.

    ``num_speakers`` is optional: when the number of speakers is known,
    passing it improves accuracy; when it is omitted the pipeline handles
    an arbitrary recording and infers the count itself.

    ``pipeline`` is the loaded pyannote pipeline; it is injected so the
    stage can be tested with a fake at the system boundary, without models
    or network.

    If the audio codec path into pyannote fails, the file is loaded into
    memory and passed as a waveform tensor with its sample rate instead.
    If an operation is unsupported on the GPU, the MPS fallback is enabled
    first and the pipeline is moved to the CPU only if that is not enough.
    """
    speaker_kwargs = {} if num_speakers is None else {"num_speakers": num_speakers}
    try:
        output = pipeline(str(wav_path), **speaker_kwargs)
    except (OSError, RuntimeError, ValueError) as exc:
        if _unsupported_gpu_op(exc):
            output = _retry_after_gpu_degrade(pipeline, str(wav_path), speaker_kwargs)
        else:
            # The codec path failed; pyannote's documented alternative is
            # an in-memory waveform tensor with its sample rate (io.py).
            output = pipeline(_waveform(wav_path), **speaker_kwargs)
    return _turns(output)


def _unsupported_gpu_op(exc: BaseException) -> bool:
    """True when torch failed because an op has no MPS kernel.

    torch's error for such ops names the MPS device and points at
    ``PYTORCH_ENABLE_MPS_FALLBACK``; codec-path errors never mention MPS.
    """
    message = str(exc).lower()
    if "mps" not in message:
        return False
    return (
        "not implemented" in message
        or "not currently implemented" in message
        or "mps_fallback" in message
    )


def _retry_after_gpu_degrade(pipeline, file, speaker_kwargs):
    """Retry an unsupported-GPU-op failure: MPS fallback first, then CPU.

    The order is the ticket's: enable ``PYTORCH_ENABLE_MPS_FALLBACK=1`` and
    retry on the file; only if the op is still unsupported, move the
    pipeline to the CPU and retry once more.

    Caveat: torch reads ``PYTORCH_ENABLE_MPS_FALLBACK`` once, when its
    dylib is loaded (aten/src/ATen/mps/MPSFallback.mm registers the
    fallback kernel behind a ``static const`` env read at import time).
    In an already-running process the env step therefore cannot take
    effect, and the CPU move is the step that degrades — which is why
    this ladder still exists and ends there.
    """
    import torch

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    try:
        return pipeline(file, **speaker_kwargs)
    except (OSError, RuntimeError, ValueError) as exc:
        if not _unsupported_gpu_op(exc):
            raise
    # Still unsupported with the fallback enabled: move the pipeline to the
    # CPU. ``Pipeline.to`` requires a torch.device instance, not a string.
    pipeline.to(torch.device("cpu"))
    return pipeline(file, **speaker_kwargs)


def _waveform(wav_path) -> dict:
    """Load a PCM WAV into pyannote's in-memory waveform contract.

    Returns ``{"waveform": (channel, time) float tensor in [-1, 1],
    "sample_rate": int}``. Read with the standard library ``wave`` module
    rather than torchcodec — torchcodec is exactly what failed on the
    file-path attempt.
    """
    import wave

    import torch

    with wave.open(str(wav_path), "rb") as f:
        channels = f.getnchannels()
        sample_rate = f.getframerate()
        sampwidth = f.getsampwidth()
        raw = f.readframes(f.getnframes())

    if sampwidth not in (1, 2, 4):
        raise ValueError(f"unsupported WAV sample width: {sampwidth} bytes")
    # bytearray: a writable buffer, so torch does not warn about sharing.
    dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[sampwidth]
    samples = torch.frombuffer(bytearray(raw), dtype=dtype).float()
    if sampwidth == 1:
        waveform = samples / 128.0 - 1.0  # uint8 is unsigned: centre it
    elif sampwidth == 2:
        waveform = samples / 32768.0
    else:
        waveform = samples / 2147483648.0
    return {
        "waveform": waveform.reshape(channels, -1),
        "sample_rate": sample_rate,
    }


def _turns(output) -> list[Turn]:
    """Convert pyannote's exclusive diarization into ``Turn`` objects.

    ``output.exclusive_speaker_diarization`` is a ``pyannote.core.Annotation``
    whose iteration yields ``(segment, label)`` pairs in chronological order;
    the label is the speaker label (e.g. ``SPEAKER_00``).
    """
    annotation = output.exclusive_speaker_diarization
    turns = [
        Turn(start=float(segment.start), end=float(segment.end), speaker=str(label))
        for segment, label in annotation
    ]
    return sorted(turns, key=lambda turn: (turn.start, turn.end))