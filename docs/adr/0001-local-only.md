# Everything runs locally; no audio leaves the machine

The recording may be a private conversation, and the user's first requirement is that it never leaves the computer. We therefore transcribe and diarize entirely on the Mac, and we make "no audio leaves the machine" an explicit, enforced contract rather than a side effect: pyannote's telemetry is disabled by setting `PYANNOTE_METRICS_ENABLED=0` *before importing pyannote* (it is on by default and sends file duration and speaker counts to `otel.pyannote.ai`); we use the locally-hosted `pyannote/speaker-diarization-community-1` pipeline, never `precision-2`, which shares the same API but processes audio on pyannoteAI's servers; and after the models are cached we run with `HF_HUB_OFFLINE=1`.

**Considered options:** online ASR services and Word's online transcription (rejected — the audio would leave the machine); pyannote `precision-2` (rejected — server-processed despite the same API).

**Consequence:** a first run needs a one-time Hugging Face token for the gated community-1 model, but thereafter the tool is fully offline and network-independent. The telemetry-off and offline settings are load-bearing and must not be "cleaned up."
