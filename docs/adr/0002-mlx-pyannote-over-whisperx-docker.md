# Use mlx-whisper and pyannote-community-1, not WhisperX or Docker

The tool must be fast on this Mac while staying local, and the Mac GPU (Apple silicon, via MLX and torch's MPS backend) is the only path to that. We transcribe with `mlx-whisper` and diarize with `pyannote.audio`'s community-1 pipeline, both on the GPU.

**Considered options:** WhisperX / faster-whisper, the "obvious" speaker-aware ASR tool, rejected because faster-whisper is CPU-only on macOS and would be far too slow; Docker, rejected because macOS containers cannot reach the Mac GPU that MLX requires; Ollama for the speech models, rejected because it targets language models (it could later summarise a finished transcript, which is out of scope here).

**Consequence:** we take pyannote's standalone diarization model rather than WhisperX's tightly integrated diarization, trading some diarization sophistication for Mac-GPU speed. Dutch quality is handled by a manual model fallback (`whisper-large-v3-turbo`, then `whisper-large-v3-mlx` if the text disappoints) rather than automatic selection.
