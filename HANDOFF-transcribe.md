# Handoff: local transcription with speaker labels on macOS

Written 2026-12-18. Nothing has been built, installed or downloaded yet. This file is self-contained; the project folder is the folder you find it in.

## Goal

A command-line tool that turns a video or audio recording (first case: an MP4) into a transcript that shows who said what, running entirely on Tim's Mac.

## Requirements

From Tim:

- The recording does not leave the computer. No cloud transcription.
- Speakers are told apart.
- Works well for Dutch.
- Fast on this Mac, so it uses the GPU.
- Isolated from the rest of the system: a Python environment managed by `uv` in the project folder.

Follows from "does not leave the computer":

- Set `PYANNOTE_METRICS_ENABLED=0` before importing pyannote. Its telemetry is **on by default** and sends file duration and speaker counts to `otel.pyannote.ai`.
- Use pyannote's `community-1` pipeline, never `precision-2`: that one has the same API but processes audio on pyannoteAI's servers.
- After the models are downloaded, run with `HF_HUB_OFFLINE=1`.

## Chosen approach

1. `ffmpeg` extracts 16 kHz mono WAV from the input.
2. `mlx-whisper` transcribes it on the GPU, with word timestamps.
3. `pyannote.audio` determines who speaks when, on the GPU through PyTorch's MPS backend.
4. A small script merges the two on time and writes the output.

Rejected:

| Option | Why not |
| --- | --- |
| WhisperX | Runs on faster-whisper, which cannot use the Mac GPU |
| Docker | Containers on macOS have no access to the Mac GPU, which MLX needs |
| Ollama for the speech models | Meant for language models; could still summarise a finished transcript |
| Online services, Word online | The recording would leave the computer |

MacWhisper (paid app) was mentioned as a ready-made alternative. Its speaker recognition and price were not checked.

## State of the machine (checked 2026-12-18)

- Apple M5 Max, 128 GB memory, macOS 26.6.2, about 400 GB free.
- `uv` 0.13.16 and Homebrew are installed.
- `mlx-whisper` 0.4.3 is installed as a global uv tool. The project still needs it as its own dependency.
- `ffmpeg` was not found. `mlx-whisper` needs its command line, pyannote needs it through `torchcodec`.
- No Whisper model was found in the default Hugging Face cache.

## Needed from Tim

- Approval for the downloads: `ffmpeg` through Homebrew, the Python packages (including PyTorch) and the models.
- A free Hugging Face account, with the conditions accepted at <https://hf.co/pyannote/speaker-diarization-community-1>, and a read token. Tim does the login himself with `uv run hf auth login`. Keep the token out of code, git and chat.
- The path of the MP4. It has not been located: Downloads, Desktop and Documents were not readable from the previous session. A `.mov` from 2026-06-17 in `~/Movies` is the only video found, and he has not said that it is the one.

## Components

Versions are the latest on PyPI on 2026-12-18.

| Part | Version / model | Notes |
| --- | --- | --- |
| `mlx-whisper` | 0.4.3 | Default model is `whisper-tiny`, so always pass a model |
| Whisper model | `mlx-community/whisper-large-v3-turbo` | 1.6 GB, not gated. Start here |
| Larger alternative | `mlx-community/whisper-large-v3-mlx` | 3.1 GB. Compare if the Dutch text disappoints |
| `pyannote.audio` | 4.2.0 | Requires Python 3.11 or newer and torch 2.8 or newer |
| Speaker pipeline | `pyannote/speaker-diarization-community-1` | About 33 MB, gated, CC-BY-4.0 |

## Implementation notes

API sketch, not run yet:

```python
import os
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"  # before importing pyannote

import mlx_whisper
import torch
from pyannote.audio import Pipeline

result = mlx_whisper.transcribe(
    "audio.wav",
    path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
    language="nl",
    word_timestamps=True,
)  # result["segments"][i]["words"]

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
pipeline.to(torch.device("mps"))
output = pipeline("audio.wav", num_speakers=2)  # omit num_speakers when unknown
turns = output.exclusive_speaker_diarization
```

- `exclusive_speaker_diarization` is the variant meant for merging: the regular `speaker_diarization` can contain overlapping turns.
- Merge per word: give each word the speaker whose turn overlaps it most, and the nearest turn when none does. Then group consecutive words of one speaker. Merging whole Whisper segments goes wrong when the speaker changes inside a segment.
- If `torchcodec` fails to load, pass pyannote `{"waveform": <(channel, time) tensor>, "sample_rate": 16000}` instead of a path.
- If an operation is not supported on MPS, try `PYTORCH_ENABLE_MPS_FALLBACK=1`, then the CPU for pyannote only.

## Suggested interface

Proposals, not decisions by Tim:

- `uv run transcribe <file> [--speakers N] [--language nl]`
- Output next to the input, never overwriting silently: `.txt` with speaker and time per turn, `.srt` with speaker labels, `.json` with words, times and speakers.
- A way to map `SPEAKER_00` to a real name without transcribing again (the `.json` makes this possible).
- Git-ignore recordings and transcripts.

## Known risks

- Whisper can repeat sentences or invent text, mostly around silence, music and unclear speech. Options to try: `condition_on_previous_text=False` and `hallucination_silence_threshold` (needs word timestamps). The transcript needs a read-through.
- Speaker recognition gets worse with people talking over each other, similar voices or many speakers. Passing the number of speakers helps.
- Speed and Dutch quality on this Mac are unmeasured.

## Done when

1. A short clip (2 to 5 minutes, at least two speakers, Dutch) gives a readable transcript whose speaker changes match the audio. Tim judges this.
2. The full MP4 runs through, with the run time recorded.
3. It works with `HF_HUB_OFFLINE=1` and pyannote telemetry off.
4. The merge logic has unit tests that need no models: word across a turn boundary, word outside every turn, speaker change within a segment.
5. A README covers setup and usage.

## Sources

- <https://github.com/ml-explore/mlx-examples/tree/main/whisper>
- <https://github.com/pyannote/pyannote-audio>
