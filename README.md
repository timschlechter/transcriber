# Transcriber

Turns a video or audio recording into a transcript that shows **who said what** — entirely on this machine. The recording never leaves the Mac: transcription and diarization run on the local GPU (MLX and torch's MPS backend), and after a one-time model download the tool runs fully offline. Target platform: macOS on Apple Silicon.

The why behind every deliberate choice lives in the [ADRs](docs/adr/) — in particular [local-only](docs/adr/0001-local-only.md), [mlx + pyannote over WhisperX/Docker](docs/adr/0002-mlx-pyannote-over-whisperx-docker.md), and [merge per word](docs/adr/0003-merge-per-word.md). The shared vocabulary is in [GLOSSARY.md](GLOSSARY.md).

## What a run produces

Three artifacts, written next to the input by default, named after the recording's stem:

| Artifact | Content |
| --- | --- |
| `<stem>.transcript.txt` | readable transcript: speaker and timestamp per utterance |
| `<stem>.transcript.srt` | the same transcript as subtitles, with speaker labels |
| `<stem>.transcript.json` | machine-readable source of truth: every word with its times and assigned speaker label |

An existing artifact is **never silently overwritten**: a re-run refuses unless you pass `--force`. The intermediate 16 kHz mono WAV is deleted after the run unless you pass `--keep-wav`. A successful run prints a short summary (duration, speakers, utterances, elapsed time).

## Setup

### 1. Prerequisites

- macOS on Apple Silicon.
- [`uv`](https://docs.astral.sh/uv/) — manages the Python environment.
- `ffmpeg` on the PATH, via [Homebrew](https://brew.sh/): `brew install ffmpeg`. The tool checks for it at start-up and refuses to run without it.

### 2. The Python environment

The project pins **Python 3.12** (`.python-version`; `pyproject.toml` requires `>=3.12,<3.13`) — the system Python is newer than the heavy ML wheels expect, so everything is isolated in a project-local `uv` environment. From the project folder:

```sh
uv sync
```

This creates `.venv` and installs the dependencies: `mlx-whisper` (transcription on the Mac GPU), `pyannote-audio` (speaker diarization) and `torch` (MPS backend). Run everything through `uv run …`.

### 3. One-time Hugging Face token

Two models are downloaded on the first run:

| Model | Used for | Gated? |
| --- | --- | --- |
| `mlx-community/whisper-large-v3-turbo` | transcription (~1.6 GB) | no |
| `pyannote/speaker-diarization-community-1` | speaker diarization (~33 MB, CC-BY-4.0) | **yes** |

Because the diarization pipeline is gated:

1. Create a free Hugging Face account.
2. Accept its conditions at <https://hf.co/pyannote/speaker-diarization-community-1>.
3. Create a read token and log in with it: `uv run hf auth login`. Keep the token out of code, git and chat.

### 4. First run (the one-time download)

The tool is **offline by default**: importing the package sets `HF_HUB_OFFLINE=1` ([privacy.py](src/transcriber/privacy.py)). The first run downloads the models with an **explicit opt-in** — the `--download-models` flag, the only sanctioned online moment:

```sh
uv run transcribe --download-models /path/to/recording.mp4
```

The flag is the *only* way to go online: it puts `HF_HUB_OFFLINE=0` in the environment before anything imports the hub library, and the privacy check permits it solely through that flag-tied allowance. An exported `HF_HUB_OFFLINE=0` without the flag is refused with exit 1 — the contract is enforced, not ambient.

Both models are cached after this; every later run needs no network. If the Dutch text disappoints, the manual fallback model is `mlx-community/whisper-large-v3-mlx` (a deliberate switch, not automatic).

## Usage

```sh
uv run transcribe <recording> [options]
```

| Option | Meaning |
| --- | --- |
| `--speakers N` | number of speakers, if known — improves diarization |
| `--language <lang>` | transcription language (default: `nl`, Dutch) |
| `--force` | overwrite existing transcript artifacts instead of refusing |
| `--output-dir DIR` | write the artifacts here (created if missing) instead of next to the input |
| `--keep-wav` | keep the intermediate WAV instead of deleting it after the run |
| `--download-models` | one-time first run: go online to download the models (the only sanctioned online moment) |

Example:

```sh
uv run transcribe ~/Movies/interview.mp4 --speakers 2 --language nl
```

### Renaming speakers

Machine labels like `SPEAKER_00` are meaningless to read, so a rename maps them to real names without re-transcribing:

```sh
uv run transcribe rename <recording> SPEAKER_00=Tim SPEAKER_01=Anna [--output-dir DIR]
```

See [Guarantees](#guarantees) for what a rename does — and does not — touch.

## Guarantees

### Nothing leaves the machine — enforced, not just documented

The local-only contract ([ADR-0001](docs/adr/0001-local-only.md)) is wired at **import time** of the `transcriber` package, before anything heavy can load ([privacy.py](src/transcriber/privacy.py)), so a later refactor cannot silently lose it:

- `PYANNOTE_METRICS_ENABLED=0` — **forced**: pyannote telemetry is on by default and would phone file duration and speaker counts to `otel.pyannote.ai`. An ambient value in your environment never wins.
- `HF_HUB_DISABLE_TELEMETRY=1` — **forced**: huggingface_hub telemetry off for the same reason.
- `HF_HUB_OFFLINE=1` — **defaulted**: offline by default; the one-time model download opts in explicitly with the `--download-models` flag, which is the only sanctioned online moment — an exported `HF_HUB_OFFLINE=0` without the flag is refused.
- The locally-hosted `pyannote/speaker-diarization-community-1` pipeline is the only pipeline this project may load; the server-processed variant that shares its API is banned.
- The pipeline is pinned to a frozen commit (`PIPELINE_REVISION` in [diarize.py](src/transcriber/diarize.py)), not tracking `main`: pyannote checkpoints are pickles that pyannote itself deserializes with `weights_only=False` — torch's safe-load default does not guard that path — and the repo ships no safetensors, so the pin is what keeps the loaded artifact from silently changing.

These invariants are enforced by a model-free, network-free **guard test suite** ([tests/test_privacy_guard.py](tests/test_privacy_guard.py)): it proves telemetry is off at the moment pyannote is imported, that the locally-hosted pipeline is the one selected and pinned to a frozen revision, that the banned pipeline appears nowhere in project source, that offline mode is in force when the hub library imports, that `HF_HUB_OFFLINE=0` is in force before the hub imports exactly when — and only when — the `--download-models` flag is used, and that `privacy.verify()` — which the CLI calls at start-up — raises when the contract is broken.

### Speaker rename is cheap and lossless

`transcribe rename` is model-free and fast — it loads no model and touches no network:

- The `.json` (machine labels) stays the **source of truth** and is never written by a rename.
- Only the human-facing `.txt` and `.srt` are rewritten, re-rendered from the `.json`.
- Names persist in a sidecar, `<stem>.transcript.speakers.json`.
- No transcription or diarization is re-run; an unknown label is refused before any file is touched.

## Where the choices are recorded

- [ADR-0001](docs/adr/0001-local-only.md) — everything runs locally; no audio leaves the machine.
- [ADR-0002](docs/adr/0002-mlx-pyannote-over-whisperx-docker.md) — mlx-whisper + pyannote-community-1, not WhisperX or Docker.
- [ADR-0003](docs/adr/0003-merge-per-word.md) — merge transcription and diarization per word, not per segment.
- [GLOSSARY.md](GLOSSARY.md) — the shared vocabulary (recording, intermediate WAV, word, segment, diarization turn, utterance, speaker label, speaker name, …).

The privacy-critical settings above are the most likely casualty of a future "cleanup"; the ADRs and the guard suite exist to prevent that.