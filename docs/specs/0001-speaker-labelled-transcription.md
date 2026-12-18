# Spec: Speaker-labelled transcription on macOS

## Problem Statement

Tim has a video recording (first case: an MP4) and wants a transcript that shows **who said what**. He has hard constraints:

- The recording may be a private conversation and must **never leave the computer** — no cloud transcription.
- **Speakers must be told apart.**
- It must **work well for Dutch**.
- It must be **fast on his Mac**, i.e. it must use the GPU.
- It must be **isolated** from the rest of the system in a `uv`-managed Python environment in the project folder.

He also has to keep using a machine that is *not* pre-provisioned for this: no `ffmpeg`, no cached models, a system Python that is newer than the heavy ML libraries expect, and no way to verify, by inspection alone, that the acceptance clip is actually Dutch with multiple speakers.

## Solution

A command-line tool that, given a recording, extracts its audio, transcribes it with word-level timestamps, determines who speaks when, merges the two on time, and writes a human-readable transcript (and machine-readable variants) showing each speaker's turns — all on the Mac, all locally. The tool is fast because transcription runs on the GPU via MLX and diarization runs on the GPU via torch's MPS backend. After a one-time model download, it runs fully offline.

The finished product is, per run:
- a **transcript** a person can read (a `.txt` with speaker and timestamp per **utterance**),
- a subtitle file (a `.srt` with speaker labels),
- a machine-readable source of truth (a `.json` with **words**, their times, and the assigned **speaker**),
- an optional **speaker name** map so arbitrary `SPEAKER_xx` labels can be renamed without re-running anything expensive.

## User Stories

1. As Tim, I want to run a single command on a recording and get back a transcript showing who said what, so that I don't have to listen back through the whole recording.
2. As Tim, I want the recording to never leave my computer, so that a private conversation is not sent to any cloud service.
3. As Tim, I want the diarizer's telemetry disabled, so that even file duration and speaker counts are not phoned home to a third party.
4. As Tim, I want the diarization to use a locally-hosted model and not a server-processed pipeline, so that the audio is analysed on my own machine even though a server-processed variant exposes the same API.
5. As Tim, I want the tool to run offline after the models are downloaded, so that it works with no network and demonstrably cannot reach the internet.
6. As Tim, I want transcription and diarization to run on my Mac's GPU, so that a short clip finishes in seconds-to-minutes rather than hours.
7. As Tim, I want good Dutch transcription quality, so that spoken Dutch is rendered accurately.
8. As Tim, I want speakers told apart automatically with machine labels, so that a multi-person recording is readable without me labelling it by hand.
9. As Tim, I want to optionally tell the tool the number of speakers, so that diarization is more accurate when I already know it.
10. As Tim, I want the tool to behave sensibly when I do *not* know the speaker count, so that I can transcribe an arbitrary recording.
11. As Tim, I want to rename a `SPEAKER_xx` label to a real name without re-transcribing, so that I can make a transcript human-readable without redoing the expensive run.
12. As Tim, I want a human-readable `.txt` transcript with the speaker and a timestamp per utterance, so that I can read who said what and when.
13. As Tim, I want a `.srt` subtitle file with speaker labels, so that I can use the transcript as subtitles or feed it to other tools.
14. As Tim, I want a `.json` with word-level times and the assigned speaker, so that I have a machine-readable source of truth and can post-process or rename without re-running.
15. As Tim, I want output written next to the input and never to silently overwrite an existing file, so that I never lose a previous transcript.
16. As Tim, I want explicit ways to override the default (force an overwrite, choose an output directory), so that the tool fits my workflow.
17. As Tim, I want the tool to extract 16 kHz mono audio from the recording itself, so that I don't have to pre-prepare a separate audio file.
18. As Tim, I want that intermediate audio cleaned up by default and kept only when I ask, so that I'm not left with large temporary files.
19. As Tim, I want the language to default to Dutch but be overridable, so that the same tool handles other languages later.
20. As Tim, I want the run to print a short summary (duration, number of speakers, number of utterances, elapsed time), so that I know it worked and how long it took.
21. As Tim, I want to read through the transcript to catch invented text, so that a hallucination around silence or music does not silently enter the record.
22. As a maintainer or future reader, I want the merge logic isolated as a pure, model-free, unit-testable function, so that the trickiest timing logic can be verified without running the heavy models.
23. As a maintainer, I want the merge's edge cases covered by tests — a word straddling a turn boundary, a word outside every turn, a speaker change inside one segment, a word overlapping two turns, and adjacent words from different speakers — so that the merge is robust and stays robust.
24. As a maintainer, I want the project isolated in a `uv`-managed environment with a pinned Python, so that the heavy dependencies do not collide with the system.
25. As Tim, I want the tool usable from a consistent command line, so that I can script it and call it the same way every time.
26. As Tim, I want speaker recognition to degrade gracefully when voices are similar, overlap, or are hard to separate, so that the tool still produces a usable transcript (better when I pass the speaker count).
27. As a maintainer, I want a glossary and decision records, so that the deliberate choices (local-only, mlx+pyannote, per-word merge) are documented and are not later "fixed" away.
28. As Tim, I want the tool to accept a video and an audio file alike, so that the same command handles either once audio extraction succeeds.
29. As Tim, I want a first run to download its models with a one-time token, and every later run to need no network, so that setup is a one-time step.
30. As a maintainer, I want the privacy-critical settings (telemetry off, offline mode, locally-hosted pipeline) to be impossible to lose, so that the "nothing leaves the machine" contract holds even after refactoring.

## Implementation Decisions

**Pipeline, in order.** A recording is first reduced to its **intermediate WAV**: audio extracted to 16 kHz, single channel. That WAV is transcribed with `mlx-whisper` requesting word-level timestamps and the language (default Dutch), and configured to reduce **hallucination** by not conditioning on previous text. In parallel or after, the same audio is diarized with pyannote's `community-1` pipeline on the GPU via torch's MPS backend, using its *exclusive* diarization output (no overlapping turns) rather than the overlapping variant. A **merge** step joins words to diarization turns on time, and the result is rendered to the three artifacts.

**Module shape.** Three layers with a clean boundary between them. A **pure assembly/merge module** takes the transcriber's words and the diarizer's turns plus options and returns the **utterances** and their text renderings; it imports no models and does no file I/O. A **pipeline module** owns the heavy, model-backed stages and the I/O, and reaches the pure module across the boundary described in *Testing Decisions*. A **thin CLI** parses arguments and delegates.

**Merge algorithm.** Each **word** is assigned to the **diarization turn** that overlaps it the most; when no turn overlaps the word, the nearest turn is used (nearer midpoint wins; on a tie, the later turn). Consecutive words assigned to the same speaker are grouped into one **utterance**. This is per word, not per **segment**, for the reason recorded in the merge-per-word decision.

**Privacy contract (load-bearing).** pyannote's telemetry is disabled by setting `PYANNOTE_METRICS_ENABLED=0` *before* pyannote is imported, because it is on by default. The locally-hosted `community-1` pipeline is used, never `precision-2`. After the models are cached, runs use `HF_HUB_OFFLINE=1`. These are enforced settings, not defaults to be re-considered.

**Model choice.** Transcription starts at `mlx-community/whisper-large-v3-turbo`; `whisper-large-v3-mlx` is the manual fallback if Dutch quality disappoints. Speaker diarization uses `pyannote/speaker-diarization-community-1` (gated, CC-BY-4.0). The default Whisper model is not used (the package defaults to a tiny model).

**Speaker naming.** Machine **speaker labels** are the source of truth in the `.json` artifact. A separate sidecar maps labels to **speaker names**, and a rename operation rewrites only the human-facing artifacts (`.txt`, `.srt`) from the `.json`, never re-running transcription.

**Output contract.** Three artifacts next to the input: a `.txt` with speaker and timestamp per utterance, a `.srt` with speaker labels, and a `.json` with words, times, and assigned speakers. An existing target is an error unless the user forces an overwrite. The user may choose an output directory. The intermediate WAV is deleted by default and kept only on request.

**Compute environment.** A `uv`-managed environment in the project folder, Python pinned to 3.12 (the system Python is newer than the heavy ML wheels expect and the user wants isolation). Dependencies include `mlx-whisper`, `pyannote-audio`, `torch` (MPS-enabled), and a dependency on `ffmpeg` being on the PATH.

**Degrade paths.** If the audio codec path into pyannote fails to load, pyannote is given an in-memory waveform tensor with its sample rate instead of a file path. If an operation is unsupported on the GPU, the MPS fallback is enabled first, then pyannote alone is moved to the CPU.

**Hallucination handling.** Transcription is configured not to condition on previous text; a silence-based hallucination threshold may be added if repeats persist; and a human read-through is the real safety net, because no flag fully removes invented text.

**Version control.** When the project is placed under version control, recordings and generated transcripts are ignored.

## Testing Decisions

**What a good test is.** Tests assert external behavior of a unit given fixed inputs and never touch its internals. The single most valuable test target is **model-free**: it must not import the transcription or diarization models and must not touch the network, so the trickiest logic (the merge) is verifiable in milliseconds.

**The seam (one).** The boundary between the pipeline and the pure assembly module is the seam: the pipeline depends on the assembly module through an injected interface that returns the transcriber's **words** and the diarizer's **turns**. By injecting fixed words and turns (no models, no I/O), the entire non-I/O behavior — the merge *and* the text rendering of the three artifacts — is exercised through that one seam. The model-backed stages and the file I/O live *outside* the seam and are not unit-tested; they are covered instead by a separate, model-dependent **smoke run** on the provided short recording, which also doubles as the acceptance test for a readable transcript and for recording the run time.

**The merge test set.** At minimum, and per the acceptance criteria: a word that straddles a turn boundary; a word outside every turn (nearest-turn fallback); a speaker change inside a single segment; a word overlapping two turns (max-overlap tie-break); and adjacent words from different speakers splitting into two utterances. Tests live under a `tests/` directory and use `pytest`.

**Prior art.** None — the repository is greenfield; these are the first tests.

**Out of the test seam.** GPU availability, model download, ffmpeg, and the real audio are not unit-tested; they are validated by the smoke run on the provided recording.

## Out of Scope

- Summarising, translating, or running question-answering over a finished transcript (a later Ollama use case, explicitly parked by the handoff).
- Handling overlapping speech beyond the exclusive diarization output — overlaps are resolved to a single speaker by the merge, not represented as simultaneous speech.
- A richer speaker-naming UI beyond the sidecar map plus a rename operation.
- A graphical interface, batch processing, or many-input handling.
- Automatic selection of the better Dutch model; the fallback is a manual decision.
- Optimising for very long, multi-hour recordings.

## Further Notes

- The provided acceptance clip is a short (~101 s) MP4 with a stereo audio stream; it was confirmed extractable to 16 kHz mono. Its language and speaker count cannot be verified by inspection and only resolve at run time — if it turns out to be single-speaker or non-Dutch, it remains a useful smoke test but is not the full acceptance.
- Speed and Dutch quality on this Mac are unmeasured; the first runs establish the baseline.
- The telemetry-off and offline settings are the crux of the "nothing leaves the machine" contract and are the most likely casualty of a future "cleanup"; the decision record exists to prevent that.
- This document is a local copy of the spec. It should be published to the project's issue tracker with the `ready-for-agent` triage label once the issue tracker and triage vocabulary are set up (run `/setup-matt-pocock-skills`), which is not yet configured in this project.
