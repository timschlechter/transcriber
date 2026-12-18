# Merge transcription and diarization per word, not per segment

We must join Whisper's words (with word timestamps) to pyannote's diarization turns. We assign each *word* to the diarization turn that overlaps it most, fall back to the nearest turn when none overlaps, and then group consecutive same-speaker words into an utterance.

**Considered option:** merge whole Whisper segments, rejected because a single segment can straddle a speaker change, so the entire segment would be labelled with one speaker — wrong at the exact moments that matter most.

**Consequence:** the merge is correct at speaker boundaries but depends on word-level timestamps being present. The algorithm (max-overlap, nearest-turn fallback, consecutive grouping) is the trickiest logic in the system and is the target of the model-free unit tests.
