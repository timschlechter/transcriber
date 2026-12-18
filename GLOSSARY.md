# Transcriber

Turns a video or audio recording into a transcript that shows who said what, entirely on the user's Mac. This is the shared vocabulary for that pipeline.

## Language

**recording**:
The source file a user transcribes — an MP4/MOV video, or an audio file.
_Avoid_: input, media, file, source (too generic)

**intermediate WAV**:
The 16 kHz, single-channel audio extracted from a recording, which the models consume. Ephemeral unless explicitly kept.
_Avoid_: audio, wav (without context)

**word**:
The smallest unit Whisper produces: a token of text with a start and end time.
_Avoid_: token, term

**segment**:
A run of words that Whisper emits together as one unit.
_Avoid_: turn, sentence, chunk (a segment is a Whisper construct, not a speaker turn)

**diarization turn**:
A time span from pyannote's *exclusive* diarization assigned to exactly one speaker, with no overlaps. The raw "who speaks when" output.
_Avoid_: turn, utterance, speaker segment (it is a diarizer's output, not a finished transcript line)

**utterance**:
The finished, human-facing unit of a transcript: the maximal run of consecutive words spoken by a single diarization turn. The output of the merge.
_Avoid_: line, sentence, turn, segment

**speaker label**:
The machine id pyannote gives a voice (e.g. `SPEAKER_00`), stable within a run but meaningless across runs.
_Avoid_: speaker, name, id

**speaker name**:
A human-readable name a user maps onto a speaker label, for reading the transcript.
_Avoid_: speaker, label

**diarization**:
The task of deciding which speaker is talking at each moment.
_Avoid_: speaker recognition (the latter implies identifying a known person; here we only cluster voices)

**hallucination**:
Text Whisper produces that has no corresponding sound in the audio — common around silence and music.
_Avoid_: noise, error
