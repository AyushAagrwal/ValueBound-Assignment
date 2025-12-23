# Architecture

Overview of how the system is put together.

## High Level Flow

```
Video Input → Audio Extraction → Transcription → Merge with Visual Analysis → Output
                                       ↑
              Frame Extraction → VLLM Analysis
```

## Components

### main.py
Entry point. Handles CLI args, loads config, and kicks off the pipeline.

### pipeline.py
The main orchestrator. Runs each step in order:
1. Extract audio from video
2. Send audio to transcription API
3. Run speaker diarization (if enabled)
4. Extract frames from video
5. Send frames to VLLM for emotion analysis
6. Analyze audio for pitch/pace/volume
7. Merge everything together
8. Format and save output

### transcription.py
Handles speech-to-text. Supports both Gemini and OpenAI Whisper.

For Gemini, we upload the audio file and ask it to transcribe with timestamps.

### vllm_analyzer.py
Sends video frames to Gemini Vision API with a prompt asking for:
- Emotion classification
- Facial expression description
- Body language notes
- Any reactions

Processes frames in batches of 5 to avoid rate limits.

### speaker_diarization.py
Uses pyannote.audio to detect who's speaking when. Maps speakers to "Speaker 1", "Speaker 2", etc.

Note: Needs HuggingFace token and model license acceptance.

### audio_analyzer.py
Uses librosa to extract:
- Pitch (in Hz)
- Speaking pace (words per minute estimate)
- Volume (in dB)
- Energy levels

Pretty straightforward signal processing stuff.

### video_processor.py
Handles video file operations:
- Extract audio track as WAV
- Extract frames at specified intervals
- Cleanup temp files

Uses moviepy for video, opencv for frames.

### transcript_formatter.py
Takes the merged data and outputs in different formats:
- Plain text with metadata
- JSON (structured)
- SRT (subtitle format)

## Config

Everything configurable is in `config/config.yaml`:
- Which models to use
- Frame extraction interval
- Speaker detection settings
- Output preferences

## Data Flow

```
Video (MP4)
    ↓
┌───────────────┐
│ VideoProcessor│ → audio.wav, frames/*.jpg
└───────────────┘
    ↓
┌───────────────┐
│ Transcription │ → {text, timestamps, segments}
└───────────────┘
    ↓
┌───────────────┐
│ Diarization   │ → {speaker labels}
└───────────────┘
    ↓
┌───────────────┐
│ AudioAnalyzer │ → {pitch, pace, volume}
└───────────────┘
    ↓
┌───────────────┐
│ VLLMAnalyzer  │ → {emotion, expression, reactions}
└───────────────┘
    ↓
┌───────────────┐
│ Pipeline      │ → Merge all data
└───────────────┘
    ↓
┌───────────────┐
│ Formatter     │ → transcript.txt, .json, .srt
└───────────────┘
```

## Notes

- Each component is pretty independent - you can swap out providers easily
- Error handling tries to continue even if one component fails
- Temp files get cleaned up automatically at the end
