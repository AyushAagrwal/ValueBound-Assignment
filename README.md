# Video Transcription System

A video call transcription tool that extracts speech and adds emotional/tonal metadata using AI.

Built this as a learning project to explore how Gemini's vision API can analyze video calls beyond just text.

## What it does

- Transcribes speech from video files
- Detects emotions from facial expressions (using VLLM)
- Analyzes voice tone, pitch, and speaking pace
- Identifies different speakers in conversation
- Outputs to TXT, JSON, and SRT formats

## Getting Started

### Prerequisites

- Python 3.10+
- Gemini API key (free tier works)
- HuggingFace token (for speaker detection)

### Installation

```bash
# Clone and setup
git clone <your-repo>
cd video_transcription_system

# Install dependencies
pip install -r requirements.txt

# Setup environment
cp .env.example .env
# Add your API keys to .env
```

### Basic Usage

```bash
# Simple run
python main.py --video your_video.mp4 --output results

# Skip speaker detection (faster)
python main.py --video video.mp4 --output results --no-diarization

# Use OpenAI instead of Gemini
python main.py --video video.mp4 --provider openai
```

## Project Structure

```
├── main.py                 # CLI entry point
├── requirements.txt
├── config/
│   └── config.yaml         # Settings
├── src/
│   ├── pipeline.py         # Main processing flow
│   ├── transcription.py    # Speech to text
│   ├── vllm_analyzer.py    # Emotion detection
│   ├── audio_analyzer.py   # Voice analysis
│   ├── speaker_diarization.py
│   └── video_processor.py
├── docs/                   # Documentation
└── demo_output/            # Sample outputs
```

## Sample Output

```
[00:00:00] Speaker 1: "We are four members including myself."
[Emotion: Neutral, Tone: Confident, Pitch: High]

[00:00:04] Speaker 2: "How much you rate yourself out of 10?"
[Emotion: Curious, Tone: Inquisitive]
```

Check `demo_output/` for full examples.

## How it works

1. **Audio extraction** - Pulls audio track from video using moviepy
2. **Transcription** - Sends audio to Gemini/Whisper API
3. **Frame extraction** - Grabs video frames at 1-second intervals
4. **Emotion analysis** - VLLM analyzes frames for facial expressions
5. **Voice analysis** - Librosa computes pitch, pace, volume
6. **Merge & format** - Combines all data into final output

## Configuration

Edit `config/config.yaml` for:
- Model selection
- Frame extraction rate
- Output format preferences

## Known Issues / TODO

- [ ] Rate limiting on free Gemini tier (5 req/min)
- [ ] Speaker detection can miss speakers in short clips
- [ ] Some frames don't get emotion data if API quota exceeded

## API Keys

Get them from:
- **Gemini**: https://aistudio.google.com/
- **HuggingFace**: https://huggingface.co/settings/tokens
- **OpenAI** (optional): https://platform.openai.com/

## Tech Stack

- Python, Gemini API, pyannote.audio, librosa, moviepy

## License

MIT
