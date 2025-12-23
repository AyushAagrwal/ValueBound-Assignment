# Setup Guide

Step by step instructions to get this running.

## 1. Clone the repo

```bash
git clone <repo-url>
cd video_transcription_system
```

## 2. Create virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

This might take a few minutes - pyannote and torch are pretty heavy.

## 4. Get API keys

You'll need at least Gemini API key. The others are optional.

### Gemini (required)
1. Go to https://aistudio.google.com/
2. Click "Get API Key" 
3. Create new key

### HuggingFace (for speaker detection)
1. Go to https://huggingface.co/settings/tokens
2. Create access token
3. Accept the license at https://huggingface.co/pyannote/speaker-diarization-3.1

### OpenAI (optional)
Only needed if you want to use Whisper instead of Gemini.

## 5. Setup environment file

```bash
cp .env.example .env
```

Open `.env` and add your keys:
```
GEMINI_API_KEY=your_key_here
HF_TOKEN=your_token_here
OPENAI_API_KEY=optional
```

## 6. Test it

```bash
python main.py --video your_video.mp4 --output test_output
```

## Troubleshooting

**"No module named pyannote"**
- Make sure you installed requirements in the right venv

**"429 quota exceeded"**
- Free tier has limits. Wait a minute or use a different API key

**"model not found"**
- The Gemini model name might have changed. Check config.yaml

**Speaker detection not working**
- Did you accept the HuggingFace license?
- Check if HF_TOKEN is correct

## Quick test without all features

If you just want to see transcription working:

```bash
python main.py --video video.mp4 --no-diarization --no-vllm
```

This skips speaker detection and emotion analysis - good for testing if basic stuff works.
