"""
Transcription Module
Handles audio-to-text transcription using OpenAI Whisper or Google Speech-to-Text.
"""

import os
import logging
from typing import List, Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class Transcription:
    """Handles audio transcription with word-level timestamps."""
    
    def __init__(self, provider: str = "openai", api_key: str = None, model: str = None):
        """
        Initialize transcription service.
        
        Args:
            provider: 'openai' or 'gemini'
            api_key: API key for the service
            model: Model name (optional)
        """
        self.provider = provider.lower()
        self.api_key = api_key
        self.model = model
        
        if self.provider == "openai":
            import openai
            self.client = openai.OpenAI(api_key=api_key)
            self.model = model or "whisper-1"
        elif self.provider == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self.model = model or "gemini-flash-latest"
        else:
            raise ValueError(f"Unsupported provider: {provider}")
    
    def transcribe(
        self, 
        audio_path: str,
        language: str = None,
        word_timestamps: bool = True
    ) -> Dict:
        """
        Transcribe audio file.
        
        Args:
            audio_path: Path to audio file
            language: Language code (e.g., 'en'). Auto-detect if None
            word_timestamps: Include word-level timestamps
            
        Returns:
            Dictionary with transcription and metadata
        """
        logger.info(f"Transcribing audio with {self.provider}")
        
        if self.provider == "openai":
            return self._transcribe_openai(audio_path, language, word_timestamps)
        elif self.provider == "gemini":
            return self._transcribe_gemini(audio_path, language)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def _transcribe_openai(
        self,
        audio_path: str,
        language: Optional[str],
        word_timestamps: bool
    ) -> Dict:
        """Transcribe using OpenAI Whisper API."""
        try:
            with open(audio_path, "rb") as audio_file:
                params = {
                    "model": self.model,
                    "file": audio_file,
                    "response_format": "verbose_json",
                    "timestamp_granularities": ["word", "segment"]
                }
                
                if language:
                    params["language"] = language
                
                response = self.client.audio.transcriptions.create(**params)
            
            # Parse response
            result = {
                "text": response.text,
                "language": response.language if hasattr(response, 'language') else language,
                "duration": response.duration if hasattr(response, 'duration') else 0,
                "segments": [],
                "words": []
            }
            
            # Extract segments
            if hasattr(response, 'segments'):
                for segment in response.segments:
                    result["segments"].append({
                        "start": segment['start'],
                        "end": segment['end'],
                        "text": segment['text']
                    })
            
            # Extract words with timestamps
            if word_timestamps and hasattr(response, 'words'):
                for word in response.words:
                    result["words"].append({
                        "word": word['word'],
                        "start": word['start'],
                        "end": word['end']
                    })
            
            logger.info(f"Transcription completed: {len(result['text'])} characters")
            return result
            
        except Exception as e:
            logger.error(f"OpenAI transcription error: {e}")
            raise
    
    def _transcribe_gemini(self, audio_path: str, language: Optional[str]) -> Dict:
        """Transcribe using Gemini with audio upload."""
        try:
            import google.generativeai as genai
            
            # Upload audio file
            logger.info("Uploading audio to Gemini...")
            audio_file = genai.upload_file(audio_path)
            
            # Generate transcription
            model = genai.GenerativeModel(self.model)
            
            prompt = """Transcribe this audio file. Provide:
1. The complete transcription
2. Segment-level timestamps in format [MM:SS - MM:SS]: text

Format your response as:
TRANSCRIPTION:
[full text here]

SEGMENTS:
[00:00 - 00:05]: [text]
[00:05 - 00:10]: [text]
..."""
            
            response = model.generate_content([audio_file, prompt])
            text = response.text
            
            # Parse response
            result = {
                "text": "",
                "language": language or "en",
                "duration": 0,
                "segments": [],
                "words": []
            }
            
            # Extract transcription and segments
            if "TRANSCRIPTION:" in text and "SEGMENTS:" in text:
                parts = text.split("SEGMENTS:")
                result["text"] = parts[0].replace("TRANSCRIPTION:", "").strip()
                
                # Parse segments
                segment_lines = parts[1].strip().split("\n")
                for line in segment_lines:
                    if line.strip().startswith("["):
                        try:
                            # Parse [MM:SS - MM:SS]: text
                            time_part, text_part = line.split("]:", 1)
                            times = time_part.strip("[]").split("-")
                            start_str = times[0].strip()
                            end_str = times[1].strip()
                            
                            # Convert MM:SS to seconds
                            start = self._time_to_seconds(start_str)
                            end = self._time_to_seconds(end_str)
                            
                            result["segments"].append({
                                "start": start,
                                "end": end,
                                "text": text_part.strip()
                            })
                        except:
                            continue
            else:
                result["text"] = text
            
            logger.info(f"Gemini transcription completed")
            return result
            
        except Exception as e:
            logger.error(f"Gemini transcription error: {e}")
            raise
    
    def _time_to_seconds(self, time_str: str) -> float:
        """Convert MM:SS or HH:MM:SS to seconds."""
        parts = time_str.split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        elif len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        return 0.0
