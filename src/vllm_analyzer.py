"""
VLLM Analyzer Module
Analyzes video frames using Visual Language Models for emotion and expression detection.
"""

import os
import logging
from typing import List, Dict, Optional
from pathlib import Path
import base64
from PIL import Image

logger = logging.getLogger(__name__)


class VLLMAnalyzer:
    """Analyzes video frames for emotions, expressions, and reactions."""
    
    def __init__(self, provider: str = "gemini", api_key: str = None, model: str = None):
        """
        Initialize VLLM analyzer.
        
        Args:
            provider: 'gemini' or 'openai'
            api_key: API key for the service
            model: Model name (optional)
        """
        self.provider = provider.lower()
        self.api_key = api_key
        
        if self.provider == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self.model = model or "gemini-flash-latest"
            self.client = genai.GenerativeModel(self.model)
        elif self.provider == "openai":
            import openai
            self.client = openai.OpenAI(api_key=api_key)
            self.model = model or "gpt-4o"
        else:
            raise ValueError(f"Unsupported provider: {provider}")
    
    def analyze_frame(self, frame_path: str, timestamp: float, context: str = "") -> Dict:
        """
        Analyze a single video frame.
        
        Args:
            frame_path: Path to frame image
            timestamp: Timestamp of the frame
            context: Optional context (e.g., transcript text)
            
        Returns:
            Dictionary with emotion, expression, and reaction data
        """
        if self.provider == "gemini":
            return self._analyze_frame_gemini(frame_path, timestamp, context)
        elif self.provider == "openai":
            return self._analyze_frame_openai(frame_path, timestamp, context)
    
    def analyze_frames_batch(
        self,
        frame_data: List[Dict],
        batch_size: int = 5
    ) -> List[Dict]:
        """
        Analyze multiple frames in batches.
        
        Args:
            frame_data: List of dicts with 'path', 'timestamp', 'context'
            batch_size: Number of frames per batch
            
        Returns:
            List of analysis results
        """
        logger.info(f"Analyzing {len(frame_data)} frames in batches of {batch_size}")
        
        results = []
        for i in range(0, len(frame_data), batch_size):
            batch = frame_data[i:i + batch_size]
            
            for frame_info in batch:
                try:
                    result = self.analyze_frame(
                        frame_info['path'],
                        frame_info['timestamp'],
                        frame_info.get('context', '')
                    )
                    results.append(result)
                except Exception as e:
                    logger.error(f"Error analyzing frame at {frame_info['timestamp']}: {e}")
                    # Add placeholder result
                    results.append({
                        "timestamp": frame_info['timestamp'],
                        "emotion": "Unknown",
                        "expression": "Not detected",
                        "body_language": "Not detected",
                        "reactions": [],
                        "confidence": 0.0
                    })
            
            logger.info(f"Processed batch {i//batch_size + 1}/{(len(frame_data) + batch_size - 1)//batch_size}")
        
        return results
    
    def _analyze_frame_gemini(self, frame_path: str, timestamp: float, context: str) -> Dict:
        """Analyze frame using Gemini Vision."""
        try:
            import google.generativeai as genai
            
            # Upload image
            image = Image.open(frame_path)
            
            # Create detailed prompt
            prompt = f"""Analyze this video call frame and provide detailed emotional and behavioral analysis.

Context (if available): {context}

Provide analysis in this EXACT format:

EMOTION: [Choose ONE: Joy, Sadness, Anger, Surprise, Fear, Disgust, Neutral, Confused, Curious, Confident, Nervous]
EXPRESSION: [Describe facial expression briefly]
BODY_LANGUAGE: [Describe posture, gestures, engagement level]
REACTIONS: [List any notable reactions like nodding, head shaking, looking away, etc.]
TONE_INDICATORS: [Visual cues about tone: Enthusiastic, Calm, Aggressive, Nervous, Confident, etc.]
CONFIDENCE: [0.0-1.0]

Be concise and specific."""

            response = self.client.generate_content([prompt, image])
            text = response.text
            
            # Parse response
            result = self._parse_vllm_response(text, timestamp)
            return result
            
        except Exception as e:
            logger.error(f"Gemini vision error: {e}")
            raise
    
    def _analyze_frame_openai(self, frame_path: str, timestamp: float, context: str) -> Dict:
        """Analyze frame using GPT-4 Vision."""
        try:
            # Encode image to base64
            with open(frame_path, "rb") as image_file:
                image_data = base64.b64encode(image_file.read()).decode('utf-8')
            
            # Create prompt
            prompt = f"""Analyze this video call frame and provide detailed emotional and behavioral analysis.

Context (if available): {context}

Provide analysis in this EXACT format:

EMOTION: [Choose ONE: Joy, Sadness, Anger, Surprise, Fear, Disgust, Neutral, Confused, Curious, Confident, Nervous]
EXPRESSION: [Describe facial expression briefly]
BODY_LANGUAGE: [Describe posture, gestures, engagement level]
REACTIONS: [List any notable reactions like nodding, head shaking, looking away, etc.]
TONE_INDICATORS: [Visual cues about tone: Enthusiastic, Calm, Aggressive, Nervous, Confident, etc.]
CONFIDENCE: [0.0-1.0]

Be concise and specific."""

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_data}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=300
            )
            
            text = response.choices[0].message.content
            
            # Parse response
            result = self._parse_vllm_response(text, timestamp)
            return result
            
        except Exception as e:
            logger.error(f"OpenAI vision error: {e}")
            raise
    
    def _parse_vllm_response(self, text: str, timestamp: float) -> Dict:
        """Parse VLLM response into structured data."""
        result = {
            "timestamp": timestamp,
            "emotion": "Neutral",
            "expression": "Not detected",
            "body_language": "Not detected",
            "reactions": [],
            "tone_indicators": "Neutral",
            "confidence": 0.5
        }
        
        lines = text.strip().split("\n")
        for line in lines:
            line = line.strip()
            
            if line.startswith("EMOTION:"):
                result["emotion"] = line.replace("EMOTION:", "").strip()
            elif line.startswith("EXPRESSION:"):
                result["expression"] = line.replace("EXPRESSION:", "").strip()
            elif line.startswith("BODY_LANGUAGE:"):
                result["body_language"] = line.replace("BODY_LANGUAGE:", "").strip()
            elif line.startswith("REACTIONS:"):
                reactions_text = line.replace("REACTIONS:", "").strip()
                if reactions_text and reactions_text.lower() not in ["none", "n/a", "not detected"]:
                    result["reactions"] = [r.strip() for r in reactions_text.split(",")]
            elif line.startswith("TONE_INDICATORS:"):
                result["tone_indicators"] = line.replace("TONE_INDICATORS:", "").strip()
            elif line.startswith("CONFIDENCE:"):
                try:
                    conf_str = line.replace("CONFIDENCE:", "").strip()
                    result["confidence"] = float(conf_str)
                except:
                    pass
        
        return result
