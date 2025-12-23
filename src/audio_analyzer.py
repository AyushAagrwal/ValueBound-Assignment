"""
Audio Analyzer Module
Analyzes delivery nuances from audio: tone, pitch, pace, volume.
"""

import os
import logging
import librosa
import numpy as np
from typing import Dict, List
import soundfile as sf

logger = logging.getLogger(__name__)


class AudioAnalyzer:
    """Analyzes audio features for delivery nuances."""
    
    def __init__(self):
        """Initialize audio analyzer."""
        pass
    
    def analyze_segment(
        self,
        audio_path: str,
        start_time: float,
        end_time: float
    ) -> Dict:
        """
        Analyze audio segment for delivery features.
        
        Args:
            audio_path: Path to audio file
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            Dictionary with tone, pitch, pace, volume analysis
        """
        try:
            # Load audio segment
            y, sr = librosa.load(audio_path, sr=16000, offset=start_time, duration=end_time - start_time)
            
            # Calculate features
            pitch_info = self._analyze_pitch(y, sr)
            pace_info = self._analyze_pace(y, sr, end_time - start_time)
            volume_info = self._analyze_volume(y)
            energy_info = self._analyze_energy(y)
            
            # Determine tone based on features
            tone = self._determine_tone(pitch_info, pace_info, volume_info, energy_info)
            
            result = {
                "tone": tone,
                "pitch": pitch_info["category"],
                "pitch_hz": pitch_info["mean_hz"],
                "pace": pace_info["category"],
                "words_per_minute": pace_info.get("wpm", 0),
                "volume": volume_info["category"],
                "volume_db": volume_info["db"],
                "energy": energy_info["category"]
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error analyzing audio segment: {e}")
            return {
                "tone": "Neutral",
                "pitch": "Medium",
                "pitch_hz": 0,
                "pace": "Moderate",
                "words_per_minute": 0,
                "volume": "Normal",
                "volume_db": 0,
                "energy": "Medium"
            }
    
    def _analyze_pitch(self, y: np.ndarray, sr: int) -> Dict:
        """Analyze pitch/frequency."""
        try:
            # Extract pitch using librosa
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            
            # Get mean pitch
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            if pitch_values:
                mean_pitch = np.mean(pitch_values)
            else:
                mean_pitch = 0
            
            # Categorize pitch
            if mean_pitch < 150:
                category = "Low"
            elif mean_pitch < 250:
                category = "Medium"
            else:
                category = "High"
            
            return {
                "mean_hz": float(mean_pitch),
                "category": category
            }
            
        except Exception as e:
            logger.error(f"Pitch analysis error: {e}")
            return {"mean_hz": 0, "category": "Medium"}
    
    def _analyze_pace(self, y: np.ndarray, sr: int, duration: float) -> Dict:
        """Analyze speaking pace."""
        try:
            # Estimate pace using zero crossing rate and energy
            # This is a rough estimate - actual WPM would require transcription
            
            # Calculate zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            mean_zcr = np.mean(zcr)
            
            # Rough categorization based on zero crossing rate
            if mean_zcr < 0.05:
                category = "Slow"
                estimated_wpm = 100
            elif mean_zcr < 0.15:
                category = "Moderate"
                estimated_wpm = 150
            else:
                category = "Fast"
                estimated_wpm = 200
            
            return {
                "category": category,
                "wpm": estimated_wpm,
                "zcr": float(mean_zcr)
            }
            
        except Exception as e:
            logger.error(f"Pace analysis error: {e}")
            return {"category": "Moderate", "wpm": 150}
    
    def _analyze_volume(self, y: np.ndarray) -> Dict:
        """Analyze volume/amplitude."""
        try:
            # Calculate RMS energy (volume)
            rms = librosa.feature.rms(y=y)[0]
            mean_rms = np.mean(rms)
            
            # Convert to dB
            db = librosa.amplitude_to_db(mean_rms)
            
            # Categorize
            if db < -30:
                category = "Soft"
            elif db < -15:
                category = "Normal"
            else:
                category = "Loud"
            
            return {
                "db": float(db),
                "category": category
            }
            
        except Exception as e:
            logger.error(f"Volume analysis error: {e}")
            return {"db": 0, "category": "Normal"}
    
    def _analyze_energy(self, y: np.ndarray) -> Dict:
        """Analyze energy level."""
        try:
            # Calculate spectral energy
            spectral_energy = np.sum(np.abs(librosa.stft(y)) ** 2)
            
            # Normalize and categorize
            if spectral_energy < 1000:
                category = "Low"
            elif spectral_energy < 10000:
                category = "Medium"
            else:
                category = "High"
            
            return {
                "energy": float(spectral_energy),
                "category": category
            }
            
        except Exception as e:
            logger.error(f"Energy analysis error: {e}")
            return {"energy": 0, "category": "Medium"}
    
    def _determine_tone(
        self,
        pitch_info: Dict,
        pace_info: Dict,
        volume_info: Dict,
        energy_info: Dict
    ) -> str:
        """Determine overall tone based on audio features."""
        
        # Rule-based tone determination
        pitch = pitch_info["category"]
        pace = pace_info["category"]
        volume = volume_info["category"]
        energy = energy_info["category"]
        
        # Enthusiastic: High pitch/energy, fast pace, loud
        if energy == "High" and (pace == "Fast" or volume == "Loud"):
            return "Enthusiastic"
        
        # Calm: Low/medium everything, moderate pace
        if energy == "Low" and pace == "Moderate" and volume in ["Soft", "Normal"]:
            return "Calm"
        
        # Aggressive: Loud, high energy
        if volume == "Loud" and energy == "High":
            return "Aggressive"
        
        # Nervous: Fast pace, varying pitch
        if pace == "Fast" and volume == "Soft":
            return "Nervous"
        
        # Confident: Normal/loud volume, moderate pace, medium/high energy
        if volume in ["Normal", "Loud"] and pace == "Moderate" and energy in ["Medium", "High"]:
            return "Confident"
        
        # Default
        return "Neutral"
