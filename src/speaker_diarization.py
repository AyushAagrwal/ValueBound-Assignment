"""
Speaker Diarization Module
Identifies and separates different speakers using pyannote.audio.
"""

import os
import logging
from typing import List, Dict, Optional
import torch
from pathlib import Path

logger = logging.getLogger(__name__)


class SpeakerDiarization:
    """Performs speaker diarization to identify different speakers."""
    
    def __init__(self, hf_token: str, model_name: str = "pyannote/speaker-diarization-3.1"):
        """
        Initialize speaker diarization.
        
        Args:
            hf_token: HuggingFace authentication token
            model_name: Pretrained model name
        """
        self.hf_token = hf_token
        self.model_name = model_name
        self.pipeline = None
        
    def load_model(self):
        """Load the diarization model."""
        try:
            from pyannote.audio import Pipeline
            
            logger.info(f"Loading diarization model: {self.model_name}")
            self.pipeline = Pipeline.from_pretrained(
                self.model_name,
                token=self.hf_token
            )
            
            # Use GPU if available
            if torch.cuda.is_available():
                self.pipeline = self.pipeline.to(torch.device("cuda"))
                logger.info("Using GPU for diarization")
            else:
                logger.info("Using CPU for diarization")
                
        except Exception as e:
            logger.error(f"Error loading diarization model: {e}")
            logger.error("Make sure you have accepted the model license at:")
            logger.error(f"https://huggingface.co/{self.model_name}")
            raise
    
    def diarize(
        self,
        audio_path: str,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None
    ) -> List[Dict]:
        """
        Perform speaker diarization on audio file.
        
        Args:
            audio_path: Path to audio file
            min_speakers: Minimum number of speakers (auto if None)
            max_speakers: Maximum number of speakers (auto if None)
            
        Returns:
            List of speaker segments with timestamps
        """
        if self.pipeline is None:
            self.load_model()
        
        logger.info(f"Performing speaker diarization on {audio_path}")
        
        try:
            # Run diarization
            params = {}
            if min_speakers is not None:
                params["min_speakers"] = min_speakers
            if max_speakers is not None:
                params["max_speakers"] = max_speakers
            
            diarization = self.pipeline(audio_path, **params)
            
            # Extract speaker segments
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    "speaker": speaker,
                    "start": turn.start,
                    "end": turn.end,
                    "duration": turn.end - turn.start
                })
            
            # Rename speakers to "Speaker 1", "Speaker 2", etc.
            speaker_map = {}
            speaker_count = 1
            
            for segment in segments:
                original_speaker = segment["speaker"]
                if original_speaker not in speaker_map:
                    speaker_map[original_speaker] = f"Speaker {speaker_count}"
                    speaker_count += 1
                segment["speaker"] = speaker_map[original_speaker]
            
            logger.info(f"Diarization completed: {len(speaker_map)} speakers, {len(segments)} segments")
            
            return segments
            
        except Exception as e:
            logger.error(f"Diarization error: {e}")
            raise
    
    def merge_with_transcription(
        self,
        transcription_segments: List[Dict],
        diarization_segments: List[Dict]
    ) -> List[Dict]:
        """
        Merge transcription with speaker labels.
        
        Args:
            transcription_segments: List of transcription segments with start/end/text
            diarization_segments: List of diarization segments with speaker/start/end
            
        Returns:
            Merged segments with speaker labels
        """
        logger.info("Merging transcription with speaker diarization")
        
        merged = []
        
        for trans_seg in transcription_segments:
            trans_start = trans_seg["start"]
            trans_end = trans_seg["end"]
            trans_mid = (trans_start + trans_end) / 2
            
            # Find overlapping speaker
            speaker = "Unknown"
            max_overlap = 0
            
            for diar_seg in diarization_segments:
                diar_start = diar_seg["start"]
                diar_end = diar_seg["end"]
                
                # Calculate overlap
                overlap_start = max(trans_start, diar_start)
                overlap_end = min(trans_end, diar_end)
                overlap = max(0, overlap_end - overlap_start)
                
                if overlap > max_overlap:
                    max_overlap = overlap
                    speaker = diar_seg["speaker"]
            
            merged.append({
                "speaker": speaker,
                "start": trans_start,
                "end": trans_end,
                "text": trans_seg["text"]
            })
        
        return merged
