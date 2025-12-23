"""
Transcript Formatter Module
Formats enriched transcripts in various output formats.
"""

import json
import logging
from typing import List, Dict
from datetime import timedelta

logger = logging.getLogger(__name__)


class TranscriptFormatter:
    """Formats transcripts with metadata in multiple formats."""
    
    def __init__(self, timestamp_format: str = "HH:MM:SS"):
        """
        Initialize formatter.
        
        Args:
            timestamp_format: Format for timestamps
        """
        self.timestamp_format = timestamp_format
    
    def format_text(self, segments: List[Dict], include_confidence: bool = True) -> str:
        """
        Format transcript as annotated text.
        
        Args:
            segments: List of enriched transcript segments
            include_confidence: Include confidence scores
            
        Returns:
            Formatted text transcript
        """
        lines = []
        lines.append("=" * 80)
        lines.append("ENRICHED TRANSCRIPT")
        lines.append("=" * 80)
        lines.append("")
        
        for segment in segments:
            # Timestamp and speaker
            timestamp = self._format_timestamp(segment["start"])
            speaker = segment.get("speaker", "Unknown")
            text = segment.get("text", "")
            
            lines.append(f"[{timestamp}] {speaker}: \"{text}\"")
            
            # Metadata
            metadata_parts = []
            
            if "emotion" in segment:
                metadata_parts.append(f"Emotion: {segment['emotion']}")
            
            if "expression" in segment:
                metadata_parts.append(f"Expression: {segment['expression']}")
            
            if "tone" in segment:
                metadata_parts.append(f"Tone: {segment['tone']}")
            
            if "pitch" in segment:
                metadata_parts.append(f"Pitch: {segment['pitch']}")
            
            if "pace" in segment:
                metadata_parts.append(f"Pace: {segment['pace']}")
            
            if "volume" in segment:
                metadata_parts.append(f"Volume: {segment['volume']}")
            
            if "reactions" in segment and segment["reactions"]:
                reactions_str = ", ".join(segment["reactions"])
                metadata_parts.append(f"Reactions: {reactions_str}")
            
            if include_confidence and "confidence" in segment:
                metadata_parts.append(f"Confidence: {segment['confidence']:.2f}")
            
            if metadata_parts:
                lines.append(f"[{', '.join(metadata_parts)}]")
            
            lines.append("")
        
        return "\n".join(lines)
    
    def format_json(self, segments: List[Dict]) -> str:
        """
        Format transcript as JSON.
        
        Args:
            segments: List of enriched transcript segments
            
        Returns:
            JSON string
        """
        output = {
            "version": "1.0",
            "segments": segments
        }
        
        return json.dumps(output, indent=2)
    
    def format_srt(self, segments: List[Dict]) -> str:
        """
        Format transcript as SRT subtitles.
        
        Args:
            segments: List of enriched transcript segments
            
        Returns:
            SRT formatted string
        """
        lines = []
        
        for i, segment in enumerate(segments, 1):
            # Subtitle index
            lines.append(str(i))
            
            # Timecode
            start = self._format_srt_timestamp(segment["start"])
            end = self._format_srt_timestamp(segment["end"])
            lines.append(f"{start} --> {end}")
            
            # Text with metadata
            speaker = segment.get("speaker", "Unknown")
            text = segment.get("text", "")
            emotion = segment.get("emotion", "")
            tone = segment.get("tone", "")
            
            subtitle_text = f"{speaker}: {text}"
            if emotion or tone:
                metadata = f"[{emotion}, {tone}]" if emotion and tone else f"[{emotion or tone}]"
                subtitle_text += f"\n{metadata}"
            
            lines.append(subtitle_text)
            lines.append("")
        
        return "\n".join(lines)
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds as HH:MM:SS or MM:SS."""
        td = timedelta(seconds=seconds)
        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        secs = total_seconds % 60
        
        if self.timestamp_format == "HH:MM:SS":
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        else:  # MM:SS
            return f"{minutes:02d}:{secs:02d}"
    
    def _format_srt_timestamp(self, seconds: float) -> str:
        """Format seconds as SRT timestamp (HH:MM:SS,mmm)."""
        td = timedelta(seconds=seconds)
        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        secs = total_seconds % 60
        millis = int((seconds - int(seconds)) * 1000)
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    def save_transcript(self, segments: List[Dict], output_path: str, format_type: str = "text"):
        """
        Save transcript to file.
        
        Args:
            segments: List of enriched transcript segments
            output_path: Output file path
            format_type: 'text', 'json', or 'srt'
        """
        logger.info(f"Saving transcript as {format_type} to {output_path}")
        
        if format_type == "text":
            content = self.format_text(segments)
        elif format_type == "json":
            content = self.format_json(segments)
        elif format_type == "srt":
            content = self.format_srt(segments)
        else:
            raise ValueError(f"Unsupported format: {format_type}")
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        
        logger.info(f"Transcript saved successfully")
