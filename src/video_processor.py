"""
Video Processor Module
Handles video file processing, audio extraction, and frame extraction.
"""

import os
import cv2
from moviepy.editor import VideoFileClip
import numpy as np
from typing import Tuple, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Processes video files to extract audio and frames."""
    
    def __init__(self, temp_dir: str = "temp"):
        """
        Initialize VideoProcessor.
        
        Args:
            temp_dir: Directory for temporary files
        """
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(exist_ok=True)
        
    def extract_audio(self, video_path: str, output_path: str = None) -> str:
        """
        Extract audio from video file.
        
        Args:
            video_path: Path to input video file
            output_path: Path for output audio file (optional)
            
        Returns:
            Path to extracted audio file (WAV format, 16kHz mono)
        """
        logger.info(f"Extracting audio from {video_path}")
        
        if output_path is None:
            output_path = self.temp_dir / "extracted_audio.wav"
        else:
            output_path = Path(output_path)
            
        try:
            # Load video and extract audio
            video = VideoFileClip(str(video_path))
            audio = video.audio
            
            if audio is None:
                raise ValueError("Video file does not contain audio track")
            
            # Write audio as WAV with 16kHz sample rate (mono)
            audio.write_audiofile(
                str(output_path),
                fps=16000,
                nbytes=2,
                codec='pcm_s16le',
                ffmpeg_params=["-ac", "1"]  # mono
            )
            
            video.close()
            
            logger.info(f"Audio extracted successfully to {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"Error extracting audio: {e}")
            raise
    
    def extract_frames(
        self, 
        video_path: str, 
        interval: float = 1.0,
        output_dir: str = None
    ) -> Tuple[List[str], List[float]]:
        """
        Extract frames from video at specified intervals.
        
        Args:
            video_path: Path to input video file
            interval: Time interval between frames in seconds
            output_dir: Directory to save frames (optional)
            
        Returns:
            Tuple of (frame_paths, timestamps)
        """
        logger.info(f"Extracting frames from {video_path} (interval: {interval}s)")
        
        if output_dir is None:
            output_dir = self.temp_dir / "frames"
        else:
            output_dir = Path(output_dir)
            
        output_dir.mkdir(exist_ok=True, parents=True)
        
        frame_paths = []
        timestamps = []
        
        try:
            # Open video file
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps
            
            logger.info(f"Video: {fps:.2f} fps, {duration:.2f}s duration")
            
            frame_interval = int(fps * interval)
            frame_count = 0
            extracted_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Extract frame at intervals
                if frame_count % frame_interval == 0:
                    timestamp = frame_count / fps
                    frame_path = output_dir / f"frame_{extracted_count:05d}.jpg"
                    
                    # Save frame
                    cv2.imwrite(str(frame_path), frame)
                    
                    frame_paths.append(str(frame_path))
                    timestamps.append(timestamp)
                    extracted_count += 1
                
                frame_count += 1
            
            cap.release()
            
            logger.info(f"Extracted {extracted_count} frames")
            return frame_paths, timestamps
            
        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            raise
    
    def get_video_info(self, video_path: str) -> dict:
        """
        Get video file information.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video metadata
        """
        try:
            cap = cv2.VideoCapture(str(video_path))
            
            info = {
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "duration": cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
            }
            
            cap.release()
            return info
            
        except Exception as e:
            logger.error(f"Error getting video info: {e}")
            raise
    
    def cleanup(self):
        """Remove temporary files."""
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            logger.info("Cleaned up temporary files")
