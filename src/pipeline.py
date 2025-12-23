"""
Main Processing Pipeline
Orchestrates the complete video transcription and metadata enhancement workflow.
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional
import yaml
from tqdm import tqdm

# Lazy imports - only import when needed
# from video_processor import VideoProcessor
# from transcription import Transcription
# from speaker_diarization import SpeakerDiarization
# from vllm_analyzer import VLLMAnalyzer
# from audio_analyzer import AudioAnalyzer
# from transcript_formatter import TranscriptFormatter

logger = logging.getLogger(__name__)


class Pipeline:
    """Main processing pipeline for video transcription and metadata enhancement."""
    
    def __init__(self, config: Dict, api_keys: Dict):
        """
        Initialize pipeline with configuration.
        
        Args:
            config: Configuration dictionary
            api_keys: Dictionary with API keys
        """
        self.config = config
        self.api_keys = api_keys
        
        # Lazy imports
        from video_processor import VideoProcessor
        from audio_analyzer import AudioAnalyzer
        from transcript_formatter import TranscriptFormatter
        
        # Initialize components
        self.video_processor = VideoProcessor(
            temp_dir=config.get("processing", {}).get("temp_dir", "temp")
        )
        
        self.formatter = TranscriptFormatter(
            timestamp_format=config.get("output", {}).get("timestamp_format", "HH:MM:SS")
        )
        
        self.audio_analyzer = AudioAnalyzer()
        
    def process_video(
        self,
        video_path: str,
        output_dir: str,
        provider: str = "gemini",
        format_type: str = "all",
        enable_diarization: bool = True,
        enable_vllm: bool = True,
        enable_audio_analysis: bool = True
    ) -> Dict:
        """
        Process video file through complete pipeline.
        
        Args:
            video_path: Path to input video file
            output_dir: Directory for output files
            provider: API provider ('gemini' or 'openai')
            format_type: Output format ('text', 'json', 'srt', 'all')
            enable_diarization: Enable speaker diarization
            enable_vllm: Enable VLLM analysis
            enable_audio_analysis: Enable audio feature analysis
            
        Returns:
            Dictionary with processing results and output paths
        """
        logger.info(f"Starting pipeline for {video_path}")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        results = {
            "video_path": video_path,
            "output_dir": str(output_dir),
            "steps_completed": []
        }
        
        try:
            # Step 1: Extract audio
            logger.info("Step 1/6: Extracting audio...")
            audio_path = self.video_processor.extract_audio(video_path)
            results["audio_path"] = audio_path
            results["steps_completed"].append("audio_extraction")
            
            # Step 2: Transcribe audio
            logger.info("Step 2/6: Transcribing audio...")
            
            from transcription import Transcription
            transcriber = Transcription(
                provider=provider,
                api_key=self.api_keys.get(f"{provider}_api_key"),
                model=self.config.get("models", {}).get(f"{provider}_model")
            )
            
            transcription = transcriber.transcribe(
                audio_path,
                language=self.config.get("transcription", {}).get("language"),
                word_timestamps=self.config.get("transcription", {}).get("word_timestamps", True)
            )
            
            results["transcription"] = transcription
            results["steps_completed"].append("transcription")
            
            # Step 3: Speaker diarization
            segments = transcription.get("segments", [])
            
            if enable_diarization and self.api_keys.get("hf_token"):
                logger.info("Step 3/6: Performing speaker diarization...")
                try:
                    from speaker_diarization import SpeakerDiarization
                    diarizer = SpeakerDiarization(
                        hf_token=self.api_keys["hf_token"],
                        model_name=self.config.get("models", {}).get("diarization_model")
                    )
                    
                    diarization_segments = diarizer.diarize(
                        audio_path,
                        min_speakers=self.config.get("diarization", {}).get("min_speakers"),
                        max_speakers=self.config.get("diarization", {}).get("max_speakers")
                    )
                    
                    # Merge with transcription
                    segments = diarizer.merge_with_transcription(segments, diarization_segments)
                    results["steps_completed"].append("speaker_diarization")
                    
                except Exception as e:
                    logger.warning(f"Speaker diarization failed: {e}. Continuing without speaker labels...")
                    for seg in segments:
                        seg["speaker"] = "Speaker 1"
            else:
                logger.info("Step 3/6: Skipping speaker diarization")
                for seg in segments:
                    seg["speaker"] = "Speaker 1"
            
            # Step 4: Extract video frames
            frame_paths = []
            frame_timestamps = []
            
            if enable_vllm:
                logger.info("Step 4/6: Extracting video frames...")
                frame_interval = self.config.get("processing", {}).get("frame_interval", 1.0)
                frame_paths, frame_timestamps = self.video_processor.extract_frames(
                    video_path,
                    interval=frame_interval
                )
                results["steps_completed"].append("frame_extraction")
            else:
                logger.info("Step 4/6: Skipping frame extraction")
            
            # Step 5: VLLM analysis
            vllm_results = []
            
            if enable_vllm and frame_paths:
                logger.info("Step 5/6: Analyzing frames with VLLM...")
                try:
                    from vllm_analyzer import VLLMAnalyzer
                    vllm_analyzer = VLLMAnalyzer(
                        provider=provider,
                        api_key=self.api_keys.get(f"{provider}_api_key"),
                        model=self.config.get("models", {}).get(f"{provider}_vision_model")
                    )
                    
                    # Prepare frame data with context
                    frame_data = []
                    for frame_path, timestamp in zip(frame_paths, frame_timestamps):
                        # Find relevant transcript segment
                        context = ""
                        for seg in segments:
                            if seg["start"] <= timestamp <= seg["end"]:
                                context = seg["text"]
                                break
                        
                        frame_data.append({
                            "path": frame_path,
                            "timestamp": timestamp,
                            "context": context
                        })
                    
                    # Analyze frames in batches
                    batch_size = self.config.get("vllm_analysis", {}).get("batch_size", 5)
                    vllm_results = vllm_analyzer.analyze_frames_batch(frame_data, batch_size)
                    results["steps_completed"].append("vllm_analysis")
                    
                except Exception as e:
                    logger.warning(f"VLLM analysis failed: {e}. Continuing without visual metadata...")
            else:
                logger.info("Step 5/6: Skipping VLLM analysis")
            
            # Step 6: Audio analysis and merging
            logger.info("Step 6/6: Analyzing audio and merging metadata...")
            enriched_segments = []
            
            for segment in tqdm(segments, desc="Processing segments"):
                enriched = segment.copy()
                
                # Add audio analysis
                if enable_audio_analysis:
                    try:
                        audio_features = self.audio_analyzer.analyze_segment(
                            audio_path,
                            segment["start"],
                            segment["end"]
                        )
                        enriched.update(audio_features)
                    except Exception as e:
                        logger.warning(f"Audio analysis failed for segment: {e}")
                
                # Add VLLM analysis (find closest frame)
                if vllm_results:
                    closest_vllm = self._find_closest_vllm_result(
                        segment["start"],
                        segment["end"],
                        vllm_results
                    )
                    if closest_vllm:
                        enriched.update({
                            "emotion": closest_vllm.get("emotion"),
                            "expression": closest_vllm.get("expression"),
                            "body_language": closest_vllm.get("body_language"),
                            "reactions": closest_vllm.get("reactions", []),
                            "confidence": closest_vllm.get("confidence", 0.0)
                        })
                
                enriched_segments.append(enriched)
            
            results["enriched_segments"] = enriched_segments
            results["steps_completed"].append("metadata_merging")
            
            # Step 7: Format and save outputs
            logger.info("Saving outputs...")
            output_files = []
            
            if format_type in ["text", "all"]:
                text_path = output_dir / "transcript.txt"
                self.formatter.save_transcript(enriched_segments, str(text_path), "text")
                output_files.append(str(text_path))
            
            if format_type in ["json", "all"]:
                json_path = output_dir / "transcript.json"
                self.formatter.save_transcript(enriched_segments, str(json_path), "json")
                output_files.append(str(json_path))
            
            if format_type in ["srt", "all"]:
                srt_path = output_dir / "transcript.srt"
                self.formatter.save_transcript(enriched_segments, str(srt_path), "srt")
                output_files.append(str(srt_path))
            
            results["output_files"] = output_files
            results["status"] = "success"
            
            logger.info(f"Pipeline completed successfully. Outputs: {output_files}")
            
            # Cleanup temp files if configured
            if not self.config.get("output", {}).get("save_intermediate_files", False):
                self.video_processor.cleanup()
            
            return results
            
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
            results["status"] = "failed"
            results["error"] = str(e)
            raise
    
    def _find_closest_vllm_result(
        self,
        start_time: float,
        end_time: float,
        vllm_results: List[Dict]
    ) -> Optional[Dict]:
        """Find VLLM result closest to segment time."""
        segment_mid = (start_time + end_time) / 2
        
        closest = None
        min_distance = float('inf')
        
        for result in vllm_results:
            distance = abs(result["timestamp"] - segment_mid)
            if distance < min_distance:
                min_distance = distance
                closest = result
        
        return closest
