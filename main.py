"""
Video Transcription and Metadata Enhancement System
Main CLI Interface
"""

# SSL Fix for Python 3.13 on Windows  
import os
import ssl
import certifi

# Set SSL certificate environment variables
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

# Disable SSL verification as fallback
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except:
    pass

import sys
import logging
import argparse
from pathlib import Path
from dotenv import load_dotenv
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import Pipeline


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('video_transcription.log')
        ]
    )


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_api_keys() -> dict:
    """Load API keys from environment variables."""
    load_dotenv()
    
    return {
        "gemini_api_key": os.getenv("GEMINI_API_KEY"),
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
        "hf_token": os.getenv("HF_TOKEN")
    }


def validate_inputs(args, api_keys):
    """Validate input arguments and API keys."""
    # Check video file exists
    if not Path(args.video).exists():
        raise FileNotFoundError(f"Video file not found: {args.video}")
    
    # Check API keys
    if args.provider == "gemini" and not api_keys.get("gemini_api_key"):
        raise ValueError("GEMINI_API_KEY not found in environment variables")
    
    if args.provider == "openai" and not api_keys.get("openai_api_key"):
        raise ValueError("OPENAI_API_KEY not found in environment variables")
    
    # Check HF token if using diarization
    if not args.no_diarization and not api_keys.get("hf_token"):
        logging.warning("HF_TOKEN not found. Speaker diarization will be disabled.")
        args.no_diarization = True


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Video Call Transcription and Metadata Enhancement System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with Gemini
  python main.py --video call.mp4

  # Use OpenAI with custom output
  python main.py --video call.mp4 --provider openai --output results/

  # JSON output only, no speaker diarization
  python main.py --video call.mp4 --format json --no-diarization

  # Full analysis with verbose logging
  python main.py --video call.mp4 --format all --verbose
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video file"
    )
    
    # Optional arguments
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai"],
        default="gemini",
        help="API provider to use (default: gemini)"
    )
    
    parser.add_argument(
        "--output",
        default="output",
        help="Output directory for results (default: output)"
    )
    
    parser.add_argument(
        "--format",
        choices=["text", "json", "srt", "all"],
        default="all",
        help="Output format (default: all)"
    )
    
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to configuration file (default: config/config.yaml)"
    )
    
    parser.add_argument(
        "--no-diarization",
        action="store_true",
        help="Disable speaker diarization"
    )
    
    parser.add_argument(
        "--no-vllm",
        action="store_true",
        help="Disable VLLM visual analysis"
    )
    
    parser.add_argument(
        "--no-audio-analysis",
        action="store_true",
        help="Disable audio feature analysis"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        logger.info("Loading configuration...")
        config = load_config(args.config)
        
        # Load API keys
        logger.info("Loading API keys...")
        api_keys = get_api_keys()
        
        # Validate inputs
        validate_inputs(args, api_keys)
        
        # Initialize pipeline
        logger.info("Initializing pipeline...")
        pipeline = Pipeline(config, api_keys)
        
        # Process video
        logger.info(f"Processing video: {args.video}")
        logger.info(f"Provider: {args.provider}")
        logger.info(f"Output directory: {args.output}")
        
        results = pipeline.process_video(
            video_path=args.video,
            output_dir=args.output,
            provider=args.provider,
            format_type=args.format,
            enable_diarization=not args.no_diarization,
            enable_vllm=not args.no_vllm,
            enable_audio_analysis=not args.no_audio_analysis
        )
        
        # Print results summary
        print("\n" + "=" * 80)
        print("PROCESSING COMPLETE")
        print("=" * 80)
        print(f"\nVideo: {results['video_path']}")
        print(f"Status: {results['status']}")
        print(f"\nSteps completed:")
        for step in results['steps_completed']:
            print(f"  ✓ {step}")
        
        print(f"\nOutput files:")
        for output_file in results.get('output_files', []):
            print(f"  📄 {output_file}")
        
        print("\n" + "=" * 80)
        
        return 0
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=args.verbose)
        print(f"\n❌ Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
