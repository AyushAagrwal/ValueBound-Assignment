# Creating a Demo

How to record and process a demo video for the project.

## Recording a demo

Best results come from video calls where:
- Faces are clearly visible
- Good lighting
- At least 2 people talking back and forth
- 30 seconds to 2 minutes is enough

You can use:
- Zoom/Meet recording
- OBS screen recording
- Phone camera

Save as MP4.

## Processing the demo

```bash
# Full processing with all features
python main.py --video demo_call.mp4 --output demo_output

# If you hit rate limits, try without VLLM
python main.py --video demo_call.mp4 --output demo_output --no-vllm
```

## What to expect

Output will have:
- `transcript.txt` - Human readable with all metadata
- `transcript.json` - Structured data
- `transcript.srt` - Subtitle format

## Tips

- Short videos work better for demos (less API calls)
- If emotions show "Unknown", the frame might not have a clear face
- Speaker detection works better with distinct voices

## Example

Check `demo_output/` folder - I've included sample output from a test video showing the format and typical results.
