# Sarvam Hindi TTS Pipeline

This script reads the mixed Hindi-English text from `text.txt`, removes punctuation for smoother speech, and generates one final Hindi audio file using Sarvam AI. It can also translate first if you want English output later.

## Setup

Add your Sarvam API key to `.env`:

```env
SARVAM_API_KEY=your_real_api_key_here
```

## Run

```bash
python3 tts_pipeline.py
```

## Output files

- `tts_ready_text.txt` - punctuation-cleaned text sent to TTS
- `output.wav` - final merged speech audio

## Optional example

```bash
python3 tts_pipeline.py --speaker ishita --pace 0.95 --temperature 0.35 --sample-rate 24000
```

## Notes

- The default output is Hindi speech with `hi-IN`.
- The script chunks long input automatically for TTS, and for translation if you enable it.
- It removes punctuation like commas, full stops, danda (`।`), quotes, and similar symbols before speech generation so the voice does not read them aloud.
- If you want English output later, run:

```bash
python3 tts_pipeline.py --tts-language en-IN --translate-before-tts
```
