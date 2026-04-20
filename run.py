#!/usr/bin/env python3
"""Generate Hindi or English speech from mixed Hindi-English text with Sarvam AI."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Iterable


TRANSLATE_URL = "https://api.sarvam.ai/translate"
TTS_URL = "https://api.sarvam.ai/text-to-speech"
DEFAULT_INPUT = "text.txt"
DEFAULT_OUTPUT = "output.wav"
DEFAULT_TRANSLATED_TEXT = "translated_text.txt"
DEFAULT_CLEAN_TEXT = "tts_ready_text.txt"
TRANSLATE_CHUNK_LIMIT = 900
TTS_CHUNK_LIMIT = 2300


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)


def split_text(text: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    current = ""

    for paragraph in text.splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        if len(paragraph) <= max_chars:
            candidate = paragraph if not current else f"{current}\n{paragraph}"
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    parts.append(current)
                current = paragraph
            continue

        sentences = re.split(r"(?<=[.!?।])\s+", paragraph)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(sentence) > max_chars:
                words = sentence.split()
                buffer = ""
                for word in words:
                    candidate = word if not buffer else f"{buffer} {word}"
                    if len(candidate) <= max_chars:
                        buffer = candidate
                    else:
                        if buffer:
                            parts.append(buffer)
                        buffer = word
                if buffer:
                    if current and len(current) + 1 + len(buffer) <= max_chars:
                        current = f"{current} {buffer}"
                    else:
                        if current:
                            parts.append(current)
                            current = ""
                        parts.append(buffer)
                continue

            candidate = sentence if not current else f"{current} {sentence}"
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    parts.append(current)
                current = sentence

    if current:
        parts.append(current)

    return parts



def normalize_for_tts(text: str) -> str:
    # Strong pause
    text = re.sub(r"[.!?।]+", " ... ", text)

    # Medium pause
    text = re.sub(r"[,;:]+", " , ", text)

    # Replace symbols
    replacements = {
        "&": " and ",
        "@": " at ",
        "/": " ",
        "\\": " ",
        "—": " ",
        "–": " ",
        "+": " plus ",
        "%": " percent ",
    }

    for source, target in replacements.items():
        text = text.replace(source, target)

    # Preserve paragraph breaks as bigger pauses
    text = text.replace("\n\n", " ... ... ")

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def post_json(url: str, api_key: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "api-subscription-key": api_key,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} calling {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling {url}: {exc.reason}") from exc


def translate_chunks(chunks: Iterable[str], api_key: str, model: str) -> list[str]:
    translated: list[str] = []
    chunk_list = list(chunks)
    total = len(chunk_list)

    for index, chunk in enumerate(chunk_list, start=1):
        print(f"Translating chunk {index}/{total}...", flush=True)
        payload = {
            "input": chunk,
            "source_language_code": "auto",
            "target_language_code": "en-IN",
            "model": model,
            "mode": "formal",
        }
        response = post_json(TRANSLATE_URL, api_key, payload)
        translated_text = response.get("translated_text")
        if not translated_text:
            raise RuntimeError(f"Missing translated_text in translate response: {response}")
        translated.append(translated_text.strip())

    return translated


def synthesize_chunks(
    chunks: Iterable[str],
    api_key: str,
    tts_language: str,
    speaker: str,
    pace: float,
    temperature: float,
    sample_rate: int,
    codec: str,
) -> list[bytes]:
    audio_chunks: list[bytes] = []
    chunk_list = list(chunks)
    total = len(chunk_list)

    for index, chunk in enumerate(chunk_list, start=1):
        print(f"Generating speech chunk {index}/{total}...", flush=True)
        payload = {
            "text": chunk,
            "target_language_code": tts_language,
            "model": "bulbul:v3",
            "speaker": speaker,
            "pace": pace,
            "temperature": temperature,
            "speech_sample_rate": sample_rate,
            "output_audio_codec": codec,
        }
        response = post_json(TTS_URL, api_key, payload)
        audios = response.get("audios")
        if not audios:
            raise RuntimeError(f"Missing audios in TTS response: {response}")
        audio_chunks.append(base64.b64decode(audios[0]))

    return audio_chunks


def merge_wav_files(audio_chunks: list[bytes], output_path: Path) -> None:
    if not audio_chunks:
        raise RuntimeError("No audio chunks were produced.")

    params = None
    frames: list[bytes] = []

    for audio_bytes in audio_chunks:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
            current_params = wav_file.getparams()
            if params is None:
                params = current_params
            elif (
                current_params.nchannels != params.nchannels
                or current_params.sampwidth != params.sampwidth
                or current_params.framerate != params.framerate
                or current_params.comptype != params.comptype
                or current_params.compname != params.compname
            ):
                raise RuntimeError("Audio chunks do not share the same WAV format.")
            frames.append(wav_file.readframes(wav_file.getnframes()))

    with wave.open(str(output_path), "wb") as output_wav:
        output_wav.setparams(params)
        for frame in frames:
            output_wav.writeframes(frame)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Hindi or English TTS audio from mixed Hindi-English text using Sarvam AI."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to input text file.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Path to final WAV file.")
    parser.add_argument(
        "--translated-text",
        default=DEFAULT_TRANSLATED_TEXT,
        help="Path to save translated text when translation is enabled.",
    )
    parser.add_argument(
        "--clean-text",
        default=DEFAULT_CLEAN_TEXT,
        help="Path to save punctuation-cleaned text used for TTS.",
    )
    # parser.add_argument("--speaker", default="manan", help="Sarvam speaker name.")
    parser.add_argument("--speaker", default="ishita", help="Sarvam speaker name.")
    parser.add_argument(
        "--tts-language",
        default="hi-IN",
        choices=["hi-IN", "en-IN"],
        help="Language used for the final speech output.",
    )
    parser.add_argument(
        "--translate-before-tts",
        action="store_true",
        help="Translate the text to the TTS language before generating speech.",
    )
    parser.add_argument("--pace", type=float, default=1.0, help="TTS pace from 0.5 to 2.0.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.4,
        help="TTS temperature from 0.01 to 2.0.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=24000,
        help="TTS sample rate. Common values: 16000, 22050, 24000.",
    )
    parser.add_argument(
        "--codec",
        default="wav",
        choices=["wav"],
        help="Output codec requested from Sarvam. WAV is used so chunks can be merged safely.",
    )
    parser.add_argument(
        "--translate-model",
        default="mayura:v1",
        choices=["mayura:v1", "sarvam-translate:v1"],
        help="Sarvam translation model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv(Path(".env"))

    api_key = os.environ.get("SARVAM_API_KEY") or os.environ.get("API_SUBSCRIPTION_KEY")
    if not api_key:
        print(
            "Missing API key. Add SARVAM_API_KEY=<your-key> to .env or export it in your shell.",
            file=sys.stderr,
        )
        return 1

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 1

    raw_text = input_path.read_text(encoding="utf-8").replace("\x0c", " ")
    raw_text = re.sub(r"\n{2,}", "\n\n", raw_text).strip()

    tts_source_text = raw_text
    if args.translate_before_tts:
        translate_chunks_input = split_text(raw_text, max_chars=TRANSLATE_CHUNK_LIMIT)
        translated_chunks = translate_chunks(translate_chunks_input, api_key, args.translate_model)
        translated_text = "\n\n".join(translated_chunks).strip()
        Path(args.translated_text).write_text(translated_text + "\n", encoding="utf-8")
        tts_source_text = translated_text

    clean_text = normalize_for_tts(tts_source_text)
    Path(args.clean_text).write_text(clean_text + "\n", encoding="utf-8")

    tts_chunks_input = split_text(clean_text, max_chars=TTS_CHUNK_LIMIT)
    audio_chunks = synthesize_chunks(
        chunks=tts_chunks_input,
        api_key=api_key,
        tts_language=args.tts_language,
        speaker=args.speaker,
        pace=args.pace,
        temperature=args.temperature,
        sample_rate=args.sample_rate,
        codec=args.codec,
    )

    output_path = Path(args.output)
    merge_wav_files(audio_chunks, output_path)

    if args.translate_before_tts:
        print(f"Saved translated text to {args.translated_text}")
    print(f"Saved cleaned TTS text to {args.clean_text}")
    print(f"Saved speech audio to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
