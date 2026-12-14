#!/usr/bin/env python3
"""
Image -> short text (Qwen via llama.cpp server) -> speech (OuteTTS).

1. Sends the image to your local llama-server (Qwen vision model) and gets a
   ~10 word sentence saying what is blocking the robot from moving forward.
2. Speaks that sentence with OuteTTS (runs in this Python process) and saves a WAV.

Setup (once):
    pip install outetts --upgrade        # builds llama-cpp-python, can take a few minutes
    sudo apt install build-essential cmake alsa-utils   # compiler + 'aplay' for playback

Run (Qwen server must already be running):
    llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port 9931
    python3 describe_and_speak.py testtest.png
    python3 describe_and_speak.py testtest.png --no-speak      # text only
    python3 describe_and_speak.py testtest.png --out say.wav   # choose output file

The first TTS run downloads the OuteTTS 1.0 1B model from Hugging Face (~2 GB).
"""

import argparse
import base64
import json
import mimetypes
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------- Qwen (text)
TARGET_WORDS = 10
MIN_WORDS = 7    # accepted range around the target
MAX_WORDS = 13
MAX_ATTEMPTS = 3

SYSTEM_PROMPT = (
    "You are the vision system of a mobile robot. You look at the image from the "
    "robot's front camera and report briefly whether the robot can move forward."
)

DEFAULT_PROMPT = (
    f"This is the view from the robot's front camera. Reply with ONE short sentence of "
    f"exactly {TARGET_WORDS} words that says what is blocking the robot from moving forward "
    "and where it is (ahead, left, or right). If the path is clear, say that instead. "
    "No lists, no markdown, no extra text."
)


def pick_file_dialog():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        return None
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.gif"), ("All files", "*.*")],
    )
    root.destroy()
    return path or None


def image_to_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    if mime is None or not mime.startswith("image/"):
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def clean(text: str) -> str:
    text = re.sub(r"[*_#`]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


def word_count(text: str) -> int:
    return len(text.split())


def chat(messages, host: str, port: int, max_tokens: int) -> str:
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"].get("content") or ""


def describe(image_path: Path, prompt: str, host: str, port: int) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
            {"type": "text", "text": prompt},
        ]},
    ]
    best = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        text = clean(chat(messages, host, port, max_tokens=60))
        n = word_count(text)
        if MIN_WORDS <= n <= MAX_WORDS:
            return text
        if not best or abs(n - TARGET_WORDS) < abs(word_count(best) - TARGET_WORDS):
            best = text
        if attempt < MAX_ATTEMPTS:
            direction = "too long" if n > MAX_WORDS else "too short"
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": (
                f"That was {n} words, which is {direction}. Rewrite it as one plain "
                f"sentence of exactly {TARGET_WORDS} words saying what is blocking "
                "the robot from moving forward. No lists or markdown."
            )})
    return best


# ------------------------------------------------------------- OuteTTS (voice)
def speak(text: str, out_path: Path, speaker_name: str, play: bool = True):
    try:
        import outetts
    except ImportError:
        sys.exit("OuteTTS is not installed. Run:  pip install outetts --upgrade")

    print("Loading OuteTTS (first run downloads the model)...")
    interface = outetts.Interface(
        config=outetts.ModelConfig.auto_config(
            model=outetts.Models.VERSION_1_0_SIZE_1B,
            backend=outetts.Backend.LLAMACPP,
            quantization=outetts.LlamaCppQuantization.FP16,
        )
    )
    speaker = interface.load_default_speaker(speaker_name)

    print("Generating speech...")
    output = interface.generate(
        config=outetts.GenerationConfig(text=text, speaker=speaker)
    )
    output.save(str(out_path))
    print(f"Saved audio: {out_path}")

    if play:
        player = next((p for p in ("aplay", "paplay", "ffplay") if shutil.which(p)), None)
        if player is None:
            print("No audio player found (install alsa-utils for 'aplay'). Open the WAV manually.")
        elif player == "ffplay":
            subprocess.run([player, "-nodisp", "-autoexit", "-loglevel", "quiet", str(out_path)])
        else:
            subprocess.run([player, str(out_path)])


# ------------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser(description="Describe an image with Qwen, then speak it with OuteTTS.")
    parser.add_argument("image", nargs="?", help="Path to the image (omit to open a file picker)")
    parser.add_argument("-p", "--prompt", default=DEFAULT_PROMPT, help="Override the default prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9931, help="Port of the Qwen llama-server")
    parser.add_argument("--out", default="output.wav", help="Where to save the audio")
    parser.add_argument("--speaker", default="EN-FEMALE-1-NEUTRAL", help="OuteTTS default speaker")
    parser.add_argument("--no-speak", action="store_true", help="Only print the text")
    parser.add_argument("--no-play", action="store_true", help="Save the WAV but don't play it")
    args = parser.parse_args()

    image = args.image or pick_file_dialog()
    if not image:
        image = input("Path to image: ").strip().strip("'\"")
    path = Path(image).expanduser()
    if not path.is_file():
        sys.exit(f"File not found: {path}")

    print(f"Image: {path}\nAsking Qwen...\n")
    try:
        text = describe(path, args.prompt, args.host, args.port)
    except urllib.error.URLError as e:
        sys.exit(
            f"Could not reach the Qwen server at {args.host}:{args.port} ({e.reason}).\n"
            f"Start it with:  llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port {args.port}"
        )

    print(f"{text}\n[{word_count(text)} words]\n")
    if not args.no_speak and text:
        speak(text, Path(args.out), args.speaker, play=not args.no_play)


if __name__ == "__main__":
    main()
