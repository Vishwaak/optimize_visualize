#!/usr/bin/env python3
"""
Describe a robot camera image using a local llama.cpp server.

Output: ONE paragraph of 50-100 words that describes the scene and says
what (if anything) is blocking the robot from moving forward.

Usage:
    python3 describe_image.py                  # opens a file picker
    python3 describe_image.py photo.png        # describe a specific image
    python3 describe_image.py photo.png --port 8080
    python3 describe_image.py photo.png -p "Your own question"   # override the prompt

Start the server first, e.g.:
    llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port 9931

Uses only the Python standard library (no pip install needed).
"""

import argparse
import base64
import json
import mimetypes
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

MIN_WORDS = 50
MAX_WORDS = 100
MAX_ATTEMPTS = 3

SYSTEM_PROMPT = (
    "You are the vision system of a mobile robot. You look at the image from the "
    "robot's front camera and report what you see and whether the robot can move forward."
)

DEFAULT_PROMPT = (
    f"This is the view from the robot's front camera. Write ONE plain paragraph of "
    f"{MIN_WORDS} to {MAX_WORDS} words. First describe the scene briefly. Then state "
    "clearly what is blocking the robot from moving forward: name the obstacle and say "
    "where it is (for example directly ahead, left, or right) and how close it is. "
    "If the path ahead is clear, say that instead. Do not use lists, bullet points, "
    "headings, or markdown."
)


def pick_file_dialog():
    """Open a simple file picker (needs tkinter: sudo apt install python3-tk)."""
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
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def clean(text: str) -> str:
    """Flatten to a single plain paragraph (strip markdown, bullets, newlines)."""
    text = re.sub(r"[*_#`]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


def word_count(text: str) -> int:
    return len(text.split())


def chat(messages, host: str, port: int, max_tokens: int) -> str:
    url = f"http://{host}:{port}/v1/chat/completions"
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        # Skip the long "thinking" phase on Qwen3.x models (ignored if unsupported)
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"].get("content") or ""


def describe(image_path: Path, prompt: str, host: str, port: int) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    best = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        text = clean(chat(messages, host, port, max_tokens=400))
        n = word_count(text)
        if MIN_WORDS <= n <= MAX_WORDS:
            return text
        # Keep the attempt closest to the target range as a fallback
        if not best or abs(n - 75) < abs(word_count(best) - 75):
            best = text
        if attempt < MAX_ATTEMPTS:
            direction = "too long" if n > MAX_WORDS else "too short"
            messages.append({"role": "assistant", "content": text})
            messages.append({
                "role": "user",
                "content": (
                    f"That was {n} words, which is {direction}. Rewrite it as one plain "
                    f"paragraph of between {MIN_WORDS} and {MAX_WORDS} words. Still describe "
                    "the scene and say what is blocking the robot from moving forward. "
                    "No lists or markdown."
                ),
            })
    return best


def main():
    parser = argparse.ArgumentParser(description="Describe a robot camera image with a local llama.cpp server.")
    parser.add_argument("image", nargs="?", help="Path to the image (omit to open a file picker)")
    parser.add_argument("-p", "--prompt", default=DEFAULT_PROMPT, help="Override the default prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9931)
    args = parser.parse_args()

    image = args.image or pick_file_dialog()
    if not image:
        image = input("Path to image: ").strip().strip("'\"")
    path = Path(image).expanduser()
    if not path.is_file():
        sys.exit(f"File not found: {path}")

    print(f"Image: {path}\nAsking the model...\n")
    try:
        text = describe(path, args.prompt, args.host, args.port)
    except urllib.error.URLError as e:
        sys.exit(
            f"Could not reach the server at {args.host}:{args.port} ({e.reason}).\n"
            "Is llama-server running? Start it with:\n"
            f"  llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port {args.port}"
        )

    print(text)
    print(f"\n[{word_count(text)} words]")


if __name__ == "__main__":
    main()
