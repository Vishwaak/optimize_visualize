#!/usr/bin/env python3
"""
Describe an image using a local llama.cpp server (OpenAI-compatible API).

Usage:
    python3 describe_image.py                      # opens a file picker
    python3 describe_image.py photo.jpg            # describe a specific image
    python3 describe_image.py photo.jpg -p "What objects are on the desk?"
    python3 describe_image.py photo.jpg --port 8080

Start the server first, e.g.:
    llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port 9931

Uses only the Python standard library (no pip install needed).
"""

import argparse
import base64
import json
import mimetypes
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_PROMPT = (
    "Describe this image in detail. Mention the main objects, people, "
    "setting, colors, any visible text, and the overall scene."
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


def describe(image_path: Path, prompt: str, host: str, port: int, max_tokens: int):
    url = f"http://{host}:{port}/v1/chat/completions"
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req, timeout=300) as resp:
        # Server-sent events: each line looks like "data: {...}"
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                delta = json.loads(chunk)["choices"][0]["delta"]
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            text = delta.get("content")
            if text:
                print(text, end="", flush=True)
    print()


def main():
    parser = argparse.ArgumentParser(description="Describe an image with a local llama.cpp server.")
    parser.add_argument("image", nargs="?", help="Path to the image (omit to open a file picker)")
    parser.add_argument("-p", "--prompt", default=DEFAULT_PROMPT, help="Question or instruction for the model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9931)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    image = args.image or pick_file_dialog()
    if not image:
        image = input("Path to image: ").strip().strip("'\"")
    path = Path(image).expanduser()
    if not path.is_file():
        sys.exit(f"File not found: {path}")

    print(f"Image: {path}\nAsking the model...\n")
    try:
        describe(path, args.prompt, args.host, args.port, args.max_tokens)
    except urllib.error.URLError as e:
        sys.exit(
            f"Could not reach the server at {args.host}:{args.port} ({e.reason}).\n"
            "Is llama-server running? Start it with:\n"
            f"  llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port {args.port}"
        )


if __name__ == "__main__":
    main()
