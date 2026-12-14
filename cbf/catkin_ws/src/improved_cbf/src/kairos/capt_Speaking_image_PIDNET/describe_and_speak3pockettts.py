#!/usr/bin/env python3
"""
Image -> text (Qwen, streamed) -> speech (Kyutai Pocket TTS, streamed).

Pocket TTS is a ~100M parameter model made to run on CPU. It yields audio in small
pieces as they are decoded, so sound starts almost immediately and keeps playing while
the rest is still being generated. Qwen's text is streamed as well: short clauses are
handed to the TTS while Qwen is still writing.

Setup (a virtual environment is recommended, see below):
    python3 -m venv ~/venvs/robot-tts && source ~/venvs/robot-tts/bin/activate
    pip install pocket-tts --extra-index-url https://download.pytorch.org/whl/cpu
    sudo apt install alsa-utils            # provides 'aplay' for playback

Run (the Qwen server must already be running):
    llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port 9931
    python3 describe_and_speak.py testtest.png
    python3 describe_and_speak.py --interactive            # load once, many images
    python3 describe_and_speak.py testtest.png --voice marius
    python3 describe_and_speak.py testtest.png --no-speak  # text only
    python3 describe_and_speak.py testtest.png --wait-full # speak after Qwen finishes
"""

import argparse
import base64
import json
import mimetypes
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- Qwen (text)
TARGET_WORDS = 10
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

# When to hand a piece of text to the TTS
MIN_CHARS = 15        # flush at punctuation (. , ; : ! ?) once we have at least this much
MAX_CHARS = 45        # otherwise flush at a space once the buffer reaches this size
FIRST_MIN_CHARS = 8   # the first chunk is smaller so sound starts sooner
FIRST_MAX_CHARS = 20


def clean(text: str) -> str:
    text = re.sub(r"[*_#`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def image_to_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    if mime is None or not mime.startswith("image/"):
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def stream_qwen(image_path: Path, prompt: str, host: str, port: int):
    """Yield text pieces from the llama-server as they are generated."""
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
                {"type": "text", "text": prompt},
            ]},
        ],
        "max_tokens": 60,
        "temperature": 0.2,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                return
            try:
                delta = json.loads(chunk)["choices"][0]["delta"]
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            if delta.get("content"):
                yield delta["content"]


class Chunker:
    """Collects streamed text and releases it in small speakable pieces."""

    def __init__(self):
        self.buf = ""
        self.first = True

    def feed(self, delta: str):
        self.buf += delta
        out = []
        while True:
            min_c = FIRST_MIN_CHARS if self.first else MIN_CHARS
            max_c = FIRST_MAX_CHARS if self.first else MAX_CHARS
            m = next((m for m in re.finditer(r"[.!?;:,]\s", self.buf) if m.end() >= min_c), None)
            if m:
                out.append(self.buf[:m.end()])
                self.buf = self.buf[m.end():]
                self.first = False
                continue
            if len(self.buf) >= max_c:
                cut = self.buf.rfind(" ", 0, max_c)
                if cut > 0:
                    out.append(self.buf[:cut])
                    self.buf = self.buf[cut + 1:]
                    self.first = False
                    continue
            break
        return [c for c in (clean(x) for x in out) if c]

    def flush(self):
        rest = clean(self.buf)
        self.buf = ""
        return [rest] if rest else []


# ------------------------------------------------------- Pocket TTS (voice)
def load_tts(voice: str):
    try:
        from pocket_tts import TTSModel
    except ImportError:
        sys.exit("Pocket TTS is not installed. Run:\n"
                 "  pip install pocket-tts --extra-index-url https://download.pytorch.org/whl/cpu")
    print("Loading Pocket TTS (first run downloads the model)...")
    t0 = time.time()
    model = TTSModel.load_model()
    state = model.get_state_for_audio_prompt(voice)
    print(f"TTS ready in {time.time() - t0:.1f}s (voice: {voice})")
    return model, state


def to_numpy(audio) -> np.ndarray:
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def player_cmd(sample_rate: int):
    """Command that plays raw 16-bit mono PCM read from stdin."""
    if shutil.which("aplay"):
        return ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1"]
    if shutil.which("paplay"):
        return ["paplay", "--raw", f"--rate={sample_rate}", "--format=s16le", "--channels=1"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
                "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "-"]
    return None


class SpeechStream:
    """Text chunks in -> Pocket TTS audio pieces -> one audio player, written as they arrive."""

    def __init__(self, model, state, t_start: float, play: bool = True):
        self.model, self.state, self.t_start, self.play = model, state, t_start, play
        self.text_q = queue.Queue()
        self.proc = None
        self.first_audio = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def say(self, text: str):
        self.text_q.put(text)

    def finish(self):
        self.text_q.put(None)
        self.thread.join()
        if self.proc:
            try:
                self.proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            self.proc.wait()

    def _start_player(self):
        cmd = player_cmd(self.model.sample_rate) if self.play else None
        if cmd is None:
            if self.play:
                print("No audio player found (sudo apt install alsa-utils).")
            self.play = False
            return
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _run(self):
        while True:
            text = self.text_q.get()
            if text is None:
                return
            try:
                for audio in self.model.generate_audio_stream(self.state, text):
                    if self.first_audio is None:
                        self.first_audio = time.time() - self.t_start
                        print(f"[first audio after {self.first_audio:.1f}s]")
                    if self.proc is None and self.play:
                        self._start_player()
                    if self.proc is not None:
                        pcm = (np.clip(to_numpy(audio), -1, 1) * 32767).astype("<i2").tobytes()
                        try:
                            self.proc.stdin.write(pcm)
                            self.proc.stdin.flush()
                        except (BrokenPipeError, OSError):
                            self.play = False
                            self.proc = None
            except Exception as e:  # keep going if one chunk fails
                print(f"[tts] failed on '{text}': {e}", file=sys.stderr)


# ------------------------------------------------------------------------ main
def process_image(path: Path, args, tts):
    t_start = time.time()
    speech = SpeechStream(*tts, t_start, play=not args.no_play) if tts else None
    chunker = Chunker()
    full = []

    print(f"Image: {path}\n")
    try:
        for delta in stream_qwen(path, args.prompt, args.host, args.port):
            print(delta, end="", flush=True)
            full.append(delta)
            if speech and not args.wait_full:
                for piece in chunker.feed(delta):
                    speech.say(piece)
    except urllib.error.URLError as e:
        if speech:
            speech.finish()
        sys.exit(
            f"\nCould not reach the Qwen server at {args.host}:{args.port} ({e.reason}).\n"
            f"Start it with:  llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port {args.port}"
        )
    text = clean("".join(full))
    print(f"\n\n[Qwen done in {time.time() - t_start:.1f}s | {len(text.split())} words]")

    if speech:
        if args.wait_full:
            speech.say(text)
        else:
            for piece in chunker.flush():
                speech.say(piece)
        speech.finish()
        print(f"[all done in {time.time() - t_start:.1f}s]\n")


def main():
    p = argparse.ArgumentParser(description="Describe an image with Qwen, then speak it with Pocket TTS (streamed).")
    p.add_argument("image", nargs="?", help="Path to the image")
    p.add_argument("-p", "--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9931, help="Port of the Qwen llama-server")
    p.add_argument("--interactive", action="store_true", help="Keep TTS loaded and handle many images")
    p.add_argument("--voice", default="alba",
                   help="Built-in voice (alba, marius, javert, jean, anna, vera, ...) or a path/URL to a voice WAV")
    p.add_argument("--no-speak", action="store_true", help="Only print the text")
    p.add_argument("--no-play", action="store_true", help="Synthesise but don't play")
    p.add_argument("--wait-full", action="store_true",
                   help="Wait for Qwen to finish before speaking (smoother intonation, slightly later start)")
    args = p.parse_args()

    if not args.image and not args.interactive:
        p.error("give an image path or use --interactive")

    tts = None if args.no_speak else load_tts(args.voice)

    if args.image:
        path = Path(args.image).expanduser()
        if not path.is_file():
            sys.exit(f"File not found: {path}")
        process_image(path, args, tts)

    if args.interactive:
        while True:
            try:
                raw = input("Image path (or q to quit): ").strip().strip("'\"")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if raw.lower() in ("q", "quit", "exit"):
                break
            path = Path(raw).expanduser()
            if not path.is_file():
                print(f"File not found: {path}")
                continue
            process_image(path, args, tts)


if __name__ == "__main__":
    main()
