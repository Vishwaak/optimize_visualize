#!/usr/bin/env python3
"""
Image -> text (Qwen, streamed) -> speech (OuteTTS, pipelined).

How it is faster than "generate everything, then speak":
  * Qwen's text is streamed. As soon as a short clause is ready (~15-45 chars)
    it is handed to the TTS, while Qwen keeps writing the rest.
  * TTS and audio playback run in separate threads: chunk 1 is playing while
    chunk 2 is being synthesised.
  * --interactive loads OuteTTS ONCE and then describes many images, so you pay
    the model-loading time only on the first image.
  * Defaults to the smaller OuteTTS 0.6B model with Q8_0 quantisation.

NOTE: OuteTTS 0.4.4 has no real token-level streaming (GenerationType.STREAM is
not implemented), so the audio streams chunk by chunk, not word by word.

Setup:   pip install outetts --upgrade ; sudo apt install alsa-utils
Run:     llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port 9931
         python3 describe_and_speak.py testtest.png
         python3 describe_and_speak.py --interactive
         python3 describe_and_speak.py testtest.png --no-speak
         python3 describe_and_speak.py testtest.png --tts-model 1b --quant FP16
"""

import argparse
import base64
import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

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
MIN_CHARS = 15   # flush at punctuation (. , ; : ! ?) once we have at least this much
MAX_CHARS = 45   # otherwise flush at a space once the buffer reaches this size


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

    def feed(self, delta: str):
        self.buf += delta
        out = []
        while True:
            m = next((m for m in re.finditer(r"[.!?;:,]\s", self.buf) if m.end() >= MIN_CHARS), None)
            if m:
                out.append(self.buf[:m.end()])
                self.buf = self.buf[m.end():]
                continue
            if len(self.buf) >= MAX_CHARS:
                cut = self.buf.rfind(" ", 0, MAX_CHARS)
                if cut > 0:
                    out.append(self.buf[:cut])
                    self.buf = self.buf[cut + 1:]
                    continue
            break
        return [c for c in (clean(x) for x in out) if c]

    def flush(self):
        rest = clean(self.buf)
        self.buf = ""
        return [rest] if rest else []


# ------------------------------------------------------------- OuteTTS (voice)
def load_tts(model: str, quant: str, speaker_name: str):
    try:
        import outetts
    except ImportError:
        sys.exit("OuteTTS is not installed. Run:  pip install outetts --upgrade")

    models = {"0.6b": outetts.Models.VERSION_1_0_SIZE_0_6B, "1b": outetts.Models.VERSION_1_0_SIZE_1B}
    print(f"Loading OuteTTS {model} ({quant})... first run downloads the model.")
    t0 = time.time()
    interface = outetts.Interface(
        config=outetts.ModelConfig.auto_config(
            model=models[model],
            backend=outetts.Backend.LLAMACPP,
            quantization=getattr(outetts.LlamaCppQuantization, quant),
        )
    )
    speaker = interface.load_default_speaker(speaker_name)
    print(f"TTS ready in {time.time() - t0:.1f}s")
    return outetts, interface, speaker


class SpeechPipeline:
    """text chunk -> [synth thread] -> audio -> [play thread]. Chunk N plays while N+1 is synthesised."""

    def __init__(self, outetts, interface, speaker, t_start: float, play: bool = True):
        self.outetts, self.interface, self.speaker = outetts, interface, speaker
        self.t_start, self.play = t_start, play
        self.text_q, self.audio_q = queue.Queue(), queue.Queue()
        self.tmpdir = tempfile.mkdtemp(prefix="tts_")
        self.first_audio_reported = False
        self.synth_t = threading.Thread(target=self._synth, daemon=True)
        self.play_t = threading.Thread(target=self._play, daemon=True)
        self.synth_t.start()
        self.play_t.start()

    def say(self, text: str):
        self.text_q.put(text)

    def finish(self):
        self.text_q.put(None)
        self.synth_t.join()
        self.play_t.join()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _synth(self):
        i = 0
        while True:
            text = self.text_q.get()
            if text is None:
                self.audio_q.put(None)
                return
            try:
                out = self.interface.generate(config=self.outetts.GenerationConfig(
                    text=text,
                    speaker=self.speaker,
                    generation_type=self.outetts.GenerationType.REGULAR,
                ))
                path = os.path.join(self.tmpdir, f"chunk_{i}.wav")
                out.save(path)
                self.audio_q.put((text, path))
                i += 1
            except Exception as e:  # keep the pipeline alive if one chunk fails
                print(f"[tts] failed on '{text}': {e}", file=sys.stderr)

    def _play(self):
        player = next((p for p in ("aplay", "paplay", "ffplay") if shutil.which(p)), None)
        while True:
            item = self.audio_q.get()
            if item is None:
                return
            text, path = item
            if not self.first_audio_reported:
                print(f"[first audio ready after {time.time() - self.t_start:.1f}s]")
                self.first_audio_reported = True
            if not self.play:
                continue
            if player is None:
                print("No audio player found (sudo apt install alsa-utils).")
                self.play = False
                continue
            cmd = [player, path] if player != "ffplay" else \
                  [player, "-nodisp", "-autoexit", "-loglevel", "quiet", path]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ------------------------------------------------------------------------ main
def process_image(path: Path, args, tts):
    t_start = time.time()
    pipeline = SpeechPipeline(*tts, t_start, play=not args.no_play) if tts else None
    chunker = Chunker()
    full = []

    print(f"Image: {path}\n")
    try:
        for delta in stream_qwen(path, args.prompt, args.host, args.port):
            print(delta, end="", flush=True)
            full.append(delta)
            if pipeline:
                for piece in chunker.feed(delta):
                    pipeline.say(piece)
    except urllib.error.URLError as e:
        if pipeline:
            pipeline.finish()
        sys.exit(
            f"\nCould not reach the Qwen server at {args.host}:{args.port} ({e.reason}).\n"
            f"Start it with:  llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port {args.port}"
        )
    text = clean("".join(full))
    print(f"\n\n[Qwen done in {time.time() - t_start:.1f}s | {len(text.split())} words]")

    if pipeline:
        for piece in chunker.flush():
            pipeline.say(piece)
        pipeline.finish()
        print(f"[all done in {time.time() - t_start:.1f}s]\n")


def main():
    p = argparse.ArgumentParser(description="Describe an image with Qwen, then speak it with OuteTTS (streamed).")
    p.add_argument("image", nargs="?", help="Path to the image")
    p.add_argument("-p", "--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9931, help="Port of the Qwen llama-server")
    p.add_argument("--interactive", action="store_true", help="Keep TTS loaded and handle many images")
    p.add_argument("--tts-model", choices=["0.6b", "1b"], default="0.6b")
    p.add_argument("--quant", default="Q8_0", help="GGUF quantisation: FP16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, ...")
    p.add_argument("--speaker", default="EN-FEMALE-1-NEUTRAL")
    p.add_argument("--no-speak", action="store_true", help="Only print the text")
    p.add_argument("--no-play", action="store_true", help="Synthesise but don't play")
    args = p.parse_args()

    if not args.image and not args.interactive:
        p.error("give an image path or use --interactive")

    tts = None if args.no_speak else load_tts(args.tts_model, args.quant, args.speaker)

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
