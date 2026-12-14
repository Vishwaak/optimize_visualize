#!/usr/bin/env python3
"""
Several pictures from one camera at the same time -> Qwen (parallel requests) -> Pocket TTS.

Every picture is sent to the Qwen llama-server as its own request, and all requests run at
once. As soon as the answer for picture 1 is ready it starts being spoken, while the other
pictures are still being processed. Answers are always spoken in order (picture 1, 2, 3, 4),
no matter which one finishes first.

IMPORTANT - start the Qwen server with parallel slots, otherwise the requests just queue:
    llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port 9931 -np 4 -c 20480
  (-np 4 = four parallel slots; -c is shared between slots, ~5000 tokens per image slot.
   If 'llama serve' rejects these flags, use the llama-server binary with the same flags.)

Setup (virtual environment recommended):
    python3 -m venv ~/venvs/robot-tts && source ~/venvs/robot-tts/bin/activate
    pip install pocket-tts pillow --extra-index-url https://download.pytorch.org/whl/cpu
    sudo apt install alsa-utils

Run:
    python3 describe_and_speak.py shot1.png shot2.png shot3.png shot4.png
    python3 describe_and_speak.py shot*.png                       # same, using a wildcard
    python3 describe_and_speak.py ./my_pictures                   # every image in a folder (sorted by name)
    python3 describe_and_speak.py ./my_pictures --parallel 4      # 4 at a time, the rest wait their turn
    python3 describe_and_speak.py a.png b.png c.png d.png --labels first second third fourth
    python3 describe_and_speak.py --watch ~/cbf/catkin_ws/src/improved_cbf/data   # speak every new capture
    python3 describe_and_speak.py --interactive          # load TTS once, then type 4 paths at a time
    python3 describe_and_speak.py shot*.png --no-speak
"""

import argparse
import base64
import io
import json
import mimetypes
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- Qwen (text)
MAX_SIDE = 640   # images are shrunk to this size (needs pillow) -> far fewer image tokens, faster

SYSTEM_PROMPT = (
    "You are the vision system of a mobile robot. You look at one picture from the robot's "
    "front camera and report very briefly whether something blocks the robot."
)


def make_prompt(index: int, total: int) -> str:
    which = (f"This is picture {index} of {total} taken by the robot's front camera."
             if total > 1 else "This is the view from the robot's front camera.")
    return (
        f"{which} Reply with ONE "
        "short sentence of about 8 words saying what is blocking the robot from moving forward "
        "and where (ahead, left, or right). If the path is clear, say that instead. "
        "No lists, no markdown, no extra text."
    )


def clean(text: str) -> str:
    text = re.sub(r"[*_#`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def image_to_data_url(path: Path, max_side: int) -> str:
    """Base64 data URL; shrinks the image first if pillow is installed."""
    try:
        from PIL import Image
        img = Image.open(path).convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except ImportError:
        mime, _ = mimetypes.guess_type(path.name)
        if mime is None or not mime.startswith("image/"):
            mime = "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def ask_qwen(path: Path, index: int, total: int, host: str, port: int, max_side: int) -> str:
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_to_data_url(path, max_side)}},
                {"type": "text", "text": make_prompt(index, total)},
            ]},
        ],
        "max_tokens": 40,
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
    return clean(data["choices"][0]["message"].get("content") or "")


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


def resolve_sink(pattern):
    """Find the PulseAudio/PipeWire sink whose name contains `pattern` (e.g. 'sof' = the laptop speaker).
    Returns the full sink name, or None to use the system default output."""
    if not pattern:
        return None
    try:
        out = subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        print("[audio] 'pactl' not found, using the default output device.", file=sys.stderr)
        return None
    names = [ln.split("\t")[1] for ln in out.splitlines() if "\t" in ln]
    matches = [n for n in names if pattern.lower() in n.lower()]
    if not matches:
        print(f"[audio] No output device matches '{pattern}'. Available: {names}. Using the default.",
              file=sys.stderr)
        return None
    best = next((n for n in matches if "speaker" in n.lower()), matches[0])
    print(f"[audio] Playing on: {best}")
    return best


def player_cmd(sample_rate: int, sink: str = None):
    """Command that plays raw 16-bit mono PCM read from stdin (optionally on a chosen sink)."""
    if sink and shutil.which("paplay"):
        return ["paplay", f"--device={sink}", "--raw", f"--rate={sample_rate}",
                "--format=s16le", "--channels=1"]
    if shutil.which("aplay"):
        return ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1"]
    if shutil.which("paplay"):
        return ["paplay", "--raw", f"--rate={sample_rate}", "--format=s16le", "--channels=1"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
                "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "-"]
    return None


class SpeechStream:
    """Text in -> Pocket TTS audio pieces -> one audio player, written as they arrive."""

    def __init__(self, model, state, t_start: float, play: bool = True, sink: str = None):
        self.model, self.state, self.t_start, self.play = model, state, t_start, play
        self.sink = sink
        self.text_q = queue.Queue()
        self.proc = None
        self.first_audio = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def say(self, text: str):
        self.text_q.put(text)

    def mark_start(self):
        """Reset the 'first audio after X s' timer (used in --watch mode)."""
        self.t_start = time.time()
        self.first_audio = None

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
        cmd = player_cmd(self.model.sample_rate, self.sink) if self.play else None
        if cmd is None:
            if self.play:
                print("No audio player found (sudo apt install alsa-utils).")
            self.play = False
            return
        env = {**os.environ, **({"PULSE_SINK": self.sink} if self.sink else {})}
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env,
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
                            self.proc = None   # the next sentence starts a fresh player
            except Exception as e:  # keep going if one sentence fails
                print(f"[tts] failed on '{text}': {e}", file=sys.stderr)


# ------------------------------------------------------------------------ main
def process_images(paths, labels, args, tts):
    """Send all images to Qwen at once; print and speak the answers in order."""
    t_start = time.time()
    speech = SpeechStream(*tts, t_start, play=not args.no_play, sink=getattr(args, "sink_name", None)) if tts else None
    total = len(paths)
    names = [(labels[i] if labels and i < len(labels) else f"picture {i + 1}") for i in range(total)]

    print(f"Sending {total} pictures to Qwen ({max(1, min(total, args.parallel))} at a time)...\n")
    pool = ThreadPoolExecutor(max_workers=max(1, min(total, args.parallel)))
    futures = [pool.submit(ask_qwen, p, i + 1, total, args.host, args.port, args.max_side)
               for i, p in enumerate(paths)]
    try:
        # Wait in a fixed order, so speech is always picture 1, 2, 3, 4...
        for name, fut in zip(names, futures):
            text = fut.result()
            print(f"[{time.time() - t_start:4.1f}s] {name.capitalize()}: {text}", flush=True)
            if speech and text:
                # Only speak a name first if the user asked for labels with --labels
                speech.say(f"{name.capitalize()}: {text}" if labels else text)
    except urllib.error.URLError as e:
        if speech:
            speech.finish()
        sys.exit(
            f"\nCould not reach the Qwen server at {args.host}:{args.port} ({e.reason}).\n"
            f"Start it with:  llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M "
            f"--port {args.port} -np 4 -c 20480"
        )
    finally:
        pool.shutdown(wait=False)

    print(f"\n[all Qwen answers ready in {time.time() - t_start:.1f}s]")
    if speech:
        speech.finish()
        print(f"[all done in {time.time() - t_start:.1f}s]\n")


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def natural_key(path: Path):
    """Sort 'img2.png' before 'img10.png'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def resolve(raw_paths):
    """Turn file and/or folder arguments into a list of image files."""
    paths = []
    for raw in raw_paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            found = sorted((f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS), key=natural_key)
            if not found:
                print(f"No images found in folder: {p}")
                return None
            paths.extend(found)
        elif p.is_file():
            paths.append(p)
        else:
            print(f"Not found: {p}")
            return None
    return paths


def wait_until_written(path: Path, timeout: float = 5.0) -> bool:
    """True once the file has stopped growing (cv2.imwrite may still be writing it)."""
    deadline = time.time() + timeout
    last = -1
    while time.time() < deadline:
        try:
            size = path.stat().st_size
        except OSError:
            return False
        if size > 0 and size == last:
            return True
        last = size
        time.sleep(0.15)
    return False


def watch_folder(folder: Path, args, tts, stop: threading.Event = None):
    """Describe + speak every NEW image that appears in `folder` (e.g. saved by joy_camera_capture)."""
    stop = stop or threading.Event()
    speech = SpeechStream(*tts, time.time(), play=not args.no_play, sink=getattr(args, "sink_name", None)) if tts else None
    seen = set() if args.include_existing else {f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS}
    pool = ThreadPoolExecutor(max_workers=max(1, args.parallel))
    pending = queue.Queue()   # (path, future, time_seen) in arrival order -> spoken in that order

    def consumer():
        while True:
            item = pending.get()
            if item is None:
                return
            path, fut, t0 = item
            try:
                text = fut.result()
            except Exception as e:
                print(f"[error] {path.name}: {e}", file=sys.stderr)
                continue
            print(f"[{time.time() - t0:4.1f}s] {path.name}: {text}", flush=True)
            if speech and text:
                speech.mark_start()
                speech.say(text)

    worker = threading.Thread(target=consumer, daemon=True)
    worker.start()
    print(f"Watching {folder} for new images (press L2 to capture). Ctrl+C to stop.\n")
    try:
        while not stop.is_set():
            new = sorted((f for f in folder.iterdir()
                          if f.suffix.lower() in IMAGE_EXTS and f not in seen), key=natural_key)
            for f in new:
                seen.add(f)
                if not wait_until_written(f):
                    print(f"[skip] could not read {f.name}", file=sys.stderr)
                    continue
                print(f"New image: {f.name}")
                fut = pool.submit(ask_qwen, f, 1, 1, args.host, args.port, args.max_side)
                pending.put((f, fut, time.time()))
            stop.wait(0.3)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        pending.put(None)
        worker.join(timeout=60)
        pool.shutdown(wait=False)
        if speech:
            speech.finish()


def main():
    ap = argparse.ArgumentParser(description="Describe several pictures from one camera at once and speak the results.")
    ap.add_argument("images", nargs="*",
                    help="Image files and/or a folder, e.g. shot1.png shot2.png or ./my_pictures")
    ap.add_argument("--labels", nargs="+", default=None,
                    help="Optional names to speak before each answer (default: none, only the answer is spoken)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9931, help="Port of the Qwen llama-server")
    ap.add_argument("--parallel", type=int, default=4,
                    help="How many images to send to Qwen at once (match the server's -np). Default 4")
    ap.add_argument("--max-side", type=int, default=MAX_SIDE,
                    help="Shrink images so the longest side is this many pixels (needs pillow)")
    ap.add_argument("--watch", metavar="FOLDER",
                    help="Keep running and describe + speak every new image that appears in FOLDER")
    ap.add_argument("--include-existing", action="store_true",
                    help="With --watch: also process the images already in the folder at start")
    ap.add_argument("--interactive", action="store_true", help="Keep TTS loaded; type image paths repeatedly")
    ap.add_argument("--voice", default="alba",
                    help="Built-in voice (alba, marius, javert, jean, anna, vera, ...) or a path/URL to a voice WAV")
    ap.add_argument("--audio-device", default="sof",
                    help="Part of the output device name to play on (default 'sof' = laptop speaker "
                         "'Speaker - sof-soundwire'). List devices with: pactl list short sinks. "
                         "Use '' for the system default.")
    ap.add_argument("--no-speak", action="store_true", help="Only print the text")
    ap.add_argument("--no-play", action="store_true", help="Synthesise but don't play")
    args = ap.parse_args()

    if not args.images and not args.interactive and not args.watch:
        ap.error("give image paths, or use --watch FOLDER, or --interactive")

    tts = None if args.no_speak else load_tts(args.voice)
    args.sink_name = None if args.no_speak else resolve_sink(args.audio_device)

    if args.watch:
        folder = Path(args.watch).expanduser()
        if not folder.is_dir():
            sys.exit(f"Not a folder: {folder}")
        watch_folder(folder, args, tts)
        return

    if args.images:
        paths = resolve(args.images)
        if paths is None:
            sys.exit(1)
        process_images(paths, args.labels, args, tts)

    if args.interactive:
        while True:
            try:
                line = input("Image paths, space separated (or q to quit): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if line.lower() in ("q", "quit", "exit"):
                break
            if not line:
                continue
            paths = resolve(shlex.split(line))
            if paths:
                process_images(paths, args.labels, args, tts)


if __name__ == "__main__":
    main()
