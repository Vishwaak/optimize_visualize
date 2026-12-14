#!/usr/bin/env python3
"""
One ROS node: press L2 on the PS5 controller -> grab the camera frame -> Qwen describes
what blocks the robot -> Pocket TTS speaks it.   (joy_camera_capture + describe_and_speak)

It does NOT use cv_bridge or OpenCV (they are built for numpy 1.x, Pocket TTS needs numpy 2).
The ROS Image message is converted to a picture with numpy + Pillow instead.

Setup (Pocket TTS needs Python >= 3.10, check with: python3 --version):
    source /opt/ros/noetic/setup.bash
    source ~/cbf/catkin_ws/devel/setup.bash
    python3 -m venv --system-site-packages ~/venvs/robot-tts   # sees rospy, but its own numpy wins
    source ~/venvs/robot-tts/bin/activate
    pip install pocket-tts pillow --extra-index-url https://download.pytorch.org/whl/cpu
    sudo apt install alsa-utils

Run (Qwen server and roscore/simulation must be running):
    llama serve -hf bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q4_K_M --port 9931 -np 2 -c 10240
    python3 robot_vision_speaker.py
    python3 robot_vision_speaker.py _voice:=marius _save_dir:=""        # ROS-style overrides

ROS parameters (all optional):
    _image_topic _joy_topic _l2_axis _l2_threshold _save_dir ("" = don't save PNGs)
    _qwen_host _qwen_port _max_side _parallel _voice _speak (false = text only)
    _volume        speech loudness multiplier (1.0 normal, 2.0 twice as loud; >~3 distorts)
    _hw_volume     controller speaker volume byte over Bluetooth (default 100 = 0x64; try 80 or 60
                   if the voice sounds harsh/distorted)
    _haptics       true (default): also run the obstacle vibration (haptic_node7_bt.py) in this same
                   node over Bluetooth. Only ONE program may use the controller, so speech and
                   vibration live in one node. Its parameters are the ones of your haptic node
                   (_source, _master, _calibration_file, _participant_id, ...) plus
                   _bt_haptic_gain (0..1, default 0.5; lower = weaker vibration),
                   _bt_haptic_layout (stereo3k|mono6k), _bt_swap_lr (true if left/right are swapped).
                   Needs haptic_node7_bt.py, haptic_core5_bt.py, haptic_core5.py in the same folder.
    _audio_device  where the speech plays:
                   "controller_bt"  the PS5 controller's built-in speaker over BLUETOOTH. Needs
                                    ds5_bt_speaker.py in the same folder, the controller connected
                                    by Bluetooth, and no other program (e.g. DualSense Client)
                                    using it. If it is not available the sentence is spoken on the
                                    default output instead, and it is retried at the next L2 press.
                   "controller"     the controller's speaker over the USB CABLE
                   other text       part of an output device's name or description
                   ""               system default
                   List devices with: pactl list sinks | grep -E "Name:|Description:|Channel Map:"

Example (Bluetooth controller speaker, twice as loud):
    python3 robot_vision_speakerv1.4.py _audio_device:=controller_bt _volume:=1.0
"""

import base64
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    from PIL import Image as PILImage
except ImportError:
    sys.exit("Pillow is missing. Run:  pip install pillow")

try:
    import rospy
    from sensor_msgs.msg import Image, Joy
except ImportError:
    sys.exit("rospy not found. Source ROS first (source /opt/ros/noetic/setup.bash) and create the "
             "venv with --system-site-packages.")

# Optional: speech on the controller's speaker over Bluetooth (file next to this script)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from ds5_bt_speaker import DualSenseBTSpeaker, get_shared_speaker, configure as bt_configure
except ImportError:
    DualSenseBTSpeaker = get_shared_speaker = bt_configure = None
BT_ALIASES = ("controller_bt", "controller-bt", "bt")

# ---------------------------------------------------------------- Qwen (text)
SYSTEM_PROMPT = (
    "You are the vision system of a mobile robot. You look at one picture from the robot's "
    "front camera and report very briefly whether something blocks the robot."
)
PROMPT = (
    "This is the view from the robot's front camera. Reply with ONE short sentence of about "
    "10 words saying what is blocking the robot from moving forward and where (ahead, left, "
    "or right). If the path is clear, say that instead. No lists, no markdown, no extra text."
)


def clean(text: str) -> str:
    text = re.sub(r"[*_#`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def ros_image_to_pil(msg) -> "PILImage.Image":
    """sensor_msgs/Image -> PIL image, without cv_bridge."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1, "8UC1": 1, "8UC3": 3}
    if msg.encoding not in channels:
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")
    ch = channels[msg.encoding]
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    arr = arr[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
    if msg.encoding in ("bgr8", "bgra8"):
        arr = arr[:, :, [2, 1, 0] + ([3] if ch == 4 else [])]
    if ch == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif ch == 4:
        arr = arr[:, :, :3]
    return PILImage.fromarray(np.ascontiguousarray(arr), "RGB")


def pil_to_data_url(img, max_side: int) -> str:
    small = img.copy()
    small.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def ask_qwen(data_url: str, host: str, port: int) -> str:
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": PROMPT},
            ]},
        ],
        "max_tokens": 60,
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
        sys.exit("Pocket TTS is not installed (needs Python >= 3.10). Run:\n"
                 "  pip install pocket-tts --extra-index-url https://download.pytorch.org/whl/cpu")
    rospy.loginfo("Loading Pocket TTS (first run downloads the model)...")
    t0 = time.time()
    model = TTSModel.load_model()
    state = model.get_state_for_audio_prompt(voice)
    rospy.loginfo("TTS ready in %.1fs (voice: %s)", time.time() - t0, voice)
    return model, state


def to_numpy(audio) -> np.ndarray:
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


REAR_MAP = "front-left,front-right,rear-left,rear-right"


def list_sinks():
    """All PulseAudio/PipeWire output devices: name, description, channel map."""
    try:
        out = subprocess.run(["pactl", "list", "sinks"], capture_output=True, text=True, timeout=5,
                             env={**os.environ, "LC_ALL": "C"}).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    sinks = []
    for block in re.split(r"\n(?=Sink #)", out):
        name = re.search(r"^\s*Name:\s*(.+)$", block, re.M)
        desc = re.search(r"^\s*Description:\s*(.+)$", block, re.M)
        cmap = re.search(r"^\s*Channel Map:\s*(.+)$", block, re.M)
        if name:
            sinks.append({"name": name.group(1).strip(),
                          "description": desc.group(1).strip() if desc else "",
                          "channel_map": cmap.group(1).strip() if cmap else ""})
    return sinks


def resolve_sink(pattern):
    """Find the output device whose name/description contains `pattern`; None = system default.
    If the device has four channels (the PS5 controller does: front = speaker/jack, rear = haptic
    coils), the speech is later sent to the FRONT channels only, so the coils stay silent."""
    if not pattern:
        return None
    sinks = list_sinks()
    if sinks is None:
        rospy.logwarn("[audio] 'pactl' not found, using the default output device.")
        return None
    matches = [x for x in sinks if pattern.lower() in (x["name"] + " " + x["description"]).lower()]
    if not matches:
        rospy.logwarn("[audio] No output device matches '%s'. Available: %s. Using the default.",
                      pattern, [f"{x['name']} ({x['description']})" for x in sinks])
        return None
    sink = matches[0]
    sink["four"] = "rear-left" in sink["channel_map"]
    rospy.loginfo("[audio] Playing on: %s (%s) | channels: %s%s", sink["description"], sink["name"],
                  sink["channel_map"] or "unknown",
                  " -> speech on FRONT channels only (rear = haptic coils stay silent)" if sink["four"] else "")
    return sink


def player_cmd(sample_rate: int, sink=None):
    if sink:
        if shutil.which("paplay"):
            cmd = ["paplay", f"--device={sink['name']}", "--raw", f"--rate={sample_rate}", "--format=s16le"]
            if sink["four"]:
                return cmd + ["--channels=4", f"--channel-map={REAR_MAP}"]
            return cmd + ["--channels=1"]
        rospy.logwarn("[audio] 'paplay' is needed to pick an output device "
                      "(sudo apt install pulseaudio-utils). Using the default output.")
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

    def __init__(self, model, state, gain: float = 1.0, sink=None, bt_factory=None):
        self.model, self.state, self.gain, self.sink = model, state, gain, sink
        self.bt_factory = bt_factory      # builds a DualSenseBTSpeaker (controller over Bluetooth)
        self.bt = None
        self._last_underruns = 0
        self.warned_clip = False
        # 4-channel device and a real sink -> we write 4-channel audio ourselves (see _to_pcm)
        self.four = bool(sink and sink.get("four") and shutil.which("paplay"))
        self.text_q = queue.Queue()
        self.proc = None
        self.t_start = time.time()
        self.first_audio = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def say(self, text: str):
        self.t_start, self.first_audio = time.time(), None
        self.text_q.put(text)

    def finish(self):
        self.text_q.put(None)
        self.thread.join(timeout=30)
        if self.bt:
            self.bt.drain(timeout=15)
            if not getattr(self.bt, "shared", False):    # the shared sender also carries the haptics
                self.bt.close()
            self.bt = None
        if self.proc:
            try:
                self.proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            self.proc.wait(timeout=10)

    def _start_player(self):
        cmd = player_cmd(self.model.sample_rate, self.sink)
        if cmd is None:
            rospy.logwarn("No audio player found (sudo apt install alsa-utils).")
            return
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _to_pcm(self, samples) -> bytes:
        mono = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        if not self.four:
            return mono.tobytes()
        # Front-left + front-right = the controller's speaker / jack, rear-left + rear-right = coils
        out = np.zeros((mono.size, 4), dtype="<i2")
        out[:, 0] = mono
        out[:, 1] = mono
        return out.tobytes()

    def _ensure_bt(self) -> bool:
        """Make sure the controller speaker (Bluetooth) is open; reopen it if the controller
        dropped. Returns False if it is not available right now."""
        if self.bt is not None and self.bt.error is None:
            return True
        if self.bt is not None:
            rospy.logwarn("[audio] %s - reconnecting...", self.bt.error)
            self.bt.close()
            self.bt = None
        try:
            self.bt = self.bt_factory()          # already open
            rospy.loginfo("[audio] Controller speaker (Bluetooth) ready on %s", self.bt.device)
            return True
        except RuntimeError as e:
            rospy.logwarn("[audio] Controller speaker not available: %s\n"
                          "        Speaking this sentence on the default output instead.", e)
            return False

    def _run(self):
        while True:
            text = self.text_q.get()
            if text is None:
                return
            use_bt = self._ensure_bt() if self.bt_factory else False
            try:
                for audio in self.model.generate_audio_stream(self.state, text):
                    if self.first_audio is None:
                        self.first_audio = time.time() - self.t_start
                        rospy.loginfo("[first audio after %.1fs]", self.first_audio)
                    samples = to_numpy(audio) * self.gain
                    if not self.warned_clip and np.mean(np.abs(samples) > 1.0) > 0.01:
                        rospy.logwarn("[audio] volume %.1fx is clipping, the voice may sound "
                                      "distorted. Try a lower _volume.", self.gain)
                        self.warned_clip = True
                    if use_bt:
                        self.bt.write(samples, self.model.sample_rate)   # queued, paced by its own thread
                        continue
                    if self.proc is None:
                        self._start_player()
                    if self.proc is not None:
                        pcm = self._to_pcm(samples)
                        try:
                            self.proc.stdin.write(pcm)
                            self.proc.stdin.flush()
                        except (BrokenPipeError, OSError):
                            self.proc = None   # next sentence starts a fresh player
            except Exception as e:
                rospy.logerr("[tts] failed on '%s': %s", text, e)
            if use_bt and self.bt is not None:
                try:
                    self.bt.mark_end()
                    if self.bt.underruns != self._last_underruns:
                        rospy.logwarn("[audio] the voice ran dry %d time(s): text-to-speech is slower "
                                      "than real time on this machine (it will sound choppy).",
                                      self.bt.underruns - self._last_underruns)
                        self._last_underruns = self.bt.underruns
                except Exception:
                    pass


# ------------------------------------------------------------------ ROS node
class RobotVisionSpeaker:
    def __init__(self, speech):
        self.speech = speech
        p = rospy.get_param
        self.image_topic = p("~image_topic", "/robot/front_rgbd_camera/rgb/image_raw")
        self.joy_topic = p("~joy_topic", "/joy")
        self.l2_axis = int(p("~l2_axis", 2))
        self.l2_threshold = float(p("~l2_threshold", 0.0))   # Linux joy_node: 1.0 -> -1.0 when pressed
        self.save_dir = os.path.expanduser(
            p("~save_dir", "/home/developer/cbf/catkin_ws/src/improved_cbf/data"))
        self.qwen_host = p("~qwen_host", "127.0.0.1")
        self.qwen_port = int(p("~qwen_port", 9931))
        self.max_side = int(p("~max_side", 640))
        parallel = int(p("~parallel", 2))

        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)

        self.lock = threading.Lock()
        self.latest_msg = None
        self.l2_was_pressed = False
        self.count = 0
        self.pool = ThreadPoolExecutor(max_workers=max(1, parallel))
        self.pending = queue.Queue()      # futures in press order -> spoken in that order
        self.consumer = threading.Thread(target=self._consume, daemon=True)
        self.consumer.start()

        rospy.Subscriber(self.image_topic, Image, self._image_cb, queue_size=1, buff_size=2**24)
        rospy.Subscriber(self.joy_topic, Joy, self._joy_cb, queue_size=10)
        rospy.on_shutdown(self._shutdown)
        rospy.loginfo("Ready. Press L2 (axes[%d] < %.2f) to describe %s%s",
                      self.l2_axis, self.l2_threshold, self.image_topic,
                      f" (saving to {self.save_dir})" if self.save_dir else "")

    # -- callbacks (kept fast: heavy work happens in the thread pool)
    def _image_cb(self, msg):
        with self.lock:
            self.latest_msg = msg

    def _joy_cb(self, msg):
        if len(msg.axes) <= self.l2_axis:
            return
        pressed = msg.axes[self.l2_axis] < self.l2_threshold
        if pressed and not self.l2_was_pressed:          # rising edge only
            self._on_capture()
        self.l2_was_pressed = pressed

    def _on_capture(self):
        with self.lock:
            msg = self.latest_msg
        if msg is None:
            rospy.logwarn("L2 pressed, but no camera frame received yet from %s", self.image_topic)
            return
        self.count += 1
        n, t0 = self.count, time.time()
        rospy.loginfo("[%d] L2 pressed - processing frame...", n)
        self.pending.put((n, t0, self.pool.submit(self._process, msg, n)))

    # -- worker: convert, save, ask Qwen
    def _process(self, msg, n):
        img = ros_image_to_pil(msg)
        if self.save_dir:
            ms = int((time.time() % 1) * 1000)
            path = os.path.join(self.save_dir, f"capture_{time.strftime('%Y%m%d_%H%M%S')}_{ms:03d}.png")
            img.save(path)
            rospy.loginfo("[%d] Saved %s (%dx%d)", n, path, img.width, img.height)
        return ask_qwen(pil_to_data_url(img, self.max_side), self.qwen_host, self.qwen_port)

    def _consume(self):
        while True:
            item = self.pending.get()
            if item is None:
                return
            n, t0, fut = item
            try:
                text = fut.result()
            except Exception as e:
                rospy.logerr("[%d] failed: %s", n, e)
                continue
            rospy.loginfo("[%d] (%.1fs) %s", n, time.time() - t0, text)
            if self.speech and text:
                self.speech.say(text)

    def _shutdown(self):
        self.pending.put(None)
        self.pool.shutdown(wait=False)
        if self.speech:
            self.speech.finish()


def main():
    rospy.init_node("robot_vision_speaker", anonymous=False)
    speech = None
    if rospy.get_param("~speak", True):
        audio_device = str(rospy.get_param("~audio_device", "")).strip()
        sink, bt_factory = None, None
        if audio_device.lower() in BT_ALIASES:
            if DualSenseBTSpeaker is None:
                sys.exit("_audio_device:=controller_bt needs ds5_bt_speaker.py in the same folder "
                         "as this script.")
            bt_configure(hw_volume=int(rospy.get_param("~hw_volume", 0x64)))
            bt_factory = get_shared_speaker      # ONE sender for speech + haptics (loudness: _volume)
            rospy.loginfo("[audio] Speech goes to the controller speaker over Bluetooth.")
        else:
            sink = resolve_sink(audio_device)
        speech = SpeechStream(*load_tts(rospy.get_param("~voice", "alba")),
                              gain=float(rospy.get_param("~volume", 1.0)),
                              sink=sink, bt_factory=bt_factory)
    RobotVisionSpeaker(speech)

    haptics = None
    if rospy.get_param("~haptics", True):
        try:
            from haptic_node7_bt import HapticNodeROS1
            haptics = HapticNodeROS1()        # same node code as before, reads its ~params
            haptics.start()
            rospy.loginfo("[haptics] Obstacle vibration is running over Bluetooth.")
        except Exception as e:
            rospy.logerr("[haptics] could not start (speech keeps working): %s", e)
    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
