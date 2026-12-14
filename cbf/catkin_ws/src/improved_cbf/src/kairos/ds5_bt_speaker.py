#!/usr/bin/env python3
"""
ds5_bt_speaker.py - play audio on the DualSense (PS5) controller's built-in
speaker over BLUETOOTH, straight from Python, without PipeWire and without any
GUI app.

How it works (protocol notes learned from the LinuxAudio4Dualsense5 source):
  * The controller's /dev/hidraw node accepts two kinds of output reports:
      - 0x31 (78 bytes)  : "setup" - routes audio to the speaker, sets volume.
      - 0x36 (398 bytes) : one packet every 512/48000 s (10.667 ms) that holds a
                           config block, a state block, a haptics block (we send
                           silence there) and ONE 200-byte Opus frame (the audio).
  * Every report ends with a CRC-32 (zlib crc32 over 0xA2 + data), little endian.
  * Audio: 480-sample Opus frames at 48 kHz, CBR 160 kbps, stereo (mono voice is copied to
    both channels). Source audio is converted ONCE, with a proper filter, to 45 kHz
    (= 480 samples per 10.667 ms packet) - same timing as the reference implementation.
  * Haptics (vibration) travel in the same packet: 64 signed 8-bit samples per packet.

Close any other program that talks to the controller (DualSense Client, other
senders) before running this.

Usage:
    python3 ds5_bt_speaker.py --beep                 # 2 s test tone
    python3 ds5_bt_speaker.py --wav /usr/share/sounds/alsa/Front_Center.wav
    python3 ds5_bt_speaker.py --wav voice.wav --volume 1.5
    python3 ds5_bt_speaker.py --haptic-test          # vibration test (which side buzzes?)

As a module:
    from ds5_bt_speaker import DualSenseBTSpeaker
    spk = DualSenseBTSpeaker(volume=1.0)
    spk.open()
    spk.write(pcm_float32_mono, 24000)      # call repeatedly while streaming
    spk.drain()                              # wait until it has been played
    spk.close()
"""

import argparse
import ctypes
import ctypes.util
import glob
import os
import struct
import sys
import threading
import time
import wave
import zlib

import numpy as np

try:                                   # high quality resampling (python3-scipy)
    from scipy.signal import resample_poly as _resample_poly
except Exception:                      # not installed -> linear fallback (lower quality)
    _resample_poly = None

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
SRC_RATE = 48000
DOMAIN_RATE = 45000                 # source is converted to this rate: 480 samples per packet
BLOCK_IN = 480                      # samples taken from the buffer per packet
OPUS_FRAME = 480                    # samples per Opus frame (10 ms)
CHANNELS = 2                        # the controller expects stereo Opus
SPEAKER_BYTES = 200                 # CBR 160 kbps -> exactly 200 bytes/frame
OPUS_BITRATE = SPEAKER_BYTES * 8 * 100
REPORT_SIZE = 398
SETUP_SIZE = 78
STATE_SNAP_SIZE = 63
HAPTIC_N = 64
PERIOD = 512 / SRC_RATE             # 10.667 ms - must NOT be 10 ms
FADE_SAMPLES = 1920                 # fade-in at start to avoid a pop
PREBUFFER_SAMPLES = 13500           # ~300 ms collected before a sentence starts (avoids stutter)
PREBUFFER_TIMEOUT = 1.0
IDLE_TAIL_SECONDS = 0.5             # keep sending silence this long after audio
DEFAULT_HW_VOLUME = 0x64

# State block copied into every 0x36 packet (47 given bytes, rest zero).
_STATE_HEAD = [
    0xfd, 0xe3, 0x00, 0x00, 0x7f, 0x64,
    0x00, 0x09, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0x0a, 0x04, 0, 0, 0, 0x01, 0x00, 0x00, 0x00, 0xff,
]
STATE_SNAPSHOT = bytes(_STATE_HEAD + [0] * (STATE_SNAP_SIZE - len(_STATE_HEAD)))

# libopus constants
OPUS_APPLICATION_AUDIO = 2049
OPUS_SET_BITRATE_REQUEST = 4002
OPUS_SET_VBR_REQUEST = 4006
OPUS_SET_COMPLEXITY_REQUEST = 4010
OPUS_OK = 0

BT_HID_ID = "HID_ID=0005:0000054C:00000CE6"   # Bluetooth DualSense (original)


# ----------------------------------------------------------------------------
# Packet building (pure functions - easy to test)
# ----------------------------------------------------------------------------
def ds_crc(data: bytes) -> int:
    """CRC-32 with the Sony seed byte 0xA2 in front."""
    return zlib.crc32(bytes([0xA2]) + bytes(data)) & 0xFFFFFFFF


def build_setup_report(hw_volume: int = DEFAULT_HW_VOLUME) -> bytes:
    """0x31 report: select the speaker path and set its volume."""
    r = bytearray(SETUP_SIZE)
    r[0] = 0x31
    r[1] = 0x10
    r[3] = 0xA0            # valid_flag0: AUDIO_CONTROL_ENABLE | SPEAKER_VOLUME_ENABLE
    r[4] = 0x80            # valid_flag1: AUDIO_CONTROL2_ENABLE
    r[8] = hw_volume & 0xFF
    r[10] = 0x30           # audio_control = speaker path
    r[40] = 0x02           # audio_control2 = preamp
    r[74:78] = struct.pack("<I", ds_crc(bytes(r[:74])))
    return bytes(r)


def build_audio_report(seq: int, counter: int, opus_frame: bytes,
                       jack: bool = False, haptics: bytes = None) -> bytes:
    """0x36 report carrying one Opus frame (<= 200 bytes, normally exactly 200)."""
    if len(opus_frame) > SPEAKER_BYTES:
        raise ValueError("Opus frame too large: %d" % len(opus_frame))
    pkt = bytearray(REPORT_SIZE)
    pkt[0] = 0x36
    pkt[1] = (seq & 0x0F) << 4
    # config block: mask 0xFE = speaker only (no microphone duplex)
    pkt[2] = 0x11 | 0x80
    pkt[3] = 7
    pkt[4] = 0xFE
    pkt[5:10] = bytes([64] * 5)
    pkt[10] = counter & 0xFF
    # state block
    pkt[11] = 0x10 | 0x80
    pkt[12] = STATE_SNAP_SIZE
    pkt[13:13 + STATE_SNAP_SIZE] = STATE_SNAPSHOT
    # haptics block (silence unless given)
    pkt[76] = 0x12 | 0x80
    pkt[77] = HAPTIC_N
    if haptics is not None:
        pkt[78:78 + HAPTIC_N] = bytes(haptics)[:HAPTIC_N]
    # speaker block: 0x13 = internal speaker, 0x16 = headphone jack
    pkt[142] = (0x16 if jack else 0x13) | 0x80
    pkt[143] = SPEAKER_BYTES
    pkt[144:144 + len(opus_frame)] = opus_frame
    pkt[394:398] = struct.pack("<I", ds_crc(bytes(pkt[:394])))
    return bytes(pkt)


def resample_block(block512: np.ndarray) -> np.ndarray:
    """512 samples -> 480 samples by linear interpolation (same as the C code)."""
    step = (BLOCK_IN - 1) / (OPUS_FRAME - 1)
    src = np.arange(OPUS_FRAME) * step
    idx = src.astype(np.int64)
    nxt = np.minimum(idx + 1, BLOCK_IN - 1)
    frac = (src - idx).astype(np.float32)
    return block512[idx] + (block512[nxt] - block512[idx]) * frac


def resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Plain linear resampler for whole chunks (fine for speech)."""
    x = np.asarray(x, dtype=np.float32)
    if sr_in == sr_out or len(x) == 0:
        return x
    n_out = max(1, int(round(len(x) * sr_out / sr_in)))
    t = np.linspace(0, len(x) - 1, n_out)
    return np.interp(t, np.arange(len(x)), x).astype(np.float32)


class LinearResampler:
    """Streaming linear resampler. Unlike resample_linear() it remembers where it was, so chunks
    join without a glitch at their borders (that glitch is audible as a rough 'buzz')."""

    def __init__(self, sr_in: int, sr_out: int):
        self.sr_in = int(sr_in)
        self.step = sr_in / sr_out
        self.pos = 0.0                              # next output position, relative to buf[0]
        self.buf = np.zeros(0, dtype=np.float32)

    def process(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if self.step == 1.0:
            return x
        self.buf = np.concatenate([self.buf, x]) if len(self.buf) else x.copy()
        n = len(self.buf)
        if n < 2:
            return np.zeros(0, dtype=np.float32)
        count = int(np.floor((n - 1 - self.pos) / self.step)) + 1
        if count <= 0:
            return np.zeros(0, dtype=np.float32)
        p = self.pos + self.step * np.arange(count)
        i = p.astype(np.int64)
        f = (p - i).astype(np.float32)
        out = self.buf[i] + (self.buf[np.minimum(i + 1, n - 1)] - self.buf[i]) * f
        self.pos += self.step * count
        drop = int(self.pos)
        self.buf = self.buf[drop:]
        self.pos -= drop
        return out.astype(np.float32)

    def flush(self) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)


class PolyResampler:
    """Streaming polyphase resampler (scipy resample_poly with a proper low-pass filter).
    Chunks join exactly like one long conversion. Replaces the two crude linear steps."""

    def __init__(self, sr_in: int, sr_out: int):
        from math import gcd, ceil
        g = gcd(int(sr_in), int(sr_out))
        self.up, self.down = int(sr_out) // g, int(sr_in) // g
        self.sr_in = int(sr_in)
        self.hw = int(ceil(10.0 * max(self.up, self.down) / self.up)) + 2   # filter reach (input samples)
        self.carry_len = self.down * int(ceil(2.0 * self.hw / self.down))
        self.carry = np.zeros(0, dtype=np.float32)
        self.s0 = 0              # absolute input index of carry[0] (multiple of down)
        self.n0 = 0              # absolute index of the next output sample to emit
        self.total_in = 0

    def process(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        self.total_in += len(x)
        z = np.concatenate([self.carry, x]) if len(self.carry) else x
        L = len(z)
        y = _resample_poly(z, self.up, self.down).astype(np.float32)
        base = self.s0 // self.down * self.up           # absolute output index of y[0]
        j_start = self.n0 - base
        j_stop = min(len(y), max(0, ((L - self.hw) * self.up) // self.down))
        out = y[j_start:j_stop] if j_stop > j_start else np.zeros(0, dtype=np.float32)
        if j_stop > j_start:
            self.n0 = base + j_stop
        # keep what the next outputs still need
        p = (self.n0 * self.down) // self.up - self.hw
        ns0 = max(self.s0, (p // self.down) * self.down)
        self.carry = z[ns0 - self.s0:]
        self.s0 = ns0
        return out

    def flush(self) -> np.ndarray:
        """Emit the last few samples (call once at the end of an utterance)."""
        pad = np.zeros(self.hw + self.down, dtype=np.float32)
        total_out = -(-self.total_in * self.up // self.down)         # ceil
        t_in = self.total_in
        out = self.process(pad)
        self.total_in = t_in
        excess = self.n0 - total_out
        if excess > 0:
            out = out[:max(0, len(out) - excess)]
        return out


def make_resampler(sr_in: int):
    if int(sr_in) == DOMAIN_RATE:
        return LinearResampler(sr_in, DOMAIN_RATE)
    if _resample_poly is not None:
        return PolyResampler(sr_in, DOMAIN_RATE)
    return LinearResampler(sr_in, DOMAIN_RATE)


class LookaheadLimiter:
    """Peak limiter that rides the volume instead of cutting peaks off.

    Hard clipping flattens loud peaks, which sounds harsh and buzzy when the volume is raised.
    This limiter looks 5 ms ahead, lowers the volume smoothly BEFORE a loud peak arrives and lets
    it recover slowly (~120 ms), so the waveform keeps its shape. Output never exceeds `ceiling`.
    The last 5 ms of audio are held back until more audio arrives or flush() is called."""

    SB = 16      # samples per gain step (0.33 ms)
    W = 15       # look-ahead, in steps (5 ms)

    def __init__(self, ceiling: float = 0.9, release_ms: float = 120.0):
        self.ceiling = float(ceiling)
        self.rel = 1.0 / (release_ms / 1000.0 * SRC_RATE / self.SB)    # gain recovery per step
        self.tail = np.zeros(0, dtype=np.float32)
        self.m_hist = np.ones(self.W - 1, dtype=np.float32)
        self.started = False       # False until the first look-ahead has been computed
        self.g = 1.0
        self.min_gain = 1.0

    @property
    def pending(self) -> bool:
        return len(self.tail) > 0

    def process(self, x) -> np.ndarray:
        W, SB = self.W, self.SB
        y = np.concatenate([self.tail, np.asarray(x, dtype=np.float32).reshape(-1)])
        nb = len(y) // SB
        emit_blocks = nb - W
        if emit_blocks <= 0:
            self.tail = y
            return np.zeros(0, dtype=np.float32)
        pk = np.abs(y[:nb * SB]).reshape(nb, SB).max(axis=1)
        r = np.minimum(1.0, self.ceiling / np.maximum(pk, 1e-9))             # gain each step needs
        m = np.lib.stride_tricks.sliding_window_view(r, W)[:emit_blocks].min(axis=1)   # worst case ahead
        if not self.started:                    # nothing came before: assume the first level continues
            self.m_hist = np.full(W - 1, m[0], dtype=np.float32)
            self.started = True
        c = np.cumsum(np.concatenate([[0.0], self.m_hist, m]))
        a = (c[W:W + emit_blocks] - c[:emit_blocks]) / W                     # ramp down before the peak
        g = np.empty(emit_blocks, dtype=np.float32)
        gp, rel = self.g, self.rel
        for k, ak in enumerate(a.tolist()):                                  # slow release
            gp = min(ak, gp + rel)
            g[k] = gp
        self.g = gp
        self.min_gain = min(self.min_gain, float(g.min()))
        self.m_hist = np.concatenate([self.m_hist, m])[-(W - 1):].astype(np.float32)
        emit_n = emit_blocks * SB
        out = y[:emit_n] * np.repeat(g, SB)
        self.tail = y[emit_n:]
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def flush(self) -> np.ndarray:
        """Release the held-back audio (call when the speech has paused or ended)."""
        if not self.pending:
            return np.zeros(0, dtype=np.float32)
        out = self.process(np.zeros((self.W + 2) * self.SB, dtype=np.float32))
        self.tail = np.zeros(0, dtype=np.float32)
        self.m_hist = np.ones(self.W - 1, dtype=np.float32)
        self.started = False
        return out


# ----------------------------------------------------------------------------
# libopus through ctypes
# ----------------------------------------------------------------------------
class OpusEncoder:
    def __init__(self):
        path = ctypes.util.find_library("opus") or "libopus.so.0"
        self.lib = ctypes.CDLL(path)
        L = self.lib
        L.opus_encoder_create.restype = ctypes.c_void_p
        L.opus_encoder_create.argtypes = [ctypes.c_int32, ctypes.c_int,
                                          ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        L.opus_encode_float.restype = ctypes.c_int32
        L.opus_encode_float.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                        ctypes.c_int, ctypes.c_char_p, ctypes.c_int32]
        L.opus_encoder_destroy.argtypes = [ctypes.c_void_p]
        L.opus_strerror.restype = ctypes.c_char_p
        err = ctypes.c_int(0)
        self.enc = L.opus_encoder_create(SRC_RATE, CHANNELS, OPUS_APPLICATION_AUDIO,
                                         ctypes.byref(err))
        if err.value != OPUS_OK or not self.enc:
            raise RuntimeError("opus_encoder_create failed: %s" %
                               L.opus_strerror(err.value).decode())
        # opus_encoder_ctl is variadic -> call it with plain C ints
        self._ctl(OPUS_SET_BITRATE_REQUEST, OPUS_BITRATE)
        self._ctl(OPUS_SET_VBR_REQUEST, 0)          # CBR -> fixed 200 bytes
        self._ctl(OPUS_SET_COMPLEXITY_REQUEST, 10)
        self._out = ctypes.create_string_buffer(SPEAKER_BYTES)

    def _ctl(self, request, value):
        ret = self.lib.opus_encoder_ctl(ctypes.c_void_p(self.enc),
                                        ctypes.c_int(request), ctypes.c_int32(value))
        if ret != OPUS_OK:
            raise RuntimeError("opus_encoder_ctl(%d) failed: %d" % (request, ret))

    def encode(self, stereo480: np.ndarray) -> bytes:
        """stereo480: float32 array shape (480, 2) or flat interleaved 960."""
        buf = np.ascontiguousarray(stereo480, dtype=np.float32).reshape(-1)
        ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        n = self.lib.opus_encode_float(ctypes.c_void_p(self.enc), ptr, OPUS_FRAME,
                                       self._out, SPEAKER_BYTES)
        if n < 0:
            raise RuntimeError("opus_encode_float failed: %d" % n)
        return self._out.raw[:n]

    def close(self):
        if getattr(self, "enc", None):
            self.lib.opus_encoder_destroy(ctypes.c_void_p(self.enc))
            self.enc = None


# ----------------------------------------------------------------------------
# Finding the controller
# ----------------------------------------------------------------------------
def find_hidraw():
    """Return /dev/hidrawN of a Bluetooth DualSense, or None."""
    for uev in sorted(glob.glob("/sys/class/hidraw/hidraw*/device/uevent")):
        try:
            with open(uev) as f:
                if BT_HID_ID in f.read():
                    node = uev.split("/")[4]
                    return "/dev/" + node
        except OSError:
            continue
    return None


# ----------------------------------------------------------------------------
# The sender
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Shared sender: ONE process must own the controller. The speech code and the haptics code
# both use this, so their data goes into the same packets.
# ----------------------------------------------------------------------------
_HOOKS = {"hap": None, "spk": None}
_shared = None
_shared_lock = threading.RLock()
_keepalive = {"thread": None, "stop": False}
_SHARED_KW = {}


def configure(**kw):
    """Settings for the shared sender, e.g. configure(hw_volume=0x50). Call before it is opened."""
    _SHARED_KW.update(kw)


def register_hooks(hap=None, spk=None):
    """hap(): returns 64 int8 haptic samples per call (once per packet, 10.667 ms).
    spk(): returns BLOCK_IN float samples (-1..1) that are mixed into the speaker (e.g. a beep)."""
    _HOOKS["hap"], _HOOKS["spk"] = hap, spk
    s = _shared
    if s is not None:
        s._wake()


def get_shared_speaker(**kw):
    """The one open controller sender of this process (re-opened if it died). Raises
    RuntimeError if no controller is available."""
    global _shared
    with _shared_lock:
        s = _shared
        if s is not None and s.error is None:
            return s
        if s is not None:
            s.close()
            _shared = None
        s = DualSenseBTSpeaker(**{**_SHARED_KW, **kw})
        s.open()
        s.shared = True
        _shared = s
        return s


def start_keepalive(period=1.0, log=None):
    """Background thread: keeps the shared sender open, and reconnects when the controller returns."""
    if _keepalive["thread"] is not None:
        return
    _keepalive["stop"] = False

    def loop():
        warned = False
        was_ok = False
        while not _keepalive["stop"]:
            try:
                get_shared_speaker()
                if not was_ok and log:
                    log("Controller connected over Bluetooth (haptics + speaker active)")
                was_ok, warned = True, False
            except RuntimeError as e:
                if was_ok and log:
                    log("Controller lost: %s" % e)
                was_ok = False
                if not warned and log:
                    log("Waiting for the controller: %s" % e)
                    warned = True
            time.sleep(period)

    t = threading.Thread(target=loop, name="ds5-keepalive", daemon=True)
    _keepalive["thread"] = t
    t.start()


def stop_keepalive():
    global _shared
    _keepalive["stop"] = True
    _HOOKS["hap"] = _HOOKS["spk"] = None
    with _shared_lock:
        if _shared is not None:
            time.sleep(0.05)
            _shared.close()
            _shared = None
    _keepalive["thread"] = None


class DualSenseBTSpeaker:
    """Streams mono float audio to the controller speaker over Bluetooth.

    volume      software gain (1.0 = unchanged, clipped at +-1.0)
    hw_volume   speaker volume byte for the 0x31 setup report (default 0x64)
    device      path of the hidraw node; None = auto-detect
    """

    def __init__(self, volume=1.0, hw_volume=DEFAULT_HW_VOLUME, device=None,
                 jack=False, verbose=False, ceiling=0.9):
        self.volume = float(volume)
        self.ceiling = float(ceiling)      # loudest level the limiter allows (0..1)
        self.hw_volume = int(hw_volume)
        self.device = device
        self.jack = jack
        self.verbose = verbose
        self._fd = None
        self._enc = None
        self._thread = None
        self._cond = threading.Condition()
        self._buf = np.zeros(0, dtype=np.float32)
        self._active = False          # currently sending packets
        self._stop = False
        self._seq = 0
        self._counter = 0
        self._fade_pos = FADE_SAMPLES
        self._error = None
        self._hap_cb = None           # per-instance haptics override (used by --haptic-test)
        self._voice_on = False        # a sentence is being sent
        self._expect_more = False     # more audio of this sentence may still arrive
        self._pre_t0 = None
        self._quiet_until = 0.0
        self.shared = False
        self.underruns = 0            # times the voice ran dry in the middle of a sentence
        self._rs = None               # streaming resampler for the current utterance
        self._lim = LookaheadLimiter(self.ceiling)
        self.peak = 0.0               # loudest sample seen after the volume gain (>ceiling = limited)
        self.min_gain = 1.0           # deepest volume reduction the limiter applied (1.0 = none)
        self.packets_sent = 0
        self.late_packets = 0

    # --- lifecycle -----------------------------------------------------------
    def open(self):
        path = self.device or find_hidraw()
        if not path:
            raise RuntimeError("No Bluetooth DualSense found. Is it connected over "
                               "Bluetooth (not USB)?")
        try:
            self._fd = os.open(path, os.O_WRONLY)
        except PermissionError:
            raise RuntimeError("No permission to write %s. Install the udev rule "
                               "(70-dualsense.rules with the Bluetooth hidraw line) "
                               "and reconnect the controller." % path)
        self.device = path
        self._enc = OpusEncoder()
        os.write(self._fd, build_setup_report(self.hw_volume))
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="ds5-bt-speaker",
                                        daemon=True)
        self._thread.start()
        self._wake()
        if self.verbose:
            print("DualSense speaker: using %s" % path, file=sys.stderr)
        return self

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._enc:
            self._enc.close()
            self._enc = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    # --- feeding audio -------------------------------------------------------
    def write(self, pcm, sample_rate):
        """Queue mono float audio (any sample rate). Returns immediately."""
        if self._error:
            raise RuntimeError(self._error)
        x = np.asarray(pcm, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        with self._cond:
            if not self._expect_more or self._rs is None or self._rs.sr_in != int(sample_rate):
                self._rs = make_resampler(int(sample_rate))     # fresh sentence
                self._lim = LookaheadLimiter(self.ceiling)
            x = self._rs.process(x) * self.volume
            if len(x):
                self.peak = max(self.peak, float(np.abs(x).max()))
            x = self._lim.process(x)
            self.min_gain = min(self.min_gain, self._lim.min_gain)
            self._buf = np.concatenate([self._buf, x])
            self._expect_more = True
            self._active = True
            self._cond.notify_all()

    def mark_end(self):
        """Call after the last chunk of a sentence: plays out the last samples and lets a short
        sentence start without waiting for the start-up buffer."""
        with self._cond:
            if self._rs is not None and self._expect_more:
                x = self._rs.flush() * self.volume
                tail = np.concatenate([self._lim.process(x), self._lim.flush()])
                self._buf = np.concatenate([self._buf, tail])
            self._expect_more = False
            self._active = True
            self._cond.notify_all()

    def _wake(self):
        with self._cond:
            if self._hap() is not None or _HOOKS["spk"] is not None:
                self._active = True
            self._cond.notify_all()

    def _hap(self):
        return self._hap_cb or _HOOKS["hap"]

    def set_haptic_callback(self, fn):
        """Start streaming haptics. `fn()` is called once per packet (every 10.667 ms) and must
        return 64 signed 8-bit samples (a numpy int8 array or bytes) = 64 samples at 6 kHz.
        Keep it fast. Streaming continues (also during silence) until clear_haptic_callback()."""
        with self._cond:
            self._hap_cb = fn
            self._active = True
            self._cond.notify_all()

    def clear_haptic_callback(self):
        with self._cond:
            self._hap_cb = None
            self._cond.notify_all()

    def drain(self, timeout=60.0):
        """Block until the queued speech has been played (plus a short silent tail)."""
        self.mark_end()
        end = time.monotonic() + timeout
        with self._cond:
            while ((len(self._buf) > 0 or self._voice_on or time.monotonic() < self._quiet_until)
                   and not self._error):
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cond.wait(min(left, 0.05))
        return self._error is None

    @property
    def error(self):
        return self._error

    # --- sender thread -------------------------------------------------------
    def _take_block(self):
        """Next BLOCK_IN voice samples. A sentence only starts once ~300 ms are buffered (or it is
        complete), so a slow TTS cannot make the voice stutter; if it still runs dry we count an
        underrun and re-buffer."""
        zeros = np.zeros(BLOCK_IN, dtype=np.float32)
        with self._cond:
            n = len(self._buf)
            now = time.monotonic()
            if not self._voice_on:
                if n == 0:
                    return zeros, False
                if self._pre_t0 is None:
                    self._pre_t0 = now
                if not (n >= PREBUFFER_SAMPLES or not self._expect_more or
                        now - self._pre_t0 >= PREBUFFER_TIMEOUT):
                    return zeros, False
                self._voice_on, self._fade_pos, self._pre_t0 = True, 0, None
            if n < BLOCK_IN and self._lim.pending:       # release the limiter look-ahead
                self._buf = np.concatenate([self._buf, self._lim.flush()])
                n = len(self._buf)
            if n >= BLOCK_IN:
                blk = self._buf[:BLOCK_IN].copy()
                self._buf = self._buf[BLOCK_IN:]
                return blk, True
            if n > 0 and not self._expect_more:          # last, partial block of the sentence
                blk = zeros.copy()
                blk[:n] = self._buf
                self._buf = np.zeros(0, dtype=np.float32)
                return blk, True
            # the buffer ran dry
            self._voice_on = False
            self._quiet_until = now + IDLE_TAIL_SECONDS
            if self._expect_more:
                self.underruns += 1
            self._cond.notify_all()
            return zeros, False

    def _send_block(self, blk):
        lv = blk
        if self._fade_pos < FADE_SAMPLES:
            s = self._fade_pos + np.arange(OPUS_FRAME)
            g = np.clip(s / FADE_SAMPLES, 0.0, 1.0).astype(np.float32)
            lv = lv * g
            self._fade_pos += OPUS_FRAME
        spk = _HOOKS["spk"]
        if spk is not None:                 # e.g. the reversing beep
            lv = np.clip(lv + np.asarray(spk(), dtype=np.float32)[:OPUS_FRAME], -1.0, 1.0)
        stereo = np.empty((OPUS_FRAME, 2), dtype=np.float32)
        stereo[:, 0] = lv
        stereo[:, 1] = lv                 # mono speaker: R = L
        opus = self._enc.encode(stereo)
        hap = None
        cb = self._hap()
        if cb is not None:
            hap = np.asarray(cb(), dtype=np.int8).tobytes()[:HAPTIC_N]
        pkt = build_audio_report(self._seq, self._counter, opus, jack=self.jack, haptics=hap)
        os.write(self._fd, pkt)
        self._seq = (self._seq + 1) & 0x0F
        self._counter = (self._counter + 1) & 0xFF
        self.packets_sent += 1

    def _run(self):
        try:
            while True:
                with self._cond:
                    while not self._active and not self._stop:
                        self._cond.wait()
                    if self._stop:
                        return
                silent_ticks = 0
                nxt = time.perf_counter()
                while not self._stop:
                    blk, had_audio = self._take_block()
                    silent_ticks = 0 if had_audio else silent_ticks + 1
                    self._send_block(blk)
                    if (silent_ticks * PERIOD >= IDLE_TAIL_SECONDS and self._hap() is None
                            and _HOOKS["spk"] is None):
                        with self._cond:
                            if len(self._buf) == 0 and not self._voice_on:
                                break
                    # absolute-deadline pacing (10.667 ms)
                    nxt += PERIOD
                    now = time.perf_counter()
                    delay = nxt - now
                    if delay > 0.0015:
                        time.sleep(delay - 0.0015)
                    while time.perf_counter() < nxt:
                        pass
                    if time.perf_counter() - nxt > 5 * PERIOD:   # fell far behind
                        self.late_packets += 1
                        nxt = time.perf_counter()
                with self._cond:
                    if len(self._buf) == 0 and self._hap() is None:
                        self._active = False
                    self._cond.notify_all()
        except Exception as e:                 # controller gone, write error, ...
            self._error = "DualSense speaker stopped: %s" % e
            with self._cond:
                self._active = False
                self._cond.notify_all()


# ----------------------------------------------------------------------------
# Command line test tool
# ----------------------------------------------------------------------------
def read_wav_mono(path):
    with wave.open(path, "rb") as w:
        n_ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise SystemExit("Unsupported WAV sample width: %d bytes" % width)
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    return x, sr


def run_haptic_test(args):
    """Learn which motor each sample position of the haptics block drives.
    Hold the controller and note, for tests A, B and C, whether you feel LEFT, RIGHT or BOTH."""
    amp = max(1, min(127, int(args.haptic_amp)))
    state = {"n": 0, "mode": "off"}

    def cb():
        n0 = state["n"]
        state["n"] += HAPTIC_N
        idx = np.arange(n0, n0 + HAPTIC_N)
        sine = np.sin(2 * np.pi * 60.0 * idx / 6000.0) * amp       # 60 Hz at 6 kHz
        mode = state["mode"]
        if mode == "even":
            v = np.where(idx % 2 == 0, sine, 0.0)
        elif mode == "odd":
            v = np.where(idx % 2 == 1, sine, 0.0)
        elif mode == "all":
            v = sine
        else:
            v = np.zeros(HAPTIC_N)
        return np.round(v).astype(np.int8)

    spk = DualSenseBTSpeaker(device=args.device, verbose=True)
    try:
        spk.open()
    except RuntimeError as e:
        print("ERROR:", e, file=sys.stderr)
        return 1
    spk.set_haptic_callback(cb)
    print("Hold the controller. For each test, note whether you feel LEFT, RIGHT or BOTH sides,")
    print("and how strong it is. (Amplitude %d of 127.)\n" % amp)
    try:
        for label, mode in (("A", "even"), ("B", "odd"), ("C", "all"), ("A again", "even")):
            print("Test %s in 2 seconds..." % label)
            time.sleep(2.0)
            state["mode"] = mode
            print("   >>> test %s: VIBRATING for 3 s" % label)
            time.sleep(3.0)
            state["mode"] = "off"
            print("   (stopped)\n")
            time.sleep(0.5)
    finally:
        spk.clear_haptic_callback()
        time.sleep(0.8)
        spk.close()
    print("Done. Tell me, for A, B, C: left / right / both, and strong or weak.")
    return 0


def run_ab(args):
    pcm, sr = read_wav_mono(args.ab)
    pcm = pcm / max(1e-6, float(np.abs(pcm).max())) * 0.5
    beep = (0.4 * np.sin(2 * np.pi * 1000 * np.arange(int(0.12 * SRC_RATE)) / SRC_RATE)).astype(np.float32)
    gap = np.zeros(int(0.15 * SRC_RATE), dtype=np.float32)
    for n, hv in enumerate((DEFAULT_HW_VOLUME, 0x50, 0x3C, 0x28), 1):
        seq = np.concatenate([np.concatenate([beep, gap]) for _ in range(n)] +
                             [np.zeros(int(0.5 * SRC_RATE), dtype=np.float32)])
        print("Version %d: %d beep(s), speaker volume byte 0x%02X" % (n, n, hv))
        spk = DualSenseBTSpeaker(volume=1.0, hw_volume=hv, device=args.device)
        try:
            spk.open()
            spk.write(seq, SRC_RATE)
            spk.write(pcm, sr)
            spk.drain(timeout=len(pcm) / sr + 15)
        except RuntimeError as e:
            print("ERROR:", e, file=sys.stderr)
            return 1
        finally:
            spk.close()
        time.sleep(1.0)
    print("Done. Which version sounded cleanest (1-4)?")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Play audio on the DualSense speaker over Bluetooth.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--beep", action="store_true", help="play a test tone")
    g.add_argument("--wav", metavar="FILE", help="play a WAV file (16/32-bit PCM)")
    g.add_argument("--ab", metavar="FILE",
                   help="play FILE 4 times with different speaker volume settings (1 beep = current "
                        "setting, 2, 3, 4 beeps = quieter) to find which one sounds clean")
    g.add_argument("--haptic-test", action="store_true",
                   help="vibration test: shows which motor each sample position drives")
    ap.add_argument("--haptic-amp", type=int, default=24, help="haptic test amplitude, 1..127 (default 24)")
    ap.add_argument("--freq", type=float, default=440.0, help="beep frequency in Hz")
    ap.add_argument("--seconds", type=float, default=2.0, help="beep length")
    ap.add_argument("--volume", type=float, default=1.0, help="software gain (1.0 = unchanged)")
    ap.add_argument("--hw-volume", type=lambda s: int(s, 0), default=DEFAULT_HW_VOLUME,
                    help="speaker volume byte for the setup report (default 0x64)")
    ap.add_argument("--device", default=None, help="hidraw path (default: auto-detect)")
    ap.add_argument("--jack", action="store_true", help="send to the headphone jack instead")
    args = ap.parse_args()

    if args.haptic_test:
        return run_haptic_test(args)
    if args.ab:
        return run_ab(args)

    if args.beep:
        t = np.arange(int(SRC_RATE * args.seconds)) / SRC_RATE
        pcm, sr = (0.5 * np.sin(2 * np.pi * args.freq * t)).astype(np.float32), SRC_RATE
    else:
        pcm, sr = read_wav_mono(args.wav)

    spk = DualSenseBTSpeaker(volume=args.volume, hw_volume=args.hw_volume,
                             device=args.device, jack=args.jack, verbose=True)
    try:
        spk.open()
        t0 = time.monotonic()
        spk.write(pcm, sr)
        ok = spk.drain(timeout=len(pcm) / sr + 10)
        dt = time.monotonic() - t0
    except RuntimeError as e:
        print("ERROR:", e, file=sys.stderr)
        return 1
    finally:
        spk.close()
    print("Sent %d packets in %.2f s (%.1f packets/s, expected %.1f); late events: %d"
          % (spk.packets_sent, dt, spk.packets_sent / dt, 1 / PERIOD, spk.late_packets))
    red_db = -20 * np.log10(max(spk.min_gain, 1e-6))
    if spk.underruns:
        print("WARNING: the voice ran dry %d time(s) in the middle of the audio" % spk.underruns)
    print("Loudest sample after the volume gain: %.2f; the limiter lowered the volume by up to %.1f dB%s"
          % (spk.peak, red_db, "" if red_db < 3 else "  (lower --volume if it still sounds harsh)"))
    if not ok:
        print("WARNING:", spk.error or "timed out", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
