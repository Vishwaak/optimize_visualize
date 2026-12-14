#!/usr/bin/env python3
"""
haptic_core5_bt.py - drop-in replacement for haptic_core5.HapticAudioEngine that sends the
vibration (and the reversing beep) to the PS5 controller over BLUETOOTH.

Your original engine writes a 60 Hz tone into the controller's USB sound card (rear channels =
voice coils). That sound card does not exist over Bluetooth. Here the SAME engine (same force
curves, same L/R logic, corridor cue, smoothing, calibration) is run on a small clock, and its
left/right output is packed into the Bluetooth audio packet (ds5_bt_speaker.py):

    haptics : 64 signed 8-bit samples per packet = 32 stereo (L,R) samples at 3 kHz
              (bt_layout="stereo3k", default)   or   64 mono samples at 6 kHz (bt_layout="mono6k")
    beep    : mixed into the speaker audio of the same packets

Use it by changing one import line:
    from haptic_core5_bt import HapticAudioEngine

Extra (optional) constructor arguments:
    bt_gain     overall strength of the vibration, 0..1   (default 0.5; lower = weaker)
    bt_layout   "stereo3k" or "mono6k"                     (default "stereo3k")
    bt_swap_lr  True if left and right feel swapped         (default False)
The controller must be connected over Bluetooth, and no other program may be using it.
"""
import math
import sys
import os
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds5_bt_speaker as bt
from haptic_core5 import HapticAudioEngine as _Engine

_DOMAIN = bt.DOMAIN_RATE          # speaker samples per packet are 480 at this rate
_N = bt.BLOCK_IN


class HapticAudioEngine(_Engine):
    def __init__(self, *args, bt_gain=0.5, bt_layout="stereo3k", bt_swap_lr=False, **kw):
        if bt_layout not in ("stereo3k", "mono6k"):
            raise ValueError("bt_layout must be 'stereo3k' or 'mono6k'")
        self.bt_layout = bt_layout
        self.bt_gain = max(0.0, min(1.0, float(bt_gain)))
        self.bt_swap_lr = bool(bt_swap_lr)
        fs = 3000 if bt_layout == "stereo3k" else 6000
        self._frames = bt.HAPTIC_N // 2 if bt_layout == "stereo3k" else bt.HAPTIC_N
        smooth = float(kw.get("smooth", 0.0008))
        kw["smooth"] = min(0.5, smooth * 48000.0 / fs)    # same smoothing TIME as at 48 kHz
        kw["fs"] = fs
        kw["channels"] = 4
        kw["blocksize"] = self._frames
        super().__init__(*args, **kw)
        self._beep_prev = 0.0
        self._beep_n = 0
        self._gate = 0.0
        self.packets = 0

    # --- called by the sender thread once per packet (every 10.667 ms) ------------------------
    def _hap_cb(self):
        try:
            out = np.zeros((self._frames, 4), dtype=np.float32)
            self._audio_callback(out, self._frames, None, None)
            left, right = out[:, self.chL], out[:, self.chR]
            if self.bt_swap_lr:
                left, right = right, left
            if self.bt_layout == "stereo3k":
                v = np.empty(bt.HAPTIC_N, dtype=np.float32)
                v[0::2], v[1::2] = left, right
            else:
                v = 0.5 * (left + right)
            self.packets += 1
            return np.clip(np.rint(v * 127.0 * self.bt_gain), -127, 127).astype(np.int8)
        except Exception:
            return np.zeros(bt.HAPTIC_N, dtype=np.int8)

    def _spk_cb(self):
        """Reversing beep for the controller speaker (480 samples)."""
        a0, a1 = self._beep_prev, self.beep_amp_current
        self._beep_prev = a1
        rate = self.pulse_rate
        step = rate / _DOMAIN
        gate_ph = (self._gate + np.arange(_N) * step)
        self._gate = float((self._gate + _N * step) % 1.0)
        if a0 < 1e-4 and a1 < 1e-4:
            self._beep_n += _N
            return np.zeros(_N, dtype=np.float32)
        f = self.beep_freq * _DOMAIN / 48000.0              # the controller plays 48/45 faster
        n = self._beep_n + np.arange(_N)
        self._beep_n += _N
        tone = np.sin(2 * math.pi * ((n * f / _DOMAIN) % 1.0))
        gate = ((gate_ph % 1.0) < 0.5)
        return (np.linspace(a0, a1, _N) * gate * tone).astype(np.float32)

    # --- lifecycle (same names as the original) --------------------------------------------
    def start(self):
        bt.register_hooks(hap=self._hap_cb, spk=self._spk_cb)
        bt.start_keepalive(log=lambda m: print("[haptics] " + m, file=sys.stderr))

    def stop(self, glide_seconds=0.2):
        self.silence()
        time.sleep(glide_seconds)
        bt.register_hooks(None, None)
