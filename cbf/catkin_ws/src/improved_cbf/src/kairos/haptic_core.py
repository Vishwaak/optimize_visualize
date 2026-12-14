#!/usr/bin/env python3
# =================================================================================================
# haptic_core.py  —  Pure-Python, ROS-FREE audio-haptic engine for the DualSense (USB audio).
#
# Channels (DualSense USB 4-ch sink):  0,1 = headphone/speaker audio   2,3 = L/R grip actuators.
# The internal mono speaker is fed from the RIGHT audio channel (index 1); the beep is written to
# both 0 and 1 so any routing works. Requires the speaker to be enabled once per plug-in via the
# HID one-shot (speaker volume + routing report).
#
# UNITS: distance in METERS everywhere. direction in DEGREES (frame convention owned by the shell).
#
# Shells (ROS1 rospy / ROS2 rclpy) construct it, call start(), then only:
#     set_targets(distance_m, direction_deg)   # grips: force curve + L/R panning
#     set_beep(amp, rate)                      # speaker: pulsed warning tone
#     silence() / stop()
# =================================================================================================

import math
import numpy as np

try:
    import sounddevice as sd
    _SD_IMPORT_ERROR = None
except Exception as e:                # allow import for unit tests on machines without audio
    sd = None
    _SD_IMPORT_ERROR = e


class HapticAudioEngine:
    def __init__(self,
                 device="pulse",
                 channels=4,
                 haptic_channels=(2, 3),   # (L, R) grip actuators
                 speaker_channels=(0, 1),  # audio channels; speaker mixes from index 1
                 fs=48000,
                 freq=60.0,                # actuator drive frequency (Hz)
                 beep_freq=880.0,          # rear-warning tone pitch (Hz)
                 beep_duty=0.5,            # fraction of each beep cycle that is tone (0..1)
                 master=0.8,               # overall grip amplitude cap
                 min_dst=0.35,             # m: force SATURATES at/below this
                 max_dst=0.60,             # m: force BEGINS at/below this
                 force_func=2,             # 1=linear, 2=quadratic, 3=exp, 4=log
                 alpha=1.0,
                 smooth=0.0008,            # per-sample glide coefficient (~25 ms at 48 kHz)
                 blocksize=1024):          # larger block = relaxed callback deadline (no underruns)
        # ---- tuning ----
        self.min_dst = float(min_dst)
        self.max_dst = float(max_dst)
        self.force_func = int(force_func)
        self.alpha = float(alpha)
        self.freq = float(freq)
        self.master = float(master)

        # ---- audio config ----
        self.device = device
        self.channels = int(channels)
        self.chL, self.chR = haptic_channels
        self.spkA, self.spkB = speaker_channels
        self.fs = int(fs)
        self.blocksize = int(blocksize)
        self.smooth = float(smooth)

        # ---- runtime state ----
        self.phase = 0
        self.ampL_current = 0.0
        self.ampR_current = 0.0
        self.ampL_target = 0.0
        self.ampR_target = 0.0
        self.stream = None

        # ---- rear-warning beep state (speaker channels) ----
        self.beep_freq = float(beep_freq)
        self.beep_duty = float(beep_duty)
        self.beep_amp_current = 0.0
        self.beep_amp_target = 0.0        # 0 = silent; set via set_beep()
        self.pulse_rate = 4.0             # beeps per second (rate encodes urgency)
        self.pulse_phase = 0.0            # accumulated so the rhythm survives block boundaries

        # Precomputed per-sample decay for the vectorized exponential glide (see _audio_callback).
        self._decay = (1.0 - self.smooth) ** np.arange(1, self.blocksize + 1)

    # ============================ force shaping ============================
    def norm_x(self, x):
        return (self.max_dst - x) / (self.max_dst - self.min_dst)

    def haptic_force(self, x):
        if self.force_func == 1:
            return self.norm_x(x)
        elif self.force_func == 2:
            return self.alpha * self.norm_x(x) ** 2
        elif self.force_func == 3:
            z = 1 - self.norm_x(x)
            return 1 / math.exp(self.alpha * (z ** 2) * math.pi)
        elif self.force_func == 4:
            z = max(1e-6, 1 - self.norm_x(x))     # avoid log(0)
            return -math.log10(z)
        return 0.0

    def get_force(self, x):
        if x <= self.min_dst:
            return 1.0                 # saturate when very close
        if x >= self.max_dst:
            return 0.0
        return min(1.0, max(0.0, self.haptic_force(x)))

    def directional(self, angle_deg):
        a = math.radians(angle_deg)
        right = 0.5 + math.sin(a) / 2
        left = 0.5 - math.sin(a) / 2
        return left, right

    # ============================ interface for the ROS shells ============================
    def set_targets(self, distance_m, direction_deg):
        """Nearest-obstacle distance (m) + bearing (deg) -> L/R grip amplitude targets."""
        force = self.get_force(distance_m)
        left, right = self.directional(direction_deg)
        self.ampL_target = self.master * force * left
        self.ampR_target = self.master * force * right

    def set_beep(self, amp, rate=None):
        """Rear-warning beep on the speaker channels.
        amp:  0..1 target amplitude (0 = off; glides, so no click).
        rate: beeps per second (optional; keeps last rate if None)."""
        self.beep_amp_target = max(0.0, min(1.0, float(amp)))
        if rate is not None:
            self.pulse_rate = max(0.5, float(rate))

    def silence(self):
        """Command zero output everywhere (targets glide to 0 in the callback)."""
        self.ampL_target = 0.0
        self.ampR_target = 0.0
        self.beep_amp_target = 0.0

    # ============================ audio rendering ============================
    def _audio_callback(self, outdata, frames, time_info, status):
        t = (self.phase + np.arange(frames)) / self.fs
        sine = np.sin(2 * np.pi * self.freq * t)

        # beep: tone gated by a pulse envelope; pulse phase accumulates across blocks
        tone = np.sin(2 * np.pi * self.beep_freq * t)
        pulse_t = self.pulse_phase + np.arange(frames) * (self.pulse_rate / self.fs)
        gate = ((pulse_t % 1.0) < self.beep_duty).astype(np.float32)
        self.pulse_phase = pulse_t[-1] % 1.0
        self.phase += frames

        # vectorized exponential glide (closed form of the per-sample recurrence)
        decay = self._decay[:frames] if frames <= self._decay.size \
            else (1.0 - self.smooth) ** np.arange(1, frames + 1)
        ampsL = self.ampL_target + (self.ampL_current - self.ampL_target) * decay
        ampsR = self.ampR_target + (self.ampR_current - self.ampR_target) * decay
        ampsB = self.beep_amp_target + (self.beep_amp_current - self.beep_amp_target) * decay
        self.ampL_current = float(ampsL[-1])
        self.ampR_current = float(ampsR[-1])
        self.beep_amp_current = float(ampsB[-1])

        outdata[:] = 0.0
        beep = (ampsB * gate * tone).astype(np.float32)
        outdata[:, self.spkA] = beep
        outdata[:, self.spkB] = beep
        outdata[:, self.chL] = (ampsL * sine).astype(np.float32)
        outdata[:, self.chR] = (ampsR * sine).astype(np.float32)

    # ============================ lifecycle ============================
    def start(self):
        if sd is None:
            raise RuntimeError(f"sounddevice not available: {_SD_IMPORT_ERROR}")
        self.stream = sd.OutputStream(
            samplerate=self.fs, channels=self.channels, blocksize=self.blocksize,
            device=self.device, callback=self._audio_callback)
        self.stream.start()

    def stop(self, glide_seconds=0.2):
        self.silence()
        if self.stream is not None:
            try:
                import time
                time.sleep(glide_seconds)     # let amplitudes glide to zero -> no click
            except Exception:
                pass
            self.stream.stop()
            self.stream.close()
            self.stream = None


# ============================ standalone self-test (no ROS, no device) ============================
if __name__ == "__main__":
    eng = HapticAudioEngine()
    print(f"band: cue begins {eng.max_dst} m, saturates {eng.min_dst} m")
    print("force curve (m -> force):")
    for d in (0.70, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.20, 0.0):
        print(f"  {d:.2f} m -> {eng.get_force(d):.3f}")
    print("panning (deg, Kairos convention 0=behind/90=right/180=front/270=left):")
    for ang in (0, 90, 180, 270):
        l, r = eng.directional(ang)
        print(f"  {ang:3d} deg -> L={l:.2f} R={r:.2f}")
    # verify vectorized glide matches the per-sample recurrence
    eng.set_targets(0.45, 90)
    out = np.zeros((eng.blocksize, 4), dtype=np.float32)
    a_ref, cur = [], 0.0
    for _ in range(eng.blocksize):
        cur += eng.smooth * (eng.ampR_target - cur)
        a_ref.append(cur)
    eng._audio_callback(out, eng.blocksize, None, None)
    err = abs(eng.ampR_current - a_ref[-1])
    print(f"vectorized-glide check: |err| = {err:.2e}  ({'OK' if err < 1e-9 else 'MISMATCH'})")
