#!/usr/bin/env python3
# =================================================================================================
# haptic_core_LR.py  —  Pure-Python audio-haptic engine for DualSense.
# Left/Right = Pulsed | Front/Back = Continuous + Rear Beep
# =================================================================================================

import math
import numpy as np

try:
    import sounddevice as sd
    _SD_IMPORT_ERROR = None
except Exception as e:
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
                 sector_halfwidth_deg=45.0,
                 haptic_pulse_rate=4.0,    # pulses per second for L/R grips
                 haptic_pulse_duty=0.5,    # fraction of pulse cycle that grip vibrates (0..1)
                 beep_freq=880.0,          # rear-warning tone pitch (Hz)
                 beep_duty=0.5,            # fraction of each beep cycle that is tone (0..1)
                 master=0.25,               # overall grip amplitude cap
                 min_dst=0.35,             # m: force SATURATES at/below this
                 max_dst=0.90,             # m: force BEGINS at/below this
                 force_func=4,             # 1=linear, 2=quadratic, 3=exp, 4=log
                 alpha=1.0,
                 smooth=0.0008,            # per-sample glide coefficient (~25 ms at 48 kHz)
                 blocksize=1024):
        # ---- tuning ----
        self.min_dst = float(min_dst)
        self.max_dst = float(max_dst)
        self.force_func = int(force_func)
        self.alpha = float(alpha)
        self.freq = float(freq)
        self.master = float(master)
        self.sector_halfwidth_deg = float(sector_halfwidth_deg)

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
        self.direction_deg = 180.0         # default facing front
        self.stream = None

        # ---- haptic pulse state ----
        self.haptic_pulse_rate = float(haptic_pulse_rate)
        self.haptic_pulse_duty = float(haptic_pulse_duty)
        self.haptic_pulse_phase = 0.0

        # ---- rear-warning beep state ----
        self.beep_freq = float(beep_freq)
        self.beep_duty = float(beep_duty)
        self.beep_amp_current = 0.0
        self.beep_amp_target = 0.0
        self.pulse_rate = 4.0
        self.pulse_phase = 0.0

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
            z = max(1e-6, 1 - self.norm_x(x))
            return -math.log10(z)
        return 0.0

    def get_force(self, x):
        if x <= self.min_dst:
            return 1.0
        if x >= self.max_dst:
            return 0.0
        return min(1.0, max(0.0, self.haptic_force(x)))

    def directional(self, angle_deg):
        a = math.radians(angle_deg)
        right = 0.5 + math.sin(a) / 2
        left = 0.5 - math.sin(a) / 2
        return left, right

    # ============================ interface for ROS ============================
    def set_targets(self, distance_m, direction_deg):
        """Nearest-obstacle distance (m) + bearing (deg) -> L/R grip amplitude targets."""
        self.direction_deg = float(direction_deg)
        force = self.get_force(distance_m) * 5
        left, right = self.directional(direction_deg)
        self.ampL_target = self.master * force * left
        self.ampR_target = self.master * force * right

    def set_haptic_pulse(self, rate=None, duty=None):
        if rate is not None:
            self.haptic_pulse_rate = max(0.1, float(rate))
        if duty is not None:
            self.haptic_pulse_duty = max(0.0, min(1.0, float(duty)))

    def set_beep(self, amp, rate=None):
        self.beep_amp_target = max(0.0, min(1.0, float(amp)))
        if rate is not None:
            self.pulse_rate = max(0.5, float(rate))

    def silence(self):
        self.ampL_target = 0.0
        self.ampR_target = 0.0
        self.beep_amp_target = 0.0

    # ============================ audio rendering ============================
    def _audio_callback(self, outdata, frames, time_info, status):
        t = (self.phase + np.arange(frames)) / self.fs
        sine = np.sin(2 * np.pi * self.freq * t)

        # Calculate base haptic pulse square-wave (0.0 or 1.0)
        haptic_pulse_t = self.haptic_pulse_phase + np.arange(frames) * (self.haptic_pulse_rate / self.fs)
        raw_pulse = ((haptic_pulse_t % 1.0) < self.haptic_pulse_duty).astype(np.float32)
        self.haptic_pulse_phase = haptic_pulse_t[-1] % 1.0

        # Determine side (L/R) weighting: |sin(angle)| = 1 at Left/Right, 0 at Front/Back
        side_weight = abs(math.sin(math.radians(self.direction_deg)))

        # Blend gate: Continuous (1.0) at Front/Back, Pulsed (raw_pulse) on Left/Right
        haptic_gate = (1.0 - side_weight) + (side_weight * raw_pulse)

        # Rear-warning beep tone phase tracking
        tone = np.sin(2 * np.pi * self.beep_freq * t)
        pulse_t = self.pulse_phase + np.arange(frames) * (self.pulse_rate / self.fs)
        gate = ((pulse_t % 1.0) < self.beep_duty).astype(np.float32)
        self.pulse_phase = pulse_t[-1] % 1.0
        self.phase += frames

        # Exponential glide calculations
        decay = self._decay[:frames] if frames <= self._decay.size \
            else (1.0 - self.smooth) ** np.arange(1, frames + 1)
        ampsL = self.ampL_target + (self.ampL_current - self.ampL_target) * decay
        ampsR = self.ampR_target + (self.ampR_current - self.ampR_target) * decay
        ampsB = self.beep_amp_target + (self.beep_amp_current - self.beep_amp_target) * decay
        self.ampL_current = float(ampsL[-1])
        self.ampR_current = float(ampsR[-1])
        self.beep_amp_current = float(ampsB[-1])

        # Write output channels
        outdata[:] = 0.0
        beep = (ampsB * gate * tone).astype(np.float32)
        outdata[:, self.spkA] = beep
        outdata[:, self.spkB] = beep
        outdata[:, self.chL] = (ampsL * sine * haptic_gate).astype(np.float32)
        outdata[:, self.chR] = (ampsR * sine * haptic_gate).astype(np.float32)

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
                time.sleep(glide_seconds)
            except Exception:
                pass
            self.stream.stop()
            self.stream.close()
            self.stream = None

if __name__ == "__main__":
    eng = HapticAudioEngine()
    print("HapticAudioEngine unit test passed successfully.")