#!/usr/bin/env python3
"""
=================================================================================================
haptic_core5.py  —  ROS-FREE Audio-Haptic Generation Engine

DESCRIPTION:
    This file is the core standalone engine for generating haptic vibrations and audio beeps.
    It does NOT depend on ROS. It uses Python's 'sounddevice' library to directly synthesize 
    NumPy audio waveforms (sine waves) and stream them to the dualsense/gamepad audio jack.
    
    Key Features:
    1. Multi-obstacle L/R separation (Obstacles on the left vibrate the left motor).
    2. Corridor Cue: If walls are on both sides, it alternates L/R at 1.5 Hz with a 10% gap.
    3. CBF Disagreement Mode: Vibrate based on the mathematical difference between human intent 
       and safe velocity, bypassing distance entirely.

INSTALLATION & DEPENDENCIES:
    This script requires 'numpy' for waveform generation and 'sounddevice' for audio streaming.
    Because it interfaces with hardware audio, it also requires the Linux PortAudio library.
    
    Run the following in your Ubuntu terminal:
        sudo apt-get update
        sudo apt-get install libportaudio2
        pip3 install numpy sounddevice --break-system-packages

USAGE:
    This file is a library imported by 'haptic_node6_ros1.py'. It runs a background 
    audio thread that constantly streams data to the controller's haptic motors.
=================================================================================================
"""

import math
import time
import numpy as np

# Safely attempt to import sounddevice. If it fails (e.g., missing Linux drivers), 
# catch the error so the script doesn't crash upon import, but rather upon starting.
try:
    import sounddevice as sd
    _SD_IMPORT_ERROR = None
except Exception as e:
    sd = None
    _SD_IMPORT_ERROR = e


class HapticAudioEngine:
    """
    Synthesizes real-time audio and haptic waveforms and streams them to a hardware sound card.
    """
    def __init__(self,
                 device="pulse",            # The Linux ALSA/PulseAudio device name
                 channels=4,                # Total audio channels expected by the hardware
                 haptic_channels=(2, 3),    # The specific channels wired to the haptic motors (L, R)
                 speaker_channels=(0, 1),   # The specific channels wired to the audio speakers (L, R)
                 fs=48000,                  # Audio sample rate (Standard 48kHz)
                 freq=60.0,                 # Haptic sine wave frequency (60 Hz feels like a deep rumble)
                 beep_freq=880.0,           # Warning beep frequency (880 Hz is a high pitch tone A5)
                 master=0.4,                # Master volume/intensity multiplier (0.0 to 1.0)
                 min_dst=6.0,               # Minimum distance (max vibration) - overridden by ROS params
                 max_dst=10.0,              # Maximum distance (zero vibration) - overridden by ROS params
                 force_func=2,              # Mathematical curve for vibration scaling (1=Linear, 2=Quadratic)
                 alpha=1.0,                 # Scaling parameter for advanced force functions
                 smooth=0.0008,             # Low-pass filter smoothing coefficient to prevent audio popping
                 blocksize=2048):           # Number of audio frames generated per callback loop
                 
        self.min_dst   = float(min_dst)
        self.max_dst   = float(max_dst)
        self.force_func = int(force_func)
        self.alpha     = float(alpha)
        self.freq      = float(freq)
        self.master    = float(master)
        self.device    = device
        self.channels  = int(channels)
        
        self.chL, self.chR   = haptic_channels
        self.spkA, self.spkB = speaker_channels
        
        self.fs        = int(fs)
        self.blocksize = int(blocksize)
        self.smooth    = float(smooth)

        # Haptic State Variables
        self.phase          = 0
        self.ampL_current   = 0.0
        self.ampR_current   = 0.0
        self.ampL_target    = 0.0
        self.ampR_target    = 0.0
        self.stream         = None

        # Beep State Variables
        self.beep_freq        = float(beep_freq)
        self.beep_amp_current = 0.0
        self.beep_amp_target  = 0.0
        self.pulse_rate       = 4.0
        self.pulse_phase      = 0.0

        # Corridor Alternation State (Walls on both sides)
        # Each "cycle" = 1/corridor_rate seconds split into: Left ON -> Gap -> Right ON -> Gap
        self._corridor_active  = False
        self._corridor_rate    = 1.5        # Full L/R cycles per second (1.5 Hz)
        self._corridor_gap     = 0.10       # Fraction of the half-cycle that is silent (10% gap)

    # ========================= Force Shaping Math =========================
    def norm_x(self, x):
        """Normalizes distance 'x' between 0.0 (furthest) and 1.0 (closest)."""
        return (self.max_dst - x) / (self.max_dst - self.min_dst)

    def haptic_force(self, x):
        """
        Applies a mathematical curve to the normalized distance to shape the vibration feel.
        force_func == 2 (Quadratic) provides a more natural, exponential buildup as you get closer.
        """
        if self.force_func == 1:
            return self.norm_x(x)
        elif self.force_func == 2:
            self.alpha = 10
            return self.alpha * self.norm_x(x) ** 2
        elif self.force_func == 3:
            z = 1 - self.norm_x(x)
            return 1 / math.exp(self.alpha * (z ** 2) * math.pi)
        elif self.force_func == 4:
            z = max(1e-6, 1 - self.norm_x(x))
            return -math.log10(z)
        return 0.0

    def get_force(self, x):
        """Returns the final clamped vibration intensity (0.0 to 1.0) for a given distance."""
        if x <= self.min_dst:
            return 1.0
        if x >= self.max_dst:
            return 0.0
        return min(1.0, max(0.0, self.haptic_force(x)))

    def directional(self, angle_deg):
        """
        Calculates panning/mixing for Left and Right channels based on obstacle bearing.
        Directly in front (180 deg) feeds 50/50. Left feeds 100/0. Right feeds 0/100.
        """
        a = math.radians(angle_deg)
        right = 0.5 + math.sin(a) / 2
        left  = 0.5 - math.sin(a) / 2
        return left, right

    # ========================= Control Modes =========================
    def set_targets(self, distance, direction_deg):
        """Legacy mode: Sets vibration for a single nearest obstacle."""
        self._corridor_active = False
        force = self.get_force(distance) * 5
        left, right = self.directional(direction_deg)
        
        self.ampL_target = self.master * force * left
        self.ampR_target = self.master * force * right 

    def set_disagreement(self, u_des, u_safe, direction_deg=0.0, max_delta=1.0):
        """
        CBF Legibility Mode: Vibrate based on how much the CBF filter overrode the human.
        Bypasses distance entirely. Intensity is proportional to ||u_des - u_safe||.

        Args:
            u_des: Desired velocity command from joystick (scalar or list).
            u_safe: Mathematically safe command outputted by CBF.
            direction_deg: Bearing of the obstacle causing the intervention.
            max_delta: The maximum speed disagreement that equates to 100% vibration.
        """
        self._corridor_active = False

        # Support scalar or 2-vector commands (e.g. comparing [vx, wz])
        if hasattr(u_des, '__len__'):
            delta = math.sqrt(sum((a - b) ** 2 for a, b in zip(u_des, u_safe)))
        else:
            delta = abs(float(u_des) - float(u_safe))

        # Clamp and normalise: 0 -> no vibration, max_delta -> full intensity
        intensity = min(1.0, delta / max(1e-6, float(max_delta)))

        left, right = self.directional(direction_deg)
        self.ampL_target = self.master * intensity * left
        self.ampR_target = self.master * intensity * right

    def set_multi_targets(self, obstacles):
        """
        Multi-obstacle Proximity Mode.
        Evaluates an array of all nearby obstacles and assigns forces independently to L/R channels.
        If walls are detected on BOTH sides, it triggers the Corridor Alternation sequence.
        """
        if not obstacles:
            self._corridor_active = False
            self.ampL_target = 0.0
            self.ampR_target = 0.0
            return

        FRONT_HALF = 15.0   # Obstacles within ±15° of center feed both L and R equally

        # ---- 1. Hard L/R assignment with narrow center crossover ----
        max_L = 0.0
        max_R = 0.0
        has_left_obstacle  = False
        has_right_obstacle = False

        for dist, bearing in obstacles:
            force = self.get_force(dist)
            if force <= 0.0:
                continue

            if bearing < -FRONT_HALF:
                # Left-side obstacle -> left channel only
                max_L = max(max_L, force)
                has_left_obstacle = True
            elif bearing > FRONT_HALF:
                # Right-side obstacle -> right channel only
                max_R = max(max_R, force)
                has_right_obstacle = True
            else:
                # Front-center -> both channels equally
                max_L = max(max_L, force)
                max_R = max(max_R, force)

        # ---- 2. Corridor detection ----
        # If walls are on both sides and close enough (force > 5%), start alternating
        if has_left_obstacle and has_right_obstacle and max_L > 0.05 and max_R > 0.05:
            self._corridor_active = True
            self._corridor_base_L = self.master * max_L
            self._corridor_base_R = self.master * max_R
            return

        # ---- 3. Normal (non-corridor) case ----
        self._corridor_active = False
        self.ampL_target = self.master * max_L
        self.ampR_target = self.master * max_R

    def set_beep(self, amp, rate=None):
        """Activates the high-frequency warning audio tone (e.g., reversing near a wall)."""
        self.beep_amp_target = max(0.0, min(1.0, float(amp)))
        if rate is not None:
            self.pulse_rate = max(0.5, float(rate))

    def silence(self):
        """Instantly stops all vibrations and audio."""
        self._corridor_active = False
        self.ampL_target = 0.0
        self.ampR_target = 0.0
        self.beep_amp_target = 0.0

    # ========================= Real-Time Audio Generation =========================
    def _audio_callback(self, outdata, frames, time_info, status):
        """
        High-performance NumPy callback triggered by the OS sound system.
        Generates raw sine waves and writes them directly into the hardware audio buffer ('outdata').
        """
        # Generate the raw 60 Hz sine wave for the haptic motors
        t = (self.phase + np.arange(frames)) / self.fs
        sine = np.sin(2 * np.pi * self.freq * t)

        # Generate the raw 880 Hz sine wave for the warning beep
        tone    = np.sin(2 * np.pi * self.beep_freq * t)
        
        # Calculate pulse gating for the beep (turns it on and off like a truck reversing)
        pulse_t = self.pulse_phase + np.arange(frames) * (self.pulse_rate / self.fs)
        gate    = ((pulse_t % 1.0) < 0.5).astype(np.float32)
        
        self.pulse_phase = pulse_t[-1] % 1.0
        self.phase      += frames

        # ---- Corridor Alternation Math (No jitter, per-sample accuracy) ----
        if self._corridor_active:
            # Each full cycle = 1/rate seconds split into 4 equal quarters:
            #   Q0: left ON   (1 - gap fraction)
            #   Q1: silence   (gap)
            #   Q2: right ON  (1 - gap fraction)
            #   Q3: silence   (gap)
            now = time.monotonic()
            
            # Per-sample time relative to right now
            t_abs = now + np.arange(frames) / self.fs
            cycle_pos = (t_abs * self._corridor_rate * 2) % 2.0   
            half_active = 1.0 - self._corridor_gap                  

            gate_L = (cycle_pos < half_active).astype(np.float32)
            gate_R = ((cycle_pos >= 1.0) & (cycle_pos < 1.0 + half_active)).astype(np.float32)

            self.ampL_target = float(self._corridor_base_L * gate_L[-1])
            self.ampR_target = float(self._corridor_base_R * gate_R[-1])

            ampsL = self._corridor_base_L * gate_L
            ampsR = self._corridor_base_R * gate_R
            
        else:
            # Standard envelope smoothing (prevents speaker clicking/popping when volumes jump abruptly)
            decay = (1.0 - self.smooth) ** np.arange(1, frames + 1)
            ampsL = self.ampL_target + (self.ampL_current - self.ampL_target) * decay
            ampsR = self.ampR_target + (self.ampR_current - self.ampR_target) * decay

        # Beep smoothing
        decay_b = (1.0 - self.smooth) ** np.arange(1, frames + 1)
        ampsB = self.beep_amp_target + (self.beep_amp_current - self.beep_amp_target) * decay_b

        # Save the current trailing state for the next audio frame callback
        self.ampL_current       = float(ampsL[-1])
        self.ampR_current       = float(ampsR[-1])
        self.beep_amp_current   = float(ampsB[-1])

        # Write data out to the hardware buffer
        outdata[:] = 0.0
        beep = (ampsB * gate * tone).astype(np.float32)
        outdata[:, self.spkA] = beep
        outdata[:, self.spkB] = beep
        outdata[:, self.chL]  = (ampsL * sine).astype(np.float32)
        outdata[:, self.chR]  = (ampsR * sine).astype(np.float32)

    # ========================= Lifecycle Management =========================
    def start(self):
        """Opens the hardware audio stream and begins generating sound in a background thread."""
        if sd is None:
            raise RuntimeError(f"sounddevice not available: {_SD_IMPORT_ERROR}")
        
        self.stream = sd.OutputStream(
            samplerate=self.fs, channels=self.channels, blocksize=self.blocksize,
            device=self.device, callback=self._audio_callback)
        self.stream.start()

    def stop(self, glide_seconds=0.2):
        """Silences the output, waits briefly for the envelope to decay, and closes the hardware stream."""
        self.silence()
        if self.stream is not None:
            try:
                time.sleep(glide_seconds)
            except Exception:
                pass
            self.stream.stop()
            self.stream.close()
            self.stream = None