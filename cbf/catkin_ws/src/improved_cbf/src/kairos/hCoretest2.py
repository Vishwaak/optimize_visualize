#!/usr/bin/env python3

from haptic_core import HapticAudioEngine
import time

print("Starting DualSense audio test")

e = HapticAudioEngine(
    device=4,
    channels=4,
    min_dst=0.25,
    max_dst=1
)

print("Starting stream...")
e.start()

print("Sending beep...")
e.set_beep(amp=0.8, rate=2.0)

try:
    while True:
        time.sleep(1)

except KeyboardInterrupt:
    e.stop()
    print("Stopped")
