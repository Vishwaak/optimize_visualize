#!/usr/bin/env python3
from haptic_core import HapticAudioEngine

import time


e = HapticAudioEngine(min_dst=0.25, max_dst=1)

e.start()

e.set_targets(0.3, 270)

time.sleep(2)

e.set_targets(0.3, 90)

time.sleep(2)

e.stop()

print('engine okay!')
