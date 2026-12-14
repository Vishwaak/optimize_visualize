#!/usr/bin/env python3
"""
Find out which part of the PS5 controller makes the sound.

The DualSense (USB) is a 4-channel sound card:
    front channels = the small built-in speaker (and the headphone jack)
    rear  channels = the haptic voice coils (the "vibration" you hear/feel in the grips)

This plays a short beep on the FRONT channels only, then (after you press Enter) a beep on the
REAR channels only, so you can hear which is which. Needs only Python 3 + 'paplay' + 'pactl'.

    python3 ps5_speaker_test.py                   # looks for a device containing "controller"
    python3 ps5_speaker_test.py --device dualsense
    python3 ps5_speaker_test.py --volume 0.6
"""
import argparse
import array
import math
import os
import re
import shutil
import subprocess
import sys

RATE = 48000
REAR_MAP = "front-left,front-right,rear-left,rear-right"


def list_sinks():
    out = subprocess.run(["pactl", "list", "sinks"], capture_output=True, text=True, timeout=5,
                         env={**os.environ, "LC_ALL": "C"}).stdout
    sinks = []
    for block in re.split(r"\n(?=Sink #)", out):
        name = re.search(r"^\s*Name:\s*(.+)$", block, re.M)
        desc = re.search(r"^\s*Description:\s*(.+)$", block, re.M)
        cmap = re.search(r"^\s*Channel Map:\s*(.+)$", block, re.M)
        mute = re.search(r"^\s*Mute:\s*(.+)$", block, re.M)
        if name:
            sinks.append({"name": name.group(1).strip(), "description": desc.group(1).strip() if desc else "",
                          "channel_map": cmap.group(1).strip() if cmap else "",
                          "mute": mute.group(1).strip() if mute else "?"})
    return sinks


def tone(seconds, freq, volume, front):
    """Interleaved 4-channel S16 samples with the beep on the front (or rear) pair only."""
    data = array.array("h")
    for i in range(int(RATE * seconds)):
        fade = min(1.0, i / 2000, (RATE * seconds - i) / 2000)        # avoid clicks
        v = int(32767 * volume * fade * math.sin(2 * math.pi * freq * i / RATE))
        data.extend((v, v, 0, 0) if front else (0, 0, v, v))
    return data.tobytes()


def play(sink_name, pcm):
    subprocess.run(["paplay", f"--device={sink_name}", "--raw", f"--rate={RATE}", "--format=s16le",
                    "--channels=4", f"--channel-map={REAR_MAP}"], input=pcm, check=False)


def main():
    ap = argparse.ArgumentParser(description="Test which part of the PS5 controller plays sound.")
    ap.add_argument("--device", default="controller", help="Part of the device name/description")
    ap.add_argument("--volume", type=float, default=0.5, help="0.0 - 1.0")
    args = ap.parse_args()

    if not shutil.which("pactl") or not shutil.which("paplay"):
        sys.exit("pactl/paplay not found: sudo apt install pulseaudio-utils")
    sinks = list_sinks()
    match = [s for s in sinks if args.device.lower() in (s["name"] + " " + s["description"]).lower()]
    if not match:
        print("No output device matches", repr(args.device), "- available devices:")
        for s in sinks:
            print(f"  {s['description']}  [{s['name']}]  channels: {s['channel_map']}")
        sys.exit("Is the controller plugged in with a USB cable? (Bluetooth has no audio on Linux.)")
    sink = match[0]
    print(f"Device : {sink['description']}\nName   : {sink['name']}\nChannels: {sink['channel_map']}\nMuted  : {sink['mute']}")
    if "rear-left" not in sink["channel_map"]:
        sys.exit("\nThis device is exposed with fewer than 4 channels, so there is no separate rear/"
                 "haptic pair.\nIn Settings -> Sound, check whether the controller offers a different "
                 "profile (e.g. 'Analog Surround 4.0').")

    print("\n1) FRONT channels only: this should come out of the controller's small SPEAKER.")
    input("   Press Enter to play... ")
    play(sink["name"], tone(1.2, 660, args.volume, front=True))
    print("\n2) REAR channels only: this is what drives the haptic COILS (a buzz in the grips).")
    input("   Press Enter to play... ")
    play(sink["name"], tone(1.2, 120, args.volume, front=False))
    print("\nIf (1) was silent: the speaker is probably muted/low or routed to the headphone jack "
          "by an older kernel.\nIf (1) came from the speaker and (2) from the coils, "
          "use  _audio_device:=controller  in robot_vision_speakerv1.2.py")


if __name__ == "__main__":
    main()
