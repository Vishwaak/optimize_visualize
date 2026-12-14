#!/usr/bin/env python3
"""
=================================================================================================
haptic_calibrate.py  —  Per-Participant Haptic Calibration Tool

DESCRIPTION:
    Every human has a different physical sensitivity to vibration. This script is a standalone, 
    ROS-free tool used to map a specific participant's "Perception Threshold" (when they first 
    feel a vibration) and "Comfort Ceiling" (the maximum vibration they find acceptable).
    
    Workflow:
      1. Run this script right before the participant begins their driving test.
      2. The script ramps up the controller vibration from 0% to 100% over ~15 seconds.
      3. The participant presses [L] when they FIRST feel the vibration.
      4. The participant presses [H] when the vibration reaches their MAXIMUM comfort limit.
      5. The script replays that specific range so the participant can confirm it.
      6. The limits are saved to 'haptic_calibration.json'.
      7. The main haptic ROS node (haptic_node6_ros1) loads this file to personalize the feedback.

INSTALLATION & SETUP:
    This script relies on 'haptic_core5.py' to generate the audio. 
    Ensure the controller is plugged in before running.

USAGE:
    Run interactively (it will prompt you for the ID):
        python3 haptic_calibrate.py
        
    Run for a specific user and save to default file:
        python3 haptic_calibrate.py --participant P01
        
    Replay a previously saved calibration to verify it:
        python3 haptic_calibrate.py --participant P01 --replay
=================================================================================================
"""

import argparse
import json
import os
import sys
import time
import termios
import tty
import threading

# =====================================================================
# Hardware Routing Override
# =====================================================================
# Forces the Linux PulseAudio server to route all generated sound directly to 
# the PS5 DualSense controller's built-in audio jack, bypassing default speakers.
os.environ.setdefault(
    "PULSE_SINK",
    "alsa_output.usb-Sony_Interactive_Entertainment_Wireless_Controller-00.analog-surround-40",
)

# Import the standalone audio generation math
from haptic_core5 import HapticAudioEngine

# ---------------------------------------------------------------------------
# Terminal & Keyboard Input Handlers
# ---------------------------------------------------------------------------
# We need to capture single keypresses [L] and [H] without requiring the user 
# to press the Enter key. To do this, we temporarily put the Unix terminal into "raw" mode.
_latest_key = None
_stop_listener = False
_saved_termios = None   # Stores the original terminal state so we can restore it on exit


def _save_terminal():
    """Saves the terminal state before we modify it. Called once at startup."""
    global _saved_termios
    try:
        _saved_termios = termios.tcgetattr(sys.stdin.fileno())
    except Exception:
        _saved_termios = None


def _restore_terminal():
    """Restores the terminal to its original state so standard typing works again."""
    if _saved_termios is not None:
        try:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, _saved_termios)
        except Exception:
            pass


def _key_listener():
    """
    Background Thread: Listens for single keystrokes while the main thread ramps the vibration.
    """
    global _latest_key, _stop_listener
    try:
        tty.setraw(sys.stdin.fileno())  # Put terminal in raw mode
        while not _stop_listener:
            ch = sys.stdin.read(1)
            if ch:
                _latest_key = ch.lower()
                if ch == '\x03':  # Handle Ctrl-C gracefully
                    _stop_listener = True
    finally:
        _restore_terminal()


def get_key():
    """Returns the latest keypress (if any) to the main thread, then clears the buffer."""
    global _latest_key
    k = _latest_key
    _latest_key = None
    return k


# ---------------------------------------------------------------------------
# Calibration Logic
# ---------------------------------------------------------------------------
def run_calibration(engine, ramp_duration=15.0, direction_deg=0.0):
    """
    Ramps the vibration linearly from 0 to maximum over 'ramp_duration' seconds.
    Listens for [L] (Perception Threshold) and [H] (Comfort Ceiling).
    
    Returns:
        master_low: The raw amplitude value where the user first felt vibration.
        master_high: The raw amplitude value where the user capped the vibration.
    """
    master = engine.master
    print("\n" + "=" * 60)
    print("  HAPTIC CALIBRATION")
    print("=" * 60)
    print(f"\n  Vibration will ramp from 0 to max over {ramp_duration:.0f} seconds.")
    print("  Press [L] when you FIRST feel the vibration.")
    print("  Press [H] when it reaches the STRONGEST you'd want.")
    print("  Press [Q] to abort.\n")
    print("  Starting in 3 seconds...", flush=True)
    time.sleep(3.0)

    master_low = None
    master_high = None
    t0 = time.monotonic()

    # The Ramp Loop
    while True:
        elapsed = time.monotonic() - t0
        progress = min(1.0, elapsed / ramp_duration)
        intensity = progress  # Linear ramp from 0.0 to 1.0

        # Command the haptic engine
        left, right = engine.directional(direction_deg)
        engine.ampL_target = master * intensity * left
        engine.ampR_target = master * intensity * right

        # Draw the progress bar in the terminal
        bar_len = 40
        filled = int(bar_len * progress)
        bar = "█" * filled + "░" * (bar_len - filled)
        amp_now = master * intensity
        status_l = f"  L={master_low:.4f}" if master_low else "  L=---"
        status_h = f"  H={master_high:.4f}" if master_high else "  H=---"
        
        sys.stdout.write(
            f"\r  [{bar}] {progress*100:5.1f}%  amp={amp_now:.4f}"
            f"{status_l}{status_h}   "
        )
        sys.stdout.flush()

        # Check if the user pressed a key
        key = get_key()
        if key == 'l' and master_low is None:
            master_low = amp_now
            print(f"\n  ✓ Perception threshold marked: {master_low:.4f}", flush=True)
        elif key == 'h':
            master_high = amp_now
            print(f"\n  ✓ Comfort ceiling marked: {master_high:.4f}", flush=True)
        elif key == 'q' or key == '\x03':
            print("\n  Aborted.", flush=True)
            return None, None

        # Exit the loop if both bounds have been successfully marked
        if master_low is not None and master_high is not None:
            break

        # Handle the case where the ramp finishes before the user pressed a button
        if progress >= 1.0:
            if master_low is None:
                print("\n\n  ⚠ You didn't mark the perception threshold (L).", flush=True)
                print("  Try again with a higher --master value.", flush=True)
                return None, None
            if master_high is None:
                master_high = master  # If they never hit H, default to the max limit
                print(f"\n  (Comfort ceiling defaulted to max: {master_high:.4f})", flush=True)
            break

        time.sleep(0.03)

    # Silence the motors when done
    engine.silence()
    time.sleep(0.3)

    # Safety check: Ensure the High mark is actually greater than the Low mark
    if master_high <= master_low:
        master_high = min(master, master_low * 1.5)
        print(f"  (Adjusted ceiling to {master_high:.4f} — was <= threshold)", flush=True)

    return master_low, master_high


def run_confirmation(engine, master_low, master_high, duration=6.0, direction_deg=0.0):
    """
    Plays back the recorded bounds (ramps up and down like a triangle wave) 
    so the participant can verify that the vibration feels correct.
    """
    print("\n" + "-" * 60)
    print("  CONFIRMATION: playing your calibrated range...")
    print(f"  Low={master_low:.4f} → High={master_high:.4f}")
    print("  Press [Y] to accept, [N] to redo, [Q] to abort.")
    print("-" * 60, flush=True)
    time.sleep(1.0)

    t0 = time.monotonic()
    while True:
        elapsed = time.monotonic() - t0
        progress = min(1.0, elapsed / duration)

        # Triangle wave logic: Ramp up for the first half, ramp down for the second half
        if progress < 0.5:
            t = progress * 2.0
        else:
            t = (1.0 - progress) * 2.0
            
        amp = master_low + t * (master_high - master_low)

        # Command the haptic engine
        left, right = engine.directional(direction_deg)
        engine.ampL_target = amp * left
        engine.ampR_target = amp * right

        # Draw the visualizer in the terminal
        bar_len = 30
        filled = int(bar_len * t)
        bar = "█" * filled + "░" * (bar_len - filled)
        sys.stdout.write(f"\r  [{bar}] amp={amp:.4f}  ")
        sys.stdout.flush()

        # Listen for the user's confirmation decision
        key = get_key()
        if key == 'y':
            print("\n  ✓ Calibration accepted.", flush=True)
            engine.silence()
            return True
        elif key == 'n':
            print("\n  ↻ Will redo calibration.", flush=True)
            engine.silence()
            return False
        elif key == 'q' or key == '\x03':
            print("\n  Aborted.", flush=True)
            engine.silence()
            return None

        # Loop the confirmation audio over and over until they press a key
        if progress >= 1.0:
            t0 = time.monotonic()

        time.sleep(0.03)


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main():
    # Setup command-line arguments
    parser = argparse.ArgumentParser(description="Per-participant haptic calibration")
    parser.add_argument("--participant", "-p", default=None,
                        help="Participant ID (e.g. P01). Prompted interactively if omitted.")
    parser.add_argument("--output", "-o", default="haptic_calibration.json",
                        help="Output JSON file (default: haptic_calibration.json)")
    parser.add_argument("--replay", action="store_true",
                        help="Replay saved calibration for a participant instead of re-calibrating")
    parser.add_argument("--master", type=float, default=0.1,
                        help="Max haptic amplitude (default: 0.1)")
    parser.add_argument("--ramp-duration", type=float, default=15.0,
                        help="Ramp-up duration in seconds (default: 15)")
    parser.add_argument("--device", default="pulse", help="Audio device (default: pulse)")
    parser.add_argument("--freq", type=float, default=60.0,
                        help="Vibration frequency in Hz (default: 60)")
    args = parser.parse_args()

    global _stop_listener

    # Save terminal state FIRST — before anything can corrupt it
    _save_terminal()

    # Interactive prompt (Requires normal terminal input, so it happens before raw mode)
    pid = args.participant
    if pid is None:
        pid = input("  Enter participant ID: ").strip()
        if not pid:
            print("  No ID entered. Exiting.")
            return
    args.participant = pid

    # Boot the Haptic Engine
    engine = None
    try:
        engine = HapticAudioEngine(
            device=args.device,
            haptic_channels=(2, 3),
            freq=args.freq,
            master=args.master,
            smooth=0.0008,
        )
        engine.start()
    except Exception as e:
        print(f"\n  ERROR: Could not start haptic engine: {e}")
        print("  Check that the DualSense controller is connected and the")
        print("  PULSE_SINK matches your audio device.")
        print("  (Run `pactl list short sinks` to see available sinks)")
        _restore_terminal()
        return

    # Start the background keyboard listener thread AFTER engine is confirmed working
    listener = threading.Thread(target=_key_listener, daemon=True)
    listener.start()

    try:
        # ===============================================================
        # Replay Mode: Load saved values and play them back
        # ===============================================================
        if args.replay:
            if not os.path.exists(args.output):
                print(f"\n  No calibration file found: {args.output}")
                return
            with open(args.output, 'r') as f:
                cal_data = json.load(f)
            if args.participant not in cal_data:
                print(f"\n  No calibration for '{args.participant}' in {args.output}")
                print(f"  Available IDs: {', '.join(cal_data.keys()) or '(none)'}")
                return
                
            entry = cal_data[args.participant]
            master_low = entry["master_low"]
            master_high = entry["master_high"]
            saved_master = entry.get("master_max", args.master)
            engine.master = saved_master
            print(f"\n  Replaying calibration for {args.participant}:")
            print(f"    low={master_low:.4f}  high={master_high:.4f}  master={saved_master:.4f}")

            while True:
                result = run_confirmation(engine, master_low, master_high)
                if result is True:
                    _restore_terminal()
                    print(f"\n  Calibration confirmed for {args.participant}.")
                    break
                elif result is False:
                    # If they reject the replay, switch immediately to full calibration mode
                    _restore_terminal()
                    print("\n  Switching to full re-calibration...")
                    _save_terminal()
                    args.replay = False
                    break
                else:
                    break

            if args.replay:
                return

        # ===============================================================
        # Full Calibration Mode
        # ===============================================================
        while True:
            # 1. Run the Ramp sequence
            master_low, master_high = run_calibration(engine, ramp_duration=args.ramp_duration)

            if master_low is None:
                break

            # 2. Run the Confirmation sequence
            result = run_confirmation(engine, master_low, master_high)
            
            if result is True:
                # 3. Save the data to the JSON file
                cal_data = {}
                if os.path.exists(args.output):
                    with open(args.output, 'r') as f:
                        cal_data = json.load(f)

                cal_data[args.participant] = {
                    "master_low": round(master_low, 6),
                    "master_high": round(master_high, 6),
                    "master_max": args.master,
                    "freq": args.freq,
                }

                with open(args.output, 'w') as f:
                    json.dump(cal_data, f, indent=2)

                # Restore terminal before printing results (so text formats correctly)
                _restore_terminal()
                print(f"\n  Saved to {args.output}:")
                print(f"    {args.participant}: low={master_low:.4f}  high={master_high:.4f}")
                print(f"\n  To use in haptic_node6_ros1.py:")
                print(f"    _calibration_file:={os.path.abspath(args.output)} "
                      f"_participant_id:={args.participant}")
                break
            elif result is None:
                break
            # If result is False, the while loop repeats to redo the calibration

    except KeyboardInterrupt:
        pass
    finally:
        # Shut everything down cleanly
        _stop_listener = True
        if engine is not None:
            engine.stop()
        _restore_terminal()
        print("\n  Done.\n")


if __name__ == "__main__":
    main()