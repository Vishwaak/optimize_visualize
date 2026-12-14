#!/usr/bin/env python3
"""
=================================================================================================
cbf_live_logger.py — Real-Time CBF Telemetry Visualizer & Logger

DESCRIPTION:
    This script listens to the ROS network, saves all data to a CSV file in real-time, 
    and simultaneously displays a live-updating 2x2 grid of graphs on your screen.
    When stopped, it automatically saves a final snapshot image of the graphs.

INSTALLATION & DEPENDENCIES:
    Requires Matplotlib for live graphing.
    Run: pip3 install matplotlib --break-system-packages

USAGE (normally started by run_experiment.sh):
    python3 cbf_live_logger_exp.py --id 1241 --exp 3 --outdir /path/to/folder [--stamp 20261211_101500] [--no-window]

EXPERIMENT VERSION of cbf_live_logger.py: same logging and graphs, but the participant id,
experiment number and output folder come from the command line (no input() prompt), and the
files are named  exp<N>_<id>_<date>_<time>_live.csv / _live.png.
=================================================================================================
"""

import rospy
import csv
import datetime
import os
import sys
import time
import signal
import argparse
from std_msgs.msg import Float32
from sensor_msgs.msg import Joy

import matplotlib
# no screen (e.g. over ssh) -> draw into memory only; the final PNG is still saved
HEADLESS = (not os.environ.get("DISPLAY")) or ("--no-window" in sys.argv)
if HEADLESS:
    matplotlib.use("Agg")
    import warnings
    warnings.filterwarnings("ignore", message="Animation was deleted")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

class LiveCBFLogger:
    def __init__(self, participant_id, exp, outdir, stamp):
        self.pid = participant_id
        self.exp = exp
        rospy.init_node('cbf_live_logger', anonymous=True, disable_signals=True)
        
        # Grab max speeds
        self.max_linear = float(rospy.get_param('~max_linear_speed', 0.5))
        self.max_angular = float(rospy.get_param('~max_angular_speed', 1.0))
        
        # State variables for ROS callbacks
        self.latest_vx = 0.0
        self.latest_vy = 0.0
        self.latest_wz = 0.0
        self.latest_delta = 0.0
        
        # =====================================================================
        # CSV Setup
        # =====================================================================
        os.makedirs(outdir, exist_ok=True)
        self.csv_filename = os.path.join(outdir, f"exp{exp}_{self.pid}_{stamp}_live.csv")
        self.csv_file = open(self.csv_filename, mode='w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            'timestamp_raw', 'timestamp_hr', 'local_time_hr', 
            'h', 'vx', 'vy', 'wz_angular', 'delta'
        ])
        self.csv_file.flush()
        
        # Ensure the file closes safely when ROS shuts down
        rospy.on_shutdown(self.close_file)

        # =====================================================================
        # Live Graphing Memory Buffers
        # =====================================================================
        self.start_time = None
        self.time_data = []
        self.h_data = []
        self.delta_data = []
        self.vx_data = []
        self.vy_data = []
        self.wz_data = []
        
        # =====================================================================
        # ROS Subscribers
        # =====================================================================
        rospy.Subscriber('/robot/joy', Joy, self._joy_cb)
        rospy.Subscriber('/haptic/cbf_delta', Float32, self._delta_cb)
        rospy.Subscriber('/cbf/h', Float32, self._h_cb)  # This triggers the data recording

        print(f"\n[LOGGER ACTIVE] Recording live data for Participant: {self.pid}")
        print(f"Saving to: {self.csv_filename}")
        print("Close the graphing window or press Ctrl+C in the terminal to stop.\n")

        # =====================================================================
        # Matplotlib Figure Setup
        # =====================================================================
        self.fig, ((self.ax1, self.ax3), (self.ax2, self.ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        self.fig.suptitle(f"Participant {self.pid} - Experiment {self.exp}", fontweight='bold')
        self.fig.canvas.manager.set_window_title(f"Live Telemetry - Participant {self.pid} - Experiment {self.exp}")

        # Initialize the blank lines for the animations
        self.line_h, = self.ax1.plot([], [], color='#1f77b4', linewidth=2)
        self.ax1.axhline(0, color='red', linestyle='--', linewidth=1.5, label='Safety Boundary (h=0)')
        self.ax1.set_title("Safety Boundary (h)", fontweight='bold')
        self.ax1.set_ylabel("Safety Value (h)")
        self.ax1.grid(True, linestyle=':', alpha=0.7)

        self.line_delta, = self.ax2.plot([], [], color='#ff7f0e', linewidth=2)
        self.ax2.set_title("Velocity Disagreement (Delta)", fontweight='bold')
        self.ax2.set_ylabel("Delta Magnitude")
        self.ax2.grid(True, linestyle=':', alpha=0.7)

        self.line_vx, = self.ax3.plot([], [], color='#2ca02c', linewidth=2, label='Forward/Back (vx)')
        self.line_vy, = self.ax3.plot([], [], color='#d62728', linewidth=2, label='Strafe (vy)')
        self.ax3.set_title("Linear Velocities (vx, vy)", fontweight='bold')
        self.ax3.set_ylabel("Speed (m/s)")
        self.ax3.legend(loc="upper right")
        self.ax3.grid(True, linestyle=':', alpha=0.7)

        self.line_wz, = self.ax4.plot([], [], color='#9467bd', linewidth=2, label='Rotation (wz_angular)')
        self.ax4.set_title("Angular Velocity (wz)", fontweight='bold')
        self.ax4.set_ylabel("Speed (rad/s)")
        self.ax4.grid(True, linestyle=':', alpha=0.7)
        
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.set_xlabel("Elapsed Time (seconds)")

        plt.tight_layout()

        # Start the animation loop (updates every 100 milliseconds)
        self.ani = animation.FuncAnimation(self.fig, self.update_plot, interval=100, cache_frame_data=False)

    # =====================================================================
    # Callbacks
    # =====================================================================
    def _joy_cb(self, msg):
        if len(msg.axes) >= 3:
            self.latest_vx = msg.axes[1] * self.max_linear
            self.latest_vy = msg.axes[0] * self.max_linear
            self.latest_wz = msg.axes[2] * self.max_angular
            
    def _delta_cb(self, msg):
        self.latest_delta = float(msg.data)

    def _h_cb(self, msg):
        h_val = float(msg.data)
        now_raw = rospy.Time.now().to_sec()
        
        if self.start_time is None:
            self.start_time = now_raw
            
        elapsed = now_raw - self.start_time
        now_hr = datetime.datetime.fromtimestamp(now_raw).strftime('%H:%M:%S.%f')[:-3]
        local_time_hr = datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]
        
        # 1. Write to the hard drive immediately
        self.csv_writer.writerow([
            now_raw, now_hr, local_time_hr,
            h_val, self.latest_vx, self.latest_vy, self.latest_wz, self.latest_delta
        ])
        self.csv_file.flush()
        
        # 2. Store in memory for the live graph
        self.time_data.append(elapsed)
        self.h_data.append(h_val)
        self.delta_data.append(self.latest_delta)
        self.vx_data.append(self.latest_vx)
        self.vy_data.append(self.latest_vy)
        self.wz_data.append(self.latest_wz)

    def close_file(self):
        """Secures the CSV file on shutdown."""
        if hasattr(self, 'csv_file') and not self.csv_file.closed:
            self.csv_file.close()
            print(f"\n[LOGGER STOPPED] Data successfully saved to:\n{self.csv_filename}")

    # =====================================================================
    # Live Animation Function
    # =====================================================================
    def update_plot(self, frame):
        """This function is repeatedly called by Matplotlib to refresh the screen."""
        if not self.time_data:
            return
            
        # Update line data
        self.line_h.set_data(self.time_data, self.h_data)
        self.line_delta.set_data(self.time_data, self.delta_data)
        self.line_vx.set_data(self.time_data, self.vx_data)
        self.line_vy.set_data(self.time_data, self.vy_data)
        self.line_wz.set_data(self.time_data, self.wz_data)
        
        # Dynamically auto-scale the axes so the lines don't run off the screen
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.relim()
            ax.autoscale_view()

    def save_final_plot(self):
        """Takes a snapshot of the final figure and saves it as a high-res PNG."""
        try:
            self.update_plot(0)          # make sure the final data is drawn
            save_path = self.csv_filename.replace('.csv', '.png')
            self.fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[IMAGE SAVED] Final live graph successfully saved to:\n{save_path}\n")
        except Exception as e:
            print(f"[ERROR] Could not save final image: {e}")

    def start(self):
        """Launch the GUI window. This will block execution until the window is closed."""
        try:
            if HEADLESS:                      # no window: just keep recording until stopped
                while not rospy.is_shutdown():
                    time.sleep(0.2)
            else:
                plt.show()
        except KeyboardInterrupt:
            pass
        finally:
            # When the window closes, take the snapshot before shutting down ROS
            self.save_final_plot()
            rospy.signal_shutdown("Graph window closed by user.")


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt           # treat "terminate" like Ctrl-C so the figure is still saved


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="participant id")
    ap.add_argument("--exp", required=True, help="experiment number")
    ap.add_argument("--outdir", required=True, help="folder for the csv and png")
    ap.add_argument("--stamp", default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--no-window", action="store_true", help="do not open the live window")
    args, _ = ap.parse_known_args(rospy.myargv()[1:])
    signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        logger = LiveCBFLogger(args.id, args.exp, args.outdir, args.stamp)
        logger.start()
    except rospy.ROSInterruptException:
        pass
