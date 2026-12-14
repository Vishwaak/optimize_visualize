#!/usr/bin/env python3
"""
=================================================================================================
cbf_replay_logger.py — Historical Telemetry Playback Visualizer

DESCRIPTION:
    This script finds the most recent CSV file for a specific participant and replays 
    the data as a live animation. It recreates the 2x2 grid exactly as it looked 
    during the real-time test.

INSTALLATION & DEPENDENCIES:
    Requires Pandas and Matplotlib.
    Run: pip3 install pandas matplotlib --break-system-packages

USAGE:
    cd /home/developer/cbf/catkin_ws/src/improved_cbf/src/kairos
    python3 cbf_replay_logger.py
=================================================================================================
"""

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation

class ReplayCBFLogger:
    def __init__(self, participant_id):
        self.pid = participant_id
        self.df = None
        
        # 1. Find the target CSV file
        self._load_latest_csv()

        if self.df is None or self.df.empty:
            return

        # 2. Setup the Matplotlib Figure (Identical to live_logger)
        self.fig, ((self.ax1, self.ax2), (self.ax3, self.ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        self.fig.canvas.manager.set_window_title(f"Replay Telemetry - Participant {self.pid}")

        # Initialize blank lines
        self.line_h, = self.ax1.plot([], [], color='#1f77b4', linewidth=2)
        self.ax1.axhline(0, color='red', linestyle='--', linewidth=1.5, label='Safety Boundary (h=0)')
        self.ax1.set_title(f"Participant {self.pid}: Safety Boundary (h)", fontweight='bold')
        self.ax1.set_ylabel("Safety Value (h)")
        self.ax1.legend(loc="upper right")
        self.ax1.grid(True, linestyle=':', alpha=0.7)

        self.line_delta, = self.ax2.plot([], [], color='#ff7f0e', linewidth=2)
        self.ax2.set_title(f"Participant {self.pid}: Velocity Disagreement (Delta)", fontweight='bold')
        self.ax2.set_ylabel("Delta Magnitude")
        self.ax2.grid(True, linestyle=':', alpha=0.7)

        self.line_vx, = self.ax3.plot([], [], color='#2ca02c', linewidth=2, label='Forward/Back (vx)')
        self.line_vy, = self.ax3.plot([], [], color='#d62728', linewidth=2, label='Strafe (vy)')
        self.ax3.set_title(f"Participant {self.pid}: Linear Velocities (vx, vy)", fontweight='bold')
        self.ax3.set_ylabel("Speed (m/s)")
        self.ax3.legend(loc="upper right")
        self.ax3.grid(True, linestyle=':', alpha=0.7)

        self.line_wz, = self.ax4.plot([], [], color='#9467bd', linewidth=2, label='Rotation (wz_angular)')
        self.ax4.set_title(f"Participant {self.pid}: Angular Velocity (wz)", fontweight='bold')
        self.ax4.set_ylabel("Speed (rad/s)")
        self.ax4.legend(loc="upper right")
        self.ax4.grid(True, linestyle=':', alpha=0.7)
        
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.set_xlabel("Elapsed Time (seconds)")

        plt.tight_layout()

        # 3. Calculate playback speed
        # The CSV records at ~50Hz (every 20ms). We advance the animation by 1 frame every 20ms.
        playback_interval_ms = 20 

        # 4. Start the animation loop
        self.ani = animation.FuncAnimation(
            self.fig, 
            self.update_plot, 
            frames=len(self.df), 
            interval=playback_interval_ms, 
            repeat=False,
            blit=False
        )

    def _load_latest_csv(self):
        """Scans the directory for the most recent CSV matching the Participant ID."""
        base_path = "/home/developer/cbf/catkin_ws/src/improved_cbf/src/kairos/"
        if not os.path.exists(base_path):
            base_path = "./"
            
        # Matches any CSV containing the ID (works for both standalone and live logger naming conventions)
        search_pattern = f"{base_path}*data_{self.pid}_*.csv"
        files = glob.glob(search_pattern)
        
        if not files:
            print(f"[ERROR] No CSV data files found for participant '{self.pid}' in {base_path}")
            return
            
        latest_file = max(files, key=os.path.getctime)
        print(f"\n[LOADING] Found data file: {latest_file}")
        
        try:
            self.df = pd.read_csv(latest_file)
            # Calculate elapsed time so the X-axis starts at 0
            start_time = self.df['timestamp_raw'].iloc[0]
            self.df['elapsed_time'] = self.df['timestamp_raw'] - start_time
            print(f"[SUCCESS] Loaded {len(self.df)} data frames. Starting replay...")
        except Exception as e:
            print(f"[ERROR] Could not read CSV file: {e}")

    def update_plot(self, frame):
        """
        Animation callback. Takes the current 'frame' index and slices the dataframe 
        from the beginning up to that frame, simulating data arriving over time.
        """
        # We step through the dataframe in chunks to prevent the animation from lagging
        # 'frame' is the index of the row we are currently displaying
        
        # Slice the data up to the current frame
        current_time = self.df['elapsed_time'].iloc[:frame]
        
        self.line_h.set_data(current_time, self.df['h'].iloc[:frame])
        self.line_delta.set_data(current_time, self.df['delta'].iloc[:frame])
        self.line_vx.set_data(current_time, self.df['vx'].iloc[:frame])
        self.line_vy.set_data(current_time, self.df['vy'].iloc[:frame])
        self.line_wz.set_data(current_time, self.df['wz_angular'].iloc[:frame])
        
        # Dynamically auto-scale the axes just like the live version
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4]:
            ax.relim()
            ax.autoscale_view()

    def start(self):
        """Launch the GUI window."""
        if self.df is not None and not self.df.empty:
            plt.show()


if __name__ == '__main__':
    print("\n" + "="*40)
    print("   CBF Telemetry Replay Tool")
    print("="*40)
    
    pid = input("Please enter the Participant ID to replay (e.g., P01): ").strip()
    if not pid:
        print("Invalid ID. Exiting.")
        sys.exit(1)
        
    replay = ReplayCBFLogger(pid)
    replay.start()