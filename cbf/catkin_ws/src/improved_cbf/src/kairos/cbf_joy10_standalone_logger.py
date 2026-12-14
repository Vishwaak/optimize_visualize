#!/usr/bin/env python3
# =================================================================================================
# cbf_standalone_logger.py — Independent data logger & visualizer for CBF safety metrics.
# 
# Prompts for a Participant ID on startup, logs safety data to a CSV, 
# and automatically plots four synchronized graphs when you stop the recording (Ctrl+C).
# =================================================================================================

#cd /home/developer/cbf/catkin_ws/src/improved_cbf/src/kairos
# run: python3 cbf_joy10_standalone_logger.py
import rospy
import csv
import datetime
import os
import rospkg
from std_msgs.msg import Float32
from sensor_msgs.msg import Joy

# Import graphing libraries
import pandas as pd
import matplotlib.pyplot as plt

class StandaloneCBFLogger:
    def __init__(self, participant_id):
        self.pid = participant_id
        rospy.init_node('cbf_standalone_logger', anonymous=True)
        
        # Grab max speeds
        self.max_linear = float(rospy.get_param('~max_linear_speed', 0.5))
        self.max_angular = float(rospy.get_param('~max_angular_speed', 1.0))
        
        # Variables to store the latest data
        self.latest_vx = 0.0
        self.latest_vy = 0.0
        self.latest_wz = 0.0
        self.latest_delta = 0.0
        
        # =====================================================================
        # CSV Data Logger Setup
        # =====================================================================
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Dynamically find the path to this ROS package on ANY computer
        rospack = rospkg.RosPack()
        try:
            package_path = rospack.get_path('improved_cbf')
            base_path = os.path.join(package_path, 'data')
            
            # Create a 'data' folder inside the package if it doesn't exist yet
            if not os.path.exists(base_path):
                os.makedirs(base_path)
                
            base_path = base_path + "/"
        except rospkg.common.ResourceNotFound:
            print("[WARNING] Could not find ROS package path. Saving in current directory.")
            base_path = "./"
            
        self.csv_filename = f"{base_path}data_{self.pid}_{timestamp_str}.csv"
        
        self.csv_file = open(self.csv_filename, mode='w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        
        # Write the header row
        self.csv_writer.writerow([
            'timestamp_raw', 'timestamp_hr', 'local_time_hr', 
            'h', 'vx', 'vy', 'wz_angular', 'delta'
        ])
        self.csv_file.flush()
        
        # =====================================================================
        # Subscribers
        # =====================================================================
        rospy.Subscriber('/robot/joy', Joy, self._joy_cb)
        rospy.Subscriber('/cbf/h', Float32, self._h_cb)
        rospy.Subscriber('/haptic/cbf_delta', Float32, self._delta_cb)
        
        print(f"\n[LOGGER ACTIVE] Recording data for Participant: {self.pid}")
        print(f"Saving to: {self.csv_filename}")
        print("Press Ctrl+C to stop recording and instantly generate graphs.\n")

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
        now_hr = datetime.datetime.fromtimestamp(now_raw).strftime('%H:%M:%S.%f')[:-3]
        local_time_hr = datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]
        
        self.csv_writer.writerow([
            now_raw, now_hr, local_time_hr,
            h_val, self.latest_vx, self.latest_vy, self.latest_wz, self.latest_delta
        ])
        self.csv_file.flush()

    def close_file(self):
        """Safely closes the CSV file so Pandas can read it."""
        if hasattr(self, 'csv_file') and not self.csv_file.closed:
            self.csv_file.close()
            print(f"\n[LOGGER STOPPED] Data successfully saved to:\n{self.csv_filename}")

    def plot_data(self):
        """Reads the CSV file we just saved and plots the 4 graphs."""
        print("\n[PLOTTING] Generating graphs from the recorded data...")
        
        try:
            df = pd.read_csv(self.csv_filename)
            
            if df.empty:
                print("[ERROR] The CSV is empty. No data to plot.")
                return
                
            # Calculate elapsed time from the start of the recording
            start_time = df['timestamp_raw'].iloc[0]
            df['elapsed_time'] = df['timestamp_raw'] - start_time
            
            fig, ((ax1, ax3), (ax2, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # --- Graph 1 (Top Left): h vs Time ---
            ax1.plot(df['elapsed_time'], df['h'], color='#1f77b4', linewidth=2)
            ax1.axhline(0, color='red', linestyle='--', linewidth=1.5, label='Safety Boundary (h=0)')
            ax1.set_title(f"Participant {self.pid}: Safety Boundary (h)", fontsize=14, fontweight='bold')
            ax1.set_ylabel("Safety Value (h)", fontsize=12)
            ax1.set_xlabel("Elapsed Time (seconds)", fontsize=10)
            ax1.legend(loc="upper right")
            ax1.grid(True, linestyle=':', alpha=0.7)
            
            # --- Graph 2 (Top Right): Delta vs Time ---
            ax2.plot(df['elapsed_time'], df['delta'], color='#ff7f0e', linewidth=2)
            ax2.set_title(f"Participant {self.pid}: Velocity Disagreement (Delta)", fontsize=14, fontweight='bold')
            ax2.set_ylabel("Delta Magnitude", fontsize=12)
            ax2.set_xlabel("Elapsed Time (seconds)", fontsize=10)
            ax2.grid(True, linestyle=':', alpha=0.7)
            
            # --- Graph 3 (Bottom Left): vx and vy vs Time ---
            ax3.plot(df['elapsed_time'], df['vx'], color='#2ca02c', linewidth=2, label='Forward/Back (vx)')
            ax3.plot(df['elapsed_time'], df['vy'], color='#d62728', linewidth=2, label='Strafe (vy)')
            ax3.set_title(f"Participant {self.pid}: Linear Velocities (vx, vy)", fontsize=14, fontweight='bold')
            ax3.set_ylabel("Speed (m/s)", fontsize=12)
            ax3.set_xlabel("Elapsed Time (seconds)", fontsize=10)
            ax3.legend(loc="upper right")
            ax3.grid(True, linestyle=':', alpha=0.7)
            
            # --- Graph 4 (Bottom Right): wz_angular vs Time ---
            ax4.plot(df['elapsed_time'], df['wz_angular'], color='#9467bd', linewidth=2, label='Rotation (wz_angular)')
            ax4.set_title(f"Participant {self.pid}: Angular Velocity (wz)", fontsize=14, fontweight='bold')
            ax4.set_xlabel("Elapsed Time (seconds)", fontsize=10)
            ax4.set_ylabel("Speed (rad/s)", fontsize=12)
            ax4.legend(loc="upper right")
            ax4.grid(True, linestyle=':', alpha=0.7)
            
            plt.tight_layout()
            
            # Save the image using the exact same name as the CSV (but .png)
            save_path = self.csv_filename.replace('.csv', '.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Graph successfully saved to: {save_path}\n")
            
            # Show the graph on screen
            plt.show()
            
        except Exception as e:
            print(f"[ERROR] Could not generate plots: {e}")


if __name__ == '__main__':
    print("\n" + "="*40)
    print("   CBF Data Logger & Visualizer")
    print("="*40)
    
    pid = input("Please enter the Participant ID (e.g., P01): ").strip()
    if not pid:
        pid = "Unknown_Participant"
        
    logger = None
    try:
        logger = StandaloneCBFLogger(pid)
        rospy.spin()  # This runs forever until you press Ctrl+C
    except rospy.ROSInterruptException:
        pass
    finally:
        # This code guarantees execution the exact moment you press Ctrl+C
        if logger is not None:
            logger.close_file()  # First, securely lock and save the CSV
            logger.plot_data()   # Second, instantly read that CSV and draw the graphs
            










