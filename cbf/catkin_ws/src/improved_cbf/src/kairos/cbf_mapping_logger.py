#!/usr/bin/env python3
"""
=================================================================================================
cbf_mapping_logger.py — Autonomous Map & Trajectory Generator

DESCRIPTION:
    This script logs the robot's X/Y Odometry, live obstacles, and safety data.
    Upon shutdown (Ctrl+C), it shifts the start coordinate to (0,0), calculates 
    the absolute global positions of the obstacles, and instantly generates a 
    2D overhead phase plot of the trial.

USAGE:
    chmod +x cbf_mapping_logger.py
    rosrun improved_cbf cbf_mapping_logger.py
=================================================================================================
"""

import rospy
import csv
import datetime
import os
import math
import rospkg
from std_msgs.msg import Float32, Float32MultiArray
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion
import matplotlib.pyplot as plt

class MapCBFLogger:
    def __init__(self, participant_id):
        self.pid = participant_id
        rospy.init_node('cbf_mapping_logger', anonymous=True, disable_signals=True)
        
        # State Variables
        self.latest_x = 0.0
        self.latest_y = 0.0
        self.latest_yaw = 0.0
        self.latest_h = 0.0
        
        # Memory Buffers for Plotting
        self.path_x = []
        self.path_y = []
        self.obs_x_points = []
        self.obs_y_points = []

        # =====================================================================
        # CSV Data Logger Setup (Universal Paths)
        # =====================================================================
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        rospack = rospkg.RosPack()
        try:
            package_path = rospack.get_path('improved_cbf')
            base_path = os.path.join(package_path, 'data')
            if not os.path.exists(base_path):
                os.makedirs(base_path)
            base_path = base_path + "/"
        except rospkg.common.ResourceNotFound:
            print("[WARNING] ROS package path not found. Saving locally.")
            base_path = "./"
            
        self.csv_filename = f"{base_path}map_data_{self.pid}_{timestamp_str}.csv"
        self.png_filename = self.csv_filename.replace('.csv', '.png')
        
        self.csv_file = open(self.csv_filename, mode='w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            'time_raw', 'robot_x', 'robot_y', 'robot_yaw', 'cbf_h'
        ])
        self.csv_file.flush()
        
        # Hook shutdown to trigger the map generation
        rospy.on_shutdown(self.generate_map)

        # =====================================================================
        # Subscribers
        # =====================================================================
        rospy.Subscriber('robot//robotnik_base_control/odom', Odometry, self._odom_cb)
        rospy.Subscriber('/haptic/obstacles', Float32MultiArray, self._obstacles_cb)
        rospy.Subscriber('/cbf/h', Float32, self._h_cb)

        print(f"\n[LOGGER ACTIVE] Recording map data for Participant: {self.pid}")
        print("Drive the robot through the course.")
        print("Press Ctrl+C when you reach the Finish Line to generate the map.\n")

    # =====================================================================
    # Callbacks
    # =====================================================================
    def _odom_cb(self, msg):
        self.latest_x = msg.pose.pose.position.x
        self.latest_y = msg.pose.pose.position.y
        
        # Convert 3D quaternion to 2D compass heading (Yaw)
        q = msg.pose.pose.orientation
        (roll, pitch, yaw) = euler_from_quaternion([q.x, q.y, q.z, q.w])
        self.latest_yaw = yaw

    def _obstacles_cb(self, msg):
        """Scans LiDAR points and calculates their global X,Y coordinates."""
        data = list(msg.data)
        
        for i in range(0, len(data) - 1, 2):
            dist = data[i]
            bearing = data[i + 1]
            
            # Filter out far-away walls to only map the boxes in the immediate test area
            if 0.1 < dist < 2.5:
                # Kairos conversion: 180 is front, 270 is left (+90 deg)
                phi = math.radians(bearing - 180.0)
                global_angle = self.latest_yaw + phi
                
                # Calculate absolute global position of the obstacle
                ox = self.latest_x + dist * math.cos(global_angle)
                oy = self.latest_y + dist * math.sin(global_angle)
                
                self.obs_x_points.append(ox)
                self.obs_y_points.append(oy)

    def _h_cb(self, msg):
        """Records the robot's path to memory and CSV."""
        self.latest_h = float(msg.data)
        now = rospy.Time.now().to_sec()
        
        self.path_x.append(self.latest_x)
        self.path_y.append(self.latest_y)
        
        self.csv_writer.writerow([now, self.latest_x, self.latest_y, self.latest_yaw, self.latest_h])

    # =====================================================================
    # Map Generation & Plotting (Runs on Ctrl+C)
    # =====================================================================
    def generate_map(self):
        self.csv_file.close()
        
        if not self.path_x:
            print("[ERROR] No data collected.")
            return
            
        print("\n[PROCESSING] Calculating trajectories and obstacle geometry...")
        
        # 1. Grab the starting coordinates to zero out the map
        start_x = self.path_x[0]
        start_y = self.path_y[0]
        
        # 2. Shift the robot's entire path so it starts exactly at (0,0)
        shifted_path_x = [x - start_x for x in self.path_x]
        shifted_path_y = [y - start_y for y in self.path_y]
        
        # 3. Shift all recorded obstacle points to match the new origin
        shifted_obs_x = [x - start_x for x in self.obs_x_points]
        shifted_obs_y = [y - start_y for y in self.obs_y_points]
        
        # 4. Generate the Plot
        plt.figure(figsize=(8, 8))
        
        # Plot the massive cluster of LiDAR hits as black dots. 
        # By setting alpha=0.05, overlapping points form solid black circles!
        if shifted_obs_x:
            plt.scatter(shifted_obs_x, shifted_obs_y, color='black', alpha=0.05, s=30, label='Avoid (Obstacles)')
        
        # Plot the human-driven trajectory
        plt.plot(shifted_path_x, shifted_path_y, color='#1f77b4', linewidth=2.5, label='Robot Path (BPSDF)')
        
        # Plot the Start (Red) and Goal/Finish (Green) dots
        plt.plot(0, 0, 'ro', markersize=8, label='$x_0$ (Start)')
        plt.plot(shifted_path_x[-1], shifted_path_y[-1], 'go', markersize=8, label='$x_{goal}$ (Finish)')
        
        # Formatting to match the screenshot
        plt.title(f"Control Barrier Function Trajectory - {self.pid}", fontweight='bold')
        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.legend(loc='lower left')
        plt.grid(True, linestyle=':', alpha=0.7)
        
        # Lock the aspect ratio so X and Y meters are scaled perfectly equally
        plt.gca().set_aspect('equal', adjustable='box')
        
        # 5. Save and Show
        plt.tight_layout()
        plt.savefig(self.png_filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Map saved to: {self.png_filename}")
        
        plt.show()

if __name__ == '__main__':
    print("\n" + "="*50)
    print("   Autonomous Map & Trajectory Generator")
    print("="*50)
    
    pid = input("Please enter the Participant ID (e.g., P01): ").strip()
    if not pid:
        pid = "Unknown_Participant"
        
    try:
        logger = MapCBFLogger(pid)
        rospy.spin()
    except KeyboardInterrupt:
        pass
