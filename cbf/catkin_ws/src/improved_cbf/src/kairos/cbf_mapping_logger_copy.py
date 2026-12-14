#!/usr/bin/env python3
"""
=================================================================================================
cbf_mapping_logger.py — Autonomous Map & Trajectory Generator (Publication Ready)

DESCRIPTION:
    This script logs the robot's X/Y Odometry, live obstacles, and safety data.
    Upon shutdown (Ctrl+C), it:
    1. Zeroes the coordinates to (0,0).
    2. Rotates the map 90 degrees so the path moves left-to-right.
    3. Uses DBSCAN clustering to convert raw LiDAR hits into solid geometric obstacles.
    4. Plots time annotations (waypoints) along the trajectory.
    5. Generates a combined figure showing the Spatial Map AND Safety (h) vs Time side-by-side.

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
import numpy as np
from sklearn.cluster import DBSCAN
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
        self.path_t = []        # Store the time values for the path
        self.path_h_vals = []   # Store the h values

        # =====================================================================
        # CSV Data Logger Setup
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
        
        q = msg.pose.pose.orientation
        (roll, pitch, yaw) = euler_from_quaternion([q.x, q.y, q.z, q.w])
        self.latest_yaw = yaw

    def _obstacles_cb(self, msg):
        """Scans LiDAR points and calculates their global X,Y coordinates."""
        data = list(msg.data)
        
        for i in range(0, len(data) - 1, 2):
            dist = data[i]
            bearing = data[i + 1]
            
            if 0.1 < dist < 2.5:
                phi = math.radians(bearing - 180.0)
                global_angle = self.latest_yaw + phi
                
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
        self.path_t.append(now)
        self.path_h_vals.append(self.latest_h)
        
        self.csv_writer.writerow([now, self.latest_x, self.latest_y, self.latest_yaw, self.latest_h])

    # =====================================================================
    # Map Generation & Plotting
    # =====================================================================
    def generate_map(self):
        self.csv_file.close()
        
        if not self.path_x:
            print("[ERROR] No data collected.")
            return
            
        print("\n[PROCESSING] Clustering obstacles and generating figure...")
        
        # 1. Zero out the map to the start coordinates
        start_x = self.path_x[0]
        start_y = self.path_y[0]
        
        shifted_path_x = [x - start_x for x in self.path_x]
        shifted_path_y = [y - start_y for y in self.path_y]
        
        shifted_obs_x = [x - start_x for x in self.obs_x_points]
        shifted_obs_y = [y - start_y for y in self.obs_y_points]
        
        # 2. Mathematical Rotation (Drive Left-to-Right)
        plot_path_x = [-y for y in shifted_path_y]
        plot_path_y = [x for x in shifted_path_x]
        
        plot_obs_x = [-y for y in shifted_obs_y]
        plot_obs_y = [x for x in shifted_obs_x]
        
        # Calculate normalized time for both graphs
        start_t = self.path_t[0]
        map_time_series = [t - start_t for t in self.path_t]
        
        # 3. Setup Combined Plot (1 Row, 2 Columns)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
        
        # =====================================================================
        # LEFT GRAPH (ax1): Spatial Trajectory Map
        # =====================================================================
        # 4. Cluster LiDAR hits into Geometric Obstacles
        if plot_obs_x:
            obs_data = np.array(list(zip(plot_obs_x, plot_obs_y)))
            clustering = DBSCAN(eps=0.3, min_samples=10).fit(obs_data)
            unique_labels = set(clustering.labels_)
            
            for label in unique_labels:
                if label == -1: 
                    continue
                cluster_points = obs_data[clustering.labels_ == label]
                cx = np.mean(cluster_points[:, 0])
                cy = np.mean(cluster_points[:, 1])
                circle = plt.Circle((cx, cy), radius=0.15, color='black', zorder=2)
                ax1.add_patch(circle)
                
            ax1.scatter([], [], color='black', s=100, label='Avoid (Obstacles)')
            
        # 5. Plot the Path, Start/Goal markers, and Time Waypoints
        ax1.plot(plot_path_x, plot_path_y, color='#1f77b4', linewidth=3.0, label='Robot Path (BPSDF)', zorder=3)
        ax1.plot(0, 0, 'ro', markersize=9, label='$x_0$ (Start)', zorder=4)
        ax1.plot(plot_path_x[-1], plot_path_y[-1], 'go', markersize=9, label='$x_{goal}$ (Finish)', zorder=4)
        
        interval = 5.0
        next_mark = interval
        for i, t in enumerate(map_time_series):
            if t >= next_mark:
                ax1.plot(plot_path_x[i], plot_path_y[i], 'ko', markersize=5, zorder=5)
                ax1.annotate(f"{int(t)}s", 
                            (plot_path_x[i], plot_path_y[i]),
                            textcoords="offset points", 
                            xytext=(5, 5), 
                            fontsize=10, 
                            fontweight='bold', 
                            color='black',
                            zorder=6)
                next_mark += interval

        # Apply Tight Axis Cropping
        margin = 0.5
        ax1.set_xlim(min(plot_path_x) - margin, max(plot_path_x) + margin)
        ax1.set_ylim(min(plot_path_y) - margin, max(plot_path_y) + margin)
        
        # Formatting for Map
        ax1.set_title(f"Spatial Trajectory Map - {self.pid}", fontweight='bold', fontsize=14)
        ax1.set_xlabel("X Position (m)", fontsize=12)
        ax1.set_ylabel("Y Position (m)", fontsize=12)
        ax1.legend(loc='best', framealpha=1.0)
        ax1.grid(True, linestyle='--', alpha=0.6, zorder=1)
        ax1.set_aspect('equal', adjustable='box')
        
        # =====================================================================
        # RIGHT GRAPH (ax2): Safety Value (h) vs. Time
        # =====================================================================
        ax2.plot(map_time_series, self.path_h_vals, color='orange', linewidth=2.5)
        ax2.axhline(0, color='red', linestyle='--', linewidth=2, label='Collision Boundary (h=0)')
        
        # Formatting for Time-Series
        ax2.set_title(f"CBF Safety Value (h) vs Time - {self.pid}", fontweight='bold', fontsize=14)
        ax2.set_xlabel("Time (s)", fontsize=12)
        ax2.set_ylabel("Safety Value (h)", fontsize=12)
        ax2.legend(loc='best')
        ax2.grid(True, linestyle='--', alpha=0.6)
        
        # =====================================================================
        # Save and Show Combined Figure
        # =====================================================================
        plt.tight_layout()
        combined_filename = self.csv_filename.replace('.csv', '_combined.png')
        plt.savefig(combined_filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Combined figure saved to: {combined_filename}")
        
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