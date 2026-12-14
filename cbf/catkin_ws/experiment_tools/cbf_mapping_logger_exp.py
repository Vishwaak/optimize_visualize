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
    5. Generates a second figure showing Displacement and Safety (h) over time.

USAGE (normally started by run_experiment.sh):
    python3 cbf_mapping_logger_exp.py --id 1241 --exp 3 --outdir /path/to/folder [--stamp 20261211_101500]

EXPERIMENT VERSION of cbf_mapping_logger1_copy.py: same map and graphs, but the participant id,
experiment number and output folder come from the command line (no input() prompt), no window is
opened at the end (the PNGs are just saved), the CSV is flushed on every row, and the files are
named  exp<N>_<id>_<date>_<time>_map.csv / _map.png / _map_timeseries.png.
Stop with Ctrl-C (or SIGTERM): the figures are generated then.
=================================================================================================
"""

import rospy
import csv
import datetime
import os
import math
import sys
import signal
import argparse
import numpy as np
from sklearn.cluster import DBSCAN
from std_msgs.msg import Float32, Float32MultiArray
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion
import matplotlib
matplotlib.use('Agg')            # never open a window; only save PNG files
import matplotlib.pyplot as plt

class MapCBFLogger:
    def __init__(self, participant_id, exp, outdir, stamp):
        self.pid = participant_id
        self.exp = exp
        self._done = False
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
        os.makedirs(outdir, exist_ok=True)
        self.csv_filename = os.path.join(outdir, f"exp{exp}_{self.pid}_{stamp}_map.csv")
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
        self.csv_file.flush()

    # =====================================================================
    # Map Generation & Plotting
    # =====================================================================
    def generate_map(self):
        if self._done:                    # runs once, whichever shutdown path calls it first
            return
        self._done = True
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
        # Maps -Y to the new X-axis (forward), and X to the new Y-axis (lateral)
        plot_path_x = [-y for y in shifted_path_y]
        plot_path_y = [x for x in shifted_path_x]
        
        plot_obs_x = [-y for y in shifted_obs_y]
        plot_obs_y = [x for x in shifted_obs_x]
        
        # 3. Setup Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 4. Cluster LiDAR hits into Geometric Obstacles
        if plot_obs_x:
            obs_data = np.array(list(zip(plot_obs_x, plot_obs_y)))
            
            # DBSCAN groups points within 0.3m of each other. 
            clustering = DBSCAN(eps=0.3, min_samples=10).fit(obs_data)
            unique_labels = set(clustering.labels_)
            
            for label in unique_labels:
                if label == -1: # Ignore outliers/noise
                    continue
                
                # Find centroid of the cluster
                cluster_points = obs_data[clustering.labels_ == label]
                cx = np.mean(cluster_points[:, 0])
                cy = np.mean(cluster_points[:, 1])
                
                # Draw a solid black circle (0.15m radius) at the centroid
                circle = plt.Circle((cx, cy), radius=0.15, color='black', zorder=2)
                ax.add_patch(circle)
                
            # Add a dummy scatter point solely to generate the legend entry
            ax.scatter([], [], color='black', s=100, label='Avoid (Obstacles)')
            
        # 5. Plot the Path and Start/Goal markers
        ax.plot(plot_path_x, plot_path_y, color='#1f77b4', linewidth=3.0, label='Robot Path (BPSDF)', zorder=3)
        ax.plot(0, 0, 'ro', markersize=9, label='$x_0$ (Start)', zorder=4)
        ax.plot(plot_path_x[-1], plot_path_y[-1], 'go', markersize=9, label='$x_{goal}$ (Finish)', zorder=4)
        
        # =====================================================================
        # NEW: Time Annotations (Waypoints)
        # =====================================================================
        # Calculate normalized time for the spatial map
        start_t = self.path_t[0]
        map_time_series = [t - start_t for t in self.path_t]
        
        # Place a marker and label every 5 seconds
        interval = 5.0
        next_mark = interval
        for i, t in enumerate(map_time_series):
            if t >= next_mark:
                # Draw a small black dot on the path
                ax.plot(plot_path_x[i], plot_path_y[i], 'ko', markersize=5, zorder=5)
                
                # Add the text label (e.g., "5s") slightly offset from the dot
                ax.annotate(f"{int(t)}s", 
                            (plot_path_x[i], plot_path_y[i]),
                            textcoords="offset points", 
                            xytext=(5, 5), 
                            fontsize=10, 
                            fontweight='bold', 
                            color='black',
                            zorder=6)
                next_mark += interval
        # =====================================================================

        # 6. Apply Tight Axis Cropping (Leave a 0.5m margin around the trajectory)
        margin = 0.5
        ax.set_xlim(min(plot_path_x) - margin, max(plot_path_x) + margin)
        ax.set_ylim(min(plot_path_y) - margin, max(plot_path_y) + margin)
        
        # Formatting
        ax.set_title(f"Control Barrier Function Trajectory - {self.pid} (Experiment {self.exp})", fontweight='bold', fontsize=14)
        ax.set_xlabel("X Position (m)", fontsize=12)
        ax.set_ylabel("Y Position (m)", fontsize=12)
        ax.legend(loc='best', framealpha=1.0)
        ax.grid(True, linestyle='--', alpha=0.6, zorder=1)
        ax.set_aspect('equal', adjustable='box')
        
        # 7. Save the Spatial Map
        plt.tight_layout()
        plt.savefig(self.png_filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Publication figure saved to: {self.png_filename}")
        
        # =====================================================================
        # 8. Generate Time-Series Plots (Displacement & Safety Value)
        # =====================================================================
        print("[PROCESSING] Generating Time-Series graphs...")
        
        # Calculate straight-line displacement from the (0,0) starting point
        displacement = [math.hypot(x, y) for x, y in zip(shifted_path_x, shifted_path_y)]
        
        # Create a new figure with 1 row and 2 columns
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Left Graph: Displacement vs. Time
        ax1.plot(map_time_series, displacement, color='purple', linewidth=2.5)
        ax1.set_title("Robot Displacement vs Time", fontweight='bold')
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Displacement from Start (m)")
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        # Right Graph: CBF Safety Value (h) vs. Time
        ax2.plot(map_time_series, self.path_h_vals, color='orange', linewidth=2.5)
        ax2.axhline(0, color='red', linestyle='--', linewidth=2, label='Collision Boundary (h=0)')
        ax2.set_title("CBF Safety Value (h) vs Time", fontweight='bold')
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Safety Value (h)")
        ax2.legend(loc='best')
        ax2.grid(True, linestyle='--', alpha=0.6)
        
        # Save the new figure next to your map
        plt.tight_layout()
        ts_filename = self.csv_filename.replace('.csv', '_timeseries.png')
        plt.savefig(ts_filename, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Time-series figure saved to: {ts_filename}")
        
        plt.close('all')

def _on_sigterm(signum, frame):
    raise KeyboardInterrupt           # treat "terminate" like Ctrl-C so the figures are still made


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="participant id")
    ap.add_argument("--exp", required=True, help="experiment number")
    ap.add_argument("--outdir", required=True, help="folder for the csv and png files")
    ap.add_argument("--stamp", default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    args, _ = ap.parse_known_args(rospy.myargv()[1:])
    signal.signal(signal.SIGTERM, _on_sigterm)

    logger = MapCBFLogger(args.id, args.exp, args.outdir, args.stamp)
    try:
        rospy.spin()
    except KeyboardInterrupt:
        pass
    logger.generate_map()                 # (also registered with rospy.on_shutdown; runs only once)
