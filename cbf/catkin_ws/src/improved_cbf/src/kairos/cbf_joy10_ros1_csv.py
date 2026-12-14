#!/usr/bin/env python3
# =================================================================================================
# cbf_joy_kairos_ros1.py — Consolidated CBF safety filter for the RB-Kairos (ROS 1).
#
# A single-file node that directly incorporates the dual-LiDAR perception stack 
# from the SharedAutonomyController (v15/v16) and processes the points through a 
# Control Barrier Function (CBF), outputting safe velocities to /robot/joy.
# =================================================================================================
#cd cbf/catkin_ws/src/improved_cbf/src/kairos/
# Also do this source : source devel/setup.bash
"""
    python3 cbf_joy10_ros1_csv.py _cbf_type:=distance_multi_slack_weighted _barrier_mode:=bpsdf _sdf_config_path:=/home/developer/cbf/catkin_ws/src/improved_cbf/src/kairos/bp_sdf_coeffs_kairos.json
python3 cbf_joy10_ros1_csv.py _cbf_type:=distance_multi_slack_weighted _barrier_mode:=bpsdf _sdf_config_path:=/home/developer/cbf/catkin_ws/src/improved_cbf/src/kairos/bp_sdf_coeffs_kairos.json _sdf_margin:=0.15 _w_weight:=0.1 _influence_radius:=1.0
"""
# OR
#cd /cbf/catkin_ws
# source devel/setup.bash

"""
rosrun improved_cbf cbf_joy10_ros1_csv.py _cbf_type:=distance_multi_slack_weighted _barrier_mode:=bpsdf _sdf_config_path:=/home/developer/cbf/catkin_ws/src/improved_cbf/src/kairos/bp_sdf_coeffs_kairos_expanded.json

"""

import csv
import datetime
import math
import numpy as np
import rospy
import tf
import tf.transformations

from geometry_msgs.msg import Point
from std_msgs.msg import Header, Float32, Float32MultiArray, String
from visualization_msgs.msg import Marker
from sensor_msgs.msg import LaserScan, PointCloud2, Joy
import sensor_msgs.point_cloud2 as point_cloud2

# Importing the core mathematical CBF filters (Matches apcbf_joy_ros1.py imports)
from cbf_core8 import (
    CBFParams,
    cbf_filter_multi,
    cbf_filter_multi_slack,
    cbf_filter_multi_slack_weighted,
    format_result,
)

VALID_TYPES = (
    'distance_multi',
    'distance_multi_slack',
    'distance_multi_slack_weighted',
)

class KairosCBFController:
    def __init__(self):
        rospy.init_node('kairos_cbf_controller_node', anonymous=True)

        # =====================================================================
        # Parameters & Architecture Setup
        # =====================================================================
        self.base_frame = rospy.get_param('~base_frame', 'robot_base_link')

        # ---- Topics (Aligned with Kairos v15/v16 architecture) ----
        self.front_scan_topic = rospy.get_param('~front_scan_topic', '/robot/front_laser/scan_filtered')
        self.rear_scan_topic  = rospy.get_param('~rear_scan_topic', '/robot/rear_laser/scan_filtered')
        self.joy_topic        = rospy.get_param('~joy_topic', '/joy_ps5')
        self.output_joy_topic = rospy.get_param('~output_joy_topic', '/robot/joy')

        # ---- Joy axis mapping (Kairos specific) ----
        self.axis_vx = int(rospy.get_param('~axis_vx', 1))          # axes[1] -> forward/backward
        self.axis_vy = int(rospy.get_param('~axis_vy', 0))          # axes[0] -> lateral/strafing
        self.axis_wz = int(rospy.get_param('~axis_wz', 2))          # axes[2] -> rotation (right stick X)
        self.deadman_button = int(rospy.get_param('~deadman_button', 5))  # buttons[5] for deadman
        self.mode_button    = int(rospy.get_param('~mode_button', 4))     # buttons[4] for mode toggle

        self.max_linear  = float(rospy.get_param('~max_linear_speed', 0.5))
        self.max_angular = float(rospy.get_param('~max_angular_speed', 1.0))

        # ---- CBF Configuration ----
        self.cbf_type = str(rospy.get_param('~cbf_type', 'distance_multi_slack_weighted'))
        if self.cbf_type not in VALID_TYPES:
            raise ValueError(f"cbf_type must be one of {VALID_TYPES}; got '{self.cbf_type}'")

        self.influence_radius = float(rospy.get_param('~influence_radius', 0.9))
        self.haptic_range     = float(rospy.get_param('~haptic_range', 0.7))
        self.scan_max_range   = float(rospy.get_param('~scan_max_range', 5.0))
        self.loop_frequency   = float(rospy.get_param('~loop_frequency', 50.0))
        
        self.kinematic_model = str(rospy.get_param('~default_kinematic_model', 'holonomic'))

        self.params = CBFParams(
            barrier_mode=str(rospy.get_param('~barrier_mode', 'bpsdf')),
            sdf_margin=float(rospy.get_param('~sdf_margin', 0.2)),
            sdf_config_path=str(rospy.get_param('~sdf_config_path', '')),
            alpha=float(rospy.get_param('~alpha', 1)),
            d_safe=float(rospy.get_param('~d_safe', 0.55)),
            p_slack=float(rospy.get_param('~p_slack', 15.0)),
            p_base=float(rospy.get_param('~p_base', 0.16)),
            eta_w=float(rospy.get_param('~eta_w',1)),
            w_weight=float(rospy.get_param('~w_weight', 5)),
            kinematic_model=self.kinematic_model,
        )

        self.robot_half_x = float(rospy.get_param('~robot_half_x', 0.375))
        self.robot_half_y = float(rospy.get_param('~robot_half_y', 0.305))

        # =====================================================================
        # State Variables
        # =====================================================================
        self.front_scan_msg = None
        self.rear_scan_msg  = None
        self.obstacle_points = []
        self.raw_joy_msg = Joy()
        self.deadman_held = False
        self._prev_mode_btn = 0
        self.latest_h = 1.0

        # =====================================================================
        # TF Setup
        # =====================================================================
        self.tf_listener = tf.TransformListener()

        # Dispatch table for the core CBF filters
        self._dispatch = {
            'distance_multi':                 cbf_filter_multi,
            'distance_multi_slack':           cbf_filter_multi_slack,
            'distance_multi_slack_weighted':  cbf_filter_multi_slack_weighted,
        }

        # =====================================================================
        # Publishers
        # =====================================================================
        self.vfinal_joy_pub   = rospy.Publisher(self.output_joy_topic, Joy, queue_size=10)
        self.h_pub            = rospy.Publisher('/cbf/h', Float32, queue_size=10)
        self.mode_pub         = rospy.Publisher('/cbf/kinematic_mode', String, queue_size=10)
        self.desired_pub      = rospy.Publisher('/cbf/desired_marker', Marker, queue_size=10)
        self.safe_pub         = rospy.Publisher('/cbf/safe_marker', Marker, queue_size=10)
        self.boundary_pub     = rospy.Publisher('/cbf/boundary_marker', Marker, queue_size=10)
        self.obstacle_viz_pub = rospy.Publisher('/obstacle_marker', Marker, queue_size=10)
        self.pcld2_pub        = rospy.Publisher('/transformed_pcld2', PointCloud2, queue_size=10)

        # Haptic publishers
        self.haptic_pub       = rospy.Publisher('/haptic/obstacle', Point, queue_size=1)
        self.haptic_dir_pub   = rospy.Publisher('/haptic/direction', Float32, queue_size=1)
        self.haptic_multi_pub = rospy.Publisher('/haptic/obstacles', Float32MultiArray, queue_size=1)
        self.haptic_delta_pub = rospy.Publisher('/haptic/cbf_delta', Float32, queue_size=1)

        # =====================================================================
        # Subscribers
        # =====================================================================
        rospy.Subscriber(self.front_scan_topic, LaserScan, self._front_scan_cb, queue_size=5)
        rospy.Subscriber(self.rear_scan_topic,  LaserScan, self._rear_scan_cb, queue_size=5)
        rospy.Subscriber(self.joy_topic,        Joy,       self._joy_cb, queue_size=10)

        # Main loop timer
        rospy.Timer(rospy.Duration(1.0 / self.loop_frequency), self._main_loop)

        rospy.loginfo(
            f'Kairos CBF Filter initialized.\n'
            f'  cbf_type       : {self.cbf_type}\n'
            f'  barrier_mode   : {self.params.barrier_mode}\n'
            f'  default_model  : {self.kinematic_model}\n'
            f'  influence_rad  : {self.influence_radius}\n'
            f'  JOY IN         : {self.joy_topic}\n'
            f'  CMD OUT        : {self.output_joy_topic}\n'
            f'  FRONT SCAN     : {self.front_scan_topic}\n'
            f'  REAR SCAN      : {self.rear_scan_topic}'
        )
        # =====================================================================
        # CSV Data Logger Setup
        # =====================================================================
        # Creates a unique file name like: kairos_cbf_log_20260810_153022.csv
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        #self.csv_filename = rospy.get_param('~csv_name', f'/tmp/kairos_cbf_log_{timestamp_str}.csv')
        self.csv_filename = rospy.get_param('~csv_name', f'/home/developer/cbf/catkin_ws/src/improved_cbf/src/kairos/my_test_data_{timestamp_str}.csv')
        self.csv_file = open(self.csv_filename, mode='w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        # Write the header row
        self.csv_writer.writerow([
            'time_beginning_raw', 'time_end_raw', 
            'time_beginning_hr', 'time_end_hr', 
            'h', 'vx', 'vy', 'wz'
        ])
        self.csv_file.flush()
        # Ensure the file closes safely if the node is killed
        rospy.on_shutdown(self._shutdown_hook)
        
    # =====================================================================
    # Callbacks
    # =====================================================================
    def _front_scan_cb(self, msg):
        self.front_scan_msg = msg

    def _rear_scan_cb(self, msg):
        self.rear_scan_msg = msg

    def _joy_cb(self, msg):
        self.raw_joy_msg = msg
        self.deadman_held = (msg.buttons[self.deadman_button] == 1 if self.deadman_button < len(msg.buttons) else False)

        # Toggle holonomic/unicycle
        curr_mode_btn = (msg.buttons[self.mode_button] if self.mode_button < len(msg.buttons) else 0)
        if curr_mode_btn == 1 and self._prev_mode_btn == 0:
            self.kinematic_model = 'unicycle' if self.kinematic_model == 'holonomic' else 'holonomic'
            self.params.kinematic_model = self.kinematic_model
            rospy.loginfo(f'Kinematic mode switched to: {self.kinematic_model}')
        self._prev_mode_btn = curr_mode_btn
        self.mode_pub.publish(String(data=self.kinematic_model))

    # =====================================================================
    # Main Loop (Perception + Control Barrier Function)
    # =====================================================================
    def _main_loop(self, event=None):
        if not self.front_scan_msg and not self.rear_scan_msg:
            return

        time_beginning = rospy.Time.now().to_sec()   # <-- add
        
        
        # 1. Transform laser scans to robot_base_link and collect dense obstacle points
        self._transform_and_detect()

        # 2. Extract desired velocities from raw joystick
        vdes_x = (self.raw_joy_msg.axes[self.axis_vx] if len(self.raw_joy_msg.axes) > self.axis_vx else 0.0) * self.max_linear
        vdes_wz = (self.raw_joy_msg.axes[self.axis_wz] if len(self.raw_joy_msg.axes) > self.axis_wz else 0.0) * self.max_angular
        vdes_y = (self.raw_joy_msg.axes[self.axis_vy] if len(self.raw_joy_msg.axes) > self.axis_vy else 0.0) * self.max_linear
        
        if self.kinematic_model != 'holonomic':
            vdes_y = 0.0

        # 3. If deadman is not held, output zero velocity
        if not self.deadman_held:
            vdes_x = 0.0
            vdes_y = 0.0
            vdes_wz = 0.0

        # 4. Pass points through CBF
        obstacles = [(p.x, p.y) for p in self.obstacle_points]
        try:
            fn = self._dispatch[self.cbf_type]
            result = fn(vdes_x, vdes_y, obstacles, self.params, vdes_wz=vdes_wz)
            self.latest_h = result.h if result.h is not None else 1.0
            
            # Publish modified joy message for the Kairos base controller
            self._publish_vfinal_joy(result.vx, result.vy, result.wz)
            
            # Diagnostics
            self.h_pub.publish(Float32(data=float(self.latest_h)))
            self._publish_cbf_delta(vdes_x, vdes_y, result.vx, result.vy)
            self._publish_desired_arrow(vdes_x, vdes_y)
            self._publish_safe_arrow(result.vx, result.vy)
            
            # --- log this iteration to CSV ---            
            time_end = rospy.Time.now().to_sec()                     
            
            # Convert raw seconds into human-readable clock strings (HH:MM:SS.mmm)
            time_beg_hr = datetime.datetime.fromtimestamp(time_beginning).strftime('%H:%M:%S.%f')[:-3]
            time_end_hr = datetime.datetime.fromtimestamp(time_end).strftime('%H:%M:%S.%f')[:-3]
            
            # Write both the raw numbers and the formatted strings
            self.csv_writer.writerow([
                time_beginning, time_end,
                time_beg_hr, time_end_hr,
                self.latest_h, result.vx, result.vy, result.wz
            ])                                                      
            
            self.csv_file.flush()                                     # <-- add

        except Exception as e:
            rospy.logerr_throttle(1.0, f'CBF filter crashed: {e}')
            self._publish_vfinal_joy(0.0, 0.0, 0.0)

        # 5. Visualizations & Haptics
        self._publish_obstacle_points()
        self._publish_boundary_marker()
        self._publish_haptics()

    def _publish_vfinal_joy(self, vx, vy, wz):
        """Writes the safe velocity back into /robot/joy exactly the way v16 does."""
        out_joy = Joy()
        out_joy.header = self.raw_joy_msg.header
        out_joy.buttons = self.raw_joy_msg.buttons
        
        axes_list = list(self.raw_joy_msg.axes) if self.raw_joy_msg.axes else [0.0]*6
        
        # Replace the axes with safe commands (axes[1] = x/forward, axes[0] = y/lateral)
        if len(axes_list) > self.axis_vx:
            axes_list[self.axis_vx] = vx / self.max_linear if self.max_linear > 0 else 0.0
        if len(axes_list) > self.axis_vy:
            axes_list[self.axis_vy] = vy / self.max_linear if self.max_linear > 0 else 0.0
        
        if len(axes_list) > self.axis_wz:
            axes_list[self.axis_wz] = wz / self.max_angular if self.max_angular > 0 else 0.0
                
        out_joy.axes = tuple(axes_list)
        self.vfinal_joy_pub.publish(out_joy)

    # =====================================================================
    # Perception Pipeline (Merging Front & Rear LiDAR)
    # =====================================================================
    def _transform_and_detect(self):
        transformed_points = []
        self.obstacle_points = []

        self._process_single_scan(self.front_scan_msg, 'robot_front_laser_link', transformed_points)
        self._process_single_scan(self.rear_scan_msg, 'robot_rear_laser_link', transformed_points)

        if transformed_points:
            header = Header()
            header.stamp = rospy.Time.now()
            header.frame_id = self.base_frame
            pcld2_msg = point_cloud2.create_cloud_xyz32(header, transformed_points)
            self.pcld2_pub.publish(pcld2_msg)

    def _process_single_scan(self, scan_msg, default_frame, transformed_points_list):
        if scan_msg is None:
            return

        source_frame = scan_msg.header.frame_id if scan_msg.header.frame_id else default_frame
        try:
            self.tf_listener.waitForTransform(self.base_frame, source_frame, rospy.Time(0), rospy.Duration(0.1))
            (trans, rot) = self.tf_listener.lookupTransform(self.base_frame, source_frame, rospy.Time(0))
        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            return

        Rq = tf.transformations.quaternion_matrix(rot)
        Tr = np.array([
            [1, 0, 0, trans[0]],
            [0, 1, 0, trans[1]],
            [0, 0, 1, trans[2]],
            [0, 0, 0, 1       ],
        ])
        Tx = np.dot(Tr, Rq)

        for i, r in enumerate(scan_msg.ranges):
            if scan_msg.range_min < r < min(scan_msg.range_max, self.scan_max_range):
                theta = scan_msg.angle_min + i * scan_msg.angle_increment
                lidar_pt = np.array([r * math.cos(theta), r * math.sin(theta), 0.0, 1.0])
                base_pt = np.dot(Tx, lidar_pt)

                x_b, y_b = float(base_pt[0]), float(base_pt[1])
                transformed_points_list.append((x_b, y_b, 0.0))

                # Dense obstacle sampling
                if math.hypot(x_b, y_b) <= self.influence_radius:
                    self.obstacle_points.append(Point(x=x_b, y=y_b, z=0.0))

    # =====================================================================
    # Kairos-Specific Haptic Feedback
    # =====================================================================
    @staticmethod
    def _kairos_bearing(x, y):
        """Kairos specific: 0 deg = BEHIND,  90 = RIGHT,  180 = FRONT,  270 = LEFT"""
        return (180.0 + math.degrees(math.atan2(y, x))) % 360.0

    def _publish_haptics(self):
        if not self.obstacle_points:
            self.haptic_pub.publish(Point(x=99.0, y=0.0, z=0.0))
            self.haptic_dir_pub.publish(Float32(data=0.0))
            self.haptic_multi_pub.publish(Float32MultiArray(data=[99.0, 0.0]))
            return

        nearest = min(self.obstacle_points, key=lambda p: math.hypot(p.x, p.y))
        dist_m = math.hypot(nearest.x, nearest.y)
        bearing = self._kairos_bearing(nearest.x, nearest.y)

        self.haptic_pub.publish(Point(x=float(dist_m), y=float(bearing), z=0.0))
        self.haptic_dir_pub.publish(Float32(data=float(bearing)))

        pairs = []
        for p in self.obstacle_points:
            d = math.hypot(p.x, p.y)
            if d < self.haptic_range:
                pairs.extend([float(d), float(self._kairos_bearing(p.x, p.y))])
        
        multi = Float32MultiArray()
        multi.data = pairs if pairs else [99.0, 0.0]
        self.haptic_multi_pub.publish(multi)

    def _publish_cbf_delta(self, vdes_x, vdes_y, vx, vy):
        delta = abs(math.hypot(vdes_x, vdes_y) - math.hypot(vx, vy))
        self.haptic_delta_pub.publish(Float32(data=float(delta)))

    # =====================================================================
    # Visualization Publishers
    # =====================================================================
    def _publish_desired_arrow(self, vx, vy):
        m = Marker()
        m.header.frame_id = self.base_frame
        m.header.stamp = rospy.Time.now()
        m.ns = 'cbf_desired'
        m.type = Marker.ARROW
        m.scale.x, m.scale.y, m.scale.z = 0.04, 0.08, 0.1
        m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.4, 1.0, 0.9
        m.pose.orientation.w = 1.0
        m.points = [Point(x=0.0, y=0.0, z=0.0), Point(x=float(vx), y=float(vy), z=0.0)]
        m.lifetime = rospy.Duration(0.2)
        self.desired_pub.publish(m)

    def _publish_safe_arrow(self, vx, vy):
        m = Marker()
        m.header.frame_id = self.base_frame
        m.header.stamp = rospy.Time.now()
        m.ns = 'cbf_safe'
        m.type = Marker.ARROW
        m.scale.x, m.scale.y, m.scale.z = 0.05, 0.1, 0.12
        m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 1.0, 0.3, 1.0
        m.pose.orientation.w = 1.0
        m.points = [Point(x=0.0, y=0.0, z=0.0), Point(x=float(vx), y=float(vy), z=0.0)]
        m.lifetime = rospy.Duration(0.2)
        self.safe_pub.publish(m)

    def _publish_obstacle_points(self):
        m = Marker()
        m.header.frame_id = self.base_frame
        m.header.stamp = rospy.Time.now()
        m.ns = 'obstacles'
        m.type = Marker.POINTS
        m.scale.x, m.scale.y = 0.025, 0.025
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.1, 0.8
        m.pose.orientation.w = 1.0
        m.points = self.obstacle_points
        m.lifetime = rospy.Duration(0.15)
        self.obstacle_viz_pub.publish(m)

    def _publish_boundary_marker(self):
        h = self.latest_h
        if h > 0.10: r, g, b = 0.1, 0.9, 0.2
        elif h > 0.02:
            t = max(0.0, min(1.0, (h - 0.02) / 0.08))
            r, g, b = 1.0 - 0.9 * t, 0.2 + 0.7 * t, 0.0
        else: r, g, b = 1.0, 0.0, 0.0

        hx, hy = self.robot_half_x, self.robot_half_y
        corners = [
            Point(x= hx, y= hy, z=0.01), Point(x= hx, y=-hy, z=0.01),
            Point(x=-hx, y=-hy, z=0.01), Point(x=-hx, y= hy, z=0.01),
            Point(x= hx, y= hy, z=0.01)
        ]

        m = Marker()
        m.header.frame_id = self.base_frame
        m.header.stamp = rospy.Time.now()
        m.ns = 'safety_boundary'
        m.type = Marker.LINE_STRIP
        m.scale.x = 0.02
        m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, 0.9
        m.pose.orientation.w = 1.0
        m.points = corners
        m.lifetime = rospy.Duration(0.15)
        self.boundary_pub.publish(m)
        
    def _shutdown_hook(self):
        """Safely closes the CSV file when the node is shut down."""
        if hasattr(self, 'csv_file') and not self.csv_file.closed:
            self.csv_file.close()
            rospy.loginfo(f"Successfully saved CBF run data to: {self.csv_filename}")
    
if __name__ == '__main__':
    try:
        node = KairosCBFController()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass