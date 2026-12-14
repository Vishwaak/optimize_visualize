#!/usr/bin/env python3
"""
=================================================================================================
cbf_joy10_ros1_1.py — Consolidated CBF safety filter for the RB-Kairos (ROS 1).

DESCRIPTION:
    This is the primary execution node for the RB-Kairos shared autonomy framework.
    It acts as a physical safety layer between the human operator's PS5 controller 
    and the robot's motor drivers.
    
    1. It subscribes to the front and rear LiDAR scanners.
    2. It transforms the raw laser scans into a unified Cartesian coordinate frame.
    3. It reads the human's desired velocity from the joystick.
    4. It feeds both the obstacle data and the joystick data into the mathematical 
       Control Barrier Function (CBF) core.
    5. It publishes the mathematically safe velocities to the robot.

INSTALLATION & SETUP:
    Place this file in your ROS workspace (e.g., ~/catkin_ws/src/improved_cbf/src/kairos/)
    Ensure you source your workspace before running:
    source ~/catkin_ws/devel/setup.bash

EXECUTION EXAMPLES:
    Because the BP-SDF configuration file is now located dynamically via rospkg, 
    you can run the node without any long path arguments:
    
        rosrun improved_cbf cbf_joy10_ros1.py
=================================================================================================
"""

import os
import rospkg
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

from improved_cbf.msg import HumanDetection

# Importing the core mathematical CBF filters (Matches apcbf_joy_ros1.py imports)
from cbf_core8 import (
    CBFParams,
    cbf_filter_multi,
    cbf_filter_multi_slack,
    cbf_filter_multi_slack_weighted,
    format_result,
)

# Allowed solver types mapped to the imported mathematical functions
VALID_TYPES = (
    'distance_multi',
    'distance_multi_slack',
    'distance_multi_slack_weighted',
)

class KairosCBFController:
    """
    Main ROS node class that handles all subscribing, publishing, and real-time 
    execution of the Control Barrier Function loop.
    """
    def __init__(self):
        rospy.init_node('kairos_cbf_controller_node', anonymous=True)

        # =====================================================================
        # Parameters & Architecture Setup
        # =====================================================================
        # The central coordinate frame of the robot chassis
        self.base_frame = rospy.get_param('~base_frame', 'robot_base_link')

        # ---- Topics (Aligned with Kairos v15/v16 architecture) ----
        self.front_scan_topic = rospy.get_param('~front_scan_topic', '/robot/front_laser/scan_filtered')
        self.rear_scan_topic  = rospy.get_param('~rear_scan_topic', '/robot/rear_laser/scan_filtered')
        self.joy_topic        = rospy.get_param('~joy_topic', '/joy_ps5')
        self.output_joy_topic = rospy.get_param('~output_joy_topic', '/robot/joy')
        self.human_topic      = rospy.get_param('~human_detection_topic', '/vision/human_detection')

        # Vision detections older than this are ignored -- protects against a dead/lagging
        # vision node leaving a stale "ghost" obstacle in the CBF's obstacle list forever.
        self.human_staleness_timeout = float(rospy.get_param('~human_staleness_timeout', 0.5))

        # ---- Joy axis mapping (Kairos specific for PS5 Controller) ----
        self.axis_vx = int(rospy.get_param('~axis_vx', 1))                # axes[1] -> Left Stick Y (Forward/Backward)
        self.axis_vy = int(rospy.get_param('~axis_vy', 0))                # axes[0] -> Left Stick X (Lateral/Strafing)
        self.axis_wz = int(rospy.get_param('~axis_wz', 2))                # axes[2] -> Right Stick X (Rotation)
        self.deadman_button = int(rospy.get_param('~deadman_button', 5))  # buttons[5] -> R1 (Must hold to drive)
        self.mode_button    = int(rospy.get_param('~mode_button', 4))     # buttons[4] -> L1 (Toggles holonomic/unicycle)

        # Maximum physical speeds allowed by the controller
        self.max_linear  = float(rospy.get_param('~max_linear_speed', 0.5))
        self.max_angular = float(rospy.get_param('~max_angular_speed', 1.0))

        # ---- CBF Configuration ----
        self.cbf_type = str(rospy.get_param('~cbf_type', 'distance_multi_slack_weighted'))
        if self.cbf_type not in VALID_TYPES:
            raise ValueError(f"cbf_type must be one of {VALID_TYPES}; got '{self.cbf_type}'")

        # System tuning limits
        self.influence_radius = float(rospy.get_param('~influence_radius', 0.9))  # Ignore obstacles further than this (meters)
        self.haptic_range     = float(rospy.get_param('~haptic_range', 0.7))      # Trigger vibrations within this range (meters)
        self.scan_max_range   = float(rospy.get_param('~scan_max_range', 5.0))    # Maximum LiDAR range to process
        self.loop_frequency   = float(rospy.get_param('~loop_frequency', 50.0))   # Target Hz for the main control loop

        # Per-obstacle overrides applied ONLY to the vision-based human detection point (see
        # _add_human_obstacle_point). None = fall back to the global CBFParams value below.
        # human_margin_override replaces sdf_margin in 'bpsdf' mode (the active mode on this
        # robot) or d_safe in 'point' mode -- NOT the same field, compute_barrier picks correctly.
        self.human_margin_override = rospy.get_param('~human_margin_override', None)
        self.human_alpha_override  = rospy.get_param('~human_alpha_override', None)
        if self.human_margin_override is not None:
            self.human_margin_override = float(self.human_margin_override)
        if self.human_alpha_override is not None:
            self.human_alpha_override = float(self.human_alpha_override)
        
        self.kinematic_model = str(rospy.get_param('~default_kinematic_model', 'holonomic'))

        # Dynamically locate the BP-SDF JSON configuration file
        rospack = rospkg.RosPack()
        try:
            pkg_path = rospack.get_path('improved_cbf')
            auto_json_path = os.path.join(pkg_path, 'src', 'kairos', 'bp_sdf_coeffs_kairos_expanded.json')
        except rospkg.common.ResourceNotFound:
            rospy.logerr("Could not find improved_cbf package. BP-SDF features may fail.")
            auto_json_path = ""

        # Package the settings to pass into the math core. 
        # Note: sdf_margin is tuned to 0.12 and p_base is tuned to 0.80 for this configuration.
        self.params = CBFParams(
            barrier_mode=str(rospy.get_param('~barrier_mode', 'bpsdf')),
            sdf_margin=float(rospy.get_param('~sdf_margin', 0.12)),
            sdf_config_path=str(rospy.get_param('~sdf_config_path', auto_json_path)),
            alpha=float(rospy.get_param('~alpha', 1)),
            d_safe=float(rospy.get_param('~d_safe', 0.55)),
            p_slack=float(rospy.get_param('~p_slack', 15.0)),
            p_base=float(rospy.get_param('~p_base', 0.80)),
            eta_w=float(rospy.get_param('~eta_w',1)),
            w_weight=float(rospy.get_param('~w_weight', 5)),
            kinematic_model=self.kinematic_model,
        )

        # Physical dimensions for drawing the safety boundary box in RViz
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
        self.latest_human_msg = None
        # Parallel to self.obstacle_points, same order/length: (margin_override, alpha_override)
        # for each obstacle -- (None, None) for ordinary LiDAR points (use global CBFParams),
        # or a specific tighter value for the vision-based human point.
        self.obstacle_margin_alpha = []

        # =====================================================================
        # TF Setup (For Coordinate Transformations)
        # =====================================================================
        self.tf_listener = tf.TransformListener()

        # Dispatch dictionary to easily swap between mathematical solvers
        self._dispatch = {
            'distance_multi':                 cbf_filter_multi,
            'distance_multi_slack':           cbf_filter_multi_slack,
            'distance_multi_slack_weighted':  cbf_filter_multi_slack_weighted,
        }

        # =====================================================================
        # Publishers
        # =====================================================================
        # Motor command output
        self.vfinal_joy_pub   = rospy.Publisher(self.output_joy_topic, Joy, queue_size=10)
        
        # Telemetry and state outputs
        self.h_pub            = rospy.Publisher('/cbf/h', Float32, queue_size=10)
        self.mode_pub         = rospy.Publisher('/cbf/kinematic_mode', String, queue_size=10)
        
        # RViz Visualization outputs
        self.desired_pub      = rospy.Publisher('/cbf/desired_marker', Marker, queue_size=10)
        self.safe_pub         = rospy.Publisher('/cbf/safe_marker', Marker, queue_size=10)
        self.boundary_pub     = rospy.Publisher('/cbf/boundary_marker', Marker, queue_size=10)
        self.obstacle_viz_pub = rospy.Publisher('/obstacle_marker', Marker, queue_size=10)
        self.pcld2_pub        = rospy.Publisher('/transformed_pcld2', PointCloud2, queue_size=10)

        # Haptic feedback integration topics (Sent to external haptic nodes)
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
        rospy.Subscriber(self.human_topic,      HumanDetection, self._human_cb, queue_size=1)

        # Timer that triggers the execution of the main CBF loop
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
            f'  REAR SCAN      : {self.rear_scan_topic}\n'
            f'  VISION HUMAN   : {self.human_topic} (staleness timeout {self.human_staleness_timeout}s)\n'
            f'  HUMAN OVERRIDE : margin={self.human_margin_override}  alpha={self.human_alpha_override}  '
            f'(None = uses global {self.params.sdf_margin if self.params.barrier_mode == "bpsdf" else self.params.d_safe}/{self.params.alpha})'
        )

    # =====================================================================
    # Callbacks (Listen and update internal state)
    # =====================================================================
    def _front_scan_cb(self, msg):
        """Updates the latest front LiDAR data."""
        self.front_scan_msg = msg

    def _rear_scan_cb(self, msg):
        """Updates the latest rear LiDAR data."""
        self.rear_scan_msg = msg

    def _human_cb(self, msg):
        """Updates the latest vision-based human detection. Staleness is checked at use time."""
        self.latest_human_msg = msg

    def _joy_cb(self, msg):
        """
        Parses human joystick input.
        Verifies if the deadman switch (R1) is held.
        Toggles between 3D (holonomic) and 2D (unicycle) driving modes if L1 is pressed.
        """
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
        """
        The central execution loop. Runs exactly once per timer trigger.
        """
        if not self.front_scan_msg and not self.rear_scan_msg:
            return

        # 1. PERCEPTION: Transform laser scans to robot_base_link and collect dense obstacle points
        self._transform_and_detect()

        # 2. INTENT: Extract desired velocities from raw joystick
        vdes_x = (self.raw_joy_msg.axes[self.axis_vx] if len(self.raw_joy_msg.axes) > self.axis_vx else 0.0) * self.max_linear
        vdes_wz = (self.raw_joy_msg.axes[self.axis_wz] if len(self.raw_joy_msg.axes) > self.axis_wz else 0.0) * self.max_angular
        vdes_y = (self.raw_joy_msg.axes[self.axis_vy] if len(self.raw_joy_msg.axes) > self.axis_vy else 0.0) * self.max_linear
        
        # If driving in car-like mode (unicycle), disable sideways sliding
        if self.kinematic_model != 'holonomic':
            vdes_y = 0.0

        # 3. SAFETY OVERRIDE: If deadman is not held, output zero velocity
        if not self.deadman_held:
            self._publish_vfinal_joy(0.0, 0.0, 0.0)
            self._publish_haptics()
            return

        # 4. CBF OPTIMIZATION: Pass points through the mathematical solver
        # Plain (x, y) for ordinary LiDAR points; (x, y, margin_override, alpha_override) only
        # for the vision-based human point, if it has an override set.
        obstacles = []
        for pt, (margin_i, alpha_i) in zip(self.obstacle_points, self.obstacle_margin_alpha):
            if margin_i is None and alpha_i is None:
                obstacles.append((pt.x, pt.y))
            else:
                obstacles.append((pt.x, pt.y, margin_i, alpha_i))
        try:
            fn = self._dispatch[self.cbf_type]
            result = fn(vdes_x, vdes_y, obstacles, self.params, vdes_wz=vdes_wz)
            self.latest_h = result.h if result.h is not None else 1.0
            
            # Publish modified joy message for the Kairos base controller
            self._publish_vfinal_joy(result.vx, result.vy, result.wz)
            
            # Publish telemetry for loggers
            self.h_pub.publish(Float32(data=float(self.latest_h)))
            self._publish_cbf_delta(vdes_x, vdes_y, result.vx, result.vy)
            
            # Draw visualizations
            self._publish_desired_arrow(vdes_x, vdes_y)
            self._publish_safe_arrow(result.vx, result.vy)

        except Exception as e:
            # If the solver crashes, halt the robot to prevent runaways
            rospy.logerr_throttle(1.0, f'CBF filter crashed: {e}')
            self._publish_vfinal_joy(0.0, 0.0, 0.0)

        # 5. VISUALIZATION & AUDIO/HAPTICS
        self._publish_obstacle_points()
        self._publish_boundary_marker()
        self._publish_haptics()

    def _publish_vfinal_joy(self, vx, vy, wz):
        """
        Normalizes the safe velocities back into a -1.0 to 1.0 joystick axis format
        and publishes them to /robot/joy exactly the way the v16 base controller expects.
        """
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
        """Executes the transformation for both LiDARs and publishes a combined pointcloud."""
        transformed_points = []
        self.obstacle_points = []
        self.obstacle_margin_alpha = []

        self._process_single_scan(self.front_scan_msg, 'robot_front_laser_link', transformed_points)
        self._process_single_scan(self.rear_scan_msg, 'robot_rear_laser_link', transformed_points)

        # Fold in the vision-based human detection as one more obstacle point, on the same
        # footing as any LiDAR point -- it goes through the identical influence_radius filter
        # and the same global d_safe/alpha in the CBF solve. This is deliberately NOT added to
        # transformed_points_list (so it stays out of the raw /transformed_pcld2 point cloud,
        # which is meant to reflect actual LiDAR returns only).
        self._add_human_obstacle_point()

        if transformed_points:
            header = Header()
            header.stamp = rospy.Time.now()
            header.frame_id = self.base_frame
            pcld2_msg = point_cloud2.create_cloud_xyz32(header, transformed_points)
            self.pcld2_pub.publish(pcld2_msg)

    def _process_single_scan(self, scan_msg, default_frame, transformed_points_list):
        """
        Takes raw polar coordinates from a LiDAR message, looks up the TF tree, 
        builds a homogeneous transformation matrix (Tx), and converts the points 
        to Cartesian X/Y coordinates in the robot_base_link frame.
        """
        if scan_msg is None:
            return

        source_frame = scan_msg.header.frame_id if scan_msg.header.frame_id else default_frame
        try:
            self.tf_listener.waitForTransform(self.base_frame, source_frame, rospy.Time(0), rospy.Duration(0.1))
            (trans, rot) = self.tf_listener.lookupTransform(self.base_frame, source_frame, rospy.Time(0))
        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            return

        # Build homogeneous transform Tx from translation and quaternion rotation
        Rq = tf.transformations.quaternion_matrix(rot)
        Tr = np.array([
            [1, 0, 0, trans[0]],
            [0, 1, 0, trans[1]],
            [0, 0, 1, trans[2]],
            [0, 0, 0, 1       ],
        ])
        Tx = np.dot(Tr, Rq)

        for i, r in enumerate(scan_msg.ranges):
            # Ignore points that are too close (sensor noise) or too far
            if scan_msg.range_min < r < min(scan_msg.range_max, self.scan_max_range):
                theta = scan_msg.angle_min + i * scan_msg.angle_increment
                
                # Polar to Cartesian mapping, then apply Tx matrix
                lidar_pt = np.array([r * math.cos(theta), r * math.sin(theta), 0.0, 1.0])
                base_pt = np.dot(Tx, lidar_pt)

                x_b, y_b = float(base_pt[0]), float(base_pt[1])
                transformed_points_list.append((x_b, y_b, 0.0))

                # Filtering: Only pass points inside the influence_radius to the math core
                if math.hypot(x_b, y_b) <= self.influence_radius:
                    self.obstacle_points.append(Point(x=x_b, y=y_b, z=0.0))
                    self.obstacle_margin_alpha.append((None, None))

    def _add_human_obstacle_point(self):
        """
        Converts the latest vision human detection (distance + bearing, in the shared
        Kairos bearing convention) back into an (x, y) point in base_link and appends
        it to self.obstacle_points, exactly like a LiDAR hit.

        Skipped entirely if: no detection has ever arrived, the last detection said
        'not detected', or the detection is older than human_staleness_timeout (guards
        against a dead/lagging vision node leaving a stale obstacle forever).

        Note: distance/bearing are measured from the camera, not base_link -- there is
        a small (few-cm) offset between the two that this does not correct for. Fine for
        a coarse safety point; not exact registration.
        """
        msg = self.latest_human_msg
        if msg is None or not msg.detected:
            return

        age = (rospy.Time.now() - msg.header.stamp).to_sec()
        if age < 0 or age > self.human_staleness_timeout:
            return

        # Inverse of the shared _kairos_bearing convention:
        # bearing = (180 + atan2(y, x)) % 360  =>  atan2(y, x) = bearing - 180
        angle_rad = math.radians(msg.bearing - 180.0)
        hx = msg.distance * math.cos(angle_rad)
        hy = msg.distance * math.sin(angle_rad)

        if math.hypot(hx, hy) <= self.influence_radius:
            self.obstacle_points.append(Point(x=float(hx), y=float(hy), z=0.0))
            self.obstacle_margin_alpha.append((self.human_margin_override, self.human_alpha_override))

    # =====================================================================
    # Kairos-Specific Haptic Feedback
    # =====================================================================
    @staticmethod
    def _kairos_bearing(x, y):
        """
        Translates raw math angles into the specific Kairos bearing system:
        0 deg = BEHIND,  90 = RIGHT,  180 = FRONT,  270 = LEFT
        """
        return (180.0 + math.degrees(math.atan2(y, x))) % 360.0

    def _publish_haptics(self):
        """Publishes distance and bearing arrays for the external haptic node to process."""
        if not self.obstacle_points:
            # Publish '99.0' as a dummy value indicating clear space
            self.haptic_pub.publish(Point(x=99.0, y=0.0, z=0.0))
            self.haptic_dir_pub.publish(Float32(data=0.0))
            self.haptic_multi_pub.publish(Float32MultiArray(data=[99.0, 0.0]))
            return

        # Find the absolute closest point for standard proximity mode
        nearest = min(self.obstacle_points, key=lambda p: math.hypot(p.x, p.y))
        dist_m = math.hypot(nearest.x, nearest.y)
        bearing = self._kairos_bearing(nearest.x, nearest.y)

        self.haptic_pub.publish(Point(x=float(dist_m), y=float(bearing), z=0.0))
        self.haptic_dir_pub.publish(Float32(data=float(bearing)))

        # Build an array of [dist1, bearing1, dist2, bearing2...] for multi-haptic mode
        pairs = []
        for p in self.obstacle_points:
            d = math.hypot(p.x, p.y)
            if d < self.haptic_range:
                pairs.extend([float(d), float(self._kairos_bearing(p.x, p.y))])
        
        multi = Float32MultiArray()
        multi.data = pairs if pairs else [99.0, 0.0]
        self.haptic_multi_pub.publish(multi)

    def _publish_cbf_delta(self, vdes_x, vdes_y, vx, vy):
        """
        Calculates 'delta' (the mathematical disagreement).
        It compares the speed magnitude the human asked for vs. what the CBF actually allowed.
        """
        delta = abs(math.hypot(vdes_x, vdes_y) - math.hypot(vx, vy))
        self.haptic_delta_pub.publish(Float32(data=float(delta)))

    # =====================================================================
    # Visualization Publishers (Drawing in RViz)
    # =====================================================================
    def _publish_desired_arrow(self, vx, vy):
        """Draws a blue arrow representing what the human wants the robot to do."""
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
        """Draws a green arrow representing what the math solver actually commanded."""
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
        """Draws red dots for every LiDAR hit that made it through the density filter."""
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
        """
        Draws the robot's footprint box in RViz.
        The box turns from Green (safe) -> Yellow/Orange (warning) -> Red (collision) 
        dynamically based on the latest calculated 'h' value.
        """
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

# Standard ROS Python node execution wrapper
if __name__ == '__main__':
    try:
        node = KairosCBFController()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass

