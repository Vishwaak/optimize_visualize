#!/usr/bin/env python3
# =================================================================================================
# haptic_node6_ros1.py  —  ROS 1 translation of haptic_node6 (wrapped around haptic_core5).
#
# Modes:
#   proximity         — multi-obstacle L/R from /haptic/obstacles (point-distance)
#   proximity_single  — single nearest obstacle from /haptic/obstacle (legacy)
#   bpsdf             — shape-aware barrier h from /cbf/h (BP-SDF rectangle)
#   cbf               — CBF disagreement intensity from /haptic/cbf_delta
#
# Run:
#   rosrun <your_package> haptic_node6_ros1.py _source:=bpsdf
#   rosrun <your_package> haptic_node6_ros1.py _source:=cbf _calibration_file:=haptic_calibration.json _participant_id:=P01
# =================================================================================================

import json
import os
import sys

os.environ.setdefault(
    "PULSE_SINK",
    "alsa_output.usb-Sony_Interactive_Entertainment_Wireless_Controller-00.analog-surround-40",
)

import rospy
from std_msgs.msg import Float32, Float32MultiArray
from geometry_msgs.msg import Point, Twist
from sensor_msgs.msg import Joy

from haptic_core5 import HapticAudioEngine


class HapticNodeROS1:
    def __init__(self):
        rospy.init_node("haptic_audio_node", anonymous=True)

        # ---- parameters ----
        self.source = rospy.get_param("~source", "bpsdf")
        self.d_safe = float(rospy.get_param("~d_safe", 0.3))
        
        # ---- rear-warning beep ----
        #cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/robot/robotnik_base_control/cmd_vel")
        self.rear_center = float(rospy.get_param("~rear_center_deg", 0.0))
        self.rear_halfwidth = float(rospy.get_param("~rear_halfwidth_deg", 60.0))
        self.beep_amp = float(rospy.get_param("~beep_amp", 0.2))
        self.reverse_thresh = float(rospy.get_param("~reverse_thresh", 0.01))
        self._vx = 0.0

        # ---- Core tuning parameters ----
        min_d = float(rospy.get_param("~min_dst_m", 0.3))
        max_d = float(rospy.get_param("~max_dst_m", 0.7))
        master = float(rospy.get_param("~master", 0.4))
        device = str(rospy.get_param("~device", "pulse"))
        force_func = int(rospy.get_param("~force_func", 2))
        alpha = float(rospy.get_param("~alpha", 0.5))

        # ---- Load per-user calibration if provided ----
        self._cal_low = 0.0     # intensity floor (maps to user's perception threshold)
        self._cal_high = 1.0    # intensity ceiling (maps to user's comfort limit)
        cal_file = str(rospy.get_param("~calibration_file", ""))
        pid = str(rospy.get_param("~participant_id", ""))
        
        if cal_file and pid:
            master = self._load_calibration(cal_file, pid, master)

        self.engine = HapticAudioEngine(
            device=device,
            haptic_channels=(2, 3),
            freq=60.0,
            master=master,
            min_dst=min_d,
            max_dst=max_d,
            force_func=force_func,
            alpha=alpha,
            smooth=0.0008,
        )

        self._direction_deg = 0.0

        # velocity command feed for the reverse gate (all modes)
        #rospy.Subscriber(cmd_vel_topic, Twist, self._cmd_vel_cb, queue_size=1)
        rospy.Subscriber("/joy_ps5", Joy, self._joy_cb, queue_size=1)

        # ---- source selection ----
        if self.source == "proximity":
            rospy.Subscriber("/haptic/obstacles", Float32MultiArray, self._multi_obstacle_cb, queue_size=1)
            rospy.loginfo(
                "Haptic source = PROXIMITY (multi-obstacle)\n"
                "  topic: /haptic/obstacles (Float32MultiArray: [d1,b1,d2,b2,...])")

        elif self.source == "proximity_single":
            rospy.Subscriber("/haptic/obstacle", Point, self._proximity_single_cb, queue_size=1)
            rospy.loginfo(
                "Haptic source = PROXIMITY_SINGLE\n"
                "  topic: /haptic/obstacle (Point: x=dist_m, y=dir_deg)")

        elif self.source == "bpsdf":
            # Shape-aware: use barrier value h directly (already encodes rectangle)
            self._h_max = float(rospy.get_param("~h_max", 0.15))
            rospy.Subscriber("/cbf/h", Float32, self._bpsdf_h_cb, queue_size=1)
            rospy.Subscriber("/haptic/direction", Float32, self._direction_cb, queue_size=1)
            # Also subscribe to obstacles for rear beep only
            rospy.Subscriber("/haptic/obstacles", Float32MultiArray, self._rear_beep_only_cb, queue_size=1)
            rospy.loginfo(
                f"Haptic source = BPSDF (barrier h → intensity)\n"
                f"  h_max={self._h_max:.3f}  (vibration starts when h drops below this)\n"
                f"  topics: /cbf/h, /haptic/direction, /haptic/obstacles (rear beep only)")

        elif self.source == "cbf":
            self._max_delta = float(rospy.get_param("~max_delta", 0.15))
            self._latest_delta = 0.0
            rospy.Subscriber("/haptic/cbf_delta", Float32, self._cbf_delta_cb, queue_size=1)
            rospy.Subscriber("/haptic/direction", Float32, self._direction_cb, queue_size=1)
            rospy.loginfo(
                f"Haptic source = CBF (disagreement intensity)\n"
                f"  max_delta={self._max_delta:.3f}")

        else:
            raise ValueError(
                f"source must be 'proximity', 'proximity_single', 'bpsdf', or 'cbf'; "
                f"got '{self.source}'")
            
        # Hook shutdown to properly silence controllers
        rospy.on_shutdown(self.shutdown)

    # ============================ calibration ============================
    def _load_calibration(self, cal_file, pid, master):
        try:
            with open(cal_file, 'r') as f:
                cal = json.load(f)
            if pid in cal:
                entry = cal[pid]
                cal_master = entry.get("master_max", master)
                if cal_master > 0:
                    master = cal_master
                self._cal_low  = entry.get("master_low", 0.0) / max(1e-6, master)
                self._cal_high = entry.get("master_high", master) / max(1e-6, master)
                self._cal_high = max(self._cal_high, self._cal_low + 0.01)
                rospy.loginfo(
                    f"Calibration loaded for {pid}: "
                    f"master={master:.4f}  "
                    f"low={self._cal_low:.3f} high={self._cal_high:.3f} (normalized)")
            else:
                rospy.logwarn(f"No calibration for '{pid}' in {cal_file}; using defaults")
        except Exception as e:
            rospy.logerr(f"Could not load calibration file: {e}")
        return master

    def _apply_calibration(self, intensity_01):
        return self._cal_low + intensity_01 * (self._cal_high - self._cal_low)

    # ============================ bpsdf mode (NEW) ============================
    def _bpsdf_h_cb(self, msg):
        h = float(msg.data)
        if h >= self._h_max:
            self.engine.ampL_target = 0.0
            self.engine.ampR_target = 0.0
            return

        raw_intensity = min(1.0, max(0.0, 1.0 - h / self._h_max))
        intensity = self._apply_calibration(raw_intensity)

        left, right = self.engine.directional(self._direction_deg)
        self.engine.ampL_target = self.engine.master * intensity * left 
        self.engine.ampR_target = self.engine.master * intensity * right

    def _rear_beep_only_cb(self, msg):
        data = list(msg.data)
        nearest_behind = None
        for i in range(0, len(data) - 1, 2):
            dist, bearing = data[i], data[i + 1]
            if abs(self._angle_from_rear(bearing)) <= self.rear_halfwidth:
                if nearest_behind is None or dist < nearest_behind[0]:
                    nearest_behind = (dist, bearing)
        if nearest_behind is not None:
            self._update_rear_beep(nearest_behind[0], nearest_behind[1])
        else:
            self.engine.set_beep(0.0)

    # ============================ multi-obstacle ============================
    def _multi_obstacle_cb(self, msg):
        data = list(msg.data)
        if len(data) < 2:
            self.engine.set_multi_targets([])
            return

        obstacles = []
        nearest_behind = None
        for i in range(0, len(data) - 1, 2):
            dist, bearing = data[i], data[i + 1]
            obstacles.append((dist, bearing))
            if abs(self._angle_from_rear(bearing)) <= self.rear_halfwidth:
                if nearest_behind is None or dist < nearest_behind[0]:
                    nearest_behind = (dist, bearing)

        self.engine.set_multi_targets(obstacles)

        if nearest_behind is not None:
            self._update_rear_beep(nearest_behind[0], nearest_behind[1])
        else:
            self.engine.set_beep(0.0)

    # ============================ single-obstacle (legacy) ============================
    def _proximity_single_cb(self, msg):
        distance = msg.x
        direction_deg = msg.y
        self.engine.set_targets(distance, direction_deg)
        self._update_rear_beep(distance, direction_deg)

    # ============================ rear-warning beep ============================
    # def _cmd_vel_cb(self, msg):
    #     self._vx = float(msg.linear.x)
        
    def _joy_cb(self, msg):
        if len(msg.axes) > 1:
            self._vx = float(msg.axes[1])

    def _angle_from_rear(self, direction_deg):
        return ((direction_deg - self.rear_center + 180.0) % 360.0) - 180.0

    def _update_rear_beep(self, distance, direction_deg):
        force = self.engine.get_force(distance) 
        behind = abs(self._angle_from_rear(direction_deg)) <= self.rear_halfwidth
        reversing = self._vx < -self.reverse_thresh
        if behind and reversing and force > 0.0:
            self.engine.set_beep(self.beep_amp, rate= 2.0 + 10.0 * force)
        else:
            self.engine.set_beep(0.0)

    # ============================ cbf / legibility mode ============================
    def _cbf_delta_cb(self, msg):
        self._latest_delta = float(msg.data)
        self.engine.set_disagreement(
            self._latest_delta, 0.0,
            self._direction_deg, self._max_delta)

    def _direction_cb(self, msg):
        self._direction_deg = float(msg.data)

    # ============================ lifecycle ============================
    def start(self):
        self.engine.start()

    def shutdown(self):
        self.engine.stop()


def main():
    try:
        node = HapticNodeROS1()
        node.start()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass

if __name__ == "__main__":
    main()