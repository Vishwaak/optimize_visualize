#!/usr/bin/env python3
"""
=================================================================================================
haptic_node6_ros1_added_LR.py  —  ROS 1 Wrapper for the Audio-Haptic Engine

DESCRIPTION:
    This ROS node connects the standalone HapticAudioEngine to the robot's real-time data.
    It listens to the safety barrier limits, LiDAR obstacles, and joystick commands, 
    and translates them into physical vibrations and warning beeps sent to the PS5 controller.

    Operating Modes:
      1. 'proximity'        : Vibrates based on raw multi-obstacle distances (point-distance).
      2. 'proximity_single' : Legacy mode for the single nearest obstacle.
      3. 'bpsdf'            : Shape-aware mode. Vibrates based on the mathematical barrier 
                              value 'h' and triggers alternating pulses in tight corridors.
      4. 'cbf'              : Legibility mode. Vibrates based on the disagreement ('delta') 
                              between the human's command and the safety filter's output.

INSTALLATION & SETUP:
    Ensure the python dependencies (numpy, sounddevice) are installed.
    Place this in your workspace: cd ~/catkin_ws
    Source it: source ~/catkin_ws/devel/setup.bash

EXECUTION EXAMPLE:
    Run the node in shape-aware (bpsdf) mode, and automatically load calibration for Participant P01:
        rosrun improved_cbf haptic_node6_ros1_added_LR.py _source:=bpsdf \
        _calibration_file:=haptic_calibration.json _participant_id:=P01
        
    OR
        cd ~/catkin_ws/src/improved_cbf/src/kairos
        run: python3 haptic_node6_ros1_added_LR.py _source:=bpsdf _calibration_file:=haptic_calibration.json _participant_id:=P01
        
    make sure to run first "python3 haptic_calibrate.py" to generate the calibration file for the participant before entering the participant ID inside the command above. if not the command above would run on it default mode
    
    
    TO here the sound of the audio when reversing, first run the "rosrun improved_cbf revSpeakerEnable.py" or "python3 revSpeakerEnable.py" before launching this python file
=================================================================================================
"""

import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# =====================================================================
# Hardware Routing Override
# =====================================================================
# This environment variable forces the Linux PulseAudio server to route 
# all generated sound directly to the PS5 DualSense controller's built-in 
# audio jack/haptic motors, bypassing the computer's default speakers.
# BLUETOOTH VERSION: the vibration is no longer sent to the USB sound card (PULSE_SINK removed on
# purpose, it would also redirect other sounds). haptic_core5_bt sends it over Bluetooth instead.

import rospy
from std_msgs.msg import Float32, Float32MultiArray
from geometry_msgs.msg import Point, Twist
from sensor_msgs.msg import Joy

# Import the standalone audio generation math
from haptic_core5_bt import HapticAudioEngine      # Bluetooth version of the same engine


class HapticNodeROS1:
    """
    ROS 1 node that manages subscriptions to the CBF and perception topics,
    processes the data based on the selected mode, and commands the audio engine.
    """
    def __init__(self):
        if not rospy.core.is_initialized():     # already initialised when run inside the combined node
            rospy.init_node("haptic_audio_node", anonymous=True)

        # =====================================================================
        # Core Parameters
        # =====================================================================
        # The data source mode (e.g., bpsdf, cbf, proximity)
        self.source = rospy.get_param("~source", "bpsdf")
        self.d_safe = float(rospy.get_param("~d_safe", 0.3))
        
        # ---- Rear-Warning Beep Tuning ----
        self.rear_center = float(rospy.get_param("~rear_center_deg", 0.0))
        self.rear_halfwidth = float(rospy.get_param("~rear_halfwidth_deg", 30.0))  # +/- 30 degrees behind the robot
        self.beep_amp = float(rospy.get_param("~beep_amp", 0.15))                  # Volume of the beep
        self.reverse_thresh = float(rospy.get_param("~reverse_thresh", 0.01))      # Joystick threshold to detect reversing
        self._vx = 0.0  # Current forward/reverse joystick command

        # ---- Engine Tuning Parameters ----
        min_d = float(rospy.get_param("~min_dst_m", 0.3))
        max_d = float(rospy.get_param("~max_dst_m", 0.7))
        master = float(rospy.get_param("~master", 0.25))                           # Base master volume (0.0 to 1.0)
        device = str(rospy.get_param("~device", "pulse"))
        force_func = int(rospy.get_param("~force_func", 2))
        alpha = float(rospy.get_param("~alpha", 0.5))

        # =====================================================================
        # Human Calibration Loading
        # =====================================================================
        # Every human has a different physical sensitivity to vibration. 
        # This loads the specific user's perception threshold (cal_low) and comfort limit (cal_high).
        self._cal_low = 0.0     
        self._cal_high = 1.0    
        cal_file = str(rospy.get_param("~calibration_file", ""))
        pid = str(rospy.get_param("~participant_id", ""))
        
        if cal_file and pid:
            master = self._load_calibration(cal_file, pid, master)

        # Boot up the background audio generation thread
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
            # --- Bluetooth settings ---
            bt_gain=float(rospy.get_param("~bt_haptic_gain", 0.5)),        # 0..1, lower = weaker
            bt_layout=str(rospy.get_param("~bt_haptic_layout", "stereo3k")),
            bt_swap_lr=bool(rospy.get_param("~bt_swap_lr", False)),
        )

        self._direction_deg = 0.0

        # Listen to the joystick to determine if the human is trying to drive backwards
        rospy.Subscriber("/joy_ps5", Joy, self._joy_cb, queue_size=1)

        # =====================================================================
        # Source Selection & Topic Routing
        # =====================================================================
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
            # Primary mode: Vibrates based on the shape-aware Control Barrier value 'h'
            self._h_max = float(rospy.get_param("~h_max", 0.15))
            rospy.Subscriber("/cbf/h", Float32, self._bpsdf_h_cb, queue_size=1)
            rospy.Subscriber("/haptic/direction", Float32, self._direction_cb, queue_size=1)
            
            # Subscribes to raw obstacles purely for triggering rear beeps and corridor modes
            self._bpsdf_corridor = False
            rospy.Subscriber("/haptic/obstacles", Float32MultiArray, self._bpsdf_obstacles_cb, queue_size=1)
            rospy.loginfo(
                f"Haptic source = BPSDF (barrier h → intensity)\n"
                f"  h_max={self._h_max:.3f}  (vibration starts when h drops below this)\n"
                f"  topics: /cbf/h, /haptic/direction, /haptic/obstacles (rear beep + corridor)")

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
            
        # Hook shutdown to properly silence controllers when Ctrl+C is pressed
        rospy.on_shutdown(self.shutdown)

    # =====================================================================
    # Calibration Handlers
    # =====================================================================
    def _load_calibration(self, cal_file, pid, master):
        """Opens the JSON file, searches for the Participant ID, and loads their specific limits."""
        try:
            with open(cal_file, 'r') as f:
                cal = json.load(f)
            if pid in cal:
                entry = cal[pid]
                cal_master = entry.get("master_max", master)
                if cal_master > 0:
                    master = cal_master
                
                # Normalize the limits against the master volume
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
        """Maps a raw 0.0-1.0 mathematical intensity into the participant's physical comfort window."""
        return self._cal_low + intensity_01 * (self._cal_high - self._cal_low)

    # =====================================================================
    # BP-SDF Mode (Shape-Aware Safety Barrier)
    # =====================================================================
    def _bpsdf_h_cb(self, msg):
        """Translates the mathematical safety margin 'h' into a physical vibration."""
        h = float(msg.data)
        
        # If the robot is further away than the maximum limit, stay completely silent
        if h >= self._h_max:
            self.engine.ampL_target = 0.0
            self.engine.ampR_target = 0.0
            self.engine._corridor_active = False
            return

        # Scale intensity: as 'h' drops to 0, intensity ramps to 1.0
        raw_intensity = min(1.0, max(0.0, 1.0 - h / self._h_max))
        intensity = self._apply_calibration(raw_intensity)

        # If obstacles are on both sides, trigger the alternating corridor pulse
        if getattr(self, '_bpsdf_corridor', False):
            self.engine._corridor_active = True
            self.engine._corridor_base_L = self.engine.master * intensity
            self.engine._corridor_base_R = self.engine.master * intensity
        
        # Otherwise, use normal directional panning (e.g. wall on left = left motor buzzes)
        else:
            self.engine._corridor_active = False
            left, right = self.engine.directional(self._direction_deg)
            self.engine.ampL_target = self.engine.master * intensity * left 
            self.engine.ampR_target = self.engine.master * intensity * right

    def _bpsdf_obstacles_cb(self, msg):
        """Listens to raw LiDAR arrays purely to detect corridors and obstacles behind the robot."""
        data = list(msg.data)
        has_left = False
        has_right = False
        nearest_behind = None
        
        for i in range(0, len(data) - 1, 2):
            dist, bearing = data[i], data[i + 1]
            
            # --- 1. Corridor Detection Math ---
            # Convert Kairos compass (180=Front, 270=Left, 90=Right) 
            # to relative compass (0=Front, Positive=Left, Negative=Right)
            rel_bearing = ((bearing - 180.0 + 180.0) % 360.0) - 180.0
            
            # # Detect obstacles outside a narrow 15-degree front cone
            # if rel_bearing > 15.0:       # Positive is Left
            #     has_left = True
            # elif rel_bearing < -15.0:    # Negative is Right
            #     has_right = True
            
            # Detect obstacles strictly on the SIDES (ignoring the front and rear faces)
            # Left side: between 30 and 150 degrees
            # Right side: between -150 and -30 degrees
            if 30.0 < rel_bearing < 150.0:
                has_left = True
            elif -150.0 < rel_bearing < -30.0:
                has_right = True

            # --- 2. Rear Warning Beep Math ---
            if abs(self._angle_from_rear(bearing)) <= self.rear_halfwidth:
                if nearest_behind is None or dist < nearest_behind[0]:
                    nearest_behind = (dist, bearing)
        
        # Activate the corridor flag if walls are found on both the left and the right
        self._bpsdf_corridor = (has_left and has_right)
        
        if nearest_behind is not None:
            self._update_rear_beep(nearest_behind[0], nearest_behind[1])
        else:
            self.engine.set_beep(0.0)

    # =====================================================================
    # Multi-Obstacle Mode (Legacy)
    # =====================================================================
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

    # =====================================================================
    # Single-Obstacle Mode (Legacy)
    # =====================================================================
    def _proximity_single_cb(self, msg):
        distance = msg.x
        direction_deg = msg.y
        self.engine.set_targets(distance, direction_deg)
        self._update_rear_beep(distance, direction_deg)

    # =====================================================================
    # Rear-Warning Beep Logic
    # =====================================================================
    def _joy_cb(self, msg):
        """Monitors the joystick Y-axis to check if the human is commanding a reverse."""
        if len(msg.axes) > 1:
            self._vx = float(msg.axes[1])

    def _angle_from_rear(self, direction_deg):
        return ((direction_deg - self.rear_center + 180.0) % 360.0) - 180.0

    def _update_rear_beep(self, distance, direction_deg):
        """
        Triggers an audio beep similar to a truck reversing. 
        Only activates if the human is pulling the stick backward AND an obstacle is physically behind the robot.
        """
        force = self.engine.get_force(distance) 
        behind = abs(self._angle_from_rear(direction_deg)) <= self.rear_halfwidth
        reversing = self._vx < -self.reverse_thresh
        
        if behind and reversing and force > 0.0:
            # The beep rate (pulses per second) increases as the robot gets closer to the wall
            self.engine.set_beep(self.beep_amp, rate= 2.0 + 10.0 * force)
        else:
            self.engine.set_beep(0.0)

    # =====================================================================
    # CBF Disagreement (Legibility) Mode
    # =====================================================================
    def _cbf_delta_cb(self, msg):
        """Vibrates purely based on the difference between the human's command and the safe command."""
        self._latest_delta = float(msg.data)
        self.engine.set_disagreement(
            self._latest_delta, 0.0,
            self._direction_deg, self._max_delta)

    def _direction_cb(self, msg):
        self._direction_deg = float(msg.data)

    # =====================================================================
    # Lifecycle Management
    # =====================================================================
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