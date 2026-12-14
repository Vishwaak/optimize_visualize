#!/usr/bin/env python3
# =================================================================================================
# haptic_node_ros1.py  —  ROS1 (rospy) shell around haptic_core for the RB-KAIROS.
#
# Mirrors haptic_node2.py (ROS2/Hiwonder shell): same engine, same force curves, same L/R panning,
# same rear-reverse beep. Only the ROS glue + Kairos conventions differ. Contains NO audio logic.
#
# KAIROS /obstacle_info CONVENTIONS (from v16 gen_obstacle_info, verified numerically):
#   distance.data  : meters
#   direction.data : degrees with  0 = BEHIND, 90 = RIGHT, 180 = FRONT, 270 = LEFT
#                    -> rear_center_deg defaults to 0 here (NOT 180).
#                    -> engine panning (right = 0.5 + sin(D)/2) is already correct for this frame.
#   EMPTY-LIST SENTINEL: when no obstacles exist, v16 appends Point(0,0,0) and publishes
#   distance = 0.0. A guard below treats distance <= sentinel_eps as "no obstacle" — without it
#   the grips would vibrate at FULL FORCE in an empty room.
#
# INPUT SIGNAL (~source param):
#   source = 'obstacle_info' -> kairos_laser/obstacle on /obstacle_info          (default)
#   source = 'proximity'     -> geometry_msgs/Point on /haptic/obstacle (x=dist_m, y=dir_deg)
#   source = 'cbf'           -> std_msgs/Float32 on /cbf/h for INTENSITY (legibility mode);
#                               direction still taken from /obstacle_info so panning + rear
#                               gating keep working.
#
# Run:  rosrun kairos_laser haptic_node_ros1.py _source:=obstacle_info _force_func:=2
# =================================================================================================

"""rosrun improved_cbf haptic_node_ros1_LR.py"""
import os

# DualSense USB audio sink (PulseAudio). Verify the exact name with:  pactl list short sinks
# Inside the kairos-noetic container this requires the host Pulse socket to be mounted.

os.environ.setdefault(
    "PULSE_SINK",
    "alsa_output.usb-Sony_Interactive_Entertainment_Wireless_Controller-00.analog-surround-40",
)

import rospy
from std_msgs.msg import Float32
from geometry_msgs.msg import Point, Twist

from haptic_core_LR1 import HapticAudioEngine

try:
    from kairos_laser.msg import obstacle
    HAVE_KAIROS_MSG = True
except Exception:
    HAVE_KAIROS_MSG = False


class HapticNodeROS1:
    def __init__(self):
        rospy.init_node("haptic_audio_node", anonymous=True)

        # ---- parameters (rospy private params, ~name) ----
        self.source = rospy.get_param("~source", "obstacle_info")
        device = rospy.get_param("~device", "pulse")
        self.d_safe = float(rospy.get_param("~d_safe", 0.2))     # match apcbf_joy.launch
        max_d = float(rospy.get_param("~max_dst_m", 0.9))        # m: cue begins
        min_d = float(rospy.get_param("~min_dst_m", 0.35))       # m: cue saturates
        force_func = int(rospy.get_param("~force_func", 2))
        alpha = float(rospy.get_param("~alpha", 1.0))
        self.sentinel_eps = float(rospy.get_param("~sentinel_eps", 0.05))  # m; see header
        # +/- deg around each cardinal (0=behind,90=right,180=front,270=left) that counts
        # as that sector; front/back -> continuous vibration, left/right -> pulsed.
        sector_halfwidth_deg = float(rospy.get_param("~sector_halfwidth_deg", 45.0))
        # ---- rear-warning beep (speaker) ----
        cmd_vel_topic = rospy.get_param("~cmd_vel_topic",
                                        "/robot/robotnik_base_control/cmd_vel")
        self.rear_center = float(rospy.get_param("~rear_center_deg", 0.0))   # Kairos: 0 = behind
        self.rear_halfwidth = float(rospy.get_param("~rear_halfwidth_deg", 60.0))
        self.beep_amp = float(rospy.get_param("~beep_amp", 0.2))
        self.reverse_thresh = float(rospy.get_param("~reverse_thresh", 0.01))
        self._vx = 0.0
        self._direction_deg = 0.0
        self._last_msg_time = rospy.Time(0)

        self.engine = HapticAudioEngine(
            device=device,
            haptic_channels=(2, 3),
            freq=60.0,
            master=0.25,
            min_dst=min_d,
            max_dst=max_d,
            force_func=force_func,
            alpha=alpha,
            smooth=0.0008,
            sector_halfwidth_deg=sector_halfwidth_deg,
        )

        # velocity command feed for the reverse gate (all modes)
        rospy.Subscriber(cmd_vel_topic, Twist, self._cmd_vel_cb, queue_size=1)

        if self.source == "obstacle_info":
            self._require_kairos_msg()
            rospy.Subscriber("/obstacle_info", obstacle, self._obstacle_info_cb, queue_size=1)
            rospy.loginfo("Haptic source = OBSTACLE_INFO (/obstacle_info)")
        elif self.source == "proximity":
            rospy.Subscriber("/haptic/obstacle", Point, self._proximity_cb, queue_size=1)
            rospy.loginfo("Haptic source = PROXIMITY (/haptic/obstacle: x=dist_m, y=dir_deg)")
        elif self.source == "cbf":
            self._require_kairos_msg()
            rospy.Subscriber("/cbf/h", Float32, self._cbf_cb, queue_size=1)
            rospy.Subscriber("/obstacle_info", obstacle, self._direction_only_cb, queue_size=1)
            rospy.loginfo("Haptic source = CBF legibility (/cbf/h -> intensity; "
                          "/obstacle_info -> direction)")
        else:
            raise ValueError("source must be 'obstacle_info', 'proximity' or 'cbf'; got '%s'"
                             % self.source)

        # watchdog: if the source topic goes quiet (node died, bag ended), fade everything out
        rospy.Timer(rospy.Duration(0.2), self._watchdog)

    def _require_kairos_msg(self):
        if not HAVE_KAIROS_MSG:
            raise RuntimeError("kairos_laser/obstacle not importable; source the workspace "
                               "or use _source:=proximity")

    # ---- kairos native message ----
    def _obstacle_info_cb(self, msg):
        self._last_msg_time = rospy.Time.now()
        distance = float(msg.distance.data)          # meters
        direction_deg = float(msg.direction.data)    # 0=behind, 90=right, 180=front, 270=left
        if distance <= self.sentinel_eps:            # v16 empty-list sentinel -> no obstacle
            self.engine.silence()
            return
        self.engine.set_targets(distance, direction_deg)
        self._update_rear_beep(distance, direction_deg)

    # ---- generic Point: x = distance (m), y = direction (deg, Kairos convention) ----
    def _proximity_cb(self, msg):
        self._last_msg_time = rospy.Time.now()
        distance = float(msg.x)
        direction_deg = float(msg.y)
        if distance <= self.sentinel_eps:
            self.engine.silence()
            return
        self.engine.set_targets(distance, direction_deg)
        self._update_rear_beep(distance, direction_deg)

    # ---- cbf/legibility mode: /cbf/h -> intensity, /obstacle_info -> direction ----
    def _cbf_cb(self, msg):
        self._last_msg_time = rospy.Time.now()
        rho_m = float(msg.data) + self.d_safe        # h = rho - d_safe  =>  rho = h + d_safe
        self.engine.set_targets(rho_m, self._direction_deg)
        self._update_rear_beep(rho_m, self._direction_deg)

    def _direction_only_cb(self, msg):
        if float(msg.distance.data) > self.sentinel_eps:
            self._direction_deg = float(msg.direction.data)

    # ---- rear-warning beep: obstacle behind AND commanding reverse ----
    def _cmd_vel_cb(self, msg):
        self._vx = float(msg.linear.x)

    def _angle_from_rear(self, direction_deg):
        """Smallest signed angle between the obstacle bearing and 'directly behind' (wrap-safe)."""
        return ((direction_deg - self.rear_center + 180.0) % 360.0) - 180.0

    def _update_rear_beep(self, distance, direction_deg):
        force = self.engine.get_force(distance)
        behind = abs(self._angle_from_rear(direction_deg)) <= self.rear_halfwidth
        reversing = self._vx < -self.reverse_thresh
        if behind and reversing and force > 0.0:
            self.engine.set_beep(self.beep_amp, rate=2.0 + 10.0 * force)
        else:
            self.engine.set_beep(0.0)

    # ---- watchdog ----
    def _watchdog(self, _event):
        if (rospy.Time.now() - self._last_msg_time).to_sec() > 0.5:
            self.engine.silence()

    def run(self):
         rospy.loginfo("Starting DualSense audio stream")
         self.engine.start()
         rospy.loginfo("Audio stream started")
         rospy.on_shutdown(self.engine.stop)
         rospy.spin()


if __name__ == "__main__":
    try:
        HapticNodeROS1().run()
    except rospy.ROSInterruptException:
        pass