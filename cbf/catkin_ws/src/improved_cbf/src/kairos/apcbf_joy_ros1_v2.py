#!/usr/bin/python3
# =================================================================================================
# apcbf_joy_ros1.py  —  ROS 1 (Noetic) JOY-DOMAIN CBF safety filter for the RB-Kairos.
#
# ROS 1 counterpart of apcbf_twist4.py. It SUBCLASSES the v16 SharedAutonomyController so it reuses
# the ENTIRE validated perception stack unchanged:
#     front + rear LaserScan  ->  transform to robot_base_link  ->  cluster  ->  self.closestPoints
# That closestPoints list is already 360-degree (front laser + rear laser both feed base_r/theta),
# which is exactly what a body-frame distance-barrier CBF needs to also protect the robot's back.
#
# It then REPLACES the baseline APF blend with a CBF QP, operating in the JOYSTICK-AXIS domain
# (per design decision: joy axes are treated directly as vdes; no m/s rescaling), and writes the
# safe velocity back into /robot/joy exactly the way v16.publish_vfinal_joy does (axes[1]=fwd=x,
# axes[0]=lat=y, gated by flip_sac).
#
# cbf_type selects the core filter:
#   'baseline'                       -> v16 APF blend (CBF DISABLED — for A/B comparison)
#   'apf'                            -> cbf_filter                      (APF-as-CBF, single closest)
#   'distance'                       -> cbf_filter_distance             (distance barrier, single)
#   'distance_multi'                 -> cbf_filter_multi                (ALL clusters, hard QP)
#   'distance_multi_slack'           -> cbf_filter_multi_slack          (shared QUADRATIC slack)
#   'distance_multi_slack_linear'    -> cbf_filter_multi_slack_linear   (shared LINEAR slack)
#   'distance_multi_slack_weighted'  -> cbf_filter_multi_slack_weighted (per-obstacle WEIGHTED slack)
#   'distance_multi_slack_elastic'   -> cbf_filter_multi_slack_elastic  (elastic-net slack)
#
# DEPENDENCIES: numpy, quadprog   (inside the container:  pip install quadprog --break-system-packages)
# =================================================================================================


"""python3 apcbf_joy_ros1_v2.py _cbf_type:=distance_multi_slack_weight"""
"""rosrun improved_cbf apcbf_joy_ros1_v2.py _cbf_type:=distance_multi_slack_weighted"""
import math
import rospy

from geometry_msgs.msg import Point
from std_msgs.msg import Float32, Float32MultiArray
from visualization_msgs.msg import Marker
from sensor_msgs.msg import Joy, LaserScan

# v16 baseline (must be importable — same package, or on PYTHONPATH)
from sharedAutonomyController_v16 import SharedAutonomyController

from apcbf_core_ros1 import (
    CBFParams,
    cbf_filter,
    cbf_filter_distance,
    cbf_filter_multi,
    cbf_filter_multi_slack,
    cbf_filter_multi_slack_linear,
    cbf_filter_multi_slack_weighted,
    cbf_filter_multi_slack_elastic,
    format_result,
)

VALID_TYPES = (
    'baseline',
    'apf',
    'distance',
    'distance_multi',
    'distance_multi_slack',
    'distance_multi_slack_linear',
    'distance_multi_slack_weighted',
    'distance_multi_slack_elastic',
)


class CBFJoyFilter(SharedAutonomyController):
    """
    Reuses v16 perception; overrides the blend so the output /robot/joy carries the CBF-safe
    velocity instead of the APF resultant. Everything perception-side (both laser transforms,
    clustering, closestPoints, obstacle markers, /obstacle_info) keeps running untouched.
    """

    def __init__(self):
        super().__init__()   # runs v16 __init__: node init, all pubs/subs, tf listener, params

        # ---- Which barrier / QP variant -----------------------------------------------------
        self.cbf_type = str(rospy.get_param('~cbf_type', 'distance_multi'))
        if self.cbf_type not in VALID_TYPES:
            raise ValueError("cbf_type must be one of %s; got '%s'" % (VALID_TYPES, self.cbf_type))

        # ---- CBF tuning (private params, ~name) ---------------------------------------------
        # Defaults mirror apcbf_twist4.py. Because we treat joy axes ([-1,1]) directly as vdes,
        # alpha / d_safe / rho_0 are tuned against that scale + against rho in METERS.
        self.params = CBFParams(
            delta=float(rospy.get_param('~delta', 0.45)),
            alpha=float(rospy.get_param('~alpha', 2.0)),
            k_rep=float(rospy.get_param('~k_rep', 0.375)),
            rho_0=float(rospy.get_param('~rho_0', 0.8)),
            rho_cap=float(rospy.get_param('~rho_cap', 0.65)),
            use_rho_cap=bool(rospy.get_param('~use_rho_cap', False)),
            d_safe=float(rospy.get_param('~d_safe', 0.7)),
            p_slack=float(rospy.get_param('~p_slack', 15.0)),
            p_slack_lin=float(rospy.get_param('~p_slack_lin', 0.75)),
            p_base=float(rospy.get_param('~p_base', 1.6)),
            eta_w=float(rospy.get_param('~eta_w', 1)),
            p_elastic_lin=float(rospy.get_param('~p_elastic_lin', 0.75)),
            p_elastic_quad=float(rospy.get_param('~p_elastic_quad', 4.0)),
        )

        # ---- Enable / deadman: v16 already fills self.deadman_switch from buttons[5] in its own
        #      joy_bs_callback. We just reuse that, so no extra Joy subscription is needed.
        #      (enable_button kept as a param for parity, but v16's callback owns the read.)
        self.enable_button = int(rospy.get_param('~enable_button', 5))

        # ---- CBF diagnostics publishers (new; do not collide with v16 topics) ---------------
        self.h_pub          = rospy.Publisher('/cbf/h', Float32, queue_size=10)
        self.cbf_marker_pub  = rospy.Publisher('/cbf/vfinal_marker', Marker, queue_size=10)

        # ---- Haptic publishers (ROS1 equivalent of apcbf_twist7._publish_haptic) -------------
        # Single-obstacle: geometry_msgs/Point  x = distance (m), y = bearing (deg, Kairos conv.)
        #   -> consumed by haptic_node_ros1.py with  _source:=proximity
        self.haptic_pub       = rospy.Publisher('/haptic/obstacle', Point, queue_size=1)
        self.haptic_dir_pub   = rospy.Publisher('/haptic/direction', Float32, queue_size=1)
        # Multi-obstacle: flat [d1, b1, d2, b2, ...] for independent L/R rendering.
        self.haptic_multi_pub = rospy.Publisher('/haptic/obstacles', Float32MultiArray, queue_size=1)
        # CBF disagreement magnitude |‖u_des‖ - ‖u_safe‖| for legibility haptics.
        self.haptic_delta_pub = rospy.Publisher('/haptic/cbf_delta', Float32, queue_size=1)

        # Radius within which obstacles are reported to the haptics (m). Defaults to rho_0 so the
        # haptic horizon matches the CBF influence radius; override independently if desired.
        self.haptic_range = float(rospy.get_param('~haptic_range', self.params.rho_0))
        # Distance published when there is no obstacle. haptic_node_ros1 treats <= sentinel_eps as
        # "no obstacle", but a LARGE value is safer: it maps to zero force via the force curve and
        # cannot be mistaken for an obstacle sitting on the robot.
        self.haptic_far = float(rospy.get_param('~haptic_far', 99.0))

        # Dispatch: cbf_type -> (filter fn, uses-full-list?)
        self._dispatch = {
            'apf':                            (cbf_filter,                      False),
            'distance':                       (cbf_filter_distance,             False),
            'distance_multi':                 (cbf_filter_multi,                True),
            'distance_multi_slack':           (cbf_filter_multi_slack,          True),
            'distance_multi_slack_linear':    (cbf_filter_multi_slack_linear,   True),
            'distance_multi_slack_weighted':  (cbf_filter_multi_slack_weighted, True),
            'distance_multi_slack_elastic':   (cbf_filter_multi_slack_elastic,  True),
        }

        # Snapshot of the obstacle list captured BEFORE gen_obstacle_info() can mutate
        # self.closestPoints (it appends a Point(0,0,0) when the list is empty — see v16).
        self._cbf_obstacles = []

        mode_note = ('BASELINE (v16 APF blend — CBF disabled)'
                     if self.cbf_type == 'baseline' else 'CBF filter')
        rospy.loginfo(
            "\n=====================================================\n"
            "  Shared autonomy MODE: %s\n"
            "  cbf_type = %s\n"
            "=====================================================\n"
            "  OUT   : /robot/joy (drop-in for v16)\n"
            "  haptic: /haptic/obstacle (Point: x=dist_m, y=bearing_deg)\n"
            "          /haptic/obstacles (Float32MultiArray: [d1,b1,d2,b2,...])\n"
            "          /haptic/direction, /haptic/cbf_delta\n"
            "  haptic_range=%.2f m  (bearing: 0=behind, 90=right, 180=front, 270=left)\n"
            "  %s",
            mode_note, self.cbf_type, self.haptic_range, self.params
        )

    # -------------------------------------------------------------------------------------------
    # Override 1: capture a CLEAN obstacle snapshot at the start of the perception-consuming phase.
    # publish_potentialFields() is the first method in the v16 main loop that reads closestPoints
    # AND runs before publish_repulsiveResultant()->gen_obstacle_info() (which can append origin).
    # We piggy-back on it: take the snapshot, then still run the baseline body for its RViz markers.
    # -------------------------------------------------------------------------------------------
    def publish_potentialFields(self):
        # Snapshot the 360-degree closest points as plain (x, y) BEFORE any mutation this cycle.
        self._cbf_obstacles = [(p.x, p.y) for p in self.closestPoints]
        # Keep the baseline purple repulsion arrows for visual comparison (harmless).
        super().publish_potentialFields()

    # -------------------------------------------------------------------------------------------
    # Override 2: replace the APF blend. Compute vfinal_signal from the CBF QP instead of
    # ref_signal + rep_resultant. We still write into self.vfinal_signal so the UNMODIFIED
    # v16.publish_vfinal_joy() (called later in the main loop) forwards it to /robot/joy.
    # -------------------------------------------------------------------------------------------
    def publish_finalVelocity_marker(self):
        # Haptics run unconditionally: the operator should feel the environment even when the
        # deadman is released, and haptic_node_ros1's watchdog needs a steady message stream.
        self._publish_haptics()

        # ---- BASELINE MODE: hand control back to the unmodified v16 APF blend ----------------
        # super() runs v16.publish_finalVelocity_marker verbatim: vfinal = (ref + rep_resultant)
        # halved when repulsion is active, gated by the deadman, and publishes v16's own green
        # /vfinal_marker. publish_vfinal_joy() then forwards it to /robot/joy exactly as before.
        # Haptics and /cbf/* diagnostics still publish, so A/B runs stay instrumented.
        if self.cbf_type == 'baseline':
            super(CBFJoyFilter, self).publish_finalVelocity_marker()
            self._publish_cbf_diag(result=None,
                                   vx=self.vfinal_signal.x, vy=self.vfinal_signal.y)
            self._publish_cbf_delta(self.ref_signal.x, self.ref_signal.y,
                                    self.vfinal_signal.x, self.vfinal_signal.y)
            return

        # Deadman released -> zero velocity (matches v16 semantics, and the chosen design decision).
        if self.deadman_switch != 1:
            self.vfinal_signal = Point(0, 0, 0)
            self._publish_cbf_diag(result=None, vx=0.0, vy=0.0)
            self._publish_cbf_delta(0.0, 0.0, 0.0, 0.0)   # no command -> no disagreement
            return

        # Desired velocity = raw human joystick, taken straight from ref_signal (joy-axis units).
        vdes_x = self.ref_signal.x      # forward  (from axes[1])
        vdes_y = self.ref_signal.y      # lateral  (from axes[0])

        fn, use_full = self._dispatch[self.cbf_type]
        if use_full:
            obstacles = list(self._cbf_obstacles)             # 360-degree list of (x,y)
        else:
            obstacles = self._closest_xy()                    # single nearest (x,y) or None

        result = fn(vdes_x, vdes_y, obstacles, self.params)

        # Safe velocity -> vfinal_signal, consumed by v16.publish_vfinal_joy (axes[1]=x, axes[0]=y).
        self.vfinal_signal = Point(float(result.vx), float(result.vy), 0)

        self._publish_cbf_diag(result=result, vx=result.vx, vy=result.vy)
        self._publish_cbf_delta(vdes_x, vdes_y, result.vx, result.vy)

    # -------------------------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------------------------
    def _closest_xy(self):
        """Single nearest obstacle (x, y) for the 'apf' / 'distance' single-point filters."""
        if not self._cbf_obstacles:
            return None
        return min(self._cbf_obstacles, key=lambda c: math.hypot(c[0], c[1]))

    # -------------------------------------------------------------------------------------------
    # Haptics
    # -------------------------------------------------------------------------------------------
    @staticmethod
    def _kairos_bearing(x, y):
        """Obstacle bearing in the KAIROS haptic convention used by haptic_node_ros1.py:

               0 deg = BEHIND,  90 = RIGHT,  180 = FRONT,  270 = LEFT

        Input is base_link cartesian (+x = front, +y = left).

        NOTE: this deliberately does NOT reuse v16.gen_obstacle_info's formula (line 488), which
        collapses FRONT and BEHIND onto the same value (both -> 0 deg). That ambiguity would make
        the rear-warning beep fire for obstacles in FRONT while reversing. The formula below is
        unambiguous over the full circle and matches the engine's panning
        (right = 0.5 + sin(b)/2) so a left-side obstacle drives the left grip.
        """
        return (180.0 + math.degrees(math.atan2(y, x))) % 360.0

    def _publish_haptics(self):
        """Emit single- and multi-obstacle haptic data once per perception cycle.

        Runs on EVERY cycle regardless of the deadman, so the operator keeps feeling the
        environment even when not commanding motion, and so haptic_node_ros1's 0.5 s watchdog
        is always fed (an unfed watchdog silences the actuators).
        """
        obstacles = self._cbf_obstacles          # clean snapshot, no origin sentinel

        if not obstacles:
            self.haptic_pub.publish(Point(self.haptic_far, 0.0, 0.0))
            self.haptic_dir_pub.publish(Float32(data=0.0))
            silent = Float32MultiArray()
            silent.data = [self.haptic_far, 0.0]
            self.haptic_multi_pub.publish(silent)
            return

        # ---- single nearest obstacle ----
        nx, ny = min(obstacles, key=lambda c: math.hypot(c[0], c[1]))
        dist_m = math.hypot(nx, ny)
        bearing = self._kairos_bearing(nx, ny)
        self.haptic_pub.publish(Point(float(dist_m), float(bearing), 0.0))
        self.haptic_dir_pub.publish(Float32(data=float(bearing)))

        # ---- all obstacles inside the haptic horizon: [d1, b1, d2, b2, ...] ----
        pairs = []
        for (ox, oy) in obstacles:
            d = math.hypot(ox, oy)
            if d < self.haptic_range:
                pairs.extend([float(d), float(self._kairos_bearing(ox, oy))])
        multi = Float32MultiArray()
        multi.data = pairs if pairs else [self.haptic_far, 0.0]
        self.haptic_multi_pub.publish(multi)

    def _publish_cbf_delta(self, vdes_x, vdes_y, vx, vy):
        """|‖u_des‖ - ‖u_safe‖| — how much the CBF overrode the human (legibility cue)."""
        delta = abs(math.hypot(vdes_x, vdes_y) - math.hypot(vx, vy))
        self.haptic_delta_pub.publish(Float32(data=float(delta)))

    def _publish_cbf_diag(self, result, vx, vy):
        # h value (min barrier). For 'apf'/'distance' with no obstacle, fall back like the ROS2 node.
        if result is not None and result.h is not None:
            h_val = float(result.h)
        else:
            h_val = 1.0 - self.params.delta
        self.h_pub.publish(Float32(data=h_val))

        # Green CBF arrow in robot_base_link (separate topic from v16's /vfinal_marker).
        m = Marker()
        m.header.frame_id = 'robot_base_link'
        m.header.stamp = rospy.Time.now()
        m.type = Marker.ARROW
        m.scale.x, m.scale.y, m.scale.z = 0.05, 0.1, 0.15
        m.color.g = 1.0
        m.color.a = 1.0
        m.pose.orientation.w = 1.0
        m.points.append(Point(0, 0, 0))
        m.points.append(Point(float(vx), float(vy), 0))
        m.lifetime = rospy.Duration(0.2)
        self.cbf_marker_pub.publish(m)

        if result is not None:
            rospy.loginfo(format_result(result))


# =================================================================================================
# Main — mirrors the v16 __main__ loop EXACTLY (same subscribers, same call order, same resets),
# so perception timing/behavior is identical. Only the object class differs.
# =================================================================================================
if __name__ == '__main__':
    try:
        sac = CBFJoyFilter()
        rospy.Subscriber('/robot/front_laser/scan_filtered', LaserScan, sac.frontScan_callback)
        rospy.Subscriber('/robot/rear_laser/scan_filtered',  LaserScan, sac.rearScan_callback)
        rospy.Subscriber('/joy_ps5', Joy, sac.joy_bs_callback)

        loopRate = rospy.Rate(sac.loop_frequency)
        while not rospy.is_shutdown():
            sac.publish_front_transformed_pointCloud()   # front laser -> base_r/theta (360 part 1)
            sac.publish_rear_transformed_pointCloud()    # rear  laser -> base_r/theta (360 part 2)
            sac.publish_obstacles()                      # cluster -> self.closestPoints
            sac.publish_centroids()
            sac.publish_roi1()
            sac.publish_roi2()
            sac.publish_potentialFields()                # OVERRIDDEN: snapshots obstacles + viz
            sac.publish_repulsiveResultant()             # baseline viz + gen_obstacle_info()/obstacle
            sac.publish_referenceSignal()                # blue arrow (human intent)
            sac.publish_finalVelocity_marker()           # OVERRIDDEN: CBF QP -> self.vfinal_signal
            sac.publish_vfinal_joy()                     # UNCHANGED: writes CBF vel to /robot/joy
            sac.published_distance()

            # Per-cycle resets — identical to v16 so state does not leak between scans.
            sac.base_r_values = []
            sac.base_theta_values = []
            sac.centroids = []
            sac.closestPoints = []
            sac.rep_points = []
            loopRate.sleep()
    except rospy.ROSInterruptException:
        rospy.logerr("*** CBF Joy filter interrupted ***")
        pass
