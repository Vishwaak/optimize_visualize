#!/usr/bin/env python3
"""
odom_lidar_mapper.py — 'explored space' map from odometry + both LiDARs (no SLAM, ROS 1).

Accumulates front and rear scans into a log-odds occupancy grid in the odom frame.
Newer observations overwrite older ones (clamped log-odds), so the map stays
self-consistent near the robot even when odometry slowly drifts.

  rosrun your_package odom_lidar_mapper.py
  rosrun your_package accessible_map_view.py _map_topic:=/odom_map
  Reset at the start of each trial:  rostopic pub -1 /odom_map/reset std_msgs/Empty "{}"
"""
import threading

import cv2
import numpy as np
import rospy
import tf
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty

# Log-odds per observation. Lower |L_MIN| / L_MAX = forgets faster (hides drift and moved objects sooner).
L_FREE, L_OCC, L_MIN, L_MAX = -0.4, 0.85, -2.0, 3.5


class OdomLidarMapper:
    def __init__(self):
        rospy.init_node('odom_lidar_mapper')
        gp = rospy.get_param
        self.odom_frame = gp('~odom_frame', 'robot_odom')
        self.res = float(gp('~resolution', 0.05))
        size_m = float(gp('~size_m', 40.0))                 # grid is size_m x size_m, centred on odom start
        self.max_range = float(gp('~max_range', 6.0))
        self.n = int(round(size_m / self.res))
        self.origin = -size_m / 2.0

        self.lock = threading.Lock()
        self.L = np.zeros((self.n, self.n), np.float32)
        self.seen = np.zeros((self.n, self.n), bool)
        self.tf = tf.TransformListener()

        self.pub = rospy.Publisher('/odom_map', OccupancyGrid, queue_size=1, latch=True)
        for topic in (gp('~front_scan_topic', '/robot/front_laser/scan_filtered'),
                      gp('~rear_scan_topic', '/robot/rear_laser/scan_filtered')):
            rospy.Subscriber(topic, LaserScan, self._scan_cb, queue_size=2)
        rospy.Subscriber('/odom_map/reset', Empty, self._reset_cb)
        rospy.Timer(rospy.Duration(1.0 / float(gp('~publish_rate', 2.0))), self._publish)
        rospy.loginfo(f'Odom mapper: {size_m:g} m grid at {self.res:g} m in {self.odom_frame}')

    def _sensor_pose(self, scan):
        """Pose of the scanner in odom at scan time (falls back to latest)."""
        for stamp in (scan.header.stamp, rospy.Time(0)):
            try:
                self.tf.waitForTransform(self.odom_frame, scan.header.frame_id, stamp, rospy.Duration(0.05))
                t, q = self.tf.lookupTransform(self.odom_frame, scan.header.frame_id, stamp)
                return t[0], t[1], tf.transformations.euler_from_quaternion(q)[2]
            except tf.Exception:
                continue
        return None

    def _scan_cb(self, scan):
        pose = self._sensor_pose(scan)
        if pose is None:
            return
        sx, sy, yaw = pose
        r = np.asarray(scan.ranges, np.float32)
        a = scan.angle_min + np.arange(len(r), dtype=np.float32) * scan.angle_increment
        ok = np.isfinite(r) & (r > scan.range_min) & (r < min(scan.range_max, self.max_range))
        if not ok.any():
            return
        r, a = r[ok], a[ok] + yaw

        cell = lambda v: np.floor((v - self.origin) / self.res).astype(np.int32)
        ix, iy = cell(sx + r * np.cos(a)), cell(sy + r * np.sin(a))
        ox, oy = int(cell(np.float32(sx))), int(cell(np.float32(sy)))

        # Work only in the window the scan touches
        x0, x1 = max(0, min(ix.min(), ox)), min(self.n, max(ix.max(), ox) + 1)
        y0, y1 = max(0, min(iy.min(), oy)), min(self.n, max(iy.max(), oy) + 1)
        if x0 >= x1 or y0 >= y1:
            return

        # Free space: one line per beam from the sensor to the hit
        starts = np.stack([np.full_like(ix, ox), np.full_like(iy, oy)], 1)
        segs = (np.stack([starts, np.stack([ix, iy], 1)], 1) - [x0, y0]).astype(np.int32)
        free = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.polylines(free, segs, False, 1, 1)

        # Occupied: the hit cells themselves
        hit = np.zeros_like(free)
        inside = (ix >= x0) & (ix < x1) & (iy >= y0) & (iy < y1)
        hit[iy[inside] - y0, ix[inside] - x0] = 1
        h = hit.astype(bool)
        f = free.astype(bool) & ~h

        with self.lock:
            Lw, Sw = self.L[y0:y1, x0:x1], self.seen[y0:y1, x0:x1]
            Lw[f] += L_FREE
            Lw[h] += L_OCC
            np.clip(Lw, L_MIN, L_MAX, out=Lw)
            Sw |= f | h

    def _reset_cb(self, _msg):
        with self.lock:
            self.L[:] = 0.0
            self.seen[:] = False
        rospy.loginfo('Map cleared')

    def _publish(self, _event):
        with self.lock:
            prob = (100.0 / (1.0 + np.exp(-self.L))).astype(np.int8)
            prob[~self.seen] = -1
        msg = OccupancyGrid()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = self.odom_frame
        msg.info.resolution = self.res
        msg.info.width = msg.info.height = self.n
        msg.info.origin.position.x = msg.info.origin.position.y = self.origin
        msg.info.origin.orientation.w = 1.0
        msg.data = prob.ravel().tolist()
        self.pub.publish(msg)


if __name__ == '__main__':
    try:
        OdomLidarMapper()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
