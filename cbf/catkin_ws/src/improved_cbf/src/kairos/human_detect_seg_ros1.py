#!/usr/bin/env python3
"""
human_detect_seg_ros1.py — ROS1 (Noetic) vision node for the RB-Kairos.

Fuses the front RGBD camera (SegFormer semantic segmentation) with BOTH the
front and rear 2D LiDARs to estimate distance-to-nearest-person, and publishes
two things:

  /vision/human_detection   (improved_cbf/HumanDetection) — FAST PATH. Published
                             immediately after distance/bearing are computed,
                             before any image drawing happens. This is what
                             cbf_joy10_ros1_1.py should subscribe to.

  /vision/segmented_image   (sensor_msgs/Image) — full segmentation overlay,
  /vision/safety_image      (sensor_msgs/Image) — LiDAR-dot debug view,
                             both throttled (~debug_image_stride) since they're
                             only for visual debugging, not the safety loop.

Meant to run on the GPU box at the edge (per your setup: robot <-> PC over 5G
WiFi). Before running, make sure ROS_MASTER_URI / ROS_IP are set correctly on
both machines so this node can see the robot's scan/camera topics and the
robot-side cbf_joy10 node can see /vision/human_detection.

INSTALLATION:
    Place under: <catkin_ws>/src/improved_cbf/src/kairos/human_detect_seg_ros1.py
    Add msg/HumanDetection.msg to the improved_cbf package (see accompanying
    file) and register it in CMakeLists.txt / package.xml (see setup notes).
    chmod +x this file, then catkin build (or catkin_make).

RUN:
    rosrun improved_cbf human_detect_seg_ros1.py
"""
import threading
import time
from collections import deque

import numpy as np
import cv2
import torch
import rospy
import tf
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, LaserScan, CameraInfo

from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

from improved_cbf.msg import HumanDetection

# ---- ADE20K class indices (SegFormer-B0, ADE20K-512 checkpoint) ----
ADE20K_CLASSES = {
    'wall':     0,
    'floor':    3,
    'ground':   13,
    'person':   12,
    'trashcan': 138,
}
CLASS_COLORS = {
    'wall':     (180, 120, 60),
    'floor':    (60, 180, 60),
    'ground':   (60, 180, 60),
    'person':   (0, 0, 255),
    'trashcan': (0, 255, 255),
}


class HumanDetectorNode:
    def __init__(self):
        rospy.init_node('kairos_human_detector_node', anonymous=False)

        # ---- Input topics (override via rosparam/launch if yours differ) ----
        self.rgb_topic        = rospy.get_param('~rgb_topic', '/robot/front_rgbd_camera/rgb/image_raw')
        self.rgb_info_topic   = rospy.get_param('~rgb_info_topic', '/robot/front_rgbd_camera/rgb/camera_info')
        self.depth_topic      = rospy.get_param('~depth_topic', '/robot/front_rgbd_camera/depth_registered/image_raw')
        self.depth_info_topic = rospy.get_param('~depth_info_topic', '/robot/front_rgbd_camera/depth_registered/camera_info')
        self.front_scan_topic = rospy.get_param('~front_scan_topic', '/robot/front_laser/scan_filtered')
        self.rear_scan_topic  = rospy.get_param('~rear_scan_topic', '/robot/rear_laser/scan_filtered')

        # ---- Frames (confirmed via tf_echo against the robot's URDF) ----
        self.camera_frame      = rospy.get_param('~camera_optical_frame', 'robot_front_rgbd_camera_rgb_optical_frame')
        self.front_laser_frame = rospy.get_param('~front_laser_frame', 'robot_front_laser_link')
        self.rear_laser_frame  = rospy.get_param('~rear_laser_frame', 'robot_rear_laser_link')

        # ---- Output topics ----
        self.human_topic        = rospy.get_param('~human_detection_topic', '/vision/human_detection')
        self.seg_image_topic    = rospy.get_param('~segmented_image_topic', '/vision/segmented_image')
        self.safety_image_topic = rospy.get_param('~safety_image_topic', '/vision/safety_image')

        # ---- Debug image controls ----
        self.publish_debug_image = bool(rospy.get_param('~publish_debug_image', True))
        self.debug_image_stride  = max(1, int(rospy.get_param('~debug_image_stride', 2)))  # publish every Nth processed frame

        self.bridge = CvBridge()

        rospy.loginfo('Loading SegFormer model...')
        model_name = 'nvidia/segformer-b0-finetuned-ade-512-512'
        self.processor = SegformerImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = self.model.to(self.device)
        self.model.eval()
        rospy.loginfo('SegFormer loaded on %s', self.device)
        if self.device == 'cpu':
            rospy.logwarn('Running on CPU -- if this is supposed to be the GPU box, check CUDA visibility before trusting the fps numbers.')

        # ---- State ----
        self._lock = threading.Lock()
        self.latest_rgb        = None
        self.latest_depth      = None
        self.latest_front_scan = None
        self.latest_rear_scan  = None
        self.rgb_K   = None
        self.depth_K = None
        self._new_frame   = threading.Event()
        self._frame_count = 0
        self._person_mask_history = deque(maxlen=3)

        self.tf_listener = tf.TransformListener()

        # ---- Publishers ----
        self.human_pub = rospy.Publisher(self.human_topic, HumanDetection, queue_size=1)
        self.seg_pub    = rospy.Publisher(self.seg_image_topic, Image, queue_size=1) if self.publish_debug_image else None
        self.safety_pub = rospy.Publisher(self.safety_image_topic, Image, queue_size=1) if self.publish_debug_image else None

        # ---- Subscribers ----
        rospy.Subscriber(self.rgb_topic, Image, self._rgb_cb, queue_size=1)
        rospy.Subscriber(self.depth_topic, Image, self._depth_cb, queue_size=1)
        rospy.Subscriber(self.rgb_info_topic, CameraInfo, self._rgb_info_cb, queue_size=1)
        rospy.Subscriber(self.depth_info_topic, CameraInfo, self._depth_info_cb, queue_size=1)
        rospy.Subscriber(self.front_scan_topic, LaserScan, self._front_scan_cb, queue_size=1)
        rospy.Subscriber(self.rear_scan_topic, LaserScan, self._rear_scan_cb, queue_size=1)

        # ---- Worker thread: keeps heavy inference off rospy's subscriber callback threads ----
        self._running = True
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

        rospy.loginfo(
            'Kairos human detector initialized.\n'
            '  RGB IN       : %s\n'
            '  DEPTH IN     : %s\n'
            '  FRONT SCAN   : %s\n'
            '  REAR SCAN    : %s\n'
            '  HUMAN OUT    : %s  (fast path)\n'
            '  DEBUG IMAGES : %s (stride=%d)',
            self.rgb_topic, self.depth_topic, self.front_scan_topic, self.rear_scan_topic,
            self.human_topic, 'on' if self.publish_debug_image else 'off', self.debug_image_stride
        )

    # ================= Callbacks (cheap — just store latest msg) =================
    def _rgb_cb(self, msg):
        with self._lock:
            self.latest_rgb = msg
        self._new_frame.set()

    def _depth_cb(self, msg):
        with self._lock:
            self.latest_depth = msg

    def _rgb_info_cb(self, msg):
        with self._lock:
            self.rgb_K = np.array(msg.K).reshape(3, 3)

    def _depth_info_cb(self, msg):
        with self._lock:
            self.depth_K = np.array(msg.K).reshape(3, 3)

    def _front_scan_cb(self, msg):
        with self._lock:
            self.latest_front_scan = msg

    def _rear_scan_cb(self, msg):
        with self._lock:
            self.latest_rear_scan = msg

    # ================= Worker loop =================
    def _worker_loop(self):
        while self._running and not rospy.is_shutdown():
            if not self._new_frame.wait(timeout=1.0):
                continue
            self._new_frame.clear()
            try:
                self._process_frame()
            except Exception as e:
                rospy.logerr_throttle(2.0, 'Frame processing failed: %s', e)

    # ================= Geometry: project one LiDAR scan into the image =================
    def _project_scan_to_image(self, scan_msg, scan_frame, img_shape, K_mat):
        try:
            self.tf_listener.waitForTransform(
                self.camera_frame, scan_frame, rospy.Time(0), rospy.Duration(0.05))
            (trans, rot) = self.tf_listener.lookupTransform(self.camera_frame, scan_frame, rospy.Time(0))
        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            return np.empty((0, 2), dtype=int), np.empty(0, dtype=np.float32)

        angles = scan_msg.angle_min + np.arange(len(scan_msg.ranges)) * scan_msg.angle_increment
        ranges = np.array(scan_msg.ranges, dtype=np.float32)
        valid = np.isfinite(ranges) & (ranges > scan_msg.range_min) & (ranges < scan_msg.range_max)
        angles, ranges = angles[valid], ranges[valid]
        if len(ranges) == 0:
            return np.empty((0, 2), dtype=int), np.empty(0, dtype=np.float32)

        x = ranges * np.cos(angles)
        y = ranges * np.sin(angles)
        z = np.zeros_like(x)
        pts = np.stack([x, y, z, np.ones_like(x)], axis=1)

        Rq = tf.transformations.quaternion_matrix(rot)
        Tr = np.eye(4)
        Tr[:3, 3] = trans
        Tx = np.dot(Tr, Rq)
        pts_cam = (Tx @ pts.T).T[:, :3]

        front = pts_cam[:, 2] > 0
        pts_cam, dists = pts_cam[front], ranges[front]
        if len(pts_cam) == 0:
            return np.empty((0, 2), dtype=int), np.empty(0, dtype=np.float32)

        proj = (K_mat @ pts_cam.T).T
        uv = proj[:, :2] / proj[:, 2:3]
        h, w = img_shape[:2]
        in_b = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return uv[in_b].astype(int), dists[in_b]

    def _project_all_scans(self, front_scan, rear_scan, img_shape, K_mat):
        """Fuses front + rear scans into one set of image-plane hits."""
        pix_list, dist_list = [], []
        if front_scan is not None:
            p, d = self._project_scan_to_image(front_scan, self.front_laser_frame, img_shape, K_mat)
            pix_list.append(p); dist_list.append(d)
        if rear_scan is not None:
            p, d = self._project_scan_to_image(rear_scan, self.rear_laser_frame, img_shape, K_mat)
            pix_list.append(p); dist_list.append(d)
        if not pix_list:
            return np.empty((0, 2), dtype=int), np.empty(0, dtype=np.float32)
        return np.vstack(pix_list), np.concatenate(dist_list)

    # ================= Depth helpers =================
    def _decode_depth(self, depth_msg):
        """depth_registered can be 32FC1 meters or 16UC1 mm depending on the driver -- handle both."""
        raw = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        arr = np.array(raw)
        if arr.dtype == np.uint16:
            depth_m = arr.astype(np.float32) / 1000.0
            depth_m[arr == 0] = np.nan
        else:
            depth_m = arr.astype(np.float32)
            depth_m[depth_m <= 0] = np.nan
        return depth_m

    @staticmethod
    def _get_person_depth(depth_f32, person_mask_rgb_res, depth_hw):
        dh, dw = depth_hw
        person_mask_d = cv2.resize(person_mask_rgb_res, (dw, dh), interpolation=cv2.INTER_NEAREST).astype(bool)
        depths = depth_f32[person_mask_d]
        valid = depths[np.isfinite(depths) & (depths > 0)]
        if len(valid) == 0:
            return None
        return float(np.percentile(valid, 5))  # robust to noise spikes

    def _get_stable_person_mask(self, current_mask):
        self._person_mask_history.append(current_mask.astype(np.float32))
        if len(self._person_mask_history) < 2:
            return current_mask
        stacked = np.stack(list(self._person_mask_history), axis=0)
        stable = (stacked.mean(axis=0) >= 0.5).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        stable = cv2.morphologyEx(stable, cv2.MORPH_CLOSE, kernel)
        stable = cv2.morphologyEx(stable, cv2.MORPH_OPEN, kernel)
        return stable

    @staticmethod
    def _kairos_bearing(x, y):
        """0=BEHIND, 90=RIGHT, 180=FRONT, 270=LEFT -- matches cbf_joy10_ros1_1.py's convention."""
        return (180.0 + np.degrees(np.arctan2(y, x))) % 360.0

    # ================= Main per-frame processing =================
    def _process_frame(self):
        with self._lock:
            if self.latest_rgb is None or self.rgb_K is None:
                return
            rgb_msg    = self.latest_rgb
            depth_msg  = self.latest_depth
            front_scan = self.latest_front_scan
            rear_scan  = self.latest_rear_scan
            K_rgb      = self.rgb_K.copy()

        self._frame_count += 1
        t0 = time.time()

        rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
        h, w = rgb_image.shape[:2]

        depth_f32, dh, dw = None, 0, 0
        if depth_msg is not None:
            depth_f32 = self._decode_depth(depth_msg)
            dh, dw = depth_f32.shape[:2]

        # ---- SegFormer inference ----
        rgb_pil = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb_pil, return_tensors='pt').to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        seg_map = torch.nn.functional.interpolate(
            outputs.logits, size=(h, w), mode='bilinear', align_corners=False
        ).argmax(dim=1).squeeze().cpu().numpy()

        masks = {name: (seg_map == idx).astype(np.uint8) for name, idx in ADE20K_CLASSES.items()}
        masks['ground'] = np.clip(masks['floor'] + masks['ground'], 0, 1)
        masks['person'] = self._get_stable_person_mask(masks['person'])

        # ---- Distance from depth map ----
        depth_distance = None
        if depth_f32 is not None and masks['person'].any():
            depth_distance = self._get_person_depth(depth_f32, masks['person'], (dh, dw))

        # ---- Distance from fused front+rear LiDAR ----
        lidar_distance = None
        pixels, dists = self._project_all_scans(front_scan, rear_scan, rgb_image.shape, K_rgb)
        if len(pixels) > 0 and masks['person'].any():
            u, v = pixels[:, 0], pixels[:, 1]
            on_person = masks['person'][v, u] == 1
            if on_person.any():
                lidar_distance = float(dists[on_person].min())

        # ---- Fuse ----
        if depth_distance is not None and lidar_distance is not None:
            final_distance, source = min(depth_distance, lidar_distance), 'depth+lidar'
        elif depth_distance is not None:
            final_distance, source = depth_distance, 'depth'
        elif lidar_distance is not None:
            final_distance, source = lidar_distance, 'lidar'
        else:
            final_distance, source = None, 'none'

        # ---- Bearing from the person mask's pixel centroid + camera intrinsics ----
        bearing = 0.0
        if masks['person'].any():
            ys, xs = np.where(masks['person'] == 1)
            cx_px = float(xs.mean())
            fx, cx = K_rgb[0, 0], K_rgb[0, 2]
            angle_rad = np.arctan2(cx_px - cx, fx)
            bearing = float(self._kairos_bearing(np.cos(angle_rad), -np.sin(angle_rad)))

        # ---- FAST PATH: publish immediately, before any drawing ----
        det_msg = HumanDetection()
        det_msg.header.stamp = rospy.Time.now()
        det_msg.header.frame_id = self.camera_frame
        det_msg.detected = bool(masks['person'].any() and final_distance is not None)
        det_msg.distance = float(final_distance) if final_distance is not None else -1.0
        det_msg.bearing = bearing
        det_msg.confidence = float(masks['person'].mean()) if masks['person'].any() else 0.0
        det_msg.source = source
        self.human_pub.publish(det_msg)

        elapsed_fast = time.time() - t0

        # ---- SLOW PATH: debug images, throttled ----
        if self.publish_debug_image and (self._frame_count % self.debug_image_stride == 0):
            self._publish_debug_images(rgb_image, masks, final_distance, source, pixels, dists, rgb_msg.header.stamp)

        elapsed_total = time.time() - t0
        dist_str = f'{final_distance:.2f}m [{source}]' if final_distance else 'N/A'
        rospy.loginfo_throttle(
            1.0, 'Person: %s | fast=%.0fms total=%.0fms', dist_str, elapsed_fast * 1000, elapsed_total * 1000)

    def _publish_debug_images(self, rgb_image, masks, final_distance, source, pixels, dists, stamp):
        display_image = rgb_image.copy()
        safety_image = rgb_image.copy()

        overlay = display_image.copy()
        for name in ['wall', 'ground', 'person', 'trashcan']:
            if masks[name].any():
                overlay[masks[name] == 1] = CLASS_COLORS[name]
        display_image = cv2.addWeighted(display_image, 0.6, overlay, 0.4, 0)

        if len(pixels) > 0:
            ratios = np.clip(dists / 5.0, 0, 1)
            for i in range(len(pixels)):
                color = (0, int(255 * ratios[i]), int(255 * (1 - ratios[i])))
                cv2.circle(safety_image, tuple(pixels[i]), 3, color, -1)

        if masks['person'].any():
            contours, _ = cv2.findContours(masks['person'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if final_distance is not None:
                color = (0, 0, 255) if final_distance < 1.0 else (0, 255, 0)
                label = f'Person: {final_distance:.2f}m [{source}]'
            else:
                color, label = (0, 165, 255), 'Person: no range'
            cv2.drawContours(display_image, contours, -1, color, 2)
            cv2.drawContours(safety_image, contours, -1, color, 2)
            if contours:
                all_pts = np.vstack(contours)
                top_idx = np.argmin(all_pts[:, 0, 1])
                tx, ty = all_pts[top_idx, 0]
                cv2.putText(display_image, label, (tx, max(ty - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if masks['trashcan'].any():
            contours_tc, _ = cv2.findContours(masks['trashcan'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(display_image, contours_tc, -1, CLASS_COLORS['trashcan'], 2)

        seg_msg = self.bridge.cv2_to_imgmsg(display_image, encoding='bgr8')
        seg_msg.header.stamp = stamp
        seg_msg.header.frame_id = self.camera_frame
        self.seg_pub.publish(seg_msg)

        safety_msg = self.bridge.cv2_to_imgmsg(safety_image, encoding='bgr8')
        safety_msg.header.stamp = stamp
        safety_msg.header.frame_id = self.camera_frame
        self.safety_pub.publish(safety_msg)

    def shutdown(self):
        self._running = False
        self._new_frame.set()


def main():
    node = HumanDetectorNode()
    rospy.on_shutdown(node.shutdown)
    rospy.spin()


if __name__ == '__main__':
    main()
