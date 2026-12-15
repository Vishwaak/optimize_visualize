#!/usr/bin/env python3
"""ROS 1 node running PIDNet ADE20K semantic segmentation on a camera topic."""

import os
import sys
import threading
import time

import cv2
import numpy as np
import rospy
import torch
import torch.nn.functional as F
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

# Ensure PIDNet/tools is on sys.path even when launched from outside the repo
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import _init_paths  # noqa: F401
from eval_20k import CLASS_NAMES, FOCUS_COLORS, MEAN, STD, focus_matrix, load_model


def _panel(img, x0, y0, x1, y1):
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (roi * 0.35).astype(np.uint8)


def draw_legend(img, names, status):
    font, white = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)
    _panel(img, 4, 4, 112, 12 + 24 * len(names))
    y = 10
    for nm in names:
        cv2.rectangle(img, (10, y), (28, y + 18), FOCUS_COLORS[nm], -1)
        cv2.rectangle(img, (10, y), (28, y + 18), white, 1)
        cv2.putText(img, nm, (36, y + 14), font, 0.5, white, 1, cv2.LINE_AA)
        y += 24
    (tw, th), _ = cv2.getTextSize(status, font, 0.55, 1)
    _panel(img, 4, img.shape[0] - th - 20, tw + 18, img.shape[0] - 4)
    cv2.putText(img, status, (10, img.shape[0] - 12), font, 0.55, white, 1, cv2.LINE_AA)
    return img


class PIDNetROS1Node:
    def __init__(self):
        rospy.init_node('pidnet_segmentation', anonymous=False)

        # ROS parameters (override via CLI: _image_topic:=/robot/...)
        repo_root = os.path.dirname(TOOLS_DIR)
        default_weights = os.path.join(repo_root, 'pretrained_models/custom/best.pt')

        self.weights = rospy.get_param('~weights', default_weights)
        self.model_name = rospy.get_param('~model', 'pidnet_large')
        self.image_topic = rospy.get_param('~image_topic', '/robot/front_rgbd_camera/rgb/image_raw')
        self.overlay_topic = rospy.get_param('~overlay_topic', '/pidnet/overlay')
        self.mask_topic = rospy.get_param('~mask_topic', '/pidnet/mask')
        self.long_side = int(rospy.get_param('~long_side', 0))
        self.ema_val = float(rospy.get_param('~ema', 0.0))
        self.hold_val = float(rospy.get_param('~hold', 0.1))
        self.alpha = float(rospy.get_param('~alpha', 0.5))
        self.use_fp16 = bool(rospy.get_param('~fp16', True))
        self.draw_ui = bool(rospy.get_param('~draw_legend', True))

        # Device & model setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.cuda = self.device.type == 'cuda'
        if self.cuda:
            torch.backends.cudnn.benchmark = True
        else:
            rospy.logwarn('No CUDA device found, running on CPU (expect low FPS).')

        rospy.loginfo('Loading %s from %s on %s...', self.model_name, self.weights, self.device)
        self.model = load_model(self.model_name, self.weights, self.device)
        self.model.eval()
        self.fp16 = self.cuda and self.use_fp16
        if self.cuda:
            self.model = self.model.to(memory_format=torch.channels_last)

        self.names, gid, _ = focus_matrix(np.zeros((len(CLASS_NAMES),) * 2))
        self.color_lut = np.array([FOCUS_COLORS[self.names[g]] for g in gid], np.uint8)
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

        # Temporal smoothing state
        self.ema = None
        self.prev_pred = None
        self.loop_fps = 0.0
        self.t_prev = None

        # Latest-frame buffer (prevents subscriber callback queueing lag)
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_msg = None

        self.pub_overlay = rospy.Publisher(self.overlay_topic, Image, queue_size=1)
        self.pub_mask = rospy.Publisher(self.mask_topic, Image, queue_size=1)
        self.sub = rospy.Subscriber(
            self.image_topic,
            Image,
            self._image_cb,
            queue_size=1,
            buff_size=2**24,
        )
        rospy.loginfo(
            'PIDNet ROS 1 node ready. Subscribing to %s -> publishing %s and %s',
            self.image_topic, self.overlay_topic, self.mask_topic,
        )

    def _image_cb(self, msg):
        # Keep callback lightweight: store only the newest frame
        with self.lock:
            self.latest_msg = msg

    def _process_frame(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h, w = frame.shape[:2]

        if self.long_side > 0:
            s = self.long_side / float(max(h, w))
            nh, nw = int(h * s + 0.5), int(w * s + 0.5)
            if (nh, nw) != (h, w):
                frame = cv2.resize(
                    frame, (nw, nh),
                    interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                )
        else:
            nh, nw = h, w

        x = torch.from_numpy(frame).to(self.device)[:, :, [2, 1, 0]]  # BGR -> RGB
        x = x.permute(2, 0, 1)[None].float().div_(255).sub_(self.mean).div_(self.std)
        x = F.pad(x, (0, (-nw) % 8, 0, (-nh) % 8))
        if self.cuda:
            x = x.contiguous(memory_format=torch.channels_last)
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.fp16):
            logits = self.model(x)
        if self.cuda:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        if self.ema_val > 0 or self.hold_val > 0:
            out = logits.float().softmax(1)
            if self.ema_val > 0:
                self.ema = out if self.ema is None else self.ema_val * self.ema + (1.0 - self.ema_val) * out
                out = self.ema
        else:
            out = logits

        out = F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)
        out = out[..., :nh, :nw]

        if self.hold_val > 0 and self.prev_pred is not None and self.prev_pred.shape == out.shape[-2:]:
            idx = self.prev_pred[None, None]
            out.scatter_(1, idx, out.gather(1, idx) + self.hold_val)

        pred = out.argmax(1)[0]
        self.prev_pred = pred

        now = time.perf_counter()
        if self.t_prev is not None:
            inst = 1.0 / max(now - self.t_prev, 1e-6)
            self.loop_fps = inst if self.loop_fps == 0 else 0.9 * self.loop_fps + 0.1 * inst
        self.t_prev = now

        # Publish raw class-ID mask (0..149 as mono8) for downstream nodes
        mask_np = pred.byte().cpu().numpy()
        mask_msg = self.bridge.cv2_to_imgmsg(mask_np, encoding='mono8')
        mask_msg.header = msg.header
        self.pub_mask.publish(mask_msg)

        # Publish blended color overlay for RViz
        if self.pub_overlay.get_num_connections() > 0:
            color = self.color_lut[mask_np]
            vis = cv2.addWeighted(frame, 1.0 - self.alpha, color, self.alpha, 0)
            if self.draw_ui:
                status = 'model {:.1f} ms | loop {:.0f} fps'.format(ms, self.loop_fps)
                vis = draw_legend(vis, self.names, status)
            overlay_msg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
            overlay_msg.header = msg.header
            self.pub_overlay.publish(overlay_msg)

    def spin(self):
        with torch.no_grad():
            while not rospy.is_shutdown():
                with self.lock:
                    msg = self.latest_msg
                    self.latest_msg = None
                if msg is None:
                    rospy.sleep(0.002)
                    continue
                self._process_frame(msg)


if __name__ == '__main__':
    try:
        node = PIDNetROS1Node()
        node.spin()
    except rospy.ROSInterruptException:
        pass