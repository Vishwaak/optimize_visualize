#!/usr/bin/env python3
"""Save a full-resolution camera image whenever L2 is pressed on a PS5 controller."""

import os
import threading
import time

import cv2
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, Joy


class JoyCameraCapture:
    def __init__(self):
        rospy.init_node('joy_camera_capture', anonymous=False)

        # ROS parameters (override from CLI with _param:=value)
        self.image_topic = rospy.get_param('~image_topic', '/robot/front_rgbd_camera/rgb/image_raw')
        self.joy_topic = rospy.get_param('~joy_topic', '/joy')
        self.save_dir = os.path.expanduser(rospy.get_param('~save_dir', '/home/developer/cbf/catkin_ws/src/improved_cbf/data'))
        self.l2_axis = int(rospy.get_param('~l2_axis', 2))            # PS5 L2 axis index
        self.l2_threshold = float(rospy.get_param('~l2_threshold', 0.0))  # Linux joy_node: 1.0 -> -1.0

        os.makedirs(self.save_dir, exist_ok=True)

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_msg = None
        self.l2_was_pressed = False
        self.count = 0

        self.img_sub = rospy.Subscriber(
            self.image_topic, Image, self._image_cb, queue_size=1, buff_size=2**24
        )
        self.joy_sub = rospy.Subscriber(self.joy_topic, Joy, self._joy_cb, queue_size=10)

        rospy.loginfo(
            'Ready. Press L2 (axes[%d] < %.2f) to capture from %s -> %s',
            self.l2_axis, self.l2_threshold, self.image_topic, self.save_dir,
        )

    def _image_cb(self, msg):
        with self.lock:
            self.latest_msg = msg

    def _joy_cb(self, msg):
        if len(msg.axes) <= self.l2_axis:
            return

        # Standard Linux joy_node: L2 rests at +1.0 and moves toward -1.0 when pressed
        l2_pressed = msg.axes[self.l2_axis] < self.l2_threshold

        # Trigger only on the rising edge (unpressed -> pressed)
        if l2_pressed and not self.l2_was_pressed:
            self._save_current_frame()

        self.l2_was_pressed = l2_pressed

    def _save_current_frame(self):
        with self.lock:
            msg = self.latest_msg

        if msg is None:
            rospy.logwarn('L2 pressed, but no camera frame received yet from %s', self.image_topic)
            return

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        ms = int((time.time() % 1) * 1000)
        filename = f'capture_{timestamp}_{ms:03d}.png'
        filepath = os.path.join(self.save_dir, filename)

        cv2.imwrite(filepath, frame)
        self.count += 1
        rospy.loginfo('[%d] Saved %s (%dx%d)', self.count, filepath, frame.shape[1], frame.shape[0])


if __name__ == '__main__':
    try:
        JoyCameraCapture()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
