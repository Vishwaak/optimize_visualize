#!/usr/bin/env python3
"""
accessible_map_view.py (v3) — 2D map (three orientation modes) + MAP/CAMERA view switcher (ROS 1).

Gives the operator ONE image topic to watch (/accessible_view/image) showing either
  MAP    : the map from /robot/map, live LiDAR returns, optional goal (edge arrow +
           distance when off-screen), scale bar. Zoomable. Three modes (key 'o' cycles):
             fixed      : map never rotates; it scrolls to keep the robot centred and the
                          robot symbol turns (default)
             heading_up : robot always points up at the centre; the map rotates around it
             stationary : map stays completely still; the robot moves across it like a dot
                          on a floor plan. When the robot nears the screen edge the view
                          re-centres on it (press 'r' to re-centre any time).
  CAMERA : the accessible segmentation overlay from segformer_B2_V5.py, passed through.

Uses the same calibration profile as the video overlay (palette, grayscale mode,
symbol size, legend), so both views speak the same visual language.

  Map element      Look
  ---------------  ---------------------------------------------------------------
  Explored floor   Floor colour, plain
  Wall / obstacle  Obstacle colour, thickened (>= min_wall_px), black edge
  Unexplored       Near-black with a dot pattern
  Live LiDAR       Obstacle-colour dots, black edge (things not in the map yet)
  Robot (you)      Badge + chevron when zoomed out; true-size footprint when zoomed in
  Goal             Badge + target symbol; edge arrow + distance when off-screen

Keyboard — type in the terminal running this node (start it with rosrun or python3;
roslaunch gives nodes no keyboard):
  +  zoom in            -  zoom out              0  reset zoom
  m  map / camera       o  next map mode          r  re-centre (stationary mode)
  c  clear goal
  Mode order for 'o': fixed -> heading_up -> stationary -> fixed

PS5 controller (raw /joy_ps5), optional:
  Create/Share (buttons[8]) map/camera, D-pad up/down (axes[7]) zoom. Set -1 to disable.

Command topic:
  rostopic pub -1 /accessible_view/command std_msgs/String "data: 'toggle'"
  toggle | map | video | zoom_in | zoom_out | zoom_reset |
  fixed | heading_up | stationary | toggle_orientation | recenter | clear_goal

Logging (latched): /accessible_view/mode, /accessible_view/zoom, /accessible_view/orientation

Run (same folder as segformer_B2_V5.py; importing it loads torch but NOT the model):
  rosrun your_package accessible_map_view.py _profile_path:=profiles/P01.yaml
  rosrun your_package accessible_map_view.py _map_orientation:=stationary
  rosrun image_view image_view image:=/accessible_view/image
Note: _name:=value parameters stay on the parameter server after the node stops.
  Clear them with:  rosparam delete /accessible_map_view
"""
import math
import select
import sys
import termios
import threading
import tty
from functools import lru_cache

import cv2
import numpy as np
import rospy
import tf
import tf.transformations as tft
import yaml
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import Image, Joy, PointCloud2
import sensor_msgs.point_cloud2 as point_cloud2
from std_msgs.msg import Float32, String

import segformer_B2_V5PIDNET as sa   # shared profile loading, palettes and symbols

# ---------------------------------------------------------------------------
# Map look
# ---------------------------------------------------------------------------
UNKNOWN, FREE, WALL = 0, 1, 2          # ordered so max() keeps the most important label
UNKNOWN_BGR = (40, 40, 40)
UNKNOWN_DOT_BGR = (100, 100, 100)
UNKNOWN_DOT_SPACING = 14               # pixels between dots in unexplored space
ROBOT_BGR = (255, 255, 255)
EDGE_PX = 2                            # black edge around walls, LiDAR dots, robot
SCALE_BAR_LENGTHS = (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100)   # metres
DEFAULT_SIZE = (640, 480)              # used until the first camera frame arrives
CHEVRON = np.array([(1.0, 0.0), (-0.7, -0.75), (-0.3, 0.0), (-0.7, 0.75)])  # robot frame, unit size

ORIENTATIONS = ('fixed', 'heading_up', 'stationary')   # order used by 'o' / toggle_orientation
STATIONARY_EDGE = 0.12                 # stationary mode: re-centre when the robot is this close
                                       # to the screen edge (fraction of width/height)

KEY_COMMANDS = {
    '+': 'zoom_in', '=': 'zoom_in',
    '-': 'zoom_out', '_': 'zoom_out',
    '0': 'zoom_reset',
    'm': 'toggle',
    'o': 'toggle_orientation',
    'r': 'recenter',
    'c': 'clear_goal',
}


# ---------------------------------------------------------------------------
# Geometry helpers (3x3 homogeneous 2D transforms)
# ---------------------------------------------------------------------------
def rot(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def trans(x, y):
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def display_to_screen(ppm, cx, cy):
    """Display frame (x = screen up, y = screen left, metres) -> screen pixels."""
    return np.array([[0.0, -ppm, cx], [-ppm, 0.0, cy], [0.0, 0.0, 1.0]])


def rotate_xy(x, y, t):
    c, s = math.cos(t), math.sin(t)
    return c * x - s * y, s * x + c * y


def yaw_of(q):
    return tft.euler_from_quaternion(q)[2]


def occupancy_to_labels(msg, free_thresh, occ_thresh):
    grid = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
    labels = np.full(grid.shape, UNKNOWN, np.uint8)
    labels[(grid >= 0) & (grid <= free_thresh)] = FREE
    labels[grid >= occ_thresh] = WALL
    return labels


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def dot_mask(h, w, spacing):
    yy, xx = np.indices((h, w))
    m = ((xx % spacing) < 2) & ((yy % spacing) < 2)
    m.setflags(write=False)
    return m


@lru_cache(maxsize=16)
def disk(px):
    px = max(1, int(px)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px))


def paint_thick(out, mask, size_px, color):
    """Thicken a binary mask to at least size_px, give it a black edge, paint it."""
    if size_px > 1:
        mask = cv2.dilate(mask, disk(size_px))
    edge = cv2.dilate(mask, disk(2 * EDGE_PX + 1))
    out[edge.astype(bool)] = (0, 0, 0)
    out[mask.astype(bool)] = color


def text_scale(s):
    return max(0.7, s['icon_size'] / 28.0)


def text_box(img, text, org, scale, anchor='tl', fg=(255, 255, 255)):
    """White text in a black box. anchor = vertical(t/c/b) + horizontal(l/c/r)."""
    font, fs, ft = cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, max(1, int(round(2 * scale)))
    (tw, th), base = cv2.getTextSize(text, font, fs, ft)
    pad = max(5, int(7 * scale))
    bw, bh = tw + 2 * pad, th + base + 2 * pad
    x, y = org
    x -= {'l': 0, 'c': bw // 2, 'r': bw}[anchor[1]]
    y -= {'t': 0, 'c': bh // 2, 'b': bh}[anchor[0]]
    H, W = img.shape[:2]
    x = int(min(max(x, 0), max(0, W - bw - 1)))
    y = int(min(max(y, 0), max(0, H - bh - 1)))
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 0, 0), -1)
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (255, 255, 255), 2)
    cv2.putText(img, text, (x + pad, y + pad + th), font, fs, fg, ft, cv2.LINE_AA)


def robot_pts_to_px(pts, delta, scale, center):
    """Robot-frame points (x forward, y left) -> screen pixels, robot turned by delta."""
    dx, dy = rotate_xy(pts[:, 0], pts[:, 1], delta)
    return np.round(np.stack([center[0] - dy * scale, center[1] - dx * scale], 1)).astype(np.int32)


def draw_chevron(img, center, size, color, delta=0.0):
    cv2.fillPoly(img, [robot_pts_to_px(CHEVRON, delta, size, center)], color, cv2.LINE_AA)


def draw_robot_symbol(img, center, r, delta=0.0):
    sa.draw_badge(img, center, r)
    draw_chevron(img, center, 0.6 * r, ROBOT_BGR, delta)


def draw_robot(img, cx, cy, ppm, half_x, half_y, r, delta=0.0):
    """Symbol when zoomed out; true-size footprint (white, black chevron) when zoomed in."""
    c = (int(round(cx)), int(round(cy)))
    if 2 * min(half_x, half_y) * ppm < 1.5 * r:
        draw_robot_symbol(img, c, r, delta)
        return
    box = np.array([(half_x, half_y), (half_x, -half_y), (-half_x, -half_y), (-half_x, half_y)])
    pts = robot_pts_to_px(box, delta, ppm, (cx, cy))
    cv2.polylines(img, [pts], True, (0, 0, 0), 2 * EDGE_PX + 1, cv2.LINE_AA)
    cv2.fillPoly(img, [pts], ROBOT_BGR, cv2.LINE_AA)
    draw_chevron(img, c, 0.8 * min(half_x, half_y / 0.75) * ppm, (0, 0, 0), delta)


def draw_goal(img, gu, gv, cx, cy, dist_m, r, color, scale):
    """Goal symbol; if off-screen, pin it to the edge with an arrow and the distance.
    (cx, cy) is where the arrow points from (the robot's position on screen)."""
    h, w = img.shape[:2]
    arrow = max(10, int(16 * scale))
    m = r + arrow + 4
    if m <= gu <= w - m and m <= gv <= h - m:
        c = (int(round(gu)), int(round(gv)))
        sa.draw_badge(img, c, r)
        sa.draw_goal_icon(img, c, r, color)
        return
    cx, cy = min(max(cx, m), w - m), min(max(cy, m), h - m)   # keep the ray origin inside
    dx, dy = gu - cx, gv - cy
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return
    ux, uy = dx / n, dy / n
    ts = []
    if dx > 0:
        ts.append((w - m - cx) / dx)
    elif dx < 0:
        ts.append((m - cx) / dx)
    if dy > 0:
        ts.append((h - m - cy) / dy)
    elif dy < 0:
        ts.append((m - cy) / dy)
    t = max(0.0, min(ts))
    px, py = cx + dx * t, cy + dy * t
    tip = (px + ux * (r + arrow), py + uy * (r + arrow))
    bx, by = px + ux * (r + 3), py + uy * (r + 3)
    half = max(7, int(11 * scale))
    tri = np.round(np.array([tip, (bx - uy * half, by + ux * half),
                             (bx + uy * half, by - ux * half)])).astype(np.int32)
    cv2.fillConvexPoly(img, tri, color, cv2.LINE_AA)
    cv2.polylines(img, [tri], True, (0, 0, 0), 2, cv2.LINE_AA)
    c = (int(round(px)), int(round(py)))
    sa.draw_badge(img, c, r)
    sa.draw_goal_icon(img, c, r, color)
    text_box(img, f'{dist_m:.1f} m', (int(px - ux * (2 * r + 10)), int(py - uy * (2 * r + 10))),
             scale, 'cc')


def draw_scale_bar(img, ppm, scale):
    h, w = img.shape[:2]
    fits = [m for m in SCALE_BAR_LENGTHS if m * ppm <= 0.22 * w]
    length = fits[-1] if fits else SCALE_BAR_LENGTHS[0]
    px = int(round(length * ppm))
    label = f'{length * 100:g} cm' if length < 1 else f'{length:g} m'
    font, fs, ft = cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, max(1, int(round(2 * scale)))
    (tw, th), base = cv2.getTextSize(label, font, fs, ft)
    pad, bar = max(6, int(8 * scale)), max(3, int(4 * scale))
    bw, bh = max(px, tw) + 2 * pad, th + base + 3 * bar + 2 * pad
    x0, y0 = pad, h - pad - bh
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (0, 0, 0), -1)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (255, 255, 255), 2)
    cv2.putText(img, label, (x0 + pad, y0 + pad + th), font, fs, (255, 255, 255), ft, cv2.LINE_AA)
    by = y0 + pad + th + base + int(1.5 * bar)
    x1, x2 = x0 + pad, x0 + pad + px
    cv2.line(img, (x1, by), (x2, by), (255, 255, 255), bar)
    for x in (x1, x2):
        cv2.line(img, (x, by - bar), (x, by + bar), (255, 255, 255), bar)


def draw_map_legend(img, colors, scale):
    font, fs, ft = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, max(1, int(round(2 * scale)))
    row, pad = int(34 * scale), max(4, int(8 * scale))
    sw = row - pad
    items = ('Explored floor', 'Wall / obstacle', 'Unexplored', 'Robot (you)', 'Goal')
    text_w = max(cv2.getTextSize(t, font, fs, ft)[0][0] for t in items)
    box_w, box_h = pad * 3 + sw + text_w, pad + len(items) * row
    h, w = img.shape[:2]
    x0 = y0 = pad
    if x0 + box_w >= w or y0 + box_h >= h:
        return
    cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
    cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), (255, 255, 255), 2)
    goal_color = tuple(int(c) for c in colors['goal'])
    for i, text in enumerate(items):
        sx, sy = x0 + pad, y0 + pad + i * row
        cell = img[sy:sy + sw, sx:sx + sw]
        center, r = (sx + sw // 2, sy + sw // 2), sw // 2
        if i == 0:
            cell[:] = colors['floor']
        elif i == 1:
            cell[:] = (0, 0, 0)
            cell[EDGE_PX:-EDGE_PX, EDGE_PX:-EDGE_PX] = colors['obstacle']
        elif i == 2:
            cell[:] = UNKNOWN_BGR
            cell[dot_mask(sw, sw, max(4, sw // 3))] = UNKNOWN_DOT_BGR
        elif i == 3:
            draw_robot_symbol(img, center, r)
        else:
            sa.draw_badge(img, center, r)
            sa.draw_goal_icon(img, center, r, goal_color)
        if i < 3:
            cv2.rectangle(img, (sx, sy), (sx + sw, sy + sw), (255, 255, 255), 1)
        text_h = cv2.getTextSize(text, font, fs, ft)[0][1]
        cv2.putText(img, text, (sx + sw + pad, sy + (sw + text_h) // 2),
                    font, fs, (255, 255, 255), ft, cv2.LINE_AA)


def load_settings():
    """Same order as the video node: defaults -> profile -> ~params."""
    s = dict(sa.DEFAULT_SETTINGS)
    path = rospy.get_param('~profile_path', '')
    if path:
        try:
            s.update(sa.load_profile(path))
            rospy.loginfo(f'Loaded profile: {path}')
        except (OSError, yaml.YAMLError) as e:
            rospy.logwarn(f'Could not read profile {path}: {e}; using defaults')
    for name in s:
        if rospy.has_param('~' + name):
            try:
                s[name] = sa.validate_setting(name, rospy.get_param('~' + name))
            except (ValueError, TypeError) as e:
                rospy.logwarn(f'{e}; keeping default')
    return s


# ---------------------------------------------------------------------------
# ROS 1 node
# ---------------------------------------------------------------------------
class AccessibleMapView:
    def __init__(self):
        rospy.init_node('accessible_map_view')
        gp = rospy.get_param

        # ---- Topics & frames ----
        self.map_topic = gp('~map_topic', '/robot/map')
        self.map_frame_param = gp('~map_frame', 'robot_map')      # if the map header has none
        self.base_frame = gp('~base_frame', 'robot_base_link')
        self.video_topic = gp('~video_topic', '/segformer/segmented_image')
        self.cloud_topic = gp('~scan_cloud_topic', '/transformed_pcld2')  # from the CBF node
        self.goal_topic = gp('~goal_topic', '/move_base_simple/goal')
        self.joy_topic = gp('~joy_topic', '/joy_ps5')
        self.out_topic = gp('~output_topic', '/accessible_view/image')

        # ---- Controls ----
        self.keyboard = bool(gp('~keyboard', True))
        self.view_button = int(gp('~view_button', 8))         # Create/Share
        self.zoom_in_button = int(gp('~zoom_in_button', -1))
        self.zoom_out_button = int(gp('~zoom_out_button', -1))
        self.zoom_axis = int(gp('~zoom_axis', 7))              # D-pad vertical
        self.zoom_axis_sign = float(gp('~zoom_axis_sign', 1.0))  # -1 if up/down feel reversed

        # ---- Map look ----
        orientation = str(gp('~map_orientation', 'fixed')).lower()
        self.orientation = orientation if orientation in ORIENTATIONS else 'fixed'
        # In fixed/stationary mode, which map direction points up the screen (90 = map +y, as in RViz)
        self.fixed_up = math.radians(float(gp('~fixed_up_deg', 90.0)))
        self.zoom_levels = sorted(float(z) for z in gp('~zoom_levels', [10, 20, 40, 80, 160]))  # px per metre
        self.start_zoom = min(max(int(gp('~start_zoom_index', 2)), 0), len(self.zoom_levels) - 1)
        self.zoom_idx = self.start_zoom
        self.robot_y_frac = float(gp('~robot_screen_y', 0.62))   # heading-up only: more space ahead
        self.out_w, self.out_h = int(gp('~width', 0)), int(gp('~height', 0))  # 0 = match camera
        self.free_thresh = int(gp('~free_thresh', 25))
        self.occ_thresh = int(gp('~occupied_thresh', 65))
        self.min_wall_px = int(gp('~min_wall_px', 4))
        self.show_scan = bool(gp('~show_live_scan', True))
        self.scan_px = int(gp('~live_scan_px', 5))
        self.scan_range = float(gp('~live_scan_range', 5.0))
        self.show_view_label = bool(gp('~show_view_label', True))
        self.half_x = float(gp('~robot_half_x', 0.375))
        self.half_y = float(gp('~robot_half_y', 0.305))
        self.pose_timeout = float(gp('~pose_timeout', 1.0))
        self.render_rate = float(gp('~render_rate', 10.0))
        self.settings = load_settings()
        view = str(gp('~start_view', 'video')).lower()
        self.view = view if view in ('map', 'video') else 'video'

        # ---- State ----
        self.lock = threading.Lock()
        self.labels, self.map_info, self.map_seq = None, None, 0
        self.map_frame = self.map_frame_param
        self.cloud_msg, self.goal_msg, self.video_size = None, None, None
        self.anchor = None                 # stationary mode: map point (x, y) shown at screen centre
        self._pool_key, self._pool = None, None
        self._prev_buttons, self._prev_zoom_dir = {}, 0
        self._warned_cloud_frame = False

        self.bridge = CvBridge()
        self.tf = tf.TransformListener()

        self.out_pub = rospy.Publisher(self.out_topic, Image, queue_size=1)
        self.map_pub = rospy.Publisher('/accessible_view/map_image', Image, queue_size=1)
        self.mode_pub = rospy.Publisher('/accessible_view/mode', String, queue_size=1, latch=True)
        self.zoom_pub = rospy.Publisher('/accessible_view/zoom', Float32, queue_size=1, latch=True)
        self.orient_pub = rospy.Publisher('/accessible_view/orientation', String, queue_size=1, latch=True)

        rospy.Subscriber(self.map_topic, OccupancyGrid, self._map_cb, queue_size=1)
        rospy.Subscriber(self.video_topic, Image, self._video_cb, queue_size=1, buff_size=2 ** 24)
        rospy.Subscriber(self.cloud_topic, PointCloud2, self._cloud_cb, queue_size=1, buff_size=2 ** 22)
        rospy.Subscriber(self.goal_topic, PoseStamped, self._goal_cb, queue_size=1)
        rospy.Subscriber(self.joy_topic, Joy, self._joy_cb, queue_size=10)
        rospy.Subscriber('/accessible_view/command', String, lambda m: self.command(m.data), queue_size=10)

        self._publish_state(self.view, self.zoom_levels[self.zoom_idx], self.orientation)
        rospy.Timer(rospy.Duration(1.0 / self.render_rate), self._render_timer)
        if self.keyboard:
            threading.Thread(target=self._keyboard_loop, daemon=True).start()
        rospy.loginfo(f'Accessible map view ready. MAP {self.map_topic}, VIDEO {self.video_topic}, '
                      f'OUT {self.out_topic}, view {self.view}, orientation {self.orientation}')

    # ---- Commands ----------------------------------------------------------
    def command(self, cmd):
        cmd = str(cmd).strip().lower()
        with self.lock:
            if cmd == 'toggle':
                self.view = 'map' if self.view == 'video' else 'video'
            elif cmd in ('map', 'video'):
                self.view = cmd
            elif cmd == 'zoom_in':
                self.zoom_idx = min(self.zoom_idx + 1, len(self.zoom_levels) - 1)
            elif cmd == 'zoom_out':
                self.zoom_idx = max(self.zoom_idx - 1, 0)
            elif cmd == 'zoom_reset':
                self.zoom_idx = self.start_zoom
            elif cmd in ORIENTATIONS:
                self.orientation = cmd
                self.anchor = None         # stationary starts centred on the robot (no jump)
            elif cmd == 'toggle_orientation':
                i = ORIENTATIONS.index(self.orientation)
                self.orientation = ORIENTATIONS[(i + 1) % len(ORIENTATIONS)]
                self.anchor = None
            elif cmd == 'recenter':
                self.anchor = None
            elif cmd == 'clear_goal':
                self.goal_msg = None
            else:
                rospy.logwarn(f'Unknown view command: {cmd!r}')
                return
            view, ppm, orientation = self.view, self.zoom_levels[self.zoom_idx], self.orientation
        self._publish_state(view, ppm, orientation)
        rospy.loginfo(f'[view] {cmd} -> {view}, zoom {ppm:g} px/m, {orientation}')

    def _publish_state(self, view, ppm, orientation):
        self.mode_pub.publish(String(data=view))
        self.zoom_pub.publish(Float32(data=float(ppm)))
        self.orient_pub.publish(String(data=orientation))

    def _keyboard_loop(self):
        """Single key presses from the terminal running this node (no Enter needed)."""
        if not sys.stdin.isatty():
            rospy.logwarn('No terminal keyboard (e.g. started by roslaunch); keys disabled. '
                          'Start this node with rosrun or python3 in its own terminal to use them.')
            return
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        restore = lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old)
        rospy.on_shutdown(restore)
        tty.setcbreak(fd)            # keys arrive one at a time; Ctrl+C still works
        rospy.loginfo('Keys: + zoom in | - zoom out | 0 reset zoom | m map/camera | '
                      'o next map mode | r re-centre | c clear goal')
        try:
            while not rospy.is_shutdown():
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready:
                    continue
                cmd = KEY_COMMANDS.get(sys.stdin.read(1).lower())
                if cmd:
                    self.command(cmd)
        finally:
            restore()

    # ---- Callbacks ---------------------------------------------------------
    def _joy_cb(self, msg):
        def pressed_edge(idx):
            if idx < 0 or idx >= len(msg.buttons):
                return False
            now = msg.buttons[idx] == 1
            was = self._prev_buttons.get(idx, False)
            self._prev_buttons[idx] = now
            return now and not was

        if pressed_edge(self.view_button):
            self.command('toggle')
        if pressed_edge(self.zoom_in_button):
            self.command('zoom_in')
        if pressed_edge(self.zoom_out_button):
            self.command('zoom_out')
        if 0 <= self.zoom_axis < len(msg.axes):
            a = msg.axes[self.zoom_axis] * self.zoom_axis_sign
            d = 1 if a > 0.5 else (-1 if a < -0.5 else 0)
            if d and not self._prev_zoom_dir:
                self.command('zoom_in' if d > 0 else 'zoom_out')
            self._prev_zoom_dir = d

    def _map_cb(self, msg):
        labels = occupancy_to_labels(msg, self.free_thresh, self.occ_thresh)
        with self.lock:
            self.labels, self.map_info = labels, msg.info
            self.map_frame = msg.header.frame_id.lstrip('/') or self.map_frame_param
            self.map_seq += 1

    def _cloud_cb(self, msg):
        with self.lock:
            self.cloud_msg = msg

    def _goal_cb(self, msg):
        with self.lock:
            self.goal_msg = msg
        rospy.loginfo('New goal received')

    def _video_cb(self, msg):
        with self.lock:
            self.video_size = (msg.width, msg.height)
            view = self.view
        if view != 'video':
            return
        if not self.show_view_label:
            self.out_pub.publish(msg)
            return
        try:
            img = self.bridge.imgmsg_to_cv2(msg, 'bgr8').copy()
        except CvBridgeError as e:
            rospy.logwarn_throttle(2.0, f'Video frame: {e}')
            return
        text_box(img, 'CAMERA', (img.shape[1] - 8, 8), text_scale(self.settings), 'tr')
        out = self.bridge.cv2_to_imgmsg(img, 'bgr8')
        out.header = msg.header
        self.out_pub.publish(out)

    # ---- Map rendering -----------------------------------------------------
    def _render_timer(self, _event):
        with self.lock:
            view = self.view
        if view != 'map' and self.map_pub.get_num_connections() == 0:
            return
        try:
            img = self.render_map()
        except Exception as e:
            rospy.logerr_throttle(2.0, f'Map render failed: {e}')
            return
        msg = self.bridge.cv2_to_imgmsg(img, 'bgr8')
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = self.base_frame
        self.map_pub.publish(msg)
        if view == 'map':
            self.out_pub.publish(msg)

    def _robot_pose(self, map_frame):
        try:
            stamp = self.tf.getLatestCommonTime(map_frame, self.base_frame)
            if (rospy.Time.now() - stamp).to_sec() > self.pose_timeout:
                return None
            t, q = self.tf.lookupTransform(map_frame, self.base_frame, rospy.Time(0))
        except tf.Exception:
            return None
        return t[0], t[1], yaw_of(q)

    def _goal_in_base(self, goal):
        g = PoseStamped()
        g.header.frame_id = goal.header.frame_id
        g.header.stamp = rospy.Time(0)
        g.pose = goal.pose
        try:
            p = self.tf.transformPose(self.base_frame, g)
        except tf.Exception:
            return None
        return p.pose.position.x, p.pose.position.y

    def _cloud_points(self, cloud):
        if cloud.header.frame_id.lstrip('/') != self.base_frame:
            if not self._warned_cloud_frame:
                rospy.logwarn(f'{self.cloud_topic} is in {cloud.header.frame_id}, '
                              f'expected {self.base_frame}; live LiDAR hidden')
                self._warned_cloud_frame = True
            return None
        pts = np.array(list(point_cloud2.read_points(cloud, field_names=('x', 'y'), skip_nans=True)),
                       np.float32).reshape(-1, 2)
        return pts[np.hypot(pts[:, 0], pts[:, 1]) <= self.scan_range]

    def _pooled(self, labels, seq, cell_px):
        """When zoomed out (<1 px per cell), max-pool first so thin walls don't vanish."""
        if cell_px >= 1.0:
            return labels
        k = int(math.ceil(1.0 / cell_px))
        if self._pool_key != (seq, k):
            self._pool = cv2.dilate(labels, np.ones((k, k), np.uint8))
            self._pool_key = (seq, k)
        return self._pool

    def render_map(self):
        with self.lock:
            labels, info, seq, map_frame = self.labels, self.map_info, self.map_seq, self.map_frame
            cloud, goal = self.cloud_msg, self.goal_msg
            ppm = self.zoom_levels[self.zoom_idx]
            size = self.video_size
            mode = self.orientation
            old_anchor = self.anchor
        s = self.settings
        if self.out_w > 0 and self.out_h > 0:
            w, h = self.out_w, self.out_h
        else:
            w, h = size or DEFAULT_SIZE
        cx, cy = w / 2.0, h * (self.robot_y_frac if mode == 'heading_up' else 0.5)
        to_screen = display_to_screen(ppm, cx, cy)
        colors = sa.active_colors(s)
        scale = text_scale(s)
        warning = None
        ru, rv = cx, cy  # robot position on screen (moves only in stationary mode)
        delta = 0.0      # robot heading relative to screen-up (always 0 in heading-up mode)

        # 1. Map cells -> screen labels
        lab = None
        if labels is None:
            warning = 'NO MAP YET'
        else:
            pose = self._robot_pose(map_frame)
            if pose is None:
                warning = 'POSITION LOST'
            else:
                rx, ry, yaw = pose
                up = yaw if mode == 'heading_up' else self.fixed_up   # map direction drawn as screen-up
                delta = yaw - up
                vx, vy = rx, ry                                       # map point drawn at (cx, cy)
                if mode == 'stationary':
                    anchor = old_anchor if old_anchor is not None else (rx, ry)
                    ax, ay = rotate_xy(rx - anchor[0], ry - anchor[1], -up)
                    ru, rv = cx - ay * ppm, cy - ax * ppm
                    mx, my = STATIONARY_EDGE * w, STATIONARY_EDGE * h
                    if not (mx <= ru <= w - mx and my <= rv <= h - my):
                        anchor, ru, rv = (rx, ry), cx, cy             # page so the robot stays in view
                    with self.lock:
                        if self.orientation == 'stationary' and self.anchor == old_anchor:
                            self.anchor = anchor
                    vx, vy = anchor
                o = info.origin
                grid_to_map = (trans(o.position.x, o.position.y)
                               @ rot(yaw_of([o.orientation.x, o.orientation.y,
                                             o.orientation.z, o.orientation.w]))
                               @ np.diag([info.resolution, info.resolution, 1.0])
                               @ trans(0.5, 0.5))
                map_to_display = rot(-up) @ trans(-vx, -vy)
                M = (to_screen @ map_to_display @ grid_to_map)[:2]
                src = self._pooled(labels, seq, ppm * info.resolution)
                lab = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_NEAREST,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=UNKNOWN)
        if lab is None:
            lab = np.full((h, w), UNKNOWN, np.uint8)

        # 2. Colours and patterns (in screen space, so they stay crisp at every zoom)
        out = np.empty((h, w, 3), np.uint8)
        out[:] = UNKNOWN_BGR
        out[(lab == UNKNOWN) & dot_mask(h, w, UNKNOWN_DOT_SPACING)] = UNKNOWN_DOT_BGR
        out[lab == FREE] = colors['floor']
        walls = (lab == WALL).astype(np.uint8)
        if walls.any():
            paint_thick(out, walls, self.min_wall_px, colors['obstacle'])

        # 3. Live LiDAR (robot frame, turned by delta and placed at the robot's screen position)
        if self.show_scan and cloud is not None:
            pts = self._cloud_points(cloud)
            if pts is not None and len(pts):
                dx, dy = rotate_xy(pts[:, 0], pts[:, 1], delta)
                u = np.round(ru - dy * ppm).astype(int)
                v = np.round(rv - dx * ppm).astype(int)
                ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                if ok.any():
                    m = np.zeros((h, w), np.uint8)
                    m[v[ok], u[ok]] = 1
                    paint_thick(out, m, self.scan_px, colors['obstacle'])

        # 4. Robot and goal
        draw_robot(out, ru, rv, ppm, self.half_x, self.half_y, s['icon_size'], delta)
        if goal is not None:
            g = self._goal_in_base(goal)
            if g is not None:
                gx, gy = g
                dx, dy = rotate_xy(gx, gy, delta)
                draw_goal(out, ru - dy * ppm, rv - dx * ppm, ru, rv, math.hypot(gx, gy),
                          s['icon_size'], tuple(int(c) for c in colors['goal']), scale)

        # 5. Text
        draw_scale_bar(out, ppm, scale)
        if s['show_legend']:
            draw_map_legend(out, colors, scale)
        if self.show_view_label:
            text_box(out, 'MAP', (w - 8, 8), scale, 'tr')
        if warning:
            text_box(out, warning, (w // 2, int(h * 0.2)), scale * 1.2, 'cc')
        return out


if __name__ == '__main__':
    try:
        AccessibleMapView()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
