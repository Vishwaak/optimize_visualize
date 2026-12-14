#!/usr/bin/env python3
"""
Accessible SegFormer overlay for robot teleoperation (ROS 1 version).

Shows the camera image with five categories, designed for users with low
vision and/or color blindness. Color is never the only cue: each category
also differs in brightness, pattern, and symbol.

  Category    Meaning            Look
  ----------  -----------------  -------------------------------------------
  Floor       Safe to drive      Dark color, plain
  Obstacle    Don't drive here   Medium gray, diagonal stripes
  Person      Danger, avoid      Bright color, thick outline, person symbol
  Goal        Drive here         Brightest color, outline, target symbol
  Background  Ceiling / sky      Dimmed camera image

Stability:
  - Decisions are made per category (summing the model's class probabilities
    within each category), not per individual model class.
  - Category scores are smoothed over time with a safety bias: people and
    obstacles appear fast and fade slowly; floor appears slowly and fades fast.
  - One symbol per person: nearby pieces of a split mask share one symbol,
    placed deep inside the person, and it stays put between frames.

Settings come from (later overrides earlier):
  1. Built-in defaults (DEFAULT_SETTINGS below)
  2. A YAML profile:           _profile_path:=/path/to/profile.yaml
  3. Command-line parameters:  _mode:=grayscale

They can also be changed using ROS 1 parameters or re-launched, for example:
  rosrun your_package segformer_B2_V5.py _palette:=tritanopia
  rosrun your_package segformer_B2_V5.py _icon_size:=40
  rosrun your_package segformer_B2_V5.py _mode:=grayscale
  rosrun your_package segformer_B2_V5.py _show_icons:=false
  rosrun your_package segformer_B2_V5.py _hatch_width:=4
  rosrun your_package segformer_B2_V5.py _smoothing:=false

Model (startup only):
  _model_name:=nvidia/segformer-b0-finetuned-ade-512-512

Example profile.yaml (the calibration app writes these):
  mode: color               # color | grayscale
  palette: okabe_ito        # okabe_ito | protanopia | deuteranopia | tritanopia | custom
  overlay_strength: 0.6     # 0 = photo only, 1 = flat colors
  background_dim: 0.6       # 0 = normal, 1 = black
  icon_size: 25             # symbol radius in pixels
  outline_thickness: 4      # outline width in pixels
  hatch_spacing: 16         # pixels between obstacle stripes
  hatch_width: 2            # obstacle stripe thickness in pixels
  show_icons: true          # person and goal symbols
  show_legend: false
  smoothing: true
  custom_colors:            # used when palette is 'custom'
    floor: "#0072B2"
    obstacle: "#8C8C8C"
    person: "#D55E00"
    goal: "#F0E442"

How to launch:
  python3 segformer_B2_V5.py                                          # defaults
  python3 segformer_B2_V5.py _mode:=grayscale                         # one setting
  python3 segformer_B2_V5.py _profile_path:=profiles/P01.yaml
"""
import array
import threading
import time
from functools import lru_cache

import cv2
import numpy as np
import rospy
import torch
import yaml
from sensor_msgs.msg import CompressedImage, Image
from cv_bridge import CvBridge, CvBridgeError
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
USE_COMPRESSED = False    # True = compressed topic (running over Wi-Fi); False = raw (on robot)

RGB_RAW_TOPIC = '/robot/front_rgbd_camera/rgb/image_raw'          # RealSense

if USE_COMPRESSED:
    RGB_TOPIC, RGB_MSG_TYPE = RGB_RAW_TOPIC + '/compressed', CompressedImage
else:
    RGB_TOPIC, RGB_MSG_TYPE = RGB_RAW_TOPIC, Image

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
#MODEL_NAME = 'nvidia/segformer-b2-finetuned-ade-512-512'
MODEL_NAME = '/home/developer/cbf/catkin_ws/src/segformer/segformer-b2-ade'
# ---------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------
FLOOR, OBSTACLE, PERSON, GOAL, BACKGROUND = range(5)
NUM_CATEGORIES = 5
CATEGORY_KEYS = ('floor', 'obstacle', 'person', 'goal')   # index = category id

CATEGORY_LABELS = {
    FLOOR:      ['floor', 'rug', 'earth', 'road', 'sidewalk', 'path'],
    PERSON:     ['person'],
    GOAL:       ['ashcan'],          # ADE20K's name for trash can
    BACKGROUND: ['ceiling', 'sky'],
}

MIN_BLOB_FRACTION = 0.01   # no outline/symbol for person/goal blobs smaller than 1% of the image
MERGE_DISTANCE = 31        # pieces closer than about this many pixels share one symbol
MERGE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MERGE_DISTANCE, MERGE_DISTANCE))
STICKY_RATIO = 0.6         # keep last frame's symbol spot if it is at least this fraction as deep

# ---------------------------------------------------------------------------
# Temporal smoothing
# ---------------------------------------------------------------------------
SMOOTHING_RATES = {
    FLOOR:       (0.25, 0.60),
    OBSTACLE:    (0.60, 0.30),
    PERSON:      (0.80, 0.15),
    GOAL:        (0.50, 0.30),
    BACKGROUND:  (0.40, 0.40),
}
SMOOTHING_RESET_GAP = 0.5   # seconds without frames before the history is discarded

# ---------------------------------------------------------------------------
# Palettes (hex RGB)
# ---------------------------------------------------------------------------
PALETTES = {
    'okabe_ito': {
        'floor': '#0072B2', 'obstacle': '#8C8C8C', 'person': '#D55E00', 'goal': '#F0E442'},
    'protanopia': {
        'floor': '#0072B2', 'obstacle': '#8C8C8C', 'person': '#E69F00', 'goal': '#F0E442'},
    'deuteranopia': {
        'floor': '#0072B2', 'obstacle': '#8C8C8C', 'person': '#D55E00', 'goal': '#F0E442'},
    'tritanopia': {
        'floor': '#004A75', 'obstacle': '#8C8C8C', 'person': '#D55E00', 'goal': '#F0E442'},
    'grayscale': {
        'floor': '#000000', 'obstacle': '#6E6E6E', 'person': '#FFFFFF', 'goal': '#BEBEBE'},
}
COLOR_PALETTES = [name for name in PALETTES if name != 'grayscale']

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DEFAULT_SETTINGS = {
    'mode': 'color',
    'palette': 'okabe_ito',
    'overlay_strength': 0.6,
    'background_dim': 0.6,
    'icon_size': 25,
    'outline_thickness': 4,
    'hatch_spacing': 16,
    'hatch_width': 2,
    'show_icons': True,
    'show_legend': False,
    'smoothing': True,
    'custom_floor': '#0072B2',
    'custom_obstacle': '#8C8C8C',
    'custom_person': '#D55E00',
    'custom_goal': '#F0E442',
}
INT_RANGES = {'icon_size': (8, 200), 'outline_thickness': (1, 30),
              'hatch_spacing': (4, 100), 'hatch_width': (1, 20)}
BOOL_SETTINGS = ('show_icons', 'show_legend', 'smoothing')


def hex_to_bgr(hex_str):
    """'#RRGGBB' -> (B, G, R) ints."""
    h = str(hex_str).strip().lstrip('#')
    if len(h) != 6:
        raise ValueError(f'Invalid color {hex_str!r}; use #RRGGBB')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def validate_setting(name, value):
    if name == 'mode':
        value = str(value).lower()
        if value not in ('color', 'grayscale'):
            raise ValueError("mode must be 'color' or 'grayscale'")
    elif name == 'palette':
        value = str(value).lower()
        if value not in COLOR_PALETTES + ['custom']:
            raise ValueError(f'palette must be one of {COLOR_PALETTES + ["custom"]}')
    elif name in ('overlay_strength', 'background_dim'):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f'{name} must be between 0 and 1')
    elif name in INT_RANGES:
        lo, hi = INT_RANGES[name]
        value = int(value)
        if not lo <= value <= hi:
            raise ValueError(f'{name} must be between {lo} and {hi}')
    elif name in BOOL_SETTINGS:
        if isinstance(value, str):
            value = value.strip().lower() in ('true', '1', 'yes', 'on')
        value = bool(value)
    elif name.startswith('custom_'):
        value = str(value)
        hex_to_bgr(value)
    else:
        raise ValueError(f'Unknown setting: {name}')
    return value


def load_profile(path):
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    flat = {}
    for key, value in data.items():
        if key == 'meta':
            continue
        if key == 'custom_colors' and isinstance(value, dict):
            for cat_name, hex_str in value.items():
                flat[f'custom_{cat_name}'] = hex_str
        else:
            flat[key] = value
    settings = {}
    for key, value in flat.items():
        if key not in DEFAULT_SETTINGS:
            continue
        try:
            settings[key] = validate_setting(key, value)
        except (ValueError, TypeError) as e:
            print(f'[warn] Profile: {e}; using default')
    return settings


def active_colors(s):
    if s['mode'] == 'grayscale':
        pal = PALETTES['grayscale']
    elif s['palette'] == 'custom':
        pal = {k: s[f'custom_{k}'] for k in CATEGORY_KEYS}
    else:
        pal = PALETTES[s['palette']]
    return {k: hex_to_bgr(pal[k]) for k in CATEGORY_KEYS}


def build_category_lut(id2label):
    name_to_id = {str(v).strip().lower(): int(k) for k, v in id2label.items()}
    lut = np.full(len(id2label), OBSTACLE, dtype=np.uint8)
    for category, names in CATEGORY_LABELS.items():
        for name in names:
            idx = name_to_id.get(name)
            if idx is None:
                continue
            lut[idx] = category
    return lut


def build_category_matrix(lut, device):
    n = len(lut)
    m = torch.zeros(NUM_CATEGORIES, n, device=device)
    m[torch.as_tensor(lut.astype(np.int64), device=device), torch.arange(n, device=device)] = 1.0
    return m


class CategorySmoother:
    def __init__(self, device):
        rise = [SMOOTHING_RATES[c][0] for c in range(NUM_CATEGORIES)]
        fall = [SMOOTHING_RATES[c][1] for c in range(NUM_CATEGORIES)]
        self.rise = torch.tensor(rise, device=device).view(-1, 1, 1)
        self.fall = torch.tensor(fall, device=device).view(-1, 1, 1)
        self.state = None
        self.last_time = 0.0

    def reset(self):
        self.state = None

    def update(self, probs):
        now = time.time()
        stale = now - self.last_time > SMOOTHING_RESET_GAP
        self.last_time = now
        if self.state is None or stale or self.state.shape != probs.shape:
            self.state = probs.clone()
            return self.state
        rate = torch.where(probs > self.state, self.rise, self.fall)
        self.state = self.state + rate * (probs - self.state)
        return self.state


@lru_cache(maxsize=8)
def hatch_mask(h, w, spacing, width):
    width = max(1, min(width, spacing - 2))
    yy, xx = np.indices((h, w))
    mask = ((xx + yy) % spacing) < width
    mask.setflags(write=False)
    return mask


def hatch_color(bgr):
    c = np.array(bgr, dtype=np.float32)
    lum = 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2]
    return c * 0.45 if lum > 100 else c + (255 - c) * 0.55


def find_blobs(mask, min_area):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) >= min_area]


_icon_memory = {}


def blob_center(contour, mask, r, prev_centers=()):
    h, w = mask.shape
    x, y, bw, bh = cv2.boundingRect(contour)
    region = np.zeros((bh + 2, bw + 2), np.uint8)
    cv2.drawContours(region, [contour], -1, 1, -1, offset=(1 - x, 1 - y))
    region[1:-1, 1:-1] &= mask[y:y + bh, x:x + bw]
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    _, max_dist, _, (px, py) = cv2.minMaxLoc(dist)
    for qx, qy in prev_centers:
        lx, ly = qx - x + 1, qy - y + 1
        if (0 <= ly < dist.shape[0] and 0 <= lx < dist.shape[1]
                and dist[ly, lx] >= STICKY_RATIO * max_dist):
            px, py = lx, ly
            break
    pad = r + 3
    return (int(np.clip(x - 1 + px, pad, max(pad, w - pad))),
            int(np.clip(y - 1 + py, pad, max(pad, h - pad))))


def draw_badge(img, center, r):
    cv2.circle(img, center, r, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, center, r, (255, 255, 255), max(2, r // 8), cv2.LINE_AA)


def draw_person_icon(img, center, r, color):
    x, y = center
    cv2.circle(img, (x, int(y - 0.32 * r)), max(1, int(0.22 * r)), color, -1, cv2.LINE_AA)
    cv2.ellipse(img, (x, int(y + 0.58 * r)), (max(1, int(0.46 * r)), max(1, int(0.5 * r))),
                0, 180, 360, color, -1, cv2.LINE_AA)


def draw_goal_icon(img, center, r, color):
    for frac, col in ((0.80, color), (0.55, (0, 0, 0)), (0.30, color)):
        cv2.circle(img, center, max(1, int(frac * r)), col, -1, cv2.LINE_AA)


def draw_legend(img, colors, s):
    h, w = img.shape[:2]
    scale = s['icon_size'] / 28.0
    row = int(34 * scale)
    pad = max(4, int(8 * scale))
    sw = row - pad
    font, fs, ft = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, max(1, int(round(2 * scale)))
    items = (('Floor', 'floor'), ('Obstacle', 'obstacle'), ('Person', 'person'), ('Goal', 'goal'))
    text_w = max(cv2.getTextSize(t, font, fs, ft)[0][0] for t, _ in items)
    box_w = pad * 3 + sw + text_w
    box_h = pad + len(items) * row
    x0, y0 = pad, pad
    if x0 + box_w >= w or y0 + box_h >= h:
        return

    cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
    cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), (255, 255, 255), 2)

    for i, (text, key) in enumerate(items):
        color = tuple(int(v) for v in colors[key])
        sx, sy = x0 + pad, y0 + pad + i * row
        if key in ('person', 'goal') and s['show_icons']:
            center, r = (sx + sw // 2, sy + sw // 2), sw // 2
            draw_badge(img, center, r)
            (draw_person_icon if key == 'person' else draw_goal_icon)(img, center, r, color)
        else:
            swatch = np.empty((sw, sw, 3), dtype=np.uint8)
            swatch[:] = color
            if key == 'obstacle':
                spacing = max(4, sw // 3)
                swatch[hatch_mask(sw, sw, spacing, s['hatch_width'])] = hatch_color(colors['obstacle'])
            img[sy:sy + sw, sx:sx + sw] = swatch
            cv2.rectangle(img, (sx, sy), (sx + sw, sy + sw), (255, 255, 255), 1)
        text_h = cv2.getTextSize(text, font, fs, ft)[0][1]
        cv2.putText(img, text, (sx + sw + pad, sy + (sw + text_h) // 2),
                    font, fs, (255, 255, 255), ft, cv2.LINE_AA)


def render(bgr, cat, s):
    h, w = cat.shape
    colors = active_colors(s)
    if s['mode'] == 'grayscale':
        bgr = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = bgr.astype(np.float32)

    a = s['overlay_strength']
    fill_lut = np.array([colors[k] for k in CATEGORY_KEYS] + [(0, 0, 0)], dtype=np.float32)
    fg = cat != BACKGROUND
    out[fg] = out[fg] * (1 - a) + fill_lut[cat[fg]] * a
    out[~fg] *= 1.0 - s['background_dim']

    hatch = (cat == OBSTACLE) & hatch_mask(h, w, s['hatch_spacing'], s['hatch_width'])
    out[hatch] = out[hatch] * (1 - a) + hatch_color(colors['obstacle']) * a
    out = np.clip(out, 0, 255).astype(np.uint8)

    min_area = MIN_BLOB_FRACTION * h * w
    t, r = s['outline_thickness'], s['icon_size']
    for category, key, draw_icon in ((GOAL, 'goal', draw_goal_icon),
                                     (PERSON, 'person', draw_person_icon)):
        prev_centers = _icon_memory.get(category, [])
        _icon_memory[category] = []
        blob_mask = (cat == category).astype(np.uint8)
        contours = find_blobs(blob_mask, min_area)
        if not contours:
            continue
        color = tuple(int(v) for v in colors[key])
        cv2.drawContours(out, contours, -1, (0, 0, 0), t + 4, cv2.LINE_AA)
        cv2.drawContours(out, contours, -1, color, t, cv2.LINE_AA)
        if not s['show_icons']:
            continue

        kept = np.zeros_like(blob_mask)
        cv2.drawContours(kept, contours, -1, 1, -1)
        kept &= blob_mask
        merged = cv2.dilate(kept, MERGE_KERNEL)
        groups, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for g in groups:
            center = blob_center(g, kept, r, prev_centers)
            _icon_memory[category].append(center)
            draw_badge(out, center, r)
            draw_icon(out, center, r, color)

    if s['show_legend']:
        draw_legend(out, colors, s)
    return out


# ---------------------------------------------------------------------------
# ROS 1 Node
# ---------------------------------------------------------------------------
def main():
    rospy.init_node('segformer_detector', anonymous=False)

    profile_path = rospy.get_param('~profile_path', '')
    model_name = rospy.get_param('~model_name', MODEL_NAME)

    settings = dict(DEFAULT_SETTINGS)
    if profile_path:
        try:
            settings.update(load_profile(profile_path))
            print(f'Loaded profile: {profile_path}')
        except (OSError, yaml.YAMLError) as e:
            print(f'[warn] Could not read profile {profile_path}: {e}; using defaults')

    for name in settings:
        if rospy.has_param('~' + name):
            val = rospy.get_param('~' + name)
            try:
                settings[name] = validate_setting(name, val)
            except (ValueError, TypeError) as e:
                print(f'[warn] {e}; keeping default')

    settings_lock = threading.Lock()
    print('Settings: ' + ', '.join(f'{k}={v}' for k, v in settings.items()))

    # ---- Model ----
    print(f'Loading SegFormer model: {model_name}')
    processor = SegformerImageProcessor.from_pretrained(model_name)
    model = SegformerForSemanticSegmentation.from_pretrained(model_name)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.eval()
    print(f'SegFormer loaded on {device}')

    lut = build_category_lut(model.config.id2label)
    class_to_category = build_category_matrix(lut, device)
    smoother = CategorySmoother(device)
    bridge = CvBridge()

    # ---- State ----
    latest_rgb = [None]
    new_frame = [False]
    processing = [False]
    lock = threading.Lock()
    stats = {'frames': 0, 'time': 0.0}

    segmented_pub = rospy.Publisher('/segformer/segmented_image', Image, queue_size=10)

    def rgb_cb(msg):
        with lock:
            latest_rgb[0] = msg
            new_frame[0] = True

    rospy.Subscriber(RGB_TOPIC, RGB_MSG_TYPE, rgb_cb, queue_size=1)
    print(f'Subscribed to: {RGB_TOPIC}')

    def process_timer(_event):
        if processing[0]:
            return
        processing[0] = True
        try:
            with lock:
                if latest_rgb[0] is None or not new_frame[0]:
                    return
                rgb_msg = latest_rgb[0]
                new_frame[0] = False
            with settings_lock:
                s = dict(settings)

            start = time.time()
            try:
                if isinstance(rgb_msg, CompressedImage):
                    bgr = cv2.imdecode(np.frombuffer(rgb_msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError("Could not decode compressed image")
                else:
                    bgr = bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            except (ValueError, CvBridgeError) as e:
                print(f'[warn] {e}')
                return
            h, w = bgr.shape[:2]

            inputs = processor(images=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                               return_tensors='pt').to(device)
            with torch.no_grad():
                logits = model(**inputs).logits
                probs = logits.softmax(dim=1)[0]
                cat_scores = torch.einsum('kc,chw->khw', class_to_category, probs)

                if s['smoothing']:
                    cat_scores = smoother.update(cat_scores)
                else:
                    smoother.reset()

                cat_scores = torch.nn.functional.interpolate(
                    cat_scores[None], size=(h, w), mode='bilinear', align_corners=False)[0]
                cat = cat_scores.argmax(dim=0).to(torch.uint8).cpu().numpy()

            out = render(bgr, cat, s)
            
            out_msg = bridge.cv2_to_imgmsg(out, encoding='bgr8')
            out_msg.header = rgb_msg.header
            segmented_pub.publish(out_msg)

            stats['frames'] += 1
            stats['time'] += time.time() - start
            if stats['frames'] % 20 == 0:
                avg = stats['time'] / 20
                print(f'{avg * 1000:.0f} ms/frame | {1 / avg:.1f} fps | '
                      f'mode={s["mode"]} palette={s["palette"]}')
                stats['time'] = 0.0
        finally:
            processing[0] = False

    rospy.Timer(rospy.Duration(0.05), process_timer)

    print('Waiting for frames...')
    rospy.spin()


if __name__ == '__main__':
    main()
