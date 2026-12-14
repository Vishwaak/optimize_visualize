#!/usr/bin/env python3
"""
Calibration app for ROS 1 segformer accessible nodes.

Shows a sample scene rendered exactly as the robot view will look, with
labeled controls for display mode, palette, custom colors, and sizes.
Each participant gets a profile saved as <profiles dir>/<participant ID>.yaml.

Usage:
  python3 segformer_cali_v1.py                         # grab a frame from the ROS 1 camera topic
  python3 segformer_cali_v1.py --image sample.jpg     # use a saved image
  python3 segformer_cali_v1.py --id P01               # open (or start) participant P01
  python3 segformer_cali_v1.py --preview-width 1200   # make the preview window/image bigger

Use a saved profile on the robot node:
  rosrun your_package segformer_accessible.py _profile_path:=profiles/P01.yaml

Requirements: python3-tk, Pillow, rospy, cv_bridge, sensor_msgs.
"""
import argparse
import datetime
import re
import time
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
import yaml
from PIL import Image as PILImage, ImageTk
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

import segformer_B2_V5 as sa  # Assumes your helper settings & render logic file

# Optional color blindness simulation, for checking the palettes
try:
    from daltonlens import simulate
    SIMULATOR = simulate.Simulator_Brettel1997()
    DEFICIENCIES = {
        'protanopia':   simulate.Deficiency.PROTAN,
        'deuteranopia': simulate.Deficiency.DEUTAN,
        'tritanopia':   simulate.Deficiency.TRITAN,
    }
except ImportError:
    SIMULATOR = None
    DEFICIENCIES = {}

# Candidate colors for custom palettes: Okabe-Ito colors plus black, gray, white
SWATCHES = ['#0072B2', '#56B4E9', '#009E73', '#E69F00', '#D55E00',
            '#CC79A7', '#F0E442', '#000000', '#8C8C8C', '#FFFFFF']

CATEGORY_NAMES = {'floor': 'Floor (drive)', 'obstacle': 'Obstacle', 'person': 'Person', 'goal': 'Goal'}

PALETTE_LABELS = [
    ('okabe_ito',    'Standard (Okabe-Ito)'),
    ('protanopia',   'Red-weak (protanopia)'),
    ('deuteranopia', 'Green-weak (deuteranopia)'),
    ('tritanopia',   'Blue-weak (tritanopia)'),
    ('custom',       'Custom colors (set in the list below)'),
]

SLIDERS = [
    ('overlay_strength', 'Overlay strength (%)',
     'How strongly the colors cover the camera image. 100 = flat colors, no photo.',
     0, 100, lambda v: v / 100, lambda s: round(s * 100)),
    ('background_dim', 'Ceiling dimming (%)',
     'How dark the ceiling and sky become. 100 = black.',
     0, 100, lambda v: v / 100, lambda s: round(s * 100)),
    ('icon_size', 'Symbol size (pixels)',
     'Size of the person and goal symbols.',
     8, 120, int, int),
    ('outline_thickness', 'Outline thickness (pixels)',
     'Width of the outline drawn around people and the goal.',
     1, 30, int, int),
    ('hatch_spacing', 'Obstacle stripe spacing (pixels)',
     'Distance between the diagonal stripes on obstacles. Larger = fewer stripes.',
     4, 60, int, int),
    ('hatch_width', 'Obstacle stripe thickness (pixels)',
     'How thick the diagonal stripes on obstacles are. Stays thinner than the gaps.',
     1, 20, int, int),
]

BOOL_KEYS = ('show_icons', 'show_legend', 'smoothing')
ID_PATTERN = re.compile(r'^[A-Za-z0-9_-]{1,40}$')


# ---------------------------------------------------------------------------
# ROS 1 Camera and segmentation
# ---------------------------------------------------------------------------
def grab_frame(timeout=10.0):
    """Grab one frame from the ROS 1 robot camera topic."""
    import rospy
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge, CvBridgeError

    received = []
    
    def callback(msg):
        received.append(msg)

    # Initialize a temporary node if not already initialized
    if not rospy.core.is_initialized():
        rospy.init_node('calibration_frame_grabber', anonymous=True)

    bridge = CvBridge()
    sub = rospy.Subscriber(sa.RGB_TOPIC, Image, callback, queue_size=1)
    print(f'Waiting for a frame on ROS 1 topic {sa.RGB_TOPIC}...')
    
    deadline = time.time() + timeout
    rate = rospy.Rate(20) # 20 Hz polling
    
    while not received and time.time() < deadline and not rospy.is_shutdown():
        rate.sleep()
        
    sub.unregister() # Clean up subscription
    
    if not received:
        raise RuntimeError(f'No image received on {sa.RGB_TOPIC} within {timeout:.0f} s')
    
    try:
        # Convert ROS Image message to OpenCV BGR matrix
        return bridge.imgmsg_to_cv2(received[-1], desired_encoding='bgr8')
    except CvBridgeError as e:
        raise RuntimeError(f'CvBridge failed to decode image: {e}')


def segment(bgr, processor, model, device, class_to_category):
    """Run SegFormer once and return the category map."""
    h, w = bgr.shape[:2]
    inputs = processor(images=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                       return_tensors='pt').to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = logits.softmax(dim=1)[0]
        cat_scores = torch.einsum('kc,chw->khw', class_to_category, probs)
        cat_scores = torch.nn.functional.interpolate(
            cat_scores[None], size=(h, w), mode='bilinear', align_corners=False)[0]
        return cat_scores.argmax(dim=0).to(torch.uint8).cpu().numpy()


def simulate_view(bgr, deficiency):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    sim = SIMULATOR.simulate_cvd(rgb, DEFICIENCIES[deficiency], severity=1.0)
    return cv2.cvtColor(np.clip(sim, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Profile files (Maintains compatibility)
# ---------------------------------------------------------------------------
def read_profile(path):
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    meta = data.pop('meta', {}) or {}
    flat = {}
    for key, value in data.items():
        if key == 'custom_colors' and isinstance(value, dict):
            for cat_name, hex_str in value.items():
                flat[f'custom_{cat_name}'] = hex_str
        else:
            flat[key] = value
    settings = dict(sa.DEFAULT_SETTINGS)
    for key, value in flat.items():
        if key not in sa.DEFAULT_SETTINGS:
            continue
        try:
            settings[key] = sa.validate_setting(key, value)
        except (ValueError, TypeError) as e:
            print(f'[warn] {path}: {e}; using default')
    return settings, meta


def write_profile(path, settings, meta):
    data = {'meta': meta}
    data.update({k: settings[k] for k in sa.DEFAULT_SETTINGS if not k.startswith('custom_')})
    data['custom_colors'] = {k: settings[f'custom_{k}'] for k in sa.CATEGORY_KEYS}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)


# ---------------------------------------------------------------------------
# App UI Class (Unchanged layout logic, accepts bigger preview windows)
# ---------------------------------------------------------------------------
class CalibrationApp:
    def __init__(self, root, args, frame, segment_fn):
        self.root = root
        self.args = args
        self.frame = frame
        self.segment_fn = segment_fn
        self.cat = segment_fn(frame)
        self.profiles_dir = Path(args.profiles_dir)
        self.meta = {}
        self.render_pending = False
        self.photo = None
        self.swatch_labels = {}

        self.bold = tkfont.nametofont('TkDefaultFont').copy()
        self.bold.configure(weight='bold')

        self.vars = {
            'mode': tk.StringVar(),
            'palette': tk.StringVar(),
        }
        for key in BOOL_KEYS:
            self.vars[key] = tk.BooleanVar()
        for key, *_ in SLIDERS:
            self.vars[key] = tk.IntVar()
        for k in sa.CATEGORY_KEYS:
            self.vars[f'custom_{k}'] = tk.StringVar()
        self.id_var = tk.StringVar()
        self.notes_var = tk.StringVar()
        self.sim_var = tk.StringVar(value='none')
        self.status_var = tk.StringVar()

        self._build_ui()
        self.apply_settings(dict(sa.DEFAULT_SETTINGS))

        for var in list(self.vars.values()) + [self.sim_var]:
            var.trace_add('write', lambda *_: self.schedule_render())
        for k in sa.CATEGORY_KEYS:
            self.vars[f'custom_{k}'].trace_add('write', lambda *_, k=k: self.update_swatch(k))
        for k in sa.CATEGORY_KEYS:
            self.update_swatch(k)
        self.schedule_render()

    def _build_ui(self):
        self.root.title('Accessibility calibration (ROS 1)')
        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky='nsew')

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky='n')
        self.preview_label = ttk.Label(left)
        self.preview_label.pack()
        ttk.Label(left, textvariable=self.status_var, font=self.bold,
                  wraplength=self.args.preview_width).pack(anchor='w', pady=(6, 0))

        right = ttk.Frame(main, padding=(14, 0, 0, 0))
        right.grid(row=0, column=1, sticky='nsew')
        nb = ttk.Notebook(right)
        nb.pack(fill='both', expand=True)
        nb.add(self._participant_tab(nb), text='1. Participant')
        nb.add(self._colors_tab(nb), text='2. Colors')
        nb.add(self._display_tab(nb), text='3. Sizes & strength')
        nb.add(self._testing_tab(nb), text='4. Testing')

        bottom = ttk.Frame(right)
        bottom.pack(fill='x', pady=(10, 0))
        ttk.Button(bottom, text='Save profile', command=self.save).pack(side='right')
        ttk.Button(bottom, text='Reset to defaults', command=self.reset).pack(side='right', padx=8)

    def _participant_tab(self, parent):
        f = ttk.Frame(parent, padding=12)
        ttk.Label(f, text='Participant ID', font=self.bold).grid(row=0, column=0, sticky='w')
        ttk.Label(f, text='Use a code such as P01, not the person\'s name.',
                  foreground='gray').grid(row=1, column=0, columnspan=2, sticky='w')
        ttk.Entry(f, textvariable=self.id_var, width=20).grid(row=2, column=0, sticky='w', pady=(2, 12))

        ttk.Label(f, text='Load an existing profile', font=self.bold).grid(row=3, column=0, sticky='w')
        self.profile_box = ttk.Combobox(f, state='readonly', width=18,
                                        postcommand=self.refresh_profile_list)
        self.profile_box.grid(row=4, column=0, sticky='w', pady=(2, 12))
        ttk.Button(f, text='Load', command=self.load_selected).grid(row=4, column=1, sticky='w', padx=8)

        ttk.Label(f, text='Notes (optional)', font=self.bold).grid(row=5, column=0, sticky='w')
        ttk.Entry(f, textvariable=self.notes_var, width=48).grid(row=6, column=0, columnspan=2,
                                                                 sticky='we', pady=(2, 12))
        self.meta_label = ttk.Label(f, text='New profile', foreground='gray')
        self.meta_label.grid(row=7, column=0, columnspan=2, sticky='w')
        ttk.Label(f, text=f'Profiles are saved in: {self.profiles_dir.resolve()}',
                  foreground='gray', wraplength=440).grid(row=8, column=0, columnspan=2,
                                                         sticky='w', pady=(12, 0))
        return f

    def _colors_tab(self, parent):
        f = ttk.Frame(parent, padding=12)
        ttk.Label(f, text='Display mode', font=self.bold).grid(row=0, column=0, sticky='w')
        ttk.Radiobutton(f, text='Color', variable=self.vars['mode'],
                        value='color').grid(row=1, column=0, sticky='w')
        ttk.Radiobutton(f, text='High-contrast grayscale',
                        variable=self.vars['mode'], value='grayscale').grid(row=2, column=0, sticky='w')

        ttk.Label(f, text='Color palette', font=self.bold).grid(row=3, column=0, sticky='w', pady=(14, 0))
        row = 4
        for value, text in PALETTE_LABELS:
            ttk.Radiobutton(f, text=text, variable=self.vars['palette'],
                            value=value).grid(row=row, column=0, sticky='w')
            row += 1

        ttk.Label(f, text='Custom colors', font=self.bold).grid(row=row, column=0, sticky='w', pady=(14, 0))
        row += 2
        for k in sa.CATEGORY_KEYS:
            rf = ttk.Frame(f)
            rf.grid(row=row, column=0, sticky='w', pady=3)
            ttk.Label(rf, text=CATEGORY_NAMES[k], width=13).pack(side='left')
            current = tk.Label(rf, width=4, relief='solid', bd=1)
            current.pack(side='left', padx=(0, 10))
            self.swatch_labels[k] = current
            for hex_color in SWATCHES:
                tk.Button(rf, bg=hex_color, activebackground=hex_color, width=2, relief='raised',
                          command=lambda k=k, c=hex_color: self.set_custom_color(k, c)
                          ).pack(side='left', padx=1)
            ttk.Button(rf, text='Other...', command=lambda k=k: self.pick_color(k)).pack(side='left', padx=(8, 0))
            row += 1
        return f

    def _display_tab(self, parent):
        f = ttk.Frame(parent, padding=12)
        row = 0
        for key, label, description, lo, hi, _, _ in SLIDERS:
            ttk.Label(f, text=label, font=self.bold).grid(row=row, column=0, sticky='w',
                                                          pady=(10 if row else 0, 0))
            tk.Scale(f, from_=lo, to=hi, orient='horizontal', variable=self.vars[key],
                     length=420, showvalue=True).grid(row=row + 1, column=0, sticky='w')
            ttk.Label(f, text=description, foreground='gray', wraplength=440).grid(row=row + 2, column=0, sticky='w')
            row += 3
        ttk.Checkbutton(f, text='Show person and goal symbols (recommended)',
                        variable=self.vars['show_icons']).grid(row=row, column=0, sticky='w', pady=(14, 0))
        ttk.Checkbutton(f, text='Show legend (recommended)',
                        variable=self.vars['show_legend']).grid(row=row + 1, column=0, sticky='w')
        ttk.Checkbutton(f, text='Smoothing',
                        variable=self.vars['smoothing']).grid(row=row + 2, column=0, sticky='w')
        return f

    def _testing_tab(self, parent):
        f = ttk.Frame(parent, padding=12)
        ttk.Label(f, text='Simulate color blindness', font=self.bold).grid(row=0, column=0, sticky='w')
        if SIMULATOR is not None:
            ttk.Combobox(f, textvariable=self.sim_var, state='readonly', width=18,
                         values=['none', 'protanopia', 'deuteranopia', 'tritanopia']
                         ).grid(row=2, column=0, sticky='w', pady=(2, 14))
        else:
            ttk.Label(f, text='Not available. Install with: pip install daltonlens'
                      ).grid(row=2, column=0, sticky='w', pady=(2, 14))

        ttk.Label(f, text='Sample scene', font=self.bold).grid(row=3, column=0, sticky='w')
        bf = ttk.Frame(f)
        bf.grid(row=4, column=0, sticky='w', pady=(2, 14))
        ttk.Button(bf, text='Grab new camera frame', command=self.new_camera_frame).pack(side='left')
        ttk.Button(bf, text='Open image...', command=self.open_image).pack(side='left', padx=8)
        return f

    def current_settings(self):
        s = dict(sa.DEFAULT_SETTINGS)
        s['mode'] = self.vars['mode'].get()
        s['palette'] = self.vars['palette'].get()
        for key in BOOL_KEYS:
            s[key] = bool(self.vars[key].get())
        for key, _, _, lo, hi, to_setting, _ in SLIDERS:
            try:
                s[key] = to_setting(min(hi, max(lo, int(self.vars[key].get()))))
            except (tk.TclError, ValueError):
                pass
        for k in sa.CATEGORY_KEYS:
            name = f'custom_{k}'
            try:
                s[name] = sa.validate_setting(name, self.vars[name].get())
            except ValueError:
                s[name] = sa.DEFAULT_SETTINGS[name]
        return s

    def apply_settings(self, s):
        self.vars['mode'].set(s['mode'])
        self.vars['palette'].set(s['palette'])
        for key in BOOL_KEYS:
            self.vars[key].set(s[key])
        for key, _, _, _, _, _, to_slider in SLIDERS:
            self.vars[key].set(to_slider(s[key]))
        for k in sa.CATEGORY_KEYS:
            self.vars[f'custom_{k}'].set(s[f'custom_{k}'])

    def update_swatch(self, k):
        try:
            self.swatch_labels[k].configure(bg=self.vars[f'custom_{k}'].get())
        except tk.TclError:
            pass

    def set_custom_color(self, key, hex_color):
        palette = self.vars['palette'].get()
        if palette != 'custom':
            for k, value in sa.PALETTES.get(palette, {}).items():
                self.vars[f'custom_{k}'].set(value)
            self.vars['palette'].set('custom')
        self.vars['mode'].set('color')
        self.vars[f'custom_{key}'].set(hex_color.upper())

    def pick_color(self, key):
        _, hex_color = colorchooser.askcolor(color=self.vars[f'custom_{key}'].get(),
                                             title=f'Color for {CATEGORY_NAMES[key]}')
        if hex_color:
            self.set_custom_color(key, hex_color)

    def schedule_render(self):
        if not self.render_pending:
            self.render_pending = True
            self.root.after(40, self.render)

    def render(self):
        self.render_pending = False
        s = self.current_settings()
        img = sa.render(self.frame, self.cat, s)
        sim = self.sim_var.get()
        if sim != 'none' and SIMULATOR is not None:
            try:
                img = simulate_view(img, sim)
            except Exception as e:
                print(f'[warn] Simulation failed: {e}')
                sim = 'none'
        h, w = img.shape[:2]
        width = self.args.preview_width
        img = cv2.resize(img, (width, int(h * width / w)),
                         interpolation=cv2.INTER_AREA if width < w else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.preview_label.configure(image=self.photo)

        shown = ('High-contrast grayscale' if s['mode'] == 'grayscale'
                 else dict(PALETTE_LABELS)[s['palette']].split(' (set')[0])
        status = f'Showing: {shown}'
        if sim != 'none':
            status += f'     |     SIMULATING {sim.upper()}'
        self.status_var.set(status)

    def refresh_profile_list(self):
        ids = sorted(p.stem for p in self.profiles_dir.glob('*.yaml')) if self.profiles_dir.exists() else []
        self.profile_box['values'] = ids

    def load_selected(self):
        pid = self.profile_box.get()
        if not pid:
            messagebox.showinfo('Load profile', 'Choose a participant ID first.')
            return
        self.load_profile_file(self.profiles_dir / f'{pid}.yaml')

    def load_profile_file(self, path):
        try:
            settings, meta = read_profile(path)
        except (OSError, yaml.YAMLError) as e:
            messagebox.showerror('Could not load profile', str(e))
            return
        self.apply_settings(settings)
        self.meta = meta
        self.id_var.set(str(meta.get('participant_id', path.stem)))
        self.notes_var.set(str(meta.get('notes', '')))
        self.meta_label.configure(text=f'Loaded {path.name}')

    def reset(self):
        self.apply_settings(dict(sa.DEFAULT_SETTINGS))

    def save(self):
        pid = self.id_var.get().strip()
        if not ID_PATTERN.match(pid):
            messagebox.showerror('Participant ID needed', 'Enter a participant ID (e.g., P01).')
            return
        path = self.profiles_dir / f'{pid}.yaml'
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
        meta = {
            'participant_id': pid,
            'notes': self.notes_var.get().strip(),
            'model': self.args.model,
            'created': self.meta.get('created', now),
            'updated': now,
        }
        write_profile(path, self.current_settings(), meta)
        command = f'rosrun your_package segformer_accessible.py _profile_path:={path.resolve()}'
        messagebox.showinfo('Profile saved', f'Saved {path}\n\nTo use it on ROS 1 robot:\n{command}')

    def new_camera_frame(self):
        self.status_var.set('Waiting for ROS 1 camera frame...')
        self.root.update_idletasks()
        try:
            self.frame = grab_frame()
        except RuntimeError as e:
            messagebox.showerror('No camera frame', str(e))
            self.schedule_render()
            return
        self.cat = self.segment_fn(self.frame)
        self.schedule_render()

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp')])
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror('Could not open image', path)
            return
        self.frame = img
        self.cat = self.segment_fn(img)
        self.schedule_render()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Create or edit profile (ROS 1).')
    parser.add_argument('--image', help='Sample image')
    parser.add_argument('--id', help='Participant ID to open')
    parser.add_argument('--profiles-dir', default='profiles', help='Folder for profiles')
    parser.add_argument('--model', default=sa.MODEL_NAME, help='SegFormer model')
    parser.add_argument('--preview-width', type=int, default=1200, help='Preview width in pixels (bigger image!)')
    args = parser.parse_args()

    print(f'Loading SegFormer model: {args.model}')
    processor = SegformerImageProcessor.from_pretrained(args.model)
    model = SegformerForSemanticSegmentation.from_pretrained(args.model)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device).eval()
    
    lut = sa.build_category_lut(model.config.id2label)
    class_to_category = sa.build_category_matrix(lut, device)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f'Could not read image: {args.image}')
    else:
        try:
            frame = grab_frame()
        except RuntimeError as e:
            raise SystemExit(f'{e}\nUse --image sample.jpg if camera node isn’t running.')

    root = tk.Tk()
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont'):
        tkfont.nametofont(name).configure(size=12)

    app = CalibrationApp(root, args, frame,
                         lambda img: segment(img, processor, model, device, class_to_category))
    if args.id:
        path = Path(args.profiles_dir) / f'{args.id}.yaml'
        if path.exists():
            app.load_profile_file(path)
        else:
            app.id_var.set(args.id)
            
    root.mainloop()


if __name__ == '__main__':
    main()