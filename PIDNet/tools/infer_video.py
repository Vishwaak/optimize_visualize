"""Run a PIDNet ADE20K checkpoint live on an Intel RealSense colour stream.

Shows the prediction overlay in a window, optionally records it, and writes
timing + class coverage stats when you quit.

Run from the PIDNet repo root (needs tools/_init_paths.py and tools/eval_20k.py):

    python tools/infer_video.py
    python tools/infer_video.py --weights best_snapshot.pt --ema 0.6
    python tools/infer_video.py --record --side-by-side
    python tools/infer_video.py --headless --record --max-seconds 60

Keys (in the window):
    q / Esc   quit
    s         save a snapshot (frame, overlay, 150-class mask) to --out
    r         start / stop recording

Writes to --out (default output/realsense/<time>/), only if something is saved:
    overlay.mp4         (with --record or after pressing r)
    snap_XXXX_*.png     (after pressing s)
    summary.json        timing (mean / p50 / p95 ms) and average class coverage

Requires: pip install pyrealsense2
"""
import argparse
import collections
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    import pyrealsense2 as rs
except ImportError:
    raise SystemExit('pyrealsense2 not found: pip install pyrealsense2')

import _init_paths  # noqa: F401
from eval_20k import (CLASS_NAMES, FOCUS_COLORS, MEAN, STD, focus_matrix,
                      load_model)

WINDOW = 'PIDNet RealSense'


def parse_args():
    p = argparse.ArgumentParser(description='PIDNet live inference on a RealSense camera')
    p.add_argument('--weights', default='pretrained_models/custom/best.pt')
    p.add_argument('--model', default='pidnet_large')
    p.add_argument('--out', default=None)
    # camera
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--fps', type=int, default=30,
                   help='camera fps (also used for the recording). D455 colour: 60 at 640x480, '
                        'higher only at lower resolutions; check with rs-enumerate-devices')
    p.add_argument('--serial', default=None, help='camera serial if more than one is plugged in')
    p.add_argument('--warmup', type=int, default=30,
                   help='frames to drop at start while auto exposure settles')
    p.add_argument('--exposure', type=float, default=0,
                   help='manual colour exposure in microseconds, 0 = auto. Must be under '
                        '1e6/fps (e.g. < 16600 for 60 fps) or the camera cannot hold the frame rate')
    # speed
    p.add_argument('--no-fp16', action='store_true', help='run the model in fp32 (slower)')
    p.add_argument('--compile', action='store_true',
                   help='torch.compile the model (first ~30 s are slow while it compiles)')
    # model / display
    p.add_argument('--long-side', type=int, default=0,
                   help='resize so the long side is this before the model, 0 = camera resolution')
    p.add_argument('--ema', type=float, default=0.0,
                   help='temporal smoothing of class probabilities, 0 = off, '
                        'e.g. 0.6 keeps 60%% of the previous frame (less flicker, slight lag)')
    p.add_argument('--hold', type=float, default=0.1,
                   help='hysteresis against flicker: a pixel only changes class when the new class '
                        'beats its current class by this much probability, 0 = off. '
                        'Unlike --ema it adds no lag for confident changes')
    p.add_argument('--alpha', type=float, default=0.5, help='overlay opacity')
    p.add_argument('--side-by-side', action='store_true',
                   help='show frame and colour mask next to each other instead of blended')
    p.add_argument('--record', action='store_true', help='start recording immediately')
    p.add_argument('--headless', action='store_true', help='no window (e.g. over ssh); stop with Ctrl+C')
    p.add_argument('--max-seconds', type=float, default=0, help='stop after this long, 0 = run until quit')
    return p.parse_args()


def start_camera(args):
    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        raise SystemExit('No RealSense camera found (check the USB 3 cable / port)')
    pipe, cfg = rs.pipeline(), rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    try:
        profile = pipe.start(cfg)
    except RuntimeError as e:
        raise SystemExit('Could not start colour stream {}x{}@{}: {}'.format(
            args.width, args.height, args.fps, e))
    dev = profile.get_device()
    print('Camera: {} (serial {}), colour {}x{} @ {} fps'.format(
        dev.get_info(rs.camera_info.name), dev.get_info(rs.camera_info.serial_number),
        args.width, args.height, args.fps))

    # With auto exposure "priority" on (the default), the camera lowers its frame rate
    # in dim light to expose longer. Turning it off holds the requested fps (darker image).
    sensor = dev.first_color_sensor()
    if sensor.supports(rs.option.auto_exposure_priority):
        sensor.set_option(rs.option.auto_exposure_priority, 0)
    if args.exposure > 0:
        sensor.set_option(rs.option.enable_auto_exposure, 0)
        sensor.set_option(rs.option.exposure, args.exposure)
        print('Manual exposure {:.0f} us'.format(args.exposure))
    if args.exposure > 1e6 / args.fps:
        print('WARNING: exposure {:.0f} us is longer than one frame at {} fps'.format(args.exposure, args.fps))
    for _ in range(args.warmup):
        pipe.wait_for_frames(5000)
    return pipe


def _panel(img, x0, y0, x1, y1):
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (roi * 0.35).astype(np.uint8)          # darken behind text


def draw_legend(img, names, status, recording):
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
    if recording:
        cv2.circle(img, (img.shape[1] - 20, 20), 8, (0, 0, 255), -1)
    return img


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cuda = device.type == 'cuda'
    if cuda:
        torch.backends.cudnn.benchmark = True
    else:
        print('WARNING: no CUDA device, running on CPU (expect low fps)')

    if args.out is None:
        args.out = os.path.join('output', 'realsense', time.strftime('%Y%m%d-%H%M%S'))

    model = load_model(args.model, args.weights, device)
    model.eval()
    fp16 = cuda and not args.no_fp16
    if cuda:
        model = model.to(memory_format=torch.channels_last)
    if args.compile:
        model = torch.compile(model, mode='max-autotune')
    names, gid, _ = focus_matrix(np.zeros((len(CLASS_NAMES),) * 2))
    color_lut = np.array([FOCUS_COLORS[names[g]] for g in gid], np.uint8)   # 150 x 3
    gid_t = torch.as_tensor(gid, device=device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    pipe = start_camera(args)
    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    writer, recording = None, args.record
    ema = None
    prev_pred = None
    recent_ms = collections.deque(maxlen=1000)       # for p50 / p95 without unbounded growth
    ms_sum, ms_n = 0.0, 0
    cover_sum = np.zeros(len(names))
    n_frames, n_snaps = 0, 0
    loop_fps, t_prev = 0.0, None
    t_start = time.time()
    nh = nw = 0
    print('Running {} on {}. {}'.format(
        args.weights, device, 'Ctrl+C to stop.' if args.headless else 'q/Esc quit, s snapshot, r record.'))

    try:
        with torch.no_grad():
            while True:
                if args.max_seconds and time.time() - t_start > args.max_seconds:
                    break
                fs = pipe.wait_for_frames(5000)
                cf = fs.get_color_frame()
                if not cf:
                    continue
                frame = np.asanyarray(cf.get_data())                  # BGR, H x W x 3

                h, w = frame.shape[:2]
                if args.long_side > 0:
                    s = args.long_side / float(max(h, w))
                    nh, nw = int(h * s + 0.5), int(w * s + 0.5)
                    if (nh, nw) != (h, w):
                        frame = cv2.resize(frame, (nw, nh),
                                           interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                else:
                    nh, nw = h, w

                x = torch.from_numpy(frame).to(device)[:, :, [2, 1, 0]]      # BGR -> RGB
                x = x.permute(2, 0, 1)[None].float().div_(255).sub_(mean).div_(std)
                x = F.pad(x, (0, (-nw) % 8, 0, (-nh) % 8))
                if cuda:
                    x = x.contiguous(memory_format=torch.channels_last)

                if cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast('cuda', dtype=torch.float16, enabled=fp16):
                    logits = model(x)
                if cuda:
                    torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000
                if n_frames >= (30 if args.compile else 5):   # skip cudnn autotune / compile frames
                    recent_ms.append(ms)
                    ms_sum += ms
                    ms_n += 1

                # Upsample the 1/8-res output to full size, then argmax. Without EMA we can
                # skip the softmax (argmax of logits == argmax of probabilities), which saves
                # a 150-channel full-res pass.
                if args.ema > 0 or args.hold > 0:
                    out = logits.float().softmax(1)          # cheap here: still at 1/8 resolution
                    if args.ema > 0:
                        ema = out if ema is None else args.ema * ema + (1 - args.ema) * out
                        out = ema
                else:
                    out = logits
                out = F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)
                out = out[..., :nh, :nw]
                if args.hold > 0 and prev_pred is not None and prev_pred.shape == out.shape[-2:]:
                    # give each pixel's previous class a head start of `hold` probability
                    idx = prev_pred[None, None]
                    out.scatter_(1, idx, out.gather(1, idx) + args.hold)
                pred = out.argmax(1)[0]                                       # 150-class ids
                prev_pred = pred

                focus = gid_t[pred]
                frac = torch.bincount(focus.flatten(), minlength=len(names)).float() / focus.numel()
                cover_sum += frac.cpu().numpy()
                n_frames += 1

                # loop rate (camera + model + drawing), smoothed
                now = time.perf_counter()
                if t_prev is not None:
                    inst = 1.0 / max(now - t_prev, 1e-6)
                    loop_fps = inst if loop_fps == 0 else 0.9 * loop_fps + 0.1 * inst
                t_prev = now

                p = pred.byte().cpu().numpy()
                color = color_lut[p]
                status = 'model {:.1f} ms | loop {:.0f} fps'.format(ms, loop_fps)
                if args.side_by_side:
                    vis = np.concatenate([frame, draw_legend(color.copy(), names, status, recording)], axis=1)
                else:
                    vis = cv2.addWeighted(frame, 1 - args.alpha, color, args.alpha, 0)
                    vis = draw_legend(vis, names, status, recording)

                if recording:
                    if writer is None:
                        os.makedirs(args.out, exist_ok=True)
                        path = os.path.join(args.out, 'overlay.mp4')
                        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'),
                                                 float(args.fps), (vis.shape[1], vis.shape[0]))
                        print('Recording to', os.path.abspath(path))
                    writer.write(vis)

                if args.headless:
                    if n_frames % 100 == 0:
                        print('  frame {}  model {:.1f} ms  loop {:.0f} fps'.format(
                            n_frames, np.mean(list(recent_ms)[-100:]) if recent_ms else ms, loop_fps))
                    continue

                cv2.imshow(WINDOW, vis)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord('q'), 27):
                    break
                if k == ord('s'):
                    os.makedirs(args.out, exist_ok=True)
                    base = os.path.join(args.out, 'snap_{:04d}'.format(n_snaps))
                    cv2.imwrite(base + '_frame.png', frame)
                    cv2.imwrite(base + '_overlay.png', vis)
                    Image.fromarray(p + 1).save(base + '_mask.png')           # ADE format 1..150
                    print('Saved', os.path.abspath(base) + '_*.png')
                    n_snaps += 1
                if k == ord('r'):
                    recording = not recording
                    print('Recording', 'on' if recording else 'paused')
                try:                              # window closed with the X button
                    prop = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
                    if 0 <= prop < 1:
                        break
                except cv2.error:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if n_frames == 0:
        raise SystemExit('No frames were processed')

    elapsed = time.time() - t_start
    t = np.array(recent_ms) if recent_ms else np.array([ms])
    mean_ms = ms_sum / ms_n if ms_n else float(t.mean())
    cover = 100 * cover_sum / n_frames
    summary = {
        'weights': os.path.abspath(args.weights),
        'camera': '{}x{}@{}'.format(args.width, args.height, args.fps),
        'frames': n_frames,
        'seconds': round(elapsed, 1),
        'processed_size_hw': [nh, nw],
        'ema': args.ema,
        'device': torch.cuda.get_device_name(0) if cuda else 'cpu',
        'model_ms_mean': round(mean_ms, 2),
        'model_ms_p50_last1000': round(float(np.percentile(t, 50)), 2),
        'model_ms_p95_last1000': round(float(np.percentile(t, 95)), 2),
        'model_fps': round(1000.0 / mean_ms, 1),
        'end_to_end_fps': round(n_frames / elapsed, 1),
        'avg_coverage_pct': {nm: round(float(c), 2) for nm, c in zip(names, cover)},
    }

    print('\n{} frames in {:.0f} s at {}x{}'.format(n_frames, elapsed, nw, nh))
    print('model: {:.1f} ms mean, {:.1f} ms p95  ->  {:.0f} fps   (end to end incl. camera: {} fps)'.format(
        mean_ms, summary['model_ms_p95_last1000'], summary['model_fps'], summary['end_to_end_fps']))
    print('average coverage: ' + ', '.join('{} {:.1f}%'.format(k, v)
                                          for k, v in summary['avg_coverage_pct'].items()))
    if writer is not None and summary['end_to_end_fps'] < 0.9 * args.fps:
        print('NOTE: loop ran slower than the camera, so overlay.mp4 (written at {} fps) '
              'plays back faster than real time.'.format(args.fps))

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('Saved to', os.path.abspath(args.out))


if __name__ == '__main__':
    main()