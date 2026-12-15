"""Evaluate a PIDNet checkpoint on ADE20K val and save the results.

Run from the PIDNet repo root:

    python tools/eval_ade20k.py
    python tools/eval_ade20k.py --weights output/ade20k/pidnet_large_ade20k/best.pt \
                                --out output/ade20k/eval_best --vis 100

Predictions are made with the long side resized to --long-side (640 = D455
width) and upsampled back to each image's ORIGINAL resolution, so scores are
computed against the full-resolution annotations.

Writes to --out:
    summary.json          headline numbers + which weights were evaluated
    per_class_iou.csv     IoU / accuracy / GT pixel count for all 150 classes
    focus_iou.csv         floor / wall / ceiling / person / other, after
                          merging every other class into "other"
    focus_confusion.csv   5x5 confusion matrix, row-normalised (row = truth)
    confusion_150.npy     raw 150x150 pixel confusion matrix
    vis/*.jpg             image | ground truth | prediction, in the 5-class colours
    pred/*.png            (with --save-pred) raw predictions, ADE format (1..150)
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import _init_paths  # noqa: F401  (adds repo root to sys.path)
import models
from datasets.ade20k import CLASS_NAMES

# --- the classes you care about; everything else is merged into "other" -------
# Each entry: display name -> ADE20K classes merged into it.
# e.g. add 'rug' to floor if rugs should count as floor for your use case.
FOCUS_GROUPS = {
    'floor':   ['floor'],
    'wall':    ['wall'],
    'ceiling': ['ceiling'],
    'person':  ['person'],
}
FOCUS_COLORS = {            # BGR for the visualisation
    'floor':   (128, 64, 128),
    'wall':    (156, 102, 102),
    'ceiling': (180, 130, 70),
    'person':  (60, 20, 220),
    'other':   (140, 140, 140),
}
IGNORE = 255
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate PIDNet on ADE20K val')
    p.add_argument('--weights', default='output/ade20k/pidnet_large_ade20k/best.pt')
    p.add_argument('--model', default='pidnet_large',
                   help='pidnet_small / pidnet_medium / pidnet_large')
    p.add_argument('--data-root', default='data/ade20k')
    p.add_argument('--list', default='data/list/ade20k/val.lst')
    p.add_argument('--out', default=None,
                   help='output folder (default: eval_<weights name>_<time> next to the weights)')
    p.add_argument('--long-side', type=int, default=640)
    p.add_argument('--flip', action='store_true', help='average with horizontal flip')
    p.add_argument('--vis', type=int, default=50,
                   help='how many side-by-side images to save (spread across the set); -1 = all')
    p.add_argument('--save-pred', action='store_true', help='also save raw prediction PNGs')
    p.add_argument('--limit', type=int, default=0, help='only evaluate the first N images')
    p.add_argument('--workers', type=int, default=4)
    return p.parse_args()


# ------------------------------------------------------------------------------
class ValSet(torch.utils.data.Dataset):
    def __init__(self, data_root, list_path, long_side, limit=0):
        with open(list_path) as f:
            self.items = [l.split() for l in f if l.strip()]
        if limit:
            self.items = self.items[:limit]
        self.root, self.long_side = data_root, long_side

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_rel, lab_rel = self.items[i][:2]
        bgr = cv2.imread(os.path.join(self.root, img_rel), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(os.path.join(self.root, img_rel))
        lab = np.array(Image.open(os.path.join(self.root, lab_rel)))
        if lab.ndim == 3:
            lab = lab[:, :, 0]
        lab = lab.astype(np.int64) - 1          # 0 (unlabeled) -> -1 -> ignore
        lab[lab < 0] = IGNORE

        h, w = bgr.shape[:2]
        s = self.long_side / float(max(h, w))
        nh, nw = int(h * s + 0.5), int(w * s + 0.5)
        x = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = (x[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD   # BGR->RGB, normalise
        ph, pw = (-nh) % 8, (-nw) % 8                                   # PIDNet needs /8
        x = np.pad(x, ((0, ph), (0, pw), (0, 0)))
        name = os.path.splitext(os.path.basename(img_rel))[0]
        return (torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(lab),
                torch.tensor([nh, nw]), name, bgr)


def collate(batch):          # batch size 1, images keep their own size
    return batch[0]


# ------------------------------------------------------------------------------
def load_model(name, weights, device):
    model = models.pidnet.get_pred_model(name, len(CLASS_NAMES))
    sd = torch.load(weights, map_location='cpu', weights_only=False)
    if 'state_dict' in sd:
        sd = sd['state_dict']
    sd = {k[len('model.'):]: v for k, v in sd.items() if k.startswith('model.')}
    md = model.state_dict()
    missing = [k for k in md if k not in sd or sd[k].shape != md[k].shape]
    if missing:
        raise RuntimeError('{} tensors missing/mismatched in {}, e.g. {}. Wrong --model or '
                           'not a 150-class ADE20K checkpoint?'.format(
                               len(missing), weights, missing[:3]))
    model.load_state_dict({k: sd[k] for k in md})
    return model.eval().to(device)


@torch.no_grad()
def predict(model, x, out_hw, valid_hw, flip):
    logits = model(x)
    if flip:
        logits = logits + model(x.flip(-1)).flip(-1)
    logits = F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)
    logits = logits[..., :valid_hw[0], :valid_hw[1]]                     # drop padding
    logits = F.interpolate(logits, size=out_hw, mode='bilinear', align_corners=False)
    return logits.argmax(1)[0]


def iou_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    gt, pr = cm.sum(1), cm.sum(0)
    iou = tp / np.maximum(gt + pr - tp, 1)
    acc = tp / np.maximum(gt, 1)
    return iou, acc, gt


def focus_matrix(cm150):
    names = list(FOCUS_GROUPS) + ['other']
    gid = np.full(len(CLASS_NAMES), len(names) - 1)
    for g, members in enumerate(FOCUS_GROUPS.values()):
        for m in members:
            gid[CLASS_NAMES.index(m)] = g
    M = np.zeros((len(names), len(names)))
    np.add.at(M, (gid[:, None].repeat(len(gid), 1), gid[None, :].repeat(len(gid), 0)), cm150)
    return names, gid, M


def colorize(ids150, gid, names):
    """150-class ids (255 = ignore) -> BGR image in the focus colours."""
    lut = np.zeros((256, 3), np.uint8)
    for c in range(len(CLASS_NAMES)):
        lut[c] = FOCUS_COLORS[names[gid[c]]]
    lut[IGNORE] = (0, 0, 0)
    return lut[ids150]


def label_strip(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------------------
def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.out is None:
        stem = os.path.splitext(os.path.basename(args.weights))[0]
        args.out = os.path.join(os.path.dirname(args.weights) or '.',
                                'eval_{}_{}'.format(stem, time.strftime('%Y%m%d-%H%M')))
    os.makedirs(os.path.join(args.out, 'vis'), exist_ok=True)
    if args.save_pred:
        os.makedirs(os.path.join(args.out, 'pred'), exist_ok=True)

    weights_mtime = time.strftime('%Y-%m-%d %H:%M:%S',
                                  time.localtime(os.path.getmtime(args.weights)))
    model = load_model(args.model, args.weights, device)
    ds = ValSet(args.data_root, args.list, args.long_side, args.limit)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False,
                                         num_workers=args.workers, collate_fn=collate)
    n = len(ds)
    vis_every = 1 if args.vis < 0 else (max(1, n // args.vis) if args.vis > 0 else 0)
    names, gid, _ = focus_matrix(np.zeros((len(CLASS_NAMES),) * 2))
    gid_t = torch.as_tensor(gid, device=device)

    C = len(CLASS_NAMES)
    cm = torch.zeros(C * C, dtype=torch.int64, device=device)
    print('Evaluating {} on {} images (long side {}{}) on {}'.format(
        args.weights, n, args.long_side, ', flip' if args.flip else '', device))
    t0 = time.time()
    for i, (x, lab, valid_hw, name, bgr) in enumerate(loader):
        x, lab = x[None].to(device), lab.to(device)
        pred = predict(model, x, tuple(lab.shape), valid_hw.tolist(), args.flip)

        keep = lab != IGNORE
        cm += torch.bincount(lab[keep] * C + pred[keep], minlength=C * C)

        if args.save_pred:
            Image.fromarray((pred + 1).byte().cpu().numpy()).save(
                os.path.join(args.out, 'pred', name + '.png'))
        if vis_every and i % vis_every == 0:
            p, g = pred.cpu().numpy(), lab.cpu().numpy().astype(np.uint8)
            correct = (gid[p] == gid[np.minimum(g, C - 1)]) | (g == IGNORE)
            focus_acc = correct[g != IGNORE].mean() if (g != IGNORE).any() else 1.0
            panel = np.concatenate([
                label_strip(bgr, name),
                label_strip(colorize(g, gid, names), 'ground truth (black = unlabeled)'),
                label_strip(colorize(p, gid, names), 'prediction  focus px acc {:.1%}'.format(focus_acc)),
            ], axis=1)
            if panel.shape[1] > 2400:
                s = 2400 / panel.shape[1]
                panel = cv2.resize(panel, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(args.out, 'vis', name + '.jpg'), panel,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        if (i + 1) % 200 == 0 or i + 1 == n:
            print('  {}/{}  ({:.1f} img/s)'.format(i + 1, n, (i + 1) / (time.time() - t0)))

    # ---------------- metrics ----------------
    cm = cm.view(C, C).cpu().numpy()
    np.save(os.path.join(args.out, 'confusion_150.npy'), cm)
    iou, acc, gt = iou_from_cm(cm)
    present = gt > 0
    pixel_acc = np.diag(cm).sum() / max(cm.sum(), 1)

    _, _, M = focus_matrix(cm)
    f_iou, f_acc, f_gt = iou_from_cm(M)
    M_norm = M / np.maximum(M.sum(1, keepdims=True), 1)
    other = len(names) - 1
    bg = [names.index(k) for k in ('floor', 'wall', 'ceiling') if k in names]
    swallowed = float(M_norm[other, bg].sum())   # "other" pixels predicted as floor/wall/ceiling

    with open(os.path.join(args.out, 'per_class_iou.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['train_id', 'class', 'iou', 'accuracy', 'gt_pixels'])
        for c in range(C):
            w.writerow([c, CLASS_NAMES[c], '{:.4f}'.format(iou[c]),
                        '{:.4f}'.format(acc[c]), int(gt[c])])
    with open(os.path.join(args.out, 'focus_iou.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 'merged_from', 'iou', 'accuracy', 'gt_pixels', 'iou_150class'])
        for g, nm in enumerate(names):
            members = FOCUS_GROUPS.get(nm, ['(all other classes)'])
            i150 = '{:.4f}'.format(iou[CLASS_NAMES.index(nm)]) if nm in CLASS_NAMES else ''
            w.writerow([nm, '+'.join(members), '{:.4f}'.format(f_iou[g]),
                        '{:.4f}'.format(f_acc[g]), int(f_gt[g]), i150])
    with open(os.path.join(args.out, 'focus_confusion.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['truth \\ predicted'] + names)
        for g, nm in enumerate(names):
            w.writerow([nm] + ['{:.4f}'.format(v) for v in M_norm[g]])

    summary = {
        'weights': os.path.abspath(args.weights),
        'weights_modified': weights_mtime,
        'list': args.list,
        'images': n,
        'long_side': args.long_side,
        'flip': args.flip,
        'miou_150': round(float(iou[present].mean()), 4),
        'pixel_acc_150': round(float(pixel_acc), 4),
        'mean_acc_150': round(float(acc[present].mean()), 4),
        'focus_iou': {nm: round(float(f_iou[g]), 4) for g, nm in enumerate(names)},
        'focus_miou_4': round(float(f_iou[:other].mean()), 4),
        'other_swallowed_by_background': round(swallowed, 4),
        'evaluated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'seconds': round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    # ---------------- console report ----------------
    print('\n150-class  mIoU {:.4f}   pixel acc {:.4f}   mean acc {:.4f}'.format(
        summary['miou_150'], summary['pixel_acc_150'], summary['mean_acc_150']))
    print('\n{:<9} {:>12} {:>12}'.format('', 'merged IoU', '150-cls IoU'))
    for g, nm in enumerate(names):
        i150 = '{:.4f}'.format(iou[CLASS_NAMES.index(nm)]) if nm in CLASS_NAMES else '-'
        print('{:<9} {:>12.4f} {:>12}'.format(nm, f_iou[g], i150))
    print('\nconfusion (row = truth, % of that row):')
    print('{:<9}'.format('') + ''.join('{:>9}'.format(nm) for nm in names))
    for g, nm in enumerate(names):
        print('{:<9}'.format(nm) + ''.join('{:>8.1f}%'.format(100 * v) for v in M_norm[g]))
    print('\n"other" pixels predicted as floor/wall/ceiling: {:.1%}'.format(swallowed))
    print('\nSaved to', os.path.abspath(args.out))


if __name__ == '__main__':
    main()