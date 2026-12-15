# ------------------------------------------------------------------------------
# ADE20K (SceneParsing / ADEChallengeData2016) dataset for PIDNet
# ------------------------------------------------------------------------------
# Expected layout (relative to DATASET.ROOT, default "data/"):
#   data/ade20k/ADEChallengeData2016/images/{training,validation}/*.jpg
#   data/ade20k/ADEChallengeData2016/annotations/{training,validation}/*.png
#   data/list/ade20k/{train,val}.lst      <- made by tools/make_ade20k_lists.py
#
# Label convention: annotation PNGs hold 0..150, where 0 = "other / unlabeled".
# We use the standard "reduce zero label" mapping: 0 -> ignore (255),
# 1..150 -> 0..149, giving 150 training classes.
# ------------------------------------------------------------------------------

import os

import cv2
import numpy as np
from PIL import Image

from .base_dataset import BaseDataset


# Order matches objectInfo150.csv shipped with ADEChallengeData2016
# (train id i  <->  annotation value i + 1).
CLASS_NAMES = (
    'wall', 'building', 'sky', 'floor', 'tree', 'ceiling', 'road', 'bed',
    'windowpane', 'grass', 'cabinet', 'sidewalk', 'person', 'earth', 'door',
    'table', 'mountain', 'plant', 'curtain', 'chair', 'car', 'water',
    'painting', 'sofa', 'shelf', 'house', 'sea', 'mirror', 'rug', 'field',
    'armchair', 'seat', 'fence', 'desk', 'rock', 'wardrobe', 'lamp',
    'bathtub', 'railing', 'cushion', 'base', 'box', 'column', 'signboard',
    'chest of drawers', 'counter', 'sand', 'sink', 'skyscraper', 'fireplace',
    'refrigerator', 'grandstand', 'path', 'stairs', 'runway', 'case',
    'pool table', 'pillow', 'screen door', 'stairway', 'river', 'bridge',
    'bookcase', 'blind', 'coffee table', 'toilet', 'flower', 'book', 'hill',
    'bench', 'countertop', 'stove', 'palm', 'kitchen island', 'computer',
    'swivel chair', 'boat', 'bar', 'arcade machine', 'hovel', 'bus', 'towel',
    'light', 'truck', 'tower', 'chandelier', 'awning', 'streetlight', 'booth',
    'television receiver', 'airplane', 'dirt track', 'apparel', 'pole',
    'land', 'bannister', 'escalator', 'ottoman', 'bottle', 'buffet', 'poster',
    'stage', 'van', 'ship', 'fountain', 'conveyer belt', 'canopy', 'washer',
    'plaything', 'swimming pool', 'stool', 'barrel', 'basket', 'waterfall',
    'tent', 'bag', 'minibike', 'cradle', 'oven', 'ball', 'food', 'step',
    'tank', 'trade name', 'microwave', 'pot', 'animal', 'bicycle', 'lake',
    'dishwasher', 'screen', 'blanket', 'sculpture', 'hood', 'sconce', 'vase',
    'traffic light', 'tray', 'ashcan', 'fan', 'pier', 'crt screen', 'plate',
    'monitor', 'bulletin board', 'shower', 'radiator', 'glass', 'clock',
    'flag',
)
assert len(CLASS_NAMES) == 150


class ADE20K(BaseDataset):
    def __init__(self,
                 root,
                 list_path,
                 num_classes=150,
                 multi_scale=True,
                 flip=True,
                 ignore_label=255,
                 base_size=640,
                 crop_size=(512, 512),
                 scale_factor=16,
                 mean=[0.485, 0.456, 0.406],
                 std=[0.229, 0.224, 0.225],
                 bd_dilate_size=4):

        super(ADE20K, self).__init__(ignore_label, base_size,
                crop_size, scale_factor, mean, std,)

        self.root = root
        self.list_path = list_path
        self.num_classes = num_classes
        self.multi_scale = multi_scale
        self.flip = flip
        self.bd_dilate_size = bd_dilate_size

        # all list entries are relative to data/ade20k/
        self.data_dir = os.path.join(root, 'ade20k')

        with open(os.path.join(root, list_path)) as f:
            self.img_list = [line.strip().split() for line in f if line.strip()]
        self.files = self.read_files()

        # No per-class weights for ADE20K: train.py passes this straight into
        # the loss, and None means plain (unweighted) cross-entropy.
        self.class_weights = None

        # Eval images are resized so the long side == base_size and then padded
        # to crop_size, so every batch has one fixed size (PIDNet needs H, W to
        # be multiples of 8).
        if not multi_scale:
            assert base_size <= min(crop_size), \
                'TEST.BASE_SIZE ({}) must be <= both TEST.IMAGE_SIZE dims {}'.format(
                    base_size, crop_size)
        assert crop_size[0] % 8 == 0 and crop_size[1] % 8 == 0, \
            'crop size must be a multiple of 8, got {}'.format(crop_size)

    # --------------------------------------------------------------------------
    def read_files(self):
        files = []
        for item in self.img_list:
            if len(item) == 1:          # image-only list (e.g. ADE test split)
                image_path = item[0]
                files.append({
                    "img": image_path,
                    "name": os.path.splitext(os.path.basename(image_path))[0],
                })
            else:
                image_path, label_path = item[:2]
                files.append({
                    "img": image_path,
                    "label": label_path,
                    "name": os.path.splitext(os.path.basename(label_path))[0],
                })
        return files

    def convert_label(self, label, inverse=False):
        if inverse:
            # train id (0..149) -> annotation value (1..150)
            return (label.astype(np.int32) + 1).astype(np.uint8)
        out = label.astype(np.int32) - 1          # 0 (unlabeled) -> -1
        out[out < 0] = self.ignore_label
        return out.astype(np.uint8)

    def _read_label(self, path):
        # PIL keeps raw indices for both 'L' and palette ('P') PNGs; cv2 would
        # convert a palette PNG to luminance and corrupt the class ids.
        label = np.array(Image.open(path))
        if label.ndim == 3:
            label = label[:, :, 0]
        return label

    def _resize_and_pad(self, image, label=None):
        """Long side -> base_size (keep aspect), then pad to crop_size."""
        h, w = image.shape[:2]
        scale = self.base_size / float(max(h, w))
        new_w, new_h = int(w * scale + 0.5), int(h * scale + 0.5)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        image = self.pad_image(image, new_h, new_w, self.crop_size, (0.0, 0.0, 0.0))
        if label is None:
            return image
        label = cv2.resize(label, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        label = self.pad_image(label, new_h, new_w, self.crop_size,
                               (self.ignore_label,))
        return image, label

    # --------------------------------------------------------------------------
    def __getitem__(self, index):
        item = self.files[index]
        name = item["name"]
        image = cv2.imread(os.path.join(self.data_dir, item["img"]),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(os.path.join(self.data_dir, item["img"]))
        size = image.shape

        if "label" not in item:
            image = self._resize_and_pad(image)
            image = self.input_transform(image)
            image = image.transpose((2, 0, 1))
            return image.copy(), np.array(size), name

        label = self._read_label(os.path.join(self.data_dir, item["label"]))
        label = self.convert_label(label)

        if not self.multi_scale:
            image, label = self._resize_and_pad(image, label)

        image, label, edge = self.gen_sample(image, label,
                                self.multi_scale, self.flip,
                                edge_size=self.bd_dilate_size)

        return image.copy(), label.copy(), edge.copy(), np.array(size), name

    # --------------------------------------------------------------------------
    def single_scale_inference(self, config, model, image):
        pred = self.inference(config, model, image)
        return pred

    def get_palette(self, n=256):
        rng = np.random.RandomState(0)
        palette = rng.randint(0, 255, size=(n, 3)).astype(np.uint8)
        palette[0] = 0                   # annotation value 0 = unlabeled
        return palette.flatten().tolist()

    def save_pred(self, preds, sv_path, name):
        palette = self.get_palette()
        preds = np.asarray(np.argmax(preds.cpu(), axis=1), dtype=np.uint8)
        for i in range(preds.shape[0]):
            pred = self.convert_label(preds[i], inverse=True)
            save_img = Image.fromarray(pred)
            save_img.putpalette(palette)
            save_img.save(os.path.join(sv_path, name[i] + '.png'))
