"""Image transforms (Albumentations >= 2).

Every image is resized so its longer side is img_size and padded to a square with the ImageNet mean colour; masks
are padded with 0, so padding never counts as mouth or lesion and `valid` marks the real pixels. Training adds a
minimal standard augmentation set (flip, mild affine, brightness/contrast, hue/saturation); it is not the
augmentation set of the paper's run. to_tensor applies ImageNet normalisation.
"""
import albumentations as A
import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
PAD_RGB = tuple(int(round(v * 255)) for v in IMAGENET_MEAN)
PATCH = 14


def snap_to_patch(size, patch=PATCH):
    return int(patch * max(1, round(size / patch)))


def _base(size):
    return [A.LongestMaxSize(max_size=size, interpolation=cv2.INTER_LINEAR),
            A.PadIfNeeded(size, size, border_mode=cv2.BORDER_CONSTANT, fill=PAD_RGB, fill_mask=0)]


def make_transforms(cfg):
    size = snap_to_patch(cfg.img_size)
    targets = {"valid": "mask"}
    train = A.Compose(_base(size) + [
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.04, 0.04), rotate=(-10, 10), p=0.5,
                 border_mode=cv2.BORDER_CONSTANT, fill=PAD_RGB, fill_mask=0),
        A.RandomBrightnessContrast(p=0.3),
        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=8, p=0.25),
    ], additional_targets=targets, seed=cfg.seed)
    evaluation = A.Compose(_base(size), additional_targets=targets)
    return train, evaluation


def to_tensor(img_u8):
    x = torch.from_numpy(np.ascontiguousarray(img_u8.transpose(2, 0, 1))).float().div_(255.0)
    return (x - torch.from_numpy(IMAGENET_MEAN).view(3, 1, 1)) / torch.from_numpy(IMAGENET_STD).view(3, 1, 1)
