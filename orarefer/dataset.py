"""Training and evaluation dataset of the image model.

Training mixes full frames with mouth crops (the annotated mouth box, padded by a random fraction), so the model also
reads uncropped photographs, which self-localisation needs at test time. Evaluation uses the annotated mouth box
padded by box_pad_frac. Padding pixels are marked invalid and ignored by the losses (target 255). The sampler draws
the classes evenly, with cancer cancer_sampling_boost times as often; sampling_frequencies returns the resulting
class frequencies for the prior correction. seed_worker gives every DataLoader worker its own random stream.
"""
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .data import masks, open_rgb
from .transforms import to_tensor


def pad_box(box, H, W, frac):
    x0, y0, x1, y1 = box
    px, py = frac * (x1 - x0), frac * (y1 - y0)
    return (int(max(0, np.floor(x0 - px))), int(max(0, np.floor(y0 - py))),
            int(min(W, np.ceil(x1 + px))), int(min(H, np.ceil(y1 + py))))


class PhotoDataset(Dataset):
    def __init__(self, images, annotations, cfg, transform, train):
        self.images = images.reset_index(drop=True)
        self.annotations, self.cfg, self.transform, self.train = annotations, cfg, transform, train
        self.rng = np.random.default_rng(cfg.seed)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        row = self.images.iloc[i]
        img = open_rgb(self.cfg.images_dir / row["file"])
        H, W = img.shape[:2]
        seg, box = masks(self.annotations.get(row["file"], []), H, W)
        if box is not None:
            if self.train and self.rng.random() < self.cfg.full_frame_share:
                box = None
            else:
                frac = self.rng.uniform(*self.cfg.crop_jitter) if self.train else self.cfg.box_pad_frac
                box = pad_box(box, H, W, frac)
        if box is not None:
            x0, y0, x1, y1 = box
            img, seg = img[y0:y1, x0:x1], seg[y0:y1, x0:x1]
        out = self.transform(image=img, mask=seg, valid=np.ones(seg.shape, np.uint8))
        target = out["mask"].astype(np.int64)
        target[out["valid"] == 0] = 255
        return {"image": to_tensor(out["image"]), "seg": torch.from_numpy(target),
                "valid": torch.from_numpy(out["valid"].astype(bool)), "label": int(row["cat_idx"])}


def seed_worker(_):
    info = torch.utils.data.get_worker_info()
    seed = torch.initial_seed() % 2 ** 32
    info.dataset.rng = np.random.default_rng(seed)
    info.dataset.transform.set_random_seed(seed)


def sampling_weights(labels, num_classes, cancer_boost, cancer_idx):
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    per_class = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
    per_class[cancer_idx] *= cancer_boost
    return per_class[labels]


def sampling_frequencies(labels, num_classes, cancer_boost, cancer_idx):
    w = sampling_weights(labels, num_classes, cancer_boost, cancer_idx)
    freq = np.bincount(np.asarray(labels), weights=w, minlength=num_classes)
    return freq / freq.sum()


def balanced_sampler(labels, cfg, seed):
    cancer_idx = list(cfg.class_names).index("cancer")
    w = sampling_weights(labels, cfg.num_classes, cfg.cancer_sampling_boost, cancer_idx)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(w), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))
