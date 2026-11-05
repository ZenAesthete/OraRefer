"""Annotation-free two-pass inference of the image model (self-localisation).

Pass 1 segments the full frame; the bounding box of the predicted mouth, padded by box_pad_frac, is the crop for
pass 2 (full frame if the predicted mouth covers less than min_mouth_area_frac, flagged as fallback). Pass 2 segments
the crop and classifies it. Probability maps are kept at most eval_max_side pixels on the longer side. Class
probabilities are corrected from the sampling to the training class frequencies, temperature-scaled, and averaged
over mc_samples dropout passes of the classifier head, which also give the mutual information, entropy and top-two
margin. Lesion features come from the pass-2 lesion mask. two_pass is shared with training, where it fits the
temperature and the lesion threshold on the same predicted crops that test time uses.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .calibration import apply_temperature, mc_summary, prior_correction
from .config import Config
from .data import open_rgb, patient_of
from .dataset import pad_box
from .model import build_model
from .transforms import make_transforms, to_tensor

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    names = set(Config.__dataclass_fields__)
    cfg = Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in ckpt["config"].items() if k in names})
    model = build_model(cfg, tiny=ckpt.get("tiny", False))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, ckpt


def postprocess_seg(prob, threshold, min_area_frac):
    fg = prob.argmax(0) != 0
    q = prob[2] / np.maximum(prob[1] + prob[2], 1e-6)
    pred = fg.astype(np.uint8)
    pred[fg & (q > threshold)] = 2
    lesion = (pred == 2).astype(np.uint8)
    if lesion.any():
        _, lab, st, _ = cv2.connectedComponentsWithStats(lesion, 8)
        small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < min_area_frac * pred.size)
        small = small[small > 0]
        if len(small):
            pred[np.isin(lab, small)] = 1
    return pred


def _forward(model, img, eval_tf, device, max_side):
    out_t = eval_tf(image=img, mask=np.zeros(img.shape[:2], np.uint8), valid=np.ones(img.shape[:2], np.uint8))
    x = to_tensor(out_t["image"])[None].to(device)
    v = torch.from_numpy(out_t["valid"].astype(bool))[None].to(device)
    model.eval()
    with torch.no_grad():
        out = model(x, v)
    prob = F.softmax(out["seg"].float(), 1)[0].cpu().numpy()
    ys, xs = np.where(out_t["valid"] > 0)
    prob = prob[:, ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    H, W = img.shape[:2]
    scale = min(1.0, max_side / max(H, W))
    size = (max(1, round(W * scale)), max(1, round(H * scale)))
    prob = np.stack([cv2.resize(np.ascontiguousarray(c), size, interpolation=cv2.INTER_LINEAR) for c in prob])
    return prob, scale, out["pooled"]


def mouth_box(prob, min_area_frac):
    fg = (prob[1] + prob[2] > prob[0]).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return None
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= 0.2 * areas.max()) + 1
    if areas[keep - 1].sum() < min_area_frac * fg.size:
        return None
    x0 = min(st[k, 0] for k in keep)
    y0 = min(st[k, 1] for k in keep)
    x1 = max(st[k, 0] + st[k, 2] for k in keep)
    y1 = max(st[k, 1] + st[k, 3] for k in keep)
    return x0, y0, x1, y1


def two_pass(model, cfg, img, eval_tf, device="cpu"):
    H, W = img.shape[:2]
    prob1, scale, _ = _forward(model, img, eval_tf, device, cfg.eval_max_side)
    box = mouth_box(prob1, cfg.min_mouth_area_frac)
    fallback = box is None
    if fallback:
        box = (0, 0, W, H)
    else:
        box = pad_box(tuple(int(round(b / scale)) for b in box), H, W, cfg.box_pad_frac)
    x0, y0, x1, y1 = box
    prob2, _, pooled = _forward(model, img[y0:y1, x0:x1], eval_tf, device, cfg.eval_max_side)
    with torch.no_grad():
        logits = model.head_from_pooled(pooled).float().cpu().numpy()[0]
    return box, fallback, prob2, pooled, logits


def lesion_morphology(pred):
    lesion = (pred == 2).astype(np.uint8)
    mouth_area = max(int((pred > 0).sum()), 1)
    area = int(lesion.sum())
    if area == 0:
        return 0.0, 0, 0.0
    n, _, _, _ = cv2.connectedComponentsWithStats(lesion, 8)
    contours, _ = cv2.findContours(lesion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    return area / mouth_area, int(n - 1), float(min(100.0, perimeter ** 2 / (4 * np.pi * area)))


def mc_probabilities(model, pooled, ckpt, n_samples):
    with torch.no_grad():
        logits = np.stack([model.head_from_pooled(pooled, mc=True).float().cpu().numpy()[0] for _ in range(n_samples)])
    corrected = prior_correction(logits, ckpt["sampling_freq"], ckpt["train_freq"])
    return apply_temperature(corrected, ckpt["temperature"])


def predict_photo(model, cfg, ckpt, img, device="cpu", eval_tf=None):
    eval_tf = eval_tf or make_transforms(cfg)[1]
    box, fallback, prob2, pooled, _ = two_pass(model, cfg, img, eval_tf, device)
    pred = postprocess_seg(prob2, ckpt["lesion_threshold"], cfg.min_lesion_area_frac)
    mean, entropy, mi, margin = mc_summary(mc_probabilities(model, pooled, ckpt, cfg.mc_samples))
    names = list(cfg.class_names)
    area, components, complexity = lesion_morphology(pred)
    row = {f"p_{c}": float(mean[i]) for i, c in enumerate(names)}
    row.update(q=float(mean[names.index("opmd")] + mean[names.index("cancer")]),
               lesion_area=area, lesion_components=components, boundary_complexity=complexity,
               mi=float(mi), entropy=float(entropy), margin=float(margin),
               box_x0=box[0], box_y0=box[1], box_x1=box[2], box_y1=box[3], box_fallback=int(fallback))
    return row, pred


def predict_folder(checkpoint, folder, device="cpu", patient_from_filename=False):
    model, cfg, ckpt = load_checkpoint(checkpoint, device)
    eval_tf = make_transforms(cfg)[1]
    rows = []
    for path in sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        row, _ = predict_photo(model, cfg, ckpt, open_rgb(path), device, eval_tf)
        rows.append({"file": path.name, **({"patient_id": patient_of(path.name)} if patient_from_filename else {}),
                     **row})
    return pd.DataFrame(rows)
