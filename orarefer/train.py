"""Training of one image model.

AdamW with layer-wise learning-rate decay, one warmup epoch then cosine decay, gradient clipping, cfg.epochs epochs.
Internal validation patients select the checkpoint (best macro AUROC on their annotated mouth crops). The
temperature (after the prior correction from the sampling frequencies to the training class frequencies) and the
lesion-mask threshold (best mean lesion Dice on photographs with a lesion) are then fitted on the same patients
through annotation-free two-pass inference, as at test time. The checkpoint stores everything inference needs.
"""
import math

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .calibration import fit_temperature, prior_correction
from .data import masks, open_rgb
from .dataset import PhotoDataset, balanced_sampler, sampling_frequencies, seed_worker
from .inference import postprocess_seg, two_pass
from .losses import compute_losses
from .model import build_model, param_groups
from .transforms import make_transforms

TUNE_SIDE = 256


def macro_auc(y, prob):
    present = [c for c in range(prob.shape[1]) if 0 < (y == c).sum() < len(y)]
    if not present:
        return float("nan")
    return float(np.mean([roc_auc_score(y == c, prob[:, c]) for c in present]))


@torch.no_grad()
def validation_logits(model, loader, device):
    model.eval()
    logits, labels = [], []
    for b in loader:
        logits.append(model(b["image"].to(device), b["valid"].to(device))["cls"].float().cpu())
        labels.append(b["label"])
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def lesion_dice(pred, true):
    p, t = pred == 2, true == 2
    return 2 * (p & t).sum() / max(p.sum() + t.sum(), 1)


def calibration_outputs(model, cfg, images, annotations, eval_tf, device):
    logits, labels, maps = [], [], []
    for _, row in images.iterrows():
        img = open_rgb(cfg.images_dir / row["file"])
        seg, _ = masks(annotations.get(row["file"], []), *img.shape[:2])
        (x0, y0, x1, y1), _, prob, _, lg = two_pass(model, cfg, img, eval_tf, device)
        logits.append(lg)
        labels.append(int(row["cat_idx"]))
        truth = seg[y0:y1, x0:x1]
        if (truth == 2).any():
            s = min(1.0, TUNE_SIDE / max(prob.shape[1:]))
            size = (max(1, round(prob.shape[2] * s)), max(1, round(prob.shape[1] * s)))
            small = np.stack([cv2.resize(np.ascontiguousarray(c), size, interpolation=cv2.INTER_AREA) for c in prob])
            maps.append((small, cv2.resize(truth, size, interpolation=cv2.INTER_NEAREST)))
    return np.stack(logits), np.array(labels), maps


def tune_lesion_threshold(maps, cfg):
    if not maps:
        return 0.5
    scores = [np.mean([lesion_dice(postprocess_seg(p, t, cfg.min_lesion_area_frac), truth) for p, truth in maps])
              for t in cfg.lesion_threshold_grid]
    return float(cfg.lesion_threshold_grid[int(np.argmax(scores))])


def train_image_model(cfg, images, annotations, train_files, val_files, device="cpu", tiny=False, log=print):
    torch.manual_seed(cfg.seed)
    train_tf, eval_tf = make_transforms(cfg)
    tr = images[images["file"].isin(set(train_files))]
    va = images[images["file"].isin(set(val_files))]
    cancer_idx = list(cfg.class_names).index("cancer")
    workers = dict(num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0)
    dl_tr = DataLoader(PhotoDataset(tr, annotations, cfg, train_tf, train=True), batch_size=cfg.batch_size,
                       sampler=balanced_sampler(tr["cat_idx"].values, cfg, cfg.seed), worker_init_fn=seed_worker,
                       drop_last=len(tr) > cfg.batch_size, **workers)
    dl_va = DataLoader(PhotoDataset(va, annotations, cfg, eval_tf, train=False), batch_size=cfg.batch_size,
                       shuffle=False, **workers)

    model = build_model(cfg, tiny=tiny).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg))
    steps, warm = cfg.epochs * len(dl_tr), max(1, cfg.warmup_epochs * len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))

    best_auc, best_state = -np.inf, None
    for epoch in range(cfg.epochs):
        model.train()
        progress = epoch / max(cfg.epochs - 1, 1)
        losses = []
        for b in dl_tr:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            batch["label"] = torch.as_tensor(batch["label"], device=device)
            loss, _ = compute_losses(model(batch["image"], batch["valid"]), batch, cfg, progress)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        logits, y = validation_logits(model, dl_va, device)
        auc = macro_auc(y, torch.softmax(torch.from_numpy(logits), 1).numpy())
        log(f"epoch {epoch + 1}/{cfg.epochs}: mean loss {np.mean(losses):.4f}, validation macro AUROC {auc:.4f}")
        if best_state is None or np.nan_to_num(auc, nan=-1.0) > best_auc:
            best_auc = np.nan_to_num(auc, nan=-1.0)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    logits, y, maps = calibration_outputs(model, cfg, va, annotations, eval_tf, device)
    sampling = sampling_frequencies(tr["cat_idx"].values, cfg.num_classes, cfg.cancer_sampling_boost, cancer_idx)
    training = np.bincount(tr["cat_idx"].values, minlength=cfg.num_classes) / len(tr)
    temperature = fit_temperature(prior_correction(logits, sampling, training), y)
    return {"model": best_state, "config": cfg.to_dict(), "tiny": tiny,
            "sampling_freq": sampling.tolist(), "train_freq": training.tolist(), "temperature": temperature,
            "lesion_threshold": tune_lesion_threshold(maps, cfg), "val_macro_auc": float(best_auc)}
