"""Train one image model without the given held-out folds.

  python scripts/train_image_model.py --config configs/default.yaml --held-out 0 --out outputs/fold0.pt
  python scripts/train_image_model.py --config configs/default.yaml --held-out 0 1 --out outputs/pair01.pt

Patient-level folds are stratified by worst photograph category and risk factors, with patients that share a
photograph kept in one fold. Inside the training folds, inner_val_frac of the patients are held out to select the
checkpoint, the temperature and the lesion-mask threshold. Two-level cross-fitting trains one model per held-out
fold and one per pair of folds (orarefer.crossfit.crossfit_plan).
"""
import argparse
import dataclasses
from pathlib import Path

import torch

from orarefer.config import Config
from orarefer.data import load_coco, load_metadata
from orarefer.folds import assign_folds, inner_split
from orarefer.train import train_image_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--held-out", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    held_out = sorted(set(args.held_out))
    if len(held_out) != len(args.held_out) or len(held_out) > 2 or not all(0 <= f < cfg.n_folds for f in held_out):
        raise SystemExit(f"--held-out takes one or two distinct folds in 0..{cfg.n_folds - 1}")
    seed = cfg.seed + (held_out[0] if len(held_out) == 1 else 10 + cfg.n_folds * held_out[0] + held_out[1])
    images, patients = load_metadata(cfg)
    patients["fold"] = patients["patient_id"].map(assign_folds(patients, cfg))
    train_patients = patients[~patients["fold"].isin(held_out)]
    strata = train_patients["worst_category"].astype(str)
    is_val = inner_split(train_patients["patient_id"], train_patients["dup_group"], strata, cfg.inner_val_frac, seed)
    val_ids = set(train_patients["patient_id"][is_val])
    train_ids = set(train_patients["patient_id"]) - val_ids
    train_files = images.loc[images["patient_id"].isin(train_ids), "file"]
    val_files = images.loc[images["patient_id"].isin(val_ids), "file"]
    ckpt = train_image_model(dataclasses.replace(cfg, seed=seed), images, load_coco(cfg), train_files, val_files,
                             device=args.device)
    ckpt["held_out_folds"] = held_out
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"saved {args.out} (validation macro AUROC {ckpt['val_macro_auc']:.4f})")


if __name__ == "__main__":
    main()
