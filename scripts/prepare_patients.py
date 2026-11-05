"""Patient table and fold assignment used by the other scripts.

  python scripts/prepare_patients.py --config configs/default.yaml --out-dir outputs

Writes patients.csv (patient_id, age, sex, smoking, betel_quid, alcohol, worst_category, referable, dup_group, fold)
and photos.csv (file, patient_id, category, dup_group, fold). The folds are the same as those used by
train_image_model.py: patient-level, stratified by worst category and risk factors, with patients that share a
photograph in one fold.
"""
import argparse
from pathlib import Path

from orarefer.config import Config
from orarefer.data import load_metadata
from orarefer.folds import assign_folds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    images, patients = load_metadata(cfg)
    patients["fold"] = patients["patient_id"].map(assign_folds(patients, cfg))
    images["fold"] = images["patient_id"].map(patients.set_index("patient_id")["fold"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    patients.to_csv(out / "patients.csv", index=False)
    images[["file", "patient_id", "category", "dup_group", "fold"]].to_csv(out / "photos.csv", index=False)
    print(f"{len(patients)} patients, {len(images)} photographs -> {out}")


if __name__ == "__main__":
    main()
