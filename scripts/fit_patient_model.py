"""Fit the patient-level fusion model on training patients and score other patients.

  python scripts/fit_patient_model.py --train-photos train_photos.csv --test-photos test_photos.csv \
      --patients patients.csv --config configs/default.yaml --out scores.csv

Photo CSVs: the output of predict_photos.py plus a patient_id column. The photographs of training patients must be
out-of-sample outputs (scored by image models that did not train on them), as in the paper's cross-fitting.
patients.csv: patient_id, age, sex (1 male, 0 female), smoking, betel_quid, alcohol (0/1) and referable (0/1).
Optional patients.csv columns fold and dup_group are carried to the output. Writes patient_id, score, referable
(and fold, dup_group); the scores of all held-out folds, concatenated, are the input of calibrate_referral.py.
"""
import argparse

import pandas as pd

from orarefer.config import Config
from orarefer.fusion import fit_fusion, patient_features, predict_fusion


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-photos", required=True)
    ap.add_argument("--test-photos", required=True)
    ap.add_argument("--patients", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    patients = pd.read_csv(args.patients)
    train = patient_features(pd.read_csv(args.train_photos), patients, cfg)
    test = patient_features(pd.read_csv(args.test_photos), patients, cfg)
    known = set(patients["patient_id"])
    missing = sorted((set(train["patient_id"]) | set(test["patient_id"])) - known)
    if missing:
        raise SystemExit(f"{len(missing)} patients have photographs but no row in {args.patients}: {missing[:5]}")
    y = train["patient_id"].map(patients.set_index("patient_id")["referable"])
    if y.isna().any():
        raise SystemExit("referable is missing for some training patients")
    model = fit_fusion(train, y, cfg)
    out = pd.DataFrame({"patient_id": test["patient_id"], "score": predict_fusion(model, test)})
    keep = [c for c in ("referable", "fold", "dup_group") if c in patients]
    out = out.merge(patients[["patient_id"] + keep], on="patient_id", how="left")
    out.to_csv(args.out, index=False)
    print(f"scored {len(test)} patients -> {args.out}")


if __name__ == "__main__":
    main()
