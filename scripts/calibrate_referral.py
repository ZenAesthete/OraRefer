"""Referral decisions with guaranteed sensitivity and Mondrian triage, calibrated inside held-out folds.

  python scripts/calibrate_referral.py --scores scores.csv --config configs/default.yaml --out referral.csv

scores.csv: patient_id, score, referable (0/1), fold, and optionally dup_group (patients sharing a photograph). Each
fold is split into label-stratified parts; each part is scored with the threshold and p-values calibrated on the
other parts. Writes the decision of both thresholds and the triage action per patient. Prints sensitivity,
specificity and the triage shares, and warns when a calibration part has too few referable patients for the
guarantee.
"""
import argparse

import numpy as np
import pandas as pd

from orarefer.config import Config
from orarefer.referral import threshold_within_folds, triage_within_folds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    df = pd.read_csv(args.scores)
    s, y, folds = df["score"].to_numpy(float), df["referable"].to_numpy(int), df["fold"].to_numpy()
    groups = df["dup_group"].to_numpy() if "dup_group" in df else None
    for rule in ("guaranteed", "conformal"):
        dec, thr, records = threshold_within_folds(s, y, folds, cfg.target_sensitivity, cfg.delta, rule,
                                             cfg.calibration_parts, cfg.seed, groups)
        df[f"refer_{rule}"], df[f"threshold_{rule}"] = dec, thr
        uncertified = sum(not r["certified"] for r in records)
        if uncertified:
            print(f"warning: {rule} threshold not certified in {uncertified} of {len(records)} calibration parts "
                  "(too few referable calibration patients)")
        print(f"{rule}: sensitivity {dec[y == 1].mean():.3f}, specificity {1 - dec[y == 0].mean():.3f}, "
              f"referral rate {dec.mean():.3f}")
    _, df["triage"] = triage_within_folds(s, y, folds, cfg.triage_alpha, cfg.calibration_parts, cfg.seed, groups)
    for action in ("refer", "clinician_review", "routine"):
        print(f"triage {action}: {np.mean(df['triage'] == action):.3f}")
    df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
