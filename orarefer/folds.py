"""Patient-level cross-validation folds.

Fold units are duplicate groups (patients sharing a photograph), so no patient or identical photograph appears in
two folds. Units are stratified by patient category (worst photograph) and number of risk factors (capped at 2);
a stratum with fewer units than folds falls back to the category alone. inner_split draws the internal validation
patients group-aware inside a training set, stratified by the strata it is given.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

STRATA_RISK_FACTORS = ("smoking", "betel_quid", "alcohol")


def assign_folds(patients, cfg):
    p = patients.copy()
    p["unit"] = p["dup_group"].fillna(p["patient_id"])
    p["sev"] = p["worst_category"].map({c: i for i, c in enumerate(cfg.class_names)})
    p["risk"] = p[list(STRATA_RISK_FACTORS)].fillna(0).sum(axis=1).clip(upper=2).astype(int)
    u = p.groupby("unit").agg(sev=("sev", "max"), risk=("risk", "max")).reset_index()
    strata = u["sev"].astype(str) + "_r" + u["risk"].astype(str)
    small = strata.map(strata.value_counts()) < cfg.n_folds
    strata[small] = u.loc[small, "sev"].astype(str)
    fold = np.empty(len(u), int)
    skf = StratifiedKFold(cfg.n_folds, shuffle=True, random_state=cfg.seed)
    for k, (_, te) in enumerate(skf.split(np.zeros(len(u)), strata)):
        fold[te] = k
    unit_fold = dict(zip(u["unit"], fold))
    out = pd.Series(p["unit"].map(unit_fold).astype(int).values, index=p["patient_id"].values, name="fold")
    assert out.index.is_unique
    assert (p.assign(fold=out.values).groupby("unit")["fold"].nunique() == 1).all()
    return out


def inner_split(patient_ids, groups, strata, frac, seed):
    df = pd.DataFrame({"pid": np.asarray(patient_ids), "group": np.asarray(groups), "stratum": np.asarray(strata)})
    g = df.groupby("group")["stratum"].first()
    n = max(2, round(1.0 / frac))
    skf = StratifiedKFold(n, shuffle=True, random_state=seed)
    _, va = next(skf.split(np.zeros(len(g)), g.values))
    val_groups = set(g.index[va])
    return df["group"].isin(val_groups).to_numpy()
