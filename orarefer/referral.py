"""Referral with guaranteed sensitivity and Mondrian conformal triage.

Works on patient scores s and binary labels y (1 = referable) from any model.
- guaranteed_threshold: t with Pr[sensitivity >= tau] >= 1 - delta (an order statistic of the referable
  calibration scores, Beta(k, n - k + 1) miss probability); needs n >= ceil(ln delta / ln tau) referable
  calibration patients (29 for tau = 0.90, delta = 0.05).
- conformal_threshold: t with E[sensitivity] >= tau.
- mondrian_pvalues / triage_actions: class-conditional p-values and refer / routine / clinician review.
- *_within_folds: each held-out fold is split into label-stratified parts (groups kept together), and each part
  is scored with the threshold or p-values calibrated on the other parts.
"""
import math

import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold


def min_calibration_positives(target=0.90, delta=0.05):
    return int(math.ceil(math.log(delta) / math.log(target)))


def _positive_scores_desc(y, s):
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    return np.sort(s[y == 1])[::-1]


def guaranteed_threshold(y, s, target=0.90, delta=0.05):
    pos = _positive_scores_desc(y, s)
    n = len(pos)
    if n == 0:
        return -np.inf, False
    m = np.arange(1, n + 1)
    hit = np.flatnonzero(stats.beta.ppf(delta, m, n - m + 1) >= target)
    if len(hit) == 0:
        return float(pos[-1]), False
    return float(pos[hit[0]]), True


def conformal_threshold(y, s, target=0.90):
    pos = _positive_scores_desc(y, s)
    n = len(pos)
    k = int(np.floor((n + 1) * (1 - target) + 1e-9))
    if n == 0 or k <= 0:
        return -np.inf, False
    return float(pos[n - k]), True


def mondrian_pvalues(s_cal, y_cal, s_test):
    s_cal, s_test, y_cal = np.asarray(s_cal, float), np.asarray(s_test, float), np.asarray(y_cal).astype(int)
    pv = np.ones((len(s_test), 2))
    for c in (0, 1):
        nc_cal = (1 - s_cal if c == 1 else s_cal)[y_cal == c]
        nc_test = 1 - s_test if c == 1 else s_test
        if len(nc_cal):
            pv[:, c] = (1 + (nc_cal[None, :] >= nc_test[:, None]).sum(1)) / (len(nc_cal) + 1)
    return pv


def triage_actions(pv, alpha=0.05):
    keep = np.asarray(pv) > alpha
    actions = np.where(keep[:, 1] & ~keep[:, 0], "refer",
                       np.where(keep[:, 0] & ~keep[:, 1], "routine", "clinician_review"))
    return keep, actions


def within_fold_subsplits(y, folds, n_sub=5, seed=0, groups=None):
    y, folds = np.asarray(y).astype(int), np.asarray(folds)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    part = np.zeros(len(y), int)
    for k in np.unique(folds):
        idx = np.flatnonzero(folds == k)
        n_parts = int(min(n_sub, max(2, np.bincount(y[idx], minlength=2).min())))
        splitter = StratifiedGroupKFold(n_parts, shuffle=True, random_state=int(seed) + 31 * int(k))
        for j, (_, te) in enumerate(splitter.split(idx, y[idx], groups[idx])):
            part[idx[te]] = j
    return part


def threshold_within_folds(s, y, folds, target=0.90, delta=0.05, rule="guaranteed", n_sub=5, seed=0, groups=None):
    if rule not in ("guaranteed", "conformal"):
        raise ValueError("rule must be 'guaranteed' or 'conformal'")
    s, y, folds = np.asarray(s, float), np.asarray(y).astype(int), np.asarray(folds)
    part = within_fold_subsplits(y, folds, n_sub, seed, groups)
    decision, thr, records = np.zeros(len(s), int), np.full(len(s), np.nan), []
    for k in np.unique(folds):
        for j in np.unique(part[folds == k]):
            test, cal = (folds == k) & (part == j), (folds == k) & (part != j)
            if rule == "guaranteed":
                t, ok = guaranteed_threshold(y[cal], s[cal], target, delta)
            else:
                t, ok = conformal_threshold(y[cal], s[cal], target)
            thr[test], decision[test] = t, (s[test] >= t).astype(int)
            records.append({"fold": int(k), "part": int(j), "n_cal_referable": int(y[cal].sum()),
                            "threshold": t, "certified": ok})
    return decision, thr, records


def triage_within_folds(s, y, folds, alpha=0.05, n_sub=5, seed=0, groups=None):
    s, y, folds = np.asarray(s, float), np.asarray(y).astype(int), np.asarray(folds)
    part = within_fold_subsplits(y, folds, n_sub, seed, groups)
    pv = np.full((len(s), 2), np.nan)
    for k in np.unique(folds):
        for j in np.unique(part[folds == k]):
            test, cal = (folds == k) & (part == j), (folds == k) & (part != j)
            pv[test] = mondrian_pvalues(s[cal], y[cal], s[test])
    return pv, triage_actions(pv, alpha)[1]
