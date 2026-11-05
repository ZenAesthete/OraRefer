"""Statistics used in the evaluation.

- delong_auc_ci: AUROC with a DeLong confidence interval (DeLong et al., 1988).
- delong_test: paired DeLong test of two scores on the same patients; returns the AUROC difference and p-value.
- cluster_bootstrap: percentile interval of a metric, resampling whole clusters (patients, or patients that share
  a photograph) with replacement.
"""
import numpy as np
from scipy import stats


def _delong(y, *scores):
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="mergesort")
    m = int(y.sum())
    n = len(y) - m
    x = np.vstack(scores)[:, order]
    tx = np.vstack([stats.rankdata(r[:m]) for r in x])
    ty = np.vstack([stats.rankdata(r[m:]) for r in x])
    tz = np.vstack([stats.rankdata(r) for r in x])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_auc_ci(y, s, alpha=0.05):
    auc, cov = _delong(y, s)
    se = float(np.sqrt(cov[0, 0]))
    z = stats.norm.ppf(1 - alpha / 2)
    return float(auc[0]), max(0.0, auc[0] - z * se), min(1.0, auc[0] + z * se)


def delong_test(y, s1, s2):
    auc, cov = _delong(y, s1, s2)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (auc[0] - auc[1]) / np.sqrt(max(var, 1e-12))
    return float(auc[0] - auc[1]), float(2 * stats.norm.sf(abs(z)))


def cluster_bootstrap(metric_fn, y, s, clusters, n_boot=2000, seed=0, alpha=0.05):
    y, s = np.asarray(y), np.asarray(s)
    codes = np.unique(np.asarray(clusters), return_inverse=True)[1]
    members = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    estimate = float(metric_fn(y, s))
    reps = []
    for _ in range(n_boot):
        idx = np.concatenate([members[c] for c in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[idx])) > 1:
            reps.append(metric_fn(y[idx], s[idx]))
    if not reps:
        return estimate, float("nan"), float("nan")
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return estimate, float(lo), float(hi)
