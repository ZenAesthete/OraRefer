"""Two-level cross-fitting of the image model for patient-level fusion.

With K patient folds, fold models M_-{f} hold out fold f and pair models M_-{f,f'} hold out folds f and f'
(K + K(K - 1)/2 image models). For held-out fold f:
- fusion training features of fold f' != f come from M_-{f,f'};
- test patients in fold f are scored through each of the K - 1 models M_-{f,f'}, and the K - 1 fusion scores are
  averaged in logit space.
So no image or fusion model sees fold f before it is scored.

crossfit_patient_scores expects photo_outputs: {model name: per-photo outputs (with a 'fold' column) of the folds
that model held out}, and patients with patient_id, referable and the risk factors.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .fusion import FEATURES, fit_fusion, patient_features, predict_fusion


def fold_model(f):
    return f"fold{f}"


def pair_model(f, g):
    a, b = sorted((int(f), int(g)))
    return f"pair{a}{b}"


def crossfit_plan(k):
    plan = [{"name": fold_model(f), "held_out": (f,)} for f in range(k)]
    plan += [{"name": pair_model(a, b), "held_out": (a, b)} for a, b in combinations(range(k), 2)]
    return plan


def training_folds(spec, k):
    return sorted(set(range(k)) - set(spec["held_out"]))


def fusion_training_rows(f, k):
    return {g: pair_model(f, g) for g in range(k) if g != f}


def scoring_view_models(f, k):
    return [pair_model(f, g) for g in range(k) if g != f]


def average_view_logits(view_scores):
    z = [logit(np.clip(np.asarray(v, float), 1e-6, 1 - 1e-6)) for v in view_scores]
    return expit(np.mean(z, axis=0))


def check_no_leakage(f, k):
    plan = {s["name"]: s for s in crossfit_plan(k)}
    for g, name in fusion_training_rows(f, k).items():
        if f in training_folds(plan[name], k) or g in training_folds(plan[name], k):
            raise RuntimeError(f"{name} was trained on fold {f} or {g}")
    for name in scoring_view_models(f, k):
        if f in training_folds(plan[name], k):
            raise RuntimeError(f"{name} was trained on fold {f}")


def crossfit_patient_scores(photo_outputs, patients, cfg, columns=FEATURES):
    k = cfg.n_folds
    out = []
    for f in range(k):
        check_no_leakage(f, k)
        train = pd.concat([patient_features(photo_outputs[name].query("fold == @g"), patients, cfg)
                           for g, name in fusion_training_rows(f, k).items()], ignore_index=True)
        y = train.merge(patients[["patient_id", "referable"]], on="patient_id")["referable"]
        model = fit_fusion(train, y, cfg, columns)
        views = [patient_features(photo_outputs[name].query("fold == @f"), patients, cfg)
                 for name in scoring_view_models(f, k)]
        ids = views[0]["patient_id"].tolist()
        if not all(v["patient_id"].tolist() == ids for v in views):
            raise RuntimeError("test views of a fold list different patients")
        score = average_view_logits([predict_fusion(model, v, columns) for v in views])
        out.append(pd.DataFrame({"patient_id": ids, "fold": f, "score": score}))
    return pd.concat(out, ignore_index=True)
