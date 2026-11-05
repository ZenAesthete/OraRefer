"""Patient-level fusion of a patient's photographs with risk factors.

patient_features summarises the per-photograph outputs of patient i (photos j = 1..n_i) and joins the risk factors.
Per-photo columns expected: patient_id, q (corrected probability of OPMD or cancer), p_cancer, lesion_area,
lesion_components, boundary_complexity, mi, entropy, margin. Patient columns expected: patient_id, age, sex,
smoking, betel_quid, alcohol.
Summaries: maximum, mean and top-two mean of q, the fraction with q > tau, the noisy-OR 1 - prod(1 - q) (as a
clipped logit), maximum and mean cancer probability and lesion area, lesion morphology and uncertainty.
make_fusion_model: L2-regularised logistic regression with an inner cross-validated penalty and Platt calibration.
"""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

IMAGE_FEATURES = ["noisy_or_logit", "max_q", "mean_q", "top2_mean_q", "frac_q_over_tau", "max_p_cancer",
                  "mean_p_cancer", "max_lesion_area", "mean_lesion_area", "max_mi", "mean_mi", "mean_entropy",
                  "min_margin", "mean_margin", "max_lesion_components", "mean_boundary_complexity"]
RISK_FACTORS = ["age", "sex", "smoking", "betel_quid", "alcohol"]
FEATURES = IMAGE_FEATURES + RISK_FACTORS


def patient_features(photos, patients, cfg):
    rows = []
    for pid, g in photos.groupby("patient_id", sort=True):
        q = np.clip(g["q"].to_numpy(float), 1e-6, 1 - 1e-6)
        noisy_or = np.clip(1 - np.prod(1 - q), 1e-6, 1 - 1e-6)
        rows.append({
            "patient_id": pid,
            "noisy_or_logit": float(np.clip(logit(noisy_or), -12, 12)),
            "max_q": q.max(), "mean_q": q.mean(), "top2_mean_q": np.sort(q)[::-1][:2].mean(),
            "frac_q_over_tau": float((q > cfg.concern_tau).mean()),
            "max_p_cancer": g["p_cancer"].max(), "mean_p_cancer": g["p_cancer"].mean(),
            "max_lesion_area": g["lesion_area"].max(), "mean_lesion_area": g["lesion_area"].mean(),
            "max_mi": g["mi"].max(), "mean_mi": g["mi"].mean(), "mean_entropy": g["entropy"].mean(),
            "min_margin": g["margin"].min(), "mean_margin": g["margin"].mean(),
            "max_lesion_components": g["lesion_components"].max(),
            "mean_boundary_complexity": g["boundary_complexity"].mean(),
        })
    table = pd.DataFrame(rows)
    return table.merge(patients[["patient_id"] + RISK_FACTORS], on="patient_id", how="left")


def make_fusion_model(cfg):
    search = GridSearchCV(LogisticRegression(max_iter=5000, class_weight="balanced"),
                          {"C": list(cfg.fusion_c_grid)}, scoring="neg_log_loss",
                          cv=StratifiedKFold(3, shuffle=True, random_state=cfg.seed))
    base = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("lr", search)])
    return CalibratedClassifierCV(base, method="sigmoid", cv=cfg.platt_folds)


def fit_fusion(features, y, cfg, columns=FEATURES):
    return make_fusion_model(cfg).fit(features[columns].to_numpy(float), np.asarray(y).astype(int))


def predict_fusion(model, features, columns=FEATURES):
    return model.predict_proba(features[columns].to_numpy(float))[:, 1]
