"""Loading of the oral-photograph dataset (Piyarathne et al., Zenodo 10664056; not distributed here).

Reads the COCO annotation file (mouth and lesion polygons), the image-wise CSV (category per photograph) and the
patient-wise CSV (age, sex, smoking, betel quid, alcohol). Photographs are decoded with their EXIF orientation.
Patients who share a pixel-identical photograph are joined into one duplicate group, which is kept in one fold and
one calibration part. A patient is referable if any of their photographs shows OPMD or cancer.
"""
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

CATEGORY_ALIASES = {"healthy": "healthy", "normal": "healthy", "benign": "benign", "opmd": "opmd",
                    "oralpotentiallymalignantdisorder": "opmd", "oca": "cancer", "oscc": "cancer",
                    "oralcancer": "cancer", "cancer": "cancer", "carcinoma": "cancer", "malignant": "cancer"}
REFERABLE = ("opmd", "cancer")


def _key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def find_col(df, *candidates, required=True):
    norm = {_key(c): c for c in df.columns}
    for c in candidates:
        if _key(c) in norm:
            return norm[_key(c)]
    for c in candidates:
        for k, orig in norm.items():
            if k.startswith(_key(c)):
                return orig
    if required:
        raise KeyError(f"none of {candidates} found in columns {list(df.columns)}")
    return None


def norm_category(x):
    s = re.sub(r"[^a-z]", "", str(x).lower())
    if s in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[s]
    for k, v in CATEGORY_ALIASES.items():
        if s.startswith(k):
            return v
    raise ValueError(f"unrecognised category {x!r}")


def parse_yes_no(series):
    m = {"yes": 1, "y": 1, "1": 1, "true": 1, "no": 0, "n": 0, "0": 0, "false": 0}
    return series.astype(str).str.strip().str.lower().map(m).astype(float)


def norm_pid(s):
    return re.sub(r"[-_\s]+", "-", str(s).strip().upper())


def patient_of(file_name):
    stem = Path(str(file_name).strip()).stem
    parts = re.split(r"[-_]", stem)
    return norm_pid("-".join(parts[:2])) if len(parts) >= 2 else norm_pid(stem)


def as_jpg(name):
    name = Path(str(name).strip()).name
    return name if name.lower().endswith((".jpg", ".jpeg", ".png")) else name + ".jpg"


def load_coco(cfg):
    coco = json.loads((Path(cfg.data_root) / cfg.annotations).read_text())
    names = {int(c["id"]): str(c["name"]).strip().lower() for c in coco["categories"]}
    kind = {}
    for i, n in names.items():
        if any(k in n for k in ("oral", "cavity", "mouth")):
            kind[i] = "mouth"
        elif "lesion" in n:
            kind[i] = "lesion"
    if set(kind.values()) != {"mouth", "lesion"}:
        raise RuntimeError(f"cannot identify mouth and lesion categories in {names}")
    id2file = {im["id"]: Path(im["file_name"]).name for im in coco["images"]}
    out = {f: [] for f in id2file.values()}
    for a in coco["annotations"]:
        f = id2file.get(a.get("image_id"))
        if f is not None and a.get("category_id") in kind:
            out[f].append({**a, "category": kind[a["category_id"]]})
    return out


def _fill(mask, segmentation):
    if not segmentation or isinstance(segmentation, dict):
        return
    polys = [segmentation] if isinstance(segmentation[0], (int, float)) else segmentation
    for poly in polys:
        if isinstance(poly, (list, tuple)) and len(poly) >= 6:
            pts = np.round(np.asarray(poly, np.float32).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)


def masks(anns, H, W):
    mouth, lesion = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    for a in anns:
        _fill(mouth if a["category"] == "mouth" else lesion, a.get("segmentation"))
    seg = np.zeros((H, W), np.uint8)
    seg[mouth == 1] = 1
    seg[lesion == 1] = 2
    if not (seg > 0).any():
        return seg, None
    ys, xs = np.where(seg > 0)
    return seg, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def open_rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def pixel_hashes(paths):
    out = []
    for p in paths:
        x = open_rgb(p)
        out.append(hashlib.sha256(str(x.shape).encode() + x.tobytes()).hexdigest())
    return out


def duplicate_groups(images):
    parent = {p: p for p in images["patient_id"].unique()}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for _, g in images.groupby("sha256"):
        ps = sorted(g["patient_id"].unique())
        for q in ps[1:]:
            ra, rb = find(ps[0]), find(q)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {p: find(p) for p in parent}


def load_patient_table(cfg):
    pat = pd.read_csv(Path(cfg.data_root) / cfg.patientwise_csv)
    sex = pat[find_col(pat, "Gender", "Sex")].astype(str).str.strip().str.upper().str[0]
    out = pd.DataFrame({
        "patient_id": pat[find_col(pat, "Patient ID", "patient_id", "PatientID")].map(norm_pid),
        "age": pd.to_numeric(pat[find_col(pat, "Age")], errors="coerce"),
        "sex": sex.map({"M": 1.0, "F": 0.0}),
        "smoking": parse_yes_no(pat[find_col(pat, "Smoking")]),
        "betel_quid": parse_yes_no(pat[find_col(pat, "Chewing_Betel_Quid", "Betel")]),
        "alcohol": parse_yes_no(pat[find_col(pat, "Alcohol")]),
    })
    return out.drop_duplicates("patient_id").reset_index(drop=True)


def load_metadata(cfg):
    anns = load_coco(cfg)
    iw = pd.read_csv(Path(cfg.data_root) / cfg.imagewise_csv)
    files = iw[find_col(iw, "Image Name", "Image", "Image ID")].map(as_jpg)
    category = iw[find_col(iw, "Category")].map(norm_category)
    images = pd.DataFrame({"file": files, "patient_id": files.map(patient_of), "category": category})
    images["cat_idx"] = images["category"].map({c: i for i, c in enumerate(cfg.class_names)}).astype(int)
    keep = images["file"].map(lambda f: (cfg.images_dir / f).exists()) & images["file"].isin(set(anns))
    images = images[keep].drop_duplicates("file").reset_index(drop=True)
    images["sha256"] = pixel_hashes([cfg.images_dir / f for f in images["file"]])
    images["dup_group"] = images["patient_id"].map(duplicate_groups(images))

    patients = load_patient_table(cfg)
    patients = patients[patients["patient_id"].isin(set(images["patient_id"]))].reset_index(drop=True)
    missing = set(images["patient_id"]) - set(patients["patient_id"])
    if missing:
        raise RuntimeError(f"{len(missing)} patients have photographs but no patient-wise record")
    worst = images.groupby("patient_id")["cat_idx"].max()
    patients["worst_category"] = patients["patient_id"].map(worst).map(dict(enumerate(cfg.class_names)))
    patients["referable"] = patients["worst_category"].isin(REFERABLE).astype(int)
    patients["dup_group"] = patients["patient_id"].map(images.groupby("patient_id")["dup_group"].first())
    return images, patients
