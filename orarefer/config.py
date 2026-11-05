"""Configuration of OraRefer.

Values stated in the paper are the defaults (encoder, image size, schedule length, loss weights, mouth-box padding,
MC samples, referral targets). Settings the paper does not state use standard working values; they are not tuned
and not necessarily the values of the paper's run. Load overrides from YAML with Config.from_yaml(path).
"""
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    data_root: str = "data/oral"
    images_subdir: str = "Images/Images"
    annotations: str = "Annotation.json"
    imagewise_csv: str = "Imagewise_Data.csv"
    patientwise_csv: str = "Patientwise_Data.csv"

    backbone: str = "facebook/dinov2-base"
    backbone_revision: str = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
    reassemble_layers: tuple = (3, 6, 9, 12)
    decoder_dim: int = 256
    raa_kernel: int = 3
    head_dropout: tuple = (0.5, 0.3)
    num_classes: int = 4
    class_names: tuple = ("healthy", "benign", "opmd", "cancer")
    seg_classes: tuple = ("background", "mouth", "lesion")

    img_size: int = 448
    batch_size: int = 16
    epochs: int = 20
    base_lr: float = 3e-4
    backbone_lr_mult: float = 0.1
    layer_decay: float = 0.75
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    grad_clip: float = 1.0
    num_workers: int = 4
    seed: int = 42

    full_frame_share: float = 0.3
    crop_jitter: tuple = (0.02, 0.15)
    box_pad_frac: float = 0.08
    min_mouth_area_frac: float = 0.02
    cancer_sampling_boost: float = 2.0

    lam_cls: float = 0.5
    lam_con: float = 0.1
    lam_raa: float = 0.05
    lam_boundary: float = 0.5
    lam_aux_seg: float = 0.4
    lam_aux_head: float = 0.3
    lam_consistency: float = 0.1
    tversky_alpha: float = 0.3
    tversky_beta: float = 0.7
    label_smoothing: float = 0.1
    supcon_temperature: float = 0.1

    lesion_threshold_grid: tuple = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    min_lesion_area_frac: float = 1e-4
    mc_samples: int = 30
    eval_max_side: int = 1024

    n_folds: int = 5
    inner_val_frac: float = 0.17
    concern_tau: float = 0.5
    fusion_c_grid: tuple = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
    platt_folds: int = 3

    target_sensitivity: float = 0.90
    delta: float = 0.05
    triage_alpha: float = 0.05
    calibration_parts: int = 5

    @property
    def images_dir(self):
        return Path(self.data_root) / self.images_subdir

    @classmethod
    def from_yaml(cls, path):
        values = yaml.safe_load(Path(path).read_text()) or {}
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        types = {f.name: f.type for f in dataclasses.fields(cls)}
        return cls(**{k: tuple(v) if types[k] in (tuple, "tuple") and isinstance(v, list) else v
                      for k, v in values.items()})

    def to_dict(self):
        return dataclasses.asdict(self)
