# OraRefer

**Segmentation-Guided Multi-Photograph Fusion for Oral Cancer Screening with Guaranteed Patient-Level Sensitivity**

Rupam Mukherjee\*, Mehakdeep Singh\*, Shirin Dasgupta, Subhamoy Mandal<br>
Indian Institute of Technology Kharagpur · \*equal contribution

[Paper (arXiv:2611.08360)](https://arxiv.org/abs/2611.08360) · [Data access](#data) · [Model weights](#model-weights) · [Citation](#citation)

---

Oral cancer and oral potentially malignant disorders (OPMD) are visible on the oral mucosa, so smartphone
photographs can support screening. But screening refers **patients**, not photographs: a patient is usually
photographed several times, and a referral rule should miss no more than a set share of patients with disease.
OraRefer:

1. **Reads each photograph** with a segmentation-guided DINOv2 model. The model finds the mouth itself, so inference
   needs no annotation.
2. **Combines all photographs of a patient** with risk factors into one patient score.
3. **Refers** the patient, through either:
   - a threshold whose sensitivity is guaranteed with a chosen confidence; or
   - Mondrian conformal triage: refer, clinician review or routine care.

Both referral rules are calibrated on held-out patients without retraining, so each clinic can set its own
guaranteed operating point on a local calibration sample.

<p align="center">
  <img src="assets/orarefer-pipeline.png" alt="OraRefer pipeline" width="100%">
</p>

*Overview.*
- *(a) Image model.* Pass 1 predicts the mouth box (dashed). Pass 2 segments the crop (Ŝ) and pools its tokens with
  the lesion map Ŝ_ℓ.
- *(b) Aggregation.* Per-photograph outputs are aggregated per patient.
- *(c) Referral.* The threshold t on the patient score s and Mondrian triage (C: OPMD or cancer, N: neither) are
  calibrated on held-out patients without refitting.

*Shown: a held-out patient with OPMD from the dataset of Piyarathne et al. (2024).*

## Contents

- [Method](#method)
- [Results reported in the paper](#results-reported-in-the-paper)
- [Intended use](#intended-use)
- [What this repository contains](#what-this-repository-contains)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Data](#data)
- [Usage](#usage)
- [Configuration](#configuration)
- [Model weights](#model-weights)
- [Licence](#licence)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

## Method

**Image model.**
- **Encoder:** a DINOv2 ViT-B/14, fine-tuned end to end with layer-wise learning-rate decay.
- **Decoder:** a DPT decoder segments background, mouth and lesion. Inside it, region-affinity attention aggregates
  each token over its 3×3 neighbourhood with learned affinity weights.
- **Classifier head:** receives the class token, the mean token, the lesion-weighted token mean and the predicted
  lesion mass, so the class decision is conditioned on the predicted lesion.
- **Training loss:**
  - segmentation: cross-entropy, Tversky and boundary terms;
  - label-smoothed classification;
  - supervised contrastive and region-affinity terms;
  - auxiliary losses.

**Self-localisation.** Training mixes full frames with mouth crops. At test time:
1. A first pass on the full frame predicts the mouth.
2. Its bounding box, padded by 8%, is cropped.
3. A second pass segments and classifies the crop.

**Patient-level fusion.** Each photograph yields three kinds of output:
- **Class probabilities**, corrected from the sampling to the training class frequencies and temperature-scaled. Let
  q be the probability of OPMD or cancer.
- **Lesion morphology:** lesion area, number of lesion components and boundary complexity.
- **Uncertainty** from 30 Monte Carlo dropout samples: mutual information, entropy and top-two margin.

Per patient, q is summarised by its maximum, mean and top-two mean, the fraction of photographs with q > 0.5, and the
noisy-OR. These features are added:
- the maximum and mean cancer probability and lesion area;
- the lesion morphology and the uncertainty.

Together with age, sex, smoking, betel-quid and alcohol use, these features feed a calibrated L2 logistic
regression.

**Two-level cross-fitting.** The fusion model must see out-of-sample image outputs, both in training and at test
time. With K folds:
- the image model M₋{f,f′} is trained without folds f and f′;
- fusion training features of fold f′ come from M₋{f,f′};
- test patients in fold f are scored through the K − 1 models M₋{f,f′}, and their scores are averaged in logit
  space.

**Referral.** A patient is *referable* if any of their photographs shows OPMD or cancer.

For exchangeable patients with continuous scores, let s₍₁₎ ≤ … ≤ s₍ₙ₎ be the scores of n referable calibration
patients. The threshold t = s₍ₖ\*₎ with

  k\* = max{k : Pr[Bin(n, 1 − τ) ≥ k] ≥ 1 − δ}

guarantees Pr[sensitivity ≥ τ] ≥ 1 − δ for new patients. It exists for n ≥ ⌈ln δ / ln τ⌉, which is 29 for τ = 0.90
and δ = 0.05.

Mondrian conformal triage decides by the patient's prediction set:
- only the referable class: refer;
- only the other class: routine care;
- both or neither: clinician review.

## Results reported in the paper

On 3,000 photographs of 714 patients, with patient-level five-fold cross-validation:

| | Result |
|---|---|
| Image model, four-class macro AUROC | 0.893 |
| Image model, macro-F1 | 0.704 |
| Patient-level AUROC, OraRefer | 0.919 |
| Patient-level AUROC, attention-based multiple-instance learning (ABMIL) | 0.890 |
| Sensitivity of the guaranteed threshold (τ = 0.90, δ = 0.05) | 0.950 |
| Specificity at that operating point | 0.610 |
| Patients with cancer detected | 58 of 61 |

These numbers come from the paper's run. This repository implements the method as the paper describes it. Settings
the paper does not state use standard working values here (not tuned, and not necessarily the values of the
paper's run), so results obtained with the released code will differ.

## Intended use

This code is for research only. It is not a medical device, it has not been validated prospectively, and it must
not be used for diagnosis or clinical decisions.

## What this repository contains

```
OraRefer/
├── orarefer/
│   ├── model.py         DINOv2 + DPT decoder with region-affinity attention, lesion-guided pooling head
│   ├── losses.py        segmentation, classification, contrastive, region-affinity and auxiliary losses
│   ├── train.py         training of one image model; checkpoint, temperature and lesion-threshold selection
│   ├── inference.py     annotation-free two-pass inference with MC-dropout uncertainty
│   ├── calibration.py   prior correction, temperature scaling, MC-dropout summaries
│   ├── data.py          dataset loading, duplicate-photograph grouping
│   ├── folds.py         patient-level stratified folds (duplicates kept in one fold), internal validation split
│   ├── dataset.py       training dataset (full frames and mouth crops), class sampler (cancer ×2)
│   ├── transforms.py    resizing, mean padding, augmentation, normalisation
│   ├── fusion.py        patient features and the calibrated fusion model
│   ├── crossfit.py      two-level cross-fitting plan and logit-space averaging
│   ├── referral.py      guaranteed-sensitivity threshold, conformal threshold, Mondrian triage
│   ├── stats.py         DeLong intervals and tests, patient-cluster bootstrap
│   └── config.py        configuration (defaults in configs/default.yaml)
├── scripts/             command-line entry points (see Usage)
└── configs/default.yaml
```

**Not included:**

| Not included | Notes |
|---|---|
| Trained model weights | Available on request; see [Model weights](#model-weights) |
| The dataset, or anything derived from it | See [Data](#data) |
| The paper run's values of settings the paper does not state | The defaults here are standard working values, not tuned |
| Baselines, ablations and the analysis code behind the paper's tables and figures | |
| A driver that trains all cross-fitting models | Train each model with `scripts/train_image_model.py` |

## Installation

```bash
git clone https://github.com/ZenAesthete/OraRefer.git
cd OraRefer
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

Requires Python ≥ 3.10 and PyTorch ≥ 2.2. Dependencies are listed in `pyproject.toml` and `requirements.txt`. For
GPU training, first install the PyTorch build for your CUDA version
([instructions](https://pytorch.org/get-started/locally/)).

## Quick start

**Use the referral toolkit on your own scores.** `orarefer.referral` is model-agnostic, so it works with patient
scores from any classifier:

```python
from orarefer.referral import guaranteed_threshold, conformal_threshold, mondrian_pvalues, triage_actions

# y_cal: 1 = referable, 0 = not; s_cal: scores of held-out calibration patients; s_new: scores of new patients
t, certified = guaranteed_threshold(y_cal, s_cal, target=0.90, delta=0.05)   # P(sensitivity >= 0.90) >= 0.95
refer = s_new >= t

t_mean, _ = conformal_threshold(y_cal, s_cal, target=0.90)                    # E[sensitivity] >= 0.90

_, actions = triage_actions(mondrian_pvalues(s_cal, y_cal, s_new), alpha=0.05)
# actions: "refer", "clinician_review" or "routine" for each new patient
```

`certified` is `False` when there are too few referable calibration patients for the guarantee: fewer than 29 for
τ = 0.90 and δ = 0.05.

## Data

The paper uses the dataset of annotated oral cavity photographs by Piyarathne et al.:

| | |
|---|---|
| Contents | 3,000 smartphone photographs of 714 patients with mouth and lesion polygons and patient risk factors |
| Article | N. S. Piyarathne et al., *Oral Oncology* 156:106946, 2024, doi:10.1016/j.oraloncology.2024.106946 |
| Data | Zenodo, doi:10.5281/zenodo.10664056 |
| Access | Restricted. Request it on Zenodo with an account linked to an institutional email address, and follow the record's terms |
| Licence | CC BY-NC-ND 4.0 |

Apart from the patient shown in the overview figure, this repository distributes no images, annotations, or
anything derived from them. Once access is granted, place the files as follows:

```
data/oral/
├── Images/Images/*.jpg
├── Annotation.json          COCO polygons of the mouth and the lesions
├── Imagewise_Data.csv       photograph, patient and category (healthy, benign, OPMD, cancer)
└── Patientwise_Data.csv     age, sex, smoking, betel quid, alcohol
```

Set `data_root` in the config if the files are elsewhere. Column names are matched tolerantly (case, spaces,
punctuation).

Patients who share an identical photograph are grouped. Each group stays in one fold and one calibration part.

## Usage

Run the scripts from the repository root. The `--config` default, `configs/default.yaml`, is relative to the working
directory. Inference reads its configuration from the checkpoint.

### 0. Patient table and folds

```bash
python scripts/prepare_patients.py --out-dir outputs
```

This writes two files:
- `outputs/patients.csv`: patient_id, risk factors, worst_category, referable, dup_group, fold.
- `outputs/photos.csv`: file, patient_id, category, dup_group, fold.

The folds are the same ones that training uses.

### 1. Train the image models

`orarefer.crossfit.crossfit_plan(5)` lists all 15 models:
- **10 pair models** M₋{f,f′}, one per pair of folds. Two-level cross-fitting uses these.
- **5 fold models** M₋{f}, one per held-out fold. These give the image-level out-of-fold results.

Each call trains one model:

```bash
python scripts/train_image_model.py --held-out 0 1 --out outputs/pair01.pt    # M_-{0,1}
python scripts/train_image_model.py --held-out 0   --out outputs/fold0.pt     # M_-{0}
```

Inside the training folds, 17% of the patients are held out to select:
- the checkpoint (macro AUROC);
- the temperature;
- the lesion-mask threshold.

The temperature and the threshold are fitted through the same annotation-free two-pass inference that is used at
test time.

A checkpoint stores:
- the weights;
- the sampling and training class frequencies;
- the temperature and the lesion threshold;
- the configuration.

The paper's models were trained on a 16 GB V100 GPU.

### 2. Per-photograph outputs (no annotation needed)

```bash
python scripts/predict_photos.py --checkpoint outputs/pair01.pt --images path/to/photos --out photos_pair01.csv \
    --patient-from-filename
```

`--images` is a flat folder of `.jpg`, `.jpeg` or `.png` files; subfolders are not searched. The output has one row
per photograph:

| Column | Meaning |
|---|---|
| `file` | Photograph file name |
| `patient_id` | Parsed from the dataset's file names (`<patient>-<photo>.jpg`), with `--patient-from-filename` only |
| `p_healthy`, `p_benign`, `p_opmd`, `p_cancer` | Corrected class probabilities (mean over MC dropout) |
| `q` | Probability of OPMD or cancer (`p_opmd + p_cancer`) |
| `lesion_area`, `lesion_components`, `boundary_complexity` | Predicted lesion morphology |
| `mi`, `entropy`, `margin` | MC-dropout uncertainty |
| `box_x0`, `box_y0`, `box_x1`, `box_y1`, `box_fallback` | Predicted mouth box; `box_fallback` is 1 if the full frame was used |

### 3. Patient scores

For held-out fold f, the fusion model is trained on folds f′ ≠ f, each scored by M₋{f,f′}. The patients of fold f
are scored by every M₋{f,f′}, and the K − 1 scores are averaged in logit space.

`orarefer.crossfit.crossfit_patient_scores` implements the full scheme. Its input is a dict mapping each model name
to that model's per-photograph outputs, with a `fold` column. Merge `fold` in from `outputs/photos.csv` on `file`.
Then merge `referable` and `dup_group` into the function's output before step 4.

`scripts/fit_patient_model.py` does a single fit, from per-photograph outputs with a `patient_id` column:

```bash
python scripts/fit_patient_model.py --train-photos train_photos.csv --test-photos fold0_photos.csv \
    --patients outputs/patients.csv --out scores_fold0.csv
```

It copies `referable`, and `fold` and `dup_group` if present, from `patients.csv` to the output. Concatenate the
scores of all held-out folds for step 4.

### 4. Referral and triage

```bash
python scripts/calibrate_referral.py --scores scores.csv --out referral.csv
```

`scores.csv` should have `patient_id`, `score`, `referable` and `fold`. It can also have `dup_group`, for patients who
share a photograph.
- **Calibration:** each fold is split into five label-stratified parts. Each part is scored with the threshold and
  p-values calibrated on the other four.
- **Output:** the decisions of the guaranteed and conformal thresholds, and the triage action for every patient.
- **Printed:** sensitivity, specificity and triage shares.
- **Warning:** printed when a calibration part has too few referable patients for the guarantee.

## Configuration

`configs/default.yaml` lists the settings stated in the paper:

| Setting | Value |
|---|---|
| Backbone | `facebook/dinov2-base` (ViT-B/14) |
| Image size, batch size, epochs | 448 px, 16, 20 |
| Optimiser | AdamW, base learning rate 3 × 10⁻⁴ |
| Tversky α, β | 0.3, 0.7 |
| λ_cls, λ_con, λ_raa | 0.5, 0.1, 0.05 |
| Cancer sampling | twice as often as the other classes |
| Mouth-box padding | 8% |
| MC dropout samples | 30 |
| Folds; internal validation share | 5; 17% |
| Cut-off c for the fraction of photographs with q > c | 0.5 |
| Target sensitivity τ, confidence δ, triage α | 0.90, 0.05, 0.05 |
| Calibration parts per fold | 5 |

All other settings, with their defaults, are in `orarefer/config.py`. Override any of them in a YAML file passed
with `--config`.

## Model weights

Trained weights are not distributed with this repository. To request them for non-commercial research, open an
issue (see [Contact](#contact)). Weights trained on the dataset remain subject to the dataset's terms.

## Licence

| Component | Licence |
|---|---|
| This code | Apache-2.0 (see [LICENSE](LICENSE)) |
| DINOv2 backbone (`facebook/dinov2-base`) | Apache-2.0 |
| Dataset | CC BY-NC-ND 4.0, licensed separately by its authors |

## Citation

If you use this code, please cite the paper and the dataset:

```bibtex
@misc{mukherjee2026orarefer,
  title         = {OraRefer: Segmentation-Guided Multi-Photograph Fusion for Oral Cancer Screening with
                   Guaranteed Patient-Level Sensitivity},
  author        = {Mukherjee, Rupam and Singh, Mehakdeep and Dasgupta, Shirin and Mandal, Subhamoy},
  year          = {2026},
  eprint        = {2611.08360},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2611.08360}
}

@article{piyarathne2024oral,
  title   = {A comprehensive dataset of annotated oral cavity images for diagnosis of oral cancer and oral
             potentially malignant disorders},
  author  = {Piyarathne, N. S. and Liyanage, S. N. and Rasnayaka, R. M. S. G. K. and others},
  journal = {Oral Oncology},
  volume  = {156},
  pages   = {106946},
  year    = {2024},
  doi     = {10.1016/j.oraloncology.2024.106946}
}
```

## Acknowledgements

- Piyarathne et al., for making the annotated oral photograph dataset available.
- DINOv2 (Oquab et al., *TMLR* 2024), for the image encoder.
- DPT (Ranftl et al., *ICCV* 2021), for the dense-prediction decoder design.
- RAA-MIL (Mukherjee et al., *ISBI* 2026), for region-affinity attention.

## Contact

For questions, and to request the model weights, open an
[issue](https://github.com/ZenAesthete/OraRefer/issues). For a weights request, state your name, institution and
intended non-commercial use; the authors will follow up by email.
