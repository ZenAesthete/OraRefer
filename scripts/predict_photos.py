"""Per-photograph outputs for a folder of photographs, with no annotation (two-pass self-localisation).

  python scripts/predict_photos.py --checkpoint outputs/fold0.pt --images path/to/photos --out photos.csv

Writes one row per photograph: corrected class probabilities, q = P(OPMD or cancer), lesion area, number of lesion
components, boundary complexity, mutual information, entropy, top-two margin, the predicted mouth box and a
fallback flag. With --patient-from-filename, patient_id is parsed from the file name (dataset convention
<patient>-<photo>.jpg). Trained weights are not distributed; train a model or contact the authors.
"""
import argparse

import torch

from orarefer.inference import predict_folder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--patient-from-filename", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = predict_folder(args.checkpoint, args.images, args.device, args.patient_from_filename)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} photographs to {args.out}")


if __name__ == "__main__":
    main()
