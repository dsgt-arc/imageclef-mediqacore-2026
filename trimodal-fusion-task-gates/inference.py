"""
inference.py
 
Entrypoint for DSGT's MEDIQA-CORE 2026 Task 1 submission.

"""

import argparse
import os
from pathlib import Path
import pandas as pd
import torch
from dataloading import (
    MultimodalCoreBTDataset,
    ProcessorMRI,
    ProcessorHistopathology,
)
from model import CoreBTTrimodalModelTaskGates


VALID_MODALITIES = {"text", "mri", "histopathology"}
BUNDLE_DIR = Path(__file__).parent / "inference_bundle"
CHECKPOINT_PATHS = [
    BUNDLE_DIR / "checkpoints" / f"fold_{i}.pth" for i in range(1, 6)
]
REPORT_EMBEDDINGS_PATH = BUNDLE_DIR / "report_embeddings_test.pt"
MRI_DIM = 768
HISTO_DIM = 768
REPORT_DIM = 4096

def parse_args():
    parser = argparse.ArgumentParser(
        description="MEDIQA-CORE 2026 Task 1 — DSGT inference entrypoint."
    )

    parser.add_argument("--reports_csv", required=True,
                        help="Path to test_reports.csv")
    parser.add_argument("--mri_dir", default=None, help="Path to MRI_test (unused)")
    parser.add_argument("--histopathology_dir", default=None,
                        help="Path to Pathology_test (unused)")
    parser.add_argument("--mri_embeddings_dir", default=None,
                        help="Path to MRI_Embeddings_test.zip")
    parser.add_argument("--histopathology_embeddings_dir", default=None,
                        help="Path to Pathology_Embeddings_test.zip")

    parser.add_argument(
        "--drop_modalities",
        default="none",
        help='Comma-separated modalities to drop. Valid values: "none", '
             '"text", "mri", "histopathology", or combinations (e.g. "mri,text").',
    )

    parser.add_argument("--output_csv", required=True,
                        help="Output predictions CSV")

    return parser.parse_args()


def parse_dropped_modalities(drop_modalities):
    if drop_modalities.lower() == "none":
        return set()

    dropped = {m.strip().lower() for m in drop_modalities.split(",")}
    invalid = dropped - VALID_MODALITIES
    if invalid:
        raise ValueError(
            f"Invalid modalities: {invalid}. "
            f"Valid modalities are {VALID_MODALITIES}"
        )
    return dropped

def load_ensemble(device):
    """Load all five fold checkpoints into a list of eval-mode models."""
    models = []
    for ckpt_path in CHECKPOINT_PATHS:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        model = CoreBTTrimodalModelTaskGates()
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        elif isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        model.eval()
        model.to(device)
        models.append(model)
    print(f"[ensemble] Loaded {len(models)} fold checkpoints")
    return models


def load_report_embeddings():
    """Load the dictionary of pre-computed report embeddings."""
    if not REPORT_EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Missing report embeddings bundle: {REPORT_EMBEDDINGS_PATH}"
        )
    emb = torch.load(REPORT_EMBEDDINGS_PATH, map_location="cpu")
    if not isinstance(emb, dict):
        raise ValueError(
            f"Expected dict[str, Tensor] in {REPORT_EMBEDDINGS_PATH}; "
            f"got {type(emb).__name__}"
        )
    print(f"[reports]  Loaded {len(emb)} pre-computed report embeddings")
    return emb

@torch.no_grad()
def predict_subject(
    subject_id,
    embed_mri,
    embed_histo,
    embed_report,
    mri_present,
    histo_present,
    report_present,
    dropped_modalities,
    models,
    device,
):
    """
    Run the 5-fold ensemble on a single subject and return label predictions.

    Modality dropping:
        - "mri" → mri_mask = 0 
        - "histopathology": histo_mask = 0
        - "text": report_mask = 0
    """
    if "mri" in dropped_modalities:
        embed_mri = torch.zeros(MRI_DIM)
        mri_present = False

    if "histopathology" in dropped_modalities:
        embed_histo = torch.zeros(HISTO_DIM)
        histo_present = False

    if "text" in dropped_modalities:
        embed_report = torch.zeros(REPORT_DIM)
        report_present = False

    em = embed_mri.float().unsqueeze(0).to(device)
    eh = embed_histo.float().unsqueeze(0).to(device)
    er = embed_report.float().unsqueeze(0).to(device)
    mask = torch.tensor(
        [[float(mri_present), float(histo_present), float(report_present)]],
        dtype=torch.float32,
        device=device,
    )

    l1_logits, lgg_logits, who_logits = [], [], []
    for model in models:
        l1, lgg, who = model(em, eh, er, mask)
        l1_logits.append(l1)
        lgg_logits.append(lgg)
        who_logits.append(who)

    l1_mean = torch.stack(l1_logits).mean(0)
    lgg_mean = torch.stack(lgg_logits).mean(0)
    who_mean = torch.stack(who_logits).mean(0)

    l1_pred = int(l1_mean.argmax(dim=1).item())
    lgg_pred = int(lgg_mean.argmax(dim=1).item())
    who_pred = int(who_mean.argmax(dim=1).item())

    l1_pred, lgg_pred, who_pred = apply_postprocessing(
        l1_mean, lgg_mean, who_mean, l1_pred, lgg_pred, who_pred
    )

    return {
        "level1_label": l1_pred,
        "lgghgg_label": lgg_pred,
        "who_grade_label": who_pred,
    }


def apply_postprocessing(l1_logits, lgg_logits, who_logits,
                         l1_pred, lgg_pred, who_pred,
                         threshold=0.80):
    """
    Two confidence-thresholded rules:

    Rule A: If level1=0 (GBM) with confidence >= threshold → lgghgg=1 (HGG).
    Rule B: If lgghgg=0 (LGG) with confidence >= threshold → who_grade=0
            (Grade 2). If lgghgg=1 (HGG) with confidence >= threshold → force the WHO Grade prediction 
            to Grade 3 or Grade 4 (whichever is more likely).
    """
    l1_probs = torch.softmax(l1_logits, dim=1)
    lgg_probs = torch.softmax(lgg_logits, dim=1)

    l1_conf = float(l1_probs.max(dim=1).values.item())
    lgg_conf = float(lgg_probs.max(dim=1).values.item())

    # Rule A
    if l1_pred == 0 and l1_conf >= threshold:
        lgg_pred = 1

    # Rule B
    if lgg_pred == 0 and lgg_conf >= threshold:
        who_pred = 0
    elif lgg_pred == 1 and lgg_conf >= threshold:
        who_adj = who_logits.clone()
        who_adj[:, 0] = float("-inf")
        who_pred = int(who_adj.argmax(dim=1).item())

    return l1_pred, lgg_pred, who_pred

def main():
    args = parse_args()
    dropped_modalities = parse_dropped_modalities(args.drop_modalities)

    print(f"[args] dropped modalities: {dropped_modalities or 'none'}")
    print(f"[args] reports_csv: {args.reports_csv}")
    print(f"[args] mri_embeddings_dir: {args.mri_embeddings_dir}")
    print(f"[args] histopathology_embeddings_dir: "
          f"{args.histopathology_embeddings_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    reports_df = pd.read_csv(args.reports_csv)
    processor_mri = ProcessorMRI()
    processor_histo = ProcessorHistopathology()

    ds = MultimodalCoreBTDataset(
        reports_csv=args.reports_csv,
        zip_path_mri=args.mri_embeddings_dir,
        zip_path_histo=args.histopathology_embeddings_dir,
        report_key="redacted_report",
        processor_mri=processor_mri,
        processor_histo=processor_histo,
    )

    report_embeddings = load_report_embeddings()
    models = load_ensemble(device)

    predictions = []
    n_missing_reports = 0

    for _, row in reports_df.iterrows():
        subject_id = str(row["subject_id"])

        try:
            data = ds.get_subject_data(subject_id)
        except KeyError:
            print(f"[warn] subject {subject_id} not in dataset; skipping")
            continue

        embed_mri = data["embed_mri"]
        embed_histo = data["embed_histo"]
        mri_present = bool(data["mri_mask"])
        histo_present = bool(data["histo_mask"])

        if subject_id in report_embeddings:
            embed_report = report_embeddings[subject_id]
            report_present = True
        else:
            embed_report = torch.zeros(REPORT_DIM)
            report_present = False
            n_missing_reports += 1

        pred = predict_subject(
            subject_id=subject_id,
            embed_mri=embed_mri,
            embed_histo=embed_histo,
            embed_report=embed_report,
            mri_present=mri_present,
            histo_present=histo_present,
            report_present=report_present,
            dropped_modalities=dropped_modalities,
            models=models,
            device=device,
        )

        predictions.append({
            "subject_id": subject_id,
            "level1_label": int(pred["level1_label"]),
            "lgghgg_label": int(pred["lgghgg_label"]),
            "who_grade_label": int(pred["who_grade_label"]),
        })

    output_df = pd.DataFrame(predictions)[
        ["subject_id", "level1_label", "lgghgg_label", "who_grade_label"]
    ]

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(args.output_csv, index=False)

    if n_missing_reports > 0:
        print(f"[warn] {n_missing_reports} subjects had no pre-computed report "
              f"embedding and were treated as having text modality absent.")
    print(f"[done] Wrote {len(output_df)} predictions to {args.output_csv}")


if __name__ == "__main__":
    main()