"""
Generate ensemble predictions on an evaluation set using K best fold models.

Two independent dimensions of the model are auto-detected from each
checkpoint's state_dict (override with --model_variant / --arch):

  1. Level1 head size:
     - 4-class: original (corebt_multimodal_kfold_selfattn.py /
                          corebt_multimodal_kfold_llm.py)
     - 3-class: "Other / NEC" dropped (*_3class.py variants)

  2. Fusion architecture:
     - selfattn: MultimodalSelfAttnBlock stack (corebt_multimodal_kfold_selfattn*)
     - gated:    simple gated fusion, no attention (corebt_multimodal_kfold_llm*)

When checkpoints are 4-class, the level1 logits column for class 3 is
discarded before argmax, so the final predictions are always in {0, 1, 2}.
This makes 4-class and 3-class ensembles directly comparable / fusable.
Mixing selfattn and gated checkpoints in the same ensemble is also fine —
each checkpoint's architecture is detected independently.

Usage:
    # 3-class single-seed ensemble
    python generate_ensemble_predictions.py \
        --checkpoints_dir /path/to/checkpoints/selfattn_3class \
        --eval_csv /path/to/eval.csv \
        --mri_zip /path/to/MRI_Embeddings_eval.zip \
        --histo_zip /path/to/Pathology_Embeddings_eval.zip \
        --report_zip /path/to/Report_Embeddings_radbert_eval.zip \
        --output_dir /path/to/predictions \
        --n_folds 5

    # Original 4-class ensemble — same command, level1 is collapsed to 3 classes
    # at output (--model_variant defaults to "auto").
"""

import os
import io
import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.modules.multimodal_selfattn_block import MultimodalSelfAttnBlock


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_CONF_THRESHOLD = 0.80
EXCLUDE_IDS = {"CoReBT-0065", "CoReBT-0098", "CoReBT-0129", "CoReBT-0170"}

# When ensembling, we always emit level1 predictions in {0, 1, 2}. A 4-class
# model's class-3 logit is dropped before averaging.
LEVEL1_NUM_OUTPUT_CLASSES = 3

LABEL_DICTS = {
    "level1":    {0: 0, 1: 1, 2: 2, 3: 3},   # for label *encoding* in the dataset
    "lgghgg":    {0: 0, 1: 1},
    "who_grade": {0: 0, 1: 1, 2: 2},
}


# ─────────────────────────────────────────────────────────────────────────────
# Embedding loaders (same as main script)
# ─────────────────────────────────────────────────────────────────────────────

class MRIProcessor:
    def __init__(self, pooling: str = "mean"):
        self.pooling = pooling

    def _pool(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1: return t
        if self.pooling == "mean": return t.mean(dim=0)
        if self.pooling == "max":  return t.max(dim=0).values
        if self.pooling == "cls":  return t[0]
        raise ValueError(f"Unknown pooling: {self.pooling}")

    def load(self, zip_path: str) -> dict:
        loaded = {}
        with zipfile.ZipFile(zip_path, "r") as zf:
            files = [fi for fi in zf.infolist() if fi.filename.endswith(".pt")]
            print(f"[MRI] Found {len(files)} .pt files in {Path(zip_path).name}")
            for fi in tqdm(files, desc="Loading MRI", leave=False):
                t = torch.load(io.BytesIO(zf.read(fi.filename)), map_location="cpu")
                t = self._pool(t)
                key = os.path.basename(fi.filename).replace(".pt", "").split("-mri")[0]
                loaded[key] = t
        dim = next(iter(loaded.values())).shape[0]
        print(f"[MRI] Loaded {len(loaded)} subjects  dim={dim}")
        return loaded


class HistoProcessor:
    def __init__(self, aggregation: str = "mean"):
        self.aggregation = aggregation

    def _load_pt_tensor(self, payload: bytes, source_name: str) -> torch.Tensor:
        tensor = torch.load(io.BytesIO(payload), map_location="cpu")
        if isinstance(tensor, dict):
            tensor = tensor["last_layer_embed"]
        if not isinstance(tensor, torch.Tensor):
            tensor = torch.as_tensor(tensor)
        return tensor.float()

    def load(self, zip_path: str) -> dict:
        study_tensors: dict = defaultdict(list)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for fi in tqdm(zf.infolist(), desc="Loading Histo", leave=False):
                if fi.is_dir():
                    continue

                if fi.filename.endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(zf.read(fi.filename)), "r") as inner_zf:
                        for inner_fi in inner_zf.infolist():
                            if inner_fi.is_dir() or not inner_fi.filename.endswith(".pt"):
                                continue
                            t = self._load_pt_tensor(inner_zf.read(inner_fi.filename), inner_fi.filename)
                            key = os.path.basename(inner_fi.filename).replace(".pt", "").split("-WSI")[0]
                            study_tensors[key].append(t)
                    continue

                if not fi.filename.endswith(".pt"):
                    continue

                t = self._load_pt_tensor(zf.read(fi.filename), fi.filename)
                key = os.path.basename(fi.filename).replace(".pt", "").split("-WSI")[0]
                study_tensors[key].append(t)
        aggregated = {}
        for k, tensors in tqdm(study_tensors.items(), desc="Aggregating Histo", leave=False):
            stacked = torch.stack(tensors)
            aggregated[k] = stacked.mean(dim=0) if self.aggregation == "mean" \
                            else stacked.median(dim=0).values
        if not aggregated:
            raise ValueError(
                f"No histology embeddings could be loaded from {zip_path}. "
                "Expected flat .pt files or per-subject zip archives containing .pt files."
            )
        dim = next(iter(aggregated.values())).shape[0]
        print(f"[Histo] Loaded {len(aggregated)} subjects  dim={dim}")
        return aggregated


class ReportEmbedProcessor:
    """Loads pre-extracted LLM report embeddings from a zip of .pt files."""

    def load(self, zip_path: str) -> dict:
        loaded = {}
        with zipfile.ZipFile(zip_path, "r") as zf:
            files = [fi for fi in zf.infolist() if fi.filename.endswith(".pt")]
            print(f"[Report] Found {len(files)} .pt files in {Path(zip_path).name}")
            for fi in tqdm(files, desc="Loading Reports", leave=False):
                t = torch.load(io.BytesIO(zf.read(fi.filename)), map_location="cpu")
                if t.dim() > 1:
                    t = t.squeeze(0)
                key = os.path.basename(fi.filename).replace(".pt", "")
                loaded[key] = t
        dim = next(iter(loaded.values())).shape[0]
        print(f"[Report] Loaded {len(loaded)} subjects  dim={dim}")
        return loaded


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class CoreBTTrimodalDataset(Dataset):
    def __init__(self, df, embeds_mri, embeds_histo, embeds_report,
                 mri_dim, histo_dim, report_dim,
                 z_score=False):
        df = df[~df["subject_id"].isin(EXCLUDE_IDS)].reset_index(drop=True)
        self.embeds_mri    = embeds_mri
        self.embeds_histo  = embeds_histo
        self.embeds_report = embeds_report
        self.mri_dim    = mri_dim
        self.histo_dim  = histo_dim
        self.report_dim = report_dim
        self.z_score    = z_score
        self.subject_ids = df["subject_id"].tolist()
        
        # For eval set, labels may not be present
        self.all_labels  = []
        if "level1_label" in df.columns:
            self.all_labels = [
                {"level1":    int(r["level1_label"]),
                 "lgghgg":    int(r["lgghgg_label"]),
                 "who_grade": int(r["who_grade_label"])}
                for _, r in df.iterrows()
            ]
        else:
            self.all_labels = [
                {"level1": -1, "lgghgg": -1, "who_grade": -1}
                for _ in range(len(df))
            ]

    def __len__(self): 
        return len(self.subject_ids)

    def __getitem__(self, idx):
        sid = self.subject_ids[idx]
        raw = self.all_labels[idx] if self.all_labels else {"level1": -1, "lgghgg": -1, "who_grade": -1}

        hm = sid in self.embeds_mri
        hh = sid in self.embeds_histo
        hr = sid in self.embeds_report

        e_mri    = self.embeds_mri[sid].float()    if hm else torch.zeros(self.mri_dim)
        e_histo  = self.embeds_histo[sid].float()  if hh else torch.zeros(self.histo_dim)
        e_report = self.embeds_report[sid].float() if hr else torch.zeros(self.report_dim)

        if self.z_score:
            if hm: e_mri   = (e_mri   - e_mri.mean())   / (e_mri.std()   + 1e-8)
            if hh: e_histo = (e_histo - e_histo.mean()) / (e_histo.std() + 1e-8)
            if hr: e_report = (e_report - e_report.mean()) / (e_report.std() + 1e-8)

        mask = torch.tensor([float(hm), float(hh), float(hr)], dtype=torch.float32)
        
        if self.all_labels:
            labels = torch.tensor([
                LABEL_DICTS["level1"][raw["level1"]],
                LABEL_DICTS["lgghgg"][raw["lgghgg"]],
                LABEL_DICTS["who_grade"][raw["who_grade"]],
            ], dtype=torch.long)
        else:
            labels = torch.tensor([-1, -1, -1], dtype=torch.long)

        return e_mri, e_histo, e_report, mask, labels, sid


# ─────────────────────────────────────────────────────────────────────────────
# Model (same as main script)
# ─────────────────────────────────────────────────────────────────────────────

class ModalityEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
    def forward(self, x): return self.net(x)


class CoreBTTrimodalModel(nn.Module):
    """
    Unified model that supports both architecture variants:
      - use_selfattn=True  : adds MultimodalSelfAttnBlock fusion stack between
                             encoders and gate (matches corebt_multimodal_kfold_selfattn*)
      - use_selfattn=False : straight encoders -> gate -> weighted sum
                             (matches corebt_multimodal_kfold_llm*)

    Everything else (encoders, gate Sequential, shared_proj, heads) is identical
    across variants, so checkpoints differ only by the presence of fusion_blocks.*
    keys in their state_dict. The auto-detect path uses that to choose.
    """
    def __init__(self, mri_dim, histo_dim, report_dim,
                 latent_dim=32, proj_dim=16, dropout=0.5,
                 report_bottleneck=256, num_blocks=2, num_heads=4,
                 level1_classes=4, use_selfattn=True):
        super().__init__()
        self.level1_classes = level1_classes
        self.use_selfattn = use_selfattn

        self.report_compress = nn.Sequential(
            nn.Linear(report_dim, report_bottleneck),
            nn.LayerNorm(report_bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.enc_mri    = ModalityEncoder(mri_dim,           latent_dim, dropout)
        self.enc_histo  = ModalityEncoder(histo_dim,         latent_dim, dropout)
        self.enc_report = ModalityEncoder(report_bottleneck, latent_dim, dropout)

        # Only present in the selfattn variant. We allocate a ModuleList either
        # way so attribute lookups are valid; for gated-only it's empty and
        # never carries state_dict keys.
        if use_selfattn:
            self.fusion_blocks = nn.ModuleList([
                MultimodalSelfAttnBlock(latent_dim, num_heads, dropout)
                for _ in range(num_blocks)
            ])
        else:
            self.fusion_blocks = nn.ModuleList()

        self.gate = nn.Sequential(
            nn.Linear(3 * latent_dim, 3),
        )

        self.shared_proj = nn.Sequential(
            nn.Linear(latent_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_level1    = nn.Linear(proj_dim, level1_classes)
        self.head_lgghgg    = nn.Linear(proj_dim, 2)
        self.head_who_grade = nn.Linear(proj_dim, 3)

    def forward(self, e_mri, e_histo, e_report, mask):
        mm, hm, rm = mask[:, 0:1], mask[:, 1:2], mask[:, 2:3]

        z_mri    = self.enc_mri(e_mri)
        z_histo  = self.enc_histo(e_histo)
        z_report = self.enc_report(self.report_compress(e_report))

        absent = torch.cat([1-mm, 1-hm, 1-rm], dim=1)

        if self.use_selfattn:
            # Stack -> attend across modalities -> flatten -> gate
            z_cat = torch.stack([z_mri, z_histo, z_report], dim=1)
            for block in self.fusion_blocks:
                z_cat = block(z_cat, mask=mask)
            gate_input = z_cat.flatten(1)
            raw_gates  = self.gate(gate_input) - absent * 1e9
            gates      = torch.softmax(raw_gates, dim=1)
            gm, gh, gr = gates[:, 0:1], gates[:, 1:2], gates[:, 2:3]
            z = gm * z_cat[:, 0] + gh * z_cat[:, 1] + gr * z_cat[:, 2]
        else:
            # Gated fusion: gate over concatenated unimodal latents,
            # weighted sum of the unimodal latents directly.
            gate_input = torch.cat([z_mri, z_histo, z_report], dim=1)
            raw_gates  = self.gate(gate_input) - absent * 1e9
            gates      = torch.softmax(raw_gates, dim=1)
            gm, gh, gr = gates[:, 0:1], gates[:, 1:2], gates[:, 2:3]
            z = gm * z_mri + gh * z_histo + gr * z_report

        h = self.shared_proj(z)
        return self.head_level1(h), self.head_lgghgg(h), self.head_who_grade(h)


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing (same as main script)
# ─────────────────────────────────────────────────────────────────────────────

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def apply_postprocessing(l1_log, lgg_log, who_log,
                         threshold=DEFAULT_CONF_THRESHOLD):
    l1_p  = _softmax(l1_log)
    lgg_p = _softmax(lgg_log)
    pred_l1  = l1_p.argmax(1).copy()
    pred_lgg = lgg_p.argmax(1).copy()
    conf_l1  = l1_p.max(1)
    conf_lgg = lgg_p.max(1)

    for i in range(len(pred_l1)):
        if pred_l1[i] == 0 and conf_l1[i] >= threshold:
            pred_lgg[i] = 1

    who_adj  = who_log.copy()
    pred_who = who_log.argmax(1).copy()
    for i in range(len(pred_lgg)):
        if pred_lgg[i] == 0 and conf_lgg[i] >= threshold:
            pred_who[i] = 0
        elif pred_lgg[i] == 1 and conf_lgg[i] >= threshold:
            who_adj[i, 0] = -np.inf
            pred_who[i]   = who_adj[i].argmax()

    return pred_l1, pred_lgg, pred_who


# ─────────────────────────────────────────────────────────────────────────────
# Ensemble prediction
# ─────────────────────────────────────────────────────────────────────────────

def detect_level1_classes(state_dict) -> int:
    """Read the level1 head's output dim from a saved state_dict."""
    w = state_dict.get("head_level1.weight", None)
    if w is None:
        raise ValueError("Checkpoint missing 'head_level1.weight' — not a CoreBTTrimodalModel?")
    return int(w.shape[0])


def detect_use_selfattn(state_dict) -> bool:
    """
    True iff the checkpoint contains MultimodalSelfAttnBlock weights.
    The selfattn variant produces keys like 'fusion_blocks.0.self_attn.in_proj_weight';
    the gated variant has no fusion_blocks at all.
    """
    return any(k.startswith("fusion_blocks.") for k in state_dict.keys())


def collapse_level1_to_3class(l1_logits: np.ndarray) -> np.ndarray:
    """
    Drop the class-3 ("Other / NEC") logit if present, returning a 3-class
    array. Idempotent if the input is already 3-class.
    """
    if l1_logits.shape[1] == LEVEL1_NUM_OUTPUT_CLASSES:
        return l1_logits
    if l1_logits.shape[1] == 4:
        return l1_logits[:, :3]
    raise ValueError(
        f"Unexpected level1 logits dim {l1_logits.shape[1]}; expected 3 or 4.")


@torch.no_grad()
def ensemble_predict(models, loader, device, conf_threshold=DEFAULT_CONF_THRESHOLD):
    """Generate predictions using ensemble of models.

    Each model's level1 logits are collapsed to a 3-class output (dropping
    the class-3 logit if the model was trained 4-class) before averaging.
    This lets us mix 3-class and 4-class checkpoints in a single ensemble.
    """
    per_model_l1  = [[] for _ in models]
    per_model_lgg = [[] for _ in models]
    per_model_who = [[] for _ in models]
    sids = []
    labels_done = False

    for mi, model in enumerate(models):
        model.eval()
        for e_mri, e_histo, e_report, mask, labels, sid_batch in loader:
            l1, lg, wh = model(
                e_mri.to(device), e_histo.to(device),
                e_report.to(device), mask.to(device))
            per_model_l1[mi].append(l1.cpu().numpy())
            per_model_lgg[mi].append(lg.cpu().numpy())
            per_model_who[mi].append(wh.cpu().numpy())
            if not labels_done:
                sids.extend(list(sid_batch))
        labels_done = True
        # Collapse to 3-class so 4-class and 3-class models can be averaged.
        per_model_l1[mi]  = collapse_level1_to_3class(np.concatenate(per_model_l1[mi]))
        per_model_lgg[mi] = np.concatenate(per_model_lgg[mi])
        per_model_who[mi] = np.concatenate(per_model_who[mi])

    # Average logits across models
    l1_log  = np.mean(per_model_l1,  axis=0)   # always shape [N, 3]
    lgg_log = np.mean(per_model_lgg, axis=0)
    who_log = np.mean(per_model_who, axis=0)

    # Apply post-processing rules. The rules only reference class 0 of level1
    # and classes 0/1 of lgghgg, so they remain valid in the 3-class regime.
    p_l1, p_lgg, p_who = apply_postprocessing(l1_log, lgg_log, who_log, conf_threshold)

    # Format predictions (level1_pred ∈ {0, 1, 2})
    preds = [{"subject_id": sids[i],
              "level1_pred": int(p_l1[i]),
              "lgghgg_pred": int(p_lgg[i]),
              "who_grade_pred": int(p_who[i])}
             for i in range(len(sids))]
    return preds


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_argparser():
    p = argparse.ArgumentParser(
        description="Generate ensemble predictions on evaluation set")

    p.add_argument("--checkpoints_dir", type=str, required=True,
                   help="Directory containing fold_1, fold_2, ..., fold_k with best_model.pth")
    p.add_argument("--eval_csv", type=str, required=True,
                   help="CSV with eval data (must have subject_id column)")
    p.add_argument("--mri_zip",    type=str, required=True)
    p.add_argument("--histo_zip",  type=str, required=True)
    p.add_argument("--report_zip", type=str, required=True)

    p.add_argument("--output_dir", type=str, default=None,
                   help="Directory to save predictions.csv (defaults to checkpoints_dir)")
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--conf_threshold", type=float, default=DEFAULT_CONF_THRESHOLD)
    p.add_argument("--z_score", action="store_true", default=False)
    p.add_argument("--device", type=str, default=None,
                   help="cuda or cpu (auto-detect if not specified)")

    # Model hyperparameters (must match training)
    p.add_argument("--latent_dim", type=int, default=128)
    p.add_argument("--proj_dim",   type=int, default=64)
    p.add_argument("--dropout",    type=float, default=0.5)
    p.add_argument("--report_bottleneck", type=int, default=256)
    p.add_argument("--num_blocks", type=int, default=2)
    p.add_argument("--num_heads",  type=int, default=4)
    p.add_argument("--model_variant", type=str, default="auto",
                   choices=["auto", "3class", "4class"],
                   help="Level1 head size. 'auto' inspects each checkpoint's "
                        "state_dict; '3class' forces 3-class (Other/NEC dropped); "
                        "'4class' forces the original 4-class model. The output "
                        "level1_pred is always in {0, 1, 2} regardless.")
    p.add_argument("--arch", type=str, default="auto",
                   choices=["auto", "selfattn", "gated"],
                   help="Fusion architecture. 'auto' inspects each checkpoint's "
                        "state_dict for fusion_blocks.* keys; 'selfattn' forces the "
                        "MultimodalSelfAttnBlock stack (corebt_multimodal_kfold_selfattn*); "
                        "'gated' forces the simple gated-fusion variant "
                        "(corebt_multimodal_kfold_llm*).")

    return p


def main():
    args = build_argparser().parse_args()

    # Resolve device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    # Resolve output directory
    output_dir = args.output_dir or args.checkpoints_dir
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load evaluation CSV
    print(f"\nLoading evaluation CSV: {args.eval_csv}")
    eval_df = pd.read_csv(args.eval_csv, dtype={"subject_id": str})
    print(f"  Loaded {len(eval_df)} samples")

    # Load embeddings
    print("\n[1/3] Loading MRI embeddings ...")
    embeds_mri = MRIProcessor(pooling="mean").load(args.mri_zip)
    mri_dim    = next(iter(embeds_mri.values())).shape[0]

    print("\n[2/3] Loading Histopathology embeddings ...")
    embeds_histo = HistoProcessor(aggregation="mean").load(args.histo_zip)
    histo_dim    = next(iter(embeds_histo.values())).shape[0]

    print("\n[3/3] Loading LLM report embeddings ...")
    embeds_report = ReportEmbedProcessor().load(args.report_zip)
    report_dim    = next(iter(embeds_report.values())).shape[0]

    print(f"\nMRI dim={mri_dim}  Histo dim={histo_dim}  Report dim={report_dim}")

    # Create dataset and loader
    eval_ds = CoreBTTrimodalDataset(
        eval_df, embeds_mri, embeds_histo, embeds_report,
        mri_dim, histo_dim, report_dim,
        z_score=args.z_score)

    eval_loader = DataLoader(
        eval_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True)

    # Load fold models
    print(f"\nLoading {args.n_folds} fold models from {args.checkpoints_dir} ...")
    print(f"  model_variant: {args.model_variant}  |  arch: {args.arch}")
    fold_models = []
    for fold_idx in range(1, args.n_folds + 1):
        fold_ckpt = Path(args.checkpoints_dir) / f"fold_{fold_idx}" / "best_model.pth"
        if not fold_ckpt.exists():
            print(f"  ⚠ Warning: {fold_ckpt} not found, skipping")
            continue

        state = torch.load(fold_ckpt, map_location=device)

        # Resolve level1 head dim
        if args.model_variant == "auto":
            level1_classes = detect_level1_classes(state)
        elif args.model_variant == "3class":
            level1_classes = 3
        else:  # "4class"
            level1_classes = 4

        # Resolve fusion architecture
        if args.arch == "auto":
            use_selfattn = detect_use_selfattn(state)
        elif args.arch == "selfattn":
            use_selfattn = True
        else:  # "gated"
            use_selfattn = False

        model = CoreBTTrimodalModel(
            mri_dim, histo_dim, report_dim,
            latent_dim=args.latent_dim,
            proj_dim=args.proj_dim,
            dropout=args.dropout,
            report_bottleneck=args.report_bottleneck,
            num_blocks=args.num_blocks,
            num_heads=args.num_heads,
            level1_classes=level1_classes,
            use_selfattn=use_selfattn,
        ).to(device)

        model.load_state_dict(state)
        fold_models.append(model)
        arch_tag = "selfattn" if use_selfattn else "gated"
        print(f"  ✓ Loaded fold {fold_idx}  "
              f"(level1_classes={level1_classes}, arch={arch_tag})")

    if not fold_models:
        print("  ERROR: No fold models loaded!")
        return

    print(f"\nUsing {len(fold_models)} models for ensemble prediction ...")

    # Generate predictions
    preds = ensemble_predict(
        fold_models, eval_loader, device, args.conf_threshold)

    # Save to CSV
    preds_df = pd.DataFrame(preds)
    output_csv = Path(output_dir) / "predictions.csv"
    preds_df.to_csv(output_csv, index=False)
    print(f"\n✓ Predictions saved to {output_csv}")
    print(f"  Total predictions: {len(preds_df)}")
    print(f"\nFirst 5 rows:")
    print(preds_df.head())


if __name__ == "__main__":
    main()
