"""
corebt_multimodal_kfold_selfattn_3class.py
K-fold cross-validation for CoreBT — MRI + Histo + LLM report embeddings.

VARIANT OF: corebt_multimodal_kfold_selfattn.py
DIFFERENCE: Drops level1 class 3 ("Other / NEC") entirely from the dataset
and trains level1 as a 3-class problem (Astrocytoma / Oligodendroglioma / GBM).
Per teammate guidance, the official task description does not mention an
"Other" category, and including it confuses the model — submissions with
class 3 dropped score noticeably higher on Level1 macro-F1.

Concretely vs the parent script:
  - Subjects with level1_label == 3 are filtered out at CSV-load time
    (so they appear in neither train, val, nor held-out test).
  - head_level1 outputs 3 logits instead of 4.
  - LEVEL1_CLASS_WEIGHTS shrunk to 3 entries (recomputed max/count).
  - LABEL_DICTS["level1"] no longer has class 3.
  - Defensive filter inside the dataset drops any leaked class-3 row and warns.

Everything else (selfattn fusion trunk, parallel heads, lgghgg/who_grade,
post-processing rules) is unchanged.

Usage:
    python corebt_multimodal_kfold_selfattn_3class.py \
        --csv_path   train.csv \
        --mri_zip    MRI_Embeddings_train.zip \
        --histo_zip  Pathology_Embeddings_train.zip \
        --report_zip Report_Embeddings_radbert_train.zip \
        --output_dir outputs/selfattn_3class \
        --n_folds 5 --train_iters 5000 --eval_interval 500 --patience 5 \
        --lr 1e-4 --weight_decay 1e-3 --dropout 0.5 \
        --modality_dropout_p 0.5 --seed 42
"""

import os
import io
import argparse
import itertools
import json
import zipfile
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    f1_score, precision_recall_fscore_support,
    recall_score, roc_auc_score,
)
from src.modules.multimodal_selfattn_block import MultimodalSelfAttnBlock

try:
    import plotext as plt
    HAS_PLOTEXT = True
except ImportError:
    HAS_PLOTEXT = False


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Level1 is now a 3-class problem (class 3 "Other/NEC" dropped). Weights
# are max(count) / count_i over the remaining 3 classes:
#   counts after dropping class 3: {0: 101, 1: 63, 2: 13}
LEVEL1_CLASS_WEIGHTS    = torch.tensor([1.0000, 1.6032, 7.7692],          dtype=torch.float32)
LGGHGG_CLASS_WEIGHTS    = torch.tensor([4.2286, 1.0000],                  dtype=torch.float32)
WHO_GRADE_CLASS_WEIGHTS = torch.tensor([3.4286, 4.2857, 1.0000],          dtype=torch.float32)

LABEL_DICTS = {
    "level1":    {0: 0, 1: 1, 2: 2},   # class 3 ("Other/NEC") removed
    "lgghgg":    {0: 0, 1: 1},
    "who_grade": {0: 0, 1: 1, 2: 2},
}
DEFAULT_CONF_THRESHOLD = 0.80
EXCLUDE_IDS = {"CoReBT-0065", "CoReBT-0098", "CoReBT-0129", "CoReBT-0170"}
DROP_LEVEL1_CLASS = 3   # "Other/NEC"


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ─────────────────────────────────────────────────────────────────────────────
# Embedding loaders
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

    def load(self, zip_path: str) -> dict:
        study_tensors: dict = defaultdict(list)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for fi in tqdm(zf.infolist(), desc="Loading Histo", leave=False):
                if not fi.filename.endswith(".pt"): continue
                t = torch.load(io.BytesIO(zf.read(fi.filename)), map_location="cpu")
                if isinstance(t, dict): t = t["last_layer_embed"]
                key = os.path.basename(fi.filename).replace(".pt", "").split("-WSI")[0]
                study_tensors[key].append(t)
        aggregated = {}
        for k, tensors in tqdm(study_tensors.items(), desc="Aggregating Histo", leave=False):
            stacked = torch.stack(tensors)
            aggregated[k] = stacked.mean(dim=0) if self.aggregation == "mean" \
                            else stacked.median(dim=0).values
        dim = next(iter(aggregated.values())).shape[0]
        print(f"[Histo] Loaded {len(aggregated)} subjects  dim={dim}")
        return aggregated


class ReportEmbedProcessor:
    """Loads pre-extracted LLM report embeddings from a zip of .pt files.
    Each file is named {subject_id}.pt and contains a 1D tensor."""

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
                 z_score=False, modality_dropout_p=0.0):
        df = df[~df["subject_id"].isin(EXCLUDE_IDS)].reset_index(drop=True)
        # Defensive: drop any leaked rows with the dropped level1 class.
        # The CSV-loading path in main() already filters them; this is a
        # second line of defense in case a caller forgets.
        n_leaked = int((df["level1_label"] == DROP_LEVEL1_CLASS).sum())
        if n_leaked > 0:
            print(f"[Dataset] Dropping {n_leaked} leaked rows with "
                  f"level1_label={DROP_LEVEL1_CLASS}")
            df = df[df["level1_label"] != DROP_LEVEL1_CLASS].reset_index(drop=True)
        self.embeds_mri    = embeds_mri
        self.embeds_histo  = embeds_histo
        self.embeds_report = embeds_report
        self.mri_dim    = mri_dim
        self.histo_dim  = histo_dim
        self.report_dim = report_dim
        self.z_score    = z_score
        self.dropout_p  = modality_dropout_p
        self.subject_ids = df["subject_id"].tolist()
        self.all_labels  = [
            {"level1":    int(r["level1_label"]),
             "lgghgg":    int(r["lgghgg_label"]),
             "who_grade": int(r["who_grade_label"])}
            for _, r in df.iterrows()
        ]

    def _maybe_dropout(self, hm, hh, hr):
        if self.dropout_p == 0.0: return hm, hh, hr
        while True:
            nm = hm and random.random() >= self.dropout_p
            nh = hh and random.random() >= self.dropout_p
            nr = hr and random.random() >= self.dropout_p
            if nm or nh or nr: return nm, nh, nr

    def __len__(self): return len(self.subject_ids)

    def __getitem__(self, idx):
        sid = self.subject_ids[idx]
        raw = self.all_labels[idx]

        hm = sid in self.embeds_mri
        hh = sid in self.embeds_histo
        hr = sid in self.embeds_report
        hm, hh, hr = self._maybe_dropout(hm, hh, hr)

        e_mri    = self.embeds_mri[sid].float()    if hm else torch.zeros(self.mri_dim)
        e_histo  = self.embeds_histo[sid].float()  if hh else torch.zeros(self.histo_dim)
        e_report = self.embeds_report[sid].float() if hr else torch.zeros(self.report_dim)

        if self.z_score:
            if hm: e_mri   = (e_mri   - e_mri.mean())   / (e_mri.std()   + 1e-8)
            if hh: e_histo = (e_histo - e_histo.mean()) / (e_histo.std() + 1e-8)
            if hr: e_report = (e_report - e_report.mean()) / (e_report.std() + 1e-8)

        mask = torch.tensor([float(hm), float(hh), float(hr)], dtype=torch.float32)
        labels = torch.tensor([
            LABEL_DICTS["level1"][raw["level1"]],
            LABEL_DICTS["lgghgg"][raw["lgghgg"]],
            LABEL_DICTS["who_grade"][raw["who_grade"]],
        ], dtype=torch.long)

        return e_mri, e_histo, e_report, mask, labels, sid


# ─────────────────────────────────────────────────────────────────────────────
# Model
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
    Gated fusion of MRI, histo, and LLM report encoders.

    Two improvements over simple masked mean-pooling:
      1. Report dim reduction: compress 4096-dim LLM embeddings to report_bottleneck
         before the shared encoder, so report encoder has equal capacity to MRI/Histo.
      2. Learned gating: replace equal-weight mean with softmax-normalized gates,
         so the model can dynamically weight each modality per sample.
         Missing modalities are masked out before softmax so they contribute zero.
    """
    def __init__(self, mri_dim, histo_dim, report_dim,
                 latent_dim=32, proj_dim=16, dropout=0.5,
                 report_bottleneck=256, num_blocks=2, num_heads=4):
        super().__init__()

        # Step 1: compress large report dim to match MRI/Histo scale
        self.report_compress = nn.Sequential(
            nn.Linear(report_dim, report_bottleneck),
            nn.LayerNorm(report_bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Step 2: modality encoders — all project to same latent_dim
        self.enc_mri    = ModalityEncoder(mri_dim,           latent_dim, dropout)
        self.enc_histo  = ModalityEncoder(histo_dim,         latent_dim, dropout)
        self.enc_report = ModalityEncoder(report_bottleneck, latent_dim, dropout)

        # Step 3: modality fusion with concat + self attention blocks (instead of simple mean)
        self.fusion_blocks = nn.ModuleList([
            MultimodalSelfAttnBlock(latent_dim, num_heads, dropout)
            for _ in range(num_blocks)
        ])

        # Step 4: learned gating — 3-way softmax over modality contributions
        # Input: concatenation of three latent vectors [B, 3*latent_dim]
        # Output: 3 gate weights per sample [B, 3]
        self.gate = nn.Sequential(
            nn.Linear(3 * latent_dim, 3),
        )

        self.shared_proj = nn.Sequential(
            nn.Linear(latent_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_level1    = nn.Linear(proj_dim, 3)   # 3-class (NEC dropped)
        self.head_lgghgg    = nn.Linear(proj_dim, 2)
        self.head_who_grade = nn.Linear(proj_dim, 3)

    def forward(self, e_mri, e_histo, e_report, mask):
        mm, hm, rm = mask[:, 0:1], mask[:, 1:2], mask[:, 2:3]  # [B, 1]

        # Encode each modality
        z_mri    = self.enc_mri(e_mri)                              # [B, latent_dim]
        z_histo  = self.enc_histo(e_histo)                          # [B, latent_dim]
        z_report = self.enc_report(self.report_compress(e_report))  # [B, latent_dim]

        # Stack and apply self-attention blocks for cross-modal interaction
        z_cat = torch.stack([z_mri, z_histo, z_report], dim=1)  # [B, 3, latent_dim]
        for block in self.fusion_blocks:
            z_cat = block(z_cat, mask=mask)                     # [B, 3, latent_dim]

        # Compute softmax gates over the attended tokens
        gate_input = z_cat.flatten(1)                           # [B, 3*latent_dim]
        raw_gates  = self.gate(gate_input)                      # [B, 3]

        # Apply mask: set absent modality gates to -inf before softmax
        absent = torch.cat([1-mm, 1-hm, 1-rm], dim=1)           # [B, 3], 1=absent
        raw_gates = raw_gates - absent * 1e9
        gates = torch.softmax(raw_gates, dim=1)                 # [B, 3]

        # Weighted sum over the attended modality tokens
        gm, gh, gr = gates[:, 0:1], gates[:, 1:2], gates[:, 2:3]
        z = gm * z_cat[:, 0] + gh * z_cat[:, 1] + gr * z_cat[:, 2]

        h = self.shared_proj(z)
        return self.head_level1(h), self.head_lgghgg(h), self.head_who_grade(h)


# ─────────────────────────────────────────────────────────────────────────────
# Loss
# ─────────────────────────────────────────────────────────────────────────────

class JointLoss(nn.Module):
    def __init__(self, l1_w, lgg_w, who_w,
                 lambda1=1., lambda2=1., lambda3=1., device="cpu"):
        super().__init__()
        self.lambda1, self.lambda2, self.lambda3 = lambda1, lambda2, lambda3
        self.ce_l1  = nn.CrossEntropyLoss(weight=l1_w.to(device),
                                          label_smoothing=0.1)
        self.ce_lgg = nn.CrossEntropyLoss(weight=lgg_w.to(device),
                                          label_smoothing=0.1)
        self.ce_who = nn.CrossEntropyLoss(weight=who_w.to(device),
                                          label_smoothing=0.1)

    def forward(self, l1_log, lgg_log, who_log, labels):
        y1, yl, yw = labels[:, 0], labels[:, 1], labels[:, 2]
        l_l1  = self.ce_l1(l1_log, y1)
        l_lgg = self.ce_lgg(lgg_log, yl)
        l_who = self.ce_who(who_log, yw)
        total = self.lambda1*l_l1 + self.lambda2*l_lgg + self.lambda3*l_who
        return total, l_l1, l_lgg, l_who


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing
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
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, logits, task) -> dict:
    labels   = sorted(np.unique(y_true).tolist())
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    p_c, r_c, f1_c, sup_c = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    bal_acc = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    present = np.unique(y_true.astype(int))
    if present.size >= 2:
        y_oh  = np.zeros((len(y_true), logits.shape[1]))
        y_oh[np.arange(len(y_true)), y_true.astype(int)] = 1
        probs = _softmax(logits)
        try:
            auroc = float(roc_auc_score(
                y_oh[:, present], probs[:, present],
                average="macro", multi_class="ovr"))
        except Exception:
            auroc = float("nan")
    else:
        auroc = float("nan")
    per_class = {int(cls): {"p": float(p_c[i]), "r": float(r_c[i]),
                            "f1": float(f1_c[i]), "n": int(sup_c[i])}
                 for i, cls in enumerate(labels)}
    return {"task": task, "f1_macro": f1_macro, "bal_acc": bal_acc,
            "auroc": auroc, "per_class": per_class}


def print_metrics(m: dict, prefix: str = ""):
    tag = f"[{prefix}] " if prefix else ""
    print(f"{tag}{m['task']:12s}  macro-F1={m['f1_macro']:.4f}  "
          f"bal-acc={m['bal_acc']:.4f}  AUROC={m['auroc']:.4f}")
    for cls, v in m["per_class"].items():
        print(f"   class {cls}: P={v['p']:.3f}  R={v['r']:.3f}  "
              f"F1={v['f1']:.3f}  n={v['n']}")


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device,
             conf_threshold=DEFAULT_CONF_THRESHOLD,
             apply_rules=True):
    model.eval()
    l1_logs, lgg_logs, who_logs = [], [], []
    y_l1, y_lgg, y_who, sids = [], [], [], []

    for e_mri, e_histo, e_report, mask, labels, sid_batch in loader:
        l1, lg, wh = model(
            e_mri.to(device), e_histo.to(device),
            e_report.to(device), mask.to(device))
        l1_logs.append(l1.cpu().numpy())
        lgg_logs.append(lg.cpu().numpy())
        who_logs.append(wh.cpu().numpy())
        y_l1.append(labels[:, 0].numpy())
        y_lgg.append(labels[:, 1].numpy())
        y_who.append(labels[:, 2].numpy())
        sids.extend(list(sid_batch))

    l1_log  = np.concatenate(l1_logs)
    lgg_log = np.concatenate(lgg_logs)
    who_log = np.concatenate(who_logs)
    y_l1    = np.concatenate(y_l1)
    y_lgg   = np.concatenate(y_lgg)
    y_who   = np.concatenate(y_who)

    if apply_rules:
        p_l1, p_lgg, p_who = apply_postprocessing(l1_log, lgg_log, who_log, conf_threshold)
    else:
        p_l1, p_lgg, p_who = l1_log.argmax(1), lgg_log.argmax(1), who_log.argmax(1)

    m_l1  = compute_metrics(y_l1,  p_l1,  l1_log,  "level1")
    m_lgg = compute_metrics(y_lgg, p_lgg, lgg_log, "lgghgg")
    m_who = compute_metrics(y_who, p_who, who_log, "who_grade")
    mean_f1 = float(np.mean([m_l1["f1_macro"], m_lgg["f1_macro"], m_who["f1_macro"]]))

    metrics = {"level1": m_l1, "lgghgg": m_lgg, "who_grade": m_who,
               "mean_macro_f1": mean_f1}
    preds   = [{"subject_id": sids[i],
                "level1_pred": int(p_l1[i]),
                "lgghgg_pred": int(p_lgg[i]),
                "who_grade_pred": int(p_who[i]),
                "l1_logits":  l1_log[i].tolist(),
                "lgg_logits": lgg_log[i].tolist(),
                "who_logits": who_log[i].tolist()}
               for i in range(len(sids))]
    return metrics, preds


# ─────────────────────────────────────────────────────────────────────────────
# Ensemble evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def ensemble_evaluate(models, loader, device,
                      conf_threshold=DEFAULT_CONF_THRESHOLD):
    per_model_l1  = [[] for _ in models]
    per_model_lgg = [[] for _ in models]
    per_model_who = [[] for _ in models]
    y_l1, y_lgg, y_who, sids = [], [], [], []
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
                y_l1.append(labels[:, 0].numpy())
                y_lgg.append(labels[:, 1].numpy())
                y_who.append(labels[:, 2].numpy())
                sids.extend(list(sid_batch))
        labels_done = True
        per_model_l1[mi]  = np.concatenate(per_model_l1[mi])
        per_model_lgg[mi] = np.concatenate(per_model_lgg[mi])
        per_model_who[mi] = np.concatenate(per_model_who[mi])

    l1_log  = np.mean(per_model_l1,  axis=0)
    lgg_log = np.mean(per_model_lgg, axis=0)
    who_log = np.mean(per_model_who, axis=0)
    y_l1    = np.concatenate(y_l1)
    y_lgg   = np.concatenate(y_lgg)
    y_who   = np.concatenate(y_who)

    p_l1, p_lgg, p_who = apply_postprocessing(l1_log, lgg_log, who_log, conf_threshold)

    m_l1  = compute_metrics(y_l1,  p_l1,  l1_log,  "level1")
    m_lgg = compute_metrics(y_lgg, p_lgg, lgg_log, "lgghgg")
    m_who = compute_metrics(y_who, p_who, who_log, "who_grade")
    mean_f1 = float(np.mean([m_l1["f1_macro"], m_lgg["f1_macro"], m_who["f1_macro"]]))

    metrics = {"level1": m_l1, "lgghgg": m_lgg, "who_grade": m_who,
               "mean_macro_f1": mean_f1}
    preds   = [{"subject_id": sids[i],
                "level1_pred": int(p_l1[i]),
                "lgghgg_pred": int(p_lgg[i]),
                "who_grade_pred": int(p_who[i])}
               for i in range(len(sids))]
    return metrics, preds


# ─────────────────────────────────────────────────────────────────────────────
# Single-fold training
# ─────────────────────────────────────────────────────────────────────────────

def train_fold(fold_idx, train_df, val_df,
               embeds_mri, embeds_histo, embeds_report,
               mri_dim, histo_dim, report_dim,
               args, device):

    print(f"\n{'='*70}")
    print(f"FOLD {fold_idx+1}/{args.n_folds}  train={len(train_df)}  val={len(val_df)}")
    print(f"  val level1   : {val_df['level1_label'].value_counts().sort_index().to_dict()}")
    print(f"  val lgghgg   : {val_df['lgghgg_label'].value_counts().sort_index().to_dict()}")
    print(f"  val who_grade: {val_df['who_grade_label'].value_counts().sort_index().to_dict()}")
    print(f"{'='*70}")

    fold_out = Path(args.output_dir) / f"fold_{fold_idx+1}"
    fold_out.mkdir(parents=True, exist_ok=True)

    train_ds = CoreBTTrimodalDataset(
        train_df, embeds_mri, embeds_histo, embeds_report,
        mri_dim, histo_dim, report_dim,
        z_score=args.z_score, modality_dropout_p=args.modality_dropout_p)

    val_ds = CoreBTTrimodalDataset(
        val_df, embeds_mri, embeds_histo, embeds_report,
        mri_dim, histo_dim, report_dim,
        z_score=args.z_score, modality_dropout_p=0.0)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)

    model = CoreBTTrimodalModel(
        mri_dim, histo_dim, report_dim,
        latent_dim=args.latent_dim,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
        report_bottleneck=args.report_bottleneck,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads,
    ).to(device)

    criterion = JointLoss(
        LEVEL1_CLASS_WEIGHTS, LGGHGG_CLASS_WEIGHTS, WHO_GRADE_CLASS_WEIGHTS,
        args.lambda1, args.lambda2, args.lambda3, device=str(device))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.train_iters, eta_min=args.min_lr)

    best_f1        = 0.0
    patience_count = 0
    best_ckpt      = fold_out / "best_model.pth"
    val_f1s, val_steps = [], []

    inf_loader = itertools.cycle(train_loader)

    for step, (em, eh, er, mask, labels, _) in enumerate(inf_loader):
        if step >= args.train_iters: break

        model.train()
        em, eh, er = em.to(device), eh.to(device), er.to(device)
        mask, labels = mask.to(device), labels.to(device)

        l1, lg, wh = model(em, eh, er, mask)
        loss, _l1, _lg, _lw = criterion(l1, lg, wh, labels)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if (step + 1) % 50 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"  Iter {step+1:5d}/{args.train_iters}  "
                  f"loss={loss.item():.4f}  "
                  f"L1={_l1.item():.3f}  Lgg={_lg.item():.3f}  Who={_lw.item():.3f}  "
                  f"lr={lr_now:.6f}")

        if (step + 1) % args.eval_interval == 0 or (step + 1) == args.train_iters:
            metrics, _ = evaluate(model, val_loader, device, args.conf_threshold)
            f1 = metrics["mean_macro_f1"]
            val_f1s.append(f1)
            val_steps.append(step + 1)

            print(f"\n  ── Val @ step {step+1} ──")
            for task in ("level1", "lgghgg", "who_grade"):
                print_metrics(metrics[task], prefix=f"F{fold_idx+1}")
            print(f"  Mean macro-F1 = {f1:.4f}  (best: {best_f1:.4f})\n")

            if f1 > best_f1:
                best_f1 = f1
                patience_count = 0
                torch.save(model.state_dict(), best_ckpt)
                print(f"  ✓ New best → {best_ckpt}")
            else:
                patience_count += 1
                if args.patience > 0 and patience_count >= args.patience:
                    print(f"  Early stop at step {step+1} "
                          f"(no improvement for {args.patience} evals)")
                    break

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    print(f"\n  Loaded best model for fold {fold_idx+1}  (val F1={best_f1:.4f})")

    if HAS_PLOTEXT and len(val_steps) > 1:
        try:
            plt.clf()
            plt.plotsize(80, 15)
            plt.title(f"Fold {fold_idx+1} — Val Mean Macro-F1")
            plt.plot(val_steps, val_f1s)
            plt.show()
        except Exception:
            pass

    return model, best_f1, {"val_f1s": val_f1s, "val_steps": val_steps}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_argparser():
    p = argparse.ArgumentParser(
        description="CoreBT Trimodal K-fold (SelfAttn, 3-class level1) — drops Other/NEC")

    p.add_argument("--csv_path",   type=str, required=True)
    p.add_argument("--mri_zip",    type=str, required=True)
    p.add_argument("--histo_zip",  type=str, required=True)
    p.add_argument("--report_zip", type=str, required=True,
                   help="Pre-extracted LLM report embeddings zip (e.g. Report_Embeddings_8b_train.zip)")

    p.add_argument("--n_folds",   type=int,   default=5)
    p.add_argument("--test_size", type=float, default=0.10)

    p.add_argument("--latent_dim", type=int,   default=128)
    p.add_argument("--proj_dim",   type=int,   default=64)
    p.add_argument("--dropout",    type=float, default=0.5)
    p.add_argument("--report_bottleneck", type=int, default=256,
                   help="Compress report embeddings to this dim before fusion")
    p.add_argument("--num_blocks", type=int, default=2,
                   help="Number of self-attention fusion blocks")
    p.add_argument("--num_heads", type=int, default=4,
                   help="Number of attention heads in each fusion block")

    p.add_argument("--train_iters",        type=int,   default=5000)
    p.add_argument("--batch_size",         type=int,   default=32)
    p.add_argument("--lr",                 type=float, default=1e-4)
    p.add_argument("--min_lr",             type=float, default=1e-6)
    p.add_argument("--weight_decay",       type=float, default=1e-3)
    p.add_argument("--eval_interval",      type=int,   default=500)
    p.add_argument("--patience",           type=int,   default=5)
    p.add_argument("--num_workers",        type=int,   default=4)
    p.add_argument("--seed",               type=int,   default=42)
    p.add_argument("--z_score",            action="store_true", default=False)
    p.add_argument("--modality_dropout_p", type=float, default=0.5)

    p.add_argument("--lambda1", type=float, default=1.0)
    p.add_argument("--lambda2", type=float, default=1.0)
    p.add_argument("--lambda3", type=float, default=1.0)

    p.add_argument("--conf_threshold", type=float, default=DEFAULT_CONF_THRESHOLD)
    p.add_argument("--output_dir",     type=str,   default="outputs/selfattn_3class")

    return p


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = build_argparser().parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.csv_path, dtype={"subject_id": str})
    df = df[~df["subject_id"].isin(EXCLUDE_IDS)].reset_index(drop=True)
    n_before = len(df)
    df = df[df["level1_label"] != DROP_LEVEL1_CLASS].reset_index(drop=True)
    n_dropped = n_before - len(df)
    print(f"\nDropped {n_dropped} subjects with level1_label=={DROP_LEVEL1_CLASS} "
          f"(\"Other/NEC\"); training on the remaining 3 classes.")
    print(f"Total subjects: {len(df)}")
    print("level1    :", df["level1_label"].value_counts().sort_index().to_dict())
    print("lgghgg    :", df["lgghgg_label"].value_counts().sort_index().to_dict())
    print("who_grade :", df["who_grade_label"].value_counts().sort_index().to_dict())

    if args.test_size > 0:
        cv_df, test_df = train_test_split(
            df, test_size=args.test_size,
            stratify=df["level1_label"], random_state=args.seed)
        print(f"\nHeld-out test: {len(test_df)}  |  CV pool: {len(cv_df)}")
    else:
        cv_df, test_df = df, None
        print("\nNo hold-out test set (test_size=0)")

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

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    fold_models, fold_results = [], []

    for fold_idx, (train_idx, val_idx) in enumerate(
            skf.split(cv_df, cv_df["level1_label"])):

        train_df = cv_df.iloc[train_idx].reset_index(drop=True)
        val_df   = cv_df.iloc[val_idx].reset_index(drop=True)

        model, best_f1, history = train_fold(
            fold_idx, train_df, val_df,
            embeds_mri, embeds_histo, embeds_report,
            mri_dim, histo_dim, report_dim,
            args, device)
        fold_models.append(model)
        fold_results.append({"fold": fold_idx+1, "best_val_f1": best_f1, "history": history})

    mean_cv_f1 = float(np.mean([r["best_val_f1"] for r in fold_results]))
    std_cv_f1  = float(np.std( [r["best_val_f1"] for r in fold_results]))

    print(f"\n{'='*70}")
    print(f"K-FOLD CV SUMMARY  ({args.n_folds} folds)  [SelfAttn 3-class]")
    for r in fold_results:
        print(f"  Fold {r['fold']}: best val F1 = {r['best_val_f1']:.4f}")
    print(f"  Mean = {mean_cv_f1:.4f}  Std = {std_cv_f1:.4f}")
    print(f"{'='*70}")

    ens_metrics = None
    if test_df is not None:
        print(f"\n{'='*70}")
        print("ENSEMBLE TEST SET EVALUATION  [SelfAttn 3-class]")
        print(f"{'='*70}")

        test_ds = CoreBTTrimodalDataset(
            test_df, embeds_mri, embeds_histo, embeds_report,
            mri_dim, histo_dim, report_dim,
            z_score=args.z_score, modality_dropout_p=0.0)
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True)

        ens_metrics, ens_preds = ensemble_evaluate(
            fold_models, test_loader, device, args.conf_threshold)

        for task in ("level1", "lgghgg", "who_grade"):
            print_metrics(ens_metrics[task], prefix="ENSEMBLE TEST")
        print(f"\n  Ensemble Mean Macro-F1 = {ens_metrics['mean_macro_f1']:.4f}")

        preds_df = pd.DataFrame(ens_preds)
        preds_df.to_csv(Path(args.output_dir) / "test_predictions.csv", index=False)
        preds_df[["subject_id", "level1_pred", "lgghgg_pred", "who_grade_pred"]].to_csv(
            Path(args.output_dir) / "submission.csv", index=False)
        print(f"\nTest predictions → {args.output_dir}/test_predictions.csv")
        print(f"Submission CSV   → {args.output_dir}/submission.csv")

    results = {
        "n_folds":       args.n_folds,
        "mean_cv_f1":    mean_cv_f1,
        "std_cv_f1":     std_cv_f1,
        "fold_results":  fold_results,
        "ensemble_test": ens_metrics,
        "args":          vars(args),
        "timestamp":     pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(Path(args.output_dir) / "results.json", "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults JSON → {args.output_dir}/results.json")
    print("\n✓ Trimodal SelfAttn 3-class (Other/NEC dropped) k-fold complete.")


if __name__ == "__main__":
    main()