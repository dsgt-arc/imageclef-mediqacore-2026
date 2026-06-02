"""
model.py

Trimodal Fusion Model with Task-Specific Gates.

Inputs (per subject):
    e_mri:    [1, 768]   NeuroVFM-extracted MRI embedding (mean-pooled)
    e_histo:  [1, 768]   Prov-GigaPath slide-level embedding (mean-pooled)
    e_report: [1, 4096]  Llama-3.1-8B-Instruct hidden state (mean-pooled)
    mask:     [1, 3]     1.0 if modality present, 0.0 if absent
                         (order: MRI, histo, report)

Outputs:
    head_level1 logits: [1, 3]  GBM / IDH-mut / Non-diffuse-Pediatric
    head_lgghgg logits: [1, 2]  LGG / HGG
    head_who_grade logits: [1, 3]  Grade 2 / Grade 3 / Grade 4
    
"""

import torch
import torch.nn as nn


# Model hyperparameters (match the training configuration that produced Run 949)
MRI_DIM = 768
HISTO_DIM = 768
REPORT_DIM = 4096       # Llama-3.1-8B-Instruct mean-pooled hidden state
LATENT_DIM = 32
PROJ_DIM = 16
DROPOUT = 0.5
REPORT_BOTTLENECK = 256


class ModalityEncoder(nn.Module):
    """Linear -> LayerNorm -> GELU -> Dropout, projecting a modality to latent_dim."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CoreBTTrimodalModelTaskGates(nn.Module):
    """Trimodal fusion with one gate per task."""

    def __init__(
        self,
        mri_dim: int = MRI_DIM,
        histo_dim: int = HISTO_DIM,
        report_dim: int = REPORT_DIM,
        latent_dim: int = LATENT_DIM,
        proj_dim: int = PROJ_DIM,
        dropout: float = DROPOUT,
        report_bottleneck: int = REPORT_BOTTLENECK,
    ):
        super().__init__()

        # Report bottleneck: 4096 -> 256
        self.report_compress = nn.Sequential(
            nn.Linear(report_dim, report_bottleneck),
            nn.LayerNorm(report_bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Per-modality encoders to shared latent space
        self.enc_mri = ModalityEncoder(mri_dim, latent_dim, dropout)
        self.enc_histo = ModalityEncoder(histo_dim, latent_dim, dropout)
        self.enc_report = ModalityEncoder(report_bottleneck, latent_dim, dropout)

        # Task-specific gates: one per task, each producing 3 modality weights
        self.gate_l1 = nn.Linear(3 * latent_dim, 3)
        self.gate_lgg = nn.Linear(3 * latent_dim, 3)
        self.gate_who = nn.Linear(3 * latent_dim, 3)

        # Task-specific projections
        def make_proj():
            return nn.Sequential(
                nn.Linear(latent_dim, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        self.proj_l1 = make_proj()
        self.proj_lgg = make_proj()
        self.proj_who = make_proj()

        # Task heads
        self.head_level1 = nn.Linear(proj_dim, 3)       # GBM / IDH-mut / Non-diff
        self.head_lgghgg = nn.Linear(proj_dim, 2)       # LGG / HGG
        self.head_who_grade = nn.Linear(proj_dim, 3)    # Grade 2 / 3 / 4

    def _fuse(self, gate_layer, gate_input, absent_mask, z_mri, z_histo, z_report):
        """
        Apply a task-specific gate to produce a fused latent.

        absent_mask: [B, 3] with 1.0 for absent modalities (so we suppress them).
        """
        raw = gate_layer(gate_input)
        # Suppress absent modalities by pushing their gate logits to -inf before softmax
        raw = raw - absent_mask * 1e9
        g = torch.softmax(raw, dim=1)
        gm, gh, gr = g[:, 0:1], g[:, 1:2], g[:, 2:3]
        return gm * z_mri + gh * z_histo + gr * z_report

    def forward(self, e_mri, e_histo, e_report, mask):
        """
        e_mri:    [B, 768]
        e_histo:  [B, 768]
        e_report: [B, 4096]
        mask:     [B, 3]  -- 1.0 if modality present, 0.0 if absent
                            order: MRI, histo, report

        Returns:
            (logits_level1 [B,3], logits_lgghgg [B,2], logits_who_grade [B,3])
        """
        mm, hm, rm = mask[:, 0:1], mask[:, 1:2], mask[:, 2:3]

        # Encode each modality
        z_mri = self.enc_mri(e_mri)
        z_histo = self.enc_histo(e_histo)
        z_report = self.enc_report(self.report_compress(e_report))

        # Build gate input and absent-modality mask
        gate_input = torch.cat([z_mri, z_histo, z_report], dim=1)
        absent = torch.cat([1 - mm, 1 - hm, 1 - rm], dim=1)

        # Per-task fused latents
        z_l1 = self._fuse(self.gate_l1, gate_input, absent, z_mri, z_histo, z_report)
        z_lgg = self._fuse(self.gate_lgg, gate_input, absent, z_mri, z_histo, z_report)
        z_who = self._fuse(self.gate_who, gate_input, absent, z_mri, z_histo, z_report)

        # Per-task projections and heads
        h_l1 = self.proj_l1(z_l1)
        h_lgg = self.proj_lgg(z_lgg)
        h_who = self.proj_who(z_who)

        return (
            self.head_level1(h_l1),
            self.head_lgghgg(h_lgg),
            self.head_who_grade(h_who),
        )


def load_fold_model(checkpoint_path, device="cpu"):
    """Load a single fold checkpoint and return a model in eval mode."""
    model = CoreBTTrimodalModelTaskGates()
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model


def load_ensemble(checkpoint_paths, device="cpu"):
    """Load all fold checkpoints into a list of models."""
    return [load_fold_model(path, device) for path in checkpoint_paths]