from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


ENCODER_DIMENSION = 512
PROJECTION_HIDDEN_DIMENSION = 256
PROJECTION_DIMENSION = 128
TEMPERATURE = 0.25
PATCH_KEY = "patch_1024"
PATCH_POINTS = 1024


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def decode_h5_string(x) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return str(x)


class NormalityPatchDataset(Dataset):
    def __init__(
        self,
        h5_path: str | Path,
        max_samples: int = 0,
        patch_key: str = PATCH_KEY,
        class_key: str = "class_name",
        expected_points: int = PATCH_POINTS,
        require_normalized: bool = False,
        expected_normalize_mode: str = "",
    ):
        self.h5_path = Path(h5_path).expanduser().resolve()
        self.patch_key = str(patch_key)
        self.class_key = str(class_key)
        self.expected_points = int(expected_points)

        if not self.h5_path.is_file():
            raise FileNotFoundError(
                f"H5 not found: {self.h5_path}"
            )
        if not self.patch_key:
            raise ValueError("patch_key must not be empty")
        if not self.class_key:
            raise ValueError("class_key must not be empty")
        if self.expected_points <= 0:
            raise ValueError(
                "expected_points must be positive"
            )

        with h5py.File(self.h5_path, "r") as handle:
            required = {
                self.patch_key,
                self.class_key,
            }
            missing = sorted(
                required.difference(handle.keys())
            )
            if missing:
                raise KeyError(
                    f"{self.h5_path} is missing fields: "
                    f"{missing}"
                )

            patch_dataset = handle[self.patch_key]
            class_dataset = handle[self.class_key]

            if (
                patch_dataset.ndim != 3
                or patch_dataset.shape[1:] != (
                    self.expected_points,
                    3,
                )
            ):
                raise ValueError(
                    f"Bad {self.patch_key} shape in "
                    f"{self.h5_path}: "
                    f"{patch_dataset.shape}; expected "
                    f"[N,{self.expected_points},3]"
                )

            if class_dataset.shape != (
                patch_dataset.shape[0],
            ):
                raise ValueError(
                    f"{self.class_key} shape mismatch in "
                    f"{self.h5_path}: "
                    f"{class_dataset.shape}"
                )

            if require_normalized and not bool(
                handle.attrs.get("normalized", False)
            ):
                raise RuntimeError(
                    f"{self.h5_path} must declare "
                    "normalized=True"
                )

            if expected_normalize_mode:
                actual_mode = decode_h5_string(
                    handle.attrs.get(
                        "normalize_mode",
                        "",
                    )
                )
                if actual_mode != expected_normalize_mode:
                    raise RuntimeError(
                        f"normalize_mode mismatch in "
                        f"{self.h5_path}: "
                        f"{actual_mode!r} vs "
                        f"{expected_normalize_mode!r}"
                    )

            patches = patch_dataset[:].astype(
                np.float32,
                copy=False,
            )
            class_array = class_dataset[:]

        if not np.isfinite(patches).all():
            raise RuntimeError(
                f"NaN/Inf found in {self.h5_path}/"
                f"{self.patch_key}"
            )

        class_names = [
            decode_h5_string(value)
            for value in class_array
        ]
        if any(not value for value in class_names):
            raise RuntimeError(
                f"Empty class label found in "
                f"{self.h5_path}/{self.class_key}"
            )

        self.source_size = int(patches.shape[0])

        if int(max_samples) > 0:
            keep = min(
                int(max_samples),
                self.source_size,
            )
            patches = patches[:keep]
            class_names = class_names[:keep]

        self.patches = np.ascontiguousarray(
            patches,
            dtype=np.float32,
        )
        self.class_names = list(class_names)
        self.estimated_bytes = int(
            self.patches.nbytes
        )

    def __len__(self) -> int:
        return int(self.patches.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(
            self.patches[index]
        )

    def class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for class_name in self.class_names:
            counts[class_name] = (
                counts.get(class_name, 0) + 1
            )
        return counts




class PointNetEncoder(nn.Module):
    """
    Simple PointNet encoder:
      [B, N, 3] -> Conv1d MLP -> global max pooling -> h [B, 512]
    """
    def __init__(self, out_dim: int = 512):
        super().__init__()
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            nn.Conv1d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            nn.Conv1d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            nn.Conv1d(256, self.out_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, 3]
        if x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError(f"Expected [B,N,3], got {tuple(x.shape)}")
        x = x.transpose(1, 2).contiguous()  # [B, 3, N]
        feat = self.net(x)                 # [B, C, N]
        h = torch.max(feat, dim=2).values   # [B, C]
        return h


class ProjectionHead(nn.Module):
    """
    Projection head:
      h [B,512] -> z [B,128]
    """
    def __init__(self, in_dim: int = 512, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden_dim), bias=False),
            nn.BatchNorm1d(int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(hidden_dim), int(out_dim), bias=True),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class SharedContrastiveModel(nn.Module):
    def __init__(self, encoder_dim: int = 512, proj_hidden_dim: int = 256, proj_dim: int = 128):
        super().__init__()
        self.encoder = PointNetEncoder(out_dim=encoder_dim)
        self.projector = ProjectionHead(in_dim=encoder_dim, hidden_dim=proj_hidden_dim, out_dim=proj_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        z = self.projector(h)
        return h, z


def augment_batch(
    points: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    """Apply both-view augmentation entirely on the input GPU."""
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(
            f"Expected [B,N,3], got {tuple(points.shape)}"
        )

    x = points.clone()
    batch_size, point_count, _ = x.shape
    device = x.device

    if bool(args.rotate_z):
        theta = torch.rand(
            batch_size,
            device=device,
            dtype=x.dtype,
        ) * (2.0 * math.pi)
        cosine = torch.cos(theta)[:, None]
        sine = torch.sin(theta)[:, None]

        x_coord = x[:, :, 0]
        y_coord = x[:, :, 1]
        rotated_xy = torch.stack(
            (
                cosine * x_coord - sine * y_coord,
                sine * x_coord + cosine * y_coord,
            ),
            dim=2,
        )
        x = torch.cat(
            (rotated_xy, x[:, :, 2:3]),
            dim=2,
        )

    if (
        float(args.scale_min) > 0
        and float(args.scale_max) > 0
    ):
        scale = torch.empty(
            batch_size,
            1,
            1,
            device=device,
            dtype=x.dtype,
        ).uniform_(
            float(args.scale_min),
            float(args.scale_max),
        )
        x = x * scale

    if float(args.jitter_std) > 0:
        noise = torch.randn_like(x) * float(
            args.jitter_std
        )
        if float(args.jitter_clip) > 0:
            noise = noise.clamp(
                min=-float(args.jitter_clip),
                max=float(args.jitter_clip),
            )
        x = x + noise

    max_dropout = max(
        0.0,
        min(float(args.dropout_max), 0.95),
    )
    if max_dropout > 0:
        ratios = torch.rand(
            batch_size,
            1,
            device=device,
            dtype=x.dtype,
        ) * max_dropout
        drop_mask = torch.rand(
            batch_size,
            point_count,
            device=device,
            dtype=x.dtype,
        ) < ratios

        all_dropped = drop_mask.all(dim=1)
        if bool(all_dropped.any()):
            drop_mask = drop_mask.clone()
            drop_mask[all_dropped, 0] = False

        first_kept = (
            (~drop_mask)
            .to(torch.int64)
            .argmax(dim=1)
        )
        replacement = x[
            torch.arange(batch_size, device=device),
            first_kept,
        ][:, None, :]

        x = torch.where(
            drop_mask[:, :, None],
            replacement.expand(
                -1,
                point_count,
                -1,
            ),
            x,
        )

    return x




def contrastive_loss_and_metrics(
    z1_raw: torch.Tensor,
    z2_raw: torch.Tensor,
    temperature: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Symmetric InfoNCE on normalized projection features.
    """
    if z1_raw.shape != z2_raw.shape:
        raise ValueError(f"z shape mismatch: {z1_raw.shape} vs {z2_raw.shape}")

    b = z1_raw.shape[0]
    if b < 2:
        raise ValueError("InfoNCE requires batch size >= 2")

    raw_norm = 0.5 * (z1_raw.norm(dim=1).mean() + z2_raw.norm(dim=1).mean())

    z1 = F.normalize(z1_raw, dim=1)
    z2 = F.normalize(z2_raw, dim=1)

    logits = torch.matmul(z1, z2.t()) / float(temperature)
    labels = torch.arange(b, device=z1.device, dtype=torch.long)

    loss_a = F.cross_entropy(logits, labels)
    loss_b = F.cross_entropy(logits.t(), labels)
    loss = 0.5 * (loss_a + loss_b)

    with torch.no_grad():
        sim = torch.matmul(z1, z2.t())
        pos_sim = sim.diag().mean()
        eye = torch.eye(b, device=sim.device, dtype=torch.bool)
        neg_sim = sim.masked_select(~eye).mean()

    metrics = {
        "loss": float(loss.detach().cpu().item()),
        "pos_sim": float(pos_sim.detach().cpu().item()),
        "neg_sim": float(neg_sim.detach().cpu().item()),
        "feature_norm_mean": float(raw_norm.detach().cpu().item()),
    }
    return loss, metrics


def contrastive_loss_and_metric_tensors(
    z1_raw: torch.Tensor,
    z2_raw: torch.Tensor,
    temperature: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Symmetric InfoNCE with detached metrics retained on GPU."""
    if z1_raw.shape != z2_raw.shape:
        raise ValueError(
            f"z shape mismatch: {z1_raw.shape} vs {z2_raw.shape}"
        )

    batch_size = int(z1_raw.shape[0])
    if batch_size < 2:
        raise ValueError(
            "InfoNCE requires batch size >= 2"
        )

    raw_norm = 0.5 * (
        z1_raw.norm(dim=1).mean()
        + z2_raw.norm(dim=1).mean()
    )

    z1 = F.normalize(z1_raw, dim=1)
    z2 = F.normalize(z2_raw, dim=1)

    logits = torch.matmul(z1, z2.t()) / float(
        temperature
    )
    labels = torch.arange(
        batch_size,
        device=z1.device,
        dtype=torch.long,
    )

    loss_a = F.cross_entropy(logits, labels)
    loss_b = F.cross_entropy(
        logits.t(),
        labels,
    )
    loss = 0.5 * (loss_a + loss_b)

    with torch.no_grad():
        similarity = torch.matmul(z1, z2.t())
        pos_sim = similarity.diag().mean()
        eye = torch.eye(
            batch_size,
            device=z1.device,
            dtype=torch.bool,
        )
        neg_sim = similarity.masked_select(
            ~eye
        ).mean()

    metrics = {
        "loss": loss.detach(),
        "pos_sim": pos_sim.detach(),
        "neg_sim": neg_sim.detach(),
        "feature_norm_mean": raw_norm.detach(),
    }
    return loss, metrics




SharedPointEncoder = PointNetEncoder
SharedProjectionHead = ProjectionHead
augment_normality_patch = augment_batch
symmetric_infonce_loss_and_metrics = (
    contrastive_loss_and_metrics
)
set_random_seed = set_seed


__all__ = [
    "ENCODER_DIMENSION",
    "PROJECTION_HIDDEN_DIMENSION",
    "PROJECTION_DIMENSION",
    "TEMPERATURE",
    "PATCH_KEY",
    "PATCH_POINTS",
    "NormalityPatchDataset",
    "SharedPointEncoder",
    "SharedProjectionHead",
    "SharedContrastiveModel",
    "augment_normality_patch",
    "symmetric_infonce_loss_and_metrics",
    "set_random_seed",
    "decode_h5_string",
]
