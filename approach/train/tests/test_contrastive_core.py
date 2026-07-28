from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from approach.train.contrastive_normality.contrastive_core import (
    ENCODER_DIMENSION,
    PATCH_KEY,
    PATCH_POINTS,
    PROJECTION_DIMENSION,
    PROJECTION_HIDDEN_DIMENSION,
    TEMPERATURE,
    NormalityPatchDataset,
    SharedContrastiveModel,
    SharedPointEncoder,
    SharedProjectionHead,
    symmetric_infonce_loss_and_metrics,
)


class SharedContrastiveCoreTest(unittest.TestCase):
    def test_locked_constants(self):
        self.assertEqual(
            ENCODER_DIMENSION,
            512,
        )
        self.assertEqual(
            PROJECTION_HIDDEN_DIMENSION,
            256,
        )
        self.assertEqual(
            PROJECTION_DIMENSION,
            128,
        )
        self.assertEqual(
            TEMPERATURE,
            0.25,
        )
        self.assertEqual(
            PATCH_KEY,
            "patch_1024",
        )
        self.assertEqual(
            PATCH_POINTS,
            1024,
        )

    def test_dataset_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "patches.h5"

            string_dtype = h5py.string_dtype(
                encoding="utf-8"
            )

            with h5py.File(path, "w") as handle:
                handle.create_dataset(
                    "patch_1024",
                    data=np.zeros(
                        (3, 1024, 3),
                        dtype=np.float32,
                    ),
                )
                handle.create_dataset(
                    "class_name",
                    data=np.asarray(
                        ["a", "a", "b"],
                        dtype=object,
                    ),
                    dtype=string_dtype,
                )

            dataset = NormalityPatchDataset(path)

            self.assertEqual(len(dataset), 3)
            self.assertEqual(
                tuple(dataset[0].shape),
                (1024, 3),
            )
            self.assertEqual(
                dataset.class_counts(),
                {"a": 2, "b": 1},
            )

    def test_encoder_and_projection_shapes(self):
        encoder = SharedPointEncoder(
            out_dim=ENCODER_DIMENSION
        )
        projector = SharedProjectionHead(
            in_dim=ENCODER_DIMENSION,
            hidden_dim=(
                PROJECTION_HIDDEN_DIMENSION
            ),
            out_dim=PROJECTION_DIMENSION,
        )

        encoder.eval()
        projector.eval()

        with torch.no_grad():
            embedding = encoder(
                torch.randn(
                    2,
                    1024,
                    3,
                )
            )
            projection = projector(
                embedding
            )

        self.assertEqual(
            tuple(embedding.shape),
            (2, 512),
        )
        self.assertEqual(
            tuple(projection.shape),
            (2, 128),
        )

    def test_model_returns_raw_projection(self):
        model = SharedContrastiveModel(
            encoder_dim=ENCODER_DIMENSION,
            proj_hidden_dim=(
                PROJECTION_HIDDEN_DIMENSION
            ),
            proj_dim=PROJECTION_DIMENSION,
        )
        model.eval()

        with torch.no_grad():
            embedding, projection = model(
                torch.randn(
                    2,
                    1024,
                    3,
                )
            )

        self.assertEqual(
            tuple(embedding.shape),
            (2, 512),
        )
        self.assertEqual(
            tuple(projection.shape),
            (2, 128),
        )
        self.assertTrue(
            bool(
                torch.isfinite(
                    projection
                ).all()
            )
        )

    def test_symmetric_infonce_loss_and_metrics(self):
        first_raw = torch.randn(
            4,
            128,
            requires_grad=True,
        )
        second_raw = torch.randn(
            4,
            128,
            requires_grad=True,
        )

        loss, metrics = (
            symmetric_infonce_loss_and_metrics(
                first_raw,
                second_raw,
                TEMPERATURE,
            )
        )

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(
            bool(torch.isfinite(loss))
        )
        self.assertEqual(
            set(metrics),
            {
                "loss",
                "pos_sim",
                "neg_sim",
                "feature_norm_mean",
            },
        )

        loss.backward()

        self.assertIsNotNone(
            first_raw.grad
        )
        self.assertIsNotNone(
            second_raw.grad
        )


if __name__ == "__main__":
    unittest.main()
