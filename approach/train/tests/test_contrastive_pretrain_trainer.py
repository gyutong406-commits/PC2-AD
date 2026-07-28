from __future__ import annotations

import unittest

import torch

from approach.train.contrastive_normality.train_contrastive_pretrain import (
    BEST_CHECKPOINT_NAME,
    LAST_CHECKPOINT_NAME,
    MSC_INITIALIZATION_CHECKPOINT_NAME,
    augmentation_arguments,
    build_run_id,
    create_optimizer,
    validate_stage,
)


class ContrastivePretrainTrainerTest(unittest.TestCase):
    def test_checkpoint_contract(self):
        self.assertEqual(
            BEST_CHECKPOINT_NAME,
            "best.pth",
        )
        self.assertEqual(
            LAST_CHECKPOINT_NAME,
            "last.pth",
        )
        self.assertEqual(
            MSC_INITIALIZATION_CHECKPOINT_NAME,
            "epoch_0050.pth",
        )

    def test_augmentation_contract(self):
        args = augmentation_arguments()

        self.assertTrue(args.rotate_z)
        self.assertEqual(
            args.scale_min,
            0.9,
        )
        self.assertEqual(
            args.scale_max,
            1.1,
        )
        self.assertEqual(
            args.jitter_std,
            0.002,
        )
        self.assertEqual(
            args.jitter_clip,
            0.01,
        )
        self.assertEqual(
            args.dropout_max,
            0.1,
        )

    def test_locked_sgd_optimizer(self):
        model = torch.nn.Linear(
            3,
            2,
        )

        optimizer = create_optimizer(
            model,
            {
                "optimizer": "sgd",
                "learning_rate": 0.001,
                "momentum": 0.0,
                "weight_decay": 5e-5,
            },
        )

        self.assertIsInstance(
            optimizer,
            torch.optim.SGD,
        )
        self.assertEqual(
            optimizer.param_groups[0]["lr"],
            0.001,
        )
        self.assertEqual(
            optimizer.param_groups[0][
                "momentum"
            ],
            0.0,
        )

    def test_stage_contract(self):
        stage = {
            "implementation": "shared",
            "encoder": "PointNetEncoder",
            "encoder_dimension": 512,
            "projection_head": "ProjectionHead",
            "projection_dimension": 128,
            "loss": "symmetric_infonce",
            "temperature": 0.25,
            "optimizer": "sgd",
            "learning_rate": 0.001,
            "weight_decay": 5e-5,
            "momentum": 0.0,
            "batch_size": 64,
            "epochs": 100,
            "scheduler": "none",
            "seed": 42,
            "save_each_epoch": True,
            "msc_initialization_epoch": 50,
        }

        self.assertEqual(
            validate_stage(
                {
                    "stages": {
                        "contrastive_pretrain": stage
                    }
                }
            ),
            stage,
        )

    def test_explicit_run_id_is_preserved(self):
        self.assertEqual(
            build_run_id("formal_run"),
            "formal_run",
        )


if __name__ == "__main__":
    unittest.main()
