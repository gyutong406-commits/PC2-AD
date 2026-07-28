from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import yaml

from approach.train.candidate_generator.train_candidate_generator import (
    CandidatePatchDataset,
    INPUT_KEY,
    TARGET_KEY,
    make_model_arguments,
    validate_stage,
)


class CandidateGeneratorTrainerTest(unittest.TestCase):
    def stage(self):
        return {
            "implementation": "shared",
            "input_key": "candidate_1024",
            "target_key": "gt_1024",
            "model": "P2PNet",
            "loss": "get_p2p_loss",
            "trainable_scope": "all",
            "midpoint_interpolation_in_trainer": False,
            "batch_size": 8,
            "epochs": 80,
            "learning_rate": 1e-5,
            "optimizer": "adam",
            "weight_decay": 0.0,
            "learning_rate_decay_step": 20,
            "learning_rate_decay_factor": 0.5,
            "local_sigma": 0.02,
            "num_workers": 4,
            "save_interval": 10,
            "seed": 42,
        }

    def test_stage_contract(self):
        stage = validate_stage(
            {
                "stages": {
                    "candidate_generator": self.stage(),
                }
            }
        )

        self.assertEqual(stage["model"], "P2PNet")
        self.assertEqual(
            stage["loss"],
            "get_p2p_loss",
        )
        self.assertEqual(
            stage["trainable_scope"],
            "all",
        )

    def test_model_arguments_match_reference(self):
        args = make_model_arguments(self.stage())

        self.assertEqual(args.num_points, 256)
        self.assertEqual(args.up_rate, 4)
        self.assertEqual(args.k, 16)
        self.assertEqual(args.block_num, 3)
        self.assertEqual(args.layer_num, 3)
        self.assertEqual(args.feat_dim, 32)
        self.assertEqual(args.bn_size, 1)
        self.assertEqual(args.growth_rate, 32)
        self.assertEqual(args.local_sigma, 0.02)
        self.assertFalse(args.use_random_input)
        self.assertFalse(args.truncate_distance)

    def test_h5_dataset_contract(self):
        inputs = np.zeros(
            (2, 1024, 3),
            dtype=np.float32,
        )
        targets = np.ones(
            (2, 1024, 3),
            dtype=np.float32,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.h5"

            with h5py.File(path, "w") as handle:
                handle.create_dataset(
                    INPUT_KEY,
                    data=inputs,
                )
                handle.create_dataset(
                    TARGET_KEY,
                    data=targets,
                )

            dataset = CandidatePatchDataset(
                path,
                augment=False,
            )

            self.assertEqual(len(dataset), 2)

            input_points, target_points, radius = (
                dataset[0]
            )

            self.assertEqual(
                tuple(input_points.shape),
                (1024, 3),
            )
            self.assertEqual(
                tuple(target_points.shape),
                (1024, 3),
            )
            self.assertEqual(
                tuple(radius.shape),
                (1,),
            )


if __name__ == "__main__":
    unittest.main()
