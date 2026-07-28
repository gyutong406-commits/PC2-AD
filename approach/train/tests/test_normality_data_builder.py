from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from approach.train.contrastive_normality.build_normality_data import (
    GENERATOR_DATASET,
    PATCH_KEY,
    PATCH_POINTS,
    PATCH_RATE,
    UPSAMPLING_RATE,
    generator_arguments,
    normalize_patches,
    parse_gpu_ids,
    split_samples_by_class,
    write_normality_h5,
)


class NormalityDataBuilderTest(unittest.TestCase):
    def test_locked_constants(self):
        self.assertEqual(GENERATOR_DATASET, "pu1k")
        self.assertEqual(PATCH_KEY, "patch_1024")
        self.assertEqual(PATCH_POINTS, 1024)
        self.assertEqual(UPSAMPLING_RATE, 4)
        self.assertEqual(PATCH_RATE, 3)

        args = generator_arguments()
        self.assertEqual(args.num_points, 256)
        self.assertEqual(args.up_rate, 4)
        self.assertEqual(args.patch_rate, 3)

    def test_gpu_parser(self):
        self.assertEqual(
            parse_gpu_ids("0,2,4"),
            [0, 2, 4],
        )

        with self.assertRaises(Exception):
            parse_gpu_ids("1,1")

    def test_classwise_split_uses_reference_names(self):
        root = Path("/repository")
        grouped = {
            "a": [
                SimpleNamespace(
                    absolute_path=root / f"a_{index}.pcd"
                )
                for index in range(4)
            ],
            "b": [
                SimpleNamespace(
                    absolute_path=root / f"b_{index}.pcd"
                )
                for index in range(4)
            ],
        }

        first = split_samples_by_class(
            grouped,
            validation_ratio=0.2,
            seed=42,
        )
        second = split_samples_by_class(
            grouped,
            validation_ratio=0.2,
            seed=42,
        )

        self.assertEqual(first, second)

        for samples in grouped.values():
            validation_count = sum(
                first[sample.absolute_path] == "val"
                for sample in samples
            )
            self.assertEqual(validation_count, 1)

    def test_patch_normalization(self):
        patches = np.asarray(
            [
                [
                    [0.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                ]
            ],
            dtype=np.float32,
        )

        normalized, centroid, furthest = (
            normalize_patches(patches)
        )

        self.assertEqual(
            normalized.shape,
            patches.shape,
        )
        self.assertEqual(
            centroid.shape,
            (1, 3),
        )
        self.assertEqual(
            furthest.shape,
            (1,),
        )
        self.assertAlmostEqual(
            float(
                np.max(
                    np.linalg.norm(
                        normalized,
                        axis=2,
                    )
                )
            ),
            1.0,
            places=6,
        )

    def test_h5_contract(self):
        data = {
            "patch_1024": np.zeros(
                (2, 1024, 3),
                dtype=np.float32,
            ),
            "seed_xyz": np.zeros(
                (2, 3),
                dtype=np.float32,
            ),
            "patch_centroid": np.zeros(
                (2, 3),
                dtype=np.float32,
            ),
            "patch_furthest": np.ones(
                (2,),
                dtype=np.float32,
            ),
            "class_name": np.asarray(
                ["a", "b"],
                dtype=object,
            ),
            "sample_name": np.asarray(
                ["a.pcd", "b.pcd"],
                dtype=object,
            ),
            "patch_idx": np.asarray(
                [0, 0],
                dtype=np.int64,
            ),
        }

        with tempfile.TemporaryDirectory() as directory:
            path = (
                Path(directory)
                / "normality.h5"
            )

            write_normality_h5(
                path,
                data,
            )

            with h5py.File(
                path,
                "r",
            ) as handle:
                self.assertEqual(
                    handle["patch_1024"].shape,
                    (2, 1024, 3),
                )
                self.assertEqual(
                    handle["seed_xyz"].shape,
                    (2, 3),
                )
                self.assertEqual(
                    handle["patch_idx"].shape,
                    (2,),
                )


if __name__ == "__main__":
    unittest.main()
