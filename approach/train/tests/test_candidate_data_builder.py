from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from approach.train.candidate_generator.build_candidate_data import (
    INPUT_KEY,
    TARGET_KEY,
    generator_arguments,
    split_samples_by_class,
    write_h5,
)


class CandidateDataBuilderTest(unittest.TestCase):
    def test_generator_arguments(self):
        args = generator_arguments()
        self.assertEqual(args.num_points, 256)
        self.assertEqual(args.up_rate, 4)
        self.assertEqual(args.patch_rate, 3)

    def test_classwise_split_is_deterministic(self):
        root = Path("/repository")

        grouped = {
            "a": [
                SimpleNamespace(
                    class_name="a",
                    absolute_path=root / f"a_{index}.pcd",
                )
                for index in range(4)
            ],
            "b": [
                SimpleNamespace(
                    class_name="b",
                    absolute_path=root / f"b_{index}.pcd",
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
            count = sum(
                first[sample.absolute_path] == "validation"
                for sample in samples
            )
            self.assertEqual(count, 1)

    def test_h5_keys_shapes_and_dtype(self):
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
            write_h5(path, inputs, targets)

            with h5py.File(path, "r") as handle:
                self.assertEqual(
                    set(handle.keys()),
                    {INPUT_KEY, TARGET_KEY},
                )
                self.assertEqual(
                    handle[INPUT_KEY].shape,
                    (2, 1024, 3),
                )
                self.assertEqual(
                    handle[TARGET_KEY].shape,
                    (2, 1024, 3),
                )
                self.assertEqual(
                    handle[INPUT_KEY].dtype,
                    np.dtype(np.float32),
                )
                self.assertEqual(
                    handle[TARGET_KEY].dtype,
                    np.dtype(np.float32),
                )


if __name__ == "__main__":
    unittest.main()
