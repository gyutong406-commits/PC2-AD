"""Synthetic tests that do not access any real dataset or GPU."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..common.fps_sampling import (
    NumpyFPSBackend,
    hierarchical_spatial_fps_indices,
)
from ..common.gt_alignment import align_gt_to_test_order
from ..common.output_writer import (
    build_state_arrays,
    validate_output_arrays,
)
from ..common.plan_schema import (
    PLAN_VERSION,
    anomaly_shapenet_resolution,
    real3d_ad_resolution,
    write_plan_csv,
)
from ..real3d_ad.build_plan import is_normal_sample as real3d_is_normal_sample


class SyntheticDataPreparationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.original = rng.normal(size=(64, 3)).astype(np.float32)
        # Make coordinates provably unique and deterministic.
        self.original[:, 0] += np.arange(64, dtype=np.float32) * 0.01

    def test_plan_csv_uses_real_lf_line_endings(self):
        with TemporaryDirectory() as temporary_directory:
            plan_path = Path(temporary_directory) / "plan.csv"

            row = {
                "plan_version": PLAN_VERSION,
                "dataset": "real3d_ad",
                "subset": "full",
                "class_name": "synthetic",
                "sample_name": "sample.pcd",
                "sample_stem": "sample",
                "sample_type": "normal",
                "source_test_path": "/synthetic/source/test/sample.pcd",
                "source_gt_path": "",
                "original_points": 16,
                "gt_required": 0,
                "gt_format": "whitespace_xyz_label",
                "train_sample_count": 1,
                "train_point_counts": "16",
                "train_point_sum": 16,
                "train_mean_points": 16.0,
                "input_points": 4,
                "input_rule": "floor(original_points/4)",
                "output_target_points": 16,
                "output_rule": "original_points",
                "generation_rounds": 1,
                "fps_method": "hierarchical_spatial_fps",
                "fps_seed": 42,
                "fps_block_size": 4096,
                "fps_batch_size": 16,
                "morton_bits": 21,
                "gt_match_tolerance": 1e-6,
                "require_bijective_match": 1,
                "require_unique_indices": 1,
                "require_complete_coverage": 1,
                "test_input_path": "/synthetic/output/test_input/sample.pcd",
                "gt_projected_path": "/synthetic/output/gt_projected/sample.npy",
                "fps_indices_path": "/synthetic/output/fps_indices/sample.npy",
                "source_index_path": "/synthetic/output/source_index/sample.npy",
                "is_input_point_path": "/synthetic/output/is_input_point/sample.npy",
                "round_id_path": "/synthetic/output/round_id/sample.npy",
                "metadata_path": "/synthetic/output/metadata/sample.json",
                "plan_status": "ready",
                "plan_error": "",
                "note": "",
            }

            write_plan_csv([row], plan_path)
            raw = plan_path.read_bytes()

            self.assertGreater(raw.count(b"\n"), 0)
            self.assertEqual(raw.count(b"\r"), 0)
            self.assertNotIn(b"\\n", raw)
            self.assertTrue(raw.endswith(b"\n"))

    def test_real3d_normal_filename_classification(self):
        self.assertTrue(real3d_is_normal_sample("142_good.pcd"))
        self.assertTrue(real3d_is_normal_sample("142_good_cut.pcd"))
        self.assertFalse(real3d_is_normal_sample("363_bulge.pcd"))
        self.assertFalse(real3d_is_normal_sample("363_bulge_cut.pcd"))

    def test_locked_resolution_protocols(self):
        anomaly = anomaly_shapenet_resolution([101, 102, 103, 104])
        self.assertEqual(anomaly["input_points"], 25)
        self.assertEqual(anomaly["output_target_points"], 100)
        self.assertEqual(anomaly["generation_rounds"], 1)

        real = real3d_ad_resolution(103)
        self.assertEqual(real["input_points"], 25)
        self.assertEqual(real["output_target_points"], 103)
        self.assertEqual(real["generation_rounds"], 1)

    def test_fps_indices_and_synchronized_slicing(self):
        indices, stats = hierarchical_spatial_fps_indices(
            self.original,
            16,
            NumpyFPSBackend(),
            block_size=19,
            fps_batch_size=4,
            morton_bits=10,
        )
        self.assertEqual(indices.dtype, np.int64)
        self.assertEqual(len(indices), 16)
        self.assertEqual(len(np.unique(indices)), 16)
        self.assertGreaterEqual(int(indices.min()), 0)
        self.assertLess(int(indices.max()), len(self.original))
        self.assertEqual(stats["fps_partition"], "morton")

        labels = (np.arange(64) % 7 == 0).astype(np.uint8)
        test_input = self.original[indices]
        gt_projected = labels[indices]
        source_index, is_input_point, round_id = build_state_arrays(indices)

        validate_output_arrays(
            self.original,
            labels,
            indices,
            test_input,
            gt_projected,
            source_index,
            is_input_point,
            round_id,
        )
        self.assertTrue(np.array_equal(test_input, self.original[indices]))
        self.assertTrue(np.array_equal(gt_projected, labels[indices]))
        self.assertTrue(np.array_equal(source_index, indices))
        self.assertTrue(np.all(is_input_point == 1))
        self.assertTrue(np.all(round_id == 0))

    def test_strict_gt_reordering(self):
        labels = (np.arange(64) % 5 == 0).astype(np.uint8)
        permutation = np.random.default_rng(7).permutation(64)
        gt_xyz = self.original[permutation].astype(np.float64)
        gt_labels = labels[permutation]

        aligned, report = align_gt_to_test_order(
            self.original.astype(np.float64),
            gt_xyz,
            gt_labels,
            tolerance=1e-8,
            n_jobs=1,
        )
        self.assertTrue(report.bijective)
        self.assertEqual(report.unique_forward_indices, 64)
        self.assertEqual(report.unique_reverse_indices, 64)
        self.assertTrue(np.array_equal(aligned, labels))

    def test_ambiguous_duplicate_gt_is_rejected(self):
        test = self.original[:4].astype(np.float64)
        gt = test.copy()
        gt[1] = gt[0]
        labels = np.array([0, 0, 1, 0], dtype=np.uint8)
        with self.assertRaises(RuntimeError):
            align_gt_to_test_order(
                test,
                gt,
                labels,
                tolerance=1e-8,
                n_jobs=1,
            )

    def test_import_path_does_not_import_torch(self):
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
