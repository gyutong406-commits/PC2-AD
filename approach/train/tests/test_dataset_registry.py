"""Tests for the shared dataset registry."""

from __future__ import annotations

import unittest
from pathlib import Path

from approach.train.common.config import ConfigError
from approach.train.datasets.registry import build_dataset_registry


class SharedDatasetRegistryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repository_root = Path(__file__).resolve().parents[3]
        cls.config_paths = [
            cls.repository_root
            / "configs"
            / "train"
            / "anomaly_shapenet_pcd.yaml",
            cls.repository_root
            / "configs"
            / "train"
            / "anomaly_shapenet_new_pcd.yaml",
            cls.repository_root
            / "configs"
            / "train"
            / "real3d_ad.yaml",
        ]
        cls.registries = [
            build_dataset_registry(
                path,
                repository_root=cls.repository_root,
            )
            for path in cls.config_paths
        ]

    def test_dataset_counts(self) -> None:
        expected = {
            "anomaly_shapenet_pcd": (40, 160),
            "anomaly_shapenet_new_pcd": (12, 48),
            "real3d_ad": (12, 48),
        }

        actual = {
            registry.dataset_name: (
                registry.class_count,
                registry.sample_count,
            )
            for registry in self.registries
        }

        self.assertEqual(actual, expected)

    def test_every_class_has_four_training_samples(self) -> None:
        for registry in self.registries:
            self.assertTrue(
                all(
                    count == 4
                    for count in registry.class_sample_counts().values()
                )
            )

    def test_sample_order_is_deterministic(self) -> None:
        for config_path, registry in zip(
            self.config_paths,
            self.registries,
        ):
            repeated = build_dataset_registry(
                config_path,
                repository_root=self.repository_root,
            )
            self.assertEqual(registry.samples, repeated.samples)

    def test_all_samples_are_inside_repository_data(self) -> None:
        formal_data_root = (
            self.repository_root / "data"
        ).resolve()

        for registry in self.registries:
            for sample in registry.samples:
                self.assertTrue(sample.absolute_path.is_file())
                self.assertIn(
                    formal_data_root,
                    sample.absolute_path.parents,
                )

    def test_class_filter_uses_shared_code(self) -> None:
        for registry in self.registries:
            selected_class = registry.classes[0]
            selected = tuple(
                registry.iter_samples([selected_class])
            )
            self.assertEqual(len(selected), 4)
            self.assertTrue(
                all(
                    sample.class_name == selected_class
                    for sample in selected
                )
            )

    def test_unknown_class_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            tuple(
                self.registries[0].iter_samples(
                    ["class_that_does_not_exist"]
                )
            )

    def test_total_training_sample_count(self) -> None:
        self.assertEqual(
            sum(
                registry.sample_count
                for registry in self.registries
            ),
            256,
        )


if __name__ == "__main__":
    unittest.main()
