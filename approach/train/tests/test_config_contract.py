"""Contract tests for all public training configurations."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from approach.train.common.config import (
    load_and_validate_config,
    shared_algorithm_fingerprint,
)


class UnifiedConfigContractTest(unittest.TestCase):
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
        cls.configs = [
            load_and_validate_config(
                path,
                repository_root=cls.repository_root,
            )
            for path in cls.config_paths
        ]

    def test_three_configs_load(self) -> None:
        self.assertEqual(len(self.configs), 3)

    def test_dataset_names_are_unique(self) -> None:
        names = [
            config["dataset"]["name"]
            for config in self.configs
        ]
        self.assertEqual(len(names), len(set(names)))

    def test_candidate_contract_is_identical(self) -> None:
        candidate_sections = [
            {
                key: value
                for key, value in config["stages"][
                    "candidate_generator"
                ].items()
                if key not in {
                    "initialization_checkpoint",
                    "output_root",
                }
            }
            for config in self.configs
        ]

        self.assertTrue(
            all(
                section == candidate_sections[0]
                for section in candidate_sections[1:]
            )
        )

    def test_all_shared_algorithms_are_identical(self) -> None:
        fingerprints = []

        for config in self.configs:
            fingerprint = shared_algorithm_fingerprint(config)

            for section in fingerprint.values():
                if isinstance(section, dict):
                    section.pop("output_root", None)
                    section.pop("initialization_checkpoint", None)

            fingerprints.append(
                json.dumps(
                    fingerprint,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )

        self.assertTrue(
            all(
                fingerprint == fingerprints[0]
                for fingerprint in fingerprints[1:]
            )
        )

    def test_formal_gpu_assignment_is_not_preselected(self) -> None:
        for config in self.configs:
            self.assertEqual(config["execution"]["gpus"], [])
            self.assertEqual(
                config["_resolved"]["execution_mode"],
                "unassigned",
            )


if __name__ == "__main__":
    unittest.main()
