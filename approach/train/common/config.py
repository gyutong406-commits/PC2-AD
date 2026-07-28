"""Strict configuration loader for the unified PC2-AD training framework."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import yaml


SUPPORTED_DATASETS = {
    "anomaly_shapenet_pcd",
    "anomaly_shapenet_new_pcd",
    "real3d_ad",
}

REQUIRED_STAGES = {
    "candidate_data",
    "candidate_generator",
    "normality_data",
    "contrastive_pretrain",
    "contrastive_msc",
    "feature_bank",
}

SHARED_CANDIDATE_CONTRACT = {
    "model": "P2PNet",
    "input_key": "candidate_1024",
    "target_key": "gt_1024",
    "loss": "get_p2p_loss",
    "trainable_scope": "all",
}

# Public configuration paths must be repository-relative. Absolute paths and
# parent-directory traversal are rejected below, so no historical path
# literals are embedded in the public runtime source.


class ConfigError(RuntimeError):
    """Raised when a training configuration violates the public contract."""


def find_repository_root(start: Path | None = None) -> Path:
    current = (start or Path(__file__)).resolve()

    if current.is_file():
        current = current.parent

    for candidate in (current, *current.parents):
        marker = (
            candidate
            / "docs"
            / "source_provenance"
            / "unified_training_contract.json"
        )

        if marker.is_file():
            return candidate

    raise ConfigError("Could not locate the PC2-AD repository root.")


def _require_mapping(
    value: Any,
    field_name: str,
) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{field_name} must be a mapping.")

    return dict(value)


def _require_nonempty_string(
    value: Any,
    field_name: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name} must be a non-empty string.")

    return value.strip()


def _validate_relative_path(
    raw_path: Any,
    field_name: str,
) -> str:
    value = _require_nonempty_string(raw_path, field_name)
    path = Path(value)

    if path.is_absolute():
        raise ConfigError(
            f"{field_name} must be repository-relative: {value}"
        )

    if ".." in path.parts:
        raise ConfigError(
            f"{field_name} may not escape the repository: {value}"
        )

    return value


def resolve_repository_path(
    repository_root: Path,
    raw_path: Any,
    field_name: str,
) -> Path:
    relative = _validate_relative_path(raw_path, field_name)
    resolved = (repository_root / relative).resolve()

    if (
        resolved != repository_root
        and repository_root not in resolved.parents
    ):
        raise ConfigError(
            f"{field_name} resolves outside the repository: {relative}"
        )

    return resolved


def _validate_class_list(
    value: Any,
) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ConfigError("dataset.classes must be a list.")

    classes = [
        _require_nonempty_string(item, "dataset.classes[]")
        for item in value
    ]

    if not classes:
        raise ConfigError("dataset.classes may not be empty.")

    if len(classes) != len(set(classes)):
        raise ConfigError("dataset.classes contains duplicate entries.")

    if classes != sorted(classes):
        raise ConfigError("dataset.classes must use deterministic sorting.")

    return classes


def _validate_output_path(
    repository_root: Path,
    raw_path: Any,
    field_name: str,
) -> Path:
    resolved = resolve_repository_path(
        repository_root,
        raw_path,
        field_name,
    )

    formal_data_root = (repository_root / "data").resolve()
    frozen_checkpoint_root = (
        repository_root / "checkpoints"
    ).resolve()

    if resolved == formal_data_root or formal_data_root in resolved.parents:
        raise ConfigError(
            f"{field_name} may not write inside formal data/: {resolved}"
        )

    if (
        resolved == frozen_checkpoint_root
        or frozen_checkpoint_root in resolved.parents
    ):
        raise ConfigError(
            f"{field_name} may not write inside frozen checkpoints/: {resolved}"
        )

    return resolved


def _validate_shared_candidate_contract(
    candidate_section: Mapping[str, Any],
) -> None:
    for key, expected in SHARED_CANDIDATE_CONTRACT.items():
        actual = candidate_section.get(key)

        if actual != expected:
            raise ConfigError(
                "candidate_generator."
                f"{key} must be {expected!r}, got {actual!r}"
            )

    if candidate_section.get("midpoint_interpolation_in_trainer") is not False:
        raise ConfigError(
            "candidate_generator.midpoint_interpolation_in_trainer "
            "must be false."
        )


def load_and_validate_config(
    config_path: str | Path,
    repository_root: Path | None = None,
) -> Dict[str, Any]:
    config_path = Path(config_path).resolve()
    repository_root = (
        repository_root.resolve()
        if repository_root is not None
        else find_repository_root(config_path)
    )

    if not config_path.is_file():
        raise ConfigError(f"Config file does not exist: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    config = _require_mapping(loaded, "configuration")

    if int(config.get("schema_version", -1)) != 1:
        raise ConfigError("schema_version must be 1.")

    dataset = _require_mapping(config.get("dataset"), "dataset")
    dataset_name = _require_nonempty_string(
        dataset.get("name"),
        "dataset.name",
    )

    if dataset_name not in SUPPORTED_DATASETS:
        raise ConfigError(
            f"Unsupported dataset.name: {dataset_name}"
        )

    dataset_root = resolve_repository_path(
        repository_root,
        dataset.get("root"),
        "dataset.root",
    )

    if not dataset_root.is_dir():
        raise ConfigError(
            f"dataset.root does not exist: {dataset_root}"
        )

    classes = _validate_class_list(dataset.get("classes"))

    actual_classes = sorted(
        path.name
        for path in dataset_root.iterdir()
        if path.is_dir() and (path / "train").is_dir()
    )

    if actual_classes != classes:
        raise ConfigError(
            "dataset.classes does not match the repository data tree."
        )

    expected_train_files = _require_mapping(
        dataset.get("expected_train_files"),
        "dataset.expected_train_files",
    )

    if set(expected_train_files) != set(classes):
        raise ConfigError(
            "dataset.expected_train_files keys must equal dataset.classes."
        )

    for class_name in classes:
        expected_count = int(expected_train_files[class_name])
        actual_count = sum(
            1
            for path in (dataset_root / class_name / "train").rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".pcd", ".ply", ".npy", ".npz"}
        )

        if expected_count != actual_count:
            raise ConfigError(
                f"Train-file count mismatch for {class_name}: "
                f"expected={expected_count} actual={actual_count}"
            )

    stages = _require_mapping(config.get("stages"), "stages")

    if set(stages) != REQUIRED_STAGES:
        raise ConfigError(
            "stages must contain exactly: "
            + ", ".join(sorted(REQUIRED_STAGES))
        )

    candidate_data = _require_mapping(
        stages["candidate_data"],
        "stages.candidate_data",
    )
    candidate_generator = _require_mapping(
        stages["candidate_generator"],
        "stages.candidate_generator",
    )

    if candidate_data.get("input_key") != "candidate_1024":
        raise ConfigError(
            "candidate_data.input_key must be candidate_1024."
        )

    if candidate_data.get("target_key") != "gt_1024":
        raise ConfigError(
            "candidate_data.target_key must be gt_1024."
        )

    _validate_shared_candidate_contract(candidate_generator)

    initialization_checkpoint = resolve_repository_path(
        repository_root,
        candidate_generator.get("initialization_checkpoint"),
        "stages.candidate_generator.initialization_checkpoint",
    )

    if not initialization_checkpoint.is_file():
        raise ConfigError(
            "Candidate initialization checkpoint does not exist: "
            f"{initialization_checkpoint}"
        )

    output_fields = [
        ("stages.candidate_data.output_root", candidate_data.get("output_root")),
        (
            "stages.candidate_generator.output_root",
            candidate_generator.get("output_root"),
        ),
        (
            "stages.normality_data.output_root",
            _require_mapping(
                stages["normality_data"],
                "stages.normality_data",
            ).get("output_root"),
        ),
        (
            "stages.contrastive_pretrain.output_root",
            _require_mapping(
                stages["contrastive_pretrain"],
                "stages.contrastive_pretrain",
            ).get("output_root"),
        ),
        (
            "stages.contrastive_msc.output_root",
            _require_mapping(
                stages["contrastive_msc"],
                "stages.contrastive_msc",
            ).get("output_root"),
        ),
        (
            "stages.feature_bank.output_root",
            _require_mapping(
                stages["feature_bank"],
                "stages.feature_bank",
            ).get("output_root"),
        ),
    ]

    resolved_outputs = {
        field_name: _validate_output_path(
            repository_root,
            raw_value,
            field_name,
        )
        for field_name, raw_value in output_fields
    }

    execution = _require_mapping(config.get("execution"), "execution")

    if execution.get("mode") != "auto":
        raise ConfigError("execution.mode must be auto.")

    gpus = execution.get("gpus")

    if not isinstance(gpus, list):
        raise ConfigError("execution.gpus must be a list.")

    if len(gpus) != len(set(gpus)):
        raise ConfigError("execution.gpus contains duplicate GPU ids.")

    for gpu in gpus:
        if not isinstance(gpu, int) or gpu < 0:
            raise ConfigError(
                "execution.gpus must contain non-negative integers."
            )

    if execution.get("require_explicit_gpus") is not True:
        raise ConfigError(
            "execution.require_explicit_gpus must be true."
        )

    resolved = copy.deepcopy(config)
    resolved["_resolved"] = {
        "repository_root": str(repository_root),
        "dataset_root": str(dataset_root),
        "initialization_checkpoint": str(initialization_checkpoint),
        "outputs": {
            key: str(value)
            for key, value in resolved_outputs.items()
        },
        "execution_mode": (
            "unassigned"
            if len(gpus) == 0
            else "single_gpu"
            if len(gpus) == 1
            else "ddp"
        ),
    }

    return resolved


def shared_algorithm_fingerprint(
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    stages = _require_mapping(config.get("stages"), "stages")

    return {
        "candidate_data": copy.deepcopy(stages["candidate_data"]),
        "candidate_generator": copy.deepcopy(stages["candidate_generator"]),
        "normality_data": copy.deepcopy(stages["normality_data"]),
        "contrastive_pretrain": copy.deepcopy(stages["contrastive_pretrain"]),
        "contrastive_msc": copy.deepcopy(stages["contrastive_msc"]),
        "feature_bank": copy.deepcopy(stages["feature_bank"]),
    }
