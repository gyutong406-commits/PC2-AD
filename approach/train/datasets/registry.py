"""Shared read-only dataset discovery for all PC2-AD training stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Sequence, Tuple

from approach.train.common.config import (
    ConfigError,
    load_and_validate_config,
)


SUPPORTED_POINT_SUFFIXES = {
    ".pcd",
    ".ply",
    ".npy",
    ".npz",
}


@dataclass(frozen=True, order=True)
class TrainingSample:
    """One deterministic normal training sample."""

    dataset_name: str
    class_name: str
    sample_name: str
    relative_path: str
    absolute_path: Path

    def to_dict(self) -> Dict[str, str]:
        return {
            "dataset_name": self.dataset_name,
            "class_name": self.class_name,
            "sample_name": self.sample_name,
            "relative_path": self.relative_path,
            "absolute_path": str(self.absolute_path),
        }


@dataclass(frozen=True)
class DatasetRegistry:
    """Validated dataset inventory shared by every training stage."""

    repository_root: Path
    config_path: Path
    dataset_name: str
    dataset_root: Path
    classes: Tuple[str, ...]
    samples: Tuple[TrainingSample, ...]

    @property
    def class_count(self) -> int:
        return len(self.classes)

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    def samples_for_class(
        self,
        class_name: str,
    ) -> Tuple[TrainingSample, ...]:
        if class_name not in self.classes:
            raise ConfigError(
                f"Unknown class {class_name!r} for {self.dataset_name}."
            )

        return tuple(
            sample
            for sample in self.samples
            if sample.class_name == class_name
        )

    def class_sample_counts(self) -> Dict[str, int]:
        return {
            class_name: len(self.samples_for_class(class_name))
            for class_name in self.classes
        }

    def iter_samples(
        self,
        selected_classes: Sequence[str] | None = None,
    ) -> Iterator[TrainingSample]:
        if selected_classes is None:
            yield from self.samples
            return

        requested = tuple(selected_classes)

        if len(requested) != len(set(requested)):
            raise ConfigError(
                "selected_classes contains duplicate entries."
            )

        unknown = sorted(set(requested) - set(self.classes))

        if unknown:
            raise ConfigError(
                "selected_classes contains unknown classes: "
                + ", ".join(unknown)
            )

        requested_set = set(requested)

        for sample in self.samples:
            if sample.class_name in requested_set:
                yield sample

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "dataset_root": str(self.dataset_root),
            "class_count": self.class_count,
            "sample_count": self.sample_count,
            "classes": list(self.classes),
            "class_sample_counts": self.class_sample_counts(),
            "samples": [
                sample.to_dict()
                for sample in self.samples
            ],
        }


def _discover_class_samples(
    repository_root: Path,
    dataset_name: str,
    dataset_root: Path,
    class_name: str,
) -> Tuple[TrainingSample, ...]:
    train_root = dataset_root / class_name / "train"

    if not train_root.is_dir():
        raise ConfigError(
            f"Missing train directory for {class_name}: {train_root}"
        )

    sample_paths = sorted(
        (
            path.resolve()
            for path in train_root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_POINT_SUFFIXES
        ),
        key=lambda path: str(path.relative_to(train_root.resolve())),
    )

    if not sample_paths:
        raise ConfigError(
            f"No supported training samples found for {class_name}."
        )

    records = []

    for path in sample_paths:
        if repository_root != path and repository_root not in path.parents:
            raise ConfigError(
                f"Training sample resolves outside the repository: {path}"
            )

        relative_path = str(path.relative_to(repository_root))

        records.append(
            TrainingSample(
                dataset_name=dataset_name,
                class_name=class_name,
                sample_name=str(path.relative_to(train_root.resolve())),
                relative_path=relative_path,
                absolute_path=path,
            )
        )

    return tuple(records)


def build_dataset_registry(
    config_path: str | Path,
    repository_root: Path | None = None,
) -> DatasetRegistry:
    config_path = Path(config_path).resolve()

    config = load_and_validate_config(
        config_path,
        repository_root=repository_root,
    )

    resolved = config["_resolved"]
    repository_root = Path(
        resolved["repository_root"]
    ).resolve()
    dataset_root = Path(
        resolved["dataset_root"]
    ).resolve()

    dataset_name = str(config["dataset"]["name"])
    classes = tuple(config["dataset"]["classes"])

    samples = tuple(
        sample
        for class_name in classes
        for sample in _discover_class_samples(
            repository_root=repository_root,
            dataset_name=dataset_name,
            dataset_root=dataset_root,
            class_name=class_name,
        )
    )

    if tuple(sorted(samples)) != samples:
        raise ConfigError(
            "Training samples are not in deterministic order."
        )

    relative_paths = [
        sample.relative_path
        for sample in samples
    ]

    if len(relative_paths) != len(set(relative_paths)):
        raise ConfigError(
            "Duplicate training sample paths were discovered."
        )

    expected_counts = {
        str(class_name): int(count)
        for class_name, count in config["dataset"][
            "expected_train_files"
        ].items()
    }

    actual_counts = {
        class_name: sum(
            sample.class_name == class_name
            for sample in samples
        )
        for class_name in classes
    }

    if actual_counts != expected_counts:
        raise ConfigError(
            "Discovered training sample counts do not match config."
        )

    return DatasetRegistry(
        repository_root=repository_root,
        config_path=config_path,
        dataset_name=dataset_name,
        dataset_root=dataset_root,
        classes=classes,
        samples=samples,
    )
