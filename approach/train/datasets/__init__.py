"""Dataset discovery for the unified PC2-AD training framework."""

from .registry import (
    DatasetRegistry,
    TrainingSample,
    build_dataset_registry,
)

__all__ = [
    "DatasetRegistry",
    "TrainingSample",
    "build_dataset_registry",
]
