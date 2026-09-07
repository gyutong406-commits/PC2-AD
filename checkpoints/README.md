# Checkpoints

This Git repository includes checkpoint metadata and the asset registry.
Model binaries are distributed separately in `checkpoints.tar.gz`,
available through the download link in the
[main README](../README.md#external-resources).

The directory structure below describes the released checkpoint
archive. Model assets should be placed under `checkpoints/` in the
local repository.

## Contents

| Directory | Purpose |
|---|---|
| `candidate_generator/` | Official initialization and dataset-specific candidate-generator checkpoints |
| `contrastive_pretrain/` | InfoNCE pretraining checkpoints |
| `contrastive_msc/` | Mean-shifted contrastive normality checkpoints |
| `centers/` | Class centers and center metadata |
| `feature_banks/` | Per-class normalized Feature Banks and metadata |
| `distance_stats/` | Distance summaries, thresholds, and validation statistics |

## Registered datasets

- Anomaly-ShapeNet `pcd`
- Anomaly-ShapeNet `new_pcd`
- Real3D-AD

The three dataset-specific candidate generators and MSC models are independent artifacts and must not be substituted across datasets.

## Metadata files

- `ASSET_REGISTRY.csv`: complete source-to-public mapping, SHA256, shape, checkpoint keys, and verification status.
- `manifest.csv`: compact public artifact manifest.
- `sha256.txt`: SHA256 values for all registered checkpoint assets.
- `artifact_mapping.md`: directory roles and dataset provenance.
- `missing_artifacts.md`: missing-item and exclusion statement.

## Integrity

The archive contains 190 registered artifacts. Every registered artifact passed post-copy SHA256 verification.

Internal experimental names are intentionally excluded from public file and directory names. Internal checkpoint state-dict keys remain unchanged to preserve compatibility.
