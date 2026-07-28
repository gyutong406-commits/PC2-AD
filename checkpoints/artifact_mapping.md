# Checkpoint Artifact Mapping

This document records the verified mapping from the original experimental directories to the public `checkpoints/` layout.

## Verification status

- Registered artifacts: **190**
- SHA256-verified artifacts: **190**
- Missing registered artifacts: **0**
- Target conflicts: **0**
- Public-name violations: **0**

## Dataset coverage

| Dataset | Subset | Registered files | Feature Bank classes |
|---|---:|---:|---:|
| Anomaly-ShapeNet | new_pcd | 44 | 12 |
| Anomaly-ShapeNet | pcd | 100 | 40 |
| Real3D-AD | full | 45 | 12 |
| shared | pretrained | 1 | 0 |

## Public directory layout

```text
checkpoints/
├── candidate_generator/
│   ├── pretrained/
│   └── finetuned/
├── contrastive_pretrain/
├── contrastive_msc/
├── centers/
├── feature_banks/
└── distance_stats/
```

## Formal checkpoint roles

- `candidate_generator/pretrained/`: official Grad-PU PU1K initialization.
- `candidate_generator/finetuned/`: one dataset-specific candidate generator per evaluated subset.
- `contrastive_pretrain/`: InfoNCE checkpoints, including `epoch_0050.pth`, which initializes MSC training.
- `contrastive_msc/`: best and last MSC checkpoints.
- `centers/`: class-center matrices and supporting metadata.
- `feature_banks/`: per-class normalized 128-dimensional Feature Banks and their metadata.
- `distance_stats/`: Normality-Distance Analysis distance summaries, thresholds, collapse checks, and patch-level statistics.

## Dataset-specific provenance

### Anomaly-ShapeNet / pcd

- Uses the independently finetuned candidate generator and normality artifacts trained for the original `pcd` subset.

### Anomaly-ShapeNet / new_pcd

- Uses the independently finetuned candidate generator under `output_g25_newpcd_flow_aligned`.
- Uses the independent 12-class MSC checkpoint, Feature Banks, and distance statistics.
- Formal generation logs confirmed the 12-class runtime configuration.

### Real3D-AD

- Uses the independently finetuned Real3D-AD candidate generator.
- Uses the independent 12-class Real3D-AD MSC checkpoint, Feature Banks, centers, and distance statistics.
- Resolution restoration follows the final per-sample protocol: each degraded test sample is restored to its own original test point count.

## Complete source mapping

The exact original absolute path, public path, SHA256, shape, and checkpoint-key summary for every artifact are recorded in `ASSET_REGISTRY.csv`.
