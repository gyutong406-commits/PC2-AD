# Normality Data Builder

Unified preprocessing for contrastive normality training.

- `normal_clouds`: Anomaly-ShapeNet and compatible datasets.
- `prebuilt_sparse_patches`: Real3D-AD sparse-patch adapter.
- Frozen Candidate Generator; no generator training in this stage.
- Canonical output: `patch_1024`, `seed_xyz`, `patch_centroid`, `patch_furthest`, `class_name`, `sample_name`, `patch_idx`.

Validate:
`python -m approach.data_preparation.normality_training.build_normality_data --config configs/normality_data/anomaly_shapenet_pcd.yaml --validate-only`
