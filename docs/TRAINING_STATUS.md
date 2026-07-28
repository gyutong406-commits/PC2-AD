# Training Status

## Final status

Unified training and artifact reconstruction: **complete**.

The three supported dataset configurations were trained independently with the
same public code framework:

- Anomaly-ShapeNet `pcd`
- Anomaly-ShapeNet `new_pcd`
- Real3D-AD

No cross-dataset mixing was used. The frozen archive under `checkpoints/` was
not modified.

## Public training pipeline

The completed training pipeline contains four stages:

1. Build candidate-generator training pairs and train the candidate generator.
2. Build normal training patches and run contrastive pretraining.
3. Initialize mean-shifted contrastive fine-tuning from the epoch-50
   contrastive-pretraining checkpoint.
4. Extract normalized 128-dimensional projection features, construct
   classwise Feature Banks, calculate two-neighbor cosine distances, and derive
   classwise p95 thresholds from normal training distances.

The canonical public implementations are:

- `approach/train/candidate_generator/build_candidate_data.py`
- `approach/train/candidate_generator/train.py`
- `approach/train/contrastive_normality/build_normality_data.py`
- `approach/train/contrastive_normality/contrastive_core.py`
- `approach/train/contrastive_normality/train_contrastive_pretrain.py`
- `approach/train/contrastive_normality/train_contrastive_msc.py`
- `approach/train/contrastive_normality/build_feature_bank.py`

## Verified formal artifact chain

| Dataset | Candidate generator | Contrastive pretraining used by MSC | MSC checkpoint | Feature Bank |
|---|---|---|---|---|
| Anomaly-ShapeNet `new_pcd` | best epoch 69; validation loss 9.307932; SHA256 `e76fc01ac744158267812154b408a5c1b42ffe27eb6f81ba465c32886baef4bd` | epoch 50; SHA256 `e51f00d8371a1aeef7dd5c99b2ea24b3016171c1f567037df8367a881a984fed` | best epoch 50; validation loss 2.573568; SHA256 `5f7aa17ed4c1478e18facaaa30babf2766096fcda6909ab6116dc3bb981f5922` | 12 classes; 5,919 training features; 1,901 validation features |
| Anomaly-ShapeNet `pcd` | best epoch 72; validation loss 9.789461; SHA256 `c6446dfae3de9a13473fe7ec4cdb43136789cdf590bd3b3ab9a06eca0f0ad46d` | epoch 50; SHA256 `fd8a5f8f6ff09a0111d828115b44f6f022b294f95fde0d51ab15dcf60da58862` | best epoch 47; validation loss 2.175969; SHA256 `d923d309a5eeb0868e70329ee08009c0714ddd5c2f4143cefd71cd1c662f2e8e` | 40 classes; 19,515 training features; 6,386 validation features |
| Real3D-AD | best epoch 61; validation loss 10.218636; SHA256 `16733f963f6240ecfdeeafbc341e09ea179a788dcfedefccff99a55481da4a1d` | epoch 50; SHA256 `5e9d2f3ebc71163aff93d0c43da6af7c912f54881b630c0ad2e893126589b1fb` | best epoch 48; validation loss 2.382246; SHA256 `84f458c7903f87c1a3c6f45f05b408fbbe8155ffcd496a88cbefd7a6a409f3b9` | 12 classes; 9,216 training features; 3,072 validation features |

## Feature Bank outputs

| Dataset | Formal output root | Summary SHA256 | Threshold SHA256 |
|---|---|---|---|
| Anomaly-ShapeNet `new_pcd` | `checkpoints_retrained/anomaly_shapenet_new_pcd/feature_bank/formal_seed42_20260717_142915` | `2fdd6857428bb2d821f71789b64ce16d5f4d7f69c5d66ade84733f2eee83658c` | `97527a5f0b48013a7cc0ce8bf940c7bf6ea15eb2d37c3f1333ea8c8dda64b4d1` |
| Anomaly-ShapeNet `pcd` | `checkpoints_retrained/anomaly_shapenet_pcd/feature_bank/formal_seed42_20260717_143222` | `a76d5de28df236c790c5506e1ae318d23c2739c9bd2f1fb0d01040985f9275f1` | `9a356b6df850b4837b9ed5bfef4a432d7db3d579093af12f03d432e9ab923f20` |
| Real3D-AD | `checkpoints_retrained/real3d_ad/feature_bank/formal_seed42_20260717_143515` | `1510b547cf70b3d1d9d5dfa3016790ca3ee0326e52223a978fb36a486fa5d45c` | `a7255ba1ceef6d7e53d67a0b215479a27758598935fcb4c700a24aedf0d47ba4` |

Across all three configurations, the formal Feature Banks contain:

- 64 classes
- 34,650 training features
- 11,359 validation features
- 34,650 Feature Bank rows

All features are finite float32 vectors and are L2-normalized. Training
two-neighbor searches exclude the query itself. Classwise thresholds exactly
match the p95 values recomputed from the stored normal training distances.

## Audit results

The formal Feature Bank closeout passed 759 checks with zero failures.

The exact end-to-end artifact-chain audit passed 113 checks with zero failures.
It verified candidate-generator checkpoint identity, the epoch-50
contrastive-pretraining initialization, the selected MSC checkpoint, and the
Feature Bank launch checkpoint for every dataset configuration.

## Repository policy

`training_artifacts/` and `checkpoints_retrained/` are local generated
workspaces and are intentionally excluded by `.gitignore`. Public source code,
configuration files, licenses, documentation, and reproducibility interfaces
remain visible to Git.

Historical source snapshots containing internal development names are retained
only under the ignored private provenance directory and are not part of the
public source tree.

## Pipeline handoff

Training and formal generation are complete. Remaining public-release work is
limited to release packaging and documentation. See
`docs/GENERATION_STATUS.md` for the 2929/2929 generation closeout.

`approach/train/candidate_generator/train_candidate_generator.py` is retained
as a compatibility/test-facing implementation; the formal five-GPU launcher
invokes `approach.train.candidate_generator.train`.
