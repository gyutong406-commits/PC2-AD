# PC²-AD

Official implementation of **PC²-AD: Point Cloud Resolution Compensation for 3D Anomaly Detection under Sampling-Resolution Mismatch**.

PC²-AD is an input-level point cloud resolution compensation framework designed to mitigate train–test sampling-resolution mismatch in 3D anomaly detection. It compensates sparse test point clouds using normal training data from the target domain while fully preserving the original observations.

The compensated point clouds can be directly processed by existing 3D anomaly detectors without modifying their architectures, retraining their parameters, or changing their anomaly-scoring rules.

## Method Overview

PC²-AD consists of three sequential modules: **Target Domain Candidate Generation (TCG)**, **Geometry-Aware Candidate Filtering (GACF)**, and **Local Deviation Consistency Refinement (LDCR)**.

### 1. Target Domain Candidate Generation (TCG)

TCG generates an overcomplete candidate pool for sparse test point clouds through two stages:

- **Target Domain Adaptation (TDA):** Adapts a pretrained Grad-PU distance estimator using normal training point clouds from the target domain. The estimator learns to predict the nearest-neighbor distances between query points and corresponding local reference patches.
- **Candidate Generation (CG):** Constructs initial candidates through midpoint interpolation and farthest point sampling (FPS), then iteratively optimizes query coordinates using the frozen adapted distance estimator. The generated candidates are merged and sampled through Morton-ordered blockwise FPS to form an overcomplete candidate pool.

The Candidate Generator does not directly regress final XYZ offsets. In the implementation, the distance estimator predicts a non-negative distance for each query point, and formal generation minimizes the predicted distances with respect to query coordinates for ten iterations.

### 2. Geometry-Aware Candidate Filtering (GACF)

GACF selects geometrically plausible and spatially distributed compensation points from the candidate pool.

It combines four operations:

- **Anchor-distance constraints:** Controls the distances between generated candidates and their nearest original observations.
- **Voxel deduplication:** Suppresses excessive local spatial redundancy.
- **Region-budgeted allocation:** Allocates compensation points according to the spatial distribution of original observations.
- **Hierarchical refill:** Progressively selects candidates from strict and relaxed candidate pools to satisfy regional budgets while prioritizing candidate reliability.

GACF produces an initial compensation set and retains unselected candidates as a reserve pool for subsequent refinement.

### 3. Local Deviation Consistency Refinement (LDCR)

LDCR reduces potential interference from newly added points by constraining their local deviation characteristics relative to the original observations.

It consists of two contrastive learning stages:

- **Contrastive Feature Pretraining (CFP):** Learns local feature representations using a shared PointNet encoder, a projection head, and a symmetric InfoNCE objective.
- **Mean-Shifted Contrastive Fine-Tuning (MSCF):** Incorporates category-specific reference centers into contrastive learning to improve the representation of local deviations relative to normal reference features.

After training, category-specific normal Feature Banks are constructed.

During inference, every original observation serves as an Anchor. LDCR evaluates the local deviation magnitudes of original observations, selected compensation points, and reserve candidates relative to the corresponding category-specific Feature Bank.

Based on global relative rankings and Anchor-referenced deviation differences, LDCR performs conditional one-to-one replacement within the same Anchor. This refinement preserves the compensation budget and the number of points assigned to each Anchor.

### Output

The final compensation points are concatenated with the original test point cloud in its original order.

PC²-AD therefore preserves every original observation without deleting or moving input points. Point provenance information is also recorded to distinguish original observations from newly generated compensation points.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the detailed architecture and [`docs/PIPELINE_WALKTHROUGH_ZH.md`](docs/PIPELINE_WALKTHROUGH_ZH.md) for the code-level Chinese walkthrough.

## Supported Experimental Protocols

PC²-AD supports three dataset configurations:

| Dataset configuration | Sparse-input policy | Output target | Compensation rounds |
|---|---|---|---:|
| Anomaly-ShapeNet `pcd` | `floor(class normal-train mean / 4)` | 4 × input count | 1 |
| Anomaly-ShapeNet `new_pcd` | `floor(class normal-train mean / 4)` | 4 × input count | 1 |
| Real3D-AD | `floor(original sample count / 4)` | Original per-sample count | 1 |

For the two Anomaly-ShapeNet configurations, the average number of points in normal training point clouds of each category defines the reference resolution.

For Real3D-AD, each test point cloud is downsampled to one-quarter of its original point count.

All configurations target fourfold resolution compensation.

The exact data and output requirements are specified in:

- [`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md)
- [`docs/OUTPUT_CONTRACT.md`](docs/OUTPUT_CONTRACT.md)
- [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md)

## External Resources

### Datasets and Downstream Detectors

The original datasets and third-party downstream anomaly detectors are not included in this Git repository.

Please obtain them from their official sources and comply with their respective licenses and terms of use.

### Released Checkpoints and Data

The released PC²-AD checkpoints and frozen training/evaluation data are available from:

[Google Drive — PC²-AD Release Assets](https://drive.google.com/drive/folders/1fdvB8n-HRUmFvGrtzsH3YNN8c64ZgkGk?usp=sharing)

The release contains two archives:

**`checkpoints.tar.gz`**

Contains the trained and adapted model assets required for the three dataset configurations, including:

- Pretrained and adapted distance estimators.
- Contrastive feature pretraining and fine-tuning checkpoints.
- Category-specific feature centers.
- Normal reference Feature Banks.
- Distance statistics and normality thresholds.

**`data.tar.gz`**

Contains the frozen training and evaluation assets, including:

- Normal training point clouds.
- Low-resolution test inputs.
- Resolution-compensated point clouds.
- Projected point-level ground-truth labels.
- FPS indices.
- Point provenance information.

Extract the archives into the repository root. The expected local directories are `checkpoints/` and `data/`.

The asset registry and integrity records are maintained in `checkpoints/ASSET_REGISTRY.csv`.

## Repository Structure

The repository separates implementation code, configuration files, documentation, and local experimental assets.

### Source and Configuration

```text
PC2-AD/
├── approach/
│   ├── data_preparation/       # Dataset preparation and audits
│   ├── train/                  # TDA, CFP, and MSCF training
│   └── generate/               # Formal generation pipeline
├── checkpoints/
│   └── ASSET_REGISTRY.csv      # Checkpoint asset registry
├── configs/                    # Training and data configurations
├── docs/                       # Contracts, architecture, and status
├── environments/               # Environment and build guidance
├── scripts/                    # Training and execution scripts
├── tests/                      # Contract and regression tests
└── THIRD_PARTY_NOTICES.md      # Third-party license notices
```

### Local Assets and Runtime Directories

The following directories contain downloaded assets or locally generated experimental artifacts. Their contents are not necessarily included in the Git repository.

```text
PC2-AD/
├── checkpoints/                # Downloaded model checkpoints
├── data/                       # Datasets and prepared point clouds
├── results/                    # Generation and evaluation outputs
└── training_artifacts/         # Intermediate training data and models
```

## Canonical Data Layout

Original datasets are not committed to this Git repository.

The expected local dataset structure is:

```text
data/
├── anomaly_shapenet/
│   ├── pcd/
│   │   └── <class>/
│   └── new_pcd/
│       └── <class>/
└── real3d_ad/
    └── <class>/
```

Prepared classes contain the relevant subset of the following directories:

```text
train/
test_input/
gt_projected/
fps_indices/
test_output/
is_input_point/
source_index/
round_id/
metadata/
```

Data preparation does not overwrite the original source datasets.

## Environment

The validated PC²-AD workflow uses the following software environment:

| Component | Version |
|---|---|
| Python | 3.8 |
| PyTorch | 2.0.1 |
| CUDA | 11.8 |
| Open3D | 0.18 |
| FAISS | GPU-enabled |

Other dependencies include NumPy, SciPy, pandas, scikit-learn, PyYAML, h5py, and TensorBoard.

The reference experiments were conducted on a server equipped with NVIDIA GeForce RTX 4090 D GPUs.

Learning-based upsampling baselines may require separate compatible environments. Vendored CUDA extensions must be compiled in the same PyTorch/CUDA environment used for the corresponding training or generation workflow.

Set executable paths explicitly:

```bash
export PC2AD_GENERATE_PYTHON=/path/to/generation/environment/bin/python
export PC2AD_TRAIN_PYTHON="$PC2AD_GENERATE_PYTHON"
```

See [`environments/README.md`](environments/README.md) for environment setup and build instructions.

## Asset Isolation

Each dataset configuration maintains its own independent assets and execution directories, including:

- Candidate Generator checkpoints.
- CFP and MSCF checkpoints.
- Category-specific feature centers and Feature Banks.
- Distance statistics and normality thresholds.
- Data preparation plans and metadata.
- Generation queues, caches, logs, and output directories.

Do not mix assets across:

- `anomaly_shapenet_pcd`
- `anomaly_shapenet_new_pcd`
- `real3d_ad`

Registered public assets and their integrity information are listed in `checkpoints/ASSET_REGISTRY.csv` and the corresponding configuration files.

## Data Preparation

### 1. Build an Anomaly-ShapeNet Plan

For the original Anomaly-ShapeNet configuration:

```bash
python -m approach.data_preparation.anomaly_shapenet.build_plan \
  --dataset_root /path/to/Anomaly-ShapeNet/pcd \
  --output_root "$PWD/data" \
  --subset pcd \
  --plan_csv data/plans/anomaly_shapenet_pcd_plan.csv
```

For Anomaly-ShapeNet-new, use:

```bash
--subset new_pcd
```

and the corresponding dataset root and plan filename.

### 2. Build a Real3D-AD Plan

```bash
python -m approach.data_preparation.real3d_ad.build_plan \
  --dataset_root /path/to/Real3D-AD \
  --output_root "$PWD/data" \
  --plan_csv data/plans/real3d_ad_plan.csv
```

### 3. Run Data Contract Tests

```bash
python -m unittest approach.data_preparation.tests.test_synthetic -v
```

Archived formal preparation audits report:

| Dataset configuration | Prepared test samples |
|---|---:|
| Anomaly-ShapeNet `pcd` | 1312/1312 |
| Anomaly-ShapeNet `new_pcd` | 411/411 |
| Real3D-AD | 1206/1206 |

## Training

Use one dataset configuration at a time. The following commands illustrate the training workflow using Anomaly-ShapeNet-new.

### 1. Build Candidate Generator Training Pairs

```bash
"$PC2AD_TRAIN_PYTHON" \
  -m approach.train.candidate_generator.build_candidate_data \
  --config configs/train/anomaly_shapenet_new_pcd.yaml \
  --device cuda:0
```

This step generates normalized `candidate_1024`/`gt_1024` H5 training pairs.

### 2. Train the Candidate Generator

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
PC2AD_TRAIN_PYTHON="$PC2AD_TRAIN_PYTHON" \
  bash scripts/train_candidate_generator_5gpu.sh \
  anomaly_shapenet_new_pcd
```

The formal trainer is:

```text
approach.train.candidate_generator.train
```

The released configuration uses:

- 90 training epochs.
- Per-GPU batch size of 8.
- Adam optimizer with a learning rate of `1e-5`.
- Automatic mixed precision (AMP).
- TF32 acceleration.
- Exact-once, no-padding distributed data parallel (DDP) sampling.

### 3. Build Normality Training Patches

```bash
"$PC2AD_TRAIN_PYTHON" \
  -m approach.train.contrastive_normality.build_normality_data \
  --config configs/train/anomaly_shapenet_new_pcd.yaml \
  --candidate_checkpoint \
    training_artifacts/anomaly_shapenet_new_pcd/candidate_generator/selected/best.pth \
  --gpus 0,1,2,3,4
```

Normal training point clouds are sparsified and restored using the frozen Candidate Generator. Normalized 1024-point local patches are then constructed for contrastive learning.

### 4. Contrastive Feature Pretraining (CFP)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
"$PC2AD_TRAIN_PYTHON" \
  -m approach.train.contrastive_normality.train_contrastive_pretrain \
  --config configs/train/anomaly_shapenet_new_pcd.yaml \
  --run_id formal_seed42
```

CFP runs for 60 epochs and saves checkpoints at every epoch.

The epoch-50 checkpoint, `epoch_0050.pth`, is retained for subsequent MSCF initialization.

### 5. Mean-Shifted Contrastive Fine-Tuning (MSCF)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
"$PC2AD_TRAIN_PYTHON" \
  -m approach.train.contrastive_normality.train_contrastive_msc \
  --config configs/train/anomaly_shapenet_new_pcd.yaml \
  --init_checkpoint \
    checkpoints_retrained/anomaly_shapenet_new_pcd/contrastive_pretrain/<run>/checkpoints/epoch_0050.pth \
  --run_id formal_seed42
```

MSCF computes category-specific feature centers and trains for 50 epochs.

### 6. Build Category-Specific Feature Banks

```bash
"$PC2AD_TRAIN_PYTHON" \
  -m approach.train.contrastive_normality.build_feature_bank \
  --config configs/train/anomaly_shapenet_new_pcd.yaml \
  --checkpoint \
    checkpoints_retrained/anomaly_shapenet_new_pcd/contrastive_msc/<run>/checkpoints/best.pth \
  --run_id formal_seed42 \
  --gpus 0,1,2,3,4
```

The Feature Bank stores normalized 128-dimensional normal feature projections and two-neighbor cosine-distance statistics.

See [`docs/TRAINING_STATUS.md`](docs/TRAINING_STATUS.md) for the audited formal training artifact identities.

## Formal Generation

Formal generation uses the dataset-specific generation configuration and an isolated SQLite task queue.

### 1. Build the Generation Queue

```bash
"$PC2AD_GENERATE_PYTHON" \
  -m approach.generate.common.build_queue \
  --config approach/generate/configs/anomaly_shapenet_new_pcd.json \
  --stage_round 1 \
  --scheduler_db \
    results/generation/anomaly_shapenet_new_pcd/scheduler/tasks.sqlite \
  --reset
```

### 2. Start Generation Workers

```bash
"$PC2AD_GENERATE_PYTHON" \
  -m approach.generate.common.scheduler \
  --config approach/generate/configs/anomaly_shapenet_new_pcd.json
```

Start one persistent worker on each configured physical GPU.

### 3. Generation Procedure

Formal generation uses:

- Deterministic Morton-block FPS.
- 1024-point candidate patches.
- Ten gradient-based query-coordinate refinement steps.
- Geometry-aware exact-count candidate selection.
- Anchor-referenced one-to-one normality replacement.

Formal generation has been audited as complete for all 2,929 samples across the three dataset configurations.

See [`docs/GENERATION_STATUS.md`](docs/GENERATION_STATUS.md) for the detailed generation records.

## Output Contract

For an upsampled sample with `N` original input points, the output must satisfy:

```python
test_output[0:N] == test_input

is_input_point[0:N] == 1
round_id[0:N] == 0
source_index[0:N] == 0..N-1

is_input_point[N:] == 0
round_id[N:] == 1
source_index[N:] == -1
```

The output therefore contains the complete original input as an unchanged prefix, followed by the newly generated compensation points.

The evaluation protocol uses:

- **Object-level inference:** All points in `test_output` participate in downstream anomaly detection.
- **Point-level evaluation:** Only original observed points, identified by `is_input_point == 1`, are evaluated against `gt_projected`.

This separation ensures that point-level evaluation remains aligned with the original observations and their projected ground-truth labels.

See [`docs/OUTPUT_CONTRACT.md`](docs/OUTPUT_CONTRACT.md) for the complete output specification.

## Reproducibility and Experiment Records

The repository includes documentation and audit records for the major experimental stages:

- [`docs/DATA_PREPARATION_STATUS.md`](docs/DATA_PREPARATION_STATUS.md)
- [`docs/TRAINING_STATUS.md`](docs/TRAINING_STATUS.md)
- [`docs/GENERATION_STATUS.md`](docs/GENERATION_STATUS.md)
- [`docs/TASK_STATUS.md`](docs/TASK_STATUS.md)
- [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md)

These records document data preparation, training artifacts, formal generation, and release verification.

## Release Hygiene

Before publishing the repository:

- Do not include machine-specific build products.
- Exclude `__pycache__` directories.
- Exclude smoke-test outputs.
- Exclude local training workspaces.
- Exclude local generation and evaluation result workspaces.
- Exclude migration backups.
- Exclude ABI-specific compiled extensions.
- Preserve the integrity records for released model assets.
- Do not run destructive cleanup commands on a dirty worktree.

Follow [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md) and the release audit before preparing a public release.

Every redistributed third-party component must retain its upstream license and copyright notices. Confirm the applicable license evidence before redistributing vendored code.

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

Repository-original PC²-AD code is released under the repository-level license.

Vendored third-party components retain their respective upstream licenses and notices. Please refer to the corresponding license files and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

Citation information will be added after publication.

