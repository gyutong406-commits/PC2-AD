# PC²-AD

Official implementation of **PC²-AD: Point Cloud Resolution Compensation for 3D Anomaly Detection under Sampling-Resolution Mismatch**.

PC²-AD compensates sparse test point clouds using normal training data from the target domain to mitigate sampling-resolution mismatch in 3D anomaly detection. It preserves all original observations and works with existing downstream detectors without modifying or retraining them.

## Method Overview

PC²-AD consists of three sequential modules:

- **Target Domain Candidate Generation (TCG):** Adapts a pretrained Grad-PU distance estimator to the target domain and generates an overcomplete candidate pool.
- **Geometry-Aware Candidate Filtering (GACF):** Selects compensation points using distance constraints, voxel deduplication, and regional budgets.
- **Local Deviation Consistency Refinement (LDCR):** Refines the selection through same-anchor one-to-one replacement based on local deviations from category-specific normal Feature Banks.

The final output concatenates the unchanged input points with the selected compensation points.

## Data and Checkpoints

Download the released assets from:

[Google Drive — PC²-AD Release Assets](https://drive.google.com/drive/folders/1fdvB8n-HRUmFvGrtzsH3YNN8c64ZgkGk?usp=sharing)

| Archive | Contents |
|---|---|
| `checkpoints.tar.gz` | Pretrained and adapted distance estimators, CFP/MSCF checkpoints, category centers, Feature Banks, distance statistics, and thresholds |
| `data.tar.gz` | Normal training clouds, sparse test inputs, compensated clouds, projected ground-truth labels, FPS indices, and point provenance |

Extract both archives into the repository root, producing `checkpoints/` and `data/`.

Asset mappings and integrity records are provided in [`checkpoints/ASSET_REGISTRY.csv`](checkpoints/ASSET_REGISTRY.csv), [`checkpoints/manifest.csv`](checkpoints/manifest.csv), and [`checkpoints/sha256.txt`](checkpoints/sha256.txt).

The three dataset configurations use independent checkpoints, Feature Banks, plans, and runtime workspaces. Do not mix their assets.

Original datasets and third-party downstream detectors are not included in Git. Obtain them from their official sources and follow their respective licenses.

## Repository Structure

| Directory | Purpose |
|---|---|
| `approach/data_preparation/` | Data preparation and alignment checks |
| `approach/train/` | Candidate generator training, contrastive learning, and Feature Bank construction |
| `approach/generate/` | Candidate generation, geometry filtering, refinement, and scheduling |
| `configs/` | Training and data preparation configurations |
| `checkpoints/` | Asset registries and downloaded model assets |
| `data/` | Audit summaries and local dataset assets |
| `environments/` | Environment specifications, installation, and verification |
| `scripts/` | Training launcher and release audit |
| `docs/` | Architecture, protocols, and experiment records |
| `results/` | Run registry and local outputs |

Tests are located in `approach/data_preparation/tests/` and `approach/train/tests/`. Local training outputs are stored under `training_artifacts/` and `checkpoints_retrained/`.

## Environment

The published `gradpu118fix` environment uses Python 3.8.20, PyTorch 2.0.1, CUDA 11.8, Open3D 0.18.0, and GPU-enabled FAISS. Reference experiments used NVIDIA GeForce RTX 4090 D GPUs.

Run the following commands from the repository root.

### Installation

```bash
bash environments/gradpu118fix/install.sh
```

### Verification

```bash
conda run -n gradpu118fix \
  python environments/gradpu118fix/verify.py
```

Expected final line: `FINAL_STATUS=PASS`.

### Python Executables

For the published Conda environment:

```bash
export PC2AD_TRAIN_PYTHON="$(conda run -n gradpu118fix which python)"
export PC2AD_GENERATE_PYTHON="$PC2AD_TRAIN_PYTHON"
```

Alternatively, set executable paths explicitly:

```bash
export PC2AD_GENERATE_PYTHON=/path/to/generation/environment/bin/python
export PC2AD_TRAIN_PYTHON="$PC2AD_GENERATE_PYTHON"
```

Environment specifications and dependencies are in [`environments/gradpu118fix/`](environments/gradpu118fix/). Compile CUDA extensions in the environment that will load them.

## Data Preparation

### Dataset Layout and Protocols

The local dataset roots are:

- `data/anomaly_shapenet/pcd/<class>/`
- `data/anomaly_shapenet/new_pcd/<class>/`
- `data/real3d_ad/<class>/`

Prepared classes contain the relevant subset of `train/`, `test_input/`, `gt_projected/`, `fps_indices/`, `test_output/`, `is_input_point/`, `source_index/`, `round_id/`, and `metadata/`.

| Dataset configuration | Sparse-input count | Output target |
|---|---|---|
| Anomaly-ShapeNet `pcd` | `floor(class normal-train mean / 4)` | `4 × input count` |
| Anomaly-ShapeNet `new_pcd` | `floor(class normal-train mean / 4)` | `4 × input count` |
| Real3D-AD | `floor(original sample count / 4)` | Original per-sample count |

All three configurations use one compensation round. The same FPS indices select input coordinates and their corresponding ground-truth labels.

Source datasets remain unchanged. Plans contain machine-specific absolute paths; rebuild or explicitly relocate them for a new installation.

### 1. Build an Anomaly-ShapeNet Plan

For the original Anomaly-ShapeNet configuration:

```bash
python -m approach.data_preparation.anomaly_shapenet.build_plan \
  --dataset_root /path/to/Anomaly-ShapeNet/pcd \
  --output_root "$PWD/data" \
  --subset pcd \
  --plan_csv data/plans/anomaly_shapenet_pcd_plan.csv
```

For Anomaly-ShapeNet-new, use the following option with the corresponding dataset root and plan filename:

```bash
--subset new_pcd
```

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

## Training

The following workflow uses Anomaly-ShapeNet-new. Train each dataset configuration independently. Replace path placeholders such as `<run>` with the corresponding local run directory before execution.

### 1. Build Candidate Generator Training Pairs

```bash
"$PC2AD_TRAIN_PYTHON" \
  -m approach.train.candidate_generator.build_candidate_data \
  --config configs/train/anomaly_shapenet_new_pcd.yaml \
  --device cuda:0
```

This produces normalized `candidate_1024`/`gt_1024` H5 pairs.

### 2. Train the Candidate Generator

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
PC2AD_TRAIN_PYTHON="$PC2AD_TRAIN_PYTHON" \
  bash scripts/train_candidate_generator_5gpu.sh \
  anomaly_shapenet_new_pcd
```

The launcher invokes `approach.train.candidate_generator.train`. The released configuration uses 90 epochs, Adam with a learning rate of `1e-5`, and a per-GPU batch size of 8.

### 3. Build Normality Training Patches

```bash
"$PC2AD_TRAIN_PYTHON" \
  -m approach.train.contrastive_normality.build_normality_data \
  --config configs/train/anomaly_shapenet_new_pcd.yaml \
  --candidate_checkpoint \
    training_artifacts/anomaly_shapenet_new_pcd/candidate_generator/selected/best.pth \
  --gpus 0,1,2,3,4
```

Normal training clouds are sparsified and restored using the frozen Candidate Generator, then converted into normalized 1024-point patches.

### 4. Contrastive Feature Pretraining (CFP)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
"$PC2AD_TRAIN_PYTHON" \
  -m approach.train.contrastive_normality.train_contrastive_pretrain \
  --config configs/train/anomaly_shapenet_new_pcd.yaml \
  --run_id formal_seed42
```

CFP runs for 60 epochs. Retain `epoch_0050.pth` for MSCF initialization.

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

MSCF computes category-specific centers and trains for 50 epochs.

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

Feature Banks store normalized 128-dimensional projections and two-neighbor cosine-distance statistics.

### Additional Data-Builder Validation

The separate builder under `approach/data_preparation/normality_training/` supports `normal_clouds` and `prebuilt_sparse_patches` preparation modes using a frozen Candidate Generator. It is distinct from the training-stage entry in Step 3.

Its configuration validation command is:

`python -m approach.data_preparation.normality_training.build_normality_data --config configs/normality_data/anomaly_shapenet_pcd.yaml --validate-only`

## Generation

Generation uses dataset-specific resource paths and an isolated SQLite queue. Before running, ensure that the plan, checkpoints, and Feature Bank resources referenced by the generation configuration exist locally. The published runtime configuration uses physical GPUs 0–4.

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

The scheduler starts one persistent worker per configured physical GPU.

## Output and Evaluation

The output preserves the original input as an unchanged prefix and appends compensation points. Provenance arrays distinguish the two groups:

| Field | Original input points | Added points |
|---|---|---|
| `is_input_point` | `1` | `0` |
| `round_id` | `0` | `1` |
| `source_index` | Local input indices | `-1` |

- **Object-level inference:** Use all points in `test_output`.
- **Point-level evaluation:** Evaluate only original observations, selected by `is_input_point == 1`, against `gt_projected`.

See the [output contract](docs/OUTPUT_CONTRACT.md) for details.

## Documentation

- [Architecture and execution entry points](docs/ARCHITECTURE.md)
- [Code-level walkthrough in Chinese](docs/PIPELINE_WALKTHROUGH_ZH.md)
- [Data contract](docs/DATA_CONTRACT.md) and [experiment protocol](docs/EXPERIMENT_PROTOCOL.md)
- [Data preparation records](docs/DATA_PREPARATION_STATUS.md)
- [Training records](docs/TRAINING_STATUS.md)
- [Generation records](docs/GENERATION_STATUS.md)
- [Checkpoint mapping](checkpoints/artifact_mapping.md)
- [Release checklist](docs/RELEASE_CHECKLIST.md)

## License

Repository-original code is released under the [Apache License 2.0](LICENSE). Vendored third-party components retain their upstream licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

Citation information will be added after publication.
