#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PC2AD_TRAIN_PYTHON:-${PC2AD_GENERATE_PYTHON:-python}}"

if [[ "$#" -lt 1 ]]; then
    echo "Usage: $0 <anomaly_shapenet_pcd|anomaly_shapenet_new_pcd|real3d_ad> [trainer arguments...]" >&2
    exit 2
fi

DATASET="$1"
shift

case "$DATASET" in
    anomaly_shapenet_pcd)
        CONFIG="$REPO/configs/train/anomaly_shapenet_pcd.yaml"
        ;;
    anomaly_shapenet_new_pcd)
        CONFIG="$REPO/configs/train/anomaly_shapenet_new_pcd.yaml"
        ;;
    real3d_ad)
        CONFIG="$REPO/configs/train/real3d_ad.yaml"
        ;;
    *)
        echo "Unknown dataset: $DATASET" >&2
        exit 2
        ;;
esac

cd "$REPO"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export PYTHONUNBUFFERED=1

exec "$PYTHON_BIN" \
    -m torch.distributed.run \
    --standalone \
    --nproc_per_node=5 \
    -m approach.train.candidate_generator.train \
    --config "$CONFIG" \
    "$@"
