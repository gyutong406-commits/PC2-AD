#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_NAME="${PC2AD_ENV_NAME:-gradpu118fix}"
ALLOW_UPDATE="${PC2AD_ALLOW_ENV_UPDATE:-0}"
CONDA_EXE="${CONDA_EXE:-}"

if [[ -z "${CONDA_EXE}" ]]; then
  CONDA_EXE="$(command -v conda || true)"
fi

if [[ -z "${CONDA_EXE}" ]]; then
  echo "ERROR: conda was not found." >&2
  exit 1
fi

ENV_FILE="${ROOT}/environments/gradpu118fix/environment.yml"
REQ_FILE="${ROOT}/environments/gradpu118fix/requirements.txt"

if "${CONDA_EXE}" env list | sed "s/*//g" | awk "{print \$1}" | grep -Fxq "${ENV_NAME}"; then
  if [[ "${ALLOW_UPDATE}" != "1" ]]; then
    echo "ERROR: Conda environment ${ENV_NAME} already exists." >&2
    echo "Set PC2AD_ALLOW_ENV_UPDATE=1 to update it explicitly." >&2
    exit 1
  fi
  "${CONDA_EXE}" env update -n "${ENV_NAME}" -f "${ENV_FILE}" --prune
else
  "${CONDA_EXE}" env create -n "${ENV_NAME}" -f "${ENV_FILE}"
fi

"${CONDA_EXE}" run -n "${ENV_NAME}" python -m pip install --no-deps -r "${REQ_FILE}"

for extension in Chamfer3D pointops; do
  source_dir="${ROOT}/approach/train/candidate_generator/vendor/gradpu/models/${extension}"
  echo "Building ${extension} from ${source_dir}"
  "${CONDA_EXE}" run -n "${ENV_NAME}" python -m pip install \
    --no-build-isolation --no-deps --force-reinstall "${source_dir}"
done

"${CONDA_EXE}" run -n "${ENV_NAME}" python -c 'import torch, chamfer_3D, pointops_cuda; print("torch=", torch.__version__); print("cuda=", torch.version.cuda); print("cuda_available=", torch.cuda.is_available()); print("extensions=PASS")'
"${CONDA_EXE}" run -n "${ENV_NAME}" python -m pip check

echo "gradpu118fix installation completed."
