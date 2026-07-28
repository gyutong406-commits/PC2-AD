# Environments

This release publishes one validated environment for PC²-AD training and
generation.

## Published environment

| Environment | Responsibility | Python | PyTorch | CUDA | Open3D |
| --- | --- | ---: | ---: | ---: | ---: |
| `gradpu118fix` | Candidate Generator training, Contrastive Normality training, Feature Bank construction, and formal generation | 3.8.20 | 2.0.1 | 11.8 | 0.18.0 |

Environment files:

```text
environments/gradpu118fix/environment.yml
environments/gradpu118fix/explicit-linux-64.txt
environments/gradpu118fix/requirements.txt
environments/gradpu118fix/install.sh
environments/gradpu118fix/verify.py
```

## Installation

```bash
bash environments/gradpu118fix/install.sh
```

## Verification

```bash
conda run -n gradpu118fix \
  python environments/gradpu118fix/verify.py
```

Expected final line:

```text
FINAL_STATUS=PASS
```

## Executable variables

```bash
export PC2AD_TRAIN_PYTHON="$(conda run -n gradpu118fix which python)"
export PC2AD_GENERATE_PYTHON="$PC2AD_TRAIN_PYTHON"
```

## Compiled binary policy

Compiled CUDA and C++ outputs are local build products and are not committed.
Rebuild extensions inside the environment that will load them. Do not copy
shared libraries, build directories, or Python caches from another machine.
