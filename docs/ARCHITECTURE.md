# PC²-AD Architecture and Canonical Execution Paths

This document identifies the canonical public implementation paths in the current repository and summarizes their contracts.

## Canonical pipeline

```text
Data plan and sparse input
  -> Candidate Generator pair construction
  -> Candidate Generator distance-field adaptation
  -> Normality patch construction with the frozen generator
  -> Contrastive Normality Pretraining symmetric InfoNCE pretraining
  -> Mean-Shifted Contrastive Fine-Tuning classwise mean-shifted contrastive training from epoch 50
  -> classwise Feature Banks and normal-distance statistics
  -> formal candidate generation
  -> geometry-safe exact-count selection
  -> same-anchor one-to-one normality replacement
  -> traceable aligned output
```

## Canonical entry points

| Stage | Module or script |
|---|---|
| Anomaly-ShapeNet plan | `python -m approach.data_preparation.anomaly_shapenet.build_plan` |
| Real3D-AD plan | `python -m approach.data_preparation.real3d_ad.build_plan` |
| Candidate pairs | `python -m approach.train.candidate_generator.build_candidate_data` |
| Candidate training | `scripts/train_candidate_generator_5gpu.sh` → `approach.train.candidate_generator.train` |
| Normality patches | `python -m approach.train.contrastive_normality.build_normality_data` |
| Contrastive Normality Pretraining pretraining | `python -m approach.train.contrastive_normality.train_contrastive_pretrain` |
| Mean-Shifted Contrastive Fine-Tuning training | `python -m approach.train.contrastive_normality.train_contrastive_msc` |
| Feature Bank | `python -m approach.train.contrastive_normality.build_feature_bank` |
| Queue build | `python -m approach.generate.common.build_queue` |
| Formal scheduler | `python -m approach.generate.common.scheduler` |
| Per-sample pipeline | `approach.generate.common.pipeline` |

## Candidate Generator semantics

The Candidate Generator is a learned unsigned point-to-surface distance field, not a direct coordinate regressor. P2PNet predicts one non-negative distance per query point. Formal inference minimizes the mean predicted distance with respect to the query coordinates for ten iterations, while the original patch features remain fixed.

## Normality semantics

The normality encoder consumes normalized 1024-point patches and produces an L2-normalized 128-dimensional projection. Classwise Feature Banks store normal training projections. The formal score is the sum of two cosine-neighbor distances.

## Formal generation invariants

- All input points are preserved as the unchanged output prefix.
- Geometry selection produces exactly the required number of new points.
- Normality adjustment is one-to-one and same-anchor only.
- Per-anchor selected-point quotas are unchanged by replacement.
- Generated points use `is_input_point=0`, `round_id=1`, and `source_index=-1`.
- Point-level metrics use input points only; object-level inference uses all output points.

## Compatibility and historical code

The tree contains compatibility, migration, and historical implementations. They must not be presented as equivalent canonical entry points without a call-site audit. In particular:

- `approach/train/candidate_generator/train.py` is the formal trainer invoked by the five-GPU launcher.
- `approach/train/candidate_generator/train_candidate_generator.py` is retained as a compatibility/test-facing implementation.
- `approach/train/contrastive_normality/build_normality_data.py` is the canonical training-stage builder.
- `approach/data_preparation/normality_training/` contains migration/unified preparation material and should be documented separately from the canonical training entry.

See `docs/PIPELINE_WALKTHROUGH_ZH.md` for the code-level explanation.
