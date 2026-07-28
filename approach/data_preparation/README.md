# Formal data preparation

This package prepares or migrates formal sparse test inputs, synchronized
point-level GT, exact source indices, state arrays, and metadata without
overwriting the source datasets.

## Locked resolution protocols

### Anomaly-ShapeNet

For both `pcd` and `new_pcd`:

- `input_points = floor(train_mean_points / 4)`
- `output_target_points = 4 * input_points`
- `generation_rounds = 1`

Existing verified historical products were migrated to the public layout.
Existing `test_input`, `test_output`, `gt_projected`, and `is_input_point`
files were not regenerated.

### Real3D-AD

For every test sample with `N` canonical points:

- `input_points = floor(N / 4)`
- `output_target_points = N`
- `generation_rounds = 1`

Canonical coordinate sources:

- normal sample: source test PCD
- anomalous sample: source GT TXT xyz+label rows

## Sparse-preparation outputs

- `test_input`
- `gt_projected`
- `fps_indices`
- `source_index`
- `is_input_point`
- `round_id`
- `metadata`

The exact same `fps_indices` slice canonical coordinates and point labels.

For every prepared Real3D-AD sparse input:

- `source_index = fps_indices`
- `is_input_point = all ones`
- `round_id = all zeros`

The Real3D-AD metadata records `canonical_source_kind` and
`canonical_source_path`.

## Verification

- Synthetic tests: 7/7 passed.
- Anomaly-ShapeNet `pcd`: 1312/1312 strict-order checks passed.
- Anomaly-ShapeNet `new_pcd`: 411/411 strict-order checks passed.
- Anomaly-ShapeNet total order mismatches: 0.
- Real3D-AD sparse-data checks: 1206/1206 passed.
- Real3D-AD coordinate mismatches: 0.
- Real3D-AD GT mismatches: 0.
- Real3D-AD metadata mismatches: 0.

Anomaly-ShapeNet formal data migration: complete
Real3D-AD sparse data preparation: complete
Real3D-AD test_output generation: complete

## Current boundary

This package prepares sparse inputs and synchronized sidecars. The separate
unified generation package has completed and audited `test_output` and final
output-level provenance arrays for all three dataset configurations.

Compact audit evidence is stored under `data/audits/`, and generation closeout
evidence is documented in `docs/GENERATION_STATUS.md`.
