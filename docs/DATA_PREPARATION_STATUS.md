# Data Preparation Status

## Final status

Anomaly-ShapeNet formal data migration: complete
Real3D-AD sparse data preparation: complete
Real3D-AD test_output generation: pending

## Verification summary

- Synthetic tests: 7/7 passed.
- Original datasets modified: No.
- Existing Anomaly-ShapeNet products regenerated: No.
- Real3D-AD test_output generated in this stage: No.

## Anomaly-ShapeNet

The verified historical products for `pcd` and `new_pcd` were migrated to the
public layout without rerunning FPS or regenerating existing outputs.

The independent strict-order audit checked that the points selected by
`is_input_point == 1` inside `test_output` are exactly equal to `test_input` in
point count, row order, and coordinates. No set comparison or nearest-neighbor
matching was used.

pcd_checked_samples=1312
pcd_order_mismatch_count=0

new_pcd_checked_samples=411
new_pcd_order_mismatch_count=0

total_checked_samples=1723
total_order_mismatch_count=0

Evidence:

- `data/audits/anomaly_shapenet_order_audit_summary.txt`
- `data/audits/anomaly_shapenet_order_audit_summary.json`

## Real3D-AD

For every sample with `N` canonical points:

- `input_points = floor(N / 4)`
- `output_target_points = N`
- `generation_rounds = 1`

Canonical coordinate rules:

- normal samples use the source test PCD;
- anomalous samples use the source GT TXT xyz+label rows.

The same `fps_indices` slice both canonical coordinates and point labels.
All 1206 metadata files record `canonical_source_kind` and
`canonical_source_path`.

real3dad_checked_samples=1206
real3dad_audit_pass_count=1206
real3dad_audit_failure_count=0
real3dad_alignment_target_mismatch_count=0
real3dad_expected_rounds_mismatch_count=0
real3dad_input_target_mismatch_count=0
real3dad_coordinate_mismatch_count=0
real3dad_gt_mismatch_count=0
real3dad_metadata_mismatch_count=0

Evidence:

- `data/audits/real3d_ad_reaudit_summary.txt`
- `data/audits/real3d_ad_reaudit_summary.json`

## Current boundary

This stage is complete for Anomaly-ShapeNet migration and Real3D-AD sparse-data
preparation. The separate accelerated generation stage must still create and
audit Real3D-AD `test_output` and its final output-level `is_input_point`.
