# Generation Status

## Final status

**PASS**

The formal PC2-AD generation stage is complete for all three dataset configurations.

## Dataset summary

| Dataset | Samples | Queue | Content and provenance audit | Exact file set |
|---|---:|---|---|---|
| Anomaly-ShapeNet `pcd` | 1312 | 1312 done, 0 failed | 1312/1312 PASS | PASS |
| Anomaly-ShapeNet `new_pcd` | 411 | 411 done, 0 failed | 411/411 PASS | PASS |
| Real3D-AD | 1206 | 1206 done, 0 failed | 1206/1206 PASS | PASS |
| **Total** | **2929** | **2929 done, 0 failed** | **2929/2929 PASS** | **PASS** |

## Formal output products

Each sample contains:

- `test_output`
- `is_input_point`
- `round_id`
- `source_index`
- `metadata`

Total formal output files: **14645**.

For every dataset and every output family:

- missing files: 0
- extra files: 0

## Provenance contract

- Input points occupy the unchanged output prefix.
- Input-point `source_index` values are local indices `0..N-1`.
- Generated-point `source_index` values use the `-1` sentinel.
- Input points use `is_input_point=1` and `round_id=0`.
- Generated points use `is_input_point=0` and `round_id=1`.
- Maximum audited input-prefix coordinate error: `0.0`.

## Dataset protocols

### Anomaly-ShapeNet

- `pcd` and `new_pcd` use one generation round.
- The target point count is `4 * floor(train_mean / 4)`.

### Real3D-AD

- Each sample starts from `floor(N/4)` input points.
- The exact target is that samples original point count `N`.
- Generation uses one round only.

## Q_msc diagnostic audit

`train_distance_by_patch.csv` is absent from the three reconstructed Feature Bank directories.
This only makes the percentile diagnostic `Q_msc` unavailable.

The active implementation:

- ranks points using raw `D_msc`;
- uses raw `D_msc` rank gaps and distance gaps for replacement decisions;
- uses `Q_msc` only in diagnostic and pair-log fields.

Therefore:

- candidate selection impact: none
- geometry selection impact: none
- rank-search impact: none
- swap-acceptance impact: none
- final-output impact: none
- regeneration required: no

## Audit evidence

- Anomaly-ShapeNet `pcd`: `results/generation/anomaly_shapenet_pcd/audit/formal_20260718_122602`
- Anomaly-ShapeNet `new_pcd`: `results/generation/anomaly_shapenet_new_pcd/audit/formal_20260718_123912`
- Real3D-AD corrected content audit: `results/generation/real3d_ad/audit/corrected_20260718_114636`
- Real3D-AD exact file-set audit: `results/generation/real3d_ad/audit/file_set_20260718_124044`
- Project generation closeout: `results/generation/closeout/formal_20260718_124346`
- Q_msc functional-impact audit: `results/generation/closeout/q_msc_impact_20260718_124709`

## Remaining project work

Generation is complete. Remaining work belongs to downstream detector evaluation, metric aggregation, parameter-sensitivity experiments, and final repository documentation.
