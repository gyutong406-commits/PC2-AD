# Missing and Excluded Artifacts

## Required artifacts

No required formal training artifact is missing.

- Candidate-generator checkpoints: complete.
- InfoNCE pretraining checkpoints: complete.
- MSC checkpoints: complete.
- Class centers: complete.
- Per-class Feature Banks: complete.
- Distance statistics and thresholds: complete.

## Intentionally excluded

- Temporary smoke-test outputs are not formal release artifacts.
- Historical experimental variants are not included.
- Parameter-sensitivity outputs are not included because those experiments will be rerun separately.
- Historical Real3D-AD train-mean target plans are not included. The final protocol restores each degraded sample to its own original test point count.
- Generated point clouds, downstream detector outputs, and evaluation results are outside this checkpoint archive.

## Verification

All 190 registered files were copied rather than moved and were verified against their source SHA256 values after copying.
