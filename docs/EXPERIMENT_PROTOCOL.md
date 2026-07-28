# Experiment Protocol

## Anomaly-ShapeNet pcd and new_pcd

For each category:

1. Compute the mean point count of normal training samples.
2. Use one quarter of that mean as the category test_input point count.
3. Generate test_input using FPS.
4. Project ground truth using the same FPS indices.
5. Generate test_output at the category training-mean point count.
6. Compare test_input and test_output using identical downstream settings.

## Real3D-AD

For each original test sample:

1. Let the original point count be N.
2. Generate test_input by FPS downsampling to N/4.
3. Save the exact FPS indices.
4. Project ground truth using the same indices.
5. Generate exactly N output points in one generation round.
6. Compare only test_input and test_output.

Real3D-AD does not use category training-mean targets, intermediate resolutions,
continuous trend experiments, or multiple generation rounds.
