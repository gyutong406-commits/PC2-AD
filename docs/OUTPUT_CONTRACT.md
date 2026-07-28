# Output Contract

Every generated sample must satisfy:

1. test_output, is_input_point, source_index and round_id have equal lengths.
2. sum(is_input_point) equals the test_input point count.
3. Object-level inference uses all output points.
4. Point-level evaluation uses only input points.
5. Metadata records configuration, checkpoints, seeds and point counts.

For Real3D-AD:

- output point count equals the original per-sample point count;
- original points use round_id=0;
- generated points use round_id=1;
- generation round count equals one.
