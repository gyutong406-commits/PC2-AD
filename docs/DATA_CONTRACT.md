# Data Contract

Fixed public names:

- train
- test_input
- gt_projected
- test_output
- is_input_point
- fps_indices
- source_index
- round_id
- metadata

gt_projected is used only for point-level evaluation.

is_input_point=True means the point originates from test_input.

is_input_point=False means the point was added by PC²-AD.
