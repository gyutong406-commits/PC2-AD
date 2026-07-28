# Unified Training Contract

## Datasets

The shared PC2-AD training framework supports:

- Anomaly-ShapeNet `pcd`
- Anomaly-ShapeNet `new_pcd`
- Real3D-AD

Dataset selection is performed only through configuration.

## Shared Stage Entrypoints

The framework provides one shared entrypoint for each stage:

1. build candidate data
2. train the candidate generator
3. build normality data
4. run contrastive pretraining
5. run mean-shifted contrastive training
6. build the Feature Bank and statistics

## Candidate Data and Training

All datasets use the Anomaly-ShapeNet candidate method as the canonical implementation.

The shared data contract is:

- input: `candidate_1024`
- target: `gt_1024`

The shared training contract is:

- model: `P2PNet`
- loss: `get_p2p_loss`
- identical forward process for every dataset
- identical loss implementation for every dataset
- identical parameter-freezing strategy for every dataset
- the freezing strategy is taken from the Anomaly-ShapeNet reference trainer
- no midpoint interpolation inside the trainer
- no dataset-specific training algorithm branch

Dataset adapters may only provide data roots, class lists, sample discovery, initialization checkpoints, and output paths.

## Anomaly-ShapeNet Subsets

`pcd` and `new_pcd` use identical data construction, candidate training, contrastive pretraining, mean-shifted contrastive training, and Feature Bank code.

## Contrastive Normality

All datasets share the same:

- PointNet encoder
- projection head
- InfoNCE implementation
- class-wise center computation
- mean-shifted contrastive learning

## Feature Bank

All datasets share the same:

- Feature Bank construction
- cosine k-nearest-neighbor distance
- percentile threshold computation
- metadata and audit format

## Execution

The same codebase supports both single-GPU execution and DistributedDataParallel. The execution mode is selected automatically from the configured GPU count.

## Safety

Formal data and the existing `checkpoints/` directory remain read-only. New outputs are written only under:

`checkpoints_retrained/<dataset>/<stage>/<run_id>/`
