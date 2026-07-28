# Data

Original datasets and generated point clouds are not committed to Git.

The canonical repository-local roots are:

```text
data/anomaly_shapenet/pcd
data/anomaly_shapenet/new_pcd
data/real3d_ad
```

Data-preparation commands must write only to the configured repository-local output root. Source datasets are read-only and must never be overwritten.

The plan CSV files under `data/plans/` are formal audit snapshots. They contain the absolute paths used on the machine that produced the audited artifacts. For a new installation, rebuild or explicitly relocate the plans rather than editing them silently.
