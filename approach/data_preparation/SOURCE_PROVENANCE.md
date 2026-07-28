# Frozen-source provenance

Public code uses source identifiers so historical internal names do not enter
the release tree. Exact server paths are written by the installer to a private
provenance receipt outside the Git repository.

| ID | SHA256 | Migrated responsibility |
|---|---|---|
| S1 | `6272b06dd2be096cab469c32ab77d921ff93dfa53d225122e548cf9f0e4a36d0` | Anomaly-ShapeNet train statistics and integer input rule |
| S2 | `b6ee4c33f6ff69864c176a0a5ae80c254dec83a98a0592d310b3067c09d36f31` | Real3D-AD sample enumeration and point-count statistics |
| S3 | `f83381198ea9574f8c59b2d2a91c9b2c64049af879c5f4a5df329267a3096a1d` | Dataset traversal, sample naming, and PCD I/O reference |
| S4 | `c26331ebf6e73fa3d2bb7ab3ebeb5cba84bdc2313a324b344dec1478efecf489` | Anomaly-ShapeNet GT coordinate/label semantics |
| S5 | `196b59628cd71b7d9cf0c7bf3b315bff55be4cd86cbb8f16d8ac6743be1fda62` | Twelve-class subset path and label semantics |
| S6 | `044619ad68b7dd87634b7d688d0d72326b1959222d03c8c11e7aa57effd5ae50` | Plan schema, unique keys, unique paths, and plan validation |
| S7 | `8cef0b3d0ce698d7851286dcb8c821a0438782eda9b795f77ffb7dd217e9a87e` | Morton partition, quota allocation, exact FPS indices, atomic output |
| S8 | `028428c7189083a70bbff96bd3f69589c4eca56f5e73f1b7220412e8caa7c7cf` | GT loading and strict bidirectional reordering |
| S9 | `10a17f9d537df51ce21625d32ed58fc1b609404086fb9ba14167c537ae41337a` | Structural and semantic output audit |

Core functions include a `FROZEN_SOURCES` declaration naming the source IDs and
hashes from which their discrete logic was migrated.
