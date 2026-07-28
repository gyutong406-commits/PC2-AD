# Public release checklist

## Source tree

- [x] Machine-specific paths removed.
- [x] Backup, migration, cache, and generated files excluded.
- [x] Detector-specific implementations excluded from this release.
- [x] Non-release experimental material excluded.
- [x] Python and shell syntax checks pass.

## Data and artifacts

- [x] Dataset payloads are not committed.
- [x] Model weight binaries are not committed.
- [x] Experimental result payloads are not committed.
- [x] Public manifests and asset registries contain portable paths.

## Third-party code

- [x] Repository-level license is included.
- [x] Grad-PU license text is included.
- [x] `THIRD_PARTY_NOTICES.md` describes the included third-party source.

## Reproducibility

- [x] The published training and generation environment files are included.
- [x] Public data and output contracts are documented.
- [x] The release audit passes in strict mode.
- [ ] Record the release commit in `results/manifests/RUN_REGISTRY.csv`.

## Documentation

- [x] README matches the published source tree.
- [x] Environment instructions match the published environment files.
- [x] Internal-only paths and commands are absent.
