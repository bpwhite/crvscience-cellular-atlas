# Cellular Atlas (CytoHearth) — Verification & Validation Report

## Automated Release Suite (`73 passed; 0 failed`)

All verification passes offline under `cargo test --offline --release` (`0` warnings, `0` errors, `#![forbid(unsafe_code)]` on desktop):

- **Core Biophysics & 3D Scene Suite (`tests/simulation_tests.rs`, `69 passed`)**:
  - Organelle confinement invariants across all 32 cell lineages, 10 cell-cycle phases, 15 immune differentiation subtypes, plasmolysis, meiosis tetrads, and 6 embryo cleavage strategies.
  - Analytical SDF / LUT parity, Stokes fluid divergence-free scaling, Reynolds number monotonic scaling, 39 semantic organelle hex palette checks, GPU shader WGSL entry-point verification, SQLite WAL & JSON roundtrips, and `honors`/`curious`/`stress` Student Bot playthrough invariants.
- **Headless Algorithm & CLI Validation (`tests/headless_algorithm_validation.rs`, `4 passed`)**:
  - FIPS 180-4 SHA-256 verification against NIST `"abc"` and empty test vectors.
  - 64×64 procedural desktop icon RGBA generation and opacity verification.
  - Full 32-lineage deterministic `CrossLineageDigest` verification writing `validation/cellular_atlas_validation_summary.json` (`composite_sha256`: `6997192b433d40419ff4ac48f407b9411860b5c7cdf6a86f593aff228c735d34`).
  - End-to-end compiled CLI `--digest-json` and `--digest-csv` stdout/file tests.

Run the suite locally:

```bash
cargo test --offline --release
```

Recompute the 32-lineage SHA-256 digest via CLI:

```bash
cyto-hearth --digest-json validation/cellular_atlas_validation_summary.json
```

## Artifacts

- [`cellular_atlas_validation_summary.json`](cellular_atlas_validation_summary.json) — Structured telemetry across all 32 `CellType::ALL` lineages.
- [`headless_screenshot.png`](headless_screenshot.png) — `1600x1000` headless Chrome showcase featuring live `wgpu` 3D desktop renders.
