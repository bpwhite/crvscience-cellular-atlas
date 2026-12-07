# Cellular Atlas (CytoHearth v1.7.0)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Rust Safe](https://img.shields.io/badge/Rust-forbid(unsafe__code)%20desktop-orange.svg)](#safety--verification)
[![Zenodo Concept DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24910403-informational.svg)](https://doi.org/10.5281/zenodo.24910403)
[![CRV Science Apps Hub](https://img.shields.io/badge/CRV%20Science-Apps%20Hub-14b8a6.svg)](https://crvscience.com/apps)

**Cellular Atlas** (`cyto-hearth` v1.7.0) is a real-time, safe-Rust (`#![cfg_attr(not(target_os = "android"), forbid(unsafe_code))]`) 3D `wgpu 24.0` PBR/subsurface and `eframe`/`egui 0.31` workstation simulating **32 prokaryotic, protist, fungal, plant, specialized human/animal tissue, and embryonic cleavage lineages**, **15 bifurcating hematopoietic immune subtypes**, **39 semantically colored organelle compartments**, coupled **low-Reynolds-number incompressible Stokes cytosolic fluid dynamics**, **Radial Atlas**, **Cell Codex**, **Guided Tour**, **17 Guided Labs**, **Student Bot**, and **SQLite WAL** persistence.

![Cellular Atlas Workbench](validation/headless_screenshot.png)

---

## Quick Start (Desktop, Headless CLI & Android)

```bash
# Launch interactive 3D wgpu + egui desktop workstation
cargo run --release

# Launch specific cellular lineages & physiological stages
cargo run --release -- --cell-type animal --stage metaphase
cargo run --release -- --cell-type immune --immune-subtype macrophage
cargo run --release -- --cell-type apicomplexan --stage g1
cargo run --release -- --cell-type neuron --stage g0
cargo run --release -- --cell-type human-egg --stage g0

# Run full 73-test offline verification suite (--release)
cargo test --offline --release

# Export deterministic 32-lineage SHA-256 verification digest (JSON or CSV)
cargo run --release -- --digest-json validation/cellular_atlas_validation_summary.json
cargo run --release -- --digest-csv validation/cellular_atlas_digest.csv

# Run physics & offscreen GPU wgpu benchmarks across all lineages
cargo run --release -- --benchmark
cargo run --release -- --gpu-benchmark --gpu-snapshot out.png

# Build & install signed Android arm64-v8a Vulkan APK (Android SDK 36 & NDK r27)
powershell -ExecutionPolicy Bypass -File .\tools\build_android_apk.ps1 -Install
```

---

## Thirty-Two Cellular Lineages & Capabilities

- **Core Division & Protists**: `Animal Somatic (Mitosis)`, `Animal Meiosis (2n -> 4x1n)`, `Immune Leukocyte (15-node HSC Tree)`, `Plant Parenchyma`, `Plant Guard Cell`, `Fungal Budding Yeast`, `Amoeba proteus`, `Paramecium caudatum`, `Apicomplexan Tachyzoite (Toxoplasma gondii)`, `Marine Diatom`, `Dinoflagellate`, `Euglena`.
- **Specialized Tissue, Endocrine & Blood**: `Mammalian Neuron`, `Osteocyte`, `Skeletal Myocyte`, `Intestinal Enterocyte`, `Alveolar Pneumocyte`, `Cnidarian Cnidocyte`, `Erythrocyte`, `Platelet`, `Photoreceptor`, `Cardiomyocyte`, `Spermatozoon`, `Hepatocyte`, `Pancreatic Beta`, `Inner Ear Hair Cell`, `Adipocyte (White / Brown UCP1)`.
- **Microbial & Embryonic Cleavage**: `Bacterium`, `Cyanobacterium`, `Archaeon`, `Human Oocyte (cortical Ca2+ wave)`, `Reptile Ovum (blastodisc cleavage)`.

Full hotkey mappings (`Space`, `R`, `F`, `M`, `G`, `T`, `C`, `V`, `L`, `[` / `]`, `H` / `F1`, `Esc`) and CLI flags are documented in [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md).

---

## Documentation, Validation & Software Preprint

- **User Guide & Hotkeys**: [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)
- **Scientific & Numerical Methods**: [`docs/SCIENTIFIC_METHODS.md`](docs/SCIENTIFIC_METHODS.md)
- **Validation Report**: [`validation/README.md`](validation/README.md) (`73 passed; 0 failed` under `cargo test --offline --release`: `69` core simulation + `4` headless digest/SHA-256 tests; `0` production `.unwrap()` calls)
- **Software Preprint Archive**: [`Preprints/README.md`](Preprints/README.md) (`APP-PREPRINT-27`)
- **CRV Science Apps Hub**: [https://crvscience.com/apps](https://crvscience.com/apps)

---

## Citation

If you use Cellular Atlas (CytoHearth) in academic work, please cite the Zenodo Concept DOI (`10.5281/zenodo.24910403`):

```bibtex
@software{white_2026_cellular_atlas,
  author       = {White, Bryan P.},
  title        = {{Cellular Atlas (CytoHearth)}: Real-Time Safe-Rust 3D PBR Simulation of Thirty-Two Cellular Lineages, Stokes Cytosolic Fluid Dynamics, and Embryo Cleavage},
  month        = dec,
  year         = 2026,
  publisher    = {CRV Science Labs / Zenodo},
  version      = {1.7.0},
  doi          = {10.5281/zenodo.24910403},
  url          = {https://doi.org/10.5281/zenodo.24910403}
}
```

## License

Copyright (C) 2026 CRV Science Network ([https://crvscience.com](https://crvscience.com)). Licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [`LICENSE`](LICENSE).
