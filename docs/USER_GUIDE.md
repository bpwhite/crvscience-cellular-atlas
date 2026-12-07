# Cellular Atlas (CytoHearth v1.7.0) — User Guide

## Overview

**Cellular Atlas** (`cyto-hearth` v1.7.0) is a real-time 3D `wgpu 24.0` PBR/subsurface and `eframe`/`egui 0.31` cellular biology workstation spanning **32 distinct eukaryotic, microbial, tissue, and embryonic lineages**, **15 bifurcating hematopoietic immune differentiation subtypes**, **39 semantically colored organelle compartments**, coupled **low-Reynolds-number incompressible Stokes cytosolic fluid dynamics**, **Radial Atlas** navigation, **Cell Codex** turntable inspector, **Guided Tour**, **17 Guided Labs**, **Student Bot** automated evaluation, and offline SQLite WAL persistence.

On desktop platforms (`Windows`, `Linux`, `macOS`), every module compiles under `#![forbid(unsafe_code)]`; Android `arm64-v8a` builds preserve Google Play compatibility via `#![cfg_attr(target_os = "android", deny(unsafe_code))]`.

---

## Launching the Desktop Workstation & Hotkeys

```bash
# Launch interactive 3D desktop workstation (default: Animal Somatic G1)
cyto-hearth

# Launch specific lineage & cell-cycle stage
cyto-hearth --cell-type neuron --stage g0
cyto-hearth --cell-type immune --immune-subtype macrophage
cyto-hearth --cell-type apicomplexan --stage g1
cyto-hearth --cell-type human-egg --stage g0
```

### Desktop Keyboard Shortcuts

| Hotkey | Action |
| :--- | :--- |
| **`Space`** | Pause / Resume real-time cytosolic fluid & mitosis physics |
| **`R`** | Smoothly reset camera to overview framing |
| **`F`** | Snap camera to lineage-optimal focus preset |
| **`M` / `G`** | Switch active lineage to Movement / Quiescence (`G0`) stage |
| **`T`** | Fire lineage-specific interactive biophysical trigger (e.g. Cnidocyte harpoon, Acrosome reaction, Beta-cell glucose spike, Platelet clotting, Dinoflagellate flash, Cortical `Ca2+` fertilization wave) |
| **`C` / `V`** | Toggle Cell Cycle Cutaway / Cytosolic Velocity Vectors & Streamlines |
| **`L`** | Toggle Organelle Labels & Scale Bar telemetry |
| **`[` / `]`** | Step backward / forward across Cell Cycle stages (`G0` → `Cytokinesis`) |
| **`H` / `F1`** | Open Shortcuts, Equations & Guided Reference Modal |
| **`Esc`** | Close open modal or Radial Menu overlay |

---

## 32 Cellular Lineages (`CellType::ALL`)

1. **Core Eukaryotic Division & Protists**: `Animal Somatic (Mitosis)`, `Animal Meiosis`, `Immune Leukocyte (15-node Tree)`, `Plant Parenchyma`, `Fungal Budding Yeast (S. cerevisiae)`, `Amoeba proteus`, `Paramecium caudatum`, `Apicomplexan Tachyzoite (Toxoplasma gondii)`, `Plant Guard Cell`, `Marine Diatom`, `Dinoflagellate`, `Euglena`.
2. **Specialized Animal Tissue & Endocrine Cells**: `Mammalian Neuron`, `Osteocyte`, `Skeletal Myocyte`, `Intestinal Enterocyte`, `Alveolar Pneumocyte`, `Cnidarian Cnidocyte`, `Erythrocyte`, `Platelet`, `Photoreceptor`, `Cardiomyocyte`, `Spermatozoon`, `Hepatocyte`, `Pancreatic Beta Cell`, `Inner Ear Hair Cell`, `Adipocyte (White / Brown UCP1)`.
3. **Prokaryotes & Embryonic Cleavage Eggs**: `Bacterium (E. coli)`, `Cyanobacterium`, `Archaeon (Extremophile)`, `Human Oocyte` (fertilization `Ca2+` wave), `Reptile Ovum` (blastodisc cleavage).

---

## Headless Research & Verification CLI

```bash
# Run headless physics stepping for a specific lineage and export JSON state
cyto-hearth --cell-type cardiomyocyte --stage g0 --headless-steps 60 --export-json snapshot.json

# Run 32-lineage cross-validation digest with pure-Rust SHA-256 verification
cyto-hearth --digest-json validation/cellular_atlas_validation_summary.json
cyto-hearth --digest-csv validation/cellular_atlas_digest.csv

# Run physics throughput benchmark (Desktop High vs. Android Balanced across all 32 lineages)
cyto-hearth --benchmark

# Run offscreen GPU wgpu benchmark and capture hardware 3D PNG snapshot
cyto-hearth --gpu-benchmark --gpu-snapshot out.png

# Run automated Student Bot verification playthrough (honors, curious, or stress)
cyto-hearth --student-bot honors --bot-report-json bot_report.json
```

---

## Android APK Build

Build and optionally install the signed `arm64-v8a` Android Vulkan APK (requires Android SDK 36 & NDK r27):

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\build_android_apk.ps1 -Install
```
