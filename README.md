# CytoHearth v1.6.0 — 7-Lineage 3D Eukaryotic & Apicomplexan Intracellular Workstation (Safe Rust)

**CytoHearth** (`cyto-hearth` v1.6.0) is a safe-Rust (`forbid(unsafe_code)` on desktop) high-resolution 3D `wgpu 24.0` PBR/subsurface intracellular simulator and undergraduate/graduate biology workstation modeling **seven iconic eukaryotic cell types — Apicomplexan Zoite (*Toxoplasma gondii* Tachyzoite), Ciliate Alveolate (*Paramecium caudatum*), Multipolar Mammalian Neuron (`G0` Spiking + Neurogenesis), Free-Living Lobose Protist (*Amoeba proteus*), Fungal Budding Yeast (*Saccharomyces cerevisiae*), Generic Mesophyll Plant Cell, and Mammalian Somatic Animal Cell** — with coupled low-Reynolds-number incompressible Stokes cytosolic fluid dynamics, `Ca2+`-triggered 14-fiber tubulin conoid extrusion, `TgMyoA` glideosome & `RON2–AMA1` moving-junction propulsion, four-membrane apicoplast & single lasso mitochondrion, internal twin daughter budding (**endodyogeny**), **39 unique biologically meaningful organelle colors**, **Organelle Study Cards**, **7 Guided Lab Protocols**, **14-question Self-Check Quiz**, and a togglable 10-stage cell/division cycle (`G0` through `Cytokinesis`).

## Quick Start

```bash
# Launch the interactive 3D eframe/egui 0.31 + wgpu 24.0 desktop workstation (defaults to Apicomplexan Tachyzoite)
cargo run --release

# Launch directly in Apicomplexan, Paramecium, Neuron, Amoeba proteus, Budding Yeast, Plant, or Animal mode
cargo run --release -- --cell-type apicomplexan --stage g1
cargo run --release -- --cell-type paramecium --stage g1
cargo run --release -- --cell-type neuron --stage g0
cargo run --release -- --cell-type amoeba --stage g1
cargo run --release -- --cell-type yeast --stage anaphase
cargo run --release -- --cell-type plant --stage cytokinesis
cargo run --release -- --cell-type animal --stage metaphase

# Run the full 7-Lineage biophysical, 3D scene & knowledge-base test suite
cargo test

# Benchmark 7-lineage physics throughput (PC High vs. Android Balanced) & offscreen wgpu GPU frame time
cargo run --release -- --benchmark
cargo run --release -- --gpu-benchmark

# Build & install the signed Android arm64-v8a Vulkan APK (requires Android SDK 36 & NDK r27)
powershell -ExecutionPolicy Bypass -File .\tools\build_android_apk.ps1 -Install
```

## Grounded Primary Literature Sources

1. **Apicomplexan Parasitic Alveolate — *Toxoplasma gondii* Tachyzoite**:
   - Crescent/bow-shaped tachyzoite (`~5–7 µm × 2 µm`, `~16 µm³`, haploid `1C` `~80 Mb` genome), `380 nm` spiral-tubulin **Conoid** (`14` comma-shaped 9-protofilament tubulin fibers, `2` preconoidal rings, `2` `~400 nm` intraconoidal MTs), **Apical Polar Ring (`APR`)** MTOC, and **22 counterclockwise helical subpellicular microtubules (`SPMTs`)** spanning two-thirds of the parasite body: [PMC2173456](https://pmc.ncbi.nlm.nih.gov/articles/PMC2173456/), [PMC99006](https://pmc.ncbi.nlm.nih.gov/articles/PMC99006/), [PMC10063558](https://pmc.ncbi.nlm.nih.gov/articles/PMC10063558/), [PMC10774369](https://pmc.ncbi.nlm.nih.gov/articles/PMC10774369/), & [PMC12663574](https://pmc.ncbi.nlm.nih.gov/articles/PMC12663574/).
   - Trimembranous **Inner Membrane Complex (`IMC`)** sutured alveoli (`alveolins`, `AC9/AC10`, lateral **micropore**, posterior `MORN1` **basal complex**), **`TgMyoA–MLC1–GAP40/45/50` glideosome** (`5.2 µm/s` myosin velocity, `1–10 µm/s` helical gliding, paralyzed by **Cytochalasin D**), and sequential secretion from **micronemes (`MIC2`, `AMA1`)**, **10–12 club-shaped rhoptries (`ROP`/`RON` Moving Junction)**, & **dense granules (`GRA1–8`)**: [PMC125985](https://pmc.ncbi.nlm.nih.gov/articles/PMC125985/), [PMC3954763](https://pmc.ncbi.nlm.nih.gov/articles/PMC3954763/), [PMC7228768](https://pmc.ncbi.nlm.nih.gov/articles/PMC7228768/), [PMC8667916](https://pmc.ncbi.nlm.nih.gov/articles/PMC8667916/), & [PMC7365478](https://pmc.ncbi.nlm.nih.gov/articles/PMC7365478/).
   - **Four-membrane Apicoplast** (`APP1/APP3` & `DrpA` partitioning), single peripheral lasso mitochondrion, single apical Golgi stack, `MORN1` **centrocone** closed mitosis, and internal twin daughter budding (**endodyogeny**, `Rab11A` maturation): [PMC13639030](https://pmc.ncbi.nlm.nih.gov/articles/PMC13639030/), [PMC1904476](https://pmc.ncbi.nlm.nih.gov/articles/PMC1904476/), [PMC8072463](https://pmc.ncbi.nlm.nih.gov/articles/PMC8072463/), [PMC12421850](https://pmc.ncbi.nlm.nih.gov/articles/PMC12421850/), [PMC12589591](https://pmc.ncbi.nlm.nih.gov/articles/PMC12589591/), & [PMC2622761](https://pmc.ncbi.nlm.nih.gov/articles/PMC2622761/).
2. **Ciliate Alveolate — *Paramecium caudatum***: [PMC8208649](https://pmc.ncbi.nlm.nih.gov/articles/PMC8208649/), [PMC8964087](https://pmc.ncbi.nlm.nih.gov/articles/PMC8964087/), [PMC3907369](https://pmc.ncbi.nlm.nih.gov/articles/PMC3907369/), [PMC2107619](https://pmc.ncbi.nlm.nih.gov/articles/PMC2107619/), [PMC11839807](https://pmc.ncbi.nlm.nih.gov/articles/PMC11839807/), & [PMC11334263](https://pmc.ncbi.nlm.nih.gov/articles/PMC11334263/).
3. **Neuron, *Amoeba proteus*, Yeast, Plant & Animal Cells**: [PMC5992072](https://pmc.ncbi.nlm.nih.gov/articles/PMC5992072/), [PMC1415296](https://pmc.ncbi.nlm.nih.gov/articles/PMC1415296/), [PMC2275677](https://pmc.ncbi.nlm.nih.gov/articles/PMC2275677/), [PMC2222239](https://pmc.ncbi.nlm.nih.gov/articles/PMC2222239/), [PMC151065](https://pmc.ncbi.nlm.nih.gov/articles/PMC151065/), & [BNID 105906](https://bionumbers.hms.harvard.edu/bionumber.aspx?s=n&v=2&id=105906).
