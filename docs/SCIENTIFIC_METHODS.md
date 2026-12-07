# Cellular Atlas (CytoHearth) — Scientific & Numerical Methods

## 1. Low-Reynolds-Number Incompressible Stokes Cytosol Solver (`src/fluid.rs`)

At micron cellular scales ($L \approx 2\text{–}350\,\mu\mathrm{m}$, cytosolic shear viscosity $\eta \approx 2.0\,\mathrm{cP} = 2 \times 10^{-3}\,\mathrm{Pa\cdot s}$, velocity $v \approx 0.1\text{–}20\,\mu\mathrm{m/s}$), intracellular advection operates in the viscous Stokes regime ($\mathrm{Re} = \rho v L / \eta \ll 1$, typically $\mathrm{Re} \sim 10^{-5}\text{–}10^{-4}$). Fluid evolution is solved on a 3D cubic Eulerian grid (`FLUID_GRID_N = 20`) masked dynamically by the analytical signed distance field (SDF) of each lineage envelope (`cell_envelope_sdf_only`) and interior vacuolar exclusions:

- **Body Forcing**: Combines kinesin/dynein motor Stokeslets, Myosin-XI cortical cyclosis vortices (plant parenchyma), polarized Myo2p actin-cable transport (budding yeast), contractile furrow squeeze during cytokinesis, and flagellar/ciliary slip boundaries.
- **Pressure-Projection & Viscous Diffusion**: Alternating Gauss–Seidel divergence-free pressure projection enforces $\nabla \cdot \mathbf{u} = 0$ inside active cytosolic voxels, tracking `rms_speed_um_s`, `peak_speed_um_s`, and instantaneous Reynolds number `reynolds_number`.

---

## 2. Cell Cycle & Morphogenesis Engine (`src/cell_cycle.rs`, `src/embryo.rs`)

Twelve ordered physiological phases span `Env`, `Movement`, quiescent `G0`, interphase (`G1`, `S`, `G2`), nuclear envelope breakdown & mitotic spindle alignment (`Prophase`, `Prometaphase`, `Metaphase`, `Anaphase`, `Telophase`), to actomyosin contractile-ring `Cytokinesis` and post-division `Final` equilibrium. Specialized tracks model **2n → 4×1n meiosis**, **endodyogeny** in *Toxoplasma gondii*, **mast/neutrophil/NK** specialization across the 15-node hematopoietic tree, and radial/meroblastic embryonic cleavage (`HumanOocyte`, `ReptileOvum`).

---

## 3. Steric Organelle Dynamics & Bioenergetics (`src/physics.rs`)

Mobile organelles (`mobile_organelles`) integrate overdamped Stokes drag + Brownian thermal fluctuations + pairwise soft-sphere steric repulsion + SDF membrane confinement. Bioenergetic state updates mitochondrial inner-membrane potential (`mean_mito_delta_psi_mv` $\approx -150\,\mathrm{mV}$ under normoxic ATP supply), lysosomal luminal acidification (`mean_lysosome_ph` $\approx 4.6\text{–}5.0$), ATP synthesis/consumption rates (`atp_production_mm_s`, `atp_consumption_mm_s`), and CDK1–Cyclin B / APC/C oscillator traces.

---

## 4. Physically Based `wgpu` Renderer & Shaders (`src/renderer.rs`, `src/gpu_renderer.rs`, `src/shaders/cell_pbr.wgsl`)

Surface capsules, spherical vesicles, helical chromatin fibrils, ER cisternae, Golgi fenestrated ribbons, ciliary tufts, and membrane cutaways are tessellated and shaded with Fresnel rim scattering, dual-lobe subsurface cytosolic transmittance, ambient occlusion approximation, and optional confocal fluorescence palette LUTs (`OrganelleKind::ALL`, 39 compartments).

---

## 5. Offline Cross-Lineage SHA-256 Digest (`src/digest.rs`)

To guarantee bit-reproducible cross-platform telemetry without external cryptographic dependencies, `src/digest.rs` implements NIST FIPS 180-4 SHA-256 directly in safe Rust and deterministically steps all 32 `CellType::ALL` lineages, writing machine-readable JSON and CSV reports.
