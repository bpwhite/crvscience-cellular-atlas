//! Coupled 3D Intracellular World across Mammalian Animal, Mesophyll Plant, and Fungal Budding Yeast (*S. cerevisiae*) cells.

use crate::cell_cycle::{CellCycleController, CellCycleStage, CycleMorphology};
use crate::constants::{
    effective_motor_speed_um_s, q10_thermal_factor, stokes_drag_zeta,
    stokes_einstein_d_um2_per_s, stokes_einstein_rotational_dr, AMOEBA_FOUNTAIN_VMAX_UM_PER_S,
    APICOMPLEXAN_MYOA_GLIDE_UM_PER_S, AXONAL_DYNEIN_VMAX_UM_PER_S, AXONAL_KINESIN_VMAX_UM_PER_S,
    BASELINE_CELL_RADIUS_UM, BASELINE_NUCLEUS_RADIUS_UM, CHLOROPLAST_STROMA_PH, CYTOSOL_PH,
    DEFAULT_ATP_MM, DEFAULT_CROWDING_FRACTION, DEFAULT_CYTOSOL_VISCOSITY_CP, DEFAULT_TEMPERATURE_K,
    DEFAULT_TURGOR_PRESSURE_MPA, DYNEIN_TEAM_FORCE_PN, DYNEIN_VMAX_UM_PER_S,
    KINESIN1_STALL_FORCE_PN, KINESIN1_VMAX_UM_PER_S, LYSOSOME_LUMEN_PH, MITOCHONDRIA_MATRIX_PH,
    MOTOR_ATP_KM_MM, MYOSIN_XI_FORCE_PN, MYOSIN_XI_VMAX_UM_PER_S, PARAMECIUM_CYCLOSIS_VMAX_UM_PER_S,
    YEAST_MYO2_VMAX_UM_PER_S,
};
use crate::fluid::{StokesFluidGrid, FLUID_HALF_EXTENT_UM};
use crate::organelles::{
    active_nuclei_spheres, active_plant_vacuoles, amoeba_dynamic_lobes,
    amoeba_envelope_sdf_and_normal_lut, amoeba_envelope_sdf_only_lut, cell_envelope_sdf_and_normal,
    cell_envelope_sdf_and_normal_cached, cell_envelope_sdf_only, clamp_point_inside_cell_cached,
    interphase_mtoc_and_golgi, meiosis_tetrad_lobes, neuron_dendrite_trees,
    vacuole_sdf_and_normal, AmoebaRadiusLut,
    ChromosomePair, CutawayMode, MicrotubuleRole, MicrotubuleTrack, MobileOrganelle,
    MotorCargoVesicle, MotorPolarity, VisibilityConfig,
};
use crate::palette::{CellType, ImmuneCellSubtype, OrganelleKind};
use glam::{Quat, Vec3};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PerformanceProfile {
    DesktopHigh,
    AndroidBalanced,
    UltraFast,
}

impl PerformanceProfile {
    pub const ALL: [PerformanceProfile; 3] = [
        Self::DesktopHigh,
        Self::AndroidBalanced,
        Self::UltraFast,
    ];

    pub fn default_for_platform() -> Self {
        if cfg!(target_os = "android") {
            Self::AndroidBalanced
        } else {
            Self::DesktopHigh
        }
    }

    pub fn from_cli_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "desktop" | "pc" | "high" => Some(Self::DesktopHigh),
            "android" | "mobile" | "balanced" => Some(Self::AndroidBalanced),
            "fast" | "ultra" | "low" => Some(Self::UltraFast),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::DesktopHigh => "PC High (20^3 Stokes)",
            Self::AndroidBalanced => "Android Balanced (16^3, 1/2)",
            Self::UltraFast => "Ultra Fast (14^3, 1/3)",
        }
    }

    pub fn fluid_grid_n(self) -> usize {
        match self {
            Self::DesktopHigh => 20,
            Self::AndroidBalanced => 16,
            Self::UltraFast => 14,
        }
    }

    pub fn fluid_solve_interval(self) -> u64 {
        match self {
            Self::DesktopHigh => 1,
            Self::AndroidBalanced => 2,
            Self::UltraFast => 3,
        }
    }

    pub fn render_scale(self) -> f32 {
        match self {
            Self::DesktopHigh => 1.0,
            Self::AndroidBalanced => 0.85,
            Self::UltraFast => 0.70,
        }
    }

    pub fn streamline_steps(self) -> usize {
        match self {
            Self::DesktopHigh => 14,
            Self::AndroidBalanced => 10,
            Self::UltraFast => 8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiophysicalParams {
    pub cell_type: CellType,
    #[serde(default)]
    pub immune_subtype: ImmuneCellSubtype,
    pub temperature_k: f32,
    pub cytosol_viscosity_cp: f32,
    pub crowding_fraction: f32,
    pub atp_mm: f32,
    pub turgor_pressure_mpa: f32,
    #[serde(default)]
    pub cccp_uncoupler_active: bool,
    #[serde(default)]
    pub dynamic_atp_homeostasis: bool,
    pub time_scale: f32,
    pub paused: bool,
}

impl Default for BiophysicalParams {
    fn default() -> Self {
        Self {
            cell_type: CellType::AnimalSomatic,
            immune_subtype: ImmuneCellSubtype::default(),
            temperature_k: DEFAULT_TEMPERATURE_K,
            cytosol_viscosity_cp: DEFAULT_CYTOSOL_VISCOSITY_CP,
            crowding_fraction: DEFAULT_CROWDING_FRACTION,
            atp_mm: DEFAULT_ATP_MM,
            turgor_pressure_mpa: DEFAULT_TURGOR_PRESSURE_MPA,
            cccp_uncoupler_active: false,
            dynamic_atp_homeostasis: false,
            time_scale: 0.30,
            paused: false,
        }
    }
}

pub struct IntracellularWorld {
    pub sim_time_s: f64,
    pub step_count: u64,
    pub params: BiophysicalParams,
    pub cycle: CellCycleController,
    pub morphology: CycleMorphology,
    pub visibility: VisibilityConfig,
    pub fluid: StokesFluidGrid,
    pub perf_profile: PerformanceProfile,
    pub last_physics_ms: f32,
    pub mean_mito_delta_psi_mv: f32,
    pub mean_lysosome_ph: f32,
    pub mean_mito_matrix_ph: f32,
    pub atp_production_mm_s: f32,
    pub atp_consumption_mm_s: f32,
    pub cnidocyte_triggered: bool,
    pub cnidocyte_trigger_elapsed_s: f32,
    pub history_time_s: VecDeque<f32>,
    pub history_delta_psi_mv: VecDeque<f32>,
    pub history_lysosome_ph: VecDeque<f32>,
    pub history_cyclin_b: VecDeque<f32>,
    pub history_apc_c: VecDeque<f32>,
    pub microtubules: Vec<MicrotubuleTrack>,
    pub chromosomes: Vec<ChromosomePair>,
    pub mobile_organelles: Vec<MobileOrganelle>,
    pub motor_vesicles: Vec<MotorCargoVesicle>,
    pub streamline_seeds: Vec<Vec3>,
    non_ribo_indices: Vec<usize>,
    cached_amoeba_lut: Option<((i32, i32, i32), [(f32, f32, f32, f32); 6], AmoebaRadiusLut)>,
    steric_forces_scratch: Vec<Vec3>,
    last_mt_cache_key: Option<(CellType, i32, bool, i32, i32)>,
    seed: u64,
    rng: ChaCha8Rng,
}

impl Default for IntracellularWorld {
    fn default() -> Self {
        Self::new(42)
    }
}

impl IntracellularWorld {
    pub fn new(seed: u64) -> Self {
        Self::new_with_type(seed, CellType::AnimalSomatic)
    }

    pub fn new_with_type(seed: u64, cell_type: CellType) -> Self {
        let mut params = BiophysicalParams::default();
        params.cell_type = cell_type;
        let mut cycle = CellCycleController::default();
        if cell_type.is_post_mitotic_g0() {
            cycle.set_stage(CellCycleStage::G0Quiescence);
        }
        let mut morphology = cycle.evaluate_morphology(
            cell_type,
            BASELINE_CELL_RADIUS_UM,
            params.turgor_pressure_mpa,
        );
        morphology.apply_immune_subtype(params.immune_subtype);
        let perf_profile = PerformanceProfile::default_for_platform();
        let mut world = Self {
            sim_time_s: 0.0,
            step_count: 0,
            params,
            cycle,
            morphology,
            visibility: VisibilityConfig::default(),
            fluid: StokesFluidGrid::new(perf_profile.fluid_grid_n(), FLUID_HALF_EXTENT_UM),
            perf_profile,
            last_physics_ms: 0.0,
            mean_mito_delta_psi_mv: 165.0,
            mean_lysosome_ph: LYSOSOME_LUMEN_PH,
            mean_mito_matrix_ph: MITOCHONDRIA_MATRIX_PH,
            atp_production_mm_s: 0.42,
            atp_consumption_mm_s: 0.42,
            cnidocyte_triggered: false,
            cnidocyte_trigger_elapsed_s: 0.0,
            history_time_s: VecDeque::with_capacity(124),
            history_delta_psi_mv: VecDeque::with_capacity(124),
            history_lysosome_ph: VecDeque::with_capacity(124),
            history_cyclin_b: VecDeque::with_capacity(124),
            history_apc_c: VecDeque::with_capacity(124),
            microtubules: Vec::new(),
            chromosomes: Vec::new(),
            mobile_organelles: Vec::new(),
            motor_vesicles: Vec::new(),
            streamline_seeds: Vec::new(),
            non_ribo_indices: Vec::with_capacity(96),
            cached_amoeba_lut: None,
            steric_forces_scratch: Vec::new(),
            last_mt_cache_key: None,
            seed,
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15),
        };
        world.rebuild_populations();
        world.step_physics(0.05);
        world
    }

    pub fn amoeba_lut(&self) -> Option<&AmoebaRadiusLut> {
        if self.morphology.cell_type == CellType::ProtistAmoebaProteus
            && !self.morphology.abscission_complete
        {
            self.cached_amoeba_lut.as_ref().map(|(_, _, lut)| lut)
        } else {
            None
        }
    }

    pub fn motility_summary(&self) -> (&'static str, f32) {
        let ct = self.params.cell_type;
        let q10 = q10_thermal_factor(self.params.temperature_k);
        let atp_f = self.params.atp_mm / (0.25 + self.params.atp_mm.max(0.0));
        let visc_f = (2.0 / self.params.cytosol_viscosity_cp.max(0.5)).clamp(0.25, 1.8);
        let blocked = self.cycle.furrow_inhibitor_active;
        match ct {
            CellType::ApicomplexanTachyzoite => {
                if blocked {
                    ("CytoD Paralyzed Glideosome", 0.0)
                } else {
                    ("Helical TgMyoA Gliding", 5.2 * atp_f * q10)
                }
            }
            CellType::CiliateParamecium => {
                if blocked {
                    ("NiCl2 Ciliary Arrest", 0.0)
                } else if self.params.turgor_pressure_mpa > 0.78 {
                    ("Ca2+ Ciliary Avoiding Reversal", 680.0 * atp_f * q10 * visc_f)
                } else {
                    ("Metachronal Ciliary Swimming", 980.0 * atp_f * q10 * visc_f)
                }
            }
            CellType::ProtistAmoebaProteus => {
                if blocked {
                    ("Blebbistatin Uroid Block", 0.0)
                } else {
                    ("Lobopodial Fountain Crawling", 4.5 * atp_f * q10 * visc_f)
                }
            }
            CellType::AnimalSomatic => {
                if blocked {
                    ("Blebbistatin Cortical Arrest", 0.0)
                } else {
                    (
                        "Lamellipodial ECM Crawling",
                        0.85 * atp_f * q10 * (0.5 + 0.5 * self.params.turgor_pressure_mpa),
                    )
                }
            }
            CellType::AnimalMeiosis => {
                if blocked {
                    ("Dynein / Myosin Paralysis", 0.0)
                } else {
                    ("9+2 Flagellar Gamete Swimming", 65.0 * atp_f * q10 * visc_f)
                }
            }
            CellType::ImmuneLeukocyte => {
                if blocked {
                    ("Latrunculin / Blebbistatin Arrest", 0.0)
                } else {
                    let (lbl, base_v) = match self.params.immune_subtype {
                        ImmuneCellSubtype::Neutrophil => ("Amoeboid Diapedesis & Chemotaxis", 18.0),
                        ImmuneCellSubtype::GranulocyteProgenitor => {
                            ("Myeloblast Marrow Crawling", 4.5)
                        }
                        ImmuneCellSubtype::CytotoxicTCell | ImmuneCellSubtype::NkCell => {
                            ("Lymph-Node Amoeboid Scanning", 11.5)
                        }
                        ImmuneCellSubtype::ProTCellNkProgenitor => {
                            ("Thymic Cortex Migration", 5.8)
                        }
                        ImmuneCellSubtype::DendriticCell => ("Veiled Chemotactic Migration", 6.2),
                        ImmuneCellSubtype::Macrophage => ("Ruffled Tissue Patrolling", 3.5),
                        ImmuneCellSubtype::MonocyteProgenitor => {
                            ("Vascular Rolling & Extravasation", 4.8)
                        }
                        ImmuneCellSubtype::MastCell => ("Tissue-Resident Perivascular Homing", 0.6),
                        ImmuneCellSubtype::PlasmaCell => ("Bone-Marrow Niche Homing", 0.4),
                        ImmuneCellSubtype::ProBCellProgenitor | ImmuneCellSubtype::MemoryBCell => {
                            ("Follicular B-Zone Scanning", 4.2)
                        }
                        ImmuneCellSubtype::HscStemProgenitor
                        | ImmuneCellSubtype::CommonMyeloidProgenitor
                        | ImmuneCellSubtype::CommonLymphoidProgenitor => {
                            ("SDF-1/CXCL12 Niche Homing", 1.8)
                        }
                    };
                    (
                        lbl,
                        base_v * atp_f * q10 * (0.65 + 0.55 * self.params.turgor_pressure_mpa),
                    )
                }
            }
            CellType::MammalianNeuron => (
                "Growth-Cone Filopodial Probing (Anchored Soma)",
                if blocked { 0.0 } else { 0.42 * atp_f * q10 },
            ),
            CellType::FungalBuddingYeast => (
                "Non-Motile Brownian Suspension",
                0.08 * q10 * visc_f,
            ),
            CellType::PlantParenchyma => ("Sessile Cell-Wall Tissue (Cyclosis Only)", 0.0),
            CellType::Osteocyte => (
                if blocked {
                    "Gd3+/Piezo1 Mechano-Block"
                } else {
                    "Lacunar Fluid Shear & Dendritic Sway"
                },
                if blocked {
                    0.0
                } else {
                    0.32 * atp_f * q10 * (0.4 + 0.8 * self.params.turgor_pressure_mpa)
                },
            ),
            CellType::SkeletalMyocyte => (
                if blocked {
                    "Blebbistatin Cross-Bridge Arrest"
                } else {
                    "Sarcomeric Z-Disc Twitch Contraction"
                },
                if blocked {
                    0.0
                } else {
                    14.5 * atp_f * q10 * (0.45 + 0.75 * self.params.turgor_pressure_mpa)
                },
            ),
            CellType::IntestinalEnterocyte => (
                if blocked {
                    "Cytochalasin Terminal-Web Block"
                } else {
                    "Brush-Border Wave & Chylomicron Flux"
                },
                if blocked {
                    0.0
                } else {
                    0.95 * atp_f * q10 * (0.45 + 0.70 * self.params.turgor_pressure_mpa)
                },
            ),
            CellType::AlveolarPneumocyte => (
                if blocked {
                    "Latrunculin Surfactant Arrest"
                } else {
                    "Inspiratory Stretch & Gas Diffusion"
                },
                if blocked {
                    0.0
                } else {
                    1.60 * atp_f * q10 * (0.40 + 0.80 * self.params.turgor_pressure_mpa)
                },
            ),
            CellType::CnidarianCnidocyte => (
                if blocked {
                    "Gd3+/Mg2+ Trigger Block"
                } else {
                    "150-Bar Harpoon Eversion"
                },
                if blocked {
                    0.0
                } else {
                    18.5 * atp_f * q10 * (0.35 + 0.90 * self.morphology.cnidocyte_discharge.max(self.params.turgor_pressure_mpa))
                },
            ),
            CellType::Erythrocyte => (
                if blocked {
                    "Diamide-Stiffened Spectrin Cortex"
                } else {
                    "Passive Capillary Parachute Flow"
                },
                if blocked {
                    0.0
                } else {
                    1.20 * q10 * visc_f * (0.45 + 0.70 * self.params.turgor_pressure_mpa)
                },
            ),
            CellType::Photoreceptor => (
                "Photon-Gated Disc Turnover & Synaptic Tonic Drive",
                if blocked { 0.0 } else { 0.35 * atp_f * q10 },
            ),
            CellType::Cardiomyocyte => (
                "Systolic Pacemaker Ca2+ Twitch Contraction",
                if blocked { 0.0 } else { 11.2 * atp_f * q10 * (0.4 + 0.8 * self.params.turgor_pressure_mpa) },
            ),
            CellType::Spermatozoon => (
                "9+2 Axonemal Planar Propulsion & Acrosome",
                if blocked { 0.0 } else { 64.0 * atp_f * q10 * (0.4 + 0.8 * self.params.turgor_pressure_mpa) },
            ),
            CellType::Hepatocyte => (
                "CYP450 Detox & Bile Canalicular Flux (Anchored)",
                if blocked { 0.0 } else { 0.25 * atp_f * q10 },
            ),
            CellType::PancreaticBeta => (
                "Glucose-Gated Zinc-Insulin Exocytosis (Anchored)",
                if blocked { 0.0 } else { 0.45 * atp_f * q10 },
            ),
            CellType::InnerEarHairCell => (
                "Acoustic Stereocilia Tip-Link Shear (Anchored)",
                if blocked { 0.0 } else { 2.4 * atp_f * q10 * (0.3 + 0.9 * self.params.turgor_pressure_mpa) },
            ),
            CellType::Adipocyte => (
                if self.params.turgor_pressure_mpa >= 0.5 {
                    "Brown UCP1 Thermogenic Lipid Breakdown"
                } else {
                    "White Unilocular Lipid Storage (Anchored)"
                },
                0.08 * q10,
            ),
            CellType::Platelet => (
                if self.params.turgor_pressure_mpa > 0.62 || self.cnidocyte_triggered {
                    "Activated Clot Filopodia & Fibrin Spreading"
                } else {
                    "Passive Shear-Flow Thrombocyte Roll"
                },
                1.4 * q10 * visc_f,
            ),
            CellType::Bacterium => (
                "Rotary Proton Flagellar Motor (~25 um/s Run/Tumble)",
                if blocked { 0.0 } else { 25.0 * atp_f * q10 * (0.4 + 0.8 * self.params.turgor_pressure_mpa) },
            ),
            CellType::Cyanobacterium => (
                "Gas-Vesicle Buoyancy Adjustment",
                0.45 * q10 * visc_f,
            ),
            CellType::Archaeon => (
                "ATP Rotary Archaellum & Proton Pump",
                if blocked { 0.0 } else { 14.0 * atp_f * q10 },
            ),
            CellType::PlantGuardCell => (
                "Turgor-Regulated Stomatal Pore Opening (Anchored)",
                0.0,
            ),
            CellType::MarineDiatom => (
                "Photic Upwelling Drift & Raphe Gliding",
                1.1 * q10 * visc_f,
            ),
            CellType::Dinoflagellate => (
                "Helical Cingulum Spin & Bioluminescent Scintillons",
                if blocked { 0.0 } else { 32.0 * atp_f * q10 },
            ),
            CellType::Euglena => (
                "Phototactic Anterior Flagellar Swimming (~42 um/s)",
                if blocked { 0.0 } else { 42.0 * atp_f * q10 * (0.4 + 0.8 * self.params.turgor_pressure_mpa) },
            ),
            CellType::HumanOocyte => (
                if self.cnidocyte_triggered {
                    "Cortical Ca2+ Granule Reaction & Zona Hardening"
                } else {
                    "Oviductal Ciliary Flow Transport & Cortical Priming"
                },
                0.85 * q10 * visc_f,
            ),
            CellType::ReptileOvum => (
                if self.cnidocyte_triggered {
                    "Blastodisc Fertilization Wave & Chalaza Stabilization"
                } else {
                    "Slow Oviductal Albumen Wrapping Rotation"
                },
                0.30 * q10 * visc_f,
            ),
        }
    }

    pub fn trigger_lineage_action(&mut self) {
        match self.params.cell_type {
            CellType::CnidarianCnidocyte => self.trigger_cnidocyte_discharge(),
            CellType::Spermatozoon
            | CellType::PancreaticBeta
            | CellType::Platelet
            | CellType::Dinoflagellate
            | CellType::HumanOocyte
            | CellType::ReptileOvum => {
                self.cnidocyte_triggered = true;
                self.cnidocyte_trigger_elapsed_s = 0.0;
                self.morphology.cnidocyte_trigger_bend = 1.0;
                self.morphology.cnidocyte_discharge = 0.05;
            }
            CellType::Adipocyte => {
                self.params.turgor_pressure_mpa = if self.params.turgor_pressure_mpa < 0.5 {
                    0.85
                } else {
                    0.22
                };
                self.morphology = self.cycle.evaluate_morphology(
                    self.params.cell_type,
                    BASELINE_CELL_RADIUS_UM,
                    self.params.turgor_pressure_mpa,
                );
                self.rebuild_populations();
            }
            _ => {}
        }
    }

    pub fn trigger_cnidocyte_discharge(&mut self) {
        self.cnidocyte_triggered = true;
        self.cnidocyte_trigger_elapsed_s = 0.0;
        self.sync_cnidocyte_trigger_morphology();
    }

    pub fn reset_cnidocyte_capsule(&mut self) {
        self.cnidocyte_triggered = false;
        self.cnidocyte_trigger_elapsed_s = 0.0;
        self.sync_cnidocyte_trigger_morphology();
    }

    pub fn sync_cnidocyte_trigger_morphology(&mut self) {
        let has_pulse_trigger = matches!(
            self.params.cell_type,
            CellType::CnidarianCnidocyte
                | CellType::Spermatozoon
                | CellType::PancreaticBeta
                | CellType::Platelet
                | CellType::Dinoflagellate
                | CellType::HumanOocyte
                | CellType::ReptileOvum
        );
        if !has_pulse_trigger || self.cycle.furrow_inhibitor_active {
            self.morphology.cnidocyte_trigger_bend = 0.0;
            self.morphology.cnidocyte_discharge = 0.0;
            return;
        }
        let smooth = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        if self.cnidocyte_triggered {
            let te = self.cnidocyte_trigger_elapsed_s;
            if self.params.cell_type == CellType::Dinoflagellate {
                if te >= 2.45 {
                    self.cnidocyte_triggered = false;
                    self.cnidocyte_trigger_elapsed_s = 0.0;
                    self.morphology.cnidocyte_trigger_bend = 0.0;
                    self.morphology.cnidocyte_discharge = 0.0;
                } else if te < 0.25 {
                    let up = smooth(0.0, 0.25, te).max(0.08);
                    self.morphology.cnidocyte_trigger_bend = up;
                    self.morphology.cnidocyte_discharge = up;
                } else if te < 1.60 {
                    self.morphology.cnidocyte_trigger_bend = 1.0;
                    self.morphology.cnidocyte_discharge = 1.0;
                } else {
                    let down = 1.0 - smooth(1.60, 2.45, te);
                    self.morphology.cnidocyte_trigger_bend = down;
                    self.morphology.cnidocyte_discharge = down;
                }
            } else {
                let bend = smooth(0.0, 0.30, te);
                let u = ((te - 0.30) / 0.75).clamp(0.0, 1.0);
                let discharge = 1.0 - (1.0 - u).powi(3);
                self.morphology.cnidocyte_trigger_bend = bend;
                self.morphology.cnidocyte_discharge = discharge.max(0.05);
            }
        } else if self.params.cell_type == CellType::CnidarianCnidocyte && self.morphology.motility_active {
            let c = (self.sim_time_s as f32 * 0.95).rem_euclid(4.2);
            let (bend, dis) = if c < 0.7 {
                (0.0, 0.0)
            } else if c < 1.15 {
                (smooth(0.7, 1.15, c), 0.0)
            } else if c < 1.85 {
                let u = ((c - 1.15) / 0.70).clamp(0.0, 1.0);
                (1.0, 1.0 - (1.0 - u).powi(3))
            } else if c < 3.15 {
                (1.0, 1.0)
            } else {
                let k = 1.0 - smooth(3.15, 4.2, c);
                (k, k)
            };
            self.morphology.cnidocyte_trigger_bend = bend;
            self.morphology.cnidocyte_discharge = dis;
        } else if matches!(
            self.params.cell_type,
            CellType::HumanOocyte | CellType::ReptileOvum
        ) {
            self.morphology.cnidocyte_trigger_bend = 0.0;
            self.morphology.cnidocyte_discharge = 0.0;
        } else {
            let s = self.params.turgor_pressure_mpa;
            let dis_thresh = if self.params.cell_type == CellType::Platelet {
                0.62
            } else {
                0.72
            };
            self.morphology.cnidocyte_trigger_bend = ((s - 0.55) / 0.20).clamp(0.0, 1.0);
            self.morphology.cnidocyte_discharge = ((s - dis_thresh) / 0.24).clamp(0.0, 1.0);
        }
    }

    pub fn movement_camera_sway(&self) -> (Vec3, f32, f32) {
        if !self.morphology.motility_active
            || self.cycle.furrow_inhibitor_active
            || self.params.cell_type == CellType::PlantParenchyma
        {
            return (Vec3::ZERO, 0.0, 0.0);
        }
        let t = self.morphology.motility_time_s;
        match self.params.cell_type {
            CellType::CiliateParamecium => {
                let rev = if self.params.turgor_pressure_mpa > 0.78 { -1.0 } else { 1.0 };
                (
                    Vec3::new(0.28 * (t * 2.4 * rev).sin(), 0.22 * (t * 3.1).cos(), 0.24 * (t * 3.1).sin()),
                    0.045 * (t * 1.4).sin(),
                    0.03 * (t * 1.9).cos(),
                )
            }
            CellType::ApicomplexanTachyzoite => (
                Vec3::new(0.22 * (t * 2.6).sin(), 0.25 * (t * 2.6).cos(), 0.20 * (t * 2.6).sin()),
                0.05 * (t * 1.6).sin(),
                0.025 * (t * 1.6).cos(),
            ),
            CellType::AnimalMeiosis => (
                Vec3::new(0.18 * (t * 3.2).sin(), 0.16 * (t * 4.5).cos(), 0.14 * (t * 4.5).sin()),
                0.035 * (t * 2.2).sin(),
                0.02 * (t * 1.8).cos(),
            ),
            CellType::AnimalSomatic | CellType::ProtistAmoebaProteus => (
                Vec3::new(0.22 * (t * 0.9).sin(), 0.05 * (t * 1.4).cos(), 0.12 * (t * 0.8).cos()),
                0.025 * (t * 0.6).sin(),
                0.015 * (t * 0.7).cos(),
            ),
            CellType::ImmuneLeukocyte => {
                let speed_f = if matches!(
                    self.params.immune_subtype,
                    ImmuneCellSubtype::Neutrophil
                        | ImmuneCellSubtype::CytotoxicTCell
                        | ImmuneCellSubtype::NkCell
                ) {
                    1.5
                } else {
                    1.0
                };
                (
                    Vec3::new(
                        0.22 * speed_f * (t * 1.4).sin(),
                        0.08 * speed_f * (t * 1.9).cos(),
                        0.14 * speed_f * (t * 1.1).sin(),
                    ),
                    0.028 * speed_f * (t * 0.9).sin(),
                    0.015 * (t * 0.8).cos(),
                )
            }
            CellType::MammalianNeuron => (
                Vec3::new(0.12 * (t * 0.8).sin(), 0.08 * (t * 1.1).cos(), 0.08 * (t * 0.9).sin()),
                0.018 * (t * 0.5).sin(),
                0.01 * (t * 0.6).cos(),
            ),
            CellType::FungalBuddingYeast => (
                Vec3::new(0.08 * (t * 1.5).sin(), 0.08 * (t * 1.9).cos(), 0.08 * (t * 1.3).sin()),
                0.012 * (t * 0.8).sin(),
                0.01 * (t * 0.7).cos(),
            ),
            CellType::Osteocyte => (
                Vec3::new(0.06 * (t * 1.6).sin(), 0.04 * (t * 2.0).cos(), 0.06 * (t * 1.6).cos()),
                0.009 * (t * 0.9).sin(),
                0.006 * (t * 0.9).cos(),
            ),
            CellType::SkeletalMyocyte => (
                Vec3::new(0.18 * (t * 3.8).sin(), 0.05 * (t * 7.6).cos(), 0.04 * (t * 3.8).sin()),
                0.014 * (t * 1.9).sin(),
                0.008 * (t * 3.8).cos(),
            ),
            CellType::IntestinalEnterocyte => (
                Vec3::new(0.08 * (t * 1.8).sin(), 0.05 * (t * 2.4).cos(), 0.05 * (t * 1.8).cos()),
                0.010 * (t * 1.1).sin(),
                0.008 * (t * 1.0).cos(),
            ),
            CellType::AlveolarPneumocyte => (
                Vec3::new(0.05 * (t * 1.5).sin(), 0.16 * (t * 1.5).sin(), 0.04 * (t * 1.5).cos()),
                0.014 * (t * 0.75).sin(),
                0.008 * (t * 0.75).cos(),
            ),
            CellType::CnidarianCnidocyte => {
                let recoil = 1.0 - self.morphology.cnidocyte_discharge;
                let burst = (self.morphology.cnidocyte_discharge * recoil).max(0.0) * 4.0;
                (
                    Vec3::new(0.08 * (t * 1.4).sin(), -0.32 * burst + 0.06 * (t * 2.0).cos(), 0.06 * (t * 1.6).sin()),
                    0.016 * (t * 1.2).sin(),
                    0.024 * burst,
                )
            }
            CellType::Erythrocyte => (
                Vec3::new(0.14 * (t * 2.1).sin(), 0.06 * (t * 3.0).cos(), 0.08 * (t * 1.8).cos()),
                0.014 * (t * 1.3).sin(),
                0.008 * (t * 1.4).cos(),
            ),
            CellType::PlantParenchyma
            | CellType::PlantGuardCell
            | CellType::Hepatocyte
            | CellType::Adipocyte
            | CellType::Photoreceptor
            | CellType::PancreaticBeta
            | CellType::InnerEarHairCell
            | CellType::HumanOocyte
            | CellType::ReptileOvum => (Vec3::ZERO, 0.0, 0.0),
            CellType::Cardiomyocyte => (
                Vec3::new(0.14 * (t * 4.2).sin(), 0.04 * (t * 8.4).cos(), 0.03 * (t * 4.2).sin()),
                0.012 * (t * 4.2).sin(),
                0.006 * (t * 4.2).cos(),
            ),
            CellType::Spermatozoon | CellType::Euglena | CellType::Bacterium | CellType::Dinoflagellate | CellType::Archaeon => (
                Vec3::new(0.24 * (t * 3.8).sin(), 0.14 * (t * 4.8).cos(), 0.16 * (t * 3.8).cos()),
                0.035 * (t * 2.4).sin(),
                0.025 * (t * 2.4).cos(),
            ),
            CellType::Platelet | CellType::Cyanobacterium | CellType::MarineDiatom => (
                Vec3::new(0.10 * (t * 1.6).sin(), 0.05 * (t * 2.1).cos(), 0.06 * (t * 1.4).cos()),
                0.010 * (t * 1.1).sin(),
                0.006 * (t * 1.0).cos(),
            ),
        }
    }

    pub fn set_performance_profile(&mut self, profile: PerformanceProfile) {
        self.perf_profile = profile;
        self.fluid.resize(profile.fluid_grid_n());
    }

    pub fn set_cell_type(&mut self, cell_type: CellType) {
        if self.params.cell_type == cell_type {
            return;
        }
        self.params.cell_type = cell_type;
        self.params.cccp_uncoupler_active = false;
        self.cnidocyte_triggered = false;
        self.cnidocyte_trigger_elapsed_s = 0.0;
        self.history_time_s.clear();
        self.history_delta_psi_mv.clear();
        self.history_lysosome_ph.clear();
        self.history_cyclin_b.clear();
        self.history_apc_c.clear();
        if self.cycle.environment_mode {
            self.cycle.set_stage(CellCycleStage::Environment);
        } else if self.cycle.movement_mode && !cell_type.is_always_stationary() {
            self.cycle.set_stage(CellCycleStage::Movement);
        } else if cell_type.is_post_mitotic_g0() {
            self.cycle.set_stage(CellCycleStage::G0Quiescence);
        } else if self.cycle.quiescent_g0 {
            self.cycle.set_stage(CellCycleStage::G1Growth);
        }
        self.morphology = self.cycle.evaluate_morphology(
            cell_type,
            BASELINE_CELL_RADIUS_UM,
            self.params.turgor_pressure_mpa,
        );
        self.morphology.apply_immune_subtype(self.params.immune_subtype);
        self.fluid.vel.fill(Vec3::ZERO);
        self.last_mt_cache_key = None;
        self.cached_amoeba_lut = None;
        self.rebuild_populations();
    }

    pub fn set_immune_subtype(&mut self, subtype: ImmuneCellSubtype) {
        if self.params.immune_subtype == subtype && self.morphology.immune_subtype == subtype {
            return;
        }
        self.params.immune_subtype = subtype;
        self.morphology = self.cycle.evaluate_morphology(
            self.params.cell_type,
            BASELINE_CELL_RADIUS_UM,
            self.params.turgor_pressure_mpa,
        );
        self.morphology.apply_immune_subtype(subtype);
        self.fluid.vel.fill(Vec3::ZERO);
        self.last_mt_cache_key = None;
        self.rebuild_populations();
    }

    fn rebuild_populations(&mut self) {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        if self.morphology.cell_type == CellType::ProtistAmoebaProteus
            && !self.morphology.abscission_complete
        {
            let lobes = amoeba_dynamic_lobes(&self.morphology);
            let lut = AmoebaRadiusLut::build(&self.morphology, &lobes);
            let lut_key = (
                (self.morphology.amoeba_motility_time_s * 60.0) as i32,
                (self.morphology.amoeba_division_sphere * 200.0) as i32,
                (self.morphology.furrow_pinch * 200.0) as i32,
            );
            self.cached_amoeba_lut = Some((lut_key, lobes, lut));
        } else {
            self.cached_amoeba_lut = None;
        }
        self.populate_chromosomes(&mut rng);
        self.rebuild_microtubule_network();
        self.populate_mobile_organelles(&mut rng);
        self.refresh_non_ribo_indices();
        self.populate_motor_vesicles(&mut rng);
        self.clamp_populations_inside_envelope();
        self.populate_streamline_seeds();
    }

    fn populate_chromosomes(&mut self, rng: &mut ChaCha8Rng) {
        self.chromosomes.clear();
        // Haploid S. cerevisiae has exactly 16 chromosomes!
        let count = match self.params.cell_type {
            CellType::FungalBuddingYeast => 16u32,
            CellType::PlantParenchyma => 16u32,
            CellType::AnimalSomatic
            | CellType::ImmuneLeukocyte
            | CellType::Osteocyte
            | CellType::SkeletalMyocyte
            | CellType::IntestinalEnterocyte
            | CellType::AlveolarPneumocyte
            | CellType::CnidarianCnidocyte
            | CellType::Photoreceptor
            | CellType::Cardiomyocyte
            | CellType::Hepatocyte
            | CellType::PancreaticBeta
            | CellType::InnerEarHairCell
            | CellType::Adipocyte
            | CellType::Dinoflagellate
            | CellType::Euglena
            | CellType::HumanOocyte
            | CellType::ReptileOvum => 23u32,
            CellType::PlantGuardCell | CellType::MarineDiatom => 16u32,
            CellType::AnimalMeiosis | CellType::Spermatozoon => 12u32,
            CellType::ProtistAmoebaProteus => 24u32,
            CellType::MammalianNeuron => 23u32,
            CellType::CiliateParamecium => 24u32,
            CellType::ApicomplexanTachyzoite => 14u32,
            CellType::Erythrocyte
            | CellType::Platelet
            | CellType::Bacterium
            | CellType::Cyanobacterium
            | CellType::Archaeon => 0u32,
        };
        let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        for idx in 0..count {
            let frac = (idx as f32 + 0.5) / count as f32;
            let r_disk = frac.sqrt() * 0.80;
            let theta = idx as f32 * golden;
            self.chromosomes.push(ChromosomePair {
                index: idx,
                plate_yz_unit: [r_disk * theta.cos(), r_disk * theta.sin()],
                interphase_offset_unit: [
                    rng.gen_range(-0.62..0.62),
                    rng.gen_range(-0.62..0.62),
                    rng.gen_range(-0.62..0.62),
                ],
                left_chromatid_pos_um: Vec3::ZERO,
                right_chromatid_pos_um: Vec3::ZERO,
                condensation: 0.1,
                replicated: false,
                separated: false,
            });
        }
        self.update_chromosomes();
    }

    fn update_chromosomes(&mut self) {
        let m = &self.morphology;
        let nucs = active_nuclei_spheres(m, BASELINE_NUCLEUS_RADIUS_UM);
        let primary_nuc = nucs
            .first()
            .copied()
            .unwrap_or((Vec3::new(-0.6, 0.0, 0.0), BASELINE_NUCLEUS_RADIUS_UM));

        if m.cell_type == CellType::FungalBuddingYeast {
            // Closed intranuclear chromosome segregation across the mother-bud neck
            for chr in &mut self.chromosomes {
                chr.condensation = m.chromatin_condensation;
                chr.replicated = m.dna_c_value > 2.8;
                chr.separated = m.chromatid_poleward_offset_um > 0.15 || m.twin_daughter_nuclei;
                let yz = Vec3::new(
                    0.0,
                    chr.plate_yz_unit[0] * (primary_nuc.1 * 0.55),
                    chr.plate_yz_unit[1] * (primary_nuc.1 * 0.55),
                );
                if nucs.len() == 2 {
                    chr.left_chromatid_pos_um = nucs[0].0 + yz * 0.65;
                    chr.right_chromatid_pos_um = nucs[1].0 + yz * 0.65;
                } else {
                    let pos = primary_nuc.0
                        + Vec3::from_array(chr.interphase_offset_unit) * (primary_nuc.1 * 0.55);
                    chr.left_chromatid_pos_um = pos - Vec3::X * 0.14;
                    chr.right_chromatid_pos_um = pos + Vec3::X * 0.14;
                }
            }
            return;
        }

        if m.cell_type == CellType::AnimalMeiosis {
            let (lobes, _) = meiosis_tetrad_lobes(m);
            let cx = lobes[2].x;
            for (idx, chr) in self.chromosomes.iter_mut().enumerate() {
                chr.condensation = m.chromatin_condensation;
                chr.replicated = m.dna_c_value > 1.5;
                chr.separated = m.chromatid_poleward_offset_um > 0.15 || m.meiosis_tetrad_split >= 0.35;

                if m.meiosis_tetrad_split >= 0.35 && nucs.len() == 4 {
                    let nl = nucs[idx % 2];
                    let nr = nucs[2 + (idx % 2)];
                    let off_l = Vec3::from_array(chr.interphase_offset_unit) * (nl.1 * 0.48);
                    let off_r = Vec3::from_array(chr.interphase_offset_unit) * (nr.1 * 0.48);
                    chr.left_chromatid_pos_um = nl.0 + off_l;
                    chr.right_chromatid_pos_um = nr.0 + off_r;
                    continue;
                }

                if m.meiosis_ii_progress >= 0.05 {
                    let yz = Vec3::new(
                        chr.plate_yz_unit[0] * 1.65,
                        0.0,
                        chr.plate_yz_unit[1] * 1.65,
                    );
                    let dy_split = (m.meiosis_ii_progress * 1.15).clamp(0.0, 1.35);
                    chr.left_chromatid_pos_um = Vec3::new(-cx + yz.x, dy_split, yz.z);
                    chr.right_chromatid_pos_um = Vec3::new(cx + yz.x, -dy_split, yz.z);
                    chr.separated = true;
                    continue;
                }

                let interphase_pos = primary_nuc.0
                    + Vec3::from_array(chr.interphase_offset_unit) * (primary_nuc.1 * 0.65);
                let plate_yz = Vec3::new(
                    0.0,
                    chr.plate_yz_unit[0] * (m.radius_yz_um * 0.45),
                    chr.plate_yz_unit[1] * (m.radius_yz_um * 0.45),
                );
                let mitotic_weight = m.spindle_intensity.clamp(0.0, 1.0);
                let base_center = interphase_pos.lerp(plate_yz, mitotic_weight);
                if chr.separated {
                    let yz = Vec3::new(0.0, plate_yz.y * 0.72, plate_yz.z * 0.72);
                    chr.left_chromatid_pos_um = Vec3::new(-m.chromatid_poleward_offset_um, yz.y, yz.z);
                    chr.right_chromatid_pos_um = Vec3::new(m.chromatid_poleward_offset_um, yz.y, yz.z);
                } else {
                    let hom_gap = if chr.replicated { 0.48 } else { 0.16 };
                    chr.left_chromatid_pos_um = base_center - Vec3::X * hom_gap;
                    chr.right_chromatid_pos_um = base_center + Vec3::X * hom_gap;
                }
            }
            return;
        }

        for chr in &mut self.chromosomes {
            chr.condensation = m.chromatin_condensation;
            chr.replicated = if m.cell_type == CellType::ApicomplexanTachyzoite {
                m.dna_c_value > 1.4
            } else {
                m.dna_c_value > 2.8
            };
            chr.separated = m.chromatid_poleward_offset_um > 0.15;

            if m.twin_daughter_nuclei && nucs.len() == 2 {
                let y_scale = if m.cell_type == CellType::ProtistAmoebaProteus
                    && m.amoeba_division_sphere < 0.5
                {
                    0.26
                } else {
                    0.50
                };
                let off_l = Vec3::from_array(chr.interphase_offset_unit)
                    * Vec3::new(nucs[0].1 * 0.50, nucs[0].1 * y_scale, nucs[0].1 * 0.50);
                let off_r = Vec3::from_array(chr.interphase_offset_unit)
                    * Vec3::new(nucs[1].1 * 0.50, nucs[1].1 * y_scale, nucs[1].1 * 0.50);
                chr.left_chromatid_pos_um = nucs[0].0 + off_l;
                chr.right_chromatid_pos_um = nucs[1].0 + off_r;
                continue;
            }

            let interphase_pos = primary_nuc.0
                + Vec3::from_array(chr.interphase_offset_unit) * (primary_nuc.1 * 0.68);
            let plate_yz = Vec3::new(
                0.0,
                chr.plate_yz_unit[0] * (m.radius_yz_um * 0.48),
                chr.plate_yz_unit[1] * (m.radius_yz_um * 0.48),
            );

            let mitotic_weight = (m.spindle_intensity + if m.twin_daughter_nuclei { 1.0 } else { 0.0 })
                .clamp(0.0, 1.0);
            let base_center = interphase_pos.lerp(plate_yz, mitotic_weight);

            if chr.separated {
                let yz_shrink = if m.twin_daughter_nuclei { 0.44 } else { 0.76 };
                let yz = Vec3::new(0.0, plate_yz.y * yz_shrink, plate_yz.z * yz_shrink);
                chr.left_chromatid_pos_um = Vec3::new(-m.chromatid_poleward_offset_um, yz.y, yz.z);
                chr.right_chromatid_pos_um = Vec3::new(m.chromatid_poleward_offset_um, yz.y, yz.z);
            } else {
                let sister_gap = if chr.replicated {
                    0.18 + 0.14 * m.chromatin_condensation
                } else {
                    0.0
                };
                chr.left_chromatid_pos_um = base_center - Vec3::X * sister_gap;
                chr.right_chromatid_pos_um = base_center + Vec3::X * sister_gap;
            }
        }
    }

    pub fn rebuild_microtubule_network(&mut self) {
        self.microtubules.clear();
        let m = &self.morphology;
        if m.cell_type.is_anucleate() || m.cell_type.is_prokaryote() {
            return;
        }
        let depoly_scale = if self.cycle.nocodazole_active { 0.22 } else { 1.0 };

        if m.cell_type == CellType::ApicomplexanTachyzoite {
            let mut next_id = 0u32;
            let hx = m.half_axis_x_um;
            // 22 Counterclockwise Helical Subpellicular Microtubules (SPMTs) radiating from the Apical Polar Ring (+X)
            // down two-thirds of the crescent zoite length; mature SPMTs resist cold & nocodazole (PMC2173456, PMC99006)!
            for k in 0..22 {
                let th0 = k as f32 * std::f32::consts::TAU / 22.0;
                let x0 = hx * 0.92;
                let x3 = -hx * 0.34;
                let (sy0, r0) = crate::organelles::apicomplexan_spine_and_radius(x0, m);
                let (sy1, r1) = crate::organelles::apicomplexan_spine_and_radius(hx * 0.50, m);
                let (sy2, r2) = crate::organelles::apicomplexan_spine_and_radius(hx * 0.08, m);
                let (sy3, r3) = crate::organelles::apicomplexan_spine_and_radius(x3, m);
                let p0 = Vec3::new(x0, sy0 + r0 * 0.90 * th0.cos(), r0 * 0.90 * th0.sin());
                let p1 = Vec3::new(hx * 0.50, sy1 + r1 * 0.92 * (th0 + 0.42).cos(), r1 * 0.92 * (th0 + 0.42).sin());
                let p2 = Vec3::new(hx * 0.08, sy2 + r2 * 0.92 * (th0 + 0.84).cos(), r2 * 0.92 * (th0 + 0.84).sin());
                let p3 = Vec3::new(x3, sy3 + r3 * 0.92 * (th0 + 1.25).cos(), r3 * 0.92 * (th0 + 1.25).sin());
                self.microtubules.push(MicrotubuleTrack {
                    id: next_id,
                    role: MicrotubuleRole::ApicomplexanSubpellicularMt,
                    p0_minus: p0,
                    p1_ctrl: p1,
                    p2_ctrl: p2,
                    p3_plus: p3,
                    length_um: p0.distance(p3).max(1.5),
                });
                next_id += 1;
            }
            // 6 Centrocone Intranuclear Spindle & Intraconoidal MTs (sensitive to Nocodazole/Oryzalin)
            let span = (0.9 + 1.8 * m.spindle_intensity) * depoly_scale;
            for k in 0..6 {
                let z_off = ((k as f32 / 5.0) - 0.5) * 1.2;
                let p0 = Vec3::new(-2.1, 1.55, -span + z_off * 0.25);
                let p3 = Vec3::new(-2.1, 1.55, span + z_off * 0.25);
                self.microtubules.push(MicrotubuleTrack {
                    id: next_id,
                    role: MicrotubuleRole::ApicomplexanCentroconeSpindle,
                    p0_minus: p0,
                    p1_ctrl: p0.lerp(p3, 0.35),
                    p2_ctrl: p0.lerp(p3, 0.65),
                    p3_plus: p3,
                    length_um: p0.distance(p3).max(0.6),
                });
                next_id += 1;
            }
            return;
        }

        if m.cell_type == CellType::CiliateParamecium {
            let mut next_id = 0u32;
            // 16 Postoral & Cytopharynx-Cytoproct Sto4p Vesicle Recycling Microtubule Ribbons (PMC3623435)
            for k in 0..16 {
                let z_off = ((k as f32 / 15.0) - 0.5) * 1.4;
                let p0 = Vec3::new(-7.2, -2.3, 0.4 + z_off * 0.5);
                let p3 = Vec3::new(-0.5, -1.55, 1.05 + z_off * 0.4) * depoly_scale;
                self.microtubules.push(MicrotubuleTrack {
                    id: next_id,
                    role: MicrotubuleRole::ParameciumPostoralRibbon,
                    p0_minus: p0,
                    p1_ctrl: Vec3::new(-5.0, -2.5, 0.9 + z_off),
                    p2_ctrl: Vec3::new(-2.4, -2.1, 1.1 + z_off),
                    p3_plus: p3,
                    length_um: p0.distance(p3).max(1.2),
                });
                next_id += 1;
            }
            // 12 Intramacronuclear Amitotic & Micronuclear Closed-Mitosis Microtubule Bundles (PMC11334263)
            let span = (2.6 + 5.8 * m.paramecium_mic_spindle.max(m.paramecium_mac_elongation)) * depoly_scale;
            for k in 0..12 {
                let ang = k as f32 * std::f32::consts::TAU / 12.0;
                let r = if k < 6 { 0.35 } else { 0.85 };
                let y_c = if k < 6 { -0.45 } else { 0.55 };
                let p0 = Vec3::new(-span, y_c + r * ang.cos(), -0.30 + r * ang.sin());
                let p3 = Vec3::new(span, y_c + r * ang.cos(), -0.30 + r * ang.sin());
                self.microtubules.push(MicrotubuleTrack {
                    id: next_id,
                    role: MicrotubuleRole::ParameciumIntranuclearDivision,
                    p0_minus: p0,
                    p1_ctrl: p0.lerp(p3, 0.33),
                    p2_ctrl: p0.lerp(p3, 0.67),
                    p3_plus: p3,
                    length_um: p0.distance(p3).max(1.0),
                });
                next_id += 1;
            }
            return;
        }

        if m.cell_type == CellType::MammalianNeuron && m.neuron_outgrowth > 0.15 {
            let out = m.neuron_outgrowth;
            let soma_cx = -4.2 * out;
            let axon_tip = (soma_cx + 4.85 + 12.6 * out) * depoly_scale;
            let mut next_id = 0u32;
            // 24 uniformly plus-end-distal (+X) Tau-stabilized Axonal Neurotubules
            for k in 0..24 {
                let ang = k as f32 * std::f32::consts::TAU / 24.0;
                let r = 0.38 * ((k % 3 + 1) as f32 / 3.0);
                let y = r * ang.cos();
                let z = r * ang.sin();
                let p0 = Vec3::new(soma_cx + 2.2, y * 1.4, z * 1.4);
                let p3 = Vec3::new(axon_tip, y, z);
                self.microtubules.push(MicrotubuleTrack {
                    id: next_id,
                    role: MicrotubuleRole::NeuronAxonalNeurotubule,
                    p0_minus: p0,
                    p1_ctrl: p0.lerp(p3, 0.33),
                    p2_ctrl: p0.lerp(p3, 0.67),
                    p3_plus: p3,
                    length_um: p0.distance(p3).max(1.0),
                });
                next_id += 1;
            }
            // Somatodendritic Microtubules degree-elevated to match curved dendritic shafts
            let push_curved_mt = |tracks: &mut Vec<MicrotubuleTrack>,
                                  id: &mut u32,
                                  a: Vec3,
                                  b: Vec3,
                                  bow: f32| {
                let d = b - a;
                let perp = d
                    .cross(Vec3::Y)
                    .normalize_or(d.cross(Vec3::Z).normalize_or(Vec3::Y));
                let q_ctrl = (a + b) * 0.5 + perp * bow;
                let c1 = a + (q_ctrl - a) * (2.0 / 3.0);
                let c2 = b + (q_ctrl - b) * (2.0 / 3.0);
                tracks.push(MicrotubuleTrack {
                    id: *id,
                    role: MicrotubuleRole::NeuronDendriticMicrotubule,
                    p0_minus: a,
                    p1_ctrl: c1,
                    p2_ctrl: c2,
                    p3_plus: b,
                    length_um: (a.distance(q_ctrl) + q_ctrl.distance(b)).max(0.8),
                });
                *id += 1;
            };
            for (d_idx, tree) in neuron_dendrite_trees(out).into_iter().enumerate() {
                let bow_sign = if d_idx % 2 == 0 { 1.0 } else { -1.0 };
                let tip_a_eff = tree.fork.lerp(tree.tip_a, depoly_scale);
                let tip_b_eff = tree.fork.lerp(tree.tip_b, depoly_scale);
                push_curved_mt(&mut self.microtubules, &mut next_id, tree.root, tree.fork, 0.18 * bow_sign);
                push_curved_mt(&mut self.microtubules, &mut next_id, tree.fork, tip_a_eff, 0.20 * bow_sign);
                push_curved_mt(&mut self.microtubules, &mut next_id, tree.fork, tip_b_eff, -0.18 * bow_sign);
            }
            return;
        }

        if m.cell_type == CellType::ProtistAmoebaProteus && m.spindle_intensity < 0.30 {
            let dyn_lobes = amoeba_dynamic_lobes(m);
            for idx in 0..24u32 {
                let (ang, ext, _, max_l) = dyn_lobes[(idx as usize) % 5];
                let reach = (3.6 + max_l * ext * 0.82) * m.amoeba_lobopod_extension;
                let target_lobe = Vec3::new(ang.cos() * reach, 0.0, ang.sin() * reach);
                let jitter = idx as f32 * 0.85;
                let p0 = clamp_point_inside_cell_cached(
                    Vec3::new(-2.8, 0.35 * jitter.cos(), 0.8 * jitter.sin()),
                    m,
                    Some(&dyn_lobes),
                    0.28,
                );
                let p3 = clamp_point_inside_cell_cached(
                    target_lobe + Vec3::new(0.0, 0.25 * jitter.cos(), 0.35 * jitter.sin()),
                    m,
                    Some(&dyn_lobes),
                    0.28,
                );
                let p1 = clamp_point_inside_cell_cached(
                    p0.lerp(Vec3::ZERO, 0.55),
                    m,
                    Some(&dyn_lobes),
                    0.28,
                );
                let p2 = clamp_point_inside_cell_cached(
                    Vec3::ZERO.lerp(p3, 0.55),
                    m,
                    Some(&dyn_lobes),
                    0.28,
                );
                self.microtubules.push(MicrotubuleTrack {
                    id: idx,
                    role: MicrotubuleRole::AmoebaFountainStream,
                    p0_minus: p0,
                    p1_ctrl: p1,
                    p2_ctrl: p2,
                    p3_plus: p3,
                    length_um: p0.distance(p3).max(1.2),
                });
            }
            return;
        }

        if m.cell_type == CellType::FungalBuddingYeast {
            let nucs = active_nuclei_spheres(m, BASELINE_NUCLEUS_RADIUS_UM);
            let mut next_id = 0u32;

            // 1. Intranuclear Spindle between embedded Spindle Pole Bodies (SPBs) inside intact nucleus!
            let (spb_left, spb_right) = if nucs.len() == 2 {
                (
                    nucs[0].0 - Vec3::X * (nucs[0].1 * 0.85),
                    nucs[1].0 + Vec3::X * (nucs[1].1 * 0.85),
                )
            } else {
                let nc = nucs[0].0;
                let nr = nucs[0].1;
                let sep = if m.centrosome_duplicated {
                    (0.35 + 0.65 * m.spindle_intensity) * nr * 0.90
                } else {
                    0.25
                };
                (nc - Vec3::X * sep, nc + Vec3::X * sep)
            };

            for k in 0..12 {
                let ang = k as f32 * std::f32::consts::TAU / 12.0;
                let rad = 0.55 * (1.0 - 0.3 * m.yeast_closed_dumbbell);
                let off = Vec3::new(0.0, rad * ang.cos(), rad * ang.sin());
                let p0 = spb_left;
                let p3 = spb_left.lerp(spb_right + off * 0.3, depoly_scale);
                self.microtubules.push(MicrotubuleTrack {
                    id: next_id,
                    role: MicrotubuleRole::YeastIntranuclearSpindle,
                    p0_minus: p0,
                    p1_ctrl: p0.lerp(p3, 0.35) + off,
                    p2_ctrl: p0.lerp(p3, 0.70) + off,
                    p3_plus: p3,
                    length_um: p0.distance(p3).max(0.4),
                });
                next_id += 1;
            }

            // 2. Kar9/Dynein cytoplasmic astral microtubules guiding daughter SPB into the bud + Formin Actin Cables
            let s = m.protoplast_turgor_scale;
            let clamp_pt = |pt: Vec3| -> Vec3 {
                let (d, n) = cell_envelope_sdf_and_normal(pt, m);
                if d > -0.28 {
                    pt - n * (d + 0.30)
                } else {
                    pt
                }
            };
            let bud_tip_x = if m.yeast_bud_growth > 0.05 {
                (m.yeast_neck_x_um + 5.8 * m.yeast_bud_growth * 1.48) * s
            } else {
                (m.yeast_neck_x_um - 0.55) * s
            };
            for c_i in 0..16 {
                let ang = c_i as f32 * std::f32::consts::TAU / 16.0;
                // Hug inner curved mother cortex cleanly outside the yeast nucleus (`x = -3.8`, `r ~ 2.4`) and funnel into bud neck
                let start = clamp_pt(Vec3::new(-9.8 * s, 3.0 * s * ang.cos(), 3.0 * s * ang.sin()));
                let belly = clamp_pt(Vec3::new(-5.4 * s, 6.15 * s * ang.cos(), 6.15 * s * ang.sin()));
                let neck_pt = clamp_pt(Vec3::new(
                    (m.yeast_neck_x_um - 1.25) * s,
                    4.10 * s * ang.cos(),
                    4.10 * s * ang.sin(),
                ));
                let end = clamp_pt(Vec3::new(bud_tip_x, 0.72 * ang.cos(), 0.72 * ang.sin()));
                self.microtubules.push(MicrotubuleTrack {
                    id: next_id,
                    role: MicrotubuleRole::YeastForminActinCable,
                    p0_minus: start,
                    p1_ctrl: belly,
                    p2_ctrl: neck_pt,
                    p3_plus: end,
                    length_um: (start.distance(belly) + belly.distance(neck_pt) + neck_pt.distance(end)).max(0.8),
                });
                next_id += 1;
            }
            return;
        }

        if m.cell_type == CellType::PlantParenchyma {
            let clamp_pt = |pt: Vec3| -> Vec3 {
                let (d, n) = cell_envelope_sdf_and_normal(pt, m);
                if d > -0.28 {
                    pt - n * (d + 0.30)
                } else {
                    pt
                }
            };
            if m.phragmoplast_intensity > 0.35 {
                let ring_r = (m.cell_plate_radius_frac * m.radius_yz_um * 0.88).max(1.2);
                for idx in 0..32u32 {
                    let ang = idx as f32 * std::f32::consts::TAU / 32.0;
                    let y = ring_r * ang.cos();
                    let z = ring_r * ang.sin();
                    let sign = if idx % 2 == 0 { -1.0 } else { 1.0 };
                    let p0 = Vec3::new(sign * 3.2 * depoly_scale, y * 0.92, z * 0.92);
                    let p3 = Vec3::new(sign * 0.12, y, z);
                    self.microtubules.push(MicrotubuleTrack {
                        id: idx,
                        role: MicrotubuleRole::PhragmoplastArray,
                        p0_minus: p0,
                        p1_ctrl: p0.lerp(p3, 0.35),
                        p2_ctrl: p0.lerp(p3, 0.70),
                        p3_plus: p3,
                        length_um: p0.distance(p3).max(0.5),
                    });
                }
                return;
            } else if m.spindle_intensity < 0.35 {
                let s = m.protoplast_turgor_scale;
                let ryz = m.radius_yz_um * 0.94 * s;
                let r_c = 1.65 * s;
                let inner_yz = (ryz - r_c).max(0.5);
                let rim_pt = |x_um: f32, a: f32| -> Vec3 {
                    let ca = a.cos();
                    let sa = a.sin();
                    let y = ca.signum() * ca.abs().powf(0.45) * inner_yz + ca * r_c;
                    let z = sa.signum() * sa.abs().powf(0.45) * inner_yz + sa * r_c;
                    clamp_pt(Vec3::new(x_um, y, z))
                };
                for idx in 0..28u32 {
                    let band_x = if m.preprophase_band > 0.35 && idx < 16 {
                        ((idx as f32 / 15.0) - 0.5) * 1.1
                    } else {
                        ((idx as f32 / 27.0) - 0.5) * (m.half_axis_x_um * 1.55 * s)
                    };
                    let a0 = (idx as f32) * 0.9;
                    let a1 = a0 + 1.45 * depoly_scale;
                    let p0 = rim_pt(band_x, a0);
                    let p1 = rim_pt(band_x, a0 + 0.48 * depoly_scale);
                    let p2 = rim_pt(band_x, a0 + 0.96 * depoly_scale);
                    let p3 = rim_pt(band_x, a1);
                    self.microtubules.push(MicrotubuleTrack {
                        id: idx,
                        role: MicrotubuleRole::PlantCorticalHoop,
                        p0_minus: p0,
                        p1_ctrl: p1,
                        p2_ctrl: p2,
                        p3_plus: p3,
                        length_um: (ryz * 1.45 * depoly_scale).max(0.6),
                    });
                }
                return;
            }
        }

        if m.cell_type == CellType::PlantGuardCell {
            // Vascular plant guard cells are acentriolar: cortical microtubule hoops run radially/circumferentially
            // beneath the plasma membrane to guide radial cellulose microfibril synthase tracks.
            let nuclei = active_nuclei_spheres(m, BASELINE_NUCLEUS_RADIUS_UM);
            let vacs = active_plant_vacuoles(m);
            let clamp_pt = |mut pt: Vec3| -> Vec3 {
                for &(nc, nr) in &nuclei {
                    let d = pt - nc;
                    let min_r = nr + 0.34;
                    if d.length() < min_r {
                        pt = nc + d.normalize_or(Vec3::X) * min_r;
                    }
                }
                for &(vc, vr) in &vacs {
                    let (vd, vn) = vacuole_sdf_and_normal(pt, vc, vr, m);
                    if vd < 0.24 {
                        pt += vn * (0.24 - vd);
                    }
                }
                for _ in 0..3 {
                    let (d, n) = cell_envelope_sdf_and_normal(pt, m);
                    if d > -0.36 {
                        pt -= n * (d + 0.38);
                    } else {
                        break;
                    }
                }
                pt
            };
            let total_hoops = 24u32;
            let ry_max = m.radius_yz_um * 0.82;
            for idx in 0..total_hoops {
                let u = (idx as f32 + 0.5) / total_hoops as f32;
                let y = (-1.0 + 2.0 * u) * ry_max;
                let profile_s = (1.0 - (y / m.radius_yz_um).powi(2)).max(0.18).sqrt();
                let x_shift = crate::organelles::guard_cell_x_shift(y, m);
                let rx_ring = (m.half_axis_x_um * profile_s - 0.52).max(1.2);
                let rz_ring = (m.radius_yz_um * profile_s - 0.52).max(1.2);
                let a0 = (idx as f32) * 1.15;
                let span = 1.55 * depoly_scale;
                let hoop_pt = |a: f32| -> Vec3 {
                    let ca = a.cos();
                    let lx = if ca > 0.0 {
                        rx_ring * ca / 1.18
                    } else {
                        rx_ring * ca
                    };
                    clamp_pt(Vec3::new(x_shift + lx, y, rz_ring * a.sin()))
                };
                let p0 = hoop_pt(a0);
                let p1 = hoop_pt(a0 + span * 0.33);
                let p2 = hoop_pt(a0 + span * 0.67);
                let p3 = hoop_pt(a0 + span);
                let len = p0.distance(p1) + p1.distance(p2) + p2.distance(p3);
                self.microtubules.push(MicrotubuleTrack {
                    id: idx,
                    role: MicrotubuleRole::PlantCorticalHoop,
                    p0_minus: p0,
                    p1_ctrl: p1,
                    p2_ctrl: p2,
                    p3_plus: p3,
                    length_um: len.max(0.6),
                });
            }
            return;
        }

        if m.cell_type == CellType::ReptileOvum {
            // Telolecithal amniote ovum: microtubules radiate across the apical cytoplasmic blastodisc
            // and thin upper perivitelline cortical rim, strictly excluding the giant macrolecithal yolk sphere.
            let (mtoc_a, _, _) =
                interphase_mtoc_and_golgi(m.cell_type, m, BASELINE_NUCLEUS_RADIUS_UM);
            let nuclei = active_nuclei_spheres(m, BASELINE_NUCLEUS_RADIUS_UM);
            let yolk_c = Vec3::new(0.0, -0.7, 0.0);
            let yolk_r = 8.4 + 0.65 * self.params.turgor_pressure_mpa;
            let yolk_min_r = yolk_r + 0.36;
            let project_shell = |mut pt: Vec3| -> Vec3 {
                for _ in 0..3 {
                    let dy = pt - yolk_c;
                    let dist = dy.length();
                    if dist < yolk_min_r {
                        let dir = if dist > 1e-4 { dy / dist } else { Vec3::Y };
                        pt = yolk_c + dir * yolk_min_r;
                    }
                    for &(nc, nr) in &nuclei {
                        let dn = pt - nc;
                        let min_n = nr + 0.32;
                        if dn.length() < min_n {
                            pt = nc + dn.normalize_or(Vec3::X) * min_n;
                        }
                    }
                    let (d, n) = cell_envelope_sdf_and_normal(pt, m);
                    if d > -0.36 {
                        pt -= n * (d + 0.38);
                    }
                }
                // Guarantee yolk clearance has final priority; lift slightly toward +Y if squeezed at bottom
                let dy = pt - yolk_c;
                let dist = dy.length();
                if dist < yolk_min_r {
                    let mut dir = if dist > 1e-4 { dy / dist } else { Vec3::Y };
                    dir.y = dir.y.max(0.28);
                    pt = yolk_c + dir.normalize_or(Vec3::Y) * yolk_min_r;
                }
                pt
            };
            let p0 = project_shell(mtoc_a);
            let total_tracks = 22u32;
            let shell_r = (yolk_min_r + 0.52).min(m.radius_yz_um - 0.55);
            for idx in 0..total_tracks {
                let frac = idx as f32 / total_tracks as f32;
                let az = frac * std::f32::consts::TAU;
                // Keep front-facing cutaway sector (z > 0) concise inside the apical blastodisc meniscus
                // so the cutaway window into the concentric yolk strata & white-yolk Latebra stays unobstructed;
                // rear intact-hemisphere tracks drape gently across the upper animal-pole cortex.
                let front_cutaway = az.sin() > 0.05;
                let polar = if front_cutaway {
                    (0.20 + 0.16 * ((idx as f32 * 1.7).sin() * 0.5 + 0.5)) * depoly_scale
                } else if idx % 2 == 0 {
                    (0.28 + 0.14 * ((idx as f32 * 1.7).sin() * 0.5 + 0.5)) * depoly_scale
                } else {
                    (0.32 + 0.12 * ((idx as f32 * 2.3).cos() * 0.5 + 0.5)) * depoly_scale
                };
                let shell_pt = |pol: f32, a: f32| -> Vec3 {
                    let dir = Vec3::new(pol.sin() * a.cos(), pol.cos(), pol.sin() * a.sin());
                    project_shell(yolk_c + dir * shell_r)
                };
                let p3 = shell_pt(polar, az);
                let p1 = shell_pt(polar * 0.35, az + 0.08);
                let p2 = shell_pt(polar * 0.70, az + 0.14);
                let len = p0.distance(p1) + p1.distance(p2) + p2.distance(p3);
                self.microtubules.push(MicrotubuleTrack {
                    id: idx,
                    role: MicrotubuleRole::InterphaseRadial,
                    p0_minus: p0,
                    p1_ctrl: p1,
                    p2_ctrl: p2,
                    p3_plus: p3,
                    length_um: len.max(0.6),
                });
            }
            return;
        }

        if m.cell_type == CellType::Photoreceptor {
            // Retinal rod inner-segment axial microtubule tracks anchored at the 9+0 connecting-cilium
            // basal body (-0.9, 1.65, 0.0), routing longitudinally past the mitochondrial ellipsoid and
            // perinuclear myoid down to the basal synaptic spherule without crossing the outer-segment ceiling.
            let nuclei = active_nuclei_spheres(m, BASELINE_NUCLEUS_RADIUS_UM);
            let ceil_y = crate::organelles::photoreceptor_inner_segment_ceiling_y() - 0.18;
            let clamp_pr = |mut pt: Vec3| -> Vec3 {
                pt.y = pt.y.min(ceil_y);
                for &(nc, nr) in &nuclei {
                    let d = pt - nc;
                    let min_r = nr + 0.36;
                    if d.length() < min_r {
                        pt = nc + d.normalize_or(Vec3::X) * min_r;
                    }
                }
                let (d, n) = cell_envelope_sdf_and_normal(pt, m);
                if d > -0.34 {
                    pt -= n * (d + 0.36);
                }
                pt.y = pt.y.min(ceil_y);
                pt
            };
            let basal_body = clamp_pr(Vec3::new(-0.9, 1.65, 0.0));
            let total_tracks = 20u32;
            for idx in 0..total_tracks {
                let az = (idx as f32 / total_tracks as f32) * std::f32::consts::TAU;
                let radial_frac = if idx % 2 == 0 { 0.74 } else { 0.56 };
                let r_x = (m.half_axis_x_um - 0.58) * radial_frac;
                let r_z = (m.half_axis_x_um * 0.96 - 0.58) * radial_frac;
                let end_y = if idx % 3 == 0 {
                    (-8.2 * depoly_scale).clamp(-8.6, 0.8)
                } else if idx % 3 == 1 {
                    (-5.8 * depoly_scale).clamp(-6.8, 0.8)
                } else {
                    (-2.4 * depoly_scale).clamp(-3.2, 1.0)
                };
                let p3 = clamp_pr(Vec3::new(r_x * az.cos(), end_y, r_z * az.sin()));
                let mid_y1 = basal_body.y + (end_y - basal_body.y) * 0.34;
                let mid_y2 = basal_body.y + (end_y - basal_body.y) * 0.70;
                let p1 = clamp_pr(Vec3::new(r_x * 0.88 * az.cos(), mid_y1, r_z * 0.88 * az.sin()));
                let p2 = clamp_pr(Vec3::new(r_x * 1.02 * (az + 0.14).cos(), mid_y2, r_z * 1.02 * (az + 0.14).sin()));
                let len = basal_body.distance(p1) + p1.distance(p2) + p2.distance(p3);
                self.microtubules.push(MicrotubuleTrack {
                    id: idx,
                    role: MicrotubuleRole::InterphaseRadial,
                    p0_minus: basal_body,
                    p1_ctrl: p1,
                    p2_ctrl: p2,
                    p3_plus: p3,
                    length_um: len.max(0.6),
                });
            }
            return;
        }

        if m.cell_type == CellType::Spermatozoon {
            // Sleek post-acrosomal perinuclear manchette / neck microtubule bundle anchored at the
            // proximal centriole implantation fossa (+3.55, 0, 0), curving gently around the posterior
            // condensed haploid nucleus up to the equatorial segment rim (x ~ -1.35).
            let nuclei = active_nuclei_spheres(m, BASELINE_NUCLEUS_RADIUS_UM);
            let clamp_sp = |mut pt: Vec3| -> Vec3 {
                for &(nc, nr) in &nuclei {
                    let d = pt - nc;
                    let min_r = nr + 0.28;
                    if d.length() < min_r {
                        pt = nc + d.normalize_or(Vec3::Y) * min_r;
                    }
                }
                let (d, n) = cell_envelope_sdf_and_normal(pt, m);
                if d > -0.32 {
                    pt -= n * (d + 0.34);
                }
                pt
            };
            let neck_anchor = clamp_sp(Vec3::new(3.55, 0.0, 0.0));
            let total_tracks = 14u32;
            for idx in 0..total_tracks {
                let az = (idx as f32 / total_tracks as f32) * std::f32::consts::TAU;
                let (sa, ca) = az.sin_cos();
                let target_x = -1.25 + (1.0 - depoly_scale) * 3.8;
                let r_mid = 2.65;
                let r_eq = 2.48;
                let p1 = clamp_sp(Vec3::new(2.10, r_mid * 0.72 * sa, r_mid * 0.72 * ca));
                let p2 = clamp_sp(Vec3::new(0.35, r_mid * sa, r_mid * ca));
                let p3 = clamp_sp(Vec3::new(target_x, r_eq * sa, r_eq * ca));
                let len = neck_anchor.distance(p1) + p1.distance(p2) + p2.distance(p3);
                self.microtubules.push(MicrotubuleTrack {
                    id: idx,
                    role: MicrotubuleRole::InterphaseRadial,
                    p0_minus: neck_anchor,
                    p1_ctrl: p1,
                    p2_ctrl: p2,
                    p3_plus: p3,
                    length_um: len.max(0.6),
                });
            }
            return;
        }

        if m.cell_type == CellType::AnimalMeiosis
            && m.meiosis_ii_progress >= 0.05
            && m.meiosis_tetrad_split < 0.55
        {
            let (lobes, _) = meiosis_tetrad_lobes(m);
            let cx = lobes[2].x;
            let py = 3.6_f32;
            let mut next_id = 0u32;
            for chr in self.chromosomes.iter().take(12) {
                for &(pole_x, target_k) in &[(-cx, chr.left_chromatid_pos_um), (cx, chr.right_chromatid_pos_um)] {
                    let p_top = clamp_point_inside_cell_cached(Vec3::new(pole_x, py, 0.0), m, None, 0.35);
                    let p_bot = clamp_point_inside_cell_cached(Vec3::new(pole_x, -py, 0.0), m, None, 0.35);
                    let kt = clamp_point_inside_cell_cached(target_k, m, None, 0.35);
                    self.microtubules.push(MicrotubuleTrack {
                        id: next_id,
                        role: MicrotubuleRole::KinetochoreFiber,
                        p0_minus: p_top,
                        p1_ctrl: p_top.lerp(kt, 0.35),
                        p2_ctrl: p_top.lerp(kt, 0.70),
                        p3_plus: kt,
                        length_um: p_top.distance(kt).max(0.5),
                    });
                    next_id += 1;
                    self.microtubules.push(MicrotubuleTrack {
                        id: next_id,
                        role: MicrotubuleRole::KinetochoreFiber,
                        p0_minus: p_bot,
                        p1_ctrl: p_bot.lerp(kt, 0.35),
                        p2_ctrl: p_bot.lerp(kt, 0.70),
                        p3_plus: kt,
                        length_um: p_bot.distance(kt).max(0.5),
                    });
                    next_id += 1;
                }
            }
            return;
        }

        if m.cell_type == CellType::AnimalMeiosis && m.meiosis_tetrad_split >= 0.55 {
            let (lobes, r_lobe) = meiosis_tetrad_lobes(m);
            let mut next_id = 0u32;
            for (top, bot) in [(lobes[0], lobes[1]), (lobes[2], lobes[3])] {
                for k in 0..8usize {
                    let ang = k as f32 * std::f32::consts::TAU / 8.0;
                    let p0 = clamp_point_inside_cell_cached(
                        top + Vec3::new(0.45 * ang.cos(), -0.55, 0.45 * ang.sin()),
                        m,
                        None,
                        0.25,
                    );
                    let waist = clamp_point_inside_cell_cached(
                        Vec3::new(top.x + 0.18 * ang.cos(), 0.0, 0.18 * ang.sin()),
                        m,
                        None,
                        0.25,
                    );
                    let p3 = clamp_point_inside_cell_cached(
                        bot + Vec3::new(0.45 * ang.cos(), 0.55, 0.45 * ang.sin()),
                        m,
                        None,
                        0.25,
                    );
                    self.microtubules.push(MicrotubuleTrack {
                        id: next_id,
                        role: MicrotubuleRole::InterpolarMidzone,
                        p0_minus: p0,
                        p1_ctrl: p0.lerp(waist, 0.65),
                        p2_ctrl: waist.lerp(p3, 0.35),
                        p3_plus: p3,
                        length_um: (p0.distance(waist) + waist.distance(p3)).max(1.0),
                    });
                    next_id += 1;
                }
            }
            let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
            for (l_idx, lc) in lobes.into_iter().enumerate() {
                let mtoc = lc + Vec3::new(0.0, if lc.y >= 0.0 { 1.1 } else { -1.1 }, -0.35);
                let reach = 0.65 * r_lobe * depoly_scale;
                for a_i in 0..4usize {
                    let y = 1.0 - 2.0 * (a_i as f32 + 0.5) / 4.0;
                    let r = (1.0 - y * y).max(0.0).sqrt();
                    let th = (a_i + l_idx * 3) as f32 * golden;
                    let dir = Vec3::new(r * th.cos(), y, r * th.sin()).normalize_or_zero();
                    let p3 = clamp_point_inside_cell_cached(mtoc + dir * reach, m, None, 0.30);
                    self.microtubules.push(MicrotubuleTrack {
                        id: next_id,
                        role: MicrotubuleRole::AstralPolar,
                        p0_minus: mtoc,
                        p1_ctrl: mtoc.lerp(p3, 0.33),
                        p2_ctrl: mtoc.lerp(p3, 0.67),
                        p3_plus: p3,
                        length_um: mtoc.distance(p3).max(0.5),
                    });
                    next_id += 1;
                }
            }
            return;
        }

        if m.spindle_intensity < 0.35 && !m.twin_daughter_nuclei {
            if m.cell_type == CellType::SkeletalMyocyte {
                for idx in 0..24u32 {
                    let y_off = ((idx % 6) as f32 - 2.5) * 1.1;
                    let z_off = ((idx / 6) as f32 - 1.5) * 1.3;
                    let p0 = clamp_point_inside_cell_cached(
                        Vec3::new(-11.2, y_off, z_off),
                        m,
                        None,
                        0.35,
                    );
                    let p3 = clamp_point_inside_cell_cached(
                        Vec3::new(11.2 * depoly_scale, y_off, z_off),
                        m,
                        None,
                        0.35,
                    );
                    self.microtubules.push(MicrotubuleTrack {
                        id: idx,
                        role: MicrotubuleRole::InterphaseRadial,
                        p0_minus: p0,
                        p1_ctrl: p0.lerp(p3, 0.33),
                        p2_ctrl: p0.lerp(p3, 0.67),
                        p3_plus: p3,
                        length_um: p0.distance(p3).max(0.5),
                    });
                }
                return;
            }
            let (mtoc_a, mtoc_b, golgi_center) =
                interphase_mtoc_and_golgi(m.cell_type, m, BASELINE_NUCLEUS_RADIUS_UM);
            let nuclei = active_nuclei_spheres(m, BASELINE_NUCLEUS_RADIUS_UM);
            let is_synapse_effector = m.cell_type == CellType::ImmuneLeukocyte
                && matches!(
                    m.immune_subtype,
                    ImmuneCellSubtype::CytotoxicTCell | ImmuneCellSubtype::NkCell
                );
            let total_tracks = 24u32;
            let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
            let clamp_pt = |mut pt: Vec3| -> Vec3 {
                if m.cell_type == CellType::Photoreceptor {
                    pt.y = pt.y.min(crate::organelles::photoreceptor_inner_segment_ceiling_y() - 0.15);
                }
                let (d, n) = cell_envelope_sdf_and_normal(pt, m);
                if d > -0.30 {
                    pt - n * (d + 0.32)
                } else {
                    pt
                }
            };
            let avoid_organelle = |pt: Vec3, center: Vec3, min_r: f32| -> Vec3 {
                let d = pt - center;
                if d.length() < min_r {
                    center + d.normalize_or(Vec3::Y) * min_r
                } else {
                    pt
                }
            };
            let avoid_all_nuclei = |mut pt: Vec3, extra_pad: f32| -> Vec3 {
                for &(nc, nr) in &nuclei {
                    let min_r = nr + extra_pad;
                    let d = pt - nc;
                    if d.length() < min_r {
                        let fallback = (mtoc_a - nc).normalize_or(Vec3::Y);
                        pt = nc + d.normalize_or(fallback) * min_r;
                    }
                }
                pt
            };

            for idx in 0..total_tracks {
                let anchor = if m.centrosome_duplicated && idx % 2 == 1 {
                    mtoc_a.lerp(mtoc_b, ((m.centrosome_pole_x_um - 4.4) / 3.8).clamp(0.15, 1.0))
                } else {
                    mtoc_a
                };
                let y = 1.0 - 2.0 * (idx as f32 + 0.5) / total_tracks as f32;
                let r = (1.0 - y * y).max(0.0).sqrt();
                let phi = idx as f32 * golden;
                let mut dir = Vec3::new(r * phi.cos(), y, r * phi.sin()).normalize_or_zero();
                if is_synapse_effector && idx % 4 == 0 {
                    // Polarize a subset of effector MTs directly toward the +X immunological synapse
                    let syn_ang = (idx as f32 / 4.0) * std::f32::consts::TAU / 6.0;
                    dir = Vec3::new(0.88, 0.36 * syn_ang.cos(), 0.36 * syn_ang.sin())
                        .normalize_or_zero();
                }
                let reach = (m
                    .radius_yz_um
                    .max(if m.cell_type == CellType::IntestinalEnterocyte {
                        7.5
                    } else {
                        0.0
                    })
                    * 0.86)
                    * depoly_scale;
                let mut tip = clamp_pt((anchor + dir * reach).clamp_length_max(reach * 1.05));
                tip = avoid_all_nuclei(tip, 0.48);
                tip = clamp_pt(avoid_organelle(tip, golgi_center, 1.35));

                // Tangential bend along the cell cortex so interphase MTs wrap gracefully around nuclei
                let radial_out = tip.normalize_or(Vec3::X);
                let tangent_bend = Vec3::Y.cross(radial_out).normalize_or(Vec3::Z);
                let mid_raw = anchor.lerp(tip, 0.52)
                    + tangent_bend * (1.25 * if idx % 2 == 0 { 1.0 } else { -1.0 });
                let mut ctrl_mid = avoid_all_nuclei(mid_raw, 0.72);
                ctrl_mid = avoid_organelle(ctrl_mid, golgi_center, 1.25);
                let keep_p1_anchor_halfspace = |mut pt: Vec3| -> Vec3 {
                    for &(nc, nr) in &nuclei {
                        let u = (anchor - nc).normalize_or(Vec3::X);
                        let rel = pt - nc;
                        let proj = rel.dot(u);
                        if proj < 0.15 {
                            let perp = (rel - u * proj)
                                + tangent_bend * 0.45 * if idx % 2 == 0 { 1.0 } else { -1.0 };
                            let dir = (perp.normalize_or(Vec3::Y) + u * 0.25).normalize_or(u);
                            pt = nc + dir * (nr + 0.68).max(rel.length());
                        }
                    }
                    pt
                };
                let mut p1 = clamp_pt(avoid_all_nuclei(
                    keep_p1_anchor_halfspace(avoid_organelle(
                        anchor.lerp(ctrl_mid, 0.62),
                        golgi_center,
                        1.15,
                    )),
                    0.55,
                ));
                let mut p2 = clamp_pt(avoid_all_nuclei(
                    ctrl_mid.lerp(tip, 0.68) + tangent_bend * 0.50,
                    0.55,
                ));
                // Ensure sampled cubic Bezier interior never chords through any active nucleus sphere
                for _ in 0..3 {
                    let track = MicrotubuleTrack {
                        id: idx,
                        role: MicrotubuleRole::InterphaseRadial,
                        p0_minus: anchor,
                        p1_ctrl: p1,
                        p2_ctrl: p2,
                        p3_plus: tip,
                        length_um: 1.0,
                    };
                    for t in [0.10_f32, 0.20, 0.35, 0.50, 0.65, 0.80] {
                        let (sample, _) = track.sample_point_and_tangent(t);
                        for &(nc, nr) in &nuclei {
                            let d = sample - nc;
                            let min_r = nr + 0.34;
                            if d.length() < min_r {
                                let push = d.normalize_or((anchor - nc).normalize_or(Vec3::Y))
                                    * ((min_r - d.length()) * 1.75);
                                if t <= 0.55 {
                                    p1 = clamp_pt(avoid_all_nuclei(
                                        keep_p1_anchor_halfspace(p1 + push),
                                        0.50,
                                    ));
                                }
                                if t >= 0.45 {
                                    p2 = clamp_pt(avoid_all_nuclei(p2 + push, 0.50));
                                }
                            }
                        }
                    }
                }
                let len = anchor.distance(p1) + p1.distance(p2) + p2.distance(tip);
                self.microtubules.push(MicrotubuleTrack {
                    id: idx,
                    role: MicrotubuleRole::InterphaseRadial,
                    p0_minus: anchor,
                    p1_ctrl: p1,
                    p2_ctrl: p2,
                    p3_plus: tip,
                    length_um: len.max(0.5),
                });
            }
        } else {
            let pole_x = m.centrosome_pole_x_um.min(m.half_axis_x_um * 0.78);
            let is_plant = m.cell_type == CellType::PlantParenchyma;
            let amoeba_lobes_opt = if m.cell_type == CellType::ProtistAmoebaProteus {
                Some(amoeba_dynamic_lobes(m))
            } else {
                None
            };
            let amoeba_lobes = amoeba_lobes_opt.as_ref();
            let mut next_id = 0u32;

            for chr in self.chromosomes.iter().take(16) {
                let cap_spread = if is_plant { 0.42 } else { 0.0 };
                let left_pole = clamp_point_inside_cell_cached(
                    Vec3::new(
                        -pole_x,
                        chr.left_chromatid_pos_um.y * cap_spread,
                        chr.left_chromatid_pos_um.z * cap_spread,
                    ),
                    m,
                    amoeba_lobes,
                    0.35,
                );
                let right_pole = clamp_point_inside_cell_cached(
                    Vec3::new(
                        pole_x,
                        chr.right_chromatid_pos_um.y * cap_spread,
                        chr.right_chromatid_pos_um.z * cap_spread,
                    ),
                    m,
                    amoeba_lobes,
                    0.35,
                );

                let target_l = clamp_point_inside_cell_cached(
                    left_pole.lerp(chr.left_chromatid_pos_um, depoly_scale),
                    m,
                    amoeba_lobes,
                    0.35,
                );
                let arch_l = clamp_point_inside_cell_cached(
                    Vec3::new(
                        (left_pole.x + target_l.x) * 0.5,
                        target_l.y * 1.14,
                        target_l.z * 1.14,
                    ),
                    m,
                    amoeba_lobes,
                    0.35,
                );
                self.microtubules.push(MicrotubuleTrack {
                    id: next_id,
                    role: MicrotubuleRole::KinetochoreFiber,
                    p0_minus: left_pole,
                    p1_ctrl: left_pole.lerp(arch_l, 0.6),
                    p2_ctrl: arch_l.lerp(target_l, 0.6),
                    p3_plus: target_l,
                    length_um: left_pole.distance(target_l).max(0.5),
                });
                next_id += 1;

                let target_r = clamp_point_inside_cell_cached(
                    right_pole.lerp(chr.right_chromatid_pos_um, depoly_scale),
                    m,
                    amoeba_lobes,
                    0.35,
                );
                let arch_r = clamp_point_inside_cell_cached(
                    Vec3::new(
                        (right_pole.x + target_r.x) * 0.5,
                        target_r.y * 1.14,
                        target_r.z * 1.14,
                    ),
                    m,
                    amoeba_lobes,
                    0.35,
                );
                self.microtubules.push(MicrotubuleTrack {
                    id: next_id,
                    role: MicrotubuleRole::KinetochoreFiber,
                    p0_minus: right_pole,
                    p1_ctrl: right_pole.lerp(arch_r, 0.6),
                    p2_ctrl: arch_r.lerp(target_r, 0.6),
                    p3_plus: target_r,
                    length_um: right_pole.distance(target_r).max(0.5),
                });
                next_id += 1;
            }
        }
    }

    fn sample_cytosolic_point(&self, rng: &mut ChaCha8Rng, margin_um: f32) -> Vec3 {
        let nucs = active_nuclei_spheres(&self.morphology, BASELINE_NUCLEUS_RADIUS_UM);
        let vacs = active_plant_vacuoles(&self.morphology);
        for _ in 0..140 {
            let p = if self.params.cell_type == CellType::ApicomplexanTachyzoite {
                Vec3::new(
                    rng.gen_range(-7.8..7.8),
                    rng.gen_range(-1.6..3.4),
                    rng.gen_range(-2.4..2.4),
                )
            } else if self.params.cell_type == CellType::CiliateParamecium {
                Vec3::new(
                    rng.gen_range(-10.8..10.8),
                    rng.gen_range(-3.2..3.2),
                    rng.gen_range(-3.2..3.2),
                )
            } else if self.params.cell_type == CellType::MammalianNeuron {
                Vec3::new(
                    rng.gen_range(-8.2..11.5),
                    rng.gen_range(-3.8..3.8),
                    rng.gen_range(-3.8..3.8),
                )
            } else if self.params.cell_type == CellType::ProtistAmoebaProteus {
                Vec3::new(
                    rng.gen_range(-9.5..9.5),
                    rng.gen_range(-1.1..1.1),
                    rng.gen_range(-9.5..9.5),
                )
            } else if self.params.cell_type == CellType::FungalBuddingYeast {
                Vec3::new(
                    rng.gen_range(-10.5..9.5),
                    rng.gen_range(-5.8..5.8),
                    rng.gen_range(-5.8..5.8),
                )
            } else if self.params.cell_type == CellType::IntestinalEnterocyte {
                let rx = (self.morphology.half_axis_x_um - margin_um).max(1.5);
                let ry_min = (-crate::organelles::enterocyte_half_y(&self.morphology) + margin_um)
                    .min(-1.0);
                let ry_max = (crate::organelles::enterocyte_apical_organelle_ceiling_y(
                    &self.morphology,
                ) - margin_um)
                    .max(ry_min + 0.5);
                let rz = (self.morphology.radius_yz_um - margin_um).max(1.5);
                Vec3::new(
                    rng.gen_range(-rx..rx),
                    rng.gen_range(ry_min..ry_max),
                    rng.gen_range(-rz..rz),
                )
            } else if self.params.cell_type == CellType::Erythrocyte {
                let r_max = (self.morphology.radius_yz_um - margin_um).max(1.5);
                let ang = rng.gen_range(0.0..std::f32::consts::TAU);
                let r = rng.gen_range(0.0_f32..1.0_f32).sqrt() * r_max;
                let h = (crate::organelles::erythrocyte_half_thickness_at_r(
                    r,
                    self.morphology.radius_yz_um,
                ) - margin_um)
                    .max(0.08);
                let camber_y = crate::organelles::erythrocyte_camber_y(
                    r,
                    self.morphology.radius_yz_um,
                    &self.morphology,
                );
                Vec3::new(r * ang.cos(), camber_y + rng.gen_range(-h..h), r * ang.sin())
            } else if self.params.cell_type == CellType::CnidarianCnidocyte {
                let rx = (self.morphology.half_axis_x_um - margin_um).max(1.5);
                let ry = (crate::organelles::cnidocyte_half_y(&self.morphology) - margin_um).max(2.0);
                let rz = (self.morphology.radius_yz_um - margin_um).max(1.5);
                Vec3::new(
                    rng.gen_range(-rx..rx),
                    rng.gen_range(-ry..ry),
                    rng.gen_range(-rz..rz),
                )
            } else if matches!(
                self.params.cell_type,
                CellType::Platelet | CellType::MarineDiatom
            ) {
                let rx = (self.morphology.half_axis_x_um - margin_um).max(1.2);
                let ry = (self.morphology.radius_yz_um - margin_um).max(0.8);
                Vec3::new(
                    rng.gen_range(-rx..rx),
                    rng.gen_range(-ry..ry),
                    rng.gen_range(-rx * 0.85..rx * 0.85),
                )
            } else if matches!(
                self.params.cell_type,
                CellType::Photoreceptor | CellType::InnerEarHairCell
            ) {
                let rx = (self.morphology.half_axis_x_um - margin_um).max(1.2);
                let ry = (self.morphology.radius_yz_um - margin_um).max(2.0);
                let ry_max = if self.params.cell_type == CellType::Photoreceptor {
                    (crate::organelles::photoreceptor_inner_segment_ceiling_y() - margin_um)
                        .min(ry)
                        .max(-ry + 0.8)
                } else {
                    ry
                };
                Vec3::new(
                    rng.gen_range(-rx..rx),
                    rng.gen_range(-ry..ry_max),
                    rng.gen_range(-rx * 0.90..rx * 0.90),
                )
            } else if self.params.cell_type == CellType::ReptileOvum {
                // Sample directly within the apical animal-pole germinal disc (blastodisc / cicatricula)
                // meniscus (center = (0, 8.55, 0), radii = (4.55, 1.15, 4.35)) above the giant yolk sphere.
                let r_max = 3.85_f32;
                let ang = rng.gen_range(0.0..std::f32::consts::TAU);
                let rad = rng.gen_range(0.0_f32..1.0_f32).sqrt() * r_max;
                let h_frac = (1.0 - (rad / 4.20).powi(2)).max(0.08).sqrt();
                let y_lo = (8.55 - 0.88 * h_frac).max(7.62);
                let y_hi = (8.55 + 0.88 * h_frac).max(y_lo + 0.12);
                Vec3::new(rad * ang.cos(), rng.gen_range(y_lo..y_hi), rad * ang.sin())
            } else {
                let rx = (self.morphology.half_axis_x_um - margin_um).max(1.2);
                let ryz = (self.morphology.radius_yz_um - margin_um).max(1.2);
                Vec3::new(
                    rng.gen_range(-rx..rx),
                    rng.gen_range(-ryz..ryz),
                    rng.gen_range(-ryz..ryz),
                )
            };
            let (sdf, _) = cell_envelope_sdf_and_normal(p, &self.morphology);
            if sdf >= -margin_um {
                continue;
            }
            if nucs.iter().any(|&(nc, nr)| p.distance(nc) <= nr + margin_um) {
                continue;
            }
            if vacs.iter().any(|&(vc, vr)| {
                vacuole_sdf_and_normal(p, vc, vr, &self.morphology).0 <= margin_um + 0.12
            }) {
                continue;
            }
            if self.params.cell_type == CellType::Adipocyte
                && self.morphology.protoplast_turgor_scale < 0.85
                && p.distance(Vec3::new(1.35, 0.0, 0.0)) < 5.72 + margin_um
            {
                continue;
            }
            if self.params.cell_type == CellType::ReptileOvum {
                let yolk_r = 8.4 + 0.65 * self.params.turgor_pressure_mpa;
                let disc_q = (p - Vec3::new(0.0, 8.55, 0.0)) / Vec3::new(4.15, 0.96, 3.95);
                if p.distance(Vec3::new(0.0, -0.7, 0.0)) < yolk_r + margin_um + 0.12
                    || disc_q.length_squared() > 1.0
                {
                    continue;
                }
            }
            if self.params.cell_type == CellType::Spermatozoon && p.x < -0.65 {
                continue;
            }
            if self.params.cell_type == CellType::CnidarianCnidocyte
                && crate::organelles::cnidocyte_nematocyst_sdf_and_normal(p, &self.morphology).0
                    <= margin_um + 0.18
            {
                continue;
            }
            if self.params.cell_type == CellType::SkeletalMyocyte {
                let in_fibril = [
                    (2.15_f32, -1.65_f32),
                    (-2.15_f32, -1.65_f32),
                    (0.0_f32, 2.05_f32),
                ]
                .iter()
                .any(|&(fy, fz)| ((p.y - fy).powi(2) + (p.z - fz).powi(2)).sqrt() < 1.15);
                if in_fibril {
                    continue;
                }
            }
            if self.params.cell_type == CellType::IntestinalEnterocyte
                && p.y > crate::organelles::enterocyte_apical_organelle_ceiling_y(&self.morphology) - margin_um
            {
                continue;
            }
            if self.params.cell_type == CellType::Photoreceptor
                && p.y > crate::organelles::photoreceptor_inner_segment_ceiling_y() - margin_um
            {
                continue;
            }
            return p;
        }
        if self.params.cell_type == CellType::Erythrocyte {
            return Vec3::new(2.8, 0.0, 1.4);
        }
        let fallback = if self.params.cell_type == CellType::ApicomplexanTachyzoite {
            Vec3::new(1.8, 1.35, 0.0)
        } else if self.params.cell_type == CellType::CiliateParamecium {
            Vec3::new(-2.8, -1.2, 0.8)
        } else if self.params.cell_type == CellType::MammalianNeuron {
            Vec3::new(-4.2 * self.morphology.neuron_outgrowth, 2.8, 0.0)
        } else if self.params.cell_type == CellType::ProtistAmoebaProteus {
            Vec3::new(2.2, 0.0, 1.4)
        } else if self.params.cell_type == CellType::FungalBuddingYeast {
            Vec3::new(-4.0, 3.2, 1.5)
        } else if self.params.cell_type == CellType::Osteocyte {
            Vec3::new(2.8, 1.2, 0.8)
        } else if self.params.cell_type == CellType::SkeletalMyocyte {
            Vec3::new(-3.5, 0.0, 1.2)
        } else if self.params.cell_type == CellType::IntestinalEnterocyte {
            Vec3::new(1.6, 2.2, 0.8)
        } else if self.params.cell_type == CellType::AlveolarPneumocyte {
            Vec3::new(2.8, 1.4, 0.8)
        } else if self.params.cell_type == CellType::CnidarianCnidocyte {
            Vec3::new(2.6, -3.2, 1.4)
        } else if self.params.cell_type == CellType::Photoreceptor {
            Vec3::new(1.2, -1.4, 0.8)
        } else if matches!(
            self.params.cell_type,
            CellType::InnerEarHairCell | CellType::PlantGuardCell
        ) {
            Vec3::new(1.2, 3.2, 1.0)
        } else if self.params.cell_type == CellType::Platelet {
            Vec3::new(1.6, 0.0, 1.2)
        } else if self.params.cell_type.is_prokaryote() {
            Vec3::new(2.2, 1.2, 0.8)
        } else if matches!(
            self.params.cell_type,
            CellType::Cardiomyocyte | CellType::Euglena | CellType::MarineDiatom
        ) {
            Vec3::new(3.2, 1.4, 0.8)
        } else if self.params.cell_type == CellType::Spermatozoon {
            Vec3::new(1.8, 0.8, 0.8)
        } else if self.params.cell_type == CellType::ReptileOvum {
            Vec3::new(3.2, 7.6, 1.2)
        } else {
            Vec3::new(3.2, 2.8, 1.2)
        };
        crate::organelles::clamp_point_inside_cell(fallback, &self.morphology, margin_um)
    }

    fn populate_mobile_organelles(&mut self, rng: &mut ChaCha8Rng) {
        self.mobile_organelles.clear();
        self.non_ribo_indices.clear();
        let mut next_id = 1u32;

        if self.params.cell_type == CellType::ApicomplexanTachyzoite {
            // 1. Acidocalcisomes (Ca2+/polyphosphate stores, PMC99006), Plant-Like Vacuolar Compartments (PLV/VAC), Peroxisomes, & 80S Ribosomes
            //    (Note: the single tubular lasso mitochondrion, 4-membrane apicoplast, clubbed rhoptries, micronemes & dense granules are rendered as continuous/specialized 3D meshes!)
            for _ in 0..10 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Lysosome,
                    position_um: self.sample_cytosolic_point(rng, 0.36),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.14,
                    aspect_ratio: 1.0,
                    lumen_ph: 4.8,
                    membrane_potential_mv: 20.0,
                });
                next_id += 1;
            }
            for _ in 0..6 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Endosome,
                    position_um: self.sample_cytosolic_point(rng, 0.38),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.16,
                    aspect_ratio: 1.1,
                    lumen_ph: 5.5,
                    membrane_potential_mv: 12.0,
                });
                next_id += 1;
            }
            for _ in 0..6 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Peroxisome,
                    position_um: self.sample_cytosolic_point(rng, 0.35),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.12,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..55 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::RibosomePolysome,
                    position_um: self.sample_cytosolic_point(rng, 0.28),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.044,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            return;
        }

        if self.params.cell_type == CellType::CiliateParamecium {
            // 1. 10 Stage-Differentiated Digestive Vacuoles (DV-I -> DV-IV) along the cyclosis loop (PMC11839807)
            for i in 0..10 {
                let ang = (i as f32 / 10.0) * std::f32::consts::TAU;
                let pos = Vec3::new(7.4 * ang.cos(), 1.65 * ang.sin(), 0.55 * (ang * 2.0).cos());
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::FoodVacuolePhagosome,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.30..0.40),
                    aspect_ratio: 1.0,
                    lumen_ph: if i < 4 { 3.2 } else { 5.4 },
                    membrane_potential_mv: 15.0,
                });
                next_id += 1;
            }
            // 2. 20 Posterior-Enriched Birefringent Guanine / Purine Crystals (PMC11678095)
            for _ in 0..20 {
                let mut pos = self.sample_cytosolic_point(rng, 0.45);
                if pos.x > -1.0 {
                    pos.x = rng.gen_range(-10.2..-1.5);
                }
                let rot = Quat::from_euler(
                    glam::EulerRot::XYZ,
                    rng.gen_range(0.0..6.28),
                    rng.gen_range(0.0..6.28),
                    rng.gen_range(0.0..6.28),
                );
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::TriuretCrystalInclusion,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: rng.gen_range(0.12..0.16),
                    aspect_ratio: 1.5,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            // 3. Cortical & Endoplasmic Mitochondria (28), Acidosomes/Lysosomes (14), Peroxisomes (10), Sto4p Endosomes (12), & Ribosomes (65)
            for _ in 0..28 {
                let rot = Quat::from_euler(
                    glam::EulerRot::XYZ,
                    rng.gen_range(0.0..6.28),
                    rng.gen_range(0.0..6.28),
                    0.0,
                );
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Mitochondrion,
                    position_um: self.sample_cytosolic_point(rng, 0.48),
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: rng.gen_range(0.15..0.20),
                    aspect_ratio: 2.2,
                    lumen_ph: MITOCHONDRIA_MATRIX_PH,
                    membrane_potential_mv: 165.0,
                });
                next_id += 1;
            }
            for _ in 0..14 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Lysosome,
                    position_um: self.sample_cytosolic_point(rng, 0.42),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.12,
                    aspect_ratio: 1.0,
                    lumen_ph: 3.4,
                    membrane_potential_mv: 22.0,
                });
                next_id += 1;
            }
            for _ in 0..10 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Peroxisome,
                    position_um: self.sample_cytosolic_point(rng, 0.40),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.11,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..12 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Endosome,
                    position_um: self.sample_cytosolic_point(rng, 0.38),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.12,
                    aspect_ratio: 1.15,
                    lumen_ph: 6.1,
                    membrane_potential_mv: 10.0,
                });
                next_id += 1;
            }
            for _ in 0..65 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::RibosomePolysome,
                    position_um: self.sample_cytosolic_point(rng, 0.32),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.045,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            return;
        }

        if self.params.cell_type == CellType::MammalianNeuron {
            let out = self.morphology.neuron_outgrowth;
            let soma_cx = -4.2 * out;
            // 1. Somatodendritic & Axonal Mitochondria (stationary/saltatory in axon + perikaryon, PMC1415296)
            for i in 0..30 {
                let (pos, rot, r_um, ar) = if out > 0.3 && i < 10 {
                    (
                        Vec3::new(
                            1.5 + (i as f32) * 1.15 * out,
                            rng.gen_range(-0.18..0.18),
                            rng.gen_range(-0.18..0.18),
                        ),
                        Quat::IDENTITY,
                        0.13,
                        3.1,
                    )
                } else {
                    (
                        self.sample_cytosolic_point(rng, 0.48),
                        Quat::from_euler(
                            glam::EulerRot::XYZ,
                            rng.gen_range(0.0..6.28),
                            rng.gen_range(0.0..6.28),
                            0.0,
                        ),
                        rng.gen_range(0.18..0.24),
                        2.5,
                    )
                };
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Mitochondrion,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: r_um,
                    aspect_ratio: ar,
                    lumen_ph: MITOCHONDRIA_MATRIX_PH,
                    membrane_potential_mv: 168.0,
                });
                next_id += 1;
            }
            // 2. Soma-enriched Degradative Lysosomes (PMC6696943), Peroxisomes, & Signaling Endosomes
            for _ in 0..14 {
                let mut pos = self.sample_cytosolic_point(rng, 0.45);
                if out > 0.3 && pos.x > -0.6 {
                    pos.x = soma_cx + rng.gen_range(-2.8..2.2);
                }
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Lysosome,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.14,
                    aspect_ratio: 1.0,
                    lumen_ph: LYSOSOME_LUMEN_PH,
                    membrane_potential_mv: 20.0,
                });
                next_id += 1;
            }
            for _ in 0..10 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Peroxisome,
                    position_um: self.sample_cytosolic_point(rng, 0.42),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.12,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..12 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Endosome,
                    position_um: self.sample_cytosolic_point(rng, 0.35),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.13,
                    aspect_ratio: 1.1,
                    lumen_ph: 6.0,
                    membrane_potential_mv: 10.0,
                });
                next_id += 1;
            }
            // 3. Nissl Rosette Polysomes strictly excluded from the Axon Hillock / PAEZ (x < -0.5, PMC5410646)!
            for _ in 0..75 {
                let mut pos = self.sample_cytosolic_point(rng, 0.35);
                if out > 0.3 && pos.x > -0.6 {
                    pos.x = soma_cx + rng.gen_range(-3.6..2.4);
                }
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::RibosomePolysome,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.045,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            return;
        }

        if self.params.cell_type == CellType::ProtistAmoebaProteus {
            // 1. Holozoic Phagocytic Food Vacuoles digesting engulfed Chilomonas prey
            for _ in 0..8 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::FoodVacuolePhagosome,
                    position_um: self.sample_cytosolic_point(rng, 0.85),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.32..0.46),
                    aspect_ratio: 1.15,
                    lumen_ph: 5.1,
                    membrane_potential_mv: 18.0,
                });
                next_id += 1;
            }
            // 2. Birefringent Bipyramidal Triuret Cytoplasmic Crystals (PMC2275677)
            for _ in 0..26 {
                let rot = Quat::from_euler(
                    glam::EulerRot::XYZ,
                    rng.gen_range(0.0..6.28),
                    rng.gen_range(0.0..6.28),
                    rng.gen_range(0.0..6.28),
                );
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::TriuretCrystalInclusion,
                    position_um: self.sample_cytosolic_point(rng, 0.55),
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: rng.gen_range(0.11..0.16),
                    aspect_ratio: 1.55,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            // 3. Tubular-Cristae Amoebozoan Mitochondria (scaled representative of 3.4e5/cell, BNID 117328)
            for _ in 0..36 {
                let rot = Quat::from_euler(
                    glam::EulerRot::XYZ,
                    rng.gen_range(0.0..6.28),
                    rng.gen_range(0.0..6.28),
                    0.0,
                );
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Mitochondrion,
                    position_um: self.sample_cytosolic_point(rng, 0.65),
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: rng.gen_range(0.14..0.20),
                    aspect_ratio: 2.1,
                    lumen_ph: MITOCHONDRIA_MATRIX_PH,
                    membrane_potential_mv: 164.0,
                });
                next_id += 1;
            }
            // 4. Digestive Lysosomes, Peroxisomes, Pinocytic Endosomes & Cytosolic Polysomes
            for _ in 0..14 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Lysosome,
                    position_um: self.sample_cytosolic_point(rng, 0.55),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.13,
                    aspect_ratio: 1.0,
                    lumen_ph: LYSOSOME_LUMEN_PH,
                    membrane_potential_mv: 20.0,
                });
                next_id += 1;
            }
            for _ in 0..12 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Peroxisome,
                    position_um: self.sample_cytosolic_point(rng, 0.50),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.11,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..12 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Endosome,
                    position_um: self.sample_cytosolic_point(rng, 0.50),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.12,
                    aspect_ratio: 1.1,
                    lumen_ph: 6.0,
                    membrane_potential_mv: 10.0,
                });
                next_id += 1;
            }
            for _ in 0..75 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::RibosomePolysome,
                    position_um: self.sample_cytosolic_point(rng, 0.40),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.045,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            return;
        }

        if self.params.cell_type == CellType::FungalBuddingYeast {
            // 1. Slender cortical tubular Yeast Mitochondria (BNID 110469)
            for _ in 0..22 {
                let pos = self.sample_cytosolic_point(rng, 0.65);
                let rot = Quat::from_euler(
                    glam::EulerRot::XYZ,
                    rng.gen_range(0.0..6.28),
                    rng.gen_range(0.0..6.28),
                    0.0,
                );
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Mitochondrion,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: rng.gen_range(0.18..0.24),
                    aspect_ratio: 3.0,
                    lumen_ph: MITOCHONDRIA_MATRIX_PH,
                    membrane_potential_mv: 168.0,
                });
                next_id += 1;
            }

            // 2. Neutral Ergosterol-Ester & Triacylglycerol Lipid Droplets
            for _ in 0..14 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::LipidDropletErgosterol,
                    position_um: self.sample_cytosolic_point(rng, 0.55),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.18..0.25),
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }

            // 3. Yeast Peroxisomes, Endosomes/MVBs, & Dense Cytosolic 80S Ribosomes (~200,000 ribosomes/yeast cell!)
            for _ in 0..10 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Peroxisome,
                    position_um: self.sample_cytosolic_point(rng, 0.50),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.13,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..10 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Endosome,
                    position_um: self.sample_cytosolic_point(rng, 0.50),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.14,
                    aspect_ratio: 1.1,
                    lumen_ph: 6.0,
                    membrane_potential_mv: 10.0,
                });
                next_id += 1;
            }
            for _ in 0..80 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::RibosomePolysome,
                    position_um: self.sample_cytosolic_point(rng, 0.35),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.046,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            return;
        }

        if self.params.cell_type == CellType::PlantParenchyma {
            for _ in 0..26 {
                let pos = self.sample_cytosolic_point(rng, 0.85);
                let out_n = pos.normalize_or_zero();
                let rot = Quat::from_rotation_arc(Vec3::Y, if out_n.length_squared() > 1e-4 { out_n } else { Vec3::Y });
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Chloroplast,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: rng.gen_range(0.42..0.52),
                    aspect_ratio: 1.65,
                    lumen_ph: CHLOROPLAST_STROMA_PH,
                    membrane_potential_mv: 110.0,
                });
                next_id += 1;
            }
            for _ in 0..18 {
                let pos = self.sample_cytosolic_point(rng, 0.55);
                let rot = Quat::from_euler(
                    glam::EulerRot::XYZ,
                    rng.gen_range(0.0..6.28),
                    rng.gen_range(0.0..6.28),
                    0.0,
                );
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Mitochondrion,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: rng.gen_range(0.18..0.24),
                    aspect_ratio: 2.5,
                    lumen_ph: MITOCHONDRIA_MATRIX_PH,
                    membrane_potential_mv: 165.0,
                });
                next_id += 1;
            }
            for _ in 0..14 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Peroxisome,
                    position_um: self.sample_cytosolic_point(rng, 0.50),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.13..0.17),
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..10 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Endosome,
                    position_um: self.sample_cytosolic_point(rng, 0.45),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.14..0.18),
                    aspect_ratio: 1.1,
                    lumen_ph: 6.1,
                    membrane_potential_mv: 10.0,
                });
                next_id += 1;
            }
            for _ in 0..64 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::RibosomePolysome,
                    position_um: self.sample_cytosolic_point(rng, 0.35),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.045,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            return;
        }

        if self.params.cell_type == CellType::ImmuneLeukocyte {
            let sub = self.params.immune_subtype;
            let (n_mito, n_lyso, lyso_r, n_perox, n_endo, n_phago, n_ribo) = match sub {
                ImmuneCellSubtype::MastCell => (14usize, 48usize, (0.20_f32, 0.28_f32), 8usize, 8usize, 0usize, 55usize),
                ImmuneCellSubtype::Neutrophil | ImmuneCellSubtype::GranulocyteProgenitor => {
                    (14, 36, (0.14, 0.22), 10, 10, 6, 55)
                }
                ImmuneCellSubtype::Macrophage
                | ImmuneCellSubtype::MonocyteProgenitor
                | ImmuneCellSubtype::DendriticCell => (24, 24, (0.15, 0.21), 12, 16, 10, 65),
                ImmuneCellSubtype::CytotoxicTCell
                | ImmuneCellSubtype::NkCell
                | ImmuneCellSubtype::ProTCellNkProgenitor => (20, 22, (0.15, 0.21), 10, 12, 0, 60),
                ImmuneCellSubtype::PlasmaCell => (34, 14, (0.14, 0.19), 10, 14, 0, 105),
                ImmuneCellSubtype::HscStemProgenitor
                | ImmuneCellSubtype::CommonMyeloidProgenitor
                | ImmuneCellSubtype::CommonLymphoidProgenitor
                | ImmuneCellSubtype::ProBCellProgenitor
                | ImmuneCellSubtype::MemoryBCell => (22, 14, (0.14, 0.19), 10, 12, 0, 70),
            };
            for _ in 0..n_mito {
                let mut pos = self.sample_cytosolic_point(rng, 0.65);
                if sub == ImmuneCellSubtype::PlasmaCell && pos.x < -1.0 {
                    pos.x = pos.x.abs().max(0.8);
                    pos = crate::organelles::clamp_point_inside_cell(pos, &self.morphology, 0.55);
                }
                let rot = Quat::from_euler(
                    glam::EulerRot::XYZ,
                    rng.gen_range(0.0..std::f32::consts::TAU),
                    rng.gen_range(0.0..std::f32::consts::TAU),
                    rng.gen_range(0.0..std::f32::consts::TAU),
                );
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Mitochondrion,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: rng.gen_range(0.18..0.25),
                    aspect_ratio: rng.gen_range(2.2..3.0),
                    lumen_ph: MITOCHONDRIA_MATRIX_PH,
                    membrane_potential_mv: rng.gen_range(155.0..176.0),
                });
                next_id += 1;
            }
            for _ in 0..n_lyso {
                let mut pos = self.sample_cytosolic_point(rng, 0.45);
                if matches!(
                    sub,
                    ImmuneCellSubtype::CytotoxicTCell
                        | ImmuneCellSubtype::NkCell
                        | ImmuneCellSubtype::ProTCellNkProgenitor
                ) && pos.x < 0.0
                {
                    pos.x = pos.x.abs() * 0.85;
                    pos = crate::organelles::clamp_point_inside_cell(pos, &self.morphology, 0.40);
                }
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Lysosome,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(lyso_r.0..lyso_r.1),
                    aspect_ratio: 1.0,
                    lumen_ph: LYSOSOME_LUMEN_PH,
                    membrane_potential_mv: 22.0,
                });
                next_id += 1;
            }
            for _ in 0..n_phago {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::FoodVacuolePhagosome,
                    position_um: self.sample_cytosolic_point(rng, 0.55),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.28..0.44),
                    aspect_ratio: 1.05,
                    lumen_ph: 4.5,
                    membrane_potential_mv: 15.0,
                });
                next_id += 1;
            }
            for _ in 0..n_perox {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Peroxisome,
                    position_um: self.sample_cytosolic_point(rng, 0.45),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.11..0.16),
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..n_endo {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Endosome,
                    position_um: self.sample_cytosolic_point(rng, 0.45),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.13..0.18),
                    aspect_ratio: 1.15,
                    lumen_ph: 6.0,
                    membrane_potential_mv: 10.0,
                });
                next_id += 1;
            }
            for _ in 0..n_ribo {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::RibosomePolysome,
                    position_um: self.sample_cytosolic_point(rng, 0.35),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.045,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            return;
        }

        if self.params.cell_type == CellType::Erythrocyte {
            for _ in 0..42 {
                let pos = self.sample_cytosolic_point(rng, 0.42);
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::MotorCargoVesicle,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.14..0.20),
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            self.refresh_non_ribo_indices();
            return;
        }

        if self.params.cell_type == CellType::Platelet {
            for _ in 0..24 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::MotorCargoVesicle,
                    position_um: self.sample_cytosolic_point(rng, 0.36),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.13..0.21),
                    aspect_ratio: 1.0,
                    lumen_ph: 6.2,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..6 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Mitochondrion,
                    position_um: self.sample_cytosolic_point(rng, 0.45),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.16..0.21),
                    aspect_ratio: 2.2,
                    lumen_ph: MITOCHONDRIA_MATRIX_PH,
                    membrane_potential_mv: 158.0,
                });
                next_id += 1;
            }
            self.refresh_non_ribo_indices();
            return;
        }

        if self.params.cell_type.is_prokaryote() {
            let n_gran = if self.params.cell_type == CellType::Cyanobacterium { 14 } else { 10 };
            for _ in 0..n_gran {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::MotorCargoVesicle,
                    position_um: self.sample_cytosolic_point(rng, 0.40),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.15..0.24),
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..85 {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::RibosomePolysome,
                    position_um: self.sample_cytosolic_point(rng, 0.28),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.052,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            self.refresh_non_ribo_indices();
            return;
        }

        if matches!(
            self.params.cell_type,
            CellType::Osteocyte
                | CellType::SkeletalMyocyte
                | CellType::IntestinalEnterocyte
                | CellType::AlveolarPneumocyte
                | CellType::CnidarianCnidocyte
                | CellType::Photoreceptor
                | CellType::Cardiomyocyte
                | CellType::Spermatozoon
                | CellType::Hepatocyte
                | CellType::PancreaticBeta
                | CellType::InnerEarHairCell
                | CellType::Adipocyte
                | CellType::PlantGuardCell
                | CellType::MarineDiatom
                | CellType::Dinoflagellate
                | CellType::Euglena
                | CellType::HumanOocyte
                | CellType::ReptileOvum
        ) {
            let (n_mito, n_lyso, n_perox, n_endo, n_ribo, n_lipid) = match self.params.cell_type {
                CellType::Osteocyte => (20usize, 12usize, 12usize, 12usize, 70usize, 0usize),
                CellType::SkeletalMyocyte => (24, 8, 8, 8, 36, 0),
                CellType::IntestinalEnterocyte => (36, 14, 16, 18, 75, 18),
                CellType::AlveolarPneumocyte => (24, 12, 12, 14, 70, 14),
                CellType::CnidarianCnidocyte => (24, 12, 10, 12, 70, 0),
                CellType::Photoreceptor => (28, 8, 8, 12, 48, 0),
                CellType::Cardiomyocyte => (38, 10, 12, 12, 55, 12),
                // Mature spermatozoa pack all OXPHOS mitochondria into the midpiece helix (zero free head mitochondria)
                CellType::Spermatozoon => (0, 4, 3, 4, 18, 0),
                CellType::Hepatocyte => (42, 18, 28, 18, 85, 14),
                CellType::PancreaticBeta => (28, 14, 12, 34, 75, 0),
                CellType::InnerEarHairCell => (24, 10, 10, 12, 55, 0),
                CellType::Adipocyte => (34, 10, 10, 10, 50, 12),
                CellType::PlantGuardCell => (20, 0, 12, 10, 60, 0),
                CellType::MarineDiatom | CellType::Dinoflagellate | CellType::Euglena => (24, 10, 12, 12, 65, 8),
                CellType::HumanOocyte => (44, 12, 10, 16, 90, 16),
                CellType::ReptileOvum => (24, 8, 8, 10, 55, 12),
                _ => (32, 16, 16, 16, 90, 0),
            };
            if matches!(
                self.params.cell_type,
                CellType::PlantGuardCell | CellType::MarineDiatom | CellType::Dinoflagellate | CellType::Euglena
            ) {
                let chloro_margin = match self.params.cell_type {
                    CellType::PlantGuardCell | CellType::Dinoflagellate | CellType::MarineDiatom => 1.32,
                    _ => 0.85,
                };
                for _ in 0..8 {
                    let yaw = rng.gen_range(0.0..std::f32::consts::TAU);
                    let pitch = rng.gen_range(-0.32..0.32);
                    let roll = rng.gen_range(-0.32..0.32);
                    self.mobile_organelles.push(MobileOrganelle {
                        id: next_id,
                        kind: OrganelleKind::Chloroplast,
                        position_um: self.sample_cytosolic_point(rng, chloro_margin),
                        velocity_um_s: Vec3::ZERO,
                        orientation: Quat::from_euler(glam::EulerRot::YXZ, yaw, pitch, roll),
                        radius_um: 0.72,
                        aspect_ratio: 1.5,
                        lumen_ph: 7.4,
                        membrane_potential_mv: 120.0,
                    });
                    next_id += 1;
                }
            }
            for m_idx in 0..n_mito {
                let (pos, rot) = if self.params.cell_type == CellType::Photoreceptor && m_idx < 20 {
                    // Dense retinal rod inner-segment ellipsoid mitochondrial battery packed directly
                    // beneath the 9+0 connecting cilium (y in [-1.05, 1.55]), oriented axially along Y.
                    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
                    let u = (m_idx as f32 + 0.5) / 20.0;
                    let ang = m_idx as f32 * golden;
                    let ring_r = 0.95 + 1.95 * ((m_idx % 4) as f32 / 3.0);
                    let raw_p = Vec3::new(
                        ring_r * ang.cos(),
                        -0.95 + u * 2.45,
                        ring_r * 0.92 * ang.sin(),
                    );
                    let clamped_p = crate::organelles::clamp_point_inside_cell(
                        Vec3::new(
                            raw_p.x,
                            raw_p
                                .y
                                .min(crate::organelles::photoreceptor_inner_segment_ceiling_y() - 0.68),
                            raw_p.z,
                        ),
                        &self.morphology,
                        0.68,
                    );
                    let axial_rot = Quat::from_rotation_y(ang)
                        * Quat::from_rotation_z(
                            std::f32::consts::FRAC_PI_2 + rng.gen_range(-0.22..0.22),
                        );
                    (clamped_p, axial_rot)
                } else if matches!(
                    self.params.cell_type,
                    CellType::MarineDiatom | CellType::ReptileOvum
                ) {
                    let spawn_margin = if self.params.cell_type == CellType::MarineDiatom {
                        1.25
                    } else {
                        0.85
                    };
                    let p = self.sample_cytosolic_point(rng, spawn_margin);
                    let yaw = rng.gen_range(0.0..std::f32::consts::TAU);
                    let pitch = rng.gen_range(-0.18..0.18);
                    let roll = rng.gen_range(-0.18..0.18);
                    (p, Quat::from_euler(glam::EulerRot::YXZ, yaw, pitch, roll))
                } else {
                    let spawn_margin = match self.params.cell_type {
                        CellType::Photoreceptor => 1.15,
                        CellType::PlantGuardCell | CellType::Dinoflagellate => 1.18,
                        _ => 0.65,
                    };
                    (
                        self.sample_cytosolic_point(rng, spawn_margin),
                        Quat::from_euler(
                            glam::EulerRot::XYZ,
                            rng.gen_range(0.0..std::f32::consts::TAU),
                            rng.gen_range(0.0..std::f32::consts::TAU),
                            rng.gen_range(0.0..std::f32::consts::TAU),
                        ),
                    )
                };
                let (mito_r, mito_ar) = if self.params.cell_type == CellType::ReptileOvum {
                    (rng.gen_range(0.16..0.21), rng.gen_range(2.0..2.6))
                } else {
                    (rng.gen_range(0.20..0.28), rng.gen_range(2.4..3.3))
                };
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Mitochondrion,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: rot,
                    radius_um: mito_r,
                    aspect_ratio: mito_ar,
                    lumen_ph: MITOCHONDRIA_MATRIX_PH,
                    membrane_potential_mv: rng.gen_range(154.0..178.0),
                });
                next_id += 1;
            }
            for _ in 0..n_lipid {
                let mut pos = self.sample_cytosolic_point(rng, 0.55);
                if self.params.cell_type == CellType::AlveolarPneumocyte && pos.y < 0.2 {
                    pos.y = pos.y.abs().clamp(0.4, 3.8);
                    pos = crate::organelles::clamp_point_inside_cell(pos, &self.morphology, 0.55);
                }
                let r = if self.params.cell_type == CellType::AlveolarPneumocyte {
                    rng.gen_range(0.25..0.38)
                } else {
                    rng.gen_range(0.16..0.28)
                };
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::LipidDropletErgosterol,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: r,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..n_lyso {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Lysosome,
                    position_um: self.sample_cytosolic_point(rng, 0.50),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.14..0.20),
                    aspect_ratio: 1.0,
                    lumen_ph: LYSOSOME_LUMEN_PH,
                    membrane_potential_mv: 20.0,
                });
                next_id += 1;
            }
            for _ in 0..n_perox {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Peroxisome,
                    position_um: self.sample_cytosolic_point(rng, 0.45),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.12..0.18),
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            for _ in 0..n_endo {
                let mut pos = self.sample_cytosolic_point(rng, 0.48);
                if self.params.cell_type == CellType::IntestinalEnterocyte && pos.y < 1.0 {
                    let ceil_y = crate::organelles::enterocyte_apical_organelle_ceiling_y(
                        &self.morphology,
                    ) - 0.55;
                    pos.y = rng.gen_range(1.4..ceil_y.max(2.0));
                    pos = crate::organelles::clamp_point_inside_cell(pos, &self.morphology, 0.48);
                }
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::Endosome,
                    position_um: pos,
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: rng.gen_range(0.14..0.20),
                    aspect_ratio: 1.15,
                    lumen_ph: 6.0,
                    membrane_potential_mv: 10.0,
                });
                next_id += 1;
            }
            for _ in 0..n_ribo {
                self.mobile_organelles.push(MobileOrganelle {
                    id: next_id,
                    kind: OrganelleKind::RibosomePolysome,
                    position_um: self.sample_cytosolic_point(rng, 0.35),
                    velocity_um_s: Vec3::ZERO,
                    orientation: Quat::IDENTITY,
                    radius_um: 0.046,
                    aspect_ratio: 1.0,
                    lumen_ph: CYTOSOL_PH,
                    membrane_potential_mv: 0.0,
                });
                next_id += 1;
            }
            self.refresh_non_ribo_indices();
            return;
        }

        for _ in 0..32 {
            let pos = self.sample_cytosolic_point(rng, 0.72);
            let rot = Quat::from_euler(
                glam::EulerRot::XYZ,
                rng.gen_range(0.0..std::f32::consts::TAU),
                rng.gen_range(0.0..std::f32::consts::TAU),
                rng.gen_range(0.0..std::f32::consts::TAU),
            );
            self.mobile_organelles.push(MobileOrganelle {
                id: next_id,
                kind: OrganelleKind::Mitochondrion,
                position_um: pos,
                velocity_um_s: Vec3::ZERO,
                orientation: rot,
                radius_um: rng.gen_range(0.21..0.29),
                aspect_ratio: rng.gen_range(2.6..3.5),
                lumen_ph: MITOCHONDRIA_MATRIX_PH,
                membrane_potential_mv: rng.gen_range(152.0..176.0),
            });
            next_id += 1;
        }
        for _ in 0..16 {
            self.mobile_organelles.push(MobileOrganelle {
                id: next_id,
                kind: OrganelleKind::Lysosome,
                position_um: self.sample_cytosolic_point(rng, 0.55),
                velocity_um_s: Vec3::ZERO,
                orientation: Quat::IDENTITY,
                radius_um: rng.gen_range(0.14..0.20),
                aspect_ratio: 1.0,
                lumen_ph: LYSOSOME_LUMEN_PH,
                membrane_potential_mv: 20.0,
            });
            next_id += 1;
        }
        for _ in 0..16 {
            self.mobile_organelles.push(MobileOrganelle {
                id: next_id,
                kind: OrganelleKind::Peroxisome,
                position_um: self.sample_cytosolic_point(rng, 0.55),
                velocity_um_s: Vec3::ZERO,
                orientation: Quat::IDENTITY,
                radius_um: rng.gen_range(0.12..0.18),
                aspect_ratio: 1.0,
                lumen_ph: CYTOSOL_PH,
                membrane_potential_mv: 0.0,
            });
            next_id += 1;
        }
        for _ in 0..16 {
            let mut pos = self.sample_cytosolic_point(rng, 0.55);
            if pos.length() < 6.0 {
                pos = pos.normalize_or_zero() * rng.gen_range(6.4..8.6);
            }
            self.mobile_organelles.push(MobileOrganelle {
                id: next_id,
                kind: OrganelleKind::Endosome,
                position_um: pos,
                velocity_um_s: Vec3::ZERO,
                orientation: Quat::IDENTITY,
                radius_um: rng.gen_range(0.14..0.20),
                aspect_ratio: 1.15,
                lumen_ph: 6.0,
                membrane_potential_mv: 10.0,
            });
            next_id += 1;
        }
        for _ in 0..90 {
            self.mobile_organelles.push(MobileOrganelle {
                id: next_id,
                kind: OrganelleKind::RibosomePolysome,
                position_um: self.sample_cytosolic_point(rng, 0.40),
                velocity_um_s: Vec3::ZERO,
                orientation: Quat::IDENTITY,
                radius_um: 0.046,
                aspect_ratio: 1.0,
                lumen_ph: CYTOSOL_PH,
                membrane_potential_mv: 0.0,
            });
            next_id += 1;
        }
        self.refresh_non_ribo_indices();
    }

    pub fn refresh_non_ribo_indices(&mut self) {
        self.non_ribo_indices.clear();
        for (i, org) in self.mobile_organelles.iter().enumerate() {
            if org.kind != OrganelleKind::RibosomePolysome {
                self.non_ribo_indices.push(i);
            }
        }
    }

    fn populate_motor_vesicles(&mut self, rng: &mut ChaCha8Rng) {
        self.motor_vesicles.clear();
        if self.microtubules.is_empty()
            || self.params.cell_type.is_anucleate()
            || self.params.cell_type.is_prokaryote()
        {
            return;
        }
        let n_tracks = self.microtubules.len().max(1);
        let ves_count = match self.params.cell_type {
            CellType::Spermatozoon => 12u32,
            CellType::ReptileOvum => 16u32,
            _ => 48u32,
        };
        for id in 0..ves_count {
            let track_index = (id as usize) % n_tracks;
            let track_s = rng.gen_range(0.06..0.94);
            let polarity = match self.params.cell_type {
                CellType::ProtistAmoebaProteus => MotorPolarity::AmoebaSolGelStream,
                CellType::FungalBuddingYeast => MotorPolarity::YeastMyo2Polarized,
                CellType::PlantParenchyma | CellType::PlantGuardCell => {
                    if id % 3 != 0 {
                        MotorPolarity::MyosinXiCyclosis
                    } else {
                        MotorPolarity::Kinesin1PlusEnd
                    }
                }
                _ => {
                    if id % 2 == 0 {
                        MotorPolarity::Kinesin1PlusEnd
                    } else {
                        MotorPolarity::DyneinMinusEnd
                    }
                }
            };
            let pos = if !self.microtubules.is_empty() {
                self.microtubules[track_index]
                    .sample_point_and_tangent(track_s)
                    .0
            } else {
                Vec3::ZERO
            };
            self.motor_vesicles.push(MotorCargoVesicle {
                id,
                polarity,
                track_index,
                track_s,
                position_um: pos,
                velocity_um_s: Vec3::ZERO,
                radius_um: rng.gen_range(0.09..0.12),
            });
        }
    }

    fn populate_streamline_seeds(&mut self) {
        self.streamline_seeds.clear();
        match self.params.cell_type {
            CellType::ApicomplexanTachyzoite => {
                for ix in [-6.5_f32, -3.0, 0.5, 4.0, 7.5] {
                    let (sy, _) = crate::organelles::apicomplexan_spine_and_radius(ix, &self.morphology);
                    self.streamline_seeds.push(Vec3::new(ix, sy, 0.0));
                }
            }
            CellType::CiliateParamecium => {
                for ix in [-9.0_f32, -5.0, -1.0, 3.0, 7.0, 10.0] {
                    for iy in [-1.5_f32, 1.5] {
                        self.streamline_seeds.push(Vec3::new(ix, iy, 0.0));
                    }
                }
            }
            CellType::MammalianNeuron => {
                for ix in [-6.5_f32, -3.5, 0.5, 4.5, 8.5, 11.5] {
                    for iy in [-0.35_f32, 0.35] {
                        self.streamline_seeds.push(Vec3::new(ix, iy, 0.0));
                    }
                }
            }
            CellType::ProtistAmoebaProteus => {
                for ix in [-4.5_f32, -1.5, 1.5, 4.5] {
                    for iy in [-0.55_f32, 0.0, 0.55] {
                        for iz in [-2.2_f32, 0.0, 2.2] {
                            self.streamline_seeds.push(Vec3::new(ix, iy, iz));
                        }
                    }
                }
            }
            CellType::FungalBuddingYeast => {
                for ix in [-8.0_f32, -4.5, -1.0, 2.5, 5.8] {
                    for iy in [-3.5_f32, 0.0, 3.5] {
                        for iz in [-2.8_f32, 2.8] {
                            self.streamline_seeds.push(Vec3::new(ix, iy, iz));
                        }
                    }
                }
            }
            CellType::PlantParenchyma => {
                for ix in [-8.2_f32, -4.0, 0.0, 4.0, 8.2] {
                    for iy in [-6.8_f32, 6.8] {
                        for iz in [-5.0_f32, 0.0, 5.0] {
                            self.streamline_seeds.push(Vec3::new(ix, iy, iz));
                        }
                    }
                }
            }
            CellType::AnimalSomatic
            | CellType::AnimalMeiosis
            | CellType::ImmuneLeukocyte
            | CellType::AlveolarPneumocyte => {
                for ix in [-6.5_f32, -3.2, 0.0, 3.2, 6.5] {
                    for iy in [-5.5_f32, -2.5, 2.5, 5.5] {
                        for iz in [-4.5_f32, 0.0, 4.5] {
                            let p = Vec3::new(ix, iy, iz);
                            if p.length() > 3.8 && p.length() < 9.2 {
                                self.streamline_seeds.push(p);
                            }
                        }
                    }
                }
            }
            CellType::Osteocyte => {
                for ix in [-4.2_f32, -1.8, 1.8, 4.2] {
                    for iy in [-2.0_f32, 0.0, 2.0] {
                        for iz in [-2.0_f32, 2.0] {
                            let p = Vec3::new(ix, iy, iz);
                            if p.length() > 2.6 {
                                self.streamline_seeds.push(p);
                            }
                        }
                    }
                }
            }
            CellType::SkeletalMyocyte => {
                for ix in [-10.0_f32, -6.0, -2.0, 2.0, 6.0, 10.0] {
                    for iy in [-1.8_f32, 0.0, 1.8] {
                        for iz in [-1.8_f32, 1.8] {
                            self.streamline_seeds.push(Vec3::new(ix, iy, iz));
                        }
                    }
                }
            }
            CellType::IntestinalEnterocyte => {
                for ix in [-3.0_f32, 0.0, 3.0] {
                    for iy in [-2.0_f32, 1.5, 4.8, 6.8] {
                        for iz in [-2.6_f32, 0.0, 2.6] {
                            self.streamline_seeds.push(Vec3::new(ix, iy, iz));
                        }
                    }
                }
            }
            CellType::CnidarianCnidocyte => {
                for ix in [-3.6_f32, 3.6] {
                    for iy in [-4.5_f32, -1.5, 2.0, 4.5] {
                        for iz in [-3.0_f32, 0.0, 3.0] {
                            self.streamline_seeds.push(Vec3::new(ix, iy, iz));
                        }
                    }
                }
            }
            CellType::Erythrocyte => {
                for i in 0..12 {
                    let ang = i as f32 * std::f32::consts::TAU / 12.0;
                    for r in [2.6_f32, 4.4] {
                        self.streamline_seeds
                            .push(Vec3::new(r * ang.cos(), 0.0, r * ang.sin()));
                    }
                }
            }
            CellType::Photoreceptor
            | CellType::Cardiomyocyte
            | CellType::Spermatozoon
            | CellType::Hepatocyte
            | CellType::PancreaticBeta
            | CellType::InnerEarHairCell
            | CellType::Adipocyte
            | CellType::Platelet
            | CellType::Bacterium
            | CellType::Cyanobacterium
            | CellType::Archaeon
            | CellType::PlantGuardCell
            | CellType::MarineDiatom
            | CellType::Dinoflagellate
            | CellType::Euglena
            | CellType::HumanOocyte
            | CellType::ReptileOvum => {
                if self.params.cell_type == CellType::ReptileOvum {
                    for ix in [-2.6_f32, 0.0, 2.6] {
                        for iz in [-2.2_f32, 0.0, 2.2] {
                            for iy in [8.25_f32, 9.05] {
                                self.streamline_seeds.push(Vec3::new(ix, iy, iz));
                            }
                        }
                    }
                } else {
                    let hx = (self.morphology.half_axis_x_um * 0.72).max(3.2);
                    let hy = (self.morphology.radius_yz_um * 0.72).max(2.0);
                    let hz = (self.morphology.radius_yz_um * 0.58).max(1.8);
                    for ix in [-1.0_f32, 0.0, 1.0] {
                        for iy in [-1.0_f32, 0.0, 1.0] {
                            for iz in [-1.0_f32, 0.0, 1.0] {
                                self.streamline_seeds.push(Vec3::new(ix * hx, iy * hy, iz * hz));
                            }
                        }
                    }
                }
            }
        }
        let vacs = active_plant_vacuoles(&self.morphology);
        let nucs = active_nuclei_spheres(&self.morphology, BASELINE_NUCLEUS_RADIUS_UM);
        let ct = self.params.cell_type;
        let morph = self.morphology;
        let yolk_r = 8.4 + 0.65 * self.params.turgor_pressure_mpa;
        self.streamline_seeds.retain(|&p| {
            if cell_envelope_sdf_only(p, &morph, None) >= -0.45 {
                return false;
            }
            if nucs.iter().any(|&(nc, nr)| p.distance(nc) <= nr + 0.35) {
                return false;
            }
            if vacs.iter().any(|&(vc, vr)| vacuole_sdf_and_normal(p, vc, vr, &morph).0 <= 0.25) {
                return false;
            }
            if ct == CellType::Adipocyte
                && morph.protoplast_turgor_scale < 0.85
                && p.distance(Vec3::new(1.35, 0.0, 0.0)) <= 5.85
            {
                return false;
            }
            if ct == CellType::ReptileOvum && p.distance(Vec3::new(0.0, -0.7, 0.0)) <= yolk_r + 0.25 {
                return false;
            }
            if ct == CellType::CnidarianCnidocyte
                && crate::organelles::cnidocyte_nematocyst_sdf_and_normal(p, &morph).0 <= 0.25
            {
                return false;
            }
            true
        });
    }

    /// Confine all mobile organelles and motor cargo vesicles inside the active cell envelope
    /// (and outside plant vacuoles / nuclei) immediately after morphological stage transitions.
    pub fn clamp_populations_inside_envelope(&mut self) {
        let morph = self.morphology;
        let local_lobes = (morph.cell_type == CellType::ProtistAmoebaProteus)
            .then(|| amoeba_dynamic_lobes(&morph));
        let lobes_ref = local_lobes.as_ref();
        let nuclei = active_nuclei_spheres(&morph, BASELINE_NUCLEUS_RADIUS_UM);
        let vacuoles = active_plant_vacuoles(&morph);

        for org in &mut self.mobile_organelles {
            let margin = Self::organelle_wall_margin(org, &morph);
            for &(nuc_c, nuc_r) in &nuclei {
                let er_shell = if org.kind == OrganelleKind::RibosomePolysome {
                    nuc_r + 0.25
                } else {
                    nuc_r + 0.65
                };
                let d_vec = org.position_um - nuc_c;
                let dist = d_vec.length();
                if dist < er_shell + org.radius_um {
                    let dir = if dist > 1e-4 { d_vec / dist } else { Vec3::Y };
                    org.position_um = nuc_c + dir * (er_shell + org.radius_um);
                }
            }
            if matches!(
                morph.cell_type,
                CellType::PlantParenchyma
                    | CellType::PlantGuardCell
                    | CellType::FungalBuddingYeast
                    | CellType::ProtistAmoebaProteus
                    | CellType::CiliateParamecium
            ) {
                let v_min_pad = (org.radius_um * 0.85 + 0.14).min(0.75);
                for &(vac_c, vac_r) in &vacuoles {
                    let (v_sdf, v_n) = vacuole_sdf_and_normal(org.position_um, vac_c, vac_r, &morph);
                    if v_sdf < v_min_pad {
                        org.position_um += v_n * (v_min_pad - v_sdf);
                    }
                }
            }
            if morph.cell_type == CellType::Adipocyte && morph.protoplast_turgor_scale < 0.85 {
                let drop_c = Vec3::new(1.35, 0.0, 0.0);
                let min_d = 5.65 + org.radius_um + 0.14;
                let delta = org.position_um - drop_c;
                let d = delta.length();
                if d < min_d {
                    let dir = if d > 1e-4 { delta / d } else { -Vec3::X };
                    org.position_um = drop_c + dir * min_d;
                }
            }
            if morph.cell_type == CellType::SkeletalMyocyte {
                for &(fy, fz) in &[(2.15_f32, -1.65_f32), (-2.15_f32, -1.65_f32), (0.0_f32, 2.05_f32)] {
                    let dy = org.position_um.y - fy;
                    let dz = org.position_um.z - fz;
                    let d = (dy * dy + dz * dz).sqrt();
                    let min_r = 1.12 + org.radius_um * 0.65;
                    if d < min_r {
                        let (ny, nz) = if d > 1e-4 { (dy / d, dz / d) } else { (0.0, 1.0) };
                        org.position_um.y = fy + ny * min_r;
                        org.position_um.z = fz + nz * min_r;
                    }
                }
            }
            if morph.cell_type == CellType::Spermatozoon && org.position_um.x < -0.65 {
                org.position_um.x = -0.65;
            }
            if morph.cell_type == CellType::CnidarianCnidocyte {
                let c_min_pad = (org.radius_um * org.aspect_ratio.cbrt() + 0.14).min(0.65);
                let (c_sdf, c_n) =
                    crate::organelles::cnidocyte_nematocyst_sdf_and_normal(org.position_um, &morph);
                if c_sdf < c_min_pad {
                    org.position_um += c_n * (c_min_pad - c_sdf);
                }
            }
            if morph.cell_type == CellType::IntestinalEnterocyte {
                let ceil =
                    crate::organelles::enterocyte_apical_organelle_ceiling_y(&morph) - org.radius_um;
                if org.position_um.y > ceil {
                    org.position_um.y = ceil;
                }
            }
            if morph.cell_type == CellType::Photoreceptor {
                let ceil =
                    crate::organelles::photoreceptor_inner_segment_ceiling_y() - org.radius_um;
                if org.position_um.y > ceil {
                    org.position_um.y = ceil;
                }
                if org.kind == OrganelleKind::Mitochondrion && org.id <= 20 && org.position_um.y < -1.15 {
                    org.position_um.y = -1.15;
                }
            }
            if morph.cell_type == CellType::ReptileOvum {
                org.position_um = Self::confine_reptile_ovum_blastodisc(
                    org.position_um,
                    org,
                    self.params.turgor_pressure_mpa,
                );
            }
            org.position_um =
                clamp_point_inside_cell_cached(org.position_um, &morph, lobes_ref, margin * 0.92);
        }

        let n_tracks = self.microtubules.len();
        if n_tracks > 0 {
            for mv in &mut self.motor_vesicles {
                mv.track_index %= n_tracks;
                let (pos, _) = self.microtubules[mv.track_index].sample_point_and_tangent(mv.track_s);
                mv.position_um =
                    clamp_point_inside_cell_cached(pos, &morph, lobes_ref, (mv.radius_um + 0.16).max(0.24));
            }
        }
    }

    /// Ensures balanced ~50/50 inheritance of mobile organelles across left and right daughter cells
    /// during bipolar Anaphase/Cytokinesis/FinalCytokinesis transitions.
    fn partition_organelles_for_bipolar_division(&mut self) {
        let morph = self.morphology;
        if morph.cell_type == CellType::AnimalMeiosis || morph.cell_type == CellType::ApicomplexanTachyzoite {
            return;
        }
        let target_x = if morph.abscission_complete {
            morph.daughter_separation_um.max(6.8)
        } else if morph.twin_daughter_nuclei || morph.furrow_pinch > 0.35 {
            let max_anchor_x = (morph.half_axis_x_um * 0.58).max(1.2);
            (morph.centrosome_pole_x_um * 0.62).clamp(3.2_f32.min(max_anchor_x), max_anchor_x)
        } else {
            return;
        };
        let mut non_ribo_idx = 0usize;
        for org in &mut self.mobile_organelles {
            let sign = if org.kind == OrganelleKind::RibosomePolysome {
                if org.id % 2 == 0 { -1.0_f32 } else { 1.0_f32 }
            } else {
                let s = if non_ribo_idx % 2 == 0 { -1.0_f32 } else { 1.0_f32 };
                non_ribo_idx += 1;
                s
            };
            if org.position_um.x * sign < 0.8 || morph.abscission_complete {
                let offset = (org.position_um.x.abs() * 0.32).clamp(0.4, 2.8);
                org.position_um.x = sign * (target_x + if org.id % 3 == 0 { -offset } else { offset * 0.5 });
            }
        }
        self.clamp_populations_inside_envelope();
    }

    #[inline]
    fn confine_reptile_ovum_blastodisc(
        mut pos: Vec3,
        org: &MobileOrganelle,
        turgor_pressure_mpa: f32,
    ) -> Vec3 {
        let yolk_c = Vec3::new(0.0, -0.7, 0.0);
        let yolk_r = 8.4 + 0.65 * turgor_pressure_mpa;
        let min_d = yolk_r + (org.radius_um * 1.15 + 0.14).min(0.42);
        let delta = pos - yolk_c;
        let dist = delta.length();
        let mut dir = if dist > 1e-4 { delta / dist } else { Vec3::Y };
        const CAP_COS: f32 = 0.905;
        let needs_cap = dir.y < CAP_COS;
        if needs_cap {
            let horiz = Vec3::new(dir.x, 0.0, dir.z);
            let h_dir = horiz.normalize_or(Vec3::X);
            let max_h = (1.0 - CAP_COS * CAP_COS).sqrt();
            dir = (h_dir * max_h + Vec3::Y * CAP_COS).normalize();
        }
        if dist < min_d || needs_cap {
            pos = yolk_c + dir * dist.max(min_d);
        }
        // Confine strictly inside the apical cytoplasmic blastodisc meniscus ellipsoid
        // (rendered at center (0, 8.55, 0), radii (4.55, 1.15, 4.35)) accounting for horizontal organelle half-extent.
        let r_xz_pad = (org.radius_um * org.aspect_ratio.min(2.6) + 0.10).min(0.82);
        let r_y_pad = (org.radius_um * 1.12 + 0.08).min(0.32);
        let disc_c = Vec3::new(0.0, 8.58, 0.0);
        let disc_r = Vec3::new(
            (4.48 - r_xz_pad).max(1.8),
            (1.06 - r_y_pad).max(0.42),
            (4.28 - r_xz_pad).max(1.8),
        );
        let q = (pos - disc_c) / disc_r;
        let q_len = q.length();
        if q_len > 1.0 {
            pos = disc_c + (q / q_len) * disc_r;
        }
        // Final yolk-clearance guarantee without exceeding the blastodisc roof
        let post_delta = pos - yolk_c;
        let post_dist = post_delta.length();
        if post_dist < min_d {
            let post_dir = if post_dist > 1e-4 {
                post_delta / post_dist
            } else {
                Vec3::Y
            };
            pos = yolk_c + post_dir * min_d;
            let q2 = (pos - disc_c) / disc_r;
            if q2.y > 1.0 {
                pos.y = disc_c.y + disc_r.y;
            }
        }
        pos
    }

    #[inline]
    fn organelle_wall_margin(org: &MobileOrganelle, morph: &CycleMorphology) -> f32 {
        if morph.cell_type == CellType::MammalianNeuron && org.position_um.x > 0.5 {
            (org.radius_um * 0.65).min(0.28)
        } else if morph.cell_type == CellType::ProtistAmoebaProteus {
            (org.radius_um * org.aspect_ratio.sqrt() + 0.14).min(0.95)
        } else if morph.cell_type == CellType::MarineDiatom {
            (org.radius_um * org.aspect_ratio * 1.15 + 0.42).min(1.85)
        } else if morph.cell_type == CellType::ReptileOvum {
            (org.radius_um * org.aspect_ratio.min(2.6) * 0.95 + 0.34).min(1.22)
        } else if matches!(
            morph.cell_type,
            CellType::Photoreceptor
                | CellType::PlantGuardCell
                | CellType::Dinoflagellate
                | CellType::Cardiomyocyte
                | CellType::Euglena
                | CellType::Osteocyte
                | CellType::Platelet
                | CellType::Spermatozoon
                | CellType::AlveolarPneumocyte
        ) {
            match org.kind {
                OrganelleKind::Mitochondrion => {
                    // Preserve full pole clearance along the organelle's major axis so neither tip pierces the wall
                    (org.radius_um * org.aspect_ratio * 1.12 + 0.24).min(1.38)
                }
                OrganelleKind::Chloroplast => {
                    (org.radius_um * org.aspect_ratio * 1.12 + 0.26).min(1.52)
                }
                _ => org.radius_um * org.aspect_ratio.sqrt() + 0.30,
            }
        } else {
            org.radius_um * org.aspect_ratio.sqrt() + 0.30
        }
    }

    pub fn set_cell_cycle_stage(&mut self, stage: CellCycleStage) {
        self.cycle.set_stage(stage);
        self.morphology = self.cycle.evaluate_morphology(
            self.params.cell_type,
            BASELINE_CELL_RADIUS_UM,
            self.params.turgor_pressure_mpa,
        );
        self.morphology.apply_immune_subtype(self.params.immune_subtype);
        self.sync_cnidocyte_trigger_morphology();
        self.update_chromosomes();
        self.last_mt_cache_key = None;
        self.rebuild_microtubule_network();
        self.populate_streamline_seeds();
        self.partition_organelles_for_bipolar_division();
        self.clamp_populations_inside_envelope();
    }

    pub fn step_physics(&mut self, raw_dt_s: f32) {
        if self.params.paused {
            return;
        }
        let t_start = Instant::now();
        let dt = (raw_dt_s * self.params.time_scale).clamp(0.001, 0.10);
        self.sim_time_s += dt as f64;
        self.step_count += 1;
        if self.cnidocyte_triggered {
            self.cnidocyte_trigger_elapsed_s += raw_dt_s.clamp(0.002, 0.08);
        }

        self.cycle.step(dt, self.params.atp_mm);
        self.morphology = self.cycle.evaluate_morphology(
            self.params.cell_type,
            BASELINE_CELL_RADIUS_UM,
            self.params.turgor_pressure_mpa,
        );
        self.morphology.apply_immune_subtype(self.params.immune_subtype);
        self.morphology.motility_time_s = self.sim_time_s as f32;
        self.sync_cnidocyte_trigger_morphology();
        let amoeba_rate = if self.morphology.motility_active {
            if self.cycle.furrow_inhibitor_active { 0.25 } else { 4.2 }
        } else {
            2.4
        };
        self.morphology.amoeba_motility_time_s = (self.sim_time_s * amoeba_rate) as f32;
        self.update_chromosomes();

        let mt_key = (
            self.params.cell_type,
            match self.cycle.current_stage() {
                CellCycleStage::Environment => -3,
                CellCycleStage::Movement => -2,
                CellCycleStage::G0Quiescence => -1,
                _ => (self.morphology.phi * 500.0) as i32,
            },
            self.cycle.nocodazole_active || self.cycle.furrow_inhibitor_active,
            (self.params.turgor_pressure_mpa * 200.0) as i32,
            if self.params.cell_type == CellType::ProtistAmoebaProteus {
                (self.morphology.amoeba_motility_time_s * 12.0) as i32
            } else {
                0
            },
        );
        if self.last_mt_cache_key != Some(mt_key) || self.microtubules.is_empty() {
            self.rebuild_microtubule_network();
            self.last_mt_cache_key = Some(mt_key);
        }

        let nuclei = active_nuclei_spheres(&self.morphology, BASELINE_NUCLEUS_RADIUS_UM);
        let vacuoles = active_plant_vacuoles(&self.morphology);
        let solve_fluid_this_step =
            self.step_count <= 2 || self.step_count % self.perf_profile.fluid_solve_interval() == 0;
        if solve_fluid_this_step {
            self.fluid
                .prepare_step(&self.morphology, &nuclei, self.params.atp_mm);
        }

        let mm_factor = self.params.atp_mm / (MOTOR_ATP_KM_MM + self.params.atp_mm.max(0.0));
        let q10_factor = q10_thermal_factor(self.params.temperature_k);
        let mt_active = !self.cycle.nocodazole_active && !self.microtubules.is_empty();
        let n_tracks = self.microtubules.len().max(1);
        let api_glideo_paralyzed = self.params.cell_type == CellType::ApicomplexanTachyzoite
            && self.cycle.furrow_inhibitor_active;

        for mv in &mut self.motor_vesicles {
            mv.track_index %= n_tracks;
            if mt_active {
                let track = &self.microtubules[mv.track_index];
                let (v_base, dir_sign, stall_pn) = match mv.polarity {
                    MotorPolarity::Kinesin1PlusEnd => {
                        let vmax = match self.params.cell_type {
                            CellType::MammalianNeuron => AXONAL_KINESIN_VMAX_UM_PER_S,
                            CellType::CiliateParamecium => PARAMECIUM_CYCLOSIS_VMAX_UM_PER_S,
                            CellType::ApicomplexanTachyzoite => {
                                if api_glideo_paralyzed {
                                    0.0
                                } else {
                                    APICOMPLEXAN_MYOA_GLIDE_UM_PER_S
                                }
                            }
                            _ => KINESIN1_VMAX_UM_PER_S,
                        };
                        (vmax * mm_factor * q10_factor, 1.0_f32, KINESIN1_STALL_FORCE_PN)
                    }
                    MotorPolarity::DyneinMinusEnd => {
                        let vmax = if self.params.cell_type == CellType::MammalianNeuron {
                            AXONAL_DYNEIN_VMAX_UM_PER_S
                        } else {
                            DYNEIN_VMAX_UM_PER_S
                        };
                        (vmax * mm_factor * q10_factor, -1.0_f32, DYNEIN_TEAM_FORCE_PN)
                    }
                    MotorPolarity::MyosinXiCyclosis => (
                        MYOSIN_XI_VMAX_UM_PER_S * 0.25 * mm_factor * q10_factor,
                        1.0_f32,
                        MYOSIN_XI_FORCE_PN * 4.0,
                    ),
                    MotorPolarity::YeastMyo2Polarized => (
                        YEAST_MYO2_VMAX_UM_PER_S * 0.42 * mm_factor * q10_factor,
                        1.0_f32,
                        4.5_f32,
                    ),
                    MotorPolarity::AmoebaSolGelStream => (
                        AMOEBA_FOUNTAIN_VMAX_UM_PER_S * 0.32 * mm_factor * q10_factor,
                        1.0_f32,
                        4.0_f32,
                    ),
                };
                let drag_z = stokes_drag_zeta(
                    self.params.cytosol_viscosity_cp,
                    self.params.crowding_fraction,
                    mv.radius_um,
                );
                let load_factor = (1.0 - (drag_z * v_base) / stall_pn.max(0.5)).clamp(0.18, 1.0);
                let speed_um_s = v_base * load_factor;
                let ds = (speed_um_s * 0.55 * dt) / track.length_um.max(0.6);
                mv.track_s += dir_sign * ds;

                if mv.track_s > 0.98 {
                    mv.track_s = 0.06;
                    mv.track_index = (mv.track_index + 1) % n_tracks;
                } else if mv.track_s < 0.04 {
                    mv.track_s = 0.94;
                    mv.track_index = (mv.track_index + 1) % n_tracks;
                }

                let (pos, tangent) =
                    self.microtubules[mv.track_index].sample_point_and_tangent(mv.track_s);
                let vel = tangent * (dir_sign * speed_um_s);
                let min_mv_pad = (mv.radius_um + 0.14).max(0.22);
                mv.position_um = if cell_envelope_sdf_only(pos, &self.morphology, None) > -min_mv_pad {
                    clamp_point_inside_cell_cached(pos, &self.morphology, None, min_mv_pad)
                } else {
                    pos
                };
                mv.velocity_um_s = vel;

                if solve_fluid_this_step && speed_um_s > 1e-4 {
                    let motor_force_pn = vel.normalize_or_zero() * (stall_pn * 0.42 * mm_factor);
                    self.fluid.deposit_point_force_pn(pos, motor_force_pn);
                }
            }
        }

        if solve_fluid_this_step {
            self.fluid.solve_incompressible_stokes(
                self.params.cell_type,
                self.params.cytosol_viscosity_cp,
                self.params.crowding_fraction,
            );
        }

        let count = self.mobile_organelles.len();
        if self.non_ribo_indices.is_empty() && count > 0 {
            self.refresh_non_ribo_indices();
        }
        self.steric_forces_scratch.resize(count, Vec3::ZERO);
        self.steric_forces_scratch.fill(Vec3::ZERO);
        let k_steric = 18.0_f32;
        let nr_len = self.non_ribo_indices.len();
        for a in 0..nr_len {
            let i = self.non_ribo_indices[a];
            for b in (a + 1)..nr_len {
                let j = self.non_ribo_indices[b];
                let delta =
                    self.mobile_organelles[i].position_um - self.mobile_organelles[j].position_um;
                let min_sep =
                    (self.mobile_organelles[i].radius_um + self.mobile_organelles[j].radius_um)
                        * 1.15;
                let dist_sq = delta.length_squared();
                if dist_sq < min_sep * min_sep && dist_sq > 1e-6 {
                    let dist = dist_sq.sqrt();
                    let overlap = min_sep - dist;
                    let f = (delta / dist) * (k_steric * overlap);
                    self.steric_forces_scratch[i] += f;
                    self.steric_forces_scratch[j] -= f;
                }
            }
        }

        let temp_k = self.params.temperature_k;
        let visc_cp = self.params.cytosol_viscosity_cp;
        let crowd = self.params.crowding_fraction;
        let morph = self.morphology;
        if morph.cell_type == CellType::ProtistAmoebaProteus && !morph.abscission_complete {
            let lut_key = (
                (morph.amoeba_motility_time_s * 60.0) as i32,
                (morph.amoeba_division_sphere * 200.0) as i32,
                (morph.furrow_pinch * 200.0) as i32,
            );
            let need_rebuild = match &self.cached_amoeba_lut {
                Some((k, _, _)) => *k != lut_key,
                None => true,
            };
            if need_rebuild {
                let lobes = amoeba_dynamic_lobes(&morph);
                let lut = AmoebaRadiusLut::build(&morph, &lobes);
                self.cached_amoeba_lut = Some((lut_key, lobes, lut));
            }
        } else {
            self.cached_amoeba_lut = None;
        }
        let amoeba_ref = if morph.cell_type == CellType::ProtistAmoebaProteus
            && !morph.abscission_complete
        {
            self.cached_amoeba_lut
                .as_ref()
                .map(|(_, lobes, lut)| (lobes, lut))
        } else {
            None
        };
        let amoeba_lobes = amoeba_ref.map(|(l, _)| l);
        let amoeba_lut = amoeba_ref.map(|(_, lut)| lut);

        // Coupled Mitochondrial Chemiosmosis (Delta Psi_m) & V-ATPase Lysosomal pH targets
        let relax = (dt * 3.0).clamp(0.02, 0.85);
        let vatp_mm = self.params.atp_mm / (0.35 + self.params.atp_mm.max(0.0));
        let mut target_psi_mv = if self.params.cccp_uncoupler_active {
            22.0 + 4.0 * mm_factor
        } else {
            (42.0 + 128.0 * (0.18 + 0.82 * vatp_mm)).clamp(30.0, 178.0)
        };
        if self.params.cell_type == CellType::Adipocyte
            && self.morphology.protoplast_turgor_scale >= 0.85
            && !self.params.cccp_uncoupler_active
        {
            // Physiological UCP1 proton-leak uncoupling lowers delta_psi_m to dissipate energy as heat
            target_psi_mv *= 0.65;
        }
        let target_lyso_ph = (7.15 - 2.46 * vatp_mm).clamp(4.65, 7.15);
        let target_endo_ph = (7.18 - 1.22 * vatp_mm).clamp(5.90, 7.18);
        let mut mito_psi_sum = 0.0_f32;
        let mut mito_ph_sum = 0.0_f32;
        let mut mito_count = 0u32;
        let mut lyso_ph_sum = 0.0_f32;
        let mut lyso_count = 0u32;

        for (idx, org) in self.mobile_organelles.iter_mut().enumerate() {
            let mut f_total = self.steric_forces_scratch[idx];

            for &(nuc_c, nuc_r) in &nuclei {
                let er_shell = if org.kind == OrganelleKind::RibosomePolysome {
                    nuc_r + 0.25
                } else {
                    nuc_r + 0.65
                };
                let d_vec = org.position_um - nuc_c;
                let dist = d_vec.length();
                if dist < er_shell + org.radius_um {
                    let dir = if dist > 1e-4 { d_vec / dist } else { Vec3::Y };
                    f_total += dir * ((er_shell + org.radius_um - dist) * 24.0);
                }
            }

            for &(vac_c, vac_r) in &vacuoles {
                let (v_sdf, v_n) = vacuole_sdf_and_normal(org.position_um, vac_c, vac_r, &morph);
                let v_pad = org.radius_um + 0.38;
                if v_sdf < v_pad {
                    f_total += v_n * ((v_pad - v_sdf) * 32.0);
                }
            }
            if morph.cell_type == CellType::CnidarianCnidocyte {
                let (c_sdf, c_n) =
                    crate::organelles::cnidocyte_nematocyst_sdf_and_normal(org.position_um, &morph);
                let c_pad = org.radius_um * org.aspect_ratio.cbrt() + 0.30;
                if c_sdf < c_pad {
                    f_total += c_n * ((c_pad - c_sdf) * 34.0);
                }
            }

            if morph.cell_plate_radius_frac > 0.10 {
                let plate_r = morph.cell_plate_radius_frac * morph.radius_yz_um * 0.90;
                let r_yz =
                    (org.position_um.y * org.position_um.y + org.position_um.z * org.position_um.z)
                        .sqrt();
                let min_x = org.radius_um + 0.22;
                if r_yz < plate_r && org.position_um.x.abs() < min_x {
                    let sign_x = if org.position_um.x >= 0.0 { 1.0 } else { -1.0 };
                    f_total.x += sign_x * (min_x - org.position_um.x.abs()) * 30.0;
                }
            }

            // Yeast Chitin Primary Septum barrier across bud neck (`x = yeast_neck_x_um`) in Cytokinesis
            if morph.yeast_primary_septum > 0.25 {
                let dx_neck = org.position_um.x - morph.yeast_neck_x_um;
                let min_x = org.radius_um + 0.22;
                if dx_neck.abs() < min_x {
                    let sign_x = if dx_neck >= 0.0 { 1.0 } else { -1.0 };
                    f_total.x += sign_x * (min_x - dx_neck.abs()) * 30.0;
                }
            }

            if morph.cell_type == CellType::MammalianNeuron
                && morph.neuron_outgrowth > 0.30
                && matches!(org.kind, OrganelleKind::RibosomePolysome | OrganelleKind::Lysosome)
                && org.position_um.x > -0.6
            {
                f_total.x -= (org.position_um.x + 0.6) * 28.0;
            }
            if morph.cell_type != CellType::AnimalMeiosis
                && morph.cell_type != CellType::ApicomplexanTachyzoite
                && (morph.twin_daughter_nuclei || morph.abscission_complete || morph.furrow_pinch > 0.35)
            {
                let target_sign = if org.id % 2 == 0 { -1.0_f32 } else { 1.0_f32 };
                let pole_x = if morph.abscission_complete {
                    morph.daughter_separation_um.max(6.8)
                } else {
                    let max_pole_x = (morph.half_axis_x_um * 0.56).max(1.2);
                    (morph.centrosome_pole_x_um * 0.62).clamp(3.0_f32.min(max_pole_x), max_pole_x)
                };
                let desired_x = target_sign * pole_x;
                f_total.x += (desired_x - org.position_um.x).clamp(-3.5, 3.5) * 3.8;
            }
            let margin = Self::organelle_wall_margin(org, &morph);
            let sdf = if let Some(lut) = amoeba_lut {
                amoeba_envelope_sdf_only_lut(org.position_um, &morph, lut)
            } else {
                cell_envelope_sdf_only(org.position_um, &morph, amoeba_lobes)
            };
            if sdf > -margin {
                let (exact_sdf, normal) = if let Some(lut) = amoeba_lut {
                    amoeba_envelope_sdf_and_normal_lut(org.position_um, &morph, lut)
                } else {
                    cell_envelope_sdf_and_normal_cached(org.position_um, &morph, amoeba_lobes)
                };
                if exact_sdf > -margin {
                    f_total -= normal * ((exact_sdf + margin) * 36.0);
                }
            }

            let eff_r = org.radius_um * org.aspect_ratio.cbrt();
            let zeta = stokes_drag_zeta(visc_cp, crowd, eff_r);
            let d_trans = stokes_einstein_d_um2_per_s(temp_k, visc_cp, crowd, eff_r);
            let u_fluid = self.fluid.sample_velocity(org.position_um);

            let ou_tau = 0.95_f32;
            let ou_decay = (-dt / ou_tau).exp();
            let ou_amp = ((0.65 * d_trans / ou_tau) * (1.0 - ou_decay * ou_decay))
                .max(0.0)
                .sqrt();
            let xi = Vec3::new(
                StandardNormal.sample(&mut self.rng),
                StandardNormal.sample(&mut self.rng),
                StandardNormal.sample(&mut self.rng),
            );
            let thermal_vel = org.velocity_um_s * ou_decay + xi * ou_amp;
            let total_vel =
                (u_fluid + (f_total / zeta.max(1e-4)) * 0.35 + thermal_vel).clamp_length_max(1.4);
            let step_disp = total_vel * dt;
            org.position_um += step_disp;
            org.velocity_um_s = thermal_vel;

            let mut vac_push_dist = 0.0_f32;
            if matches!(
                morph.cell_type,
                CellType::PlantParenchyma | CellType::PlantGuardCell
            ) {
                let v_min_pad = (org.radius_um * 0.85 + 0.14).min(0.75);
                for &(vac_c, vac_r) in &vacuoles {
                    let (v_sdf, v_n) =
                        vacuole_sdf_and_normal(org.position_um, vac_c, vac_r, &morph);
                    if v_sdf < v_min_pad {
                        let push = v_min_pad - v_sdf;
                        org.position_um += v_n * push;
                        vac_push_dist += push;
                    }
                }
            }
            if morph.cell_type == CellType::Spermatozoon && org.position_um.x < -0.65 {
                let push = -0.65 - org.position_um.x;
                org.position_um.x = -0.65;
                vac_push_dist += push;
            }
            if morph.cell_type == CellType::CnidarianCnidocyte {
                let c_min_pad = (org.radius_um * org.aspect_ratio.cbrt() + 0.14).min(0.65);
                let (c_sdf, c_n) =
                    crate::organelles::cnidocyte_nematocyst_sdf_and_normal(org.position_um, &morph);
                if c_sdf < c_min_pad {
                    let push = c_min_pad - c_sdf;
                    org.position_um += c_n * push;
                    vac_push_dist += push;
                }
            }
            if morph.cell_type == CellType::Adipocyte && morph.protoplast_turgor_scale < 0.85 {
                let drop_c = Vec3::new(1.35, 0.0, 0.0);
                let min_d = 5.65 + org.radius_um + 0.14;
                let delta = org.position_um - drop_c;
                let d = delta.length();
                if d < min_d {
                    let dir = if d > 1e-4 { delta / d } else { -Vec3::X };
                    org.position_um = drop_c + dir * min_d;
                    vac_push_dist += min_d - d;
                }
            }
            if morph.cell_type == CellType::SkeletalMyocyte {
                for &(fy, fz) in &[(2.15_f32, -1.65_f32), (-2.15_f32, -1.65_f32), (0.0_f32, 2.05_f32)] {
                    let dy = org.position_um.y - fy;
                    let dz = org.position_um.z - fz;
                    let d = (dy * dy + dz * dz).sqrt();
                    let min_r = 1.12 + org.radius_um * 0.65;
                    if d < min_r {
                        let (ny, nz) = if d > 1e-4 { (dy / d, dz / d) } else { (0.0, 1.0) };
                        org.position_um.y = fy + ny * min_r;
                        org.position_um.z = fz + nz * min_r;
                        vac_push_dist += min_r - d;
                    }
                }
            }
            if morph.cell_type == CellType::IntestinalEnterocyte {
                let ceil =
                    crate::organelles::enterocyte_apical_organelle_ceiling_y(&morph) - org.radius_um;
                if org.position_um.y > ceil {
                    org.position_um.y = ceil;
                }
            }
            if morph.cell_type == CellType::Photoreceptor {
                let ceil =
                    crate::organelles::photoreceptor_inner_segment_ceiling_y() - org.radius_um;
                if org.position_um.y > ceil {
                    org.position_um.y = ceil;
                }
                if org.kind == OrganelleKind::Mitochondrion && org.id <= 20 && org.position_um.y < -1.15 {
                    let push = -1.15 - org.position_um.y;
                    org.position_um.y = -1.15;
                    vac_push_dist += push;
                }
            }
            if morph.cell_type == CellType::ReptileOvum {
                let target = Self::confine_reptile_ovum_blastodisc(
                    org.position_um,
                    org,
                    self.params.turgor_pressure_mpa,
                );
                vac_push_dist += org.position_um.distance(target);
                org.position_um = target;
            }

            let post_limit = if morph.cell_type == CellType::ProtistAmoebaProteus {
                -(margin * 0.92).max(0.20)
            } else {
                -margin * 0.92
            };
            if sdf + step_disp.length() * 1.35 + vac_push_dist + 0.12 > post_limit {
                for _ in 0..3 {
                    let post_sdf = if let Some(lut) = amoeba_lut {
                        amoeba_envelope_sdf_only_lut(org.position_um, &morph, lut)
                    } else {
                        cell_envelope_sdf_only(org.position_um, &morph, amoeba_lobes)
                    };
                    if post_sdf <= post_limit {
                        break;
                    }
                    let (exact_post, post_n) = if let Some(lut) = amoeba_lut {
                        amoeba_envelope_sdf_and_normal_lut(org.position_um, &morph, lut)
                    } else {
                        cell_envelope_sdf_and_normal_cached(org.position_um, &morph, amoeba_lobes)
                    };
                    if exact_post <= post_limit {
                        break;
                    }
                    org.position_um -= post_n * (exact_post - post_limit);
                }
            }
            let final_sdf = cell_envelope_sdf_only(org.position_um, &morph, amoeba_lobes);
            if final_sdf > 0.0 {
                org.position_um = crate::organelles::clamp_point_inside_cell_cached(
                    org.position_um,
                    &morph,
                    amoeba_lobes,
                    margin * 0.92,
                );
            }

            if org.aspect_ratio > 1.05 {
                if morph.cell_type == CellType::MammalianNeuron
                    && org.kind == OrganelleKind::Mitochondrion
                    && org.position_um.x > 0.5
                {
                    org.orientation = org.orientation.slerp(Quat::IDENTITY, 0.25).normalize();
                } else if morph.cell_type == CellType::PlantParenchyma
                    && org.kind == OrganelleKind::Chloroplast
                {
                    let out_n = org.position_um.normalize_or_zero();
                    if out_n.length_squared() > 1e-4 {
                        let target = Quat::from_rotation_arc(Vec3::Y, out_n);
                        org.orientation = org.orientation.slerp(target, 0.08).normalize();
                    }
                } else if matches!(
                    morph.cell_type,
                    CellType::MarineDiatom | CellType::ReptileOvum
                ) && org.kind == OrganelleKind::Mitochondrion
                {
                    // Gently keep elongated mitochondria tangent to the frustule valves / blastodisc plane
                    // so their long axes never stab vertically through the thin apical/basal membranes.
                    let long_axis = org.orientation * Vec3::X;
                    let flat_axis = Vec3::new(long_axis.x, 0.0, long_axis.z).normalize_or(Vec3::X);
                    let level_q = Quat::from_rotation_arc(long_axis.normalize_or(Vec3::X), flat_axis);
                    let target = (level_q * org.orientation).normalize();
                    org.orientation = org.orientation.slerp(target, 0.28).normalize();
                } else {
                    let d_rot = stokes_einstein_rotational_dr(temp_k, visc_cp, crowd, eff_r);
                    let rot_sigma = (0.35 * d_rot * dt).sqrt().min(0.04);
                    let d_omega = Vec3::new(
                        StandardNormal.sample(&mut self.rng),
                        StandardNormal.sample(&mut self.rng),
                        StandardNormal.sample(&mut self.rng),
                    ) * rot_sigma;
                    let dq = Quat::from_scaled_axis(d_omega);
                    org.orientation = (dq * org.orientation).normalize();
                }
            }

            match org.kind {
                OrganelleKind::Mitochondrion => {
                    org.membrane_potential_mv +=
                        (target_psi_mv - org.membrane_potential_mv) * relax;
                    let pmf_frac = ((org.membrane_potential_mv - 22.0) / 145.0).clamp(0.0, 1.0);
                    let target_matrix_ph = 7.22 + 0.78 * pmf_frac;
                    org.lumen_ph += (target_matrix_ph - org.lumen_ph) * relax;
                    mito_psi_sum += org.membrane_potential_mv;
                    mito_ph_sum += org.lumen_ph;
                    mito_count += 1;
                }
                OrganelleKind::Lysosome => {
                    org.lumen_ph += (target_lyso_ph - org.lumen_ph) * relax;
                    lyso_ph_sum += org.lumen_ph;
                    lyso_count += 1;
                }
                OrganelleKind::Endosome => {
                    org.lumen_ph += (target_endo_ph - org.lumen_ph) * relax;
                }
                OrganelleKind::Chloroplast => {
                    org.lumen_ph += (CHLOROPLAST_STROMA_PH - org.lumen_ph) * relax;
                }
                _ => {}
            }
        }

        let has_mitochondria = !morph.cell_type.is_anucleate() && !morph.cell_type.is_prokaryote();
        if mito_count > 0 {
            self.mean_mito_delta_psi_mv = mito_psi_sum / mito_count as f32;
            self.mean_mito_matrix_ph = mito_ph_sum / mito_count as f32;
        } else if has_mitochondria {
            self.mean_mito_delta_psi_mv += (target_psi_mv - self.mean_mito_delta_psi_mv) * relax;
            let pmf_frac = ((self.mean_mito_delta_psi_mv - 22.0) / 145.0).clamp(0.0, 1.0);
            let target_matrix_ph = 7.22 + 0.78 * pmf_frac;
            self.mean_mito_matrix_ph += (target_matrix_ph - self.mean_mito_matrix_ph) * relax;
        } else {
            self.mean_mito_delta_psi_mv = 0.0;
            self.mean_mito_matrix_ph = 7.20;
        }
        if lyso_count > 0 {
            self.mean_lysosome_ph = lyso_ph_sum / lyso_count as f32;
        } else {
            self.mean_lysosome_ph = 7.20;
        }

        // Dynamic Coupled [ATP] Homeostasis (Mitochondrial OXPHOS + Pasteur Glycolysis vs Motors/V-ATPase/Basal)
        let oxphos_drive = if has_mitochondria {
            ((self.mean_mito_delta_psi_mv - 32.0) / 132.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let oxphos_mm_s = if !has_mitochondria || self.params.cccp_uncoupler_active {
            0.0
        } else {
            0.39 * oxphos_drive * q10_factor
        };
        let glycolysis_mm_s = 0.055 * q10_factor * (1.0 + 0.45 * (1.0 - oxphos_drive));
        let prod = oxphos_mm_s + glycolysis_mm_s;
        let motor_demand = 0.14 * mm_factor * q10_factor;
        let vatp_demand = 0.11 * vatp_mm * q10_factor;
        let basal_demand =
            0.195 * (self.params.atp_mm / (0.45 + self.params.atp_mm.max(0.0))) * q10_factor;
        let cons = motor_demand + vatp_demand + basal_demand;
        self.atp_production_mm_s = prod;
        self.atp_consumption_mm_s = cons;
        if self.params.dynamic_atp_homeostasis {
            self.params.atp_mm = (self.params.atp_mm + (prod - cons) * dt * 3.5).clamp(0.05, 5.0);
        }

        if self.step_count <= 2 || self.step_count % 3 == 0 {
            let mol = self.cycle.evaluate_molecular_state();
            if self.history_time_s.len() >= 120 {
                self.history_time_s.pop_front();
                self.history_delta_psi_mv.pop_front();
                self.history_lysosome_ph.pop_front();
                self.history_cyclin_b.pop_front();
                self.history_apc_c.pop_front();
            }
            self.history_time_s.push_back(self.sim_time_s as f32);
            self.history_delta_psi_mv.push_back(self.mean_mito_delta_psi_mv);
            self.history_lysosome_ph.push_back(self.mean_lysosome_ph);
            self.history_cyclin_b.push_back(mol.cyclin_b_cdk1);
            self.history_apc_c.push_back(mol.apc_c_cdc20);
        }

        let elapsed_ms = t_start.elapsed().as_secs_f32() * 1000.0;
        self.last_physics_ms = if self.last_physics_ms <= 0.0 {
            elapsed_ms
        } else {
            self.last_physics_ms * 0.85 + elapsed_ms * 0.15
        };
    }

    pub fn export_telemetry_csv_string(&self) -> String {
        let mut csv = String::from(
            "time_s,mito_delta_psi_mv,lysosome_ph,cyclin_b_cdk1,apc_c_cdc20\n",
        );
        let len = self
            .history_time_s
            .len()
            .min(self.history_delta_psi_mv.len())
            .min(self.history_lysosome_ph.len())
            .min(self.history_cyclin_b.len())
            .min(self.history_apc_c.len());
        for i in 0..len {
            csv.push_str(&format!(
                "{:.3},{:.2},{:.3},{:.4},{:.4}\n",
                self.history_time_s[i],
                self.history_delta_psi_mv[i],
                self.history_lysosome_ph[i],
                self.history_cyclin_b[i],
                self.history_apc_c[i],
            ));
        }
        csv
    }

    pub fn export_lab_report_markdown(
        &self,
        active_lab_title: Option<&str>,
        milestones: &[(&str, bool)],
        quiz_correct: usize,
        quiz_answered: usize,
    ) -> String {
        let ct = self.params.cell_type;
        let stage = self.cycle.current_stage();
        let d_mito = stokes_einstein_d_um2_per_s(
            self.params.temperature_k,
            self.params.cytosol_viscosity_cp,
            self.params.crowding_fraction,
            0.55,
        );
        let k1_v = effective_motor_speed_um_s(
            KINESIN1_VMAX_UM_PER_S,
            self.params.atp_mm,
            self.params.temperature_k,
            self.params.cytosol_viscosity_cp,
            self.params.crowding_fraction,
        );
        let peclet = (self.fluid.rms_speed_um_s * ct.characteristic_length_um()) / d_mito.max(1e-4);
        let regime = if peclet >= 10.0 {
            "Advection-Dominated"
        } else if peclet >= 1.0 {
            "Mixed Advection/Diffusion"
        } else {
            "Diffusion-Dominated"
        };
        let mol = self.cycle.evaluate_molecular_state();
        let cut_str = match self.visibility.cutaway_mode {
            CutawayMode::EquatorialWedge => "Equatorial Wedge".to_string(),
            CutawayMode::CoronalHalf => "Coronal Half".to_string(),
            CutawayMode::IntactCell => "Intact Cell".to_string(),
            CutawayMode::InteractiveZSlice => {
                format!("Interactive Z-Slice (z = {:.2} um)", self.visibility.slice_z_um)
            }
        };

        let mut md = String::with_capacity(1024);
        md.push_str("# CRV Science Cell Atlas v1.7.0 Cellular Biology Lab Report\n\n");
        md.push_str("## Session Context\n");
        md.push_str(&format!("- **Lineage**: {} ({})\n", ct.label(), ct.ploidy_label()));
        md.push_str(&format!(
            "- **Cell-Cycle Stage**: {} (`phi = {:.3}` | Time `t = {:.1} s`)\n",
            stage.full_title_for(ct),
            self.morphology.phi,
            self.sim_time_s
        ));
        md.push_str(&format!(
            "- **Viewport**: {cut_str} | {}\n",
            self.visibility.microscopy_mode.label()
        ));
        if let Some(reason) = &self.cycle.checkpoint_arrested_reason {
            md.push_str(&format!("- **Checkpoint Status**: ARRESTED ({reason})\n"));
        }

        if let Some(lab_title) = active_lab_title {
            md.push_str(&format!("\n## Guided Lab Checklist — {lab_title}\n"));
            for &(label, done) in milestones {
                let mark = if done { "x" } else { " " };
                md.push_str(&format!("- [{mark}] {label}\n"));
            }
        }

        md.push_str(&format!(
            "\n## Self-Check Study Quiz\n- **Score**: {quiz_correct} / {quiz_answered}\n"
        ));

        md.push_str("\n## Biophysical Parameters & Live Telemetry\n\n");
        md.push_str("| Metric | Value |\n| --- | --- |\n");
        md.push_str(&format!("| Temperature | {:.2} K |\n", self.params.temperature_k));
        md.push_str(&format!("| Cytosol Viscosity | {:.2} cP |\n", self.params.cytosol_viscosity_cp));
        md.push_str(&format!("| Crowding Volume Fraction `phi` | {:.3} |\n", self.params.crowding_fraction));
        md.push_str(&format!(
            "| Cytosolic `[ATP]` | {:.2} mM ({}, +{:.2} / -{:.2} mM/s) |\n",
            self.params.atp_mm,
            if self.params.dynamic_atp_homeostasis { "Auto" } else { "Manual" },
            self.atp_production_mm_s,
            self.atp_consumption_mm_s
        ));
        md.push_str(&format!("| Stokes-Einstein `D_eff` (mito) | {:.4} um^2/s |\n", d_mito));
        md.push_str(&format!("| Kinesin-1 Effective Velocity | {:.2} um/s |\n", k1_v));
        md.push_str(&format!("| Cytosolic Streaming RMS | {:.3} um/s |\n", self.fluid.rms_speed_um_s));
        md.push_str(&format!("| Peclet Number `Pe` | {:.1} ({regime}) |\n", peclet));
        md.push_str(&format!("| Reynolds Number `Re` | {:.2e} |\n", self.fluid.reynolds_number));
        md.push_str(&format!(
            "| Mitochondrial `Delta Psi_m` & Matrix pH | {:.1} mV | pH {:.2} |\n",
            self.mean_mito_delta_psi_mv, self.mean_mito_matrix_ph
        ));
        md.push_str(&format!("| Lysosomal Lumen pH | {:.2} |\n", self.mean_lysosome_ph));
        md.push_str(&format!(
            "| Cell-Cycle Regulators | Cyclin B-CDK1 {:.2}, APC/C {:.2}, Securin {:.2}, Cohesin {:.0}% |\n",
            mol.cyclin_b_cdk1,
            mol.apc_c_cdc20,
            mol.securin,
            mol.cohesin_integrity * 100.0
        ));
        md
    }
}
