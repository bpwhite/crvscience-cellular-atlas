//! High-resolution 3D scene assembly, cached parametric cutaway membrane meshes,
//! full-scene ray/projection picking, scientific 2D overlays, and software fallback
//! across all 32 cellular lineages and 39 organelle compartments.

use crate::constants::BASELINE_NUCLEUS_RADIUS_UM;
use crate::organelles::{
    active_nuclei_spheres, active_plant_vacuoles, amoeba_dynamic_lobes,
    amoeba_envelope_sdf_and_normal_lut, amoeba_envelope_sdf_only_lut, amoeba_horizontal_radius,
    amoeba_horizontal_radius_cached, amoeba_vertical_half_heights,
    apicomplexan_spine_and_radius, cell_envelope_sdf_and_normal,
    cell_envelope_sdf_and_normal_cached, cell_envelope_sdf_only, cell_transverse_radius_at_x,
    clamp_point_inside_cell_fast, interphase_mtoc_and_golgi, meiosis_tetrad_lobes,
    neuron_dendrite_trees, neuron_radius_at_x, paramecium_radius_at_x_theta,
    plant_vacuole_corner_radius, rounded_box_sdf_and_normal, AmoebaRadiusLut, CutawayMode,
    MicroscopyMode, MicrotubuleRole, MotorPolarity,
};
use crate::palette::{CellType, ImmuneCellSubtype, OrganelleKind};
use crate::physics::IntracellularWorld;
use bytemuck::{Pod, Zeroable};
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Stroke};
use glam::{Mat4, Quat, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static NEXT_MEMBRANE_VERSION: AtomicU64 = AtomicU64::new(2);

pub const CELL_PBR_WGSL: &str = include_str!("shaders/cell_pbr.wgsl");

/// Reusable CPU cache for cytosolic Stokes-flow streamlines keyed by fluid field version.
#[derive(Debug, Default)]
pub struct StreamlineCache {
    last_field_version: u64,
    last_steps: usize,
    lines: Vec<Vec<Vec3>>,
    active_count: usize,
}

impl StreamlineCache {
    pub fn update_if_needed(&mut self, world: &IntracellularWorld) {
        let steps = world.perf_profile.streamline_steps();
        if self.active_count > 0
            && self.last_field_version == world.fluid.field_version
            && self.last_steps == steps
        {
            return;
        }
        self.active_count =
            world
                .fluid
                .trace_streamlines_into(&world.streamline_seeds, steps, 0.44, &mut self.lines);
        self.last_field_version = world.fluid.field_version;
        self.last_steps = steps;
    }

    #[inline]
    pub fn active_lines(&self) -> &[Vec<Vec3>] {
        let end = self.active_count.min(self.lines.len());
        &self.lines[..end]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LabelMode {
    Off,
    KeyStructures,
    SelectedOnly,
}

impl LabelMode {
    pub const ALL: [LabelMode; 3] = [Self::Off, Self::KeyStructures, Self::SelectedOnly];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::KeyStructures => "Key Labels",
            Self::SelectedOnly => "Selected Only",
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuInstanceRaw {
    pub model_cols: [[f32; 4]; 4],
    pub base_color: [f32; 4],
    pub mat_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SurfaceVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub mat_params: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct OrbitCamera3D {
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub distance_um: f32,
    pub target_um: Vec3,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera3D {
    fn default() -> Self {
        Self {
            yaw_rad: 0.55,
            pitch_rad: 0.34,
            distance_um: 33.5,
            target_um: Vec3::ZERO,
            fov_y_rad: 42.0_f32.to_radians(),
        }
    }
}

impl OrbitCamera3D {
    pub fn eye_position(&self) -> Vec3 {
        let cp = self.pitch_rad.cos();
        let offset = Vec3::new(
            self.distance_um * cp * self.yaw_rad.sin(),
            self.distance_um * self.pitch_rad.sin(),
            self.distance_um * cp * self.yaw_rad.cos(),
        );
        self.target_um + offset
    }

    pub fn view_proj_matrix(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_at_rh(self.eye_position(), self.target_um, Vec3::Y);
        let proj = Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.2), 0.5, 180.0);
        proj * view
    }

    pub fn apply_preset(&mut self, name: &str) {
        match name {
            "overview" => {
                self.yaw_rad = 0.55;
                self.pitch_rad = 0.34;
                self.distance_um = 33.5;
                self.target_um = Vec3::ZERO;
            }
            "nucleus" => {
                self.yaw_rad = 0.32;
                self.pitch_rad = 0.28;
                self.distance_um = 14.8;
                self.target_um = Vec3::new(-1.0, 0.2, 0.0);
            }
            "spindle" => {
                self.yaw_rad = 0.05;
                self.pitch_rad = 0.22;
                self.distance_um = 24.5;
                self.target_um = Vec3::ZERO;
            }
            "golgi" => {
                self.yaw_rad = 0.26;
                self.pitch_rad = 0.22;
                self.distance_um = 10.2;
                self.target_um = Vec3::new(2.4, 0.35, -0.8);
            }
            "furrow" => {
                self.yaw_rad = 0.0;
                self.pitch_rad = 0.14;
                self.distance_um = 25.0;
                self.target_um = Vec3::new(2.0, 0.0, 0.0);
            }
            _ => {}
        }
    }

    pub fn lineage_focus_label(ct: CellType, immune_subtype: ImmuneCellSubtype) -> &'static str {
        match ct {
            CellType::ApicomplexanTachyzoite => "Conoid & Apical Complex",
            CellType::CiliateParamecium => "Oral Groove & Macronucleus",
            CellType::MammalianNeuron => "Axon Initial Segment & Soma",
            CellType::ProtistAmoebaProteus => "Lobopodia & Contractile Vacuole",
            CellType::FungalBuddingYeast => "Septin Bud Neck & SPB",
            CellType::PlantParenchyma => "Chloroplasts & Central Vacuole",
            CellType::AnimalSomatic => "Perinuclear ER & Golgi Ribbon",
            CellType::AnimalMeiosis => "Meiotic Bivalents & Spindle",
            CellType::ImmuneLeukocyte => match immune_subtype {
                ImmuneCellSubtype::Macrophage => "Phagocytic Cup & Opsonized Prey",
                ImmuneCellSubtype::CytotoxicTCell | ImmuneCellSubtype::NkCell => {
                    "Immunological Synapse & Perforin"
                }
                ImmuneCellSubtype::PlasmaCell => "Secretory ER Whorls & IgG",
                ImmuneCellSubtype::Neutrophil => "NETosis Web & PMN Nucleus",
                ImmuneCellSubtype::MastCell => "IgE Receptors & Degranulation",
                _ => "Immune Effector & Golgi",
            },
            CellType::Osteocyte => "Osteocyte Lacuna & Canaliculi",
            CellType::SkeletalMyocyte => "Sarcomeres & T-Tubule Triads",
            CellType::IntestinalEnterocyte => "Brush-Border Microvilli & TJ",
            CellType::AlveolarPneumocyte => "Surfactant & Capillary RBCs",
            CellType::CnidarianCnidocyte => "Nematocyst & Cnidocil Trigger",
            CellType::Erythrocyte => "Biconcave Disc & Hemoglobin",
            CellType::Photoreceptor => "Rhodopsin Disc Stack & Cilium",
            CellType::Cardiomyocyte => "Intercalated Discs & Sarcomeres",
            CellType::Spermatozoon => "Acrosome, Midpiece & Flagellum",
            CellType::Hepatocyte => "Smooth ER, Peroxisomes & Bile",
            CellType::PancreaticBeta => "Zinc-Insulin Granules",
            CellType::InnerEarHairCell => "Stereocilia Staircase & Tip Links",
            CellType::Adipocyte => "Lipid Droplets & UCP1 Brown Fat",
            CellType::Platelet => "Marginal Tubulin & Clot Filopodia",
            CellType::Bacterium => "Nucleoid, Plasmids & Flagellum",
            CellType::Cyanobacterium => "Thylakoids & Carboxysomes",
            CellType::Archaeon => "Hexagonal S-Layer & Archaellum",
            CellType::PlantGuardCell => "Turgor-Gated Stomatal Pore",
            CellType::MarineDiatom => "Silica Frustule Valves",
            CellType::Dinoflagellate => "Thecal Armor & Scintillons",
            CellType::Euglena => "Eyespot Stigma & Flagellum",
            CellType::HumanOocyte => "Zona Pellucida, Polar Body & MII Spindle",
            CellType::ReptileOvum => "Macrolecithal Yolk, Latebra & Blastodisc",
        }
    }

    pub fn apply_lineage_preset(&mut self, ct: CellType, immune_subtype: ImmuneCellSubtype) {
        match ct {
            CellType::ApicomplexanTachyzoite => {
                self.yaw_rad = 0.36;
                self.pitch_rad = 0.22;
                self.distance_um = 15.5;
                self.target_um = Vec3::new(3.2, 0.2, 0.0);
            }
            CellType::CiliateParamecium => {
                self.yaw_rad = 0.42;
                self.pitch_rad = 0.28;
                self.distance_um = 20.0;
                self.target_um = Vec3::new(0.4, 0.2, 0.0);
            }
            CellType::MammalianNeuron => {
                self.yaw_rad = 0.34;
                self.pitch_rad = 0.24;
                self.distance_um = 18.0;
                self.target_um = Vec3::new(1.2, 0.1, 0.0);
            }
            CellType::ProtistAmoebaProteus => {
                self.yaw_rad = 0.50;
                self.pitch_rad = 0.56;
                self.distance_um = 24.0;
                self.target_um = Vec3::new(0.0, 0.0, 0.0);
            }
            CellType::FungalBuddingYeast => {
                self.yaw_rad = 0.38;
                self.pitch_rad = 0.24;
                self.distance_um = 18.5;
                self.target_um = Vec3::new(1.4, 0.0, 0.0);
            }
            CellType::PlantParenchyma => {
                self.yaw_rad = 0.58;
                self.pitch_rad = 0.32;
                self.distance_um = 24.0;
                self.target_um = Vec3::new(-1.8, 0.6, 0.0);
            }
            CellType::AnimalSomatic => {
                self.yaw_rad = 0.40;
                self.pitch_rad = 0.26;
                self.distance_um = 14.2;
                self.target_um = Vec3::new(-1.2, 0.1, -0.2);
            }
            CellType::AnimalMeiosis => {
                self.yaw_rad = 0.16;
                self.pitch_rad = 0.24;
                self.distance_um = 22.0;
                self.target_um = Vec3::ZERO;
            }
            CellType::ImmuneLeukocyte => match immune_subtype {
                ImmuneCellSubtype::Macrophage
                | ImmuneCellSubtype::CytotoxicTCell
                | ImmuneCellSubtype::NkCell
                | ImmuneCellSubtype::MastCell
                | ImmuneCellSubtype::Neutrophil => {
                    self.yaw_rad = 0.32;
                    self.pitch_rad = 0.22;
                    self.distance_um = 19.5;
                    self.target_um = Vec3::new(4.2, 0.0, 0.0);
                }
                ImmuneCellSubtype::PlasmaCell => {
                    self.yaw_rad = 0.42;
                    self.pitch_rad = 0.26;
                    self.distance_um = 18.0;
                    self.target_um = Vec3::new(1.2, 0.0, -0.2);
                }
                _ => {
                    self.yaw_rad = 0.46;
                    self.pitch_rad = 0.28;
                    self.distance_um = 20.5;
                    self.target_um = Vec3::ZERO;
                }
            },
            CellType::Osteocyte => {
                self.yaw_rad = 0.52;
                self.pitch_rad = 0.34;
                self.distance_um = 26.0;
                self.target_um = Vec3::ZERO;
            }
            CellType::SkeletalMyocyte => {
                self.yaw_rad = 0.42;
                self.pitch_rad = 0.30;
                self.distance_um = 20.0;
                self.target_um = Vec3::new(0.0, 0.0, 0.0);
            }
            CellType::IntestinalEnterocyte => {
                self.yaw_rad = 0.46;
                self.pitch_rad = 0.22;
                self.distance_um = 22.0;
                self.target_um = Vec3::new(0.0, 3.2, 0.0);
            }
            CellType::AlveolarPneumocyte => {
                self.yaw_rad = 0.48;
                self.pitch_rad = 0.20;
                self.distance_um = 23.0;
                self.target_um = Vec3::new(0.0, -1.6, 0.0);
            }
            CellType::CnidarianCnidocyte => {
                self.yaw_rad = 0.42;
                self.pitch_rad = 0.18;
                self.distance_um = 24.5;
                self.target_um = Vec3::new(0.0, 1.8, 0.0);
            }
            CellType::Erythrocyte => {
                self.yaw_rad = 0.38;
                self.pitch_rad = 0.34;
                self.distance_um = 14.5;
                self.target_um = Vec3::ZERO;
            }
            CellType::Photoreceptor => {
                self.yaw_rad = 0.48;
                self.pitch_rad = 0.20;
                self.distance_um = 27.0;
                self.target_um = Vec3::new(0.0, 1.2, 0.0);
            }
            CellType::Cardiomyocyte => {
                self.yaw_rad = 0.38;
                self.pitch_rad = 0.28;
                self.distance_um = 26.0;
                self.target_um = Vec3::ZERO;
            }
            CellType::Spermatozoon => {
                self.yaw_rad = 0.44;
                self.pitch_rad = 0.22;
                self.distance_um = 25.0;
                self.target_um = Vec3::new(4.2, 0.0, 0.0);
            }
            CellType::Hepatocyte => {
                self.yaw_rad = 0.46;
                self.pitch_rad = 0.28;
                self.distance_um = 31.5;
                self.target_um = Vec3::ZERO;
            }
            CellType::PancreaticBeta => {
                self.yaw_rad = 0.46;
                self.pitch_rad = 0.28;
                self.distance_um = 25.5;
                self.target_um = Vec3::ZERO;
            }
            CellType::Adipocyte => {
                self.yaw_rad = 0.46;
                self.pitch_rad = 0.28;
                self.distance_um = 29.5;
                self.target_um = Vec3::ZERO;
            }
            CellType::InnerEarHairCell => {
                self.yaw_rad = 0.48;
                self.pitch_rad = 0.20;
                self.distance_um = 33.5;
                self.target_um = Vec3::new(0.0, 2.2, 0.0);
            }
            CellType::PlantGuardCell => {
                self.yaw_rad = 0.22;
                self.pitch_rad = 0.20;
                self.distance_um = 34.0;
                self.target_um = Vec3::new(7.4, 0.0, 0.0);
            }
            CellType::Platelet => {
                self.yaw_rad = 0.42;
                self.pitch_rad = 0.38;
                self.distance_um = 18.0;
                self.target_um = Vec3::ZERO;
            }
            CellType::Bacterium | CellType::Cyanobacterium | CellType::Archaeon => {
                self.yaw_rad = 0.44;
                self.pitch_rad = 0.26;
                self.distance_um = 23.0;
                self.target_um = Vec3::ZERO;
            }
            CellType::MarineDiatom => {
                self.yaw_rad = 0.50;
                self.pitch_rad = 0.34;
                self.distance_um = 23.5;
                self.target_um = Vec3::ZERO;
            }
            CellType::Dinoflagellate => {
                self.yaw_rad = 0.46;
                self.pitch_rad = 0.26;
                self.distance_um = 25.5;
                self.target_um = Vec3::ZERO;
            }
            CellType::Euglena => {
                self.yaw_rad = 0.40;
                self.pitch_rad = 0.24;
                self.distance_um = 24.0;
                self.target_um = Vec3::new(1.5, 0.0, 0.0);
            }
            CellType::HumanOocyte => {
                self.yaw_rad = 0.52;
                self.pitch_rad = 0.30;
                self.distance_um = 37.5;
                self.target_um = Vec3::new(0.0, 0.4, 0.0);
            }
            CellType::ReptileOvum => {
                self.yaw_rad = 0.48;
                self.pitch_rad = 0.34;
                self.distance_um = 32.5;
                self.target_um = Vec3::new(0.0, 1.4, 0.0);
            }
        }
    }

    pub fn focus_on(&mut self, world_pos: Vec3, distance_um: f32) {
        self.target_um = world_pos;
        self.distance_um = distance_um.clamp(7.5, 22.0);
    }

    /// Smoothly interpolates toward `goal` and returns `true` once converged.
    pub fn lerp_towards(&mut self, goal: &OrbitCamera3D, alpha: f32) -> bool {
        let a = alpha.clamp(0.01, 1.0);
        self.yaw_rad += (goal.yaw_rad - self.yaw_rad) * a;
        self.pitch_rad += (goal.pitch_rad - self.pitch_rad) * a;
        self.distance_um += (goal.distance_um - self.distance_um) * a;
        self.target_um = self.target_um.lerp(goal.target_um, a);
        let converged = (goal.distance_um - self.distance_um).abs() < 0.05
            && (goal.target_um - self.target_um).length() < 0.03
            && (goal.yaw_rad - self.yaw_rad).abs() < 0.004
            && (goal.pitch_rad - self.pitch_rad).abs() < 0.004;
        if converged {
            self.yaw_rad = goal.yaw_rad;
            self.pitch_rad = goal.pitch_rad;
            self.distance_um = goal.distance_um;
            self.target_um = goal.target_um;
        }
        converged
    }
}

#[derive(Debug, Clone)]
pub struct PickedOrganelleInfo {
    pub kind: OrganelleKind,
    pub position_um: Vec3,
    pub speed_um_s: f32,
    pub radius_um: f32,
    pub extra_note: String,
}

#[derive(Debug, Clone)]
pub struct PickableBody {
    pub kind: OrganelleKind,
    pub center: Vec3,
    pub radius_um: f32,
    pub speed_um_s: f32,
    pub extra_note: String,
}

#[derive(Debug, Clone)]
pub struct CalloutAnchor {
    pub kind: OrganelleKind,
    pub world_pos: Vec3,
    pub label: &'static str,
}

pub struct Scene3DFrame {
    pub opaque_spheres: Vec<GpuInstanceRaw>,
    pub opaque_capsules: Vec<GpuInstanceRaw>,
    pub opaque_mitos: Vec<GpuInstanceRaw>,
    pub opaque_chloros: Vec<GpuInstanceRaw>,
    pub opaque_tori: Vec<GpuInstanceRaw>,
    pub opaque_crystals: Vec<GpuInstanceRaw>,
    pub translucent_spheres: Vec<GpuInstanceRaw>,
    pub translucent_capsules: Vec<GpuInstanceRaw>,
    pub pickables: Vec<PickableBody>,
    pub callouts: Vec<CalloutAnchor>,
}

impl Default for Scene3DFrame {
    fn default() -> Self {
        Self {
            opaque_spheres: Vec::with_capacity(512),
            opaque_capsules: Vec::with_capacity(1024),
            opaque_mitos: Vec::with_capacity(64),
            opaque_chloros: Vec::with_capacity(48),
            opaque_tori: Vec::with_capacity(64),
            opaque_crystals: Vec::with_capacity(48),
            translucent_spheres: Vec::with_capacity(64),
            translucent_capsules: Vec::with_capacity(64),
            pickables: Vec::with_capacity(384),
            callouts: Vec::with_capacity(16),
        }
    }
}

impl Scene3DFrame {
    pub fn clear(&mut self) {
        self.opaque_spheres.clear();
        self.opaque_capsules.clear();
        self.opaque_mitos.clear();
        self.opaque_chloros.clear();
        self.opaque_tori.clear();
        self.opaque_crystals.clear();
        self.translucent_spheres.clear();
        self.translucent_capsules.clear();
        self.pickables.clear();
        self.callouts.clear();
    }

    pub fn total_gpu_instances(&self) -> usize {
        self.opaque_spheres.len()
            + self.opaque_capsules.len()
            + self.opaque_mitos.len()
            + self.opaque_chloros.len()
            + self.opaque_tori.len()
            + self.opaque_crystals.len()
            + self.translucent_spheres.len()
            + self.translucent_capsules.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MembraneCacheKey {
    cell_type: CellType,
    immune_subtype: ImmuneCellSubtype,
    stage_phi: i32,
    turgor_q: i32,
    amoeba_t_q: i32,
    meiosis_tetrad_q: i32,
    cell_plate_q: i32,
    pm_vis: bool,
    wall_vis: bool,
    vac_vis: bool,
    cell_plate_vis: bool,
    myelin_vis: bool,
    er_vis: bool,
    golgi_vis: bool,
    golgi_frag: bool,
    ne_ok: bool,
    pinch_active: bool,
    twin_nuclei: bool,
    abscission_complete: bool,
    daughter_sep_q: i32,
    env_mode: bool,
    sperm_triggered: bool,
}

pub struct MembraneMeshCache {
    last_key: Option<MembraneCacheKey>,
    pub opaque_vertices: Arc<Vec<SurfaceVertex>>,
    pub opaque_indices: Arc<Vec<u32>>,
    pub vertices: Arc<Vec<SurfaceVertex>>,
    pub indices: Arc<Vec<u32>>,
    pub version: u64,
}

impl Default for MembraneMeshCache {
    fn default() -> Self {
        Self {
            last_key: None,
            opaque_vertices: Arc::new(Vec::new()),
            opaque_indices: Arc::new(Vec::new()),
            vertices: Arc::new(Vec::new()),
            indices: Arc::new(Vec::new()),
            version: 1,
        }
    }
}

impl MembraneMeshCache {
    pub fn update_if_needed(&mut self, world: &IntracellularWorld) {
        let m = &world.morphology;
        let vis = &world.visibility;
        let pm_vis = vis.is_visible(OrganelleKind::PlasmaMembrane);
        let wall_vis = match m.cell_type {
            CellType::PlantParenchyma => vis.is_visible(OrganelleKind::CellWallPlasmodesmata),
            CellType::FungalBuddingYeast => vis.is_visible(OrganelleKind::FungalCellWallBudScars),
            CellType::ProtistAmoebaProteus => vis.is_visible(OrganelleKind::EctoplasmGelHyalineCap),
            CellType::ApicomplexanTachyzoite => {
                vis.is_visible(OrganelleKind::InnerMembraneComplexGlideosome)
            }
            _ => false,
        };
        let er_vis = vis.is_visible(OrganelleKind::RoughEr);
        let golgi_vis = vis.is_visible(OrganelleKind::GolgiApparatus);
        let vac_vis = vis.is_visible(OrganelleKind::CentralVacuole);
        let cell_plate_vis = vis.is_visible(OrganelleKind::PhragmoplastCellPlate);
        let myelin_vis = vis.is_visible(OrganelleKind::MyelinInternodeSheath);
        let golgi_frag = m.golgi_fragmentation > 0.35;
        let ne_ok = m.nuclear_envelope_integrity > 0.25;
        let key = MembraneCacheKey {
            cell_type: m.cell_type,
            immune_subtype: m.immune_subtype,
            stage_phi: match m.stage {
                crate::cell_cycle::CellCycleStage::Movement => -2,
                crate::cell_cycle::CellCycleStage::Environment => -3,
                crate::cell_cycle::CellCycleStage::FinalCytokinesis => -4,
                crate::cell_cycle::CellCycleStage::G0Quiescence => -1,
                _ => (m.phi * 300.0) as i32,
            },
            turgor_q: (m.protoplast_turgor_scale * 200.0) as i32,
            amoeba_t_q: if m.cell_type == CellType::ProtistAmoebaProteus {
                (m.amoeba_motility_time_s * 60.0) as i32
            } else {
                0
            },
            meiosis_tetrad_q: if m.cell_type == CellType::AnimalMeiosis {
                (m.meiosis_tetrad_split * 200.0) as i32
            } else {
                0
            },
            cell_plate_q: if m.cell_type == CellType::PlantParenchyma {
                (m.cell_plate_radius_frac * 200.0) as i32
            } else {
                0
            },
            pm_vis,
            wall_vis,
            vac_vis,
            cell_plate_vis,
            myelin_vis,
            er_vis,
            golgi_vis,
            golgi_frag,
            ne_ok,
            pinch_active: (m.furrow_pinch * 200.0) as i32 > 0,
            twin_nuclei: m.twin_daughter_nuclei,
            abscission_complete: m.abscission_complete,
            daughter_sep_q: (m.daughter_separation_um * 100.0) as i32,
            env_mode: m.environment_mode,
            sperm_triggered: m.cell_type == CellType::Spermatozoon && m.cnidocyte_discharge > 0.05,
        };
        if self.last_key == Some(key) {
            return;
        }
        self.last_key = Some(key);

        let mut opaque_verts = Vec::with_capacity(2800);
        let mut opaque_inds = Vec::with_capacity(6400);
        let mut verts = Vec::with_capacity(3800);
        let mut indices = Vec::with_capacity(9600);

        // Build sculpted volumetric Rough ER cisternae & curved Golgi stacks in `opaque_verts`
        build_sculpted_endomembrane_meshes(world, &mut opaque_verts, &mut opaque_inds);

        if pm_vis {
            let pm_col = OrganelleKind::PlasmaMembrane.rgba_f32();
            if m.abscission_complete && m.cell_type != CellType::AnimalMeiosis {
                let sep = m.daughter_separation_um;
                let r_d = crate::organelles::separated_daughter_radius(m);
                let col = match m.cell_type {
                    CellType::Osteocyte => [0.24, 0.78, 0.92, 0.28],
                    CellType::AlveolarPneumocyte => [0.72, 0.90, 0.96, 0.24],
                    CellType::PlantParenchyma => [0.58, 0.88, 0.62, 0.24],
                    CellType::Bacterium => [0.68, 0.90, 0.62, 0.24],
                    CellType::Cyanobacterium => [0.34, 0.84, 0.78, 0.24],
                    CellType::Archaeon => [0.84, 0.56, 0.96, 0.26],
                    _ => pm_col,
                };
                for sign in [-1.0_f32, 1.0_f32] {
                    let center = Vec3::new(sign * sep, 0.0, 0.0);
                    let start_v = verts.len();
                    match m.cell_type {
                        CellType::PlantParenchyma
                        | CellType::IntestinalEnterocyte
                        | CellType::Hepatocyte => {
                            push_rounded_box_surface(
                                &mut verts,
                                &mut indices,
                                28,
                                36,
                                Vec3::splat(r_d * 0.94),
                                1.45,
                                col,
                                [1.0, 0.42, 0.85, 5.0],
                            );
                            for v in &mut verts[start_v..] {
                                v.pos[0] += center.x;
                            }
                        }
                        CellType::Bacterium | CellType::Cyanobacterium => {
                            let ryz_d = r_d * 0.78;
                            push_rounded_box_surface(
                                &mut verts,
                                &mut indices,
                                28,
                                36,
                                Vec3::new(r_d * 1.18, ryz_d, ryz_d),
                                r_d * 0.62,
                                col,
                                [1.0, 0.42, 0.85, 5.0],
                            );
                            for v in &mut verts[start_v..] {
                                v.pos[0] += center.x;
                            }
                        }
                        CellType::MarineDiatom => {
                            push_pillbox_frustule_surface(
                                &mut verts,
                                &mut indices,
                                40,
                                r_d * 0.95,
                                r_d * 0.68,
                                0.55,
                                [0.54, 0.88, 0.96, 0.24],
                                [1.0, 0.34, 0.82, 18.0],
                            );
                            for v in &mut verts[start_v..] {
                                v.pos[0] += center.x;
                            }
                        }
                        _ => {
                            push_ellipsoid_surface(
                                &mut verts,
                                &mut indices,
                                28,
                                36,
                                center,
                                Vec3::splat(r_d),
                                col,
                                [1.0, 0.42, 0.85, if m.cell_type == CellType::Archaeon { 22.0 } else { 5.0 }],
                            );
                        }
                    }
                }
            } else {
                match m.cell_type {
                    CellType::AnimalSomatic
                    | CellType::ImmuneLeukocyte
                    | CellType::Osteocyte
                    | CellType::AlveolarPneumocyte => {
                        let hx = m.half_axis_x_um;
                        let ryz = m.radius_yz_um;
                        let pinch = m.furrow_pinch;
                        let col = if m.cell_type == CellType::Osteocyte {
                            [0.24, 0.78, 0.92, 0.28]
                        } else if m.cell_type == CellType::AlveolarPneumocyte {
                            [0.72, 0.90, 0.96, 0.24]
                        } else {
                            pm_col
                        };
                        push_x_profile_surface(
                            &mut verts,
                            &mut indices,
                            36,
                            44,
                            -hx,
                            hx,
                            col,
                            [1.0, 0.42, 0.85, 5.0],
                            |x, _th| (0.0, cell_transverse_radius_at_x(x, hx, ryz, pinch)),
                        );
                    }
                    CellType::Erythrocyte => {
                        let r_max = m.half_axis_x_um.max(3.5);
                        let stacks = 34usize;
                        let slices = 48usize;
                        let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
                        for i in 0..=stacks {
                            let phi = (i as f32 / stacks as f32) * std::f32::consts::PI;
                            let (sp, cp) = phi.sin_cos();
                            let r_xz = r_max * sp;
                            let u2 = sp * sp;
                            let u4 = u2 * u2;
                            let camber_y = crate::organelles::erythrocyte_camber_y(r_xz, r_max, m);
                            // cp = ±sqrt(1 - sp^2), so cp * poly(u) matches ±erythrocyte_half_thickness_at_r(r_xz, r_max) identically.
                            let y = camber_y + cp * (0.48 + 1.65 * u2 - 0.72 * u4) * 2.25;
                            for j in 0..=slices {
                                let th = (j as f32 / slices as f32) * std::f32::consts::TAU;
                                let (st, ct) = th.sin_cos();
                                positions.push(Vec3::new(r_xz * st, y, r_xz * ct));
                            }
                        }
                        push_indexed_grid(
                            &mut verts,
                            &mut indices,
                            stacks,
                            slices,
                            &positions,
                            [0.84, 0.16, 0.22, 0.36],
                            [1.0, 0.38, 0.82, 5.0],
                        );
                    }
                CellType::SkeletalMyocyte | CellType::Cardiomyocyte | CellType::Bacterium | CellType::Cyanobacterium => {
                    let ryz = m.radius_yz_um;
                    let col = match m.cell_type {
                        CellType::Bacterium => [0.68, 0.90, 0.62, 0.24],
                        CellType::Cyanobacterium => [0.34, 0.84, 0.78, 0.24],
                        _ => [0.92, 0.56, 0.54, 0.22],
                    };
                    push_rounded_box_surface(
                        &mut verts,
                        &mut indices,
                        36,
                        48,
                        Vec3::new(m.half_axis_x_um, ryz, ryz),
                        ryz * 0.85,
                        col,
                        [1.0, 0.42, 0.85, 5.0],
                    );
                    if m.cell_type == CellType::Bacterium || m.cell_type == CellType::Cyanobacterium {
                        // Gram-negative Peptidoglycan Wall + LPS Outer Membrane / Mucilaginous Sheath
                        let wall_off = if m.cell_type == CellType::Cyanobacterium { 0.44 } else { 0.36 };
                        let wall_col = if m.cell_type == CellType::Cyanobacterium {
                            [0.22, 0.76, 0.72, 0.20]
                        } else {
                            [0.44, 0.78, 0.56, 0.19]
                        };
                        push_rounded_box_surface(
                            &mut verts,
                            &mut indices,
                            36,
                            48,
                            Vec3::new(m.half_axis_x_um + wall_off, ryz + wall_off, ryz + wall_off),
                            (ryz + wall_off) * 0.85,
                            wall_col,
                            [1.0, 0.36, 0.78, 20.0],
                        );
                    }
                }
                CellType::Photoreceptor => {
                    push_photoreceptor_surface(
                        &mut verts,
                        &mut indices,
                        64,
                        48,
                        m,
                        [0.64, 0.84, 0.96, 0.22],
                        [1.0, 0.42, 0.85, 5.0],
                    );
                }
                CellType::InnerEarHairCell => {
                    let hx = m.half_axis_x_um;
                    let hy = m.radius_yz_um;
                    push_rounded_box_surface(
                        &mut verts,
                        &mut indices,
                        36,
                        44,
                        Vec3::new(hx, hy, hx * 0.96),
                        hx * 0.72,
                        [0.64, 0.84, 0.96, 0.22],
                        [1.0, 0.42, 0.85, 5.0],
                    );
                }
                CellType::Hepatocyte => {
                    push_rounded_box_surface(
                        &mut verts,
                        &mut indices,
                        36,
                        48,
                        Vec3::new(m.half_axis_x_um, m.radius_yz_um, m.radius_yz_um * 0.92),
                        2.35,
                        [0.86, 0.66, 0.52, 0.24],
                        [1.0, 0.42, 0.85, 5.0],
                    );
                }
                CellType::MarineDiatom => {
                    let rx = m.half_axis_x_um;
                    let hy = m.radius_yz_um;
                    push_pillbox_frustule_surface(
                        &mut verts,
                        &mut indices,
                        64,
                        rx,
                        hy,
                        0.75,
                        [0.54, 0.88, 0.96, 0.24],
                        [1.0, 0.34, 0.82, 18.0],
                    );
                }
                CellType::Platelet => {
                    let rx = m.half_axis_x_um;
                    let ry = m.radius_yz_um;
                    let mut positions = Vec::with_capacity(33 * 45);
                    for i in 0..=32 {
                        let phi = (i as f32 / 32.0) * std::f32::consts::PI;
                        let (sp, cp) = phi.sin_cos();
                        for j in 0..=44 {
                            let th = (j as f32 / 44.0) * std::f32::consts::TAU;
                            let (st, ct) = th.sin_cos();
                            positions.push(Vec3::new(rx * sp * ct, ry * cp, rx * 0.88 * sp * st));
                        }
                    }
                    push_indexed_grid(
                        &mut verts,
                        &mut indices,
                        32,
                        44,
                        &positions,
                        [0.84, 0.72, 0.94, 0.28],
                        [1.0, 0.42, 0.85, 5.0],
                    );
                }
                CellType::PlantGuardCell => {
                    let hx = m.half_axis_x_um;
                    let hy = m.radius_yz_um;
                    let ny = 36usize;
                    let nt = 44usize;
                    let mut positions = Vec::with_capacity((ny + 1) * (nt + 1));
                    for iy in 0..=ny {
                        // Reverse phi (pi -> 0 -> y from +hy down to -hy) so CCW winding gives outward normals!
                        let phi = (iy as f32 / ny as f32) * std::f32::consts::PI;
                        let (sp, cp) = phi.sin_cos();
                        let y = hy * cp;
                        let x_shift = crate::organelles::guard_cell_x_shift(y, m);
                        for it in 0..=nt {
                            let th = (it as f32 / nt as f32) * std::f32::consts::TAU;
                            let (st, ct) = th.sin_cos();
                            let local_x_raw = hx * sp * ct;
                            let local_x = if local_x_raw > 0.0 { local_x_raw / 1.18 } else { local_x_raw };
                            let z = hy * sp * st;
                            positions.push(Vec3::new(x_shift + local_x, y, z));
                        }
                    }
                    push_indexed_grid(
                        &mut verts,
                        &mut indices,
                        ny,
                        nt,
                        &positions,
                        [0.56, 0.88, 0.62, 0.24],
                        [1.0, 0.42, 0.85, 5.0],
                    );
                }
                CellType::Euglena => {
                    let hx = m.half_axis_x_um;
                    push_x_profile_surface(
                        &mut verts,
                        &mut indices,
                        40,
                        44,
                        -hx,
                        hx,
                        [0.56, 0.88, 0.62, 0.24],
                        [1.0, 0.40, 0.82, 24.0],
                        |x, _th| (0.0, crate::organelles::euglena_radius_at_x(x, m)),
                    );
                }
                CellType::Spermatozoon
                | CellType::PancreaticBeta
                | CellType::Adipocyte
                | CellType::Archaeon
                | CellType::Dinoflagellate
                | CellType::HumanOocyte
                | CellType::ReptileOvum => {
                    let hx = m.half_axis_x_um;
                    let ryz = m.radius_yz_um;
                    let pinch = m.furrow_pinch;
                    let col = match m.cell_type {
                        CellType::Archaeon => [0.84, 0.56, 0.96, 0.22],
                        CellType::Dinoflagellate => [0.46, 0.86, 0.98, 0.26],
                        CellType::Adipocyte => [0.96, 0.84, 0.48, 0.22],
                        CellType::HumanOocyte => [0.96, 0.78, 0.84, 0.22],
                        CellType::ReptileOvum => [0.96, 0.88, 0.62, 0.24],
                        _ => pm_col,
                    };
                    let pat_id = if m.cell_type == CellType::Dinoflagellate {
                        21.0
                    } else if m.cell_type == CellType::Archaeon {
                        22.0
                    } else {
                        5.0
                    };
                    push_x_profile_surface(
                        &mut verts,
                        &mut indices,
                        36,
                        44,
                        -hx,
                        hx,
                        col,
                        [1.0, 0.42, 0.85, pat_id],
                        |x, _th| (0.0, cell_transverse_radius_at_x(x, hx, ryz, pinch)),
                    );
                    if m.cell_type == CellType::Archaeon {
                        // Inner branched-ether tetraether lipid monolayer inside outer crystalline S-layer
                        push_x_profile_surface(
                            &mut verts,
                            &mut indices,
                            30,
                            36,
                            -(hx - 0.34),
                            hx - 0.34,
                            [0.64, 0.36, 0.82, 0.16],
                            [1.5, 0.40, 0.70, 5.0],
                            |x, _th| (0.0, cell_transverse_radius_at_x(x, (hx - 0.34).max(2.0), (ryz - 0.34).max(2.0), pinch)),
                        );
                    }
                }
                CellType::IntestinalEnterocyte => {
                    push_rounded_box_surface(
                        &mut verts,
                        &mut indices,
                        36,
                        48,
                        Vec3::new(
                            m.half_axis_x_um,
                            crate::organelles::enterocyte_half_y(m),
                            m.radius_yz_um,
                        ),
                        1.35,
                        [0.94, 0.80, 0.62, 0.24],
                        [1.0, 0.42, 0.85, 5.0],
                    );
                }
                CellType::CnidarianCnidocyte => {
                    push_rounded_box_surface(
                        &mut verts,
                        &mut indices,
                        36,
                        48,
                        Vec3::new(
                            m.half_axis_x_um,
                            crate::organelles::cnidocyte_half_y(m),
                            m.radius_yz_um,
                        ),
                        crate::organelles::cnidocyte_corner_r(m),
                        [0.64, 0.88, 0.94, 0.24],
                        [1.0, 0.42, 0.85, 5.0],
                    );
                }
                CellType::AnimalMeiosis => {
                    if m.meiosis_tetrad_split < 0.08 {
                        let hx = m.half_axis_x_um;
                        let ryz = m.radius_yz_um;
                        let pinch = m.furrow_pinch;
                        push_x_profile_surface(
                            &mut verts,
                            &mut indices,
                            36,
                            44,
                            -hx,
                            hx,
                            pm_col,
                            [1.0, 0.42, 0.85, 5.0],
                            |x, _th| (0.0, cell_transverse_radius_at_x(x, hx, ryz, pinch)),
                        );
                    } else {
                        push_meiosis_tetrad_surface(
                            &mut verts,
                            &mut indices,
                            m,
                            pm_col,
                            [1.0, 0.42, 0.85, 5.0],
                        );
                    }
                }
                CellType::PlantParenchyma => {
                    let s = m.protoplast_turgor_scale;
                    push_rounded_box_surface(
                        &mut verts,
                        &mut indices,
                        40,
                        52,
                        Vec3::new(m.half_axis_x_um * s, m.radius_yz_um * s, m.radius_yz_um * s),
                        1.8 * s,
                        pm_col,
                        [1.0, 0.42, 0.85, 5.0],
                    );
                }
                CellType::FungalBuddingYeast => {
                    let s = m.protoplast_turgor_scale;
                    push_ellipsoid_surface(
                        &mut verts,
                        &mut indices,
                        24,
                        32,
                        Vec3::new(-3.8, 0.0, 0.0),
                        Vec3::new(7.4 * s, 6.3 * s, 6.3 * s),
                        pm_col,
                        [1.0, 0.42, 0.85, 5.0],
                    );
                    if m.yeast_bud_growth > 0.06 {
                        let bg = m.yeast_bud_growth;
                        let brx = (5.8 * bg * s).max(0.45);
                        let bryz = (5.0 * bg * s).max(0.42);
                        push_ellipsoid_surface(
                            &mut verts,
                            &mut indices,
                            18,
                            26,
                            Vec3::new(m.yeast_neck_x_um + brx * 0.78, 0.0, 0.0),
                            Vec3::new(brx, bryz, bryz),
                            pm_col,
                            [1.0, 0.42, 0.85, 5.0],
                        );
                    }
                }
                CellType::ProtistAmoebaProteus => {
                    let lobes = amoeba_dynamic_lobes(m);
                    push_amoeba_surface(
                        &mut verts,
                        &mut indices,
                        m,
                        &lobes,
                        1.0,
                        pm_col,
                        [1.0, 0.42, 0.85, 5.0],
                    );
                }
                CellType::MammalianNeuron => {
                    let out = m.neuron_outgrowth;
                    let x_min = -4.2 * out - 4.85;
                    let x_max = if out > 0.05 {
                        -4.2 * out + 4.85 + 12.8 * out
                    } else {
                        m.half_axis_x_um
                    };
                    push_x_profile_surface(
                        &mut verts,
                        &mut indices,
                        40,
                        32,
                        x_min,
                        x_max,
                        pm_col,
                        [1.0, 0.42, 0.85, 5.0],
                        |x, _th| (0.0, neuron_radius_at_x(x, m)),
                    );
                }
                CellType::CiliateParamecium => {
                    let hx = m.half_axis_x_um;
                    push_x_profile_surface(
                        &mut verts,
                        &mut indices,
                        40,
                        44,
                        -hx,
                        hx,
                        pm_col,
                        [1.0, 0.42, 0.85, 5.0],
                        |x, th| (0.0, paramecium_radius_at_x_theta(x, th, m)),
                    );
                }
                CellType::ApicomplexanTachyzoite => {
                    let hx = m.half_axis_x_um;
                    push_x_profile_surface(
                        &mut verts,
                        &mut indices,
                        36,
                        36,
                        -hx,
                        hx,
                        pm_col,
                        [1.0, 0.42, 0.85, 5.0],
                        |x, _th| apicomplexan_spine_and_radius(x, m),
                    );
                }
                }
            }
        }

        if wall_vis {
            match m.cell_type {
                CellType::PlantParenchyma => {
                    if m.abscission_complete {
                        let sep = m.daughter_separation_um;
                        let r_d = crate::organelles::separated_daughter_radius(m);
                        let mut wc = OrganelleKind::CellWallPlasmodesmata.rgba_f32();
                        wc[3] = 0.22;
                        for sign in [-1.0_f32, 1.0_f32] {
                            let start_v = verts.len();
                            push_rounded_box_surface(
                                &mut verts,
                                &mut indices,
                                26,
                                34,
                                Vec3::splat(r_d * 0.94 + 0.48),
                                1.75,
                                wc,
                                [1.5, 0.35, 0.72, 5.0],
                            );
                            for v in &mut verts[start_v..] {
                                v.pos[0] += sign * sep;
                            }
                        }
                    } else {
                        let mut wc = OrganelleKind::CellWallPlasmodesmata.rgba_f32();
                        wc[3] = 0.22;
                        push_rounded_box_surface(
                            &mut verts,
                            &mut indices,
                            38,
                            52,
                            Vec3::new(
                                m.half_axis_x_um + 0.58,
                                m.radius_yz_um + 0.58,
                                m.radius_yz_um + 0.58,
                            ),
                            2.15,
                            wc,
                            [1.5, 0.35, 0.72, 5.0],
                        );
                        let mut inner_wc = wc;
                        inner_wc[3] = 0.14;
                        push_rounded_box_surface(
                            &mut verts,
                            &mut indices,
                            34,
                            46,
                            Vec3::new(
                                m.half_axis_x_um + 0.38,
                                m.radius_yz_um + 0.38,
                                m.radius_yz_um + 0.38,
                            ),
                            1.98,
                            inner_wc,
                            [1.5, 0.35, 0.50, 5.0],
                        );
                    }
                }
                CellType::FungalBuddingYeast => {
                    let s = m.protoplast_turgor_scale;
                    let mut wc = OrganelleKind::FungalCellWallBudScars.rgba_f32();
                    wc[3] = 0.22;
                    if m.abscission_complete {
                        let sep = m.daughter_separation_um;
                        let r_d = crate::organelles::separated_daughter_radius(m);
                        for sign in [-1.0_f32, 1.0_f32] {
                            push_ellipsoid_surface(
                                &mut verts,
                                &mut indices,
                                20,
                                28,
                                Vec3::new(sign * sep, 0.0, 0.0),
                                Vec3::splat(r_d + 0.32),
                                wc,
                                [1.5, 0.35, 0.65, 5.0],
                            );
                        }
                    } else {
                        push_ellipsoid_surface(
                            &mut verts,
                            &mut indices,
                            20,
                            28,
                            Vec3::new(-3.8, 0.0, 0.0),
                            Vec3::new(7.4 * s + 0.34, 6.3 * s + 0.34, 6.3 * s + 0.34),
                            wc,
                            [1.5, 0.35, 0.65, 5.0],
                        );
                        let mut inner_wc = wc;
                        inner_wc[3] = 0.13;
                        push_ellipsoid_surface(
                            &mut verts,
                            &mut indices,
                            18,
                            24,
                            Vec3::new(-3.8, 0.0, 0.0),
                            Vec3::new(7.4 * s + 0.18, 6.3 * s + 0.18, 6.3 * s + 0.18),
                            inner_wc,
                            [1.5, 0.35, 0.45, 5.0],
                        );
                        if m.yeast_bud_growth > 0.06 {
                            let bg = m.yeast_bud_growth;
                            let brx = (5.8 * bg * s).max(0.45) + 0.30;
                            let bryz = (5.0 * bg * s).max(0.42) + 0.30;
                            push_ellipsoid_surface(
                                &mut verts,
                                &mut indices,
                                16,
                                22,
                                Vec3::new(m.yeast_neck_x_um + (brx - 0.30) * 0.78, 0.0, 0.0),
                                Vec3::new(brx, bryz, bryz),
                                wc,
                                [1.5, 0.35, 0.65, 5.0],
                            );
                        }
                    }
                }
                CellType::ProtistAmoebaProteus => {
                    let lobes = amoeba_dynamic_lobes(m);
                    let mut ec = OrganelleKind::EctoplasmGelHyalineCap.rgba_f32();
                    ec[3] = 0.15;
                    push_amoeba_surface(
                        &mut verts,
                        &mut indices,
                        m,
                        &lobes,
                        0.94,
                        ec,
                        [1.5, 0.45, 0.50, 0.0],
                    );
                }
                CellType::ApicomplexanTachyzoite => {
                    let hx = m.half_axis_x_um;
                    let mut ic = OrganelleKind::InnerMembraneComplexGlideosome.rgba_f32();
                    ic[3] = 0.22;
                    push_x_profile_surface(
                        &mut verts,
                        &mut indices,
                        28,
                        28,
                        -hx * 0.92,
                        hx * 0.88,
                        ic,
                        [1.5, 0.45, 0.72, 5.0],
                        |x, _th| {
                            let (sy, r) = apicomplexan_spine_and_radius(x, m);
                            (sy, r * 0.92)
                        },
                    );
                }
                _ => {}
            }
        }

        // Cutaway Plant Central Vacuole Tonoplast surface (PlantParenchyma & turgor-gated PlantGuardCell)
        if matches!(
            m.cell_type,
            CellType::PlantParenchyma | CellType::PlantGuardCell
        ) && vac_vis
        {
            let mut vac_col = OrganelleKind::CentralVacuole.rgba_f32();
            vac_col[3] = if m.cell_type == CellType::PlantGuardCell {
                0.28
            } else {
                0.25
            };
            let vacs = active_plant_vacuoles(m);
            if m.cell_type == CellType::PlantGuardCell {
                for &(vc, vr) in &vacs {
                    push_ellipsoid_surface(
                        &mut verts,
                        &mut indices,
                        28,
                        36,
                        vc,
                        vr,
                        vac_col,
                        [1.8, 0.45, 0.72, 5.0],
                    );
                }
            } else {
                let vac_corner_r = plant_vacuole_corner_radius(m);
                if m.vacuole_bipolar_split < 0.35 {
                    if let Some(&(vc, vr)) = vacs.first() {
                        push_rounded_box_surface_at(
                            &mut verts,
                            &mut indices,
                            32,
                            44,
                            vc,
                            vr,
                            vac_corner_r,
                            vac_col,
                            [1.8, 0.45, 0.72, 5.0],
                        );
                    }
                } else {
                    let mut split_col = vac_col;
                    split_col[3] = 0.20;
                    for &(vc, vr) in &vacs {
                        push_rounded_box_surface_at(
                            &mut verts,
                            &mut indices,
                            26,
                            34,
                            vc,
                            vr,
                            vac_corner_r,
                            split_col,
                            [2.6, 0.45, 0.72, 5.0],
                        );
                    }
                }
            }
        }

        // Single-sheet radial Plant Phragmoplast Cell Plate (avoids double-sided ellipsoid alpha banding)
        if m.cell_type == CellType::PlantParenchyma
            && cell_plate_vis
            && m.cell_plate_radius_frac > 0.06
        {
            let plate_r = m.cell_plate_radius_frac * m.radius_yz_um * 0.92;
            let cp_col = OrganelleKind::PhragmoplastCellPlate.rgba_f32();
            push_cell_plate_disc_surface(&mut verts, &mut indices, plate_r, cp_col);
        }

        // Tapered paranodal-beveled Neuron Myelin Internode sheaths (cutaway-aware)
        if m.cell_type == CellType::MammalianNeuron && myelin_vis && m.neuron_outgrowth > 0.45 {
            let out_g = m.neuron_outgrowth;
            let mut my_col = OrganelleKind::MyelinInternodeSheath.rgba_f32();
            my_col[3] = 0.48;
            for &ix_mid in &[5.15_f32, 8.45, 11.75] {
                let x0 = ix_mid * out_g - 1.18 * out_g;
                let x1 = ix_mid * out_g + 1.18 * out_g;
                let span = (x1 - x0).max(0.2);
                push_x_profile_surface(
                    &mut verts,
                    &mut indices,
                    18,
                    26,
                    x0,
                    x1,
                    my_col,
                    [1.8, 0.38, 0.68, 5.0],
                    |x, _th| {
                        let u = ((x - x0) / span).clamp(0.0, 1.0);
                        let smooth = |a: f32, b: f32, v: f32| {
                            let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
                            t * t * (3.0 - 2.0 * t)
                        };
                        let bevel = smooth(0.0, 0.18, u) * smooth(0.0, 0.18, 1.0 - u);
                        let incisure = 0.025 * (u * 12.0).sin() * bevel;
                        (0.0, 0.72 + 0.36 * bevel + incisure)
                    },
                );
            }
        }

        // Smooth cutaway-aware Mineralized Hydroxyapatite Lacunar Matrix Shell around Bone Osteocyte
        if m.cell_type == CellType::Osteocyte && pm_vis {
            let hx_lac = m.half_axis_x_um + 1.65;
            let ryz_lac = m.radius_yz_um + 1.65;
            push_x_profile_surface(
                &mut verts,
                &mut indices,
                34,
                42,
                -hx_lac,
                hx_lac,
                [0.92, 0.86, 0.72, 0.44],
                [1.5, 0.38, 0.56, 5.0],
                |x, _th| (0.0, cell_transverse_radius_at_x(x, hx_lac, ryz_lac, m.furrow_pinch)),
            );
            let hx_outer = m.half_axis_x_um + 2.35;
            let ryz_outer = m.radius_yz_um + 2.35;
            push_x_profile_surface(
                &mut verts,
                &mut indices,
                30,
                38,
                -hx_outer,
                hx_outer,
                [0.88, 0.82, 0.68, 0.26],
                [1.5, 0.35, 0.42, 5.0],
                |x, _th| (0.0, cell_transverse_radius_at_x(x, hx_outer, ryz_outer, m.furrow_pinch)),
            );
        }

        // Open-ended translucent pulmonary capillary endothelial sleeve beneath Alveolar Pneumocyte
        if m.cell_type == CellType::AlveolarPneumocyte && pm_vis {
            let cap_y = -m.radius_yz_um - 2.35;
            let cap_r = 1.62_f32;
            let cap_half_len = if m.environment_mode { 16.2_f32 } else { 9.6_f32 };
            push_open_tube_surface(
                &mut verts,
                &mut indices,
                if m.environment_mode { 28 } else { 20 },
                32,
                -cap_half_len,
                cap_half_len,
                cap_y,
                cap_r,
                [0.86, 0.40, 0.48, 0.24],
                [5.0, 0.42, 0.68, 5.0],
            );
        }

        // Open-ended translucent lymphatic lacteal vessel beneath Intestinal Enterocyte basal lamina
        if m.cell_type == CellType::IntestinalEnterocyte && pm_vis {
            let lac_y = -crate::organelles::enterocyte_half_y(m) - 1.45;
            let lac_r = 0.96_f32;
            push_open_tube_surface(
                &mut verts,
                &mut indices,
                18,
                28,
                -6.6,
                6.6,
                lac_y,
                lac_r,
                [0.72, 0.86, 0.64, 0.20],
                [5.0, 0.42, 0.64, 5.0],
            );
            if m.environment_mode {
                let hy = crate::organelles::enterocyte_half_y(m);
                let ext = Vec3::new(m.half_axis_x_um, hy, m.radius_yz_um);
                for side in [-1.0_f32, 1.0_f32] {
                    push_rounded_box_surface_at(
                        &mut verts,
                        &mut indices,
                        28,
                        36,
                        Vec3::new(side * (m.half_axis_x_um * 2.0 + 0.45), 0.0, 0.0),
                        ext,
                        1.35,
                        [0.92, 0.76, 0.56, 0.22],
                        [5.0, 0.42, 0.68, 5.0],
                    );
                }
            }
        }

        // Open-ended translucent systemic capillary tube when viewing Erythrocyte in Environment mode
        if m.cell_type == CellType::Erythrocyte && m.environment_mode && pm_vis {
            push_open_tube_surface(
                &mut verts,
                &mut indices,
                24,
                32,
                -14.5,
                14.5,
                0.0,
                5.1,
                [0.86, 0.40, 0.48, 0.20],
                [5.0, 0.42, 0.66, 5.0],
            );
        }

        // Translucent tapered midpiece plasma membrane sleeve (neck -> helical sheath -> annulus) + cutaway-clipped crescent Acrosomal Cap hood for Spermatozoon
        if m.cell_type == CellType::Spermatozoon && pm_vis {
            let mut mid_samples = Vec::with_capacity(29);
            for i in 0..=28usize {
                let u = i as f32 / 28.0;
                let x = 4.95 + u * (10.76 - 4.95);
                let neck_t = ((x - 4.95) / 0.52).clamp(0.0, 1.0);
                let neck_s = neck_t * neck_t * (3.0 - 2.0 * neck_t);
                let ann_t = ((x - 10.18) / 0.58).clamp(0.0, 1.0);
                let ann_s = ann_t * ann_t * (3.0 - 2.0 * ann_t);
                // Gentle organic swell over the coiled mitochondrial sheath, tapering smoothly to Jensen's ring / annulus (r = 0.28)
                let mid_u = ((x - 5.35) / 5.15).clamp(0.0, 1.0);
                let body_r = 1.05 + 0.09 * (mid_u * std::f32::consts::PI).sin();
                let r_neck = 0.72 + (body_r - 0.72) * neck_s;
                let r_final = r_neck * (1.0 - ann_s) + 0.28 * ann_s;
                mid_samples.push((Vec3::new(x, 0.0, 0.0), r_final));
            }
            push_swept_profile_surface(
                &mut verts,
                &mut indices,
                &mid_samples,
                36,
                [0.62, 0.86, 0.94, 0.22],
                [5.0, 0.40, 0.72, 5.0],
            );
            let acro_col = if m.cnidocyte_discharge > 0.05 {
                [0.98, 0.88, 0.34, 0.42]
            } else {
                [0.42, 0.88, 0.80, 0.38]
            };
            let hx = m.half_axis_x_um;
            let ryz = m.radius_yz_um;
            push_x_profile_surface(
                &mut verts,
                &mut indices,
                24,
                36,
                -5.78,
                -1.25,
                acro_col,
                [1.6, 0.28, 0.72, 5.0],
                |x, _th| {
                    let u = ((x + 5.78) / 4.53).clamp(0.0, 1.0);
                    let nose = (u / 0.16).clamp(0.0, 1.0);
                    let nose_cap = (1.0 - (1.0 - nose).powi(2)).max(0.0).sqrt();
                    let eq_taper = 0.78 - 0.20 * u * u;
                    let r_head = cell_transverse_radius_at_x(x, hx, ryz, 0.0);
                    (0.0, r_head * eq_taper * nose_cap)
                },
            );
        }

        // Smooth continuous translucent cellulosic thecal horns (apical spire + paired curved antapical horns) for Dinoflagellate.
        // Base skirts conform flush to the exact curved thecal ellipsoid (sd >= 0.012) and taper alpha & Fresnel from 0.0
        // across the attachment collar so horns emerge seamlessly with zero floating oval interior rings (pattern_id = 21).
        if m.cell_type == CellType::Dinoflagellate && pm_vis {
            let hx = m.half_axis_x_um;
            let ryz = m.radius_yz_um;
            let apical_base_r = 0.90_f32;
            let apical_y0 = ryz * (1.0 - (apical_base_r / hx).powi(2)).max(0.0).sqrt();
            let mut apical_samples = Vec::with_capacity(21);
            for i in 0..=20usize {
                let u = i as f32 / 20.0;
                let y = apical_y0 + u * 3.15;
                let r = if i == 20 {
                    0.0
                } else {
                    let collar = 0.08 * (1.0 - u).powi(4);
                    apical_base_r * (1.0 - u).powf(0.86) + collar
                };
                apical_samples.push((Vec3::new(0.0, y, 0.0), r));
            }
            push_swept_thecal_horn_surface(
                &mut verts,
                &mut indices,
                &apical_samples,
                24,
                m,
                [0.48, 0.88, 0.98, 0.29],
                [5.0, 0.34, 0.72, 21.0],
            );
            for sx in [-1.0_f32, 1.0_f32] {
                let x0 = sx * (hx * 0.25);
                let y0 = -ryz * (1.0 - (x0 / hx).powi(2)).max(0.0).sqrt();
                let n_out = Vec3::new(x0 / (hx * hx), y0 / (ryz * ryz), 0.0).normalize_or(-Vec3::Y);
                let anchor = Vec3::new(x0, y0, 0.0) + n_out * 0.03;
                let ant_base_r = 0.52_f32;
                let mut antapical_samples = Vec::with_capacity(17);
                for i in 0..=16usize {
                    let u = i as f32 / 16.0;
                    let flare_dir = Vec3::new(sx * (0.32 + 0.12 * u), -0.94, 0.0).normalize();
                    let dir = n_out.lerp(flare_dir, (u * 2.2).min(1.0)).normalize();
                    let spine = anchor
                        + dir * (u * 3.70)
                        + Vec3::new(sx * 0.14 * (u * std::f32::consts::PI).sin(), 0.0, 0.0);
                    let r = if i == 16 {
                        0.0
                    } else {
                        let collar = 0.06 * (1.0 - u).powi(4);
                        ant_base_r * (1.0 - u).powf(0.84) + collar
                    };
                    antapical_samples.push((spine, r));
                }
                push_swept_thecal_horn_surface(
                    &mut verts,
                    &mut indices,
                    &antapical_samples,
                    20,
                    m,
                    [0.46, 0.86, 0.96, 0.28],
                    [5.0, 0.34, 0.70, 21.0],
                );
            }
        }

        // Curved kidney-shaped opposing Guard Cell wall across the turgor-gated Stomatal Pore (+X)
        if m.cell_type == CellType::PlantGuardCell && m.environment_mode && pm_vis {
            let pore_gap = 1.2 + 2.6 * world.params.turgor_pressure_mpa;
            let opp_rx = 6.2_f32;
            let opp_ry = m.radius_yz_um * 0.98;
            let opp_rz = 6.8_f32;
            let opp_x = m.half_axis_x_um + pore_gap + opp_rx;
            let ny = 40usize;
            let nt = 48usize;
            let mut positions = Vec::with_capacity((ny + 1) * (nt + 1));
            for iy in 0..=ny {
                let phi = (iy as f32 / ny as f32) * std::f32::consts::PI;
                let (sp, cp) = phi.sin_cos();
                let y = opp_ry * cp;
                let opp_shift = -crate::organelles::guard_cell_x_shift(y, m);
                for it in 0..=nt {
                    let th = (it as f32 / nt as f32) * std::f32::consts::TAU;
                    let (st, ct) = th.sin_cos();
                    let local_x_raw = opp_rx * sp * ct;
                    let local_x = if local_x_raw < 0.0 { local_x_raw / 1.18 } else { local_x_raw };
                    positions.push(Vec3::new(opp_x + opp_shift + local_x, y, opp_rz * sp * st));
                }
            }
            push_indexed_grid(
                &mut verts,
                &mut indices,
                ny,
                nt,
                &positions,
                [0.56, 0.88, 0.62, 0.22],
                [5.0, 0.42, 0.56, 5.0],
            );
        }

        // Smooth flask-shaped White-Yolk Latebra, Neck of Pander, & flared Nucleus of Pander for ReptileOvum
        if m.cell_type == CellType::ReptileOvum && pm_vis {
            let mut latebra_samples = Vec::with_capacity(33);
            // Lower central white-yolk bulb (y = -3.05 .. +1.45, centered at y = -0.70, r = 2.35)
            for i in 0..=14usize {
                let u = i as f32 / 14.0;
                let ang = -std::f32::consts::FRAC_PI_2 + u * (std::f32::consts::PI * 0.88);
                let y = -0.70 + 2.35 * ang.sin();
                let r = if i == 0 {
                    0.0
                } else {
                    (2.35 * ang.cos()).max(0.66)
                };
                latebra_samples.push((Vec3::new(0.0, y, 0.0), r));
            }
            // Slender Neck of Pander rising cleanly to flare into the Nucleus of Pander beneath the blastodisc
            for i in 1..=16usize {
                let u = i as f32 / 16.0;
                let y = 1.48 + u * 6.02;
                let flare = ((u - 0.56) / 0.44).clamp(0.0, 1.0);
                let r = 0.64 + 1.58 * flare * flare * (3.0 - 2.0 * flare);
                latebra_samples.push((Vec3::new(0.0, y, 0.0), r));
            }
            // Smooth top crown closing cleanly beneath the germinal disc (lipovitellin white-yolk strata pattern_id = 15)
            latebra_samples.push((Vec3::new(0.0, 7.66, 0.0), 1.42));
            latebra_samples.push((Vec3::new(0.0, 7.74, 0.0), 0.0));
            push_swept_profile_surface(
                &mut opaque_verts,
                &mut opaque_inds,
                &latebra_samples,
                28,
                [0.98, 0.94, 0.78, 1.0],
                [5.0, 0.38, 0.44, 15.0],
            );
        }

        self.opaque_vertices = Arc::new(opaque_verts);
        self.opaque_indices = Arc::new(opaque_inds);
        self.vertices = Arc::new(verts);
        self.indices = Arc::new(indices);
        self.version = NEXT_MEMBRANE_VERSION.fetch_add(1, Ordering::Relaxed);
    }
}

/// Generates a closed volumetric rounded crescent cisterna slab with gentle organic ripple for Rough ER & Golgi stacks.
#[allow(clippy::too_many_arguments)]
fn push_curved_cisterna_sheet(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    origin: Vec3,
    axis_u: Vec3,
    axis_v: Vec3,
    normal_dir: Vec3,
    u_span: f32,
    v_span: f32,
    curve_depth: f32,
    half_thick: f32,
    ripple_amp: f32,
    nu: usize,
    nv: usize,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let u_hat = axis_u.normalize_or_zero();
    let v_hat = axis_v.normalize_or_zero();
    let n_hat = normal_dir.normalize_or_zero();
    let stride = nv + 1;
    let mut front_pts = Vec::with_capacity((nu + 1) * stride);
    let mut back_pts = Vec::with_capacity((nu + 1) * stride);

    for iu in 0..=nu {
        let su = (iu as f32 / nu as f32) * 2.0 - 1.0; // -1..+1
        let edge_u = (1.0 - su * su).max(0.0);
        // Smooth superelliptical organic cisterna footprint with gentle marginal lobulation
        let oval_w = (1.0 - 0.84 * su.powi(4)).max(0.12).powf(0.46)
            * (1.0 + 0.065 * (su * 6.5).sin());
        for iv in 0..=nv {
            let sv = (iv as f32 / nv as f32) * 2.0 - 1.0;
            let edge_v = (1.0 - sv * sv).max(0.0);
            let taper = (edge_u * edge_v).sqrt().clamp(0.06, 1.0);
            let arc_angle = su * 1.08;
            let v_curve = if curve_depth < 0.0 {
                curve_depth * 0.28 * (sv * sv)
            } else {
                -curve_depth * 0.34 * (sv * sv)
            };
            let curve_bend = curve_depth * (1.0 - arc_angle.cos() * 0.90) + v_curve;
            let ripple = ripple_amp * (su * 5.2 + sv * 2.6).sin() * taper;
            let mid = origin
                + u_hat * (su * u_span * 0.5)
                + v_hat * (sv * v_span * 0.5 * oval_w)
                + n_hat * (curve_bend + ripple);
            // Pillowy sub-marginal bulge that smoothly bevels down at the outer cisternal rim
            let r_rad = (su * su * 0.82 + sv * sv * 0.82).min(1.0).sqrt();
            let sub_rim = ((r_rad - 0.42) / 0.46).clamp(0.0, 1.0);
            let eb = ((r_rad - 0.84) / 0.16).clamp(0.0, 1.0);
            let edge_bevel = 1.0 - (eb * eb * (3.0 - 2.0 * eb)) * 0.48;
            let t_local = half_thick * (0.72 + 1.05 * sub_rim) * edge_bevel;
            front_pts.push(mid + n_hat * t_local);
            back_pts.push(mid - n_hat * t_local);
        }
    }

    push_indexed_grid(verts, indices, nu, nv, &front_pts, color, mat_params);
    // Reverse back-face winding by reversing V order along rows
    let mut back_rev = Vec::with_capacity(back_pts.len());
    for iu in 0..=nu {
        for iv in (0..=nv).rev() {
            back_rev.push(back_pts[iu * stride + iv]);
        }
    }
    push_indexed_grid(verts, indices, nu, nv, &back_rev, color, mat_params);

    // Stitch rounded side edges around the cisterna perimeter
    let mut push_edge_strip = |loop_a: &[Vec3], loop_b: &[Vec3]| {
        let base = verts.len() as u32;
        let len = loop_a.len();
        for k in 0..len {
            let k_prev = k.saturating_sub(1);
            let k_next = (k + 1).min(len - 1);
            let tangent = (loop_a[k_next] - loop_a[k_prev]).normalize_or_zero();
            let across = (loop_a[k] - loop_b[k]).normalize_or_zero();
            let n = tangent.cross(across).normalize_or_zero();
            let norm = if n.length_squared() > 1e-5 { n } else { u_hat };
            verts.push(SurfaceVertex {
                pos: loop_a[k].to_array(),
                normal: norm.to_array(),
                color,
                mat_params,
            });
            verts.push(SurfaceVertex {
                pos: loop_b[k].to_array(),
                normal: norm.to_array(),
                color,
                mat_params,
            });
        }
        for k in 0..(len - 1) {
            let a0 = base + (k * 2) as u32;
            let b0 = a0 + 1;
            let a1 = a0 + 2;
            let b1 = a0 + 3;
            indices.extend_from_slice(&[a0, a1, b0, b0, a1, b1]);
        }
    };

    let mut row_top_a = Vec::with_capacity(nv + 1);
    let mut row_top_b = Vec::with_capacity(nv + 1);
    let mut row_bot_a = Vec::with_capacity(nv + 1);
    let mut row_bot_b = Vec::with_capacity(nv + 1);
    for iv in 0..=nv {
        row_top_a.push(front_pts[iv]);
        row_top_b.push(back_pts[iv]);
        row_bot_a.push(front_pts[nu * stride + iv]);
        row_bot_b.push(back_pts[nu * stride + iv]);
    }
    push_edge_strip(&row_top_a, &row_top_b);
    push_edge_strip(&row_bot_b, &row_bot_a);

    let mut col_l_a = Vec::with_capacity(nu + 1);
    let mut col_l_b = Vec::with_capacity(nu + 1);
    let mut col_r_a = Vec::with_capacity(nu + 1);
    let mut col_r_b = Vec::with_capacity(nu + 1);
    for iu in 0..=nu {
        col_l_a.push(front_pts[iu * stride]);
        col_l_b.push(back_pts[iu * stride]);
        col_r_a.push(front_pts[iu * stride + nv]);
        col_r_b.push(back_pts[iu * stride + nv]);
    }
    push_edge_strip(&col_l_b, &col_l_a);
    push_edge_strip(&col_r_a, &col_r_b);
}

/// Shared pose (`base`, `u_dir`, `v_dir`, `n_dir`, `layers`) for the main perinuclear Golgi Ribbon
/// across sculpted cisterna geometry and budding vesicles / TGN tubules.
fn golgi_ribbon_pose(
    ct: CellType,
    m: &crate::cell_cycle::CycleMorphology,
) -> (Vec3, Vec3, Vec3, Vec3, usize) {
    let (_, _, raw_base) = interphase_mtoc_and_golgi(ct, m, BASELINE_NUCLEUS_RADIUS_UM);
    let layers = match ct {
        CellType::MammalianNeuron
        | CellType::IntestinalEnterocyte
        | CellType::AlveolarPneumocyte
        | CellType::CnidarianCnidocyte
        | CellType::Photoreceptor
        | CellType::Cardiomyocyte
        | CellType::Hepatocyte
        | CellType::PancreaticBeta
        | CellType::InnerEarHairCell
        | CellType::PlantGuardCell
        | CellType::MarineDiatom
        | CellType::Dinoflagellate
        | CellType::Euglena
        | CellType::HumanOocyte => 5usize,
        CellType::ReptileOvum => 4usize,
        CellType::Osteocyte | CellType::SkeletalMyocyte | CellType::Spermatozoon | CellType::Adipocyte => 4usize,
        CellType::Erythrocyte | CellType::Platelet | CellType::Bacterium | CellType::Cyanobacterium | CellType::Archaeon => 4usize,
        CellType::ImmuneLeukocyte if m.immune_subtype == ImmuneCellSubtype::Neutrophil => 4usize,
        _ => 6usize,
    };
    let n_dir = if ct == CellType::ImmuneLeukocyte
        && matches!(
            m.immune_subtype,
            ImmuneCellSubtype::CytotoxicTCell | ImmuneCellSubtype::NkCell
        )
    {
        Vec3::new(0.94, 0.22, -0.25).normalize_or_zero()
    } else if ct == CellType::ReptileOvum {
        // Horizontal blastodisc Golgi facing right-posterior strictly inside the apical germinal disc
        Vec3::new(0.95, 0.08, -0.30).normalize_or_zero()
    } else {
        Vec3::new(0.86, 0.42, -0.28).normalize_or_zero()
    };
    let u_dir = Vec3::Y.cross(n_dir).normalize_or_zero();
    let v_dir = n_dir.cross(u_dir).normalize_or_zero();
    (raw_base, u_dir, v_dir, n_dir, layers)
}

/// Sculpted Golgi cisterna sac featuring a broad kidney footprint, flat inner lumen,
/// dramatically swollen bulbous/lobulated rim, and a 3-point rounded perimeter bevel.
#[allow(clippy::too_many_arguments)]
fn push_golgi_cisterna_sac(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    origin: Vec3,
    axis_u: Vec3,
    axis_v: Vec3,
    normal_dir: Vec3,
    u_span: f32,
    v_span: f32,
    curve_depth: f32,
    half_thick: f32,
    seed: f32,
    nu: usize,
    nv: usize,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let u_hat = axis_u.normalize_or_zero();
    let v_hat = axis_v.normalize_or_zero();
    let n_hat = normal_dir.normalize_or_zero();
    let stride = nv + 1;
    let mut mid_pts = Vec::with_capacity((nu + 1) * stride);
    let mut front_pts = Vec::with_capacity((nu + 1) * stride);
    let mut back_pts = Vec::with_capacity((nu + 1) * stride);

    for iu in 0..=nu {
        let su = (iu as f32 / nu as f32) * 2.0 - 1.0;
        let oval_w = (1.0 - 0.65 * su.powi(4)).max(0.28).powf(0.42)
            * (1.0 + 0.08 * (su * 9.0 + seed).sin());
        for iv in 0..=nv {
            let sv = (iv as f32 / nv as f32) * 2.0 - 1.0;
            let curve_bend =
                curve_depth * (1.0 - (su * 1.15).cos()) - curve_depth * 0.16 * (sv * sv);
            let fen_wave = half_thick * 0.22 * (su * 5.0 + seed).sin() * (sv * 4.0).cos();
            let mid = origin
                + u_hat * (su * u_span * 0.5)
                + v_hat * (sv * v_span * 0.5 * oval_w)
                + n_hat * (curve_bend + fen_wave);

            let r_rad = (su * su * 0.88 + sv * sv * 0.88).min(1.0).sqrt();
            let rim_bulge = ((r_rad - 0.48) / 0.52).clamp(0.0, 1.0);
            let bleb = 1.0 + 0.24 * (su * 11.0 + sv * 7.0 + seed).sin();
            let t_local = half_thick * (0.65 + 1.95 * rim_bulge * (1.15 - 0.25 * rim_bulge) * bleb);

            mid_pts.push(mid);
            front_pts.push(mid + n_hat * t_local);
            back_pts.push(mid - n_hat * t_local);
        }
    }

    push_indexed_grid(verts, indices, nu, nv, &front_pts, color, mat_params);
    let mut back_rev = Vec::with_capacity(back_pts.len());
    for iu in 0..=nu {
        for iv in (0..=nv).rev() {
            back_rev.push(back_pts[iu * stride + iv]);
        }
    }
    push_indexed_grid(verts, indices, nu, nv, &back_rev, color, mat_params);

    // 3-point rounded perimeter bevel (`front -> mid_bulge -> back`) so rims form bulbous sacs
    let mut push_rounded_bevel = |loop_f: &[Vec3], loop_m: &[Vec3], loop_b: &[Vec3], out_sign: f32| {
        let base = verts.len() as u32;
        let len = loop_f.len();
        for k in 0..len {
            let k_prev = k.saturating_sub(1);
            let k_next = (k + 1).min(len - 1);
            let tangent = (loop_m[k_next] - loop_m[k_prev]).normalize_or_zero();
            let radial_dir = ((loop_m[k] - origin) - n_hat * (loop_m[k] - origin).dot(n_hat))
                .normalize_or_zero();
            let mut out_n = tangent.cross(n_hat * out_sign).normalize_or_zero();
            if out_n.dot(radial_dir) < 0.0 {
                out_n = -out_n;
            }
            if out_n.length_squared() < 1e-5 {
                out_n = radial_dir;
            }
            let bulge_mid = loop_m[k] + out_n * (half_thick * 1.35);
            let n_front = (out_n * 0.65 + n_hat * 0.76).normalize_or_zero();
            let n_back = (out_n * 0.65 - n_hat * 0.76).normalize_or_zero();
            verts.push(SurfaceVertex {
                pos: loop_f[k].to_array(),
                normal: n_front.to_array(),
                color,
                mat_params,
            });
            verts.push(SurfaceVertex {
                pos: bulge_mid.to_array(),
                normal: out_n.to_array(),
                color,
                mat_params,
            });
            verts.push(SurfaceVertex {
                pos: loop_b[k].to_array(),
                normal: n_back.to_array(),
                color,
                mat_params,
            });
        }
        for k in 0..(len - 1) {
            let a0 = base + (k * 3) as u32;
            let a1 = a0 + 3;
            if out_sign > 0.0 {
                indices.extend_from_slice(&[a0, a1, a0 + 1, a0 + 1, a1, a1 + 1]);
                indices.extend_from_slice(&[a0 + 1, a1 + 1, a0 + 2, a0 + 2, a1 + 1, a1 + 2]);
            } else {
                indices.extend_from_slice(&[a0, a0 + 1, a1, a0 + 1, a1 + 1, a1]);
                indices.extend_from_slice(&[a0 + 1, a0 + 2, a1 + 1, a0 + 2, a1 + 2, a1 + 1]);
            }
        }
    };

    let mut top_f = Vec::with_capacity(nv + 1);
    let mut top_m = Vec::with_capacity(nv + 1);
    let mut top_b = Vec::with_capacity(nv + 1);
    let mut bot_f = Vec::with_capacity(nv + 1);
    let mut bot_m = Vec::with_capacity(nv + 1);
    let mut bot_b = Vec::with_capacity(nv + 1);
    for iv in 0..=nv {
        top_f.push(front_pts[iv]);
        top_m.push(mid_pts[iv]);
        top_b.push(back_pts[iv]);
        bot_f.push(front_pts[nu * stride + iv]);
        bot_m.push(mid_pts[nu * stride + iv]);
        bot_b.push(back_pts[nu * stride + iv]);
    }
    push_rounded_bevel(&top_f, &top_m, &top_b, 1.0);
    push_rounded_bevel(&bot_f, &bot_m, &bot_b, -1.0);

    let mut left_f = Vec::with_capacity(nu + 1);
    let mut left_m = Vec::with_capacity(nu + 1);
    let mut left_b = Vec::with_capacity(nu + 1);
    let mut right_f = Vec::with_capacity(nu + 1);
    let mut right_m = Vec::with_capacity(nu + 1);
    let mut right_b = Vec::with_capacity(nu + 1);
    for iu in 0..=nu {
        left_f.push(front_pts[iu * stride]);
        left_m.push(mid_pts[iu * stride]);
        left_b.push(back_pts[iu * stride]);
        right_f.push(front_pts[iu * stride + nv]);
        right_m.push(mid_pts[iu * stride + nv]);
        right_b.push(back_pts[iu * stride + nv]);
    }
    push_rounded_bevel(&left_f, &left_m, &left_b, -1.0);
    push_rounded_bevel(&right_f, &right_m, &right_b, 1.0);
}

/// Generates a single-sheet radial disc at `x = 0` for the plant phragmoplast Cell Plate,
/// preventing double-sided ellipsoid alpha-blending bands while shading callose maturation rings.
fn push_cell_plate_disc_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    plate_r: f32,
    cp_col: [f32; 4],
) {
    let rings = 8usize;
    let slices = 36usize;
    let base_idx = verts.len() as u32;
    let mat = [5.0, 0.40, 0.55, 11.0];
    let center_col = [
        (cp_col[0] * 0.96).clamp(0.0, 1.0),
        (cp_col[1] * 0.96).clamp(0.0, 1.0),
        (cp_col[2] * 0.94).clamp(0.0, 1.0),
        0.54,
    ];
    verts.push(SurfaceVertex {
        pos: [0.0, 0.0, 0.0],
        normal: [1.0, 0.0, 0.0],
        color: center_col,
        mat_params: mat,
    });
    for r_i in 1..=rings {
        let rf = r_i as f32 / rings as f32;
        let rad = plate_r * rf;
        let wave = 0.96 + 0.05 * (rf * std::f32::consts::PI * 5.0).sin();
        let alpha = 0.54 + 0.20 * rf * rf;
        let col = [
            (cp_col[0] * wave).clamp(0.0, 1.0),
            (cp_col[1] * wave).clamp(0.0, 1.0),
            (cp_col[2] * (0.94 + 0.06 * rf)).clamp(0.0, 1.0),
            alpha,
        ];
        for s_i in 0..=slices {
            let th = (s_i as f32 / slices as f32) * std::f32::consts::TAU;
            verts.push(SurfaceVertex {
                pos: [0.0, rad * th.cos(), rad * th.sin()],
                normal: [1.0, 0.0, 0.0],
                color: col,
                mat_params: mat,
            });
        }
    }
    let ring_stride = (slices + 1) as u32;
    for s_i in 0..(slices as u32) {
        let r1_a = base_idx + 1 + s_i;
        let r1_b = r1_a + 1;
        indices.extend_from_slice(&[base_idx, r1_a, r1_b]);
    }
    for r_i in 1..rings {
        let r0 = base_idx + 1 + ((r_i - 1) as u32) * ring_stride;
        let r1 = base_idx + 1 + (r_i as u32) * ring_stride;
        for s_i in 0..(slices as u32) {
            let a = r0 + s_i;
            let b = r0 + s_i + 1;
            let c = r1 + s_i;
            let d = r1 + s_i + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
}

/// Shared pose & cisternal geometry for a single Rough ER sheet used by both mesh assembly and 80S ribosome docking.
struct RoughErSheetSpec {
    nucleus_idx: usize,
    layer: usize,
    center: Vec3,
    u_dir: Vec3,
    v_dir: Vec3,
    n_dir: Vec3,
    u_span: f32,
    v_span: f32,
    curve_depth: f32,
    half_thick: f32,
    ripple_amp: f32,
    nu: usize,
    nv: usize,
    er_scale: f32,
    gran_u: f32,
    gran_v: f32,
    bridge_allowed: bool,
}

/// Computes the Rough ER sheet poses across the primary nucleus and, during open-mitosis cytokinesis, the twin daughter nucleus.
fn collect_rough_er_sheets(
    m: &crate::cell_cycle::CycleMorphology,
    nuclei: &[(Vec3, f32)],
    amoeba_lobes: Option<&[(f32, f32, f32, f32); 6]>,
    amoeba_lut: Option<&AmoebaRadiusLut>,
) -> Vec<RoughErSheetSpec> {
    let ct = m.cell_type;
    let mut specs = Vec::new();
    if ct.lacks_endomembrane_organelles() {
        return specs;
    }
    let default_nuc = [(Vec3::new(-0.8, 0.0, 0.0), 2.6_f32)];
    let active_anchors: &[(Vec3, f32)] = if nuclei.is_empty() {
        &default_nuc
    } else if m.twin_daughter_nuclei
        && nuclei.len() == 2
        && !matches!(
            ct,
            CellType::FungalBuddingYeast | CellType::ApicomplexanTachyzoite
        )
    {
        &nuclei[..2]
    } else {
        &nuclei[..1]
    };

    if ct == CellType::ImmuneLeukocyte && m.immune_subtype == ImmuneCellSubtype::PlasmaCell {
        for layer in 0..7usize {
            let (center, u_dir, v_dir, n_dir, wu, wv) = plasma_cell_er_sheet_pose(layer, m);
            specs.push(RoughErSheetSpec {
                nucleus_idx: 0,
                layer,
                center,
                u_dir,
                v_dir,
                n_dir,
                u_span: wu,
                v_span: wv,
                curve_depth: 0.95,
                half_thick: 0.042,
                ripple_amp: 0.055,
                nu: 14,
                nv: 12,
                er_scale: 1.08,
                gran_u: 1.12 * 1.08,
                gran_v: 0.90 * 1.08,
                bridge_allowed: true,
            });
        }
        return specs;
    }

    let (base_sheets, er_scale) = match ct {
        CellType::ApicomplexanTachyzoite => (3usize, 0.45_f32),
        CellType::ProtistAmoebaProteus => (3, 0.72),
        CellType::FungalBuddingYeast => (3, 0.68),
        CellType::MammalianNeuron => (4, 0.84),
        CellType::Osteocyte => (3, 0.56),
        CellType::SkeletalMyocyte => (3, 0.48),
        CellType::IntestinalEnterocyte => (4, 0.72),
        CellType::AlveolarPneumocyte => (4, 0.76),
        CellType::CnidarianCnidocyte => (3, 0.56),
        CellType::Erythrocyte
        | CellType::Platelet
        | CellType::Bacterium
        | CellType::Cyanobacterium
        | CellType::Archaeon => return specs,
        CellType::Photoreceptor | CellType::InnerEarHairCell | CellType::Spermatozoon | CellType::Adipocyte => (2, 0.44),
        CellType::Hepatocyte | CellType::PancreaticBeta | CellType::Cardiomyocyte => (4, 0.68),
        CellType::PlantGuardCell | CellType::MarineDiatom | CellType::Dinoflagellate | CellType::Euglena => (3, 0.54),
        CellType::ReptileOvum => (3, 0.40),
        CellType::HumanOocyte => (5, 0.78),
        CellType::AnimalMeiosis if m.meiosis_tetrad_split >= 0.15 => (3, 0.44),
        CellType::ImmuneLeukocyte if m.immune_subtype == ImmuneCellSubtype::Neutrophil => (2, 0.45),
        CellType::ImmuneLeukocyte
            if matches!(
                m.immune_subtype,
                ImmuneCellSubtype::MonocyteProgenitor | ImmuneCellSubtype::GranulocyteProgenitor
            ) =>
        {
            (3, 0.62)
        }
        CellType::ImmuneLeukocyte
            if matches!(
                m.immune_subtype,
                ImmuneCellSubtype::HscStemProgenitor
                    | ImmuneCellSubtype::CommonLymphoidProgenitor
                    | ImmuneCellSubtype::ProTCellNkProgenitor
                    | ImmuneCellSubtype::ProBCellProgenitor
                    | ImmuneCellSubtype::CytotoxicTCell
                    | ImmuneCellSubtype::NkCell
                    | ImmuneCellSubtype::MemoryBCell
            ) =>
        {
            (3, 0.65)
        }
        _ => (5, 1.0),
    };
    let sheet_count = if active_anchors.len() == 2 {
        base_sheets.min(3)
    } else {
        base_sheets
    };
    let clamp_margin = if ct == CellType::ProtistAmoebaProteus {
        0.52
    } else if ct == CellType::AnimalMeiosis && m.meiosis_tetrad_split >= 0.15 {
        0.75
    } else {
        0.55
    };

    for (n_idx, &(anchor, nuc_r)) in active_anchors.iter().enumerate() {
        let x_sign = if n_idx == 1 { -1.0_f32 } else { 1.0_f32 };
        for layer in 0..sheet_count {
            let frac = layer as f32 / (sheet_count.max(2) - 1) as f32;
            let ang = if ct == CellType::ProtistAmoebaProteus {
                if anchor.x < -0.8 {
                    -0.65 + layer as f32 * 0.65
                } else {
                    -2.05 + layer as f32 * 0.55
                }
            } else {
                -2.55 + frac * 1.60
            };
            let rad = if ct == CellType::ProtistAmoebaProteus {
                nuc_r * 0.95 + 0.20 + layer as f32 * 0.24
            } else {
                nuc_r + (0.66 + layer as f32 * 0.38) * er_scale
            };
            let layer_mid = layer as f32 - (sheet_count as f32 - 1.0) * 0.5;
            let n_dir = if ct == CellType::ApicomplexanTachyzoite {
                Vec3::X
            } else if ct == CellType::ProtistAmoebaProteus {
                Vec3::new(ang.cos(), 0.0, ang.sin()).normalize_or_zero()
            } else if ct == CellType::IntestinalEnterocyte {
                Vec3::new(-0.36 - 0.08 * layer_mid, 0.88, -0.22 - 0.06 * ang.sin().abs())
                    .normalize_or_zero()
            } else if ct == CellType::PlantParenchyma {
                Vec3::new(
                    x_sign * (-0.18 + 0.12 * layer_mid),
                    0.76,
                    -0.60 - 0.08 * ang.sin().abs(),
                )
                .normalize_or_zero()
            } else if ct == CellType::SkeletalMyocyte {
                Vec3::new(0.68, -0.58 + 0.14 * layer_mid, 0.34).normalize_or_zero()
            } else {
                Vec3::new(
                    x_sign * (-0.91 - 0.04 * ang.cos().abs()),
                    0.22 * layer_mid,
                    -0.22 - 0.08 * ang.sin().abs(),
                )
                .normalize_or_zero()
            };
            let u_dir = Vec3::Y.cross(n_dir).normalize_or_zero();
            let v_dir = n_dir.cross(u_dir).normalize_or_zero();
            let eff_scale = if active_anchors.len() == 2 && ct != CellType::ProtistAmoebaProteus {
                er_scale * 0.72
            } else {
                er_scale
            };
            let mut center = if ct == CellType::ApicomplexanTachyzoite {
                Vec3::new(
                    anchor.x + 1.45 + layer as f32 * 0.28,
                    anchor.y + 0.15,
                    anchor.z - 0.15,
                )
            } else {
                clamp_point_inside_cell_fast(
                    anchor + n_dir * rad,
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    clamp_margin,
                )
            };
            if !matches!(
                ct,
                CellType::ApicomplexanTachyzoite | CellType::ProtistAmoebaProteus
            ) {
                let min_clear = nuc_r + (0.58 + layer as f32 * 0.26) * eff_scale;
                for _ in 0..2 {
                    for &(nc, nr) in nuclei {
                        let req = nr.max(nuc_r * 0.85) + (0.52 + layer as f32 * 0.22) * eff_scale;
                        let target_r = req.max(if (nc - anchor).length_squared() < 0.01 {
                            min_clear
                        } else {
                            req
                        });
                        let delta = center - nc;
                        let dist = delta.length();
                        if dist < target_r {
                            let push_dir = if dist > 1e-3 {
                                delta / dist
                            } else {
                                n_dir
                            };
                            let pushed = nc + push_dir * target_r;
                            let clamped = clamp_point_inside_cell_fast(
                                pushed,
                                m,
                                amoeba_lobes,
                                amoeba_lut,
                                clamp_margin,
                            );
                            if clamped.distance(nc) > dist {
                                center = clamped;
                            } else {
                                // Tangential escape along cytoplasmic side (+Y / -Z) when cortex blocks radial push
                                let tang = Vec3::new(0.35 * x_sign, 0.78, -0.52).normalize_or_zero();
                                center = clamp_point_inside_cell_fast(
                                    nc + tang * target_r,
                                    m,
                                    amoeba_lobes,
                                    amoeba_lut,
                                    clamp_margin,
                                );
                            }
                        }
                    }
                }
            }
            if ct == CellType::MammalianNeuron && center.x > -0.9 {
                continue;
            }
            let (u_span, v_span, curve_depth, half_thick, ripple_amp, nu, nv) = match ct {
                CellType::ApicomplexanTachyzoite => (
                    1.55 - layer as f32 * 0.12,
                    1.25 - layer as f32 * 0.10,
                    0.42,
                    0.045,
                    0.04,
                    8,
                    8,
                ),
                CellType::ProtistAmoebaProteus => (1.25, 0.48, -0.28, 0.038, 0.03, 10, 8),
                _ => {
                    let s = eff_scale;
                    (
                        (3.05 - layer as f32 * 0.14) * s,
                        (2.25 - layer as f32 * 0.10) * s,
                        -0.48 * s,
                        0.042 * s,
                        0.050 * s,
                        18,
                        14,
                    )
                }
            };
            specs.push(RoughErSheetSpec {
                nucleus_idx: n_idx,
                layer,
                center,
                u_dir,
                v_dir,
                n_dir,
                u_span,
                v_span,
                curve_depth,
                half_thick,
                ripple_amp,
                nu,
                nv,
                er_scale: eff_scale,
                gran_u: if ct == CellType::ProtistAmoebaProteus {
                    0.55
                } else {
                    1.12 * eff_scale
                },
                gran_v: if ct == CellType::ProtistAmoebaProteus {
                    0.22
                } else {
                    0.90 * eff_scale
                },
                bridge_allowed: !matches!(
                    ct,
                    CellType::ApicomplexanTachyzoite | CellType::ProtistAmoebaProteus
                ),
            });
        }
    }
    specs
}

fn build_sculpted_endomembrane_meshes(
    world: &IntracellularWorld,
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
) {
    let m = &world.morphology;
    let vis = &world.visibility;
    let ct = m.cell_type;
    let nuclei = active_nuclei_spheres(m, BASELINE_NUCLEUS_RADIUS_UM);
    let amoeba_lobes_opt = if ct == CellType::ProtistAmoebaProteus && !m.abscission_complete {
        Some(amoeba_dynamic_lobes(m))
    } else {
        None
    };
    let amoeba_lobes = amoeba_lobes_opt.as_ref();
    let owned_lut =
        if ct == CellType::ProtistAmoebaProteus && !m.abscission_complete && world.amoeba_lut().is_none()
        {
            amoeba_lobes.map(|l| AmoebaRadiusLut::build(m, l))
        } else {
            None
        };
    let amoeba_lut = world.amoeba_lut().or(owned_lut.as_ref());

    // 1. Sculpted Perinuclear Rough ER Cisternae wrapping behind/beside nucleus (and twin daughter nuclei)
    if vis.is_visible(OrganelleKind::RoughEr)
        && (m.nuclear_envelope_integrity > 0.25 || ct == CellType::MammalianNeuron)
    {
        let rer_col = OrganelleKind::RoughEr.rgba_f32();
        let er_specs = collect_rough_er_sheets(m, &nuclei, amoeba_lobes, amoeba_lut);
        for spec in er_specs {
            let (origin, axis_u, axis_v, normal_dir) = if ct == CellType::ApicomplexanTachyzoite {
                (spec.center, Vec3::Z, Vec3::Y, Vec3::X)
            } else {
                (spec.center, spec.u_dir, spec.v_dir, spec.n_dir)
            };
            push_curved_cisterna_sheet(
                verts,
                indices,
                origin,
                axis_u,
                axis_v,
                normal_dir,
                spec.u_span,
                spec.v_span,
                spec.curve_depth,
                spec.half_thick,
                spec.ripple_amp,
                spec.nu,
                spec.nv,
                rer_col,
                [4.0, 0.35, 0.22, 4.0],
            );
        }
    }

    // 2. Sculpted Stacked Crescent Golgi Cisternae with Swollen Rims
    if !ct.lacks_endomembrane_organelles()
        && vis.is_visible(OrganelleKind::GolgiApparatus)
        && m.golgi_fragmentation <= 0.35
    {
        let base_col = OrganelleKind::GolgiApparatus.rgba_f32();
        let cis_to_trans_col = |t: f32| -> [f32; 4] {
            [
                (base_col[0] + 0.10 - 0.20 * t).clamp(0.0, 1.0),
                (base_col[1] + 0.08 - 0.18 * t).clamp(0.0, 1.0),
                (base_col[2] + 0.06 - 0.12 * t).clamp(0.0, 1.0),
                1.0,
            ]
        };
        if ct == CellType::ApicomplexanTachyzoite {
            let z_splits: &[f32] = if m.apicomplexan_apicoplast_split > 0.25 {
                &[-0.75, 0.75]
            } else {
                &[0.0]
            };
            for &zs in z_splits {
                for c_i in 0..4 {
                    let t = c_i as f32 / 3.0;
                    push_golgi_cisterna_sac(
                        verts,
                        indices,
                        Vec3::new(-0.35 + c_i as f32 * 0.22, 1.45, zs),
                        Vec3::Z,
                        Vec3::Y,
                        Vec3::X,
                        0.76 - 0.08 * t,
                        0.70 - 0.08 * t,
                        -0.22,
                        0.036,
                        c_i as f32 * 1.1,
                        12,
                        10,
                        cis_to_trans_col(t),
                        [4.0, 0.38, 0.34, 9.0],
                    );
                }
            }
        } else if matches!(
            ct,
            CellType::PlantParenchyma
                | CellType::FungalBuddingYeast
                | CellType::ProtistAmoebaProteus
                | CellType::CiliateParamecium
        ) {
            let spots = match ct {
                CellType::ProtistAmoebaProteus => {
                    if m.twin_daughter_nuclei {
                        [
                            Vec3::new(-3.4, 0.0, -1.0),
                            Vec3::new(3.4, 0.0, -0.9),
                            Vec3::new(-2.4, 0.05, 1.1),
                        ]
                    } else {
                        [
                            Vec3::new(2.2, 0.0, -0.9),
                            Vec3::new(-2.0, 0.05, 1.0),
                            Vec3::new(0.8, -0.1, 1.3),
                        ]
                    }
                }
                CellType::PlantParenchyma => [
                    Vec3::new(-4.8, 6.2, -1.6) * m.protoplast_turgor_scale,
                    Vec3::new(-7.6, -3.4, -1.4) * m.protoplast_turgor_scale,
                    Vec3::new(1.8, 6.4, -1.5) * m.protoplast_turgor_scale,
                ],
                CellType::FungalBuddingYeast => [
                    Vec3::new(-6.2, 2.2, -1.4),
                    Vec3::new(-1.2, -2.8, -1.5),
                    Vec3::new(-4.0, -2.6, 1.4),
                ],
                _ => [
                    Vec3::new(-5.2, 2.1, -1.4),
                    Vec3::new(2.8, -2.0, -1.5),
                    Vec3::new(-1.4, -2.2, 1.1),
                ],
            };
            for (s_i, &raw_base) in spots.iter().enumerate() {
                let mut adj_base = raw_base;
                if ct == CellType::PlantParenchyma {
                    for &(nc, nr) in &nuclei {
                        let d = adj_base - nc;
                        let len = d.length();
                        let req = nr + 1.10;
                        if len < req {
                            let dir = if len > 1e-3 { d / len } else { Vec3::new(0.4, 0.8, -0.4).normalize() };
                            adj_base = nc + dir * req;
                        }
                    }
                }
                let base = clamp_point_inside_cell_fast(adj_base, m, amoeba_lobes, amoeba_lut, 0.52);
                let tilt = Quat::from_rotation_z(0.35 * s_i as f32) * Quat::from_rotation_y(0.25);
                let n_dir = tilt * Vec3::Y;
                let u_dir = tilt * Vec3::X;
                let v_dir = n_dir.cross(u_dir).normalize_or_zero();
                for c_i in 0..4 {
                    let t = c_i as f32 / 3.0;
                    push_golgi_cisterna_sac(
                        verts,
                        indices,
                        base + n_dir * (c_i as f32 * 0.21),
                        u_dir,
                        v_dir,
                        n_dir,
                        1.15 - 0.14 * (t - 0.5).abs() * 2.0,
                        0.82 - 0.10 * (t - 0.5).abs() * 2.0,
                        -0.22 - 0.06 * t,
                        0.038,
                        s_i as f32 * 2.3 + c_i as f32,
                        14,
                        10,
                        cis_to_trans_col(t),
                        [4.0, 0.38, 0.34, 9.0],
                    );
                }
            }
        } else if ct == CellType::AnimalMeiosis && m.meiosis_tetrad_split >= 0.15 {
            let anchor = nuclei
                .first()
                .map(|n| n.0)
                .unwrap_or_else(|| Vec3::new(-5.8, 3.2, 0.0));
            let base = clamp_point_inside_cell_fast(
                anchor + Vec3::new(1.1, -0.75, -0.45),
                m,
                amoeba_lobes,
                amoeba_lut,
                0.78,
            );
            let n_dir = Vec3::new(0.88, 0.35, 0.32).normalize_or_zero();
            let u_dir = Vec3::Y.cross(n_dir).normalize_or_zero();
            let v_dir = n_dir.cross(u_dir).normalize_or_zero();
            for c_i in 0..3 {
                let t = c_i as f32 / 2.0;
                let origin = clamp_point_inside_cell_fast(
                    base + n_dir * (c_i as f32 * 0.20),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.55,
                );
                push_golgi_cisterna_sac(
                    verts,
                    indices,
                    origin,
                    u_dir,
                    v_dir,
                    n_dir,
                    0.88 - 0.10 * t,
                    0.64 - 0.08 * t,
                    -0.20,
                    0.036,
                    c_i as f32 * 1.7,
                    14,
                    10,
                    cis_to_trans_col(t),
                    [4.0, 0.38, 0.34, 9.0],
                );
            }
        } else if ct == CellType::ReptileOvum {
            // Compact single-stack blastodisc Golgi nestled strictly inside the apical germinal disc meniscus
            let (raw_base, u_dir, v_dir, n_dir, g_layers) = golgi_ribbon_pose(ct, m);
            let base = clamp_point_inside_cell_fast(raw_base, m, amoeba_lobes, amoeba_lut, 0.85);
            for c_i in 0..g_layers {
                let t = c_i as f32 / (g_layers - 1).max(1) as f32;
                let width_bell = 1.0 - (t - 0.45).abs() * 0.40;
                let origin = clamp_point_inside_cell_fast(
                    base + n_dir * (c_i as f32 * 0.20),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.78,
                );
                push_golgi_cisterna_sac(
                    verts,
                    indices,
                    origin,
                    u_dir,
                    v_dir,
                    n_dir,
                    1.08 + 0.24 * width_bell,
                    0.68 + 0.14 * width_bell,
                    -0.15 - 0.08 * t,
                    0.032,
                    c_i as f32 * 1.4,
                    16,
                    10,
                    cis_to_trans_col(t),
                    [4.0, 0.38, 0.34, 9.0],
                );
            }
        } else {
            let (raw_base, u_dir, v_dir, n_dir, g_layers) = golgi_ribbon_pose(ct, m);
            let base = clamp_point_inside_cell_fast(raw_base, m, amoeba_lobes, amoeba_lut, 0.65);
            for c_i in 0..g_layers {
                let t = c_i as f32 / (g_layers - 1).max(1) as f32;
                let width_bell = 1.0 - (t - 0.45).abs() * 0.45;
                let origin = clamp_point_inside_cell_fast(
                    base + n_dir * (c_i as f32 * 0.34),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.48,
                );
                push_golgi_cisterna_sac(
                    verts,
                    indices,
                    origin,
                    u_dir,
                    v_dir,
                    n_dir,
                    2.15 + 0.60 * width_bell,
                    1.34 + 0.34 * width_bell,
                    -0.28 - 0.18 * t,
                    0.044,
                    c_i as f32 * 1.4,
                    20,
                    12,
                    cis_to_trans_col(t),
                    [4.0, 0.38, 0.34, 9.0],
                );
            }

            // Secondary lateral Golgi ribbon lobe linked via tubular bridges
            let lobe_rot = Quat::from_axis_angle(v_dir, 0.38);
            let lu_dir = (lobe_rot * u_dir).normalize_or_zero();
            let ln_dir = (lobe_rot * n_dir).normalize_or_zero();
            let lv_dir = ln_dir.cross(lu_dir).normalize_or_zero();
            let lobe_base = clamp_point_inside_cell_fast(
                base + u_dir * 2.05 - v_dir * 0.45 + n_dir * 0.20,
                m,
                amoeba_lobes,
                amoeba_lut,
                0.78,
            );
            for c_i in 0..4usize {
                let t = c_i as f32 / 3.0;
                let width_bell = 1.0 - (t - 0.45).abs() * 0.40;
                let origin = clamp_point_inside_cell_fast(
                    lobe_base + ln_dir * (c_i as f32 * 0.30),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.48,
                );
                push_golgi_cisterna_sac(
                    verts,
                    indices,
                    origin,
                    lu_dir,
                    lv_dir,
                    ln_dir,
                    (1.65 + 0.42 * width_bell) * 0.92,
                    (1.02 + 0.24 * width_bell) * 0.92,
                    -0.24 - 0.12 * t,
                    0.040,
                    c_i as f32 * 2.1 + 5.0,
                    16,
                    10,
                    cis_to_trans_col(t),
                    [4.0, 0.38, 0.34, 9.0],
                );
            }

            // Twin daughter Golgi ribbon alongside the +X nucleus during late Telophase / Cytokinesis / FinalCytokinesis
            if m.twin_daughter_nuclei && nuclei.len() == 2 {
                let n1 = nuclei[1].0;
                let n1_rad = nuclei[1].1;
                let n_dir2 = Vec3::new(-0.86, 0.42, -0.28).normalize_or_zero();
                let u_dir2 = Vec3::Y.cross(n_dir2).normalize_or_zero();
                let v_dir2 = n_dir2.cross(u_dir2).normalize_or_zero();
                let raw_base2 = n1 + Vec3::new(-(n1_rad + 0.95), 0.72, -0.35);
                let base2 = clamp_point_inside_cell_fast(raw_base2, m, amoeba_lobes, amoeba_lut, 0.55);
                let g2_layers = g_layers.min(5);
                for c_i in 0..g2_layers {
                    let t = c_i as f32 / (g2_layers - 1).max(1) as f32;
                    let width_bell = 1.0 - (t - 0.45).abs() * 0.42;
                    let origin = clamp_point_inside_cell_fast(
                        base2 + n_dir2 * (c_i as f32 * 0.30),
                        m,
                        amoeba_lobes,
                        amoeba_lut,
                        0.45,
                    );
                    push_golgi_cisterna_sac(
                        verts,
                        indices,
                        origin,
                        u_dir2,
                        v_dir2,
                        n_dir2,
                        1.85 + 0.48 * width_bell,
                        1.15 + 0.26 * width_bell,
                        -0.25 - 0.14 * t,
                        0.042,
                        c_i as f32 * 1.4 + 3.0,
                        16,
                        10,
                        cis_to_trans_col(t),
                        [4.0, 0.38, 0.34, 9.0],
                    );
                }
            }
        }
    }

    // Safety net: keep every sculpted ER and Golgi vertex strictly inside the plasma membrane
    for v in verts.iter_mut() {
        let mut p = Vec3::from_array(v.pos);
        let sdf = if let Some(lut) = amoeba_lut {
            amoeba_envelope_sdf_only_lut(p, m, lut)
        } else {
            cell_envelope_sdf_only(p, m, amoeba_lobes)
        };
        if sdf > -0.14 {
            let (exact_sdf, n) = if let Some(lut) = amoeba_lut {
                amoeba_envelope_sdf_and_normal_lut(p, m, lut)
            } else {
                cell_envelope_sdf_and_normal_cached(p, m, amoeba_lobes)
            };
            if exact_sdf > -0.14 {
                p -= n * (exact_sdf + 0.16);
                v.pos = p.to_array();
            }
        }
    }
}

/// Computes world-space pose and cisternal dimensions for one of the 7 sweeping concentric
/// Plasma Cell secretory Rough ER whorls flanking the Golgi Hof in the `+X / ±Y / -Z` domain.
fn plasma_cell_er_sheet_pose(
    layer: usize,
    m: &crate::cell_cycle::CycleMorphology,
) -> (Vec3, Vec3, Vec3, Vec3, f32, f32) {
    let hub = Vec3::new(-0.90, 0.0, -0.35);
    let (n_dir, rad, wu, wv) = if layer < 4 {
        let idx = layer as f32;
        let dir = Vec3::new(0.88, 0.14 * (idx - 1.5), -0.38).normalize_or_zero();
        (dir, 2.0 + idx * 0.85, 3.4 - idx * 0.24, 2.55 - idx * 0.16)
    } else {
        let dirs = [
            (Vec3::new(0.45, 0.72, -0.52).normalize_or_zero(), 3.25_f32),
            (Vec3::new(0.38, -0.74, -0.55).normalize_or_zero(), 3.25_f32),
            (Vec3::new(0.70, -0.20, -0.68).normalize_or_zero(), 3.95_f32),
        ];
        let (dir, r) = dirs[(layer - 4).min(2)];
        (dir, r, 2.85, 2.15)
    };
    let u_dir = Vec3::Y.cross(n_dir).normalize_or_zero();
    let v_dir = n_dir.cross(u_dir).normalize_or_zero();
    let center = clamp_point_inside_cell_fast(hub + n_dir * rad, m, None, None, 0.65);
    (center, u_dir, v_dir, n_dir, wu, wv)
}

/// Computes a smooth vertex normal on an indexed `(nx + 1) x (nt + 1)` surface grid,
/// averaging adjacent-ring cross-products cleanly when `dp_dt` collapses at a pole.
pub fn compute_grid_vertex_normal(
    positions: &[Vec3],
    nx: usize,
    nt: usize,
    ix: usize,
    it: usize,
) -> Vec3 {
    let stride = nt + 1;
    let ix_prev = ix.saturating_sub(1);
    let ix_next = (ix + 1).min(nx);
    let it_prev = if it == 0 { nt - 1 } else { it - 1 };
    let it_next = if it == nt { 1 } else { it + 1 };
    let dp_dx = positions[ix_next * stride + it] - positions[ix_prev * stride + it];
    let dp_dt = positions[ix * stride + it_next] - positions[ix * stride + it_prev];
    let n = dp_dt.cross(dp_dx);
    if n.length_squared() > 1e-10 {
        return n.normalize_or_zero();
    }
    if (ix == 0 || ix == nx) && nx >= 1 && nt >= 3 {
        let adj = if ix == 0 { 1 } else { nx - 1 };
        let mut pole_sum = Vec3::ZERO;
        for j in 0..nt {
            let jp = if j == 0 { nt - 1 } else { j - 1 };
            let jn = j + 1;
            let ring_dt = positions[adj * stride + jn] - positions[adj * stride + jp];
            let dx_pole = if ix == 0 {
                positions[adj * stride + j] - positions[j]
            } else {
                positions[nx * stride + j] - positions[adj * stride + j]
            };
            pole_sum += ring_dt.cross(dx_pole);
        }
        if pole_sum.length_squared() > 1e-10 {
            return pole_sum.normalize_or_zero();
        }
    }
    Vec3::Y
}

fn push_indexed_grid(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    nx: usize,
    nt: usize,
    positions: &[Vec3],
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let base_idx = verts.len() as u32;
    let stride = nt + 1;
    for ix in 0..=nx {
        for it in 0..=nt {
            let p = positions[ix * stride + it];
            let normal = compute_grid_vertex_normal(positions, nx, nt, ix, it);
            verts.push(SurfaceVertex {
                pos: p.to_array(),
                normal: normal.to_array(),
                color,
                mat_params,
            });
        }
    }
    for ix in 0..nx {
        for it in 0..nt {
            let a = base_idx + (ix * stride + it) as u32;
            let b = base_idx + ((ix + 1) * stride + it) as u32;
            let c = base_idx + ((ix + 1) * stride + it + 1) as u32;
            let d = base_idx + (ix * stride + it + 1) as u32;
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
}

fn push_x_profile_surface<F>(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    nx: usize,
    nt: usize,
    x_min: f32,
    x_max: f32,
    color: [f32; 4],
    mat_params: [f32; 4],
    profile_fn: F,
) where
    F: Fn(f32, f32) -> (f32, f32),
{
    let mut positions = Vec::with_capacity((nx + 1) * (nt + 1));
    let span = (x_max - x_min).max(0.5);
    for ix in 0..=nx {
        let u = ix as f32 / nx as f32;
        let x = x_min + u * span;
        let x_eval = x_min + (0.002 + 0.996 * u) * span;
        let cap_scale = if ix == 0 || ix == nx { 0.0 } else { 1.0 };
        for it in 0..=nt {
            let th = (it as f32 / nt as f32) * std::f32::consts::TAU;
            let (sy, r) = profile_fn(x_eval, th);
            let rr = r * cap_scale;
            positions.push(Vec3::new(x, sy + rr * th.cos(), rr * th.sin()));
        }
    }
    push_indexed_grid(verts, indices, nx, nt, &positions, color, mat_params);
}

#[allow(clippy::too_many_arguments)]
fn push_open_tube_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    nx: usize,
    nt: usize,
    x_min: f32,
    x_max: f32,
    center_y: f32,
    radius: f32,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let mut positions = Vec::with_capacity((nx + 1) * (nt + 1));
    let span = (x_max - x_min).max(0.5);
    for ix in 0..=nx {
        let u = ix as f32 / nx as f32;
        let x = x_min + u * span;
        for it in 0..=nt {
            let th = (it as f32 / nt as f32) * std::f32::consts::TAU;
            positions.push(Vec3::new(
                x,
                center_y + radius * th.cos(),
                radius * th.sin(),
            ));
        }
    }
    push_indexed_grid(verts, indices, nx, nt, &positions, color, mat_params);
}

/// Sweeps a smooth circular cross-section along an arbitrary 3D centerline `(pos, radius)`
/// using parallel-transported orthonormal frames so vertex normals stay smooth and outward-facing.
fn push_swept_profile_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    samples: &[(Vec3, f32)],
    slices: usize,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    if samples.len() < 2 || slices < 3 {
        return;
    }
    let nx = samples.len() - 1;
    let mut positions = Vec::with_capacity(samples.len() * (slices + 1));
    let mut prev_t = Vec3::Y;
    for k in 1..samples.len() {
        let d = samples[k].0 - samples[0].0;
        if d.length_squared() > 1e-8 {
            prev_t = d.normalize();
            break;
        }
    }
    let ref_up = if prev_t.y.abs() < 0.90 { Vec3::Y } else { Vec3::X };
    let mut frame_u = prev_t.cross(ref_up).normalize_or(Vec3::Z);
    let mut frame_v = prev_t.cross(frame_u).normalize_or(Vec3::X);
    // Ensure U x V = T so dp_dt x dp_dx points strictly outward
    if frame_u.cross(frame_v).dot(prev_t) < 0.0 {
        frame_v = -frame_v;
    }

    for (ix, &(center, radius)) in samples.iter().enumerate() {
        let raw_t = if ix == 0 {
            samples[1].0 - samples[0].0
        } else if ix == nx {
            samples[nx].0 - samples[nx - 1].0
        } else {
            samples[ix + 1].0 - samples[ix - 1].0
        };
        let t = if raw_t.length_squared() > 1e-8 {
            raw_t.normalize()
        } else {
            prev_t
        };
        let rot = Quat::from_rotation_arc(prev_t, t);
        frame_u = (rot * frame_u).normalize_or(frame_u);
        frame_v = t.cross(frame_u).normalize_or(frame_v);
        if frame_u.cross(frame_v).dot(t) < 0.0 {
            frame_v = -frame_v;
        }
        prev_t = t;
        for it in 0..=slices {
            let th = (it as f32 / slices as f32) * std::f32::consts::TAU;
            let (st, ct) = th.sin_cos();
            let offset = (frame_u * ct + frame_v * st) * radius;
            positions.push(center + offset);
        }
    }
    push_indexed_grid(verts, indices, nx, slices, &positions, color, mat_params);
}

/// Sweeps a tapered translucent thecal horn whose base skirt (`ix == 0`) conforms flush onto the
/// curved cell envelope (`sd >= 0.012`) and smoothly fades alpha & Fresnel boost from `0.0` across
/// the first 4 collar rings so no hard circular attachment ring is visible through the translucent hull.
fn push_swept_thecal_horn_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    samples: &[(Vec3, f32)],
    slices: usize,
    morph: &crate::cell_cycle::CycleMorphology,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    if samples.len() < 2 || slices < 3 {
        return;
    }
    let nx = samples.len() - 1;
    let stride = slices + 1;
    let mut positions = Vec::with_capacity(samples.len() * stride);
    let mut prev_t = Vec3::Y;
    for k in 1..samples.len() {
        let d = samples[k].0 - samples[0].0;
        if d.length_squared() > 1e-8 {
            prev_t = d.normalize();
            break;
        }
    }
    let ref_up = if prev_t.y.abs() < 0.90 { Vec3::Y } else { Vec3::X };
    let mut frame_u = prev_t.cross(ref_up).normalize_or(Vec3::Z);
    let mut frame_v = prev_t.cross(frame_u).normalize_or(Vec3::X);
    if frame_u.cross(frame_v).dot(prev_t) < 0.0 {
        frame_v = -frame_v;
    }

    for (ix, &(center, radius)) in samples.iter().enumerate() {
        let raw_t = if ix == 0 {
            samples[1].0 - samples[0].0
        } else if ix == nx {
            samples[nx].0 - samples[nx - 1].0
        } else {
            samples[ix + 1].0 - samples[ix - 1].0
        };
        let t = if raw_t.length_squared() > 1e-8 {
            raw_t.normalize()
        } else {
            prev_t
        };
        let rot = Quat::from_rotation_arc(prev_t, t);
        frame_u = (rot * frame_u).normalize_or(frame_u);
        frame_v = t.cross(frame_u).normalize_or(frame_v);
        if frame_u.cross(frame_v).dot(t) < 0.0 {
            frame_v = -frame_v;
        }
        prev_t = t;
        for it in 0..=slices {
            let th = (it as f32 / slices as f32) * std::f32::consts::TAU;
            let (st, ct) = th.sin_cos();
            let mut p = center + (frame_u * ct + frame_v * st) * radius;
            let (sd, n_env) = crate::organelles::cell_envelope_sdf_and_normal(p, morph);
            if ix == 0 {
                // Seat the attachment skirt ring flush on the curved outer theca (just outside sd = 0.012)
                p -= n_env * (sd - 0.012);
            } else if sd < 0.012 {
                p += n_env * (0.012 - sd);
            }
            positions.push(p);
        }
    }

    let base_idx = verts.len() as u32;
    let fade_rings = 4.0_f32.min(nx as f32).max(1.0);
    for ix in 0..=nx {
        let u_fade = (ix as f32 / fade_rings).clamp(0.0, 1.0);
        let seam_fade = u_fade * u_fade * (3.0 - 2.0 * u_fade);
        let mut v_col = color;
        v_col[3] = color[3] * seam_fade;
        let mut v_mat = mat_params;
        v_mat[2] = mat_params[2] * seam_fade;
        for it in 0..=slices {
            let p = positions[ix * stride + it];
            let normal = compute_grid_vertex_normal(&positions, nx, slices, ix, it);
            verts.push(SurfaceVertex {
                pos: p.to_array(),
                normal: normal.to_array(),
                color: v_col,
                mat_params: v_mat,
            });
        }
    }
    for ix in 0..nx {
        for it in 0..slices {
            let a = base_idx + (ix * stride + it) as u32;
            let b = base_idx + ((ix + 1) * stride + it) as u32;
            let c = base_idx + ((ix + 1) * stride + it + 1) as u32;
            let d = base_idx + (ix * stride + it + 1) as u32;
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
}

fn push_ellipsoid_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    stacks: usize,
    slices: usize,
    center: Vec3,
    radii: Vec3,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    for i in 0..=stacks {
        let phi = (i as f32 / stacks as f32) * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for j in 0..=slices {
            let th = (j as f32 / slices as f32) * std::f32::consts::TAU;
            let (st, ct) = th.sin_cos();
            // Advance along -X -> +X as i increases so dp_dt x dp_dx points strictly outward with CCW exterior winding.
            let dir = Vec3::new(-cp, sp * ct, sp * st);
            positions.push(center + dir * radii);
        }
    }
    push_indexed_grid(verts, indices, stacks, slices, &positions, color, mat_params);
}

#[inline]
fn rounded_box_surface_point(dir: Vec3, half_extents: Vec3, corner_r: f32) -> Vec3 {
    let d = dir.normalize_or_zero();
    let mut t = half_extents.min_element();
    for _ in 0..14 {
        let p = d * t;
        let (sdf, n) = rounded_box_sdf_and_normal(p, half_extents, corner_r);
        let denom = d.dot(n).abs().max(0.35);
        t = (t - sdf / denom).max(0.2);
        if sdf.abs() < 1e-4 {
            break;
        }
    }
    d * t
}

#[inline]
fn meiosis_surface_point(
    origin: Vec3,
    dir: Vec3,
    s_max_limit: f32,
    m: &crate::cell_cycle::CycleMorphology,
) -> Vec3 {
    let d = dir.normalize_or_zero();
    let mut lo = 0.0_f32;
    let mut hi = s_max_limit.max(0.5);
    if cell_envelope_sdf_only(origin + d * hi, m, None) < 0.0 {
        for _ in 0..8 {
            hi += 2.0;
            if cell_envelope_sdf_only(origin + d * hi, m, None) >= 0.0 {
                break;
            }
        }
    }
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if cell_envelope_sdf_only(origin + d * mid, m, None) <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    origin + d * (0.5 * (lo + hi))
}

/// Projects the Meiosis I/II 4-lobed tetrad plasma membrane onto the exact `smin` SDF isosurface,
/// preserving smooth cleavage waists under the actomyosin rings and matching physics confinement.
fn push_meiosis_tetrad_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    m: &crate::cell_cycle::CycleMorphology,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let (cs, r_lobe) = meiosis_tetrad_lobes(m);
    let cx = cs[2].x;
    let cy = cs[2].y.abs();
    let d_origin = cell_envelope_sdf_only(Vec3::ZERO, m, None);

    let emit_projected_shell = |verts: &mut Vec<SurfaceVertex>,
                                indices: &mut Vec<u32>,
                                origin: Vec3,
                                stacks: usize,
                                slices: usize,
                                clamp_x_plane: bool| {
        let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
        for i in 0..=stacks {
            let phi = (i as f32 / stacks as f32) * std::f32::consts::PI;
            let (sp, cp) = phi.sin_cos();
            for j in 0..=slices {
                let th = (j as f32 / slices as f32) * std::f32::consts::TAU;
                let (st, ct) = th.sin_cos();
                let dir = Vec3::new(sp * st, -cp, sp * ct);
                let mut s_max = r_lobe + cy + cx + 1.5;
                if clamp_x_plane {
                    if origin.x > 0.0 && dir.x < -1e-4 {
                        s_max = s_max.min(origin.x / -dir.x);
                    } else if origin.x < 0.0 && dir.x > 1e-4 {
                        s_max = s_max.min(-origin.x / dir.x);
                    }
                }
                positions.push(meiosis_surface_point(origin, dir, s_max, m));
            }
        }
        push_indexed_grid(verts, indices, stacks, slices, &positions, color, mat_params);
    };

    if d_origin <= 0.0 {
        emit_projected_shell(verts, indices, Vec3::ZERO, 36, 44, false);
    } else {
        emit_projected_shell(verts, indices, Vec3::new(-cx, 0.0, 0.0), 32, 36, true);
        emit_projected_shell(verts, indices, Vec3::new(cx, 0.0, 0.0), 32, 36, true);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_rounded_box_surface_at(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    stacks: usize,
    slices: usize,
    center: Vec3,
    half_extents: Vec3,
    corner_r: f32,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    for i in 0..=stacks {
        let phi = (i as f32 / stacks as f32) * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for j in 0..=slices {
            let th = (j as f32 / slices as f32) * std::f32::consts::TAU;
            let (st, ct) = th.sin_cos();
            let dir = Vec3::new(cp, sp * ct, sp * st);
            positions.push(center + rounded_box_surface_point(dir, half_extents, corner_r));
        }
    }
    push_indexed_grid(verts, indices, stacks, slices, &positions, color, mat_params);
}

fn push_rounded_box_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    stacks: usize,
    slices: usize,
    half_extents: Vec3,
    corner_r: f32,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    push_rounded_box_surface_at(
        verts,
        indices,
        stacks,
        slices,
        Vec3::ZERO,
        half_extents,
        corner_r,
        color,
        mat_params,
    );
}

/// Smooth cylindrical Petri-dish frustule (overlapping upper epitheca lid over slightly narrower
/// lower hypotheca base) matching `frustule_pillbox_sdf_and_normal` for centric marine diatoms.
#[allow(clippy::too_many_arguments)]
fn push_pillbox_frustule_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    slices: usize,
    radius_xz: f32,
    half_height_y: f32,
    bevel_r: f32,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let rx_top = radius_xz.max(1.5);
    let rx_bot = rx_top * 0.955;
    let hy = half_height_y.max(1.5);
    let bevel = bevel_r.min(hy * 0.42).min(rx_bot * 0.35);

    let mut profile: Vec<(f32, f32)> = Vec::with_capacity(40);
    // 1. Top epitheca valve face (center -> bevel start)
    let face_steps = 8usize;
    for k in 0..=face_steps {
        let u = k as f32 / face_steps as f32;
        profile.push(((rx_top - bevel) * u, hy));
    }
    // 2. Top epitheca rounded bevel (PI/2 -> 0)
    let bevel_steps = 6usize;
    for k in 1..=bevel_steps {
        let a = std::f32::consts::FRAC_PI_2 * (1.0 - k as f32 / bevel_steps as f32);
        profile.push(((rx_top - bevel) + bevel * a.cos(), (hy - bevel) + bevel * a.sin()));
    }
    // 3. Upper epitheca girdle sidewall
    let side_steps = 4usize;
    let girdle_top_y = -0.10;
    for k in 1..=side_steps {
        let u = k as f32 / side_steps as f32;
        let y = (hy - bevel) * (1.0 - u) + girdle_top_y * u;
        profile.push((rx_top, y));
    }
    // 4. Overlapping girdle seam (epitheca lid -> nested hypotheca base)
    let girdle_bot_y = -0.34;
    profile.push((0.5 * (rx_top + rx_bot), 0.5 * (girdle_top_y + girdle_bot_y)));
    profile.push((rx_bot, girdle_bot_y));
    // 5. Lower hypotheca girdle sidewall
    for k in 1..=side_steps {
        let u = k as f32 / side_steps as f32;
        let y = girdle_bot_y * (1.0 - u) + (-hy + bevel) * u;
        profile.push((rx_bot, y));
    }
    // 6. Bottom hypotheca rounded bevel (0 -> -PI/2)
    for k in 1..=bevel_steps {
        let a = -std::f32::consts::FRAC_PI_2 * (k as f32 / bevel_steps as f32);
        profile.push(((rx_bot - bevel) + bevel * a.cos(), (-hy + bevel) + bevel * a.sin()));
    }
    // 7. Bottom hypotheca valve face (bevel end -> center)
    for k in 1..=face_steps {
        let u = 1.0 - k as f32 / face_steps as f32;
        profile.push(((rx_bot - bevel) * u, -hy));
    }

    let stacks = profile.len() - 1;
    let mut positions = Vec::with_capacity(profile.len() * (slices + 1));
    for &(r, y) in &profile {
        for j in 0..=slices {
            let th = (j as f32 / slices as f32) * std::f32::consts::TAU;
            let (st, ct) = th.sin_cos();
            positions.push(Vec3::new(r * ct, y, r * st));
        }
    }
    push_indexed_grid(verts, indices, stacks, slices, &positions, color, mat_params);
}

/// Smooth anatomically waisted vertebrate Retinal Rod Photoreceptor surface matching
/// `photoreceptor_radius_at_y` (Outer Segment -> 9+0 Connecting Cilium waist -> Inner Segment -> Synaptic Spherule).
#[allow(clippy::too_many_arguments)]
fn push_photoreceptor_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    stacks: usize,
    slices: usize,
    morph: &crate::cell_cycle::CycleMorphology,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let hy = morph.radius_yz_um.max(4.0);
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    for i in 0..=stacks {
        let u = i as f32 / stacks as f32;
        let y = hy * (1.0 - 2.0 * u);
        let r = if i == 0 || i == stacks {
            0.0
        } else {
            crate::organelles::photoreceptor_radius_at_y(y, morph)
        };
        for j in 0..=slices {
            let th = (j as f32 / slices as f32) * std::f32::consts::TAU;
            let (st, ct) = th.sin_cos();
            positions.push(Vec3::new(r * ct, y, r * st));
        }
    }
    push_indexed_grid(verts, indices, stacks, slices, &positions, color, mat_params);
}

fn push_amoeba_surface(
    verts: &mut Vec<SurfaceVertex>,
    indices: &mut Vec<u32>,
    morph: &crate::cell_cycle::CycleMorphology,
    lobes: &[(f32, f32, f32, f32); 6],
    scale: f32,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let rings_half = 22usize;
    let total_rings = rings_half * 2;
    let nt = 180usize;
    let mut positions = Vec::with_capacity((total_rings + 1) * (nt + 1));
    let mut ring_r = Vec::with_capacity(nt + 1);
    for it in 0..=nt {
        let phi = (it as f32 / nt as f32) * std::f32::consts::TAU;
        ring_r.push((phi, amoeba_horizontal_radius_cached(phi, morph, lobes) * scale));
    }

    for ir in 0..=total_rings {
        let s = ir as f32 / total_rings as f32;
        let is_top = s <= 0.5;
        let u_lin = if is_top { s * 2.0 } else { (1.0 - s) * 2.0 };
        // Cluster rings smoothly toward the horizontal pseudopod equator (u -> 1) where vertical curvature peaks
        let u = (u_lin * std::f32::consts::FRAC_PI_2).sin();
        let (h_top, h_bot) = amoeba_vertical_half_heights(u, morph);
        let prof = (1.0 - u.powf(2.6)).max(0.0).sqrt();
        let y = if is_top {
            h_top * prof * scale
        } else {
            -h_bot * prof * scale
        };
        for &(phi, r_max) in &ring_r {
            let r = r_max * u;
            positions.push(Vec3::new(r * phi.cos(), y, r * phi.sin()));
        }
    }
    push_indexed_grid(verts, indices, total_rings, nt, &positions, color, mat_params);
}

#[inline]
fn push_sphere_inst(
    dst: &mut Vec<GpuInstanceRaw>,
    center: Vec3,
    scale: Vec3,
    rot: Quat,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let model = Mat4::from_scale_rotation_translation(scale, rot, center);
    dst.push(GpuInstanceRaw {
        model_cols: model.to_cols_array_2d(),
        base_color: color,
        mat_params,
    });
}

#[inline]
fn push_capsule_inst(
    dst: &mut Vec<GpuInstanceRaw>,
    p0: Vec3,
    p1: Vec3,
    radius: f32,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let d = p1 - p0;
    let len = d.length();
    if len < 1e-4 {
        return;
    }
    let dir = d / len;
    let rot = Quat::from_rotation_arc(Vec3::X, dir);
    let mid = (p0 + p1) * 0.5;
    let scale = Vec3::new((len * 0.5).max(0.01), radius, radius);
    let model = Mat4::from_scale_rotation_translation(scale, rot, mid);
    dst.push(GpuInstanceRaw {
        model_cols: model.to_cols_array_2d(),
        base_color: color,
        mat_params,
    });
}

#[inline]
fn push_torus_inst(
    dst: &mut Vec<GpuInstanceRaw>,
    center: Vec3,
    normal_axis: Vec3,
    major_radius: f32,
    axial_thickness: f32,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let dir = normal_axis.normalize_or_zero();
    let axis = if dir.length_squared() > 1e-5 { dir } else { Vec3::X };
    let rot = Quat::from_rotation_arc(Vec3::X, axis);
    let scale = Vec3::new(axial_thickness, major_radius, major_radius);
    let model = Mat4::from_scale_rotation_translation(scale, rot, center);
    dst.push(GpuInstanceRaw {
        model_cols: model.to_cols_array_2d(),
        base_color: color,
        mat_params,
    });
}

#[inline]
fn push_ring_capsules(
    dst: &mut Vec<GpuInstanceRaw>,
    center: Vec3,
    axis: Vec3,
    ring_radius: f32,
    tube_radius: f32,
    segs: usize,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let n = axis.normalize_or_zero();
    let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
    let u = n.cross(ref_v).normalize_or_zero();
    let v = n.cross(u).normalize_or_zero();
    for s_i in 0..segs {
        let a0 = s_i as f32 * std::f32::consts::TAU / segs as f32;
        let a1 = (s_i + 1) as f32 * std::f32::consts::TAU / segs as f32;
        let p0 = center + u * (ring_radius * a0.cos()) + v * (ring_radius * a0.sin());
        let p1 = center + u * (ring_radius * a1.cos()) + v * (ring_radius * a1.sin());
        push_capsule_inst(dst, p0, p1, tube_radius, color, mat_params);
    }
}

#[inline]
fn eval_quad_bezier(a: Vec3, ctrl: Vec3, b: Vec3, t: f32) -> Vec3 {
    let omt = 1.0 - t;
    a * (omt * omt) + ctrl * (2.0 * omt * t) + b * (t * t)
}

#[allow(clippy::too_many_arguments)]
fn push_curved_branch(
    dst: &mut Vec<GpuInstanceRaw>,
    a: Vec3,
    ctrl: Vec3,
    b: Vec3,
    r_start: f32,
    r_end: f32,
    segs: usize,
    color: [f32; 4],
    mat_params: [f32; 4],
) {
    let n = segs.max(2);
    for s_i in 0..n {
        let t0 = s_i as f32 / n as f32;
        let t1 = (s_i + 1) as f32 / n as f32;
        let p0 = eval_quad_bezier(a, ctrl, b, t0);
        let p1 = eval_quad_bezier(a, ctrl, b, t1);
        let r = r_start + (r_end - r_start) * ((t0 + t1) * 0.5);
        push_capsule_inst(dst, p0, p1, r, color, mat_params);
    }
}

#[inline]
fn highlight_if_selected(
    kind: OrganelleKind,
    selected: Option<OrganelleKind>,
    mut col: [f32; 4],
    mut mat: [f32; 4],
) -> ([f32; 4], [f32; 4]) {
    if selected == Some(kind) {
        col[0] = (col[0] * 0.74 + 0.26).clamp(0.0, 1.0);
        col[1] = (col[1] * 0.74 + 0.26).clamp(0.0, 1.0);
        col[2] = (col[2] * 0.74 + 0.26).clamp(0.0, 1.0);
        mat[2] = (mat[2] + 0.55).min(1.25);
    }
    (col, mat)
}

#[allow(clippy::too_many_arguments)]
fn push_ser_branch_network(
    out: &mut Scene3DFrame,
    segments: &[(Vec3, Vec3)],
    junctions: &[Vec3],
    radius: f32,
    scale_f: f32,
    color: [f32; 4],
    morph: &crate::cell_cycle::CycleMorphology,
    turgor_pressure_mpa: f32,
    amoeba_lobes: Option<&[(f32, f32, f32, f32); 6]>,
    amoeba_lut: Option<&AmoebaRadiusLut>,
) -> Option<Vec3> {
    let mat = [4.0, 0.35, 0.35, 0.0];
    let eff_r = radius * scale_f;
    let wall_pad = (eff_r + 0.24).max(0.26);
    let nuclei = active_nuclei_spheres(morph, BASELINE_NUCLEUS_RADIUS_UM);
    let vacuoles = if matches!(
        morph.cell_type,
        CellType::PlantParenchyma | CellType::PlantGuardCell
    ) {
        active_plant_vacuoles(morph)
    } else {
        Vec::new()
    };

    let route_pt = |mut p: Vec3| -> Vec3 {
        if morph.cell_type == CellType::ProtistAmoebaProteus {
            p.y *= 0.35;
            if morph.furrow_pinch > 0.25 && p.x.abs() < 1.2 {
                p.x = if p.x < 0.0 { -1.25 } else { 1.25 };
            }
        }
        p = clamp_point_inside_cell_fast(p, morph, amoeba_lobes, amoeba_lut, wall_pad);
        for _ in 0..2 {
            for &(nuc_c, nuc_r) in &nuclei {
                let min_r = nuc_r + eff_r + 0.24;
                let d_vec = p - nuc_c;
                let dist = d_vec.length();
                if dist < min_r {
                    let dir = if dist > 1e-4 {
                        d_vec / dist
                    } else {
                        Vec3::new(0.0, -0.707, -0.707)
                    };
                    p = nuc_c + dir * min_r;
                }
            }
            for &(vac_c, vac_r) in &vacuoles {
                let (v_sdf, v_n) =
                    crate::organelles::vacuole_sdf_and_normal(p, vac_c, vac_r, morph);
                let v_pad = eff_r + 0.22;
                if v_sdf < v_pad {
                    p += v_n * (v_pad - v_sdf);
                }
            }
            if morph.cell_type == CellType::CnidarianCnidocyte {
                let (c_sdf, c_n) =
                    crate::organelles::cnidocyte_nematocyst_sdf_and_normal(p, morph);
                let c_pad = eff_r + 0.22;
                if c_sdf < c_pad {
                    p += c_n * (c_pad - c_sdf);
                }
            }
            if morph.cell_type == CellType::ReptileOvum {
                let yolk_c = Vec3::new(0.0, -0.7, 0.0);
                let yolk_r = 8.4 + 0.65 * turgor_pressure_mpa;
                let min_d = yolk_r + eff_r + 0.24;
                let delta = p - yolk_c;
                let dist = delta.length();
                if dist < min_d {
                    let dir = if dist > 1e-4 { delta / dist } else { Vec3::Y };
                    p = yolk_c + dir * min_d;
                }
                let disc_c = Vec3::new(0.0, 8.58, 0.0);
                let disc_r = Vec3::new(4.15, 0.94, 3.95);
                let q = (p - disc_c) / disc_r;
                let q_len = q.length();
                if q_len > 1.0 {
                    p = disc_c + (q / q_len) * disc_r;
                }
            }
            p = clamp_point_inside_cell_fast(p, morph, amoeba_lobes, amoeba_lut, wall_pad);
        }
        p
    };

    let adj_pt = |pt: Vec3| -> Vec3 { route_pt(pt * scale_f) };
    const SUBSEGS: usize = 5;
    for (seg_idx, &(p0, p1)) in segments.iter().enumerate() {
        let a = adj_pt(p0);
        let b = adj_pt(p1);
        let mid_vec = b - a;
        let ortho = mid_vec.cross(Vec3::Y).normalize_or(Vec3::Z);
        let sign = if seg_idx % 2 == 0 { 1.0 } else { -1.0 };
        let ctrl = route_pt((a + b) * 0.5 + ortho * (mid_vec.length() * 0.16 * sign));
        let mut prev = a;
        for s_i in 1..=SUBSEGS {
            let t = s_i as f32 / SUBSEGS as f32;
            let raw = if s_i == SUBSEGS {
                b
            } else {
                eval_quad_bezier(a, ctrl, b, t)
            };
            let next = if s_i == SUBSEGS { b } else { route_pt(raw) };
            push_capsule_inst(&mut out.opaque_capsules, prev, next, eff_r, color, mat);
            prev = next;
        }
    }
    let mut first_junction = None;
    for &j in junctions {
        let jp = adj_pt(j);
        if first_junction.is_none() {
            first_junction = Some(jp);
        }
        push_sphere_inst(
            &mut out.opaque_spheres,
            jp,
            Vec3::new(1.55, 1.25, 1.45) * eff_r,
            Quat::IDENTITY,
            color,
            mat,
        );
    }
    first_junction
}

pub fn build_wgpu_instances(world: &IntracellularWorld) -> Vec<GpuInstanceRaw> {
    let mut frame = Scene3DFrame::default();
    assemble_scene_3d(world, None, &mut frame);
    let mut all = Vec::with_capacity(frame.total_gpu_instances());
    all.extend_from_slice(&frame.opaque_spheres);
    all.extend_from_slice(&frame.opaque_capsules);
    all.extend_from_slice(&frame.opaque_mitos);
    all.extend_from_slice(&frame.opaque_chloros);
    all.extend_from_slice(&frame.opaque_tori);
    all.extend_from_slice(&frame.opaque_crystals);
    all.extend_from_slice(&frame.translucent_spheres);
    all.extend_from_slice(&frame.translucent_capsules);
    all
}

pub fn assemble_scene_3d(
    world: &IntracellularWorld,
    selected_kind: Option<OrganelleKind>,
    out: &mut Scene3DFrame,
) {
    out.clear();
    let m = &world.morphology;
    let vis = &world.visibility;
    let ct = m.cell_type;
    let real_scale = ct.model_unit_to_real_um();
    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    let amoeba_lobes_opt = if ct == CellType::ProtistAmoebaProteus && !m.abscission_complete {
        Some(amoeba_dynamic_lobes(m))
    } else {
        None
    };
    let amoeba_lobes = amoeba_lobes_opt.as_ref();
    let owned_lut =
        if ct == CellType::ProtistAmoebaProteus && !m.abscission_complete && world.amoeba_lut().is_none()
        {
            amoeba_lobes.map(|l| AmoebaRadiusLut::build(m, l))
        } else {
            None
        };
    let amoeba_lut = world.amoeba_lut().or(owned_lut.as_ref());

    // 1. Cutaway Nuclear Envelope(s), 3D Nuclear Pore Complexes (NPCs), & Granular Nucleolus(i)
    let nuclei = active_nuclei_spheres(m, BASELINE_NUCLEUS_RADIUS_UM);
    if ct == CellType::FungalBuddingYeast
        && m.yeast_closed_dumbbell > 0.25
        && nuclei.len() == 2
        && vis.is_visible(OrganelleKind::NucleusEnvelope)
    {
        let mut ncol = OrganelleKind::NucleusEnvelope.rgba_f32();
        ncol[3] = 0.45;
        let (ncol, nmat) = highlight_if_selected(
            OrganelleKind::NucleusEnvelope,
            selected_kind,
            ncol,
            [2.0, 0.42, 0.70, 3.0],
        );
        push_capsule_inst(
            &mut out.translucent_capsules,
            nuclei[0].0,
            nuclei[1].0,
            0.90,
            ncol,
            nmat,
        );
    }

    if ct == CellType::ImmuneLeukocyte
        && m.immune_subtype == ImmuneCellSubtype::Neutrophil
        && nuclei.len() == 4
        && vis.is_visible(OrganelleKind::NucleusEnvelope)
    {
        let mut ncol = OrganelleKind::NucleusEnvelope.rgba_f32();
        ncol[3] = (0.44 * m.nuclear_envelope_integrity).clamp(0.14, 0.56);
        let (ncol, nmat) = highlight_if_selected(
            OrganelleKind::NucleusEnvelope,
            selected_kind,
            ncol,
            [2.0, 0.42, 0.70, 3.0],
        );
        let chrom_col = OrganelleKind::ChromatinChromosomes.rgba_f32();
        for seg in 0..3 {
            let a = nuclei[seg].0;
            let b = nuclei[seg + 1].0;
            let bend = Vec3::new(0.0, if seg % 2 == 0 { 0.42 } else { -0.42 }, -0.28);
            let ctrl = a.lerp(b, 0.5) + bend;
            push_curved_branch(
                &mut out.translucent_capsules,
                a,
                ctrl,
                b,
                0.18,
                0.15,
                4,
                ncol,
                nmat,
            );
            push_curved_branch(
                &mut out.opaque_capsules,
                a,
                ctrl,
                b,
                0.072,
                0.062,
                4,
                chrom_col,
                [5.0, 0.30, 0.40, 0.0],
            );
        }
    }

    for (n_idx, &(nuc_c, nuc_r)) in nuclei.iter().enumerate() {
        if vis.is_visible(OrganelleKind::NucleusEnvelope) {
            let mut ncol = OrganelleKind::NucleusEnvelope.rgba_f32();
            ncol[3] = (0.44 * m.nuclear_envelope_integrity).clamp(0.14, 0.56);
            let scale = if ct == CellType::ProtistAmoebaProteus {
                let r_xz = (nuc_c.x * nuc_c.x + nuc_c.z * nuc_c.z).sqrt();
                let phi = nuc_c.z.atan2(nuc_c.x);
                let r_max = amoeba_lut
                    .map_or_else(|| amoeba_horizontal_radius(phi, m), |lut| lut.sample(phi))
                    .max(2.0);
                let u = (r_xz / r_max).clamp(0.0, 0.92);
                let (h_top, h_bot) = amoeba_vertical_half_heights(u, m);
                let prof = (1.0 - u.powf(2.6)).max(0.05).sqrt();
                let y_avail = (0.5 * (h_top + h_bot) * prof).max(0.45);
                let flat_factor =
                    0.50 * (1.0 - m.amoeba_division_sphere) + 0.95 * m.amoeba_division_sphere;
                let horiz_r = (nuc_r * (1.15 - 0.15 * m.amoeba_division_sphere))
                    .min((r_max - r_xz - 0.35).max(0.65));
                let vert_r = (nuc_r * flat_factor).min(y_avail * 0.78);
                Vec3::new(horiz_r, vert_r, horiz_r)
            } else if ct == CellType::CiliateParamecium {
                let sx = nuc_r * (1.28 + 0.55 * m.paramecium_mac_elongation);
                let capped_x = if m.twin_daughter_nuclei { sx.min(2.6) } else { sx };
                Vec3::new(capped_x, nuc_r * 0.78, nuc_r * 0.85)
            } else if ct == CellType::SkeletalMyocyte {
                Vec3::new(nuc_r * 1.35, nuc_r * 0.65, nuc_r * 0.90)
            } else {
                Vec3::splat(nuc_r)
            };
            let (ncol, nmat) = highlight_if_selected(
                OrganelleKind::NucleusEnvelope,
                selected_kind,
                ncol,
                [2.0, 0.42, 0.74, 3.0],
            );
            push_sphere_inst(
                &mut out.translucent_spheres,
                nuc_c,
                scale,
                Quat::IDENTITY,
                ncol,
                nmat,
            );

            // Flush 3D Octagonal Nuclear Pore Complex torus rings + FG-nucleoporin transporter cores (cutaway-aware via mat_params[0]=2.0)
            if m.nuclear_envelope_integrity > 0.35 {
                let npc_count = if n_idx == 0 { 22usize } else { 10usize };
                let npc_col = [0.56, 0.68, 0.88, 1.0];
                let fg_col = [0.42, 0.86, 0.94, 1.0];
                let npc_r = (nuc_r * 0.055).clamp(0.08, 0.14);
                for k in 0..npc_count {
                    let y_u = 1.0 - 2.0 * ((k as f32 + 0.5) / npc_count as f32);
                    let r_ring = (1.0 - y_u * y_u).max(0.0).sqrt();
                    let th = k as f32 * golden;
                    let dir = Vec3::new(r_ring * th.cos(), y_u, r_ring * th.sin());
                    let pos = nuc_c + dir * scale;
                    let surf_n = Vec3::new(
                        dir.x / scale.x.max(0.2),
                        dir.y / scale.y.max(0.2),
                        dir.z / scale.z.max(0.2),
                    )
                    .normalize_or_zero();
                    push_torus_inst(
                        &mut out.opaque_tori,
                        pos,
                        surf_n,
                        npc_r,
                        0.05,
                        npc_col,
                        [2.0, 0.25, 0.35, 0.0],
                    );
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        pos,
                        Vec3::splat(npc_r * 0.42),
                        Quat::IDENTITY,
                        fg_col,
                        [2.0, 0.25, 0.55, 0.0],
                    );
                }
            }

            out.pickables.push(PickableBody {
                kind: OrganelleKind::NucleusEnvelope,
                center: nuc_c,
                radius_um: nuc_r,
                speed_um_s: 0.0,
                extra_note: format!(
                    "NE Integrity {:.0}% | {} | {:.1}C DNA",
                    m.nuclear_envelope_integrity * 100.0,
                    ct.ploidy_label(),
                    m.dna_c_value
                ),
            });
        }
        let is_neutrophil =
            ct == CellType::ImmuneLeukocyte && m.immune_subtype == ImmuneCellSubtype::Neutrophil;
        if vis.is_visible(OrganelleKind::Nucleolus)
            && m.nucleolus_integrity > 0.12
            && (!is_neutrophil || n_idx == 0)
        {
            let mut ucol = OrganelleKind::Nucleolus.rgba_f32();
            ucol[3] = (0.94 * m.nucleolus_integrity).clamp(0.25, 0.98);
            let deep_ucol = [
                (ucol[0] * 0.74).clamp(0.0, 1.0),
                (ucol[1] * 0.68).clamp(0.0, 1.0),
                (ucol[2] * 0.86).clamp(0.0, 1.0),
                ucol[3],
            ];
            let offset = if ct == CellType::FungalBuddingYeast {
                Vec3::new(-nuc_r * 0.40, nuc_r * 0.20, 0.0)
            } else {
                Vec3::new(-0.26, -0.22, -0.22)
            };
            let u_pos = nuc_c + offset;
            let nuc_scale = if is_neutrophil { 0.65 } else { 1.0 };
            let u_r = nuc_r * 0.21 * m.nucleolus_integrity * nuc_scale;
            let (deep_ucol, u_mat) = highlight_if_selected(
                OrganelleKind::Nucleolus,
                selected_kind,
                deep_ucol,
                [5.0, 0.30, 0.20, 7.0],
            );
            push_sphere_inst(
                &mut out.opaque_spheres,
                u_pos,
                Vec3::splat(u_r),
                Quat::IDENTITY,
                deep_ucol,
                u_mat,
            );
            // Granular Component (GC) & Dense Fibrillar Center (DFC) micro-lobules
            for (l_i, dir) in [
                Vec3::new(0.85, 0.35, 0.25),
                Vec3::new(-0.75, 0.45, -0.35),
                Vec3::new(0.25, -0.80, 0.40),
                Vec3::new(-0.35, -0.30, -0.85),
            ]
            .iter()
            .enumerate()
            {
                let lobe_off = dir.normalize_or_zero() * (u_r * 0.68);
                let l_col = if l_i % 2 == 0 { ucol } else { deep_ucol };
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    u_pos + lobe_off,
                    Vec3::splat(nuc_r * 0.12 * m.nucleolus_integrity),
                    Quat::IDENTITY,
                    l_col,
                    [5.0, 0.32, 0.20, 7.0],
                );
            }
            // Fibrillar Center (FC) rDNA transcription foci completing tripartite FC/DFC/GC architecture
            for fc_dir in [Vec3::new(0.45, 0.72, 0.52), Vec3::new(-0.55, -0.45, 0.68)] {
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    u_pos + fc_dir.normalize_or_zero() * (u_r * 0.78),
                    Vec3::splat(nuc_r * 0.062 * m.nucleolus_integrity),
                    Quat::IDENTITY,
                    [0.92, 0.84, 0.98, 1.0],
                    [5.0, 0.24, 0.45, 7.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::Nucleolus,
                center: u_pos,
                radius_um: (u_r * 1.35).max(0.32),
                speed_um_s: 0.0,
                extra_note: format!(
                    "Tripartite FC/DFC/GC Nucleolus | Integrity {:.0}%",
                    m.nucleolus_integrity * 100.0
                ),
            });
        }
    }
    if ct == CellType::ImmuneLeukocyte
        && m.immune_subtype == ImmuneCellSubtype::PlasmaCell
        && vis.is_visible(OrganelleKind::ChromatinChromosomes)
        && m.nuclear_envelope_integrity > 0.30
    {
        if let Some(&(nc, nr)) = nuclei.first() {
            let cf_col = [0.46, 0.28, 0.62, 1.0];
            for k in 0..8 {
                let a = k as f32 * std::f32::consts::TAU / 8.0;
                let dir = Vec3::new(0.25 * a.sin(), a.cos(), 0.85 * a.sin()).normalize_or_zero();
                let p_rim = nc + dir * (nr * 0.74);
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    p_rim,
                    Vec3::new(nr * 0.14, nr * 0.10, nr * 0.14),
                    Quat::IDENTITY,
                    cf_col,
                    [2.0, 0.30, 0.22, 6.0],
                );
            }
        }
    }

    if let Some(&(nc, _)) = nuclei.first() {
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::NucleusEnvelope,
            world_pos: nc + Vec3::Y * 1.4,
            label: if ct == CellType::CiliateParamecium {
                "Macronucleus (~800n)"
            } else if ct == CellType::ApicomplexanTachyzoite {
                "Nucleus (1C) + Centrocone"
            } else if ct == CellType::AnimalMeiosis && nuclei.len() == 4 {
                "4 Haploid Nuclei (1n, 1C)"
            } else if ct == CellType::AnimalMeiosis {
                "Germline Nucleus"
            } else if ct == CellType::ImmuneLeukocyte {
                match m.immune_subtype {
                    ImmuneCellSubtype::Neutrophil => "Multilobed PMN Nucleus",
                    ImmuneCellSubtype::PlasmaCell => "Clock-Face Nucleus (Eccentric)",
                    ImmuneCellSubtype::MonocyteProgenitor | ImmuneCellSubtype::GranulocyteProgenitor => {
                        "Reniform Lobed Nucleus"
                    }
                    _ => "Leukocyte Nucleus",
                }
            } else {
                "Nucleus"
            },
        });
    }

    // 2. Fibrous Chromatin Territories & Submetacentric Sister Chromatids + Cohesin + SAC Kinetochores
    if vis.is_visible(OrganelleKind::ChromatinChromosomes) {
        let (chr_col, chr_mat) = highlight_if_selected(
            OrganelleKind::ChromatinChromosomes,
            selected_kind,
            OrganelleKind::ChromatinChromosomes.rgba_f32(),
            [5.0, 0.28, 0.24, 6.0],
        );
        let kin_col = [0.92, 0.76, 0.36, 1.0];
        let sac_kin_col = [0.98, 0.42, 0.34, 1.0];
        let tel_col = [0.94, 0.85, 0.56, 1.0];
        let coh_col = [0.95, 0.45, 0.56, 1.0];
        let mol_state = world.cycle.evaluate_molecular_state();
        let sac_unattached =
            world.cycle.nocodazole_active && world.cycle.enforce_sac_checkpoint;
        let step_pick = (world.chromosomes.len() / 6).max(1);
        for (idx, chr) in world.chromosomes.iter().enumerate() {
            let cond = chr.condensation;
            if cond < 0.35 {
                // Continuous curved euchromatin loops + peripheral heterochromatin plaques along inner lamina
                let fiber_len = if ct == CellType::ApicomplexanTachyzoite { 0.26 } else { 0.44 };
                let fiber_r = if ct == CellType::ApicomplexanTachyzoite { 0.022 } else { 0.032 };
                let push_euchromatin_loop = |out_caps: &mut Vec<GpuInstanceRaw>, c0: Vec3, phase_seed: f32| {
                    let a = phase_seed * 1.15;
                    let b = phase_seed * 0.73;
                    let dir1 = Vec3::new(a.cos(), b.sin(), a.sin()).normalize_or_zero();
                    let dir2 = Vec3::new(-b.sin(), a.cos(), b.cos()).normalize_or_zero();
                    let p_start = c0 - dir1 * (fiber_len * 0.65);
                    let p_ctrl = c0 + dir2 * (fiber_len * 0.90);
                    let p_end = c0 + dir1 * (fiber_len * 0.65) - dir2 * (fiber_len * 0.25);
                    push_curved_branch(
                        out_caps,
                        p_start,
                        p_ctrl,
                        p_end,
                        fiber_r,
                        fiber_r * 0.9,
                        6,
                        chr_col,
                        [5.0, 0.32, 0.20, 6.0],
                    );
                };
                push_euchromatin_loop(&mut out.opaque_capsules, chr.left_chromatid_pos_um, idx as f32);
                if (m.twin_daughter_nuclei && nuclei.len() >= 2)
                    || (ct == CellType::AnimalMeiosis && m.meiosis_tetrad_split >= 0.35 && nuclei.len() == 4)
                {
                    push_euchromatin_loop(
                        &mut out.opaque_capsules,
                        chr.right_chromatid_pos_um,
                        idx as f32 + 1.9,
                    );
                }
                if idx < 14 {
                    for (n_i, &(nuc_c, nuc_r)) in nuclei.iter().enumerate() {
                        let y_u = 1.0 - 2.0 * (idx as f32 + 0.5) / 14.0;
                        let r_ring = (1.0 - y_u * y_u).max(0.0).sqrt();
                        let th = idx as f32 * golden + 0.35 + n_i as f32 * 0.85;
                        let d_plaque = Vec3::new(r_ring * th.cos(), y_u, r_ring * th.sin())
                            .normalize_or_zero();
                        if d_plaque.y < -0.15 || d_plaque.z < -0.08 {
                            let p_pos = nuc_c + d_plaque * (nuc_r * 0.90);
                            let p_rot = Quat::from_rotation_arc(Vec3::Y, d_plaque);
                            let hetero_col = [0.42, 0.28, 0.56, 1.0];
                            push_sphere_inst(
                                &mut out.opaque_spheres,
                                p_pos,
                                Vec3::new(nuc_r * 0.085, nuc_r * 0.022, nuc_r * 0.085),
                                p_rot,
                                hetero_col,
                                [2.0, 0.32, 0.18, 7.0],
                            );
                        }
                    }
                }
                if idx % step_pick == 0 {
                    out.pickables.push(PickableBody {
                        kind: OrganelleKind::ChromatinChromosomes,
                        center: chr.left_chromatid_pos_um,
                        radius_um: 0.55,
                        speed_um_s: 0.0,
                        extra_note: format!(
                            "Interphase Euchromatin Fiber | {:.1}C DNA | Compaction {:.0}%",
                            m.dna_c_value,
                            cond * 100.0
                        ),
                    });
                }
            } else if ct == CellType::AnimalMeiosis {
                let arm_h = 0.28 + 0.24 * cond;
                let p_h = arm_h * 0.72;
                let q_h = arm_h * 1.08;
                let arm_r = 0.068;
                let curl_z = 0.10 * arm_h * ((idx as f32 * 1.7).sin());
                let mat_col = [0.80, 0.42, 0.68, 1.0];
                let pat_col = [0.34, 0.60, 0.86, 1.0];
                let swap_assort = idx % 2 == 1;
                let (c_left, c_right) = if swap_assort { (pat_col, mat_col) } else { (mat_col, pat_col) };
                let has_xo = m.meiosis_crossover_rate > 0.12 && (chr.replicated || m.meiosis_tetrad_split >= 0.35);

                if m.meiosis_tetrad_split >= 0.35 {
                    let lc = chr.left_chromatid_pos_um;
                    let rc = chr.right_chromatid_pos_um;
                    push_capsule_inst(&mut out.opaque_capsules, lc + Vec3::new(-0.12, -q_h, -curl_z), lc, arm_r, if has_xo { c_right } else { c_left }, chr_mat);
                    push_capsule_inst(&mut out.opaque_capsules, lc, lc + Vec3::new(-0.10, p_h, curl_z), arm_r, c_left, chr_mat);
                    push_capsule_inst(&mut out.opaque_capsules, rc + Vec3::new(0.12, -q_h, curl_z), rc, arm_r, if has_xo { c_left } else { c_right }, chr_mat);
                    push_capsule_inst(&mut out.opaque_capsules, rc, rc + Vec3::new(0.10, p_h, -curl_z), arm_r, c_right, chr_mat);
                    push_sphere_inst(&mut out.opaque_spheres, lc, Vec3::splat(arm_r * 1.15), Quat::IDENTITY, kin_col, [5.0, 0.22, 0.48, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, rc, Vec3::splat(arm_r * 1.15), Quat::IDENTITY, kin_col, [5.0, 0.22, 0.48, 0.0]);
                } else {
                    for (side_col, other_col, cen_base, tilt_s) in [
                        (c_left, c_right, chr.left_chromatid_pos_um, -0.32_f32),
                        (c_right, c_left, chr.right_chromatid_pos_um, 0.32_f32),
                    ] {
                        for (sis_idx, sis_z) in [-0.11_f32, 0.11_f32].iter().enumerate() {
                            let sc = cen_base + Vec3::new(0.0, 0.0, *sis_z);
                            let top = sc + Vec3::new(tilt_s * p_h, p_h, curl_z);
                            let mid_q = sc + Vec3::new(tilt_s * q_h * 0.52, -q_h * 0.52, -curl_z * 0.5);
                            let bot = sc + Vec3::new(tilt_s * q_h, -q_h, -curl_z);
                            let q_tip_col = if has_xo && sis_idx == 1 { other_col } else { side_col };
                            push_capsule_inst(&mut out.opaque_capsules, bot, mid_q, arm_r, q_tip_col, chr_mat);
                            push_capsule_inst(&mut out.opaque_capsules, mid_q, sc, arm_r, side_col, chr_mat);
                            push_capsule_inst(&mut out.opaque_capsules, sc, top, arm_r, side_col, chr_mat);
                            push_sphere_inst(&mut out.opaque_spheres, top, Vec3::splat(arm_r * 1.02), Quat::IDENTITY, tel_col, [5.0, 0.24, 0.42, 0.0]);
                            push_sphere_inst(&mut out.opaque_spheres, bot, Vec3::splat(arm_r * 1.02), Quat::IDENTITY, tel_col, [5.0, 0.24, 0.42, 0.0]);
                        }
                        if mol_state.cohesin_integrity > 0.12 || !m.twin_daughter_nuclei {
                            push_torus_inst(
                                &mut out.opaque_tori,
                                cen_base,
                                Vec3::Z,
                                arm_r * 1.75,
                                0.15,
                                coh_col,
                                [5.0, 0.25, 0.45, 0.0],
                            );
                        }
                        let k_col = if sac_unattached { sac_kin_col } else { kin_col };
                        push_sphere_inst(&mut out.opaque_spheres, cen_base, Vec3::splat(arm_r * 1.25), Quat::IDENTITY, k_col, [5.0, 0.22, 0.48, 0.0]);
                    }
                    if m.meiosis_synapsis > 0.15 {
                        let sc_col = [0.95, 0.80, 0.34, 1.0];
                        for y_off in [-p_h * 0.55, 0.0, q_h * 0.55] {
                            push_capsule_inst(
                                &mut out.opaque_capsules,
                                chr.left_chromatid_pos_um + Vec3::Y * y_off,
                                chr.right_chromatid_pos_um + Vec3::Y * y_off,
                                0.030,
                                sc_col,
                                [5.0, 0.25, 0.50, 0.0],
                            );
                        }
                        if m.meiosis_crossover_rate > 0.12 {
                            let xo_pos = chr.left_chromatid_pos_um.lerp(chr.right_chromatid_pos_um, 0.5) - Vec3::Y * (q_h * 0.42);
                            push_torus_inst(&mut out.opaque_tori, xo_pos, Vec3::Z, 0.14, 0.07, sc_col, [5.0, 0.22, 0.60, 0.0]);
                        }
                    }
                }
                if idx % step_pick == 0 {
                    let m_note = if m.meiosis_synapsis > 0.15 {
                        format!("Homologous Bivalent Tetrad (SYCP1/3 Synapsis | Chiasmata {:.0}%)", m.meiosis_crossover_rate * 100.0)
                    } else if m.meiosis_tetrad_split >= 0.35 {
                        "Recombinant Haploid (1n, 1C) Chromatid".to_string()
                    } else if m.meiosis_ii_progress >= 0.05 {
                        "Meiosis II Secondary Dyad (Recombinant 2C)".to_string()
                    } else {
                        "Reductional Dyad Pair (Centromeric Rec8 SGO1-Protected)".to_string()
                    };
                    out.pickables.push(PickableBody {
                        kind: OrganelleKind::ChromatinChromosomes,
                        center: chr.left_chromatid_pos_um,
                        radius_um: 0.45,
                        speed_um_s: 0.0,
                        extra_note: format!("Bivalent #{} | Compaction {:.0}% | {}", chr.index + 1, cond * 100.0, m_note),
                    });
                }
            } else {
                let arm_h = (0.30 + 0.28 * cond)
                    * if ct == CellType::ApicomplexanTachyzoite { 0.52 } else { 1.0 };
                let p_h = arm_h * 0.76;
                let q_h = arm_h * 1.14;
                let arm_r = if ct == CellType::ApicomplexanTachyzoite { 0.052 } else { 0.078 };
                let tilt = if chr.separated { 0.28 } else { 0.42 };
                let curl_z = 0.14 * arm_h * ((idx as f32 * 1.7).sin());

                // Submetacentric p (short) and q (long) arms pinched cleanly at centromere
                let l_cen = chr.left_chromatid_pos_um;
                let l_top = l_cen + Vec3::new(-tilt * p_h, p_h, curl_z);
                let l_bot = l_cen + Vec3::new(-tilt * q_h, -q_h, -curl_z);
                push_capsule_inst(&mut out.opaque_capsules, l_bot, l_cen, arm_r, chr_col, chr_mat);
                push_capsule_inst(&mut out.opaque_capsules, l_cen, l_top, arm_r, chr_col, chr_mat);

                let r_cen = chr.right_chromatid_pos_um;
                let r_top = r_cen + Vec3::new(tilt * p_h, p_h, -curl_z);
                let r_bot = r_cen + Vec3::new(tilt * q_h, -q_h, curl_z);
                push_capsule_inst(&mut out.opaque_capsules, r_bot, r_cen, arm_r, chr_col, chr_mat);
                push_capsule_inst(&mut out.opaque_capsules, r_cen, r_top, arm_r, chr_col, chr_mat);

                // Telomere repeat caps (TTAGGG / yeast TG repeats)
                for tip in [l_top, l_bot, r_top, r_bot] {
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        tip,
                        Vec3::splat(arm_r * 1.05),
                        Quat::IDENTITY,
                        tel_col,
                        [5.0, 0.24, 0.42, 0.0],
                    );
                }

                // Centromeric cohesin ring before Separase cleavage in Anaphase
                if !chr.separated && mol_state.cohesin_integrity > 0.15 {
                    let mid_cen = l_cen.lerp(r_cen, 0.5);
                    push_torus_inst(
                        &mut out.opaque_tori,
                        mid_cen,
                        Vec3::Y,
                        (arm_r * 1.65).max(0.08),
                        0.16,
                        coh_col,
                        [5.0, 0.25, 0.45, 0.0],
                    );
                }

                // Outer kinetochore plates + glowing SAC Mad2/BubR1 corona halos when unattached
                let k_col = if sac_unattached && !chr.separated { sac_kin_col } else { kin_col };
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    l_cen,
                    Vec3::splat(arm_r * 1.18),
                    Quat::IDENTITY,
                    k_col,
                    [5.0, 0.22, 0.48, 0.0],
                );
                if chr.separated || sac_unattached {
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        r_cen,
                        Vec3::splat(arm_r * 1.18),
                        Quat::IDENTITY,
                        k_col,
                        [5.0, 0.22, 0.48, 0.0],
                    );
                }
                if sac_unattached && !chr.separated {
                    let corona_col = [0.98, 0.32, 0.38, 0.52];
                    for kc in [l_cen, r_cen] {
                        push_sphere_inst(
                            &mut out.translucent_spheres,
                            kc,
                            Vec3::splat(arm_r * 2.55),
                            Quat::IDENTITY,
                            corona_col,
                            [5.0, 0.45, 0.78, 0.0],
                        );
                    }
                }
                if idx % step_pick == 0 {
                    let status = if sac_unattached && !chr.separated {
                        "SAC Arrest (Unattached)"
                    } else if chr.separated {
                        "Segregating"
                    } else {
                        "Bi-oriented"
                    };
                    out.pickables.push(PickableBody {
                        kind: OrganelleKind::ChromatinChromosomes,
                        center: l_cen,
                        radius_um: 0.42,
                        speed_um_s: 0.0,
                        extra_note: format!(
                            "Chromatid #{} | Compaction {:.0}% | Cohesin {:.0}% | {status}",
                            chr.index + 1,
                            cond * 100.0,
                            mol_state.cohesin_integrity * 100.0
                        ),
                    });
                }
            }
        }
        if m.chromatin_condensation >= 0.45 {
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ChromatinChromosomes,
                world_pos: Vec3::new(0.0, 2.8, 0.0),
                label: if ct == CellType::AnimalMeiosis {
                    if m.meiosis_synapsis > 0.15 {
                        "Bivalent Tetrads (Chiasmata)"
                    } else if m.meiosis_tetrad_split >= 0.35 {
                        "Recombinant 1n Chromatids"
                    } else if m.meiosis_ii_progress >= 0.05 {
                        "Meiosis II Spindles"
                    } else {
                        "Homolog Dyads (Anaphase I)"
                    }
                } else {
                    "Condensed Chromatids"
                },
            });
        }
    }

    // 3. Docked 80S Membrane Ribosome Granules, Inter-Cisternal Bridges & Pickables for Sculpted Rough ER
    if !ct.lacks_endomembrane_organelles()
        && vis.is_visible(OrganelleKind::RoughEr)
        && (m.nuclear_envelope_integrity > 0.25 || ct == CellType::MammalianNeuron)
    {
        let anchor = nuclei
            .first()
            .map(|n| n.0)
            .unwrap_or_else(|| Vec3::new(-0.8, 0.0, 0.0));
        let nuc_r = nuclei.first().map(|n| n.1).unwrap_or(2.6);
        let ribo_col = OrganelleKind::RibosomePolysome.rgba_f32();
        let rer_col = OrganelleKind::RoughEr.rgba_f32();
        let er_specs = collect_rough_er_sheets(m, &nuclei, amoeba_lobes, amoeba_lut);
        let mut pick_pos = anchor + Vec3::new(-nuc_r - 0.6, 0.2, -nuc_r * 0.5);
        let mut pick_scale = 1.0_f32;
        let mut prev_nuc: Option<usize> = None;
        let mut prev_center: Option<Vec3> = None;
        for spec in &er_specs {
            if spec.nucleus_idx == 0 && spec.layer == 0 {
                pick_pos = spec.center;
                pick_scale = spec.er_scale;
            }
            if prev_nuc != Some(spec.nucleus_idx) {
                prev_center = None;
                prev_nuc = Some(spec.nucleus_idx);
            }
            if spec.layer == 0 && spec.bridge_allowed && m.nuclear_envelope_integrity > 0.25 {
                if let Some(&(nc, nr)) = nuclei.get(spec.nucleus_idx) {
                    let to_sheet = (spec.center - nc).normalize_or(spec.n_dir);
                    if spec.center.distance(nc) > nr + 0.25 {
                        let onm_pt = nc + to_sheet * (nr - 0.04);
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            onm_pt,
                            spec.center,
                            0.068 * spec.er_scale,
                            rer_col,
                            [4.0, 0.35, 0.24, 4.0],
                        );
                    }
                }
            }
            if let Some(prev_c) = prev_center {
                if spec.bridge_allowed {
                    for s_sign in [-1.0_f32, 1.0_f32] {
                        let bridge_off = spec.u_dir * (0.68 * spec.er_scale * s_sign);
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            prev_c + bridge_off,
                            spec.center + bridge_off,
                            0.072 * spec.er_scale,
                            rer_col,
                            [4.0, 0.35, 0.24, 4.0],
                        );
                    }
                }
            }
            prev_center = Some(spec.center);
            for &(face_sign, count) in &[(-1.0_f32, 12usize), (1.0_f32, 8usize)] {
                for r_i in 0..count {
                    let row = (r_i / 4) as f32 / ((count / 4).saturating_sub(1).max(1)) as f32;
                    let col_u = (r_i % 4) as f32 / 3.0;
                    let jit = ((r_i * 5 % 7) as f32 - 3.0) * 0.04;
                    let su_norm = (col_u * 2.0 - 1.0 + jit).clamp(-0.92, 0.92);
                    let sv_norm = (row * 2.0 - 1.0 - jit).clamp(-0.92, 0.92);
                    let su = su_norm * spec.gran_u;
                    let sv = sv_norm * spec.gran_v;
                    let arc_angle = su_norm * 1.08;
                    let v_curve = if spec.curve_depth < 0.0 {
                        spec.curve_depth * 0.28 * (sv_norm * sv_norm)
                    } else {
                        -spec.curve_depth * 0.34 * (sv_norm * sv_norm)
                    };
                    let curve_bend = spec.curve_depth * (1.0 - arc_angle.cos() * 0.90) + v_curve;
                    let gp = clamp_point_inside_cell_fast(
                        spec.center
                            + spec.u_dir * su
                            + spec.v_dir * sv
                            + spec.n_dir * (curve_bend + 0.082 * spec.er_scale * face_sign),
                        m,
                        amoeba_lobes,
                        amoeba_lut,
                        0.18,
                    );
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        gp,
                        Vec3::splat(0.056),
                        Quat::IDENTITY,
                        ribo_col,
                        [5.0, 0.25, 0.25, 0.0],
                    );
                }
            }
        }
        out.pickables.push(PickableBody {
            kind: OrganelleKind::RoughEr,
            center: pick_pos,
            radius_um: 1.0 * pick_scale,
            speed_um_s: 0.0,
            extra_note: if ct == CellType::MammalianNeuron {
                "Nissl Rough ER Cisternae (PAEZ-Excluded from Axon)".to_string()
            } else {
                "Sec61 Ribosome-Studded Concentric Cisternae | Lumen pH 7.2".to_string()
            },
        });
    }

    // 4. Anastomosing 3-Way-Junction Smooth ER Tubules (tubER / pmaER)
    // 4. Anatomically Correct 3-Way-Junction Tubular Smooth ER Network & Ca2+ Store Pickable
    if !ct.lacks_endomembrane_organelles() && vis.is_visible(OrganelleKind::SmoothEr) {
        let ser_col = OrganelleKind::SmoothEr.rgba_f32();
        let scale_f = if ct == CellType::ApicomplexanTachyzoite {
            0.55
        } else if ct == CellType::PlantParenchyma {
            m.protoplast_turgor_scale
        } else {
            1.0
        };
        let (ser_segs, ser_junctions): (Vec<(Vec3, Vec3)>, Vec<Vec3>) = match ct {
            CellType::MammalianNeuron => (
                vec![
                    (Vec3::new(-4.8, 0.25, -1.6), Vec3::new(-2.8, 0.55, -1.1)),
                    (Vec3::new(-4.6, -0.55, -1.2), Vec3::new(-2.8, 0.55, -1.1)),
                    (Vec3::new(-2.8, 0.55, -1.1), Vec3::new(-0.4, 0.22, -0.55)),
                    (Vec3::new(-0.4, 0.22, -0.55), Vec3::new(2.8, 0.14, -0.25)),
                    (Vec3::new(-0.4, 0.22, -0.55), Vec3::new(0.8, -0.35, -0.45)),
                    (Vec3::new(2.8, 0.14, -0.25), Vec3::new(6.8, 0.12, -0.15)),
                    (Vec3::new(6.8, 0.12, -0.15), Vec3::new(11.6, -0.04, 0.05)),
                ],
                vec![Vec3::new(-2.8, 0.55, -1.1), Vec3::new(-0.4, 0.22, -0.55)],
            ),
            CellType::ApicomplexanTachyzoite => (
                vec![
                    (Vec3::new(-2.0, 1.35, -0.8), Vec3::new(0.2, 1.55, -0.95)),
                    (Vec3::new(-1.2, 1.15, -0.2), Vec3::new(0.2, 1.55, -0.95)),
                    (Vec3::new(0.2, 1.55, -0.95), Vec3::new(2.4, 1.42, -0.75)),
                    (Vec3::new(2.4, 1.42, -0.75), Vec3::new(4.1, 1.10, -0.45)),
                    (Vec3::new(2.4, 1.42, -0.75), Vec3::new(2.8, 0.95, 0.10)),
                ],
                vec![Vec3::new(0.2, 1.55, -0.95), Vec3::new(2.4, 1.42, -0.75)],
            ),
            CellType::PlantParenchyma => (
                vec![
                    (Vec3::new(-8.6, -2.4, -2.6), Vec3::new(-8.4, 0.8, -3.2)),
                    (Vec3::new(-8.4, 0.8, -3.2), Vec3::new(-7.6, 4.8, -3.0)),
                    (Vec3::new(-7.6, 4.8, -3.0), Vec3::new(-4.8, 7.1, -2.6)),
                    (Vec3::new(-4.8, 7.1, -2.6), Vec3::new(-0.2, 7.3, -2.4)),
                    (Vec3::new(-0.2, 7.3, -2.4), Vec3::new(4.2, 7.1, -2.6)),
                    (Vec3::new(-8.6, -2.4, -2.6), Vec3::new(-5.2, -6.9, -2.4)),
                    (Vec3::new(-5.2, -6.9, -2.4), Vec3::new(0.2, -7.2, -2.4)),
                    (Vec3::new(0.2, -7.2, -2.4), Vec3::new(4.2, -6.9, -2.4)),
                ],
                vec![
                    Vec3::new(-8.4, 0.8, -3.2),
                    Vec3::new(-8.6, -2.4, -2.6),
                    Vec3::new(-4.8, 7.1, -2.6),
                ],
            ),
            CellType::FungalBuddingYeast => (
                vec![
                    (Vec3::new(-6.8, -1.5, -1.5), Vec3::new(-4.6, -3.1, -1.4)),
                    (Vec3::new(-4.6, -3.1, -1.4), Vec3::new(-1.4, -3.4, -1.3)),
                    (Vec3::new(-4.6, -3.1, -1.4), Vec3::new(-2.2, -1.4, -1.9)),
                    (Vec3::new(-1.4, -3.4, -1.3), Vec3::new(0.8, -2.1, -1.1)),
                    (Vec3::new(-6.8, -1.5, -1.5), Vec3::new(-6.2, 1.8, -1.5)),
                    (Vec3::new(-6.2, 1.8, -1.5), Vec3::new(-2.8, 3.0, -1.2)),
                    (Vec3::new(-2.8, 3.0, -1.2), Vec3::new(-0.4, 2.2, -1.0)),
                ],
                vec![Vec3::new(-4.6, -3.1, -1.4), Vec3::new(-6.8, -1.5, -1.5)],
            ),
            CellType::ProtistAmoebaProteus => (
                vec![
                    (Vec3::new(-3.2, 0.14, -1.6), Vec3::new(-0.8, 0.22, -2.0)),
                    (Vec3::new(-0.8, 0.22, -2.0), Vec3::new(2.2, 0.10, -1.4)),
                    (Vec3::new(-0.8, 0.22, -2.0), Vec3::new(-0.2, -0.10, -0.2)),
                    (Vec3::new(-0.2, -0.10, -0.2), Vec3::new(-2.6, -0.20, 1.4)),
                    (Vec3::new(-0.2, -0.10, -0.2), Vec3::new(2.0, -0.12, 1.8)),
                    (Vec3::new(2.2, 0.10, -1.4), Vec3::new(3.4, 0.04, 0.2)),
                ],
                vec![Vec3::new(-0.8, 0.22, -2.0), Vec3::new(-0.2, -0.10, -0.2)],
            ),
            CellType::CiliateParamecium => (
                vec![
                    (Vec3::new(-4.8, -1.5, -1.2), Vec3::new(-1.2, -1.9, -1.4)),
                    (Vec3::new(-1.2, -1.9, -1.4), Vec3::new(2.6, -1.6, -1.2)),
                    (Vec3::new(-1.2, -1.9, -1.4), Vec3::new(-0.8, 0.2, -1.7)),
                    (Vec3::new(-4.2, 1.8, -1.1), Vec3::new(-0.8, 0.2, -1.7)),
                    (Vec3::new(-0.8, 0.2, -1.7), Vec3::new(2.4, 1.7, -1.3)),
                    (Vec3::new(2.6, -1.6, -1.2), Vec3::new(5.2, -1.1, -0.9)),
                    (Vec3::new(2.4, 1.7, -1.3), Vec3::new(5.0, 1.2, -1.0)),
                ],
                vec![Vec3::new(-1.2, -1.9, -1.4), Vec3::new(-0.8, 0.2, -1.7)],
            ),
            CellType::ReptileOvum => (
                vec![
                    // Telolecithal blastodisc Smooth ER restricted strictly to the apical animal-pole ooplasm above the yolk
                    (Vec3::new(-3.4, 8.50, 0.35), Vec3::new(-2.35, 8.70, -0.75)),
                    (Vec3::new(-2.35, 8.70, -0.75), Vec3::new(-1.15, 8.90, -1.95)),
                    (Vec3::new(-2.35, 8.70, -0.75), Vec3::new(-2.15, 8.75, 1.35)),
                    (Vec3::new(-1.15, 8.90, -1.95), Vec3::new(0.85, 8.85, -2.05)),
                    (Vec3::new(0.85, 8.85, -2.05), Vec3::new(2.15, 8.60, -1.55)),
                    (Vec3::new(-1.15, 8.90, -1.95), Vec3::new(0.20, 9.05, -2.55)),
                ],
                vec![
                    Vec3::new(-2.35, 8.70, -0.75),
                    Vec3::new(-1.15, 8.90, -1.95),
                    Vec3::new(0.85, 8.85, -2.05),
                ],
            ),
            CellType::PlantGuardCell => (
                vec![
                    // Perinuclear Smooth ER arching cleanly above the central turgor vacuole (y > 1.5)
                    (Vec3::new(-3.8, 3.6, -1.6), Vec3::new(-2.4, 5.4, -1.5)),
                    (Vec3::new(-2.4, 5.4, -1.5), Vec3::new(0.2, 5.8, -1.4)),
                    (Vec3::new(0.2, 5.8, -1.4), Vec3::new(2.6, 4.8, -1.3)),
                    (Vec3::new(0.2, 5.8, -1.4), Vec3::new(1.2, 4.0, -2.4)),
                    (Vec3::new(2.6, 4.8, -1.3), Vec3::new(3.6, 2.8, -1.2)),
                    (Vec3::new(-3.8, 3.6, -1.6), Vec3::new(-4.1, 1.8, -1.2)),
                ],
                vec![
                    Vec3::new(-2.4, 5.4, -1.5),
                    Vec3::new(0.2, 5.8, -1.4),
                    Vec3::new(2.6, 4.8, -1.3),
                ],
            ),
            CellType::Photoreceptor => (
                vec![
                    // Inner-segment myoid Smooth ER tucked strictly inside the waisted rod soma (never touching lateral wall)
                    (Vec3::new(-2.1, -5.2, -1.5), Vec3::new(-0.9, -5.6, -1.6)),
                    (Vec3::new(-0.9, -5.6, -1.6), Vec3::new(1.1, -5.1, -1.5)),
                    (Vec3::new(1.1, -5.1, -1.5), Vec3::new(2.1, -3.5, -1.6)),
                    (Vec3::new(2.1, -3.5, -1.6), Vec3::new(1.9, -1.8, -1.5)),
                    (Vec3::new(1.9, -1.8, -1.5), Vec3::new(0.4, -1.4, -1.9)),
                    (Vec3::new(-0.9, -5.6, -1.6), Vec3::new(0.3, -4.4, -2.1)),
                    (Vec3::new(0.3, -4.4, -2.1), Vec3::new(1.5, -2.8, -2.0)),
                ],
                vec![
                    Vec3::new(-0.9, -5.6, -1.6),
                    Vec3::new(1.1, -5.1, -1.5),
                    Vec3::new(2.1, -3.5, -1.6),
                    Vec3::new(0.3, -4.4, -2.1),
                ],
            ),
            CellType::IntestinalEnterocyte => (
                vec![
                    // Supranuclear chylomicron-re-esterifying Smooth ER strictly inside columnar enterocyte bounds
                    (Vec3::new(-2.9, -1.1, -1.7), Vec3::new(-1.3, -1.7, -1.8)),
                    (Vec3::new(-1.3, -1.7, -1.8), Vec3::new(1.2, -1.5, -1.7)),
                    (Vec3::new(1.2, -1.5, -1.7), Vec3::new(2.8, -0.3, -1.6)),
                    (Vec3::new(2.8, -0.3, -1.6), Vec3::new(2.6, 1.8, -1.5)),
                    (Vec3::new(2.6, 1.8, -1.5), Vec3::new(0.8, 2.7, -1.8)),
                    (Vec3::new(-1.3, -1.7, -1.8), Vec3::new(-0.2, 0.2, -2.2)),
                    (Vec3::new(-0.2, 0.2, -2.2), Vec3::new(1.6, 1.3, -2.0)),
                ],
                vec![
                    Vec3::new(-1.3, -1.7, -1.8),
                    Vec3::new(1.2, -1.5, -1.7),
                    Vec3::new(2.8, -0.3, -1.6),
                    Vec3::new(-0.2, 0.2, -2.2),
                ],
            ),
            CellType::CnidarianCnidocyte => (
                vec![
                    // Basal perinuclear Smooth ER tucked strictly beneath the pressurized nematocyst capsule (y <= -2.9)
                    (Vec3::new(-3.0, -4.2, -1.6), Vec3::new(-1.4, -5.0, -1.8)),
                    (Vec3::new(-1.4, -5.0, -1.8), Vec3::new(0.8, -5.2, -1.7)),
                    (Vec3::new(0.8, -5.2, -1.7), Vec3::new(2.6, -4.4, -1.5)),
                    (Vec3::new(2.6, -4.4, -1.5), Vec3::new(3.0, -3.1, -1.4)),
                    (Vec3::new(-1.4, -5.0, -1.8), Vec3::new(0.0, -3.8, -2.2)),
                    (Vec3::new(0.0, -3.8, -2.2), Vec3::new(1.8, -3.3, -2.0)),
                ],
                vec![
                    Vec3::new(-1.4, -5.0, -1.8),
                    Vec3::new(0.8, -5.2, -1.7),
                    Vec3::new(2.6, -4.4, -1.5),
                ],
            ),
            CellType::AnimalSomatic
            | CellType::AnimalMeiosis
            | CellType::ImmuneLeukocyte
            | CellType::Osteocyte
            | CellType::SkeletalMyocyte
            | CellType::AlveolarPneumocyte
            | CellType::Cardiomyocyte
            | CellType::Hepatocyte
            | CellType::PancreaticBeta
            | CellType::InnerEarHairCell
            | CellType::Adipocyte
            | CellType::MarineDiatom
            | CellType::Dinoflagellate
            | CellType::Euglena
            | CellType::HumanOocyte => {
                if ct == CellType::AnimalMeiosis && m.meiosis_tetrad_split >= 0.15 {
                    let (lobes, _) = meiosis_tetrad_lobes(m);
                    let mut segs = Vec::with_capacity(lobes.len() * 4);
                    let mut juncs = Vec::with_capacity(lobes.len() * 2);
                    for lc in lobes {
                        let j0 = lc + Vec3::new(-0.85, -0.65, -1.15);
                        let j1 = lc + Vec3::new(0.75, -0.75, -1.05);
                        let j2 = lc + Vec3::new(0.18, 0.68, -1.15);
                        segs.extend_from_slice(&[
                            (j0, j1),
                            (j1, j2),
                            (j0, j2),
                            (j0, lc + Vec3::new(-1.1, 0.12, -0.85)),
                        ]);
                        juncs.extend_from_slice(&[j0, j1]);
                    }
                    (segs, juncs)
                } else if m.nuclear_envelope_integrity < 0.35 {
                    (
                        vec![
                            // Mitotic/meiotic peripheral cortical ER excluded from central spindle
                            (Vec3::new(-4.8, -4.6, -2.0), Vec3::new(-2.2, -5.5, -2.2)),
                            (Vec3::new(-2.2, -5.5, -2.2), Vec3::new(0.8, -5.7, -2.1)),
                            (Vec3::new(0.8, -5.7, -2.1), Vec3::new(3.6, -5.1, -1.8)),
                            (Vec3::new(-2.2, -5.5, -2.2), Vec3::new(-0.8, -4.7, -3.2)),
                            (Vec3::new(0.8, -5.7, -2.1), Vec3::new(2.4, -4.8, -3.0)),
                            (Vec3::new(-4.2, 4.9, -1.9), Vec3::new(-1.4, 5.6, -2.1)),
                            (Vec3::new(-1.4, 5.6, -2.1), Vec3::new(1.8, 5.5, -2.0)),
                            (Vec3::new(1.8, 5.5, -2.0), Vec3::new(4.2, 4.7, -1.7)),
                        ],
                        vec![
                            Vec3::new(-2.2, -5.5, -2.2),
                            Vec3::new(0.8, -5.7, -2.1),
                            Vec3::new(-1.4, 5.6, -2.1),
                        ],
                    )
                } else if m.abscission_complete {
                    let sep = m.daughter_separation_um.max(6.8);
                    let mut segs = Vec::with_capacity(10);
                    let mut juncs = Vec::with_capacity(4);
                    for sign in [-1.0_f32, 1.0_f32] {
                        let cx = sign * sep;
                        let a0 = Vec3::new(cx - 1.8 * sign, -1.6, -1.6);
                        let a1 = Vec3::new(cx + 0.4 * sign, -2.5, -1.5);
                        let a2 = Vec3::new(cx + 1.6 * sign, -1.5, -1.7);
                        let a3 = Vec3::new(cx + 0.2 * sign, -1.4, -2.6);
                        segs.extend_from_slice(&[(a0, a1), (a1, a2), (a1, a3), (a2, a3)]);
                        juncs.extend_from_slice(&[a1, a3]);
                    }
                    (segs, juncs)
                } else if ct == CellType::Adipocyte && world.params.turgor_pressure_mpa < 0.50 {
                    (
                        vec![
                            // White-Fat peripheral SER on the -X signet-ring rim, strictly outside central TAG lipid droplet
                            (Vec3::new(-5.8, -1.8, -2.0), Vec3::new(-5.2, -2.4, -2.3)),
                            (Vec3::new(-5.2, -2.4, -2.3), Vec3::new(-4.8, -1.2, -2.8)),
                            (Vec3::new(-4.8, -1.2, -2.8), Vec3::new(-5.4, 0.4, -2.6)),
                            (Vec3::new(-5.4, 0.4, -2.6), Vec3::new(-6.2, 1.6, -1.9)),
                            (Vec3::new(-5.2, -2.4, -2.3), Vec3::new(-6.3, -1.9, -1.2)),
                            (Vec3::new(-5.8, -1.8, -2.0), Vec3::new(-6.5, -0.4, -1.4)),
                        ],
                        vec![
                            Vec3::new(-5.2, -2.4, -2.3),
                            Vec3::new(-4.8, -1.2, -2.8),
                            Vec3::new(-5.4, 0.4, -2.6),
                        ],
                    )
                } else {
                    (
                        vec![
                            // Emerges cleanly from perinuclear Rough ER outer margin into an anastomosing ventral/posterior reticulum strictly outside the nuclear envelope
                            (Vec3::new(-4.8, -1.8, -2.0), Vec3::new(-2.8, -3.5, -2.2)),
                            (Vec3::new(-2.8, -3.5, -2.2), Vec3::new(-0.2, -4.1, -2.1)),
                            (Vec3::new(-2.8, -3.5, -2.2), Vec3::new(-1.4, -2.4, -3.7)),
                            (Vec3::new(-0.2, -4.1, -2.1), Vec3::new(2.4, -3.1, -2.2)),
                            (Vec3::new(-1.4, -2.4, -3.7), Vec3::new(1.6, -2.0, -3.4)),
                            (Vec3::new(1.6, -2.0, -3.4), Vec3::new(2.4, -3.1, -2.2)),
                            (Vec3::new(2.4, -3.1, -2.2), Vec3::new(3.9, -1.2, -2.1)),
                            (Vec3::new(3.9, -1.2, -2.1), Vec3::new(4.4, 0.9, -1.6)),
                            (Vec3::new(3.9, -1.2, -2.1), Vec3::new(5.4, -0.6, -0.9)),
                            (Vec3::new(1.6, -2.0, -3.4), Vec3::new(3.0, 0.3, -2.5)),
                        ],
                        vec![
                            Vec3::new(-2.8, -3.5, -2.2),
                            Vec3::new(2.4, -3.1, -2.2),
                            Vec3::new(1.6, -2.0, -3.4),
                            Vec3::new(3.9, -1.2, -2.1),
                        ],
                    )
                }
            }
            CellType::Erythrocyte
            | CellType::Platelet
            | CellType::Spermatozoon
            | CellType::Bacterium
            | CellType::Cyanobacterium
            | CellType::Archaeon => (Vec::new(), Vec::new()),
        };
        if !ser_segs.is_empty() && !ser_junctions.is_empty() {
            let ser_pick_center = push_ser_branch_network(
                out,
                &ser_segs,
                &ser_junctions,
                0.092,
                scale_f,
                ser_col,
                m,
                world.params.turgor_pressure_mpa,
                amoeba_lobes,
                amoeba_lut,
            )
            .unwrap_or_else(|| {
                clamp_point_inside_cell_fast(
                    ser_junctions[0] * scale_f,
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.24,
                )
            });
            out.pickables.push(PickableBody {
                kind: OrganelleKind::SmoothEr,
                center: ser_pick_center,
                radius_um: 0.65,
                speed_um_s: 0.0,
                extra_note: "Anastomosing 3-Way-Junction Smooth ER Reticulum (SERCA / IP3R)".to_string(),
            });
        }
    }

    // 5. Budding COP/Clathrin Vesicles & Pickables for Sculpted Golgi Apparatus
    if !ct.lacks_endomembrane_organelles() && vis.is_visible(OrganelleKind::GolgiApparatus) {
        let g_col = OrganelleKind::GolgiApparatus.rgba_f32();
        if m.golgi_fragmentation > 0.35 {
            // Diffusely dispersed peripheral mitotic Golgi haze vesicles kept outside the spindle core
            for i in 0..26usize {
                let fy = 1.0 - 2.0 * (i as f32 + 0.5) / 26.0;
                let fr = (1.0 - fy * fy).max(0.0).sqrt();
                let fth = i as f32 * golden + 0.4;
                let dir = Vec3::new(fr * fth.cos(), fy, fr * fth.sin()).normalize_or_zero();
                let rad_r = 4.6 + ((i * 7) % 5) as f32 * 0.32;
                let mut raw_p = Vec3::new(
                    dir.x * (m.half_axis_x_um * 0.74).max(rad_r),
                    dir.y * rad_r,
                    dir.z * rad_r,
                );
                let yz_len = raw_p.y.hypot(raw_p.z);
                if yz_len <= 3.6 && raw_p.x.abs() <= 5.2 {
                    if yz_len > 1e-3 {
                        raw_p.y = (raw_p.y / yz_len) * 3.95;
                        raw_p.z = (raw_p.z / yz_len) * 3.95;
                    } else {
                        raw_p.y = 0.0;
                        raw_p.z = 3.95;
                    }
                }
                let p = clamp_point_inside_cell_fast(raw_p, m, amoeba_lobes, amoeba_lut, 0.35);
                let haze_r = 0.085 + ((i * 3) % 5) as f32 * 0.010;
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    p,
                    Vec3::splat(haze_r),
                    Quat::IDENTITY,
                    g_col,
                    [4.0, 0.35, 0.30, 9.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::GolgiApparatus,
                center: clamp_point_inside_cell_fast(
                    Vec3::new(3.2, 3.9, -1.2),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.35,
                ),
                radius_um: 1.0,
                speed_um_s: 0.0,
                extra_note: "Mitotic Dispersed Golgi Haze Vesicles".to_string(),
            });
        } else if ct == CellType::ApicomplexanTachyzoite {
            let gp = Vec3::new(-0.1, 1.45, 0.0);
            for b_i in 0..5 {
                let a = b_i as f32 * 1.25;
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    gp + Vec3::new(0.28, 0.38 * a.sin(), 0.38 * a.cos()),
                    Vec3::splat(0.055),
                    Quat::IDENTITY,
                    g_col,
                    [4.0, 0.30, 0.35, 0.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::GolgiApparatus,
                center: gp,
                radius_um: 0.55,
                speed_um_s: 0.0,
                extra_note: "Single Polarized Apical Golgi Stack (Divides Laterally in S)".to_string(),
            });
        } else if matches!(
            ct,
            CellType::PlantParenchyma
                | CellType::FungalBuddingYeast
                | CellType::ProtistAmoebaProteus
                | CellType::CiliateParamecium
        ) {
            let raw_base = match ct {
                CellType::ProtistAmoebaProteus => {
                    if m.twin_daughter_nuclei {
                        Vec3::new(-3.4, 0.0, -1.0)
                    } else {
                        Vec3::new(2.2, 0.0, -0.9)
                    }
                }
                CellType::PlantParenchyma => Vec3::new(-7.6, 2.2, -1.6) * m.protoplast_turgor_scale,
                CellType::FungalBuddingYeast => Vec3::new(-6.2, 2.2, -1.4),
                _ => Vec3::new(-5.2, 2.1, -1.4),
            };
            let base = clamp_point_inside_cell_fast(raw_base, m, amoeba_lobes, amoeba_lut, 0.48);
            for b_i in 0..4 {
                let a = b_i as f32 * 1.57;
                let vp = clamp_point_inside_cell_fast(
                    base + Vec3::new(0.58 * a.cos(), 0.20, 0.45 * a.sin()),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.22,
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    vp,
                    Vec3::splat(0.065),
                    Quat::IDENTITY,
                    g_col,
                    [4.0, 0.30, 0.35, 0.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::GolgiApparatus,
                center: base,
                radius_um: 0.75,
                speed_um_s: 0.0,
                extra_note: "Dispersed Golgi Dictyosomes / Cisternal Stacks".to_string(),
            });
        } else if ct == CellType::ReptileOvum {
            // Compact blastodisc Golgi budding vesicles & TGN twigs scaled strictly to stay inside the germinal disc
            let (raw_base, u_dir, v_dir, n_dir, g_layers) = golgi_ribbon_pose(ct, m);
            let base = clamp_point_inside_cell_fast(raw_base, m, amoeba_lobes, amoeba_lut, 0.85);
            let golgi_mat = [4.0, 0.34, 0.36, 9.0];
            for v_i in 0..10usize {
                let layer_idx = (v_i * g_layers / 10).min(g_layers - 1);
                let t = layer_idx as f32 / (g_layers - 1).max(1) as f32;
                let side = if v_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                let sv = ((v_i as f32 * 1.37).sin()) * 0.32;
                let rim = clamp_point_inside_cell_fast(
                    base + u_dir * (side * (0.56 + 0.10 * (1.0 - (t - 0.45).abs())))
                        + v_dir * sv
                        + n_dir * (layer_idx as f32 * 0.20),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.55,
                );
                let out_dir = (u_dir * side * 0.85 + v_dir * sv * 0.40 + n_dir * (t - 0.35))
                    .normalize_or_zero();
                let neck_len = 0.14 + 0.05 * (v_i % 3) as f32;
                let head = clamp_point_inside_cell_fast(
                    rim + out_dir * neck_len,
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.45,
                );
                let v_col = [
                    (g_col[0] + 0.10 - 0.16 * t).clamp(0.0, 1.0),
                    (g_col[1] + 0.08 - 0.14 * t).clamp(0.0, 1.0),
                    (g_col[2] + 0.05 - 0.10 * t).clamp(0.0, 1.0),
                    1.0,
                ];
                let head_r = 0.050 + 0.030 * t;
                push_capsule_inst(&mut out.opaque_capsules, rim, head, 0.024, v_col, golgi_mat);
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    head,
                    Vec3::splat(head_r),
                    Quat::IDENTITY,
                    v_col,
                    golgi_mat,
                );
            }
            let trans_face = clamp_point_inside_cell_fast(
                base + n_dir * ((g_layers as f32 - 0.5) * 0.20),
                m,
                amoeba_lobes,
                amoeba_lut,
                0.65,
            );
            let tgn_col = [
                (g_col[0] * 0.88).clamp(0.0, 1.0),
                (g_col[1] * 0.86).clamp(0.0, 1.0),
                g_col[2],
                1.0,
            ];
            for t_i in 0..4usize {
                let fan = (t_i as f32 / 3.0) * 2.0 - 1.0;
                let side_sign = if t_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                let root = clamp_point_inside_cell_fast(
                    trans_face + u_dir * (fan * 0.42) + v_dir * (0.18 * side_sign),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.55,
                );
                let dir = (u_dir * (fan * 0.65) + v_dir * (0.42 * side_sign) + n_dir * 0.40)
                    .normalize_or_zero();
                let tip = clamp_point_inside_cell_fast(
                    root + dir * 0.40,
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.45,
                );
                let ctrl = clamp_point_inside_cell_fast(
                    root.lerp(tip, 0.5) + n_dir * 0.08 + v_dir * (0.08 * side_sign),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.45,
                );
                push_curved_branch(
                    &mut out.opaque_capsules,
                    root,
                    ctrl,
                    tip,
                    0.042,
                    0.026,
                    3,
                    tgn_col,
                    golgi_mat,
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    tip,
                    Vec3::splat(0.068),
                    Quat::IDENTITY,
                    tgn_col,
                    golgi_mat,
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::GolgiApparatus,
                center: base + n_dir * 0.42,
                radius_um: 0.85,
                speed_um_s: 0.0,
                extra_note: "Blastodisc Cis-Medial-Trans Golgi Stack + TGN | pH 6.7 -> 6.0".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::GolgiApparatus,
                world_pos: base + n_dir * 0.42 + Vec3::new(0.0, 0.95, 0.0),
                label: "Blastodisc Golgi",
            });
        } else {
            let (raw_base, u_dir, v_dir, n_dir, g_layers) = golgi_ribbon_pose(ct, m);
            let base = clamp_point_inside_cell_fast(raw_base, m, amoeba_lobes, amoeba_lut, 0.65);
            let lobe_base = clamp_point_inside_cell_fast(
                base + u_dir * 2.05 - v_dir * 0.45 + n_dir * 0.20,
                m,
                amoeba_lobes,
                amoeba_lut,
                0.78,
            );
            let golgi_mat = [4.0, 0.34, 0.36, 9.0];

            // Inter-stack lateral ribbon bridges between primary and secondary Golgi lobes
            for b_i in 0..3usize {
                let z_off = (b_i as f32) * 0.34;
                let a = clamp_point_inside_cell_fast(
                    base + u_dir * 1.05 - v_dir * 0.15 + n_dir * z_off,
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.35,
                );
                let b = clamp_point_inside_cell_fast(
                    lobe_base - u_dir * 0.58 + n_dir * (z_off * 0.88),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.35,
                );
                let ctrl = (a + b) * 0.5 + v_dir * (0.22 - b_i as f32 * 0.14);
                push_curved_branch(
                    &mut out.opaque_capsules,
                    a,
                    ctrl,
                    b,
                    0.072,
                    0.068,
                    3,
                    g_col,
                    golgi_mat,
                );
            }

            // 16 stalked COP-II (cis) and COP-I / clathrin budding vesicles at swollen cisternal rims
            for v_i in 0..16usize {
                let layer_idx = (v_i * g_layers / 16).min(g_layers - 1);
                let t = layer_idx as f32 / (g_layers - 1).max(1) as f32;
                let side = if v_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                let sv = ((v_i as f32 * 1.37).sin()) * 0.65;
                let rim = clamp_point_inside_cell_fast(
                    base + u_dir * (side * (1.05 + 0.22 * (1.0 - (t - 0.45).abs())))
                        + v_dir * sv
                        + n_dir * (layer_idx as f32 * 0.34),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.30,
                );
                let out_dir = (u_dir * side * 0.85 + v_dir * sv * 0.45 + n_dir * (t - 0.35))
                    .normalize_or_zero();
                let neck_len = 0.22 + 0.10 * (v_i % 3) as f32;
                let head = clamp_point_inside_cell_fast(
                    rim + out_dir * neck_len,
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.22,
                );
                let v_col = [
                    (g_col[0] + 0.10 - 0.16 * t).clamp(0.0, 1.0),
                    (g_col[1] + 0.08 - 0.14 * t).clamp(0.0, 1.0),
                    (g_col[2] + 0.05 - 0.10 * t).clamp(0.0, 1.0),
                    1.0,
                ];
                let head_r = 0.068 + 0.048 * t;
                push_capsule_inst(&mut out.opaque_capsules, rim, head, 0.032, v_col, golgi_mat);
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    head,
                    Vec3::splat(head_r),
                    Quat::IDENTITY,
                    v_col,
                    golgi_mat,
                );
            }

            // Compact bifurcating Trans-Golgi Network (TGN) twigs & clathrin secretory granules
            let trans_face = clamp_point_inside_cell_fast(
                base + n_dir * ((g_layers as f32 - 0.5) * 0.34),
                m,
                amoeba_lobes,
                amoeba_lut,
                0.42,
            );
            let tgn_col = [
                (g_col[0] * 0.88).clamp(0.0, 1.0),
                (g_col[1] * 0.86).clamp(0.0, 1.0),
                g_col[2],
                1.0,
            ];
            for t_i in 0..5usize {
                let fan = (t_i as f32 / 4.0) * 2.0 - 1.0;
                let side_sign = if t_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                let root = clamp_point_inside_cell_fast(
                    trans_face + u_dir * (fan * 0.82) + v_dir * (0.34 * side_sign),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.35,
                );
                let dir = (u_dir * (fan * 0.72) + v_dir * (0.58 * side_sign) + n_dir * 0.38)
                    .normalize_or_zero();
                let tip = clamp_point_inside_cell_fast(
                    root + dir * 0.76,
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.26,
                );
                let ctrl = clamp_point_inside_cell_fast(
                    root.lerp(tip, 0.5) + n_dir * 0.16 + v_dir * (0.14 * side_sign),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.26,
                );
                push_curved_branch(
                    &mut out.opaque_capsules,
                    root,
                    ctrl,
                    tip,
                    0.064,
                    0.036,
                    4,
                    tgn_col,
                    golgi_mat,
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    tip,
                    Vec3::splat(0.095),
                    Quat::IDENTITY,
                    tgn_col,
                    golgi_mat,
                );

                // Delicate bifurcating secondary TGN twig from primary tubule midpoint
                let fork_pt = (root + ctrl + tip) / 3.0;
                let twig_dir = (dir * 0.45 - v_dir * (0.68 * side_sign) + n_dir * 0.35)
                    .normalize_or_zero();
                let twig_tip = clamp_point_inside_cell_fast(
                    fork_pt + twig_dir * 0.38,
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.24,
                );
                let twig_ctrl = clamp_point_inside_cell_fast(
                    fork_pt.lerp(twig_tip, 0.5) + n_dir * 0.08,
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.24,
                );
                push_curved_branch(
                    &mut out.opaque_capsules,
                    fork_pt,
                    twig_ctrl,
                    twig_tip,
                    0.044,
                    0.028,
                    3,
                    tgn_col,
                    golgi_mat,
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    twig_tip,
                    Vec3::splat(0.095),
                    Quat::IDENTITY,
                    tgn_col,
                    golgi_mat,
                );
            }

            out.pickables.push(PickableBody {
                kind: OrganelleKind::GolgiApparatus,
                center: base + n_dir * 0.85,
                radius_um: 1.25,
                speed_um_s: 0.0,
                extra_note: "Cis-Medial-Trans Golgi Ribbon + TGN | pH 6.7 -> 6.0".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::GolgiApparatus,
                world_pos: base + n_dir * 0.85 + Vec3::new(0.0, 1.35, 0.0),
                label: "Golgi Ribbon",
            });
        }
    }

    // 6. Centrosomes (Orthogonal Centriole Barrels), SPBs, & Delicate Microtubules + Formin/Sol-Gel Actin Strands
    for track in &world.microtubules {
        let is_amoeba_stream = track.role == MicrotubuleRole::AmoebaFountainStream;
        let is_actin = track.role == MicrotubuleRole::YeastForminActinCable || is_amoeba_stream;
        if is_actin && !vis.is_visible(OrganelleKind::ActomyosinCortex) {
            continue;
        }
        if !is_actin && !vis.is_visible(OrganelleKind::CentrosomeMicrotubules) {
            continue;
        }
        let col = if is_amoeba_stream {
            [0.76, 0.70, 0.56, 0.42]
        } else if is_actin {
            [0.78, 0.36, 0.44, 0.92]
        } else {
            [0.37, 0.62, 0.46, 0.92]
        };
        let rad = if is_amoeba_stream {
            0.018
        } else if is_actin {
            0.026
        } else if matches!(
            track.role,
            MicrotubuleRole::ApicomplexanSubpellicularMt
                | MicrotubuleRole::NeuronAxonalNeurotubule
                | MicrotubuleRole::NeuronDendriticMicrotubule
        ) {
            0.028
        } else {
            0.036
        };
        let dst = if is_amoeba_stream {
            &mut out.translucent_capsules
        } else {
            &mut out.opaque_capsules
        };
        let mt_mat_pattern = if is_actin { 0.0 } else { 10.0 };
        let segs = if is_actin { 12usize } else { 8usize };
        for s_i in 0..segs {
            let (p0, _) = track.sample_point_and_tangent(s_i as f32 / segs as f32);
            let (p1, _) = track.sample_point_and_tangent((s_i + 1) as f32 / segs as f32);
            if m.abscission_complete && (p0.x * p1.x <= 0.0 || (p0.x.abs() < 1.3 && p1.x.abs() < 1.3)) {
                continue;
            }
            push_capsule_inst(
                dst,
                p0,
                p1,
                rad,
                col,
                [5.0, 0.25, 0.35, mt_mat_pattern],
            );
        }
    }

    if vis.is_visible(OrganelleKind::CentrosomeMicrotubules) {
        let mtoc_col = OrganelleKind::CentrosomeMicrotubules.rgba_f32();
        let mtoc_pts: Vec<Vec3> = if matches!(
            ct,
            CellType::AnimalSomatic
                | CellType::AnimalMeiosis
                | CellType::ImmuneLeukocyte
                | CellType::Osteocyte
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
                | CellType::MarineDiatom
                | CellType::Dinoflagellate
                | CellType::Euglena
                | CellType::HumanOocyte
                | CellType::ReptileOvum
        )
            || ct == CellType::MammalianNeuron
        {
            if ct == CellType::AnimalMeiosis
                && m.meiosis_ii_progress >= 0.05
                && m.meiosis_tetrad_split < 0.55
            {
                let cx = meiosis_tetrad_lobes(m).0[2].x;
                vec![
                    Vec3::new(-cx, -3.5, 0.0),
                    Vec3::new(-cx, 3.5, 0.0),
                    Vec3::new(cx, -3.5, 0.0),
                    Vec3::new(cx, 3.5, 0.0),
                ]
            } else if ct == CellType::AnimalMeiosis && m.meiosis_tetrad_split >= 0.55 {
                let lobes = meiosis_tetrad_lobes(m).0;
                lobes
                    .into_iter()
                    .map(|lc| lc + Vec3::new(0.0, if lc.y >= 0.0 { 1.15 } else { -1.15 }, -0.35))
                    .collect()
            } else if m.spindle_intensity > 0.25 {
                let px = m.centrosome_pole_x_um.min(m.half_axis_x_um * 0.78);
                vec![Vec3::new(-px, 0.0, 0.0), Vec3::new(px, 0.0, 0.0)]
            } else {
                vec![interphase_mtoc_and_golgi(ct, m, BASELINE_NUCLEUS_RADIUS_UM).0]
            }
        } else if ct == CellType::FungalBuddingYeast {
            if nuclei.len() == 2 {
                vec![
                    nuclei[0].0 - Vec3::X * (nuclei[0].1 * 0.85),
                    nuclei[1].0 + Vec3::X * (nuclei[1].1 * 0.85),
                ]
            } else {
                vec![nuclei[0].0 + Vec3::X * (nuclei[0].1 * 0.85)]
            }
        } else if ct == CellType::ApicomplexanTachyzoite {
            vec![Vec3::new(-1.9, 1.55, -0.4), Vec3::new(m.half_axis_x_um * 0.90, 0.15, 0.0)]
        } else {
            Vec::new()
        };

        for (i, &mp) in mtoc_pts.iter().enumerate() {
            if matches!(
                ct,
                CellType::AnimalSomatic
                    | CellType::AnimalMeiosis
                    | CellType::ImmuneLeukocyte
                    | CellType::MammalianNeuron
                    | CellType::Osteocyte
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
                    | CellType::MarineDiatom
                    | CellType::Dinoflagellate
                    | CellType::Euglena
                    | CellType::HumanOocyte
                    | CellType::ReptileOvum
            ) {
                // Orthogonal pair of 9-triplet cylindrical centriole barrels inside delicate PCM halo + distal appendages
                let mut halo_col = mtoc_col;
                halo_col[3] = 0.24;
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    mp,
                    Vec3::splat(0.56),
                    Quat::IDENTITY,
                    halo_col,
                    [5.0, 0.45, 0.65, 0.0],
                );
                let barrel_pairs = [
                    (mp - Vec3::X * 0.26, Vec3::X, Vec3::Y, Vec3::Z, true),
                    (mp + Vec3::X * 0.24, Vec3::Y, Vec3::X, Vec3::Z, false),
                ];
                for &(bc, axis, t1, t2, is_mother) in &barrel_pairs {
                    for f_i in 0..9 {
                        let a = f_i as f32 * std::f32::consts::TAU / 9.0;
                        let rad_dir = t1 * a.cos() + t2 * a.sin();
                        let off = rad_dir * 0.17;
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            bc + off - axis * 0.26,
                            bc + off + axis * 0.26,
                            0.032,
                            mtoc_col,
                            [5.0, 0.28, 0.45, 0.0],
                        );
                        if is_mother {
                            let tip_anchor = bc + off + axis * 0.22;
                            push_capsule_inst(
                                &mut out.opaque_capsules,
                                tip_anchor,
                                tip_anchor + rad_dir * 0.14 + axis * 0.06,
                                0.018,
                                [0.64, 0.90, 0.72, 1.0],
                                [5.0, 0.28, 0.50, 0.0],
                            );
                        }
                    }
                }
                if m.spindle_intensity > 0.30 && !world.cycle.nocodazole_active {
                    let pole_sign = if mp.x < 0.0 { -1.0_f32 } else { 1.0_f32 };
                    let aster_col = [0.42, 0.72, 0.56, 0.88];
                    for a_i in 0..10 {
                        let phi = a_i as f32 * std::f32::consts::TAU / 10.0;
                        let tilt = 0.42 + 0.35 * ((a_i % 2) as f32);
                        let dir = Vec3::new(
                            pole_sign * (1.0 - tilt * 0.45),
                            tilt * phi.cos(),
                            tilt * phi.sin(),
                        )
                        .normalize_or_zero();
                        let mut tip = mp + dir * 2.55;
                        let (sdf, surf_n) = cell_envelope_sdf_and_normal(tip, m);
                        if sdf > -0.25 {
                            tip -= surf_n * (sdf + 0.28);
                        }
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            mp,
                            tip,
                            0.022,
                            aster_col,
                            [5.0, 0.25, 0.35, 0.0],
                        );
                    }
                }
            } else if ct == CellType::FungalBuddingYeast {
                // Triple-plaque Spindle Pole Body (SPB) embedded in the intact nuclear envelope
                let nuc_c = nuclei.get(i).or_else(|| nuclei.first()).map(|n| n.0).unwrap_or(Vec3::ZERO);
                let n_out = (mp - nuc_c).normalize_or(Vec3::X);
                let rot_n = Quat::from_rotation_arc(Vec3::X, n_out);
                push_torus_inst(
                    &mut out.opaque_tori,
                    mp,
                    n_out,
                    0.24,
                    0.18,
                    [0.88, 0.76, 0.42, 1.0],
                    [5.0, 0.28, 0.45, 0.0],
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    mp - n_out * 0.06,
                    Vec3::new(0.06, 0.20, 0.20),
                    rot_n,
                    [0.42, 0.78, 0.58, 1.0],
                    [5.0, 0.28, 0.40, 0.0],
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    mp + n_out * 0.12,
                    Vec3::new(0.06, 0.18, 0.18),
                    rot_n,
                    [0.38, 0.68, 0.88, 1.0],
                    [5.0, 0.28, 0.40, 0.0],
                );
                if !world.cycle.nocodazole_active {
                    let ref_u = if n_out.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
                    let t1 = n_out.cross(ref_u).normalize_or_zero();
                    let t2 = n_out.cross(t1).normalize_or_zero();
                    for a_i in 0..4 {
                        let th = a_i as f32 * std::f32::consts::FRAC_PI_2;
                        let dir = (n_out * 0.65 + (t1 * th.cos() + t2 * th.sin()) * 0.76).normalize_or_zero();
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            mp + n_out * 0.14,
                            mp + n_out * 0.14 + dir * 1.15,
                            0.022,
                            [0.42, 0.74, 0.64, 0.90],
                            [5.0, 0.25, 0.35, 0.0],
                        );
                    }
                }
            } else {
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    mp,
                    Vec3::splat(0.22),
                    Quat::IDENTITY,
                    mtoc_col,
                    [5.0, 0.30, 0.45, 0.0],
                );
                if ct == CellType::ApicomplexanTachyzoite && i == 0 {
                    // MORN1 centrocone ring embedded on intact nuclear envelope
                    push_torus_inst(
                        &mut out.opaque_tori,
                        mp,
                        Vec3::new(0.85, 0.52, 0.0),
                        0.28,
                        0.16,
                        [0.92, 0.72, 0.34, 1.0],
                        [5.0, 0.26, 0.46, 0.0],
                    );
                }
            }
            if i == 0 {
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::CentrosomeMicrotubules,
                    center: mp,
                    radius_um: 0.55,
                    speed_um_s: 0.0,
                    extra_note: if ct == CellType::FungalBuddingYeast {
                        format!("3-Plaque Spindle Pole Body (SPB) | {} tracks", world.microtubules.len())
                    } else {
                        format!(
                            "MTOC Centriole Pair & Microtubule Array ({} tracks)",
                            world.microtubules.len()
                        )
                    },
                });
            }
        }
        // Intranuclear closed-mitosis spindle spanning twin Yeast SPBs across bud neck
        if ct == CellType::FungalBuddingYeast
            && mtoc_pts.len() == 2
            && m.yeast_closed_dumbbell > 0.25
            && !world.cycle.nocodazole_active
        {
            let p_a = mtoc_pts[0];
            let p_b = mtoc_pts[1];
            for s_i in 0..6 {
                let ang = s_i as f32 * std::f32::consts::TAU / 6.0;
                let off = Vec3::new(0.0, 0.14 * ang.cos(), 0.14 * ang.sin());
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    p_a + off,
                    p_b + off,
                    0.024,
                    [0.46, 0.82, 0.60, 0.92],
                    [5.0, 0.25, 0.38, 0.0],
                );
            }
        }
    }

    // 7. Actomyosin Contractile Ring & Specialized Cortices
    if vis.is_visible(OrganelleKind::ActomyosinCortex) {
        let (act_col, act_mat) = highlight_if_selected(
            OrganelleKind::ActomyosinCortex,
            selected_kind,
            OrganelleKind::ActomyosinCortex.rgba_f32(),
            [5.0, 0.25, 0.40, 0.0],
        );
        if m.contractile_ring_tension > 0.05
            && !m.abscission_complete
            && ct != CellType::PlantParenchyma
            && ct != CellType::PlantGuardCell
        {
            if ct == CellType::ProtistAmoebaProteus {
                let r_pos_z = amoeba_lut.map_or_else(
                    || amoeba_horizontal_radius(std::f32::consts::FRAC_PI_2, m),
                    |lut| lut.sample(std::f32::consts::FRAC_PI_2),
                );
                let r_neg_z = amoeba_lut.map_or_else(
                    || amoeba_horizontal_radius(-std::f32::consts::FRAC_PI_2, m),
                    |lut| lut.sample(-std::f32::consts::FRAC_PI_2),
                );
                let (h_top_0, h_bot_0) = amoeba_vertical_half_heights(0.0, m);
                let segs = 32usize;
                let ring_pt = |a: f32| -> Vec3 {
                    let c = a.cos();
                    let s = a.sin();
                    let r_side = if c >= 0.0 { r_pos_z } else { r_neg_z };
                    let z = r_side * c * 0.94;
                    let u = c.abs().clamp(0.0, 0.98);
                    let (ht, hb) = amoeba_vertical_half_heights(u, m);
                    let prof = (1.0 - u.powf(2.6)).max(0.0).sqrt();
                    let y = if s >= 0.0 { ht * prof * 0.93 } else { -hb * prof * 0.93 };
                    clamp_point_inside_cell_fast(
                        Vec3::new(0.0, y, z),
                        m,
                        amoeba_lobes,
                        amoeba_lut,
                        0.08,
                    )
                };
                for s_i in 0..segs {
                    let a0 = s_i as f32 * std::f32::consts::TAU / segs as f32;
                    let a1 = (s_i + 1) as f32 * std::f32::consts::TAU / segs as f32;
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        ring_pt(a0),
                        ring_pt(a1),
                        0.085,
                        act_col,
                        act_mat,
                    );
                }
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::ActomyosinCortex,
                    center: Vec3::new(0.0, h_top_0 * 0.93, 0.0),
                    radius_um: 0.65,
                    speed_um_s: 0.0,
                    extra_note: format!(
                        "Contractile Ring Tension {:.0}% (pinched contour)",
                        m.contractile_ring_tension * 100.0
                    ),
                });
                let _ = h_bot_0;
            } else if ct == CellType::CiliateParamecium {
                let segs = 24usize;
                let mut pick_r = 1.5_f32;
                for s_i in 0..segs {
                    let a0 = s_i as f32 * std::f32::consts::TAU / segs as f32;
                    let a1 = (s_i + 1) as f32 * std::f32::consts::TAU / segs as f32;
                    let r0 = paramecium_radius_at_x_theta(0.0, a0, m) * 0.95;
                    let r1 = paramecium_radius_at_x_theta(0.0, a1, m) * 0.95;
                    if s_i == 0 {
                        pick_r = r0;
                    }
                    let p0 = Vec3::new(0.0, r0 * a0.cos(), r0 * a0.sin());
                    let p1 = Vec3::new(0.0, r1 * a1.cos(), r1 * a1.sin());
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        p0,
                        p1,
                        0.085,
                        act_col,
                        [5.0, 0.25, 0.40, 0.0],
                    );
                }
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::ActomyosinCortex,
                    center: Vec3::new(0.0, pick_r, 0.0),
                    radius_um: 0.65,
                    speed_um_s: 0.0,
                    extra_note: format!(
                        "Contractile Ring Tension {:.0}%",
                        m.contractile_ring_tension * 100.0
                    ),
                });
            } else {
                let (ring_x, ring_r) = match ct {
                    CellType::FungalBuddingYeast => (
                        m.yeast_neck_x_um,
                        1.75 * (1.0 - 0.65 * m.yeast_primary_septum),
                    ),
                    CellType::ApicomplexanTachyzoite => (-m.half_axis_x_um * 0.84, 0.95),
                    _ => (
                        0.0,
                        cell_transverse_radius_at_x(
                            0.0,
                            m.half_axis_x_um,
                            m.radius_yz_um,
                            m.furrow_pinch,
                        ) * 0.98,
                    ),
                };
                let draw_central_ring = if ct == CellType::AnimalMeiosis {
                    m.meiosis_tetrad_split < 0.30
                } else {
                    true
                };
                let effective_ring_r = if ct == CellType::AnimalMeiosis && m.meiosis_tetrad_split >= 0.15 {
                    ring_r * (1.0 - ((m.meiosis_tetrad_split - 0.15) / 0.15).clamp(0.0, 1.0))
                } else {
                    ring_r
                };
                if draw_central_ring && effective_ring_r > 0.25 {
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(ring_x, 0.0, 0.0),
                        Vec3::X,
                        effective_ring_r,
                        0.085,
                        24,
                        act_col,
                        [5.0, 0.25, 0.40, 0.0],
                    );
                    out.pickables.push(PickableBody {
                        kind: OrganelleKind::ActomyosinCortex,
                        center: Vec3::new(ring_x, effective_ring_r, 0.0),
                        radius_um: 0.65,
                        speed_um_s: 0.0,
                        extra_note: format!(
                            "Contractile Ring Tension {:.0}%",
                            m.contractile_ring_tension * 100.0
                        ),
                    });
                }
                if ct == CellType::AnimalMeiosis && m.meiosis_tetrad_split >= 0.15 {
                    let (cs, r_lobe) = meiosis_tetrad_lobes(m);
                    let cx = cs[2].x;
                    let mut r_lo = 0.5_f32;
                    let mut r_hi = r_lobe + 1.5;
                    for _ in 0..12 {
                        let mid = 0.5 * (r_lo + r_hi);
                        if cell_envelope_sdf_only(Vec3::new(cx, 0.0, mid), m, None) <= 0.0 {
                            r_lo = mid;
                        } else {
                            r_hi = mid;
                        }
                    }
                    let r_m2 = (0.5 * (r_lo + r_hi)).max(0.8) * 0.985;
                    for rx_m2 in [-cx, cx] {
                        push_ring_capsules(
                            &mut out.opaque_capsules,
                            Vec3::new(rx_m2, 0.0, 0.0),
                            Vec3::Y,
                            r_m2,
                            0.075,
                            20,
                            act_col,
                            [5.0, 0.25, 0.40, 0.0],
                        );
                        out.pickables.push(PickableBody {
                            kind: OrganelleKind::ActomyosinCortex,
                            center: Vec3::new(rx_m2, 0.0, r_m2),
                            radius_um: 0.65,
                            speed_um_s: 0.0,
                            extra_note: format!(
                                "Meiosis II Furrow Tension {:.0}%",
                                m.contractile_ring_tension * 100.0
                            ),
                        });
                    }
                }
            }
        } else if ct == CellType::MammalianNeuron && m.neuron_outgrowth > 0.4 {
            // 190 nm Periodic Axonal Actin-Spectrin Rings along the axon shaft
            for k in 0..8 {
                let rx = 2.0 + k as f32 * 1.45 * m.neuron_outgrowth;
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(rx, 0.0, 0.0),
                    Vec3::X,
                    0.76,
                    0.024,
                    16,
                    act_col,
                    [5.0, 0.25, 0.35, 0.0],
                );
            }
        }
    }

    // 8. Plant Phragmoplast Cell Plate, Plasmodesmata, & Vacuoles
    if ct == CellType::PlantParenchyma {
        if m.preprophase_band > 0.05 && vis.is_visible(OrganelleKind::CentrosomeMicrotubules) {
            let ppb_col = [0.38, 0.94, 0.72, m.preprophase_band.clamp(0.25, 1.0)];
            push_ring_capsules(
                &mut out.opaque_capsules,
                Vec3::ZERO,
                Vec3::X,
                m.radius_yz_um * m.protoplast_turgor_scale * 0.96,
                0.085,
                36,
                ppb_col,
                [2.25, 0.24, 0.60, 0.0],
            );
        }
        if vis.is_visible(OrganelleKind::PhragmoplastCellPlate) && m.cell_plate_radius_frac > 0.06 {
            let plate_r = m.cell_plate_radius_frac * m.radius_yz_um * 0.92;
            // Expanding callose tubular-vesicular fusion rim + primary plasmodesmata ER desmotubules
            // (The single-sheet radial Cell Plate disc itself is assembled in MembraneMeshCache.)
            push_ring_capsules(
                &mut out.opaque_capsules,
                Vec3::ZERO,
                Vec3::X,
                plate_r,
                0.095,
                28,
                [0.92, 0.72, 0.44, 1.0],
                [5.0, 0.30, 0.48, 0.0],
            );
            let r_pd = plate_r * 0.52;
            for p_i in 0..8usize {
                let a = p_i as f32 * std::f32::consts::TAU / 8.0 + 0.2;
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    Vec3::new(-0.28, r_pd * a.cos(), r_pd * a.sin()),
                    Vec3::new(0.28, r_pd * a.cos(), r_pd * a.sin()),
                    0.032,
                    [0.42, 0.78, 0.70, 1.0],
                    [5.0, 0.28, 0.42, 0.0],
                );
            }
            // Fenestrated tubulo-vesicular network (TVN) radial fusion bridges near the expanding rim
            for t_i in 0..16usize {
                let a = t_i as f32 * std::f32::consts::TAU / 16.0;
                let a2 = a + 0.14 * if t_i % 2 == 0 { 1.0 } else { -1.0 };
                let p_in = Vec3::new(0.0, plate_r * 0.68 * a.cos(), plate_r * 0.68 * a.sin());
                let p_out = Vec3::new(0.0, plate_r * 0.96 * a2.cos(), plate_r * 0.96 * a2.sin());
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    p_in,
                    p_out,
                    0.042,
                    [0.88, 0.70, 0.42, 1.0],
                    [5.0, 0.30, 0.45, 0.0],
                );
            }
            // 24 animated opposing TGN callose/pectin secretory vesicles streaming toward the fusion rim
            let ves_col = [0.88, 0.62, 0.54, 1.0];
            for v_i in 0..24usize {
                let a = v_i as f32 * std::f32::consts::TAU / 24.0;
                let r_v = plate_r * (0.82 + 0.16 * (v_i as f32 * 1.3).sin().abs());
                let x_sign = if v_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                let phase = (((v_i as f32 * 0.19 + world.sim_time_s as f32 * 0.65) % 1.0) + 1.0) % 1.0;
                let x_v = x_sign * (0.18 + (1.0 - phase) * 1.45);
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    Vec3::new(x_v, r_v * a.cos(), r_v * a.sin()),
                    Vec3::splat(0.11),
                    Quat::IDENTITY,
                    ves_col,
                    [4.0, 0.30, 0.35, 0.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::PhragmoplastCellPlate,
                center: Vec3::new(0.0, plate_r * 0.5, 0.0),
                radius_um: 1.0,
                speed_um_s: 0.0,
                extra_note: format!(
                    "Centrifugal Cell Plate {:.0}% Radius",
                    m.cell_plate_radius_frac * 100.0
                ),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::PhragmoplastCellPlate,
                world_pos: Vec3::new(0.0, plate_r * 0.75, 0.0),
                label: "Cell Plate",
            });
        }
        if vis.is_visible(OrganelleKind::CellWallPlasmodesmata) {
            let wall_half = Vec3::new(
                m.half_axis_x_um + 0.42,
                m.radius_yz_um + 0.42,
                m.radius_yz_um + 0.42,
            );
            let neck_col = [0.78, 0.84, 0.44, 1.0];
            let desmo_col = [0.42, 0.76, 0.68, 1.0];
            let pore_dirs = [
                Vec3::new(-0.58, -0.78, -0.22),
                Vec3::new(-0.20, -0.95, -0.22),
                Vec3::new(0.20, -0.95, -0.22),
                Vec3::new(0.58, -0.78, -0.22),
                Vec3::new(-0.92, -0.30, -0.24),
                Vec3::new(-0.90, 0.05, -0.42),
                Vec3::new(-0.88, 0.36, -0.30),
                Vec3::new(0.92, -0.30, -0.24),
                Vec3::new(0.90, 0.05, -0.42),
                Vec3::new(0.88, 0.36, -0.30),
            ];
            for dir in pore_dirs {
                let n = dir.normalize_or(Vec3::Y);
                let center = rounded_box_surface_point(n, wall_half, 1.96);
                push_torus_inst(
                    &mut out.opaque_tori,
                    center,
                    n,
                    0.15,
                    0.22,
                    neck_col,
                    [5.0, 0.32, 0.35, 0.0],
                );
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    center - n * 0.24,
                    center + n * 0.24,
                    0.055,
                    desmo_col,
                    [5.0, 0.30, 0.38, 0.0],
                );
            }
            let hx = m.half_axis_x_um + 0.58;
            let hy = m.radius_yz_um + 0.58;
            out.pickables.push(PickableBody {
                kind: OrganelleKind::CellWallPlasmodesmata,
                center: Vec3::new(0.0, -hy, 0.0),
                radius_um: 0.9,
                speed_um_s: 0.0,
                extra_note: format!(
                    "Cellulose Wall & 50 nm Plasmodesmata Desmotubules | Turgor {:.2} MPa",
                    world.params.turgor_pressure_mpa
                ),
            });
            out.pickables.push(PickableBody {
                kind: OrganelleKind::PlasmaMembrane,
                center: Vec3::new(-hx + 0.8, 0.0, -hy * 0.5),
                radius_um: 0.9,
                speed_um_s: 0.0,
                extra_note: format!(
                    "Protoplast Scale {:.0}%",
                    m.protoplast_turgor_scale * 100.0
                ),
            });
        }
        if vis.is_visible(OrganelleKind::PlasmaMembrane) && m.protoplast_turgor_scale < 0.96 {
            let s = m.protoplast_turgor_scale;
            let wall_half = Vec3::new(
                m.half_axis_x_um + 0.36,
                m.radius_yz_um + 0.36,
                m.radius_yz_um + 0.36,
            );
            let proto_half = Vec3::new(m.half_axis_x_um * s, m.radius_yz_um * s, m.radius_yz_um * s);
            let mut h_col = OrganelleKind::PlasmaMembrane.rgba_f32();
            h_col[3] = 0.88;
            let plaque_col = [0.76, 0.86, 0.56, 1.0];
            let strand_dirs = [
                Vec3::new(-0.62, -0.74, -0.25),
                Vec3::new(0.0, -0.92, -0.38),
                Vec3::new(0.62, -0.74, -0.25),
                Vec3::new(-0.92, -0.32, -0.22),
                Vec3::new(-0.88, 0.38, -0.28),
                Vec3::new(0.92, -0.32, -0.22),
                Vec3::new(0.88, 0.38, -0.28),
                Vec3::new(-0.58, 0.72, -0.38),
                Vec3::new(0.58, 0.72, -0.38),
                Vec3::new(0.0, 0.58, -0.80),
            ];
            for dir in strand_dirs {
                let wall_pt = rounded_box_surface_point(dir, wall_half, 1.96);
                let proto_pt = rounded_box_surface_point(dir, proto_half, 1.8 * s);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    wall_pt,
                    proto_pt,
                    0.028,
                    h_col,
                    [5.0, 0.30, 0.45, 0.0],
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    wall_pt,
                    Vec3::splat(0.075),
                    Quat::IDENTITY,
                    plaque_col,
                    [5.0, 0.25, 0.45, 0.0],
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    proto_pt,
                    Vec3::splat(0.062),
                    Quat::IDENTITY,
                    h_col,
                    [5.0, 0.25, 0.50, 0.0],
                );
            }
            if m.protoplast_turgor_scale < 0.88 {
                let callout_pt = rounded_box_surface_point(
                    Vec3::new(-0.90, -0.32, -0.22),
                    wall_half,
                    1.96,
                );
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: callout_pt,
                    label: "Hechtian Strands",
                });
            }
        }
    }

    // 9. Plant Central Vacuole (Pickable + Callout for cutaway Tonoplast mesh) OR Fungal Acidic Vacuole(s)
    if (matches!(ct, CellType::PlantParenchyma | CellType::PlantGuardCell)
        && vis.is_visible(OrganelleKind::CentralVacuole))
        || (ct == CellType::FungalBuddingYeast && vis.is_visible(OrganelleKind::FungalVacuole))
    {
        let (v_kind, mut vac_col) = if ct == CellType::FungalBuddingYeast {
            (OrganelleKind::FungalVacuole, OrganelleKind::FungalVacuole.rgba_f32())
        } else {
            (OrganelleKind::CentralVacuole, OrganelleKind::CentralVacuole.rgba_f32())
        };
        vac_col[3] = 0.30;
        for (i, (vc, vr)) in active_plant_vacuoles(m).into_iter().enumerate() {
            if ct == CellType::FungalBuddingYeast {
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    vc,
                    vr,
                    Quat::IDENTITY,
                    vac_col,
                    [5.0, 0.45, 0.72, 0.0],
                );
            }
            if i == 0 {
                out.pickables.push(PickableBody {
                    kind: v_kind,
                    center: vc,
                    radius_um: vr.y,
                    speed_um_s: 0.0,
                    extra_note: if ct == CellType::PlantParenchyma {
                        format!("Tonoplast Central Vacuole (68% Vol) | pH 5.5 | {:.2} MPa", world.params.turgor_pressure_mpa)
                    } else if ct == CellType::PlantGuardCell {
                        format!(
                            "Stomatal Turgor Vacuole (K+/Malate H2O Drive) | pH 5.5 | {:.2} MPa",
                            world.params.turgor_pressure_mpa
                        )
                    } else {
                        "Acidic Polyphosphate Vacuole (9.5% Vol) | pH 6.0".to_string()
                    },
                });
                out.callouts.push(CalloutAnchor {
                    kind: v_kind,
                    world_pos: vc,
                    label: if ct == CellType::PlantParenchyma {
                        "Central Vacuole"
                    } else if ct == CellType::PlantGuardCell {
                        "Turgor Vacuole"
                    } else {
                        "Fungal Vacuole"
                    },
                });
            }
        }
    }

    // 10. Apicomplexan (*Toxoplasma gondii*) Specialized Anatomy
    if ct == CellType::ApicomplexanTachyzoite {
        let hx = m.half_axis_x_um;
        let conoid_ext = if world.cycle.furrow_inhibitor_active {
            0.0
        } else {
            let base = (world.params.turgor_pressure_mpa * 1.45).clamp(0.15, 1.35);
            if m.motility_active {
                base + 0.28 * (world.sim_time_s as f32 * 5.2).sin().abs()
            } else {
                base
            }
        };
        if vis.is_visible(OrganelleKind::ApicalConoidPolarRings) {
            let (con_col, con_mat) = highlight_if_selected(
                OrganelleKind::ApicalConoidPolarRings,
                selected_kind,
                OrganelleKind::ApicalConoidPolarRings.rgba_f32(),
                [5.0, 0.25, 0.50, 0.0],
            );
            let apr = Vec3::new(hx - 0.15, 0.15, 0.0);
            let apex = Vec3::new(hx + conoid_ext + 0.55, 0.15, 0.0);
            push_torus_inst(
                &mut out.opaque_tori,
                apr,
                Vec3::X,
                0.62,
                0.18,
                con_col,
                con_mat,
            );
            for f_i in 0..14 {
                let a = f_i as f32 * std::f32::consts::TAU / 14.0;
                let p0 = Vec3::new(hx - 0.38 + conoid_ext * 0.55, 0.15 + 0.45 * a.cos(), 0.45 * a.sin());
                let p1 = Vec3::new(apex.x, 0.15 + 0.22 * (a + 0.65).cos(), 0.22 * (a + 0.65).sin());
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    p0,
                    p1,
                    0.045,
                    con_col,
                    con_mat,
                );
            }
            // Preconoidal Rings 1 & 2 (PCR1/PCR2) + pair of intraconoidal axis microtubules
            push_torus_inst(
                &mut out.opaque_tori,
                apex,
                Vec3::X,
                0.24,
                0.045,
                con_col,
                con_mat,
            );
            push_torus_inst(
                &mut out.opaque_tori,
                apex + Vec3::new(0.14, 0.0, 0.0),
                Vec3::X,
                0.21,
                0.040,
                [0.56, 0.94, 0.98, 1.0],
                con_mat,
            );
            for z_off in [-0.075_f32, 0.075_f32] {
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    Vec3::new(hx - 0.55 + conoid_ext * 0.55, 0.15, z_off),
                    Vec3::new(apex.x + 0.12, 0.15, z_off),
                    0.028,
                    [0.44, 0.88, 0.68, 1.0],
                    con_mat,
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ApicalConoidPolarRings,
                center: apex,
                radius_um: 0.75,
                speed_um_s: 0.0,
                extra_note: format!(
                    "380 nm 14-Fiber Conoid | Protrusion {:.2} | {}",
                    conoid_ext,
                    if world.cycle.furrow_inhibitor_active { "Paralyzed (CytoD)" } else { "Primed" }
                ),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ApicalConoidPolarRings,
                world_pos: apex + Vec3::Y * 0.85,
                label: "Conoid + APR",
            });
        }
        if vis.is_visible(OrganelleKind::RhoptriesMicronemesDenseGranules) {
            let (rhop_col, rhop_mat) = highlight_if_selected(
                OrganelleKind::RhoptriesMicronemesDenseGranules,
                selected_kind,
                OrganelleKind::RhoptriesMicronemesDenseGranules.rgba_f32(),
                [5.0, 0.35, 0.30, 0.0],
            );
            let neck_tip = Vec3::new(hx + conoid_ext * 0.85, 0.18, 0.0);
            for r_i in 0..10 {
                let a = r_i as f32 * std::f32::consts::TAU / 10.0;
                let bulb = Vec3::new(3.2 + (r_i % 3) as f32 * 0.68, 1.15 + 0.80 * a.cos(), 0.80 * a.sin());
                let mid = bulb.lerp(neck_tip, 0.42) + Vec3::new(0.0, 0.18, 0.0);
                // Smooth tapered clubbed rhoptry: slender neck + elongated saccular bulb
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    mid,
                    neck_tip,
                    0.055,
                    rhop_col,
                    rhop_mat,
                );
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    bulb,
                    mid,
                    0.14,
                    rhop_col,
                    rhop_mat,
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    bulb,
                    Vec3::new(0.24, 0.17, 0.17),
                    Quat::IDENTITY,
                    rhop_col,
                    rhop_mat,
                );
            }
            // Slender apical microneme needles
            for m_i in 0..16 {
                let a = m_i as f32 * std::f32::consts::TAU / 16.0;
                let mp = Vec3::new(hx - 1.55 + (m_i % 4) as f32 * 0.32, 0.48 + 0.68 * a.cos(), 0.68 * a.sin());
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    mp,
                    Vec3::new(0.14, 0.045, 0.045),
                    Quat::IDENTITY,
                    [0.84, 0.46, 0.54, 1.0],
                    [5.0, 0.30, 0.25, 0.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::RhoptriesMicronemesDenseGranules,
                center: Vec3::new(4.2, 1.15, 0.0),
                radius_um: 0.9,
                speed_um_s: 0.0,
                extra_note: "10 Clubbed Rhoptries (RON/ROP), Micronemes & Dense Granules".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::RhoptriesMicronemesDenseGranules,
                world_pos: Vec3::new(4.2, 2.2, 0.0),
                label: "Rhoptries",
            });
        }
        if vis.is_visible(OrganelleKind::ApicoplastFourMembranePlastid) {
            let (api_col, api_mat) = highlight_if_selected(
                OrganelleKind::ApicoplastFourMembranePlastid,
                selected_kind,
                OrganelleKind::ApicoplastFourMembranePlastid.rgba_f32(),
                [5.0, 0.32, 0.35, 0.0],
            );
            let mut outer_api = api_col;
            outer_api[3] = 0.42;
            if m.apicomplexan_apicoplast_split > 0.55 {
                let z_off = 1.05 * m.apicomplexan_apicoplast_split;
                for sz in [-z_off, z_off] {
                    let ap = Vec3::new(0.45, 1.45, sz);
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        ap,
                        Vec3::new(0.55, 0.38, 0.38),
                        Quat::IDENTITY,
                        api_col,
                        api_mat,
                    );
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        ap,
                        Vec3::new(0.68, 0.48, 0.48),
                        Quat::IDENTITY,
                        outer_api,
                        [5.0, 0.40, 0.65, 0.0],
                    );
                }
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::ApicoplastFourMembranePlastid,
                    center: Vec3::new(0.45, 1.45, z_off),
                    radius_um: 0.7,
                    speed_um_s: 0.0,
                    extra_note: "DrpA-Severed Twin 4-Membrane Apicoplasts".to_string(),
                });
            } else {
                let ap = Vec3::new(0.75, 1.55, 0.0);
                let sx = 0.72 * (1.0 + 0.5 * m.apicomplexan_apicoplast_split);
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    ap,
                    Vec3::new(sx, 0.45, 0.45),
                    Quat::IDENTITY,
                    api_col,
                    [5.0, 0.32, 0.35, 0.0],
                );
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    ap,
                    Vec3::new(sx + 0.14, 0.56, 0.56),
                    Quat::IDENTITY,
                    outer_api,
                    [5.0, 0.40, 0.65, 0.0],
                );
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::ApicoplastFourMembranePlastid,
                    center: ap,
                    radius_um: 0.8,
                    speed_um_s: 0.0,
                    extra_note: "4-Membrane Secondary Endosymbiotic Apicoplast (~35 kb)".to_string(),
                });
            }
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ApicoplastFourMembranePlastid,
                world_pos: Vec3::new(0.45, 2.55, 0.0),
                label: "Apicoplast (4-Membrane)",
            });
        }
        if vis.is_visible(OrganelleKind::InnerMembraneComplexGlideosome) && m.apicomplexan_bud_growth > 0.08 {
            let mut imc_col = OrganelleKind::InnerMembraneComplexGlideosome.rgba_f32();
            imc_col[3] = 0.48;
            let apr_col = [0.96, 0.82, 0.40, 1.0];
            let bg = m.apicomplexan_bud_growth;
            for side in [-1.0_f32, 1.0_f32] {
                let p0 = Vec3::new(-3.2 * bg, 1.05, side * 1.18);
                let p1 = Vec3::new(3.8 * bg, 1.35, side * 1.05);
                push_capsule_inst(
                    &mut out.translucent_capsules,
                    p0,
                    p1,
                    0.96 * (0.45 + 0.55 * bg),
                    imc_col,
                    [5.0, 0.45, 0.65, 0.0],
                );
                // Nascent daughter Apical Polar Ring + 6-fiber spiral conoid inside each bud dome
                let bud_dir = (p1 - p0).normalize_or(Vec3::X);
                let apr_r = 0.34 * bg.clamp(0.35, 1.0);
                let bud_u = bud_dir.cross(Vec3::Y).normalize_or(Vec3::Z);
                let bud_v = bud_dir.cross(bud_u).normalize_or_zero();
                push_torus_inst(
                    &mut out.opaque_tori,
                    p1,
                    bud_dir,
                    apr_r,
                    0.18,
                    apr_col,
                    [5.0, 0.25, 0.50, 0.0],
                );
                for f_i in 0..6 {
                    let a = f_i as f32 * std::f32::consts::TAU / 6.0;
                    let c_base = p1 + (bud_u * a.cos() + bud_v * a.sin()) * (apr_r * 0.72);
                    let c_tip = p1
                        + bud_dir * (0.34 * bg.clamp(0.35, 1.0))
                        + (bud_u * (a + 0.55).cos() + bud_v * (a + 0.55).sin()) * (apr_r * 0.34);
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        c_base,
                        c_tip,
                        0.024,
                        apr_col,
                        [5.0, 0.25, 0.45, 0.0],
                    );
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::InnerMembraneComplexGlideosome,
                center: Vec3::new(0.3, 1.2, 1.1),
                radius_um: 1.1,
                speed_um_s: 0.0,
                extra_note: format!(
                    "Twin Endodyogeny Daughter Buds & Conoids ({:.0}%)",
                    bg * 100.0
                ),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::InnerMembraneComplexGlideosome,
                world_pos: Vec3::new(0.0, 2.5, 1.15),
                label: "Endodyogeny Daughter IMC",
            });
        }
        if vis.is_visible(OrganelleKind::Mitochondrion) {
            let mito_col = OrganelleKind::Mitochondrion.rgba_f32();
            for s_i in 0..28 {
                let a0 = s_i as f32 * std::f32::consts::TAU / 28.0;
                let a1 = (s_i + 1) as f32 * std::f32::consts::TAU / 28.0;
                let p0 = Vec3::new(6.8 * a0.cos(), 1.15 + 1.45 * a0.sin(), 1.75 * (a0 * 2.0).sin() * 0.5);
                let p1 = Vec3::new(6.8 * a1.cos(), 1.15 + 1.45 * a1.sin(), 1.75 * (a1 * 2.0).sin() * 0.5);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    p0,
                    p1,
                    0.13,
                    mito_col,
                    [5.0, 0.30, 0.25, 1.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::Mitochondrion,
                center: Vec3::new(6.8, 1.15, 0.0),
                radius_um: 0.6,
                speed_um_s: 0.0,
                extra_note: format!(
                    "Single Peripheral Lasso Mitochondrion | Matrix pH {:.2} | dPsi {:.0} mV{}",
                    world.mean_mito_matrix_ph,
                    world.mean_mito_delta_psi_mv,
                    if world.params.cccp_uncoupler_active { " (CCCP Uncoupled)" } else { "" }
                ),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::Mitochondrion,
                world_pos: Vec3::new(-4.8, 0.2, 0.0),
                label: "Lasso Mito",
            });
        }
    }

    // 11. Ciliate (*Paramecium caudatum*) Specialized Anatomy
    if ct == CellType::CiliateParamecium {
        if vis.is_visible(OrganelleKind::CiliaMetachronalKineties) {
            let cil_col = OrganelleKind::CiliaMetachronalKineties.rgba_f32();
            let beat_sign = if world.params.turgor_pressure_mpa > 0.78 { 1.0_f32 } else { -1.0_f32 };
            let beat_amp = if world.cycle.furrow_inhibitor_active {
                0.04
            } else if m.motility_active {
                0.54
            } else {
                0.38
            };
            let beat_freq = if m.motility_active && !world.cycle.furrow_inhibitor_active {
                16.5
            } else {
                8.5
            };
            for row in 0..20 {
                let th = row as f32 * std::f32::consts::TAU / 20.0;
                let (st, ct_ang) = th.sin_cos();
                let n_out = Vec3::new(0.0, ct_ang, st);
                for seg in 0..22 {
                    let u = -0.90 + 1.80 * (seg as f32 / 21.0);
                    let x = u * m.half_axis_x_um;
                    let r = paramecium_radius_at_x_theta(x, th, m);
                    let base = Vec3::new(x, r * ct_ang, r * st);
                    let wave = (x * 0.65 + th * 2.0 - world.sim_time_s as f32 * beat_freq).sin();
                    let mid = base + n_out * 0.45 + Vec3::X * (beat_sign * beat_amp * 0.35 * wave);
                    let tip = base + n_out * 0.85 + Vec3::X * (beat_sign * beat_amp * wave);
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        base,
                        mid,
                        0.025,
                        cil_col,
                        [5.0, 0.25, 0.30, 0.0],
                    );
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        mid,
                        tip,
                        0.020,
                        cil_col,
                        [5.0, 0.25, 0.30, 0.0],
                    );
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::CiliaMetachronalKineties,
                center: Vec3::new(0.0, m.radius_yz_um + 0.8, 0.0),
                radius_um: 1.0,
                speed_um_s: 0.0,
                extra_note: "Metachronal 9+2 Cilia Waves (~31.4 Hz somatic / 35.5 Hz oral)".to_string(),
            });
        }
        if vis.is_visible(OrganelleKind::PellicleAlveoliTrichocysts) {
            let tri_col = OrganelleKind::PellicleAlveoliTrichocysts.rgba_f32();
            let discharged = world.cycle.furrow_inhibitor_active;
            for k in 0..32 {
                let u = -0.82 + 1.64 * (k as f32 / 31.0);
                let th = k as f32 * golden;
                let x = u * m.half_axis_x_um;
                let r = paramecium_radius_at_x_theta(x, th, m);
                let dir = Vec3::new(0.0, th.cos(), th.sin());
                let p_in = Vec3::new(x, 0.0, 0.0) + dir * (r - 0.38);
                let fired = discharged && k % 2 == 0;
                let p_out = Vec3::new(x, 0.0, 0.0) + dir * (if fired { r + 2.1 } else { r - 0.03 });
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    p_in,
                    p_out,
                    0.042,
                    tri_col,
                    [5.0, 0.25, 0.30, 0.0],
                );
                if fired {
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        p_out,
                        Vec3::splat(0.068),
                        Quat::IDENTITY,
                        [0.95, 0.88, 0.72, 1.0],
                        [5.0, 0.22, 0.45, 0.0],
                    );
                }
            }
        }
        if vis.is_visible(OrganelleKind::OralGrooveCytopharynxCytoproct) {
            let oral_col = OrganelleKind::OralGrooveCytopharynxCytoproct.rgba_f32();
            let g_start = Vec3::new(5.8, -1.95, 1.05);
            let g_ctrl = Vec3::new(2.4, -2.05, 1.25);
            let g_end = Vec3::new(-0.85, -1.35, 0.72);
            let mut sheath_col = oral_col;
            sheath_col[3] = 0.55;
            push_curved_branch(
                &mut out.translucent_capsules,
                g_start,
                g_ctrl,
                g_end,
                0.28,
                0.14,
                6,
                sheath_col,
                [5.0, 0.36, 0.42, 0.0],
            );
            push_curved_branch(
                &mut out.opaque_capsules,
                g_start,
                g_ctrl,
                g_end,
                0.10,
                0.055,
                6,
                oral_col,
                [5.0, 0.35, 0.30, 0.0],
            );
            let membranelle_col = OrganelleKind::CiliaMetachronalKineties.rgba_f32();
            let kinetosome_col = [0.86, 0.72, 0.40, 1.0];
            for m_i in 0..10 {
                let t = 0.08 + (m_i as f32 / 9.0) * 0.84;
                let omt = 1.0 - t;
                let pt = g_start * (omt * omt) + g_ctrl * (2.0 * omt * t) + g_end * (t * t);
                let wave = (t * 8.0 - world.sim_time_s as f32 * 9.5).sin();
                let tip = pt + Vec3::new(-0.18 * wave, -0.34, 0.22);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    pt,
                    tip,
                    0.020,
                    membranelle_col,
                    [5.0, 0.25, 0.30, 0.0],
                );
                if m_i % 2 == 0 {
                    push_torus_inst(
                        &mut out.opaque_tori,
                        pt,
                        Vec3::new(0.0, -1.0, 0.35),
                        0.13,
                        0.042,
                        kinetosome_col,
                        [5.0, 0.28, 0.42, 0.0],
                    );
                }
            }
            // Nascent budding food vacuole + ingested bacterial granules at cytostome terminus
            let fv_center = g_end + Vec3::new(-0.45, 0.15, -0.15);
            push_sphere_inst(
                &mut out.translucent_spheres,
                fv_center,
                Vec3::splat(0.50),
                Quat::IDENTITY,
                [0.76, 0.62, 0.44, 0.44],
                [5.0, 0.40, 0.56, 0.0],
            );
            for b_i in 0..3usize {
                let off = Vec3::new(
                    (b_i as f32 - 1.0) * 0.15,
                    ((b_i * 2) as f32 - 1.5) * 0.08,
                    (b_i as f32 - 1.0) * 0.10,
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    fv_center + off,
                    Vec3::splat(0.11),
                    Quat::IDENTITY,
                    [0.48, 0.68, 0.40, 1.0],
                    [5.0, 0.30, 0.28, 0.0],
                );
            }
            let cytoproct = Vec3::new(-7.4, -2.55, 0.45);
            push_torus_inst(
                &mut out.opaque_tori,
                cytoproct,
                Vec3::new(-0.2, -1.0, 0.2),
                0.24,
                0.10,
                oral_col,
                [5.0, 0.30, 0.35, 0.0],
            );
            out.pickables.push(PickableBody {
                kind: OrganelleKind::OralGrooveCytopharynxCytoproct,
                center: Vec3::new(-0.85, -1.35, 0.72),
                radius_um: 0.7,
                speed_um_s: 0.0,
                extra_note: "Ventral Oral Groove & Buccal Cytopharynx (35.5 Hz)".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::OralGrooveCytopharynxCytoproct,
                world_pos: Vec3::new(2.8, -2.2, 1.1),
                label: "Oral Groove",
            });
        }
        if vis.is_visible(OrganelleKind::ContractileVacuoleSpongiome) {
            let mut cv_col = OrganelleKind::ContractileVacuoleSpongiome.rgba_f32();
            cv_col[3] = 0.56;
            for (idx, &cx) in [6.2_f32, -6.0].iter().enumerate() {
                let phase = ((world.sim_time_s as f32 * 0.35 + idx as f32 * 0.5) % 1.0 + 1.0) % 1.0;
                let bladder_r = 0.28 + 0.58 * (phase * std::f32::consts::PI).sin();
                let center = Vec3::new(cx, 1.80, -0.35);
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    center,
                    Vec3::splat(bladder_r),
                    Quat::IDENTITY,
                    cv_col,
                    [5.0, 0.45, 0.70, 0.0],
                );
                let canal_len = 1.65 - 0.50 * bladder_r;
                for c_i in 0..7 {
                    let a = c_i as f32 * std::f32::consts::TAU / 7.0;
                    let dir = Vec3::new(a.cos(), 0.15 * a.sin(), a.sin()).normalize_or_zero();
                    let lat = dir.cross(Vec3::Y).normalize_or(Vec3::Z);
                    let p0 = center + dir * (bladder_r * 0.72);
                    let p1 = center + dir * (bladder_r * 0.72 + canal_len);
                    let ctrl = p0.lerp(p1, 0.48)
                        + lat * (0.24 * if c_i % 2 == 0 { 1.0 } else { -1.0 });
                    let bulb_rot = Quat::from_rotation_arc(Vec3::X, dir);
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        p0 + dir * 0.18,
                        Vec3::new(0.22, 0.15, 0.15),
                        bulb_rot,
                        cv_col,
                        [5.0, 0.42, 0.65, 0.0],
                    );
                    push_curved_branch(
                        &mut out.translucent_capsules,
                        p0,
                        ctrl,
                        p1,
                        0.13,
                        0.032,
                        4,
                        cv_col,
                        [5.0, 0.35, 0.55, 0.0],
                    );
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ContractileVacuoleSpongiome,
                center: Vec3::new(6.2, 1.80, -0.35),
                radius_um: 1.0,
                speed_um_s: 0.0,
                extra_note: "Twin Star Contractile Vacuoles & 7 Radial Canals".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ContractileVacuoleSpongiome,
                world_pos: Vec3::new(6.2, 2.9, -0.35),
                label: "Star CVC",
            });
        }
        if vis.is_visible(OrganelleKind::GermlineMicronucleus) {
            let mic_col = OrganelleKind::GermlineMicronucleus.rgba_f32();
            if m.twin_daughter_nuclei || m.paramecium_mic_spindle > 0.25 {
                let sep = if m.twin_daughter_nuclei {
                    (m.half_axis_x_um * 0.42).max(4.4)
                } else {
                    5.2 * m.paramecium_mic_spindle
                };
                for sx in [-sep, sep] {
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        Vec3::new(sx, -0.45, 0.35),
                        Vec3::splat(0.45),
                        Quat::IDENTITY,
                        mic_col,
                        [5.0, 0.32, 0.35, 0.0],
                    );
                }
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::GermlineMicronucleus,
                    center: Vec3::new(sep, -0.45, 0.35),
                    radius_um: 0.55,
                    speed_um_s: 0.0,
                    extra_note: "Diploid Germline Micronucleus (2n, Closed Mitosis)".to_string(),
                });
            } else {
                let mp = Vec3::new(0.55, -0.65, 0.45);
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    mp,
                    Vec3::splat(0.48),
                    Quat::IDENTITY,
                    mic_col,
                    [5.0, 0.32, 0.35, 0.0],
                );
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::GermlineMicronucleus,
                    center: mp,
                    radius_um: 0.55,
                    speed_um_s: 0.0,
                    extra_note: "Diploid Germline Micronucleus (2n)".to_string(),
                });
            }
        }
    }

    // 12. Mammalian Multipolar Neuron Anatomy
    if ct == CellType::MammalianNeuron && m.neuron_outgrowth > 0.12 {
        let out_g = m.neuron_outgrowth;
        if vis.is_visible(OrganelleKind::DendritesAndSpines) {
            let d_col = OrganelleKind::DendritesAndSpines.rgba_f32();
            let sp_col = [0.64, 0.69, 0.88, 1.0];
            let d_mat = [5.0, 0.35, 0.28, 0.0];
            let bezier_pt = |a: Vec3, ctrl: Vec3, b: Vec3, t: f32| -> Vec3 {
                let omt = 1.0 - t;
                a * (omt * omt) + ctrl * (2.0 * omt * t) + b * (t * t)
            };
            let lateral_ctrl = |a: Vec3, b: Vec3, bow: f32| -> Vec3 {
                let d = b - a;
                let perp = d.cross(Vec3::Y).normalize_or(d.cross(Vec3::Z).normalize_or(Vec3::Y));
                (a + b) * 0.5 + perp * bow
            };
            for (d_idx, tree) in neuron_dendrite_trees(out_g).into_iter().enumerate() {
                let bow_sign = if d_idx % 2 == 0 { 1.0 } else { -1.0 };
                let c_prim = lateral_ctrl(tree.root, tree.fork, 0.18 * bow_sign);
                let c_a = lateral_ctrl(tree.fork, tree.tip_a, 0.20 * bow_sign);
                let c_b = lateral_ctrl(tree.fork, tree.tip_b, -0.18 * bow_sign);
                let c_sub = lateral_ctrl(tree.tip_a, tree.sub_tip, 0.14 * bow_sign);

                push_curved_branch(&mut out.opaque_capsules, tree.root, c_prim, tree.fork, 0.25, 0.16, 5, d_col, d_mat);
                push_sphere_inst(&mut out.opaque_spheres, tree.fork, Vec3::splat(0.165), Quat::IDENTITY, d_col, d_mat);
                push_curved_branch(&mut out.opaque_capsules, tree.fork, c_a, tree.tip_a, 0.15, 0.095, 5, d_col, d_mat);
                push_sphere_inst(&mut out.opaque_spheres, tree.tip_a, Vec3::splat(0.095), Quat::IDENTITY, d_col, d_mat);
                push_curved_branch(&mut out.opaque_capsules, tree.fork, c_b, tree.tip_b, 0.13, 0.08, 5, d_col, d_mat);
                push_curved_branch(&mut out.opaque_capsules, tree.tip_a, c_sub, tree.sub_tip, 0.085, 0.052, 5, d_col, d_mat);

                // Attached mushroom dendritic spines along the curved Bezier branches + PSD-95 tip dot
                for (branch_a, ctrl, branch_b, br_r) in [
                    (tree.fork, c_a, tree.tip_a, 0.12),
                    (tree.fork, c_b, tree.tip_b, 0.105),
                ] {
                    for sp_i in 1..=3 {
                        let t = sp_i as f32 / 3.5;
                        let base = bezier_pt(branch_a, ctrl, branch_b, t);
                        let tan = (bezier_pt(branch_a, ctrl, branch_b, (t + 0.05).min(1.0)) - base).normalize_or_zero();
                        let ortho = tan.cross(Vec3::Z).normalize_or_zero();
                        let perp = if ortho.length_squared() > 1e-4 { ortho } else { Vec3::Y };
                        let sign = if sp_i % 2 == 0 { 1.0 } else { -1.0 };
                        let neck_base = base + perp * (br_r * 0.8 * sign);
                        let head_pos = neck_base + perp * (0.20 * out_g * sign);
                        push_capsule_inst(&mut out.opaque_capsules, neck_base, head_pos, 0.032, sp_col, [5.0, 0.30, 0.30, 0.0]);
                        push_sphere_inst(&mut out.opaque_spheres, head_pos, Vec3::splat(0.088 * out_g), Quat::IDENTITY, sp_col, [5.0, 0.30, 0.35, 0.0]);
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            head_pos + perp * (0.068 * out_g * sign),
                            Vec3::splat(0.045 * out_g),
                            Quat::IDENTITY,
                            [0.96, 0.78, 0.36, 1.0],
                            [5.0, 0.25, 0.45, 0.0],
                        );
                    }
                }

                if d_idx == 0 {
                    out.pickables.push(PickableBody {
                        kind: OrganelleKind::DendritesAndSpines,
                        center: bezier_pt(tree.root, c_prim, tree.fork, 0.5),
                        radius_um: 0.7,
                        speed_um_s: 0.0,
                        extra_note: "Bifurcating Curved Dendritic Arbor & Mushroom Spines".to_string(),
                    });
                }
            }
        }
        if vis.is_visible(OrganelleKind::MyelinInternodeSheath) && out_g > 0.45 {
            out.pickables.push(PickableBody {
                kind: OrganelleKind::MyelinInternodeSheath,
                center: Vec3::new(8.45 * out_g, 0.0, 0.0),
                radius_um: 1.15,
                speed_um_s: 0.0,
                extra_note: "Multilamellar Paranodal-Beveled Myelin Internode (MBP / PLP1)".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::MyelinInternodeSheath,
                world_pos: Vec3::new(8.45 * out_g, 1.5, 0.0),
                label: "Myelin Internode",
            });
        }
        if vis.is_visible(OrganelleKind::AxonInitialSegmentRanvier) {
            let ais_col = OrganelleKind::AxonInitialSegmentRanvier.rgba_f32();
            // Flush Ankyrin-G / Nav1.6 membrane collars (AIS + Nodes of Ranvier)
            for (idx, &nx) in [2.3_f32 * out_g, 6.80 * out_g, 10.10 * out_g].iter().enumerate() {
                let ring_count = if idx == 0 { 3 } else { 1 };
                for sub in 0..ring_count {
                    let rx = nx + (sub as f32 - 1.0) * 0.22 * if idx == 0 { 1.0 } else { 0.0 };
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(rx, 0.0, 0.0),
                        Vec3::X,
                        0.79,
                        0.048,
                        20,
                        ais_col,
                        [5.0, 0.28, 0.50, 0.0],
                    );
                }
            }
            if !world.cycle.furrow_inhibitor_active && world.params.turgor_pressure_mpa > 0.04 {
                let ap_phase = ((world.sim_time_s as f32
                    * (0.8 + 1.6 * world.params.turgor_pressure_mpa))
                    % 1.0
                    + 1.0)
                    % 1.0;
                let ap_x = (1.8 + 13.2 * ap_phase) * out_g;
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    Vec3::new(ap_x, 0.0, 0.0),
                    Vec3::splat(1.18),
                    Quat::IDENTITY,
                    [0.92, 0.85, 0.52, 0.48],
                    [5.0, 0.50, 0.85, 0.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::AxonInitialSegmentRanvier,
                center: Vec3::new(2.4 * out_g, 0.0, 0.0),
                radius_um: 0.90,
                speed_um_s: 0.0,
                extra_note: if world.cycle.furrow_inhibitor_active {
                    "Nav1.6 AIS & Nodes of Ranvier (TTX BLOCKED)".to_string()
                } else {
                    "Nav1.6 / Ankyrin-G AIS & Saltatory Nodes of Ranvier".to_string()
                },
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::AxonInitialSegmentRanvier,
                world_pos: Vec3::new(2.4 * out_g, 1.35, 0.0),
                label: "AIS (Ankyrin-G)",
            });
        }
        if vis.is_visible(OrganelleKind::SynapticBoutonsVesicles) {
            let syn_col = OrganelleKind::SynapticBoutonsVesicles.rgba_f32();
            for (b_i, &(bx, by, bz)) in [
                (15.2_f32, 1.65, -0.85),
                (15.4, -1.45, 0.75),
                (15.0, 0.15, 1.75),
            ]
            .iter()
            .enumerate()
            {
                let b_pos = Vec3::new(bx * out_g, by * out_g, bz * out_g);
                let branch_start = Vec3::new(13.2 * out_g, 0.0, 0.0);
                let branch_ctrl = branch_start.lerp(b_pos, 0.45)
                    + Vec3::new(0.0, by * 0.22 * out_g, -bz * 0.18 * out_g);
                push_curved_branch(
                    &mut out.opaque_capsules,
                    branch_start,
                    branch_ctrl,
                    b_pos,
                    0.16 * out_g,
                    0.10 * out_g,
                    4,
                    syn_col,
                    [5.0, 0.32, 0.32, 0.0],
                );
                let out_dir = (b_pos - branch_ctrl).normalize_or_zero();
                let rot = Quat::from_rotation_arc(Vec3::X, out_dir);
                let mut syn_shell = syn_col;
                syn_shell[3] = 0.44;
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    b_pos,
                    Vec3::new(0.58 * out_g, 0.42 * out_g, 0.42 * out_g),
                    rot,
                    syn_shell,
                    [5.0, 0.38, 0.50, 0.0],
                );
                let u_ax = out_dir.cross(Vec3::Y).normalize_or(Vec3::Z);
                let v_ax = out_dir.cross(u_ax).normalize_or_zero();
                for v_i in 0..8 {
                    let va = v_i as f32 * std::f32::consts::TAU / 8.0;
                    let ring_r = if v_i < 4 { 0.14 } else { 0.24 };
                    let az_pos = b_pos
                        + out_dir * (0.14 * out_g)
                        + u_ax * (ring_r * out_g * va.cos())
                        + v_ax * (ring_r * out_g * va.sin());
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        az_pos,
                        Vec3::splat(0.068),
                        Quat::IDENTITY,
                        [0.92, 0.82, 0.42, 1.0],
                        [5.0, 0.25, 0.45, 0.0],
                    );
                }
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    b_pos + out_dir * (0.34 * out_g),
                    out_dir,
                    0.28 * out_g,
                    0.022 * out_g,
                    14,
                    [0.95, 0.78, 0.36, 1.0],
                    [5.0, 0.25, 0.45, 0.0],
                );
                // Subtle Postsynaptic Density (PSD) apposition cap across the 20 nm cleft
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    b_pos + out_dir * (0.64 * out_g),
                    Vec3::new(0.14 * out_g, 0.40 * out_g, 0.40 * out_g),
                    rot,
                    [0.54, 0.72, 0.86, 0.38],
                    [5.0, 0.40, 0.65, 0.0],
                );
                if b_i == 0 {
                    out.pickables.push(PickableBody {
                        kind: OrganelleKind::SynapticBoutonsVesicles,
                        center: b_pos,
                        radius_um: 0.75,
                        speed_um_s: 0.0,
                        extra_note: "Presynaptic Bouton & 42 nm VGLUT Vesicles".to_string(),
                    });
                }
            }
        }
    }

    // 13. Amoeba proteus Contractile Vacuole & Radial Spongiome
    if ct == CellType::ProtistAmoebaProteus && vis.is_visible(OrganelleKind::ContractileVacuoleSpongiome) {
        let mut cv_col = OrganelleKind::ContractileVacuoleSpongiome.rgba_f32();
        cv_col[3] = 0.52;
        let cv_phase = ((world.sim_time_s as f32
            * 0.28
            * (0.35 + 0.65 * world.params.turgor_pressure_mpa))
            % 1.0
            + 1.0)
            % 1.0;
        let diastole = if cv_phase < 0.80 {
            0.38 + 0.62 * (cv_phase / 0.80)
        } else {
            1.0 - 0.62 * ((cv_phase - 0.80) / 0.20)
        };
        let raw_cv = if m.twin_daughter_nuclei {
            Vec3::new(-1.8, 0.0, -0.75)
        } else {
            Vec3::new(-2.8, 0.0, -0.8)
        };
        let (cv_col, cv_mat) = highlight_if_selected(
            OrganelleKind::ContractileVacuoleSpongiome,
            selected_kind,
            cv_col,
            [5.0, 0.45, 0.72, 0.0],
        );
        let (h_top, h_bot) = amoeba_vertical_half_heights(0.35, m);
        let local_y_half = 0.5 * (h_top + h_bot);
        let cv_r = (0.88 * diastole).min(local_y_half * 0.72);
        let cv_c = clamp_point_inside_cell_fast(raw_cv, m, amoeba_lobes, amoeba_lut, cv_r + 0.24);
        push_sphere_inst(
            &mut out.translucent_spheres,
            cv_c,
            Vec3::splat(cv_r),
            Quat::IDENTITY,
            cv_col,
            cv_mat,
        );
        for ray_i in 0..8 {
            let ang = ray_i as f32 * std::f32::consts::TAU / 8.0;
            let dir = Vec3::new(ang.cos(), 0.14 * (ang * 2.0).sin(), ang.sin()).normalize_or_zero();
            let p0 = cv_c + dir * (cv_r + 0.04);
            let p1 = clamp_point_inside_cell_fast(
                cv_c + dir * (cv_r + 0.65),
                m,
                amoeba_lobes,
                amoeba_lut,
                0.20,
            );
            push_capsule_inst(
                &mut out.translucent_capsules,
                p0,
                p1,
                0.068,
                cv_col,
                [5.0, 0.35, 0.50, 0.0],
            );
        }
        out.pickables.push(PickableBody {
            kind: OrganelleKind::ContractileVacuoleSpongiome,
            center: cv_c,
            radius_um: cv_r.max(0.8),
            speed_um_s: 0.0,
            extra_note: format!(
                "Osmoregulatory Contractile Vacuole ({:.0}% diastole)",
                diastole * 100.0
            ),
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::ContractileVacuoleSpongiome,
            world_pos: cv_c + Vec3::Y * (cv_r + 0.45),
            label: "Contractile Vacuole",
        });
    }

    // 14. Budding Yeast Chitin Bud Scars & Septin Neck Collar / Primary Septum
    if ct == CellType::FungalBuddingYeast {
        if vis.is_visible(OrganelleKind::FungalCellWallBudScars) {
            for (i, &(sx, sy, sz)) in [(-9.6_f32, 2.5, -2.0), (-8.2, -4.5, -1.8), (-6.0, 4.8, -2.6)]
                .iter()
                .enumerate()
            {
                let c = Vec3::new(sx, sy, sz);
                let n = (c - Vec3::new(-3.8, 0.0, 0.0)).normalize_or_zero();
                push_torus_inst(
                    &mut out.opaque_tori,
                    c,
                    n,
                    0.56,
                    0.18,
                    [0.74, 0.54, 0.32, 1.0],
                    [5.0, 0.28, 0.35, 0.0],
                );
                if i == 0 {
                    out.pickables.push(PickableBody {
                        kind: OrganelleKind::FungalCellWallBudScars,
                        center: c,
                        radius_um: 0.75,
                        speed_um_s: 0.0,
                        extra_note: "Chitin Crater Bud Scar (70 nm Glucan/Mannan Wall)".to_string(),
                    });
                }
            }
        }
        if vis.is_visible(OrganelleKind::SeptinNeckPrimarySeptum) && m.yeast_septin_collar > 0.05 {
            let sep_col = OrganelleKind::SeptinNeckPrimarySeptum.rgba_f32();
            let neck_r = 1.85;
            for dx_ring in [-0.24_f32, 0.24] {
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(m.yeast_neck_x_um + dx_ring, 0.0, 0.0),
                    Vec3::X,
                    neck_r,
                    0.075,
                    24,
                    sep_col,
                    [5.0, 0.28, 0.45, 0.0],
                );
            }
            if m.yeast_primary_septum > 0.05 {
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    Vec3::new(m.yeast_neck_x_um, 0.0, 0.0),
                    Vec3::new(
                        0.18,
                        neck_r * m.yeast_primary_septum * 0.90,
                        neck_r * m.yeast_primary_septum * 0.90,
                    ),
                    Quat::IDENTITY,
                    [0.82, 0.66, 0.34, 1.0],
                    [5.0, 0.30, 0.38, 0.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::SeptinNeckPrimarySeptum,
                center: Vec3::new(m.yeast_neck_x_um, neck_r, 0.0),
                radius_um: 0.85,
                speed_um_s: 0.0,
                extra_note: format!(
                    "Cdc3/10/11/12 Septin Collar | Chitin Septum {:.0}%",
                    m.yeast_primary_septum * 100.0
                ),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::SeptinNeckPrimarySeptum,
                world_pos: Vec3::new(m.yeast_neck_x_um, neck_r + 0.5, 0.0),
                label: "Septin Collar",
            });
        }
        if vis.is_visible(OrganelleKind::Mitochondrion)
            && m.yeast_bud_growth > 0.35
            && m.yeast_primary_septum < 0.75
        {
            // Myo2p actin-cable mitochondrial inheritance crossing the septin bud neck
            let phase = 0.5 + 0.5 * (world.sim_time_s as f32 * 0.7).sin();
            let mx = m.yeast_neck_x_um - 0.35
                + (0.65 + 1.35 * m.yeast_bud_growth) * (0.45 + 0.55 * phase);
            let my = 0.42 * (phase * std::f32::consts::PI).sin();
            let mz = -0.35;
            let mito_pos = Vec3::new(mx, my, mz);
            push_sphere_inst(
                &mut out.opaque_mitos,
                mito_pos,
                Vec3::new(0.92, 0.34, 0.34),
                Quat::from_rotation_z(0.14),
                OrganelleKind::Mitochondrion.rgba_f32(),
                [5.0, 0.30, 0.85, 1.0],
            );
            push_sphere_inst(
                &mut out.opaque_spheres,
                mito_pos + Vec3::new(0.88, 0.12, 0.0),
                Vec3::splat(0.12),
                Quat::IDENTITY,
                [0.96, 0.80, 0.32, 1.0],
                [5.0, 0.25, 0.55, 0.0],
            );
        }
    }

    // 14b. Immune Cell Lineage Subtype Receptors, Veils, Phagocytic Cups, Immunological Synapses, NETs & IgG Secretion
    if ct == CellType::ImmuneLeukocyte {
        let sub = m.immune_subtype;
        let cue = world.params.turgor_pressure_mpa;
        let t_s = world.sim_time_s as f32;
        let [ar, ag, ab] = sub.accent_rgb();
        let sub_col = [ar as f32 / 255.0, ag as f32 / 255.0, ab as f32 / 255.0, 1.0];
        let mut sub_veil = sub_col;
        sub_veil[3] = 0.48;
        let surf_pt = |dir_u: Vec3, scale_r: f32| -> Vec3 {
            let d = dir_u.normalize_or(Vec3::X);
            Vec3::new(
                d.x * m.half_axis_x_um * scale_r,
                d.y * m.radius_yz_um * scale_r,
                d.z * m.radius_yz_um * scale_r,
            )
        };
        let in_cutaway_gap = |p: Vec3| -> bool {
            match vis.cutaway_mode {
                CutawayMode::EquatorialWedge => p.y > -0.10 && p.z > 0.0,
                CutawayMode::CoronalHalf => p.z > 0.0,
                CutawayMode::InteractiveZSlice => p.z > vis.slice_z_um,
                CutawayMode::IntactCell => false,
            }
        };
        let push_y_antibody = |out_caps: &mut Vec<GpuInstanceRaw>, origin: Vec3, dir: Vec3, scale_f: f32, col: [f32; 4]| {
            let n = dir.normalize_or(Vec3::X);
            let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
            let perp = n.cross(ref_v).normalize_or_zero();
            let fork = origin + n * (0.42 * scale_f);
            let fab_l = fork + (n * 0.65 + perp * 0.65).normalize_or_zero() * (0.34 * scale_f);
            let fab_r = fork + (n * 0.65 - perp * 0.65).normalize_or_zero() * (0.34 * scale_f);
            push_capsule_inst(out_caps, origin, fork, 0.042 * scale_f, col, [5.0, 0.25, 0.50, 0.0]);
            push_capsule_inst(out_caps, fork, fab_l, 0.036 * scale_f, col, [5.0, 0.25, 0.50, 0.0]);
            push_capsule_inst(out_caps, fork, fab_r, 0.036 * scale_f, col, [5.0, 0.25, 0.50, 0.0]);
        };

        match sub {
            ImmuneCellSubtype::DendriticCell => {
                // 14 graceful curved tapering dendritic processes with secondary sub-veils,
                // dual translucent membrane veil skirts, and flush-mounted MHC-II/CD80 studs
                for v_i in 0..14 {
                    let y = 1.0 - 2.0 * (v_i as f32 + 0.5) / 14.0;
                    let r = (1.0 - y * y).max(0.0).sqrt();
                    let th = v_i as f32 * golden;
                    let dir = Vec3::new(r * th.cos(), y, r * th.sin()).normalize_or_zero();
                    let p0 = surf_pt(dir, 0.94);
                    if in_cutaway_gap(p0) {
                        continue;
                    }
                    let wave = (t_s * 1.8 + v_i as f32 * 0.9).sin() * 0.38;
                    let perp = dir.cross(Vec3::Y).normalize_or(Vec3::Z);
                    let perp2 = dir.cross(perp).normalize_or(Vec3::Y);
                    let ctrl = p0 + dir * 1.48 + perp * (0.58 + wave * 0.35);
                    let tip = p0 + dir * 3.25 + perp * (0.24 + wave) + perp2 * 0.30;
                    push_curved_branch(
                        &mut out.translucent_capsules,
                        p0,
                        ctrl,
                        tip,
                        0.28,
                        0.055,
                        5,
                        sub_veil,
                        [5.0, 0.42, 0.60, 0.0],
                    );
                    let fork_base = eval_quad_bezier(p0, ctrl, tip, 0.46);
                    let fork_ctrl = fork_base + dir * 0.78 - perp * 0.46;
                    let fork_tip = fork_base + dir * 1.62 - perp * 0.86 + perp2 * 0.24;
                    push_curved_branch(
                        &mut out.translucent_capsules,
                        fork_base,
                        fork_ctrl,
                        fork_tip,
                        0.16,
                        0.042,
                        4,
                        sub_veil,
                        [5.0, 0.42, 0.60, 0.0],
                    );
                    // Broad dual-sheet translucent membrane veil spanning the trunk and Y-fork
                    let main_mid = eval_quad_bezier(p0, ctrl, tip, 0.74);
                    let fork_mid = eval_quad_bezier(fork_base, fork_ctrl, fork_tip, 0.64);
                    let veil_c = (main_mid + fork_mid + fork_base) / 3.0;
                    let u_veil = (main_mid - fork_base).normalize_or(dir);
                    let v_raw = fork_mid - main_mid;
                    let w_veil = u_veil.cross(v_raw).normalize_or(perp2);
                    let v_veil = w_veil.cross(u_veil).normalize_or(perp);
                    let veil_rot = Quat::from_mat3(&glam::Mat3::from_cols(u_veil, v_veil, w_veil));
                    let veil_len = (main_mid - fork_base).length().max(0.55) * 0.68;
                    let veil_span = (v_raw.length() * 0.68).max(0.36);
                    let mut veil_sheet_col = sub_veil;
                    veil_sheet_col[3] = 0.30;
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        veil_c,
                        Vec3::new(veil_len, veil_span, 0.055),
                        veil_rot,
                        veil_sheet_col,
                        [5.0, 0.45, 0.68, 0.0],
                    );
                    let skirt_c = p0.lerp(fork_base, 0.52) + perp * 0.16;
                    let skirt_rot = Quat::from_mat3(&glam::Mat3::from_cols(dir, perp, perp2));
                    let mut skirt_col = sub_veil;
                    skirt_col[3] = 0.24;
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        skirt_c,
                        Vec3::new(0.92, 0.44, 0.055),
                        skirt_rot,
                        skirt_col,
                        [5.0, 0.45, 0.68, 0.0],
                    );
                    for (stud_pos, stud_r) in [
                        (eval_quad_bezier(p0, ctrl, tip, 0.42), 0.105_f32),
                        (eval_quad_bezier(p0, ctrl, tip, 0.84), 0.090),
                        (eval_quad_bezier(fork_base, fork_ctrl, fork_tip, 0.76), 0.085),
                    ] {
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            stud_pos,
                            Vec3::splat(stud_r),
                            Quat::IDENTITY,
                            [0.95, 0.78, 0.34, 1.0],
                            [5.0, 0.25, 0.55, 0.0],
                        );
                    }
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: Vec3::new(0.0, m.radius_yz_um + 3.4, 0.0),
                    label: "Dendritic Veils & MHC-II",
                });
            }
            ImmuneCellSubtype::Macrophage | ImmuneCellSubtype::MonocyteProgenitor => {
                // Curved embracing actin phagocytic cup + engulfed bacillus bacterium with pili & flagellum
                let cup_x = m.half_axis_x_um * 0.962;
                let max_mem_r = cell_transverse_radius_at_x(cup_x, m.half_axis_x_um, m.radius_yz_um, m.furrow_pinch);
                let raw_cup_r: f32 = if sub == ImmuneCellSubtype::Macrophage { 2.25 } else { 1.60 };
                let cup_r = raw_cup_r.min((max_mem_r * 0.94).max(0.85));
                push_ring_capsules(&mut out.translucent_capsules, Vec3::new(cup_x, 0.0, 0.0), Vec3::X, cup_r, 0.22, 18, sub_veil, [5.0, 0.40, 0.55, 0.0]);
                for f_i in 0..10 {
                    let a = f_i as f32 * std::f32::consts::TAU / 10.0;
                    let rim = Vec3::new(cup_x, cup_r * a.cos(), cup_r * a.sin());
                    let wave = 0.25 * (t_s * 2.2 + f_i as f32).sin();
                    let reach_r = cup_r * 0.50;
                    let tip = Vec3::new(cup_x + 1.95 + wave, reach_r * a.cos(), reach_r * a.sin());
                    let ctrl = Vec3::new(cup_x + 0.98, (cup_r * 1.12) * a.cos(), (cup_r * 1.12) * a.sin());
                    push_curved_branch(
                        &mut out.translucent_capsules,
                        rim,
                        ctrl,
                        tip,
                        0.22,
                        0.08,
                        4,
                        sub_veil,
                        [5.0, 0.40, 0.55, 0.0],
                    );
                }
                if cue > 0.25 {
                    let bact_a = Vec3::new(cup_x + 1.15, 0.0, 0.0);
                    let bact_b = Vec3::new(cup_x + 2.35, 0.08, 0.04);
                    let bact_col = [0.78, 0.62, 0.26, 1.0];
                    let bact_mat = [5.0, 0.30, 0.38, 0.0];
                    push_capsule_inst(&mut out.opaque_capsules, bact_a, bact_b, 0.36, bact_col, bact_mat);
                    for o_i in 0..4usize {
                        let oa = o_i as f32 * std::f32::consts::FRAC_PI_2 + 0.35;
                        let n_dir = Vec3::new(0.0, oa.cos(), oa.sin());
                        let anchor = bact_a.lerp(bact_b, 0.22 + 0.18 * o_i as f32) + n_dir * 0.34;
                        push_y_antibody(&mut out.opaque_capsules, anchor, n_dir, 0.58, [0.84, 0.64, 0.98, 1.0]);
                        let c3b_dir = Vec3::new(0.0, (oa + 0.78).cos(), (oa + 0.78).sin());
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            bact_a.lerp(bact_b, 0.30 + 0.16 * o_i as f32) + c3b_dir * 0.37,
                            Vec3::splat(0.065),
                            Quat::IDENTITY,
                            [0.38, 0.90, 0.68, 1.0],
                            [5.0, 0.24, 0.52, 0.0],
                        );
                    }
                    for p_i in 0..6 {
                        let pa = p_i as f32 * std::f32::consts::TAU / 6.0;
                        let p_base = bact_a.lerp(bact_b, 0.2 + 0.12 * p_i as f32)
                            + Vec3::new(0.0, 0.34 * pa.cos(), 0.34 * pa.sin());
                        let p_tip = p_base + Vec3::new(0.12, 0.28 * pa.cos(), 0.28 * pa.sin());
                        push_capsule_inst(&mut out.opaque_capsules, p_base, p_tip, 0.022, [0.88, 0.76, 0.44, 1.0], bact_mat);
                    }
                    let flag_ctrl = bact_b + Vec3::new(0.75, 0.42 * (t_s * 3.0).sin(), -0.35);
                    let flag_tip = bact_b + Vec3::new(1.55, -0.30 * (t_s * 3.0).cos(), 0.32);
                    push_curved_branch(&mut out.opaque_capsules, bact_b, flag_ctrl, flag_tip, 0.032, 0.015, 4, bact_col, bact_mat);
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::FoodVacuolePhagosome,
                    world_pos: Vec3::new(cup_x + 1.4, cup_r + 0.8, 0.0),
                    label: if sub == ImmuneCellSubtype::Macrophage { "Phagocytic Cup" } else { "Monocyte Integrins" },
                });
            }
            ImmuneCellSubtype::ProBCellProgenitor | ImmuneCellSubtype::MemoryBCell => {
                // Membrane-bound Y-shaped BCR (IgM/IgD/IgG) receptors outside cutaway gap
                for r_i in 0..18 {
                    let y = 1.0 - 2.0 * (r_i as f32 + 0.5) / 18.0;
                    let r = (1.0 - y * y).max(0.0).sqrt();
                    let th = r_i as f32 * golden;
                    let dir = Vec3::new(r * th.cos(), y, r * th.sin()).normalize_or_zero();
                    let origin = surf_pt(dir, 0.99);
                    if in_cutaway_gap(origin) {
                        continue;
                    }
                    push_y_antibody(&mut out.opaque_capsules, origin, dir, 1.15, sub_col);
                    if sub == ImmuneCellSubtype::MemoryBCell && cue > 0.55 && r_i % 2 == 0 {
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            origin + dir * 0.72,
                            Vec3::splat(0.105),
                            Quat::IDENTITY,
                            [0.98, 0.58, 0.28, 1.0],
                            [5.0, 0.24, 0.52, 0.0],
                        );
                    }
                }
                if sub == ImmuneCellSubtype::MemoryBCell && cue > 0.55 {
                    let pit_pos = surf_pt(Vec3::X, 1.00);
                    push_torus_inst(
                        &mut out.opaque_tori,
                        pit_pos,
                        Vec3::X,
                        0.58,
                        0.065,
                        [0.96, 0.78, 0.36, 1.0],
                        [5.0, 0.28, 0.55, 0.0],
                    );
                    push_torus_inst(
                        &mut out.opaque_tori,
                        pit_pos - Vec3::new(0.14, 0.0, 0.0),
                        Vec3::X,
                        0.38,
                        0.055,
                        [0.68, 0.84, 0.96, 1.0],
                        [5.0, 0.30, 0.50, 0.0],
                    );
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        pit_pos - Vec3::new(0.28, 0.0, 0.0),
                        Vec3::splat(0.36),
                        Quat::IDENTITY,
                        [0.66, 0.82, 0.98, 0.42],
                        [5.0, 0.36, 0.58, 0.0],
                    );
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        pit_pos - Vec3::new(0.22, 0.0, 0.0),
                        Vec3::splat(0.13),
                        Quat::IDENTITY,
                        [0.98, 0.58, 0.28, 1.0],
                        [5.0, 0.24, 0.52, 0.0],
                    );
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: Vec3::new(m.half_axis_x_um + 0.8, 1.8, 0.0),
                    label: if sub == ImmuneCellSubtype::MemoryBCell {
                        if cue > 0.55 { "IgG Antigen Capture" } else { "Switched IgG BCRs" }
                    } else {
                        "IgM/IgD BCR Receptors"
                    },
                });
            }
            ImmuneCellSubtype::PlasmaCell => {
                // 18 secreted soluble Y-shaped IgG antibodies radiating outward into +X milieu
                let rate = 1.2 + 2.4 * cue;
                for a_i in 0..18 {
                    let phase = (((a_i as f32 / 18.0) + t_s * 0.22 * rate) % 1.0 + 1.0) % 1.0;
                    let ang = a_i as f32 * golden;
                    let dir = Vec3::new(0.75 + 0.25 * (ang.cos().abs()), 0.55 * ang.sin(), 0.55 * ang.cos()).normalize_or_zero();
                    let origin = surf_pt(dir, 1.02) + dir * (phase * 4.5);
                    push_y_antibody(&mut out.opaque_capsules, origin, dir, 0.95, [0.82, 0.62, 0.98, 1.0]);
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::RoughEr,
                    world_pos: Vec3::new(m.half_axis_x_um + 2.2, 1.2, 0.0),
                    label: "Secreted IgG Antibodies",
                });
            }
            ImmuneCellSubtype::CytotoxicTCell
            | ImmuneCellSubtype::NkCell
            | ImmuneCellSubtype::ProTCellNkProgenitor => {
                // TCR / KIR studs + bullseye pSMAC/cSMAC rings + streaming perforin + perforated target patch
                for r_i in 0..14 {
                    let y = 1.0 - 2.0 * (r_i as f32 + 0.5) / 14.0;
                    let r = (1.0 - y * y).max(0.0).sqrt();
                    let th = r_i as f32 * golden;
                    let dir = Vec3::new(r * th.cos(), y, r * th.sin()).normalize_or_zero();
                    let p0 = surf_pt(dir, 0.99);
                    if in_cutaway_gap(p0) {
                        continue;
                    }
                    push_capsule_inst(&mut out.opaque_capsules, p0, p0 + dir * 0.42, 0.045, sub_col, [5.0, 0.25, 0.45, 0.0]);
                }
                let syn_x = m.half_axis_x_um * 0.96;
                // Outer pSMAC (LFA-1 adhesion ring) & inner cSMAC (TCR/KIR signaling ring)
                push_ring_capsules(&mut out.opaque_capsules, Vec3::new(syn_x, 0.0, 0.0), Vec3::X, 1.85, 0.08, 20, [0.95, 0.48, 0.64, 1.0], [5.0, 0.22, 0.55, 0.0]);
                push_ring_capsules(&mut out.opaque_capsules, Vec3::new(syn_x + 0.08, 0.0, 0.0), Vec3::X, 0.85, 0.065, 16, [0.38, 0.86, 0.98, 1.0], [5.0, 0.22, 0.60, 0.0]);
                if !matches!(sub, ImmuneCellSubtype::ProTCellNkProgenitor) {
                    // Always render engaged viral/tumor Target Cell with full ultrastructural parity:
                    // lipid-bilayer soma (pattern_id = 5), NPC-pored nuclear envelope (pattern_id = 3),
                    // granular nucleolus (pattern_id = 7), curved Giemsa chromatin loops (pattern_id = 6),
                    // 4 cristae-patterned target mitochondria (pattern_id = 1), & LFA-1 contact collar.
                    let target_x = syn_x + 2.35;
                    let target_center = Vec3::new(target_x + 2.55, 0.0, 0.0);
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        target_center,
                        Vec3::new(3.05, 3.25, 3.25),
                        Quat::IDENTITY,
                        [0.64, 0.36, 0.44, 0.32],
                        [5.0, 0.38, 0.66, 5.0],
                    );
                    let target_nuc = target_center + Vec3::new(0.42, 0.10, -0.18);
                    let mut target_nuc_col = OrganelleKind::NucleusEnvelope.rgba_f32();
                    target_nuc_col[3] = 0.48;
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        target_nuc,
                        Vec3::splat(1.26),
                        Quat::IDENTITY,
                        target_nuc_col,
                        [5.0, 0.42, 0.56, 3.0],
                    );
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        target_nuc + Vec3::new(0.14, 0.08, -0.06),
                        Vec3::splat(0.42),
                        Quat::IDENTITY,
                        OrganelleKind::Nucleolus.rgba_f32(),
                        [5.0, 0.36, 0.44, 7.0],
                    );
                    let chrom_col = OrganelleKind::ChromatinChromosomes.rgba_f32();
                    for ch_i in 0..6usize {
                        let a0 = ch_i as f32 * std::f32::consts::TAU / 6.0 + 0.22;
                        let a1 = a0 + 0.62;
                        let a2 = a0 + 1.24;
                        let y_s = if ch_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                        let p0 = target_nuc + Vec3::new(0.76 * a0.cos(), 0.38 * y_s, 0.76 * a0.sin());
                        let ctrl = target_nuc + Vec3::new(0.92 * a1.cos(), -0.28 * y_s, 0.92 * a1.sin());
                        let p2 = target_nuc + Vec3::new(0.74 * a2.cos(), 0.24 * y_s, 0.74 * a2.sin());
                        push_curved_branch(
                            &mut out.opaque_capsules,
                            p0,
                            ctrl,
                            p2,
                            0.056,
                            0.048,
                            3,
                            chrom_col,
                            [5.0, 0.32, 0.44, 6.0],
                        );
                    }
                    let target_mito_col = OrganelleKind::Mitochondrion.rgba_f32();
                    for &(dx, dy, dz, yaw, pitch) in &[
                        (-1.15_f32, 1.55_f32, 0.95_f32, 0.5_f32, 0.35_f32),
                        (-0.95, -1.65, 1.05, 1.8, -0.30),
                        (1.25, 1.45, -1.05, 2.5, 0.25),
                        (1.30, -1.40, -0.95, 0.9, -0.40),
                    ] {
                        push_sphere_inst(
                            &mut out.opaque_mitos,
                            target_center + Vec3::new(dx, dy, dz),
                            Vec3::new(0.56, 0.22, 0.22),
                            Quat::from_rotation_y(yaw) * Quat::from_rotation_z(pitch),
                            target_mito_col,
                            [5.0, 0.30, 0.86, 1.0],
                        );
                    }
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(target_x - 0.16, 0.0, 0.0),
                        Vec3::X,
                        1.85,
                        0.072,
                        20,
                        [0.92, 0.54, 0.66, 1.0],
                        [5.0, 0.26, 0.52, 0.0],
                    );
                    // LFA-1/ICAM-1 peripheral adhesion tethers & TCR/NKG2D-MHC-I central signaling bridges
                    for t_i in 0..8usize {
                        let a = t_i as f32 * std::f32::consts::TAU / 8.0;
                        push_capsule_inst(
                            &mut out.translucent_capsules,
                            Vec3::new(syn_x + 0.06, 1.72 * a.cos(), 1.72 * a.sin()),
                            Vec3::new(target_x - 0.16, 1.78 * a.cos(), 1.78 * a.sin()),
                            0.036,
                            [0.95, 0.54, 0.68, 0.68],
                            [5.0, 0.30, 0.50, 0.0],
                        );
                    }
                    for c_i in 0..4usize {
                        let a = c_i as f32 * std::f32::consts::FRAC_PI_2 + 0.25;
                        push_capsule_inst(
                            &mut out.translucent_capsules,
                            Vec3::new(syn_x + 0.10, 0.62 * a.cos(), 0.62 * a.sin()),
                            Vec3::new(target_x - 0.20, 0.62 * a.cos(), 0.62 * a.sin()),
                            0.030,
                            [0.42, 0.88, 0.98, 0.68],
                            [5.0, 0.28, 0.55, 0.0],
                        );
                    }
                    // Subtle target-membrane synaptic plaque seated strictly inside the target pSMAC ring
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        Vec3::new(target_x - 0.04, 0.0, 0.0),
                        Vec3::new(0.18, 1.74, 1.74),
                        Quat::IDENTITY,
                        [0.74, 0.44, 0.50, 0.34],
                        [5.0, 0.40, 0.58, 5.0],
                    );
                    if cue > 0.35 {
                        for g_i in 0..12 {
                            let a = g_i as f32 * std::f32::consts::TAU / 12.0;
                            let fly = (((g_i as f32 * 0.21 + t_s * 1.4) % 1.0) + 1.0) % 1.0;
                            let gp = Vec3::new(syn_x + 0.30 + fly * 1.80, 0.95 * a.cos(), 0.95 * a.sin());
                            push_sphere_inst(&mut out.opaque_spheres, gp, Vec3::splat(0.12), Quat::IDENTITY, [0.96, 0.38, 0.46, 1.0], [5.0, 0.25, 0.55, 0.0]);
                        }
                        for p_i in 0..4 {
                            let pa = p_i as f32 * std::f32::consts::FRAC_PI_2 + 0.4;
                            push_torus_inst(
                                &mut out.opaque_tori,
                                Vec3::new(target_x - 0.24, 0.72 * pa.cos(), 0.72 * pa.sin()),
                                Vec3::X,
                                0.18,
                                0.055,
                                [0.44, 0.24, 0.32, 1.0],
                                [5.0, 0.25, 0.45, 0.0],
                            );
                        }
                        // Caspase-triggered cortical apoptotic stress vesicles inside the perforated target cell
                        for b_i in 0..4usize {
                            let ba = b_i as f32 * std::f32::consts::FRAC_PI_2 + 0.55;
                            let bp = target_center + Vec3::new(-1.35 + 0.45 * (b_i as f32 * 1.2).sin(), 1.35 * ba.cos(), 1.35 * ba.sin());
                            push_sphere_inst(
                                &mut out.opaque_spheres,
                                bp,
                                Vec3::splat(0.16),
                                Quat::IDENTITY,
                                [0.94, 0.52, 0.58, 1.0],
                                [5.0, 0.28, 0.54, 0.0],
                            );
                        }
                    }
                    out.pickables.push(PickableBody {
                        kind: OrganelleKind::ActomyosinCortex,
                        center: target_center,
                        radius_um: 2.2,
                        speed_um_s: 0.0,
                        extra_note: "Engaged Target Cell across LFA-1 / MHC-I Immunological Synapse".to_string(),
                    });
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::ActomyosinCortex,
                    world_pos: Vec3::new(syn_x + 2.4, 2.7, 0.0),
                    label: if sub == ImmuneCellSubtype::NkCell { "KIR/NKG2D Synapse + Target" } else { "TCR Synapse + Target" },
                });
            }
            ImmuneCellSubtype::Neutrophil => {
                // CXCR1/2 sensors + shimmering chromatin NETs web extruded under high Inflammatory Cue
                for r_i in 0..12 {
                    let y = 1.0 - 2.0 * (r_i as f32 + 0.5) / 12.0;
                    let r = (1.0 - y * y).max(0.0).sqrt();
                    let th = r_i as f32 * golden;
                    let dir = Vec3::new(r * th.cos(), y, r * th.sin()).normalize_or_zero();
                    let p0 = surf_pt(dir, 0.99);
                    if in_cutaway_gap(p0) {
                        continue;
                    }
                    push_sphere_inst(&mut out.opaque_spheres, p0 + dir * 0.16, Vec3::splat(0.11), Quat::IDENTITY, sub_col, [5.0, 0.25, 0.50, 0.0]);
                }
                if cue > 0.72 {
                    let net_col = [0.88, 0.60, 0.94, 0.85];
                    let net_mat = [5.0, 0.30, 0.55, 0.0];
                    let base = Vec3::new(m.half_axis_x_um * 0.96, 0.0, 0.0);
                    let mut mid_pts = [Vec3::ZERO; 8];
                    let mut outer_pts = [Vec3::ZERO; 8];
                    for n_i in 0..8 {
                        let a = n_i as f32 * std::f32::consts::TAU / 8.0;
                        let p1 = base + Vec3::new(3.5 + 0.55 * (n_i % 3) as f32, 2.25 * a.cos(), 2.25 * a.sin());
                        let ctrl = base.lerp(p1, 0.48)
                            + Vec3::new(
                                0.15,
                                0.65 * (t_s * 1.1 + n_i as f32).sin(),
                                0.65 * (t_s * 1.1 + n_i as f32).cos(),
                            );
                        push_curved_branch(&mut out.opaque_capsules, base, ctrl, p1, 0.036, 0.022, 4, net_col, net_mat);
                        mid_pts[n_i] = base * 0.25 + ctrl * 0.5 + p1 * 0.25;
                        outer_pts[n_i] = base * 0.04 + ctrl * 0.32 + p1 * 0.64;
                    }
                    let granule_col = [0.96, 0.78, 0.34, 1.0];
                    for n_i in 0..8 {
                        let next_i = (n_i + 1) % 8;
                        let mid_a = mid_pts[n_i];
                        let mid_b = mid_pts[next_i];
                        let mid_out = ((mid_a + mid_b) * 0.5 - base).normalize_or_zero();
                        let mid_ctrl = mid_a.lerp(mid_b, 0.5) + mid_out * 0.22;
                        push_curved_branch(&mut out.opaque_capsules, mid_a, mid_ctrl, mid_b, 0.022, 0.018, 3, net_col, net_mat);

                        let out_a = outer_pts[n_i];
                        let out_b = outer_pts[next_i];
                        let out_dir = ((out_a + out_b) * 0.5 - base).normalize_or_zero();
                        let out_ctrl = out_a.lerp(out_b, 0.5) + out_dir * 0.26;
                        push_curved_branch(&mut out.opaque_capsules, out_a, out_ctrl, out_b, 0.022, 0.018, 3, net_col, net_mat);

                        push_sphere_inst(&mut out.opaque_spheres, mid_a, Vec3::splat(0.082), Quat::IDENTITY, granule_col, net_mat);
                        push_sphere_inst(&mut out.opaque_spheres, out_a, Vec3::splat(0.082), Quat::IDENTITY, granule_col, net_mat);
                    }
                    let bact_col = [0.78, 0.62, 0.26, 1.0];
                    let bact_mat = [5.0, 0.30, 0.38, 0.0];
                    let b1_center = base + Vec3::new(2.15, 0.65, 0.35);
                    let b1_off = Vec3::new(0.45, 0.22, -0.18);
                    push_capsule_inst(&mut out.opaque_capsules, b1_center - b1_off, b1_center + b1_off, 0.22, bact_col, bact_mat);
                    let b2_center = base + Vec3::new(2.75, -0.78, -0.42);
                    let b2_off = Vec3::new(0.38, -0.24, 0.22);
                    push_capsule_inst(&mut out.opaque_capsules, b2_center - b2_off, b2_center + b2_off, 0.22, bact_col, bact_mat);
                    out.callouts.push(CalloutAnchor {
                        kind: OrganelleKind::ChromatinChromosomes,
                        world_pos: base + Vec3::new(2.8, 1.8, 0.0),
                        label: "Extracellular NETs Trap",
                    });
                }
            }
            ImmuneCellSubtype::MastCell => {
                // FceRI + IgE surface studs, polyvalent allergen cross-links & compound degranulation
                for r_i in 0..14 {
                    let y = 1.0 - 2.0 * (r_i as f32 + 0.5) / 14.0;
                    let r = (1.0 - y * y).max(0.0).sqrt();
                    let th = r_i as f32 * golden;
                    let dir = Vec3::new(r * th.cos(), y, r * th.sin()).normalize_or_zero();
                    let p0 = surf_pt(dir, 0.99);
                    if in_cutaway_gap(p0) {
                        continue;
                    }
                    push_y_antibody(&mut out.opaque_capsules, p0, dir, 0.90, [0.98, 0.72, 0.34, 1.0]);
                    if cue > 0.60 {
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            p0 + dir * 0.68,
                            Vec3::splat(0.13),
                            Quat::IDENTITY,
                            [0.64, 0.92, 0.36, 1.0],
                            [5.0, 0.24, 0.52, 0.0],
                        );
                    }
                }
                if cue > 0.60 {
                    let mut pore_dirs = [Vec3::X; 3];
                    let mut pore_origins = [Vec3::ZERO; 3];
                    for p_i in 0..3 {
                        let pa = (p_i as f32 - 1.0) * 0.58;
                        let p_dir = Vec3::new(
                            0.92,
                            0.34 * pa.sin(),
                            0.26 * (p_i as f32 * 1.7).cos(),
                        )
                        .normalize_or_zero();
                        let pore_pos = surf_pt(p_dir, 1.00);
                        pore_dirs[p_i] = p_dir;
                        pore_origins[p_i] = pore_pos;
                        push_torus_inst(
                            &mut out.opaque_tori,
                            pore_pos,
                            p_dir,
                            0.42,
                            0.075,
                            [0.92, 0.48, 0.58, 1.0],
                            [5.0, 0.28, 0.48, 0.0],
                        );
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            pore_pos - p_dir * 0.04,
                            Vec3::splat(0.24),
                            Quat::IDENTITY,
                            [0.34, 0.12, 0.22, 1.0],
                            [5.0, 0.45, 0.20, 0.0],
                        );
                    }
                    for h_i in 0..24 {
                        let pore_idx = h_i % 3;
                        let p_dir = pore_dirs[pore_idx];
                        let pore_pos = pore_origins[pore_idx];
                        let up_ref = if p_dir.y.abs() < 0.85 { Vec3::Y } else { Vec3::Z };
                        let t1 = p_dir.cross(up_ref).normalize_or_zero();
                        let t2 = p_dir.cross(t1).normalize_or_zero();
                        let a = h_i as f32 * golden + pore_idx as f32 * 0.85 + t_s * 0.42;
                        let phase = (((h_i as f32 * 0.193 + (pore_idx as f32) * 0.37 + t_s * 0.68) % 1.0)
                            + 1.0)
                            % 1.0;
                        let dist = 0.35 + phase * 3.35;
                        let cone_spread = (0.14 + 0.92 * phase) * (0.70 + 0.30 * ((h_i as f32 * 2.3).sin().abs()));
                        let curl = 0.22 * (phase * std::f32::consts::PI).sin();
                        let radial = cone_spread * (t1 * a.cos() + t2 * a.sin()) + t1 * curl;
                        let hp = pore_pos + p_dir * dist + radial;
                        let core_r = 0.085 + 0.042 * ((h_i % 3) as f32 * 0.5);
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            hp,
                            Vec3::splat(core_r),
                            Quat::IDENTITY,
                            [0.92, 0.24, 0.46, 1.0],
                            [5.0, 0.24, 0.52, 0.0],
                        );
                        push_sphere_inst(
                            &mut out.translucent_spheres,
                            hp,
                            Vec3::splat(0.20 + 0.16 * phase),
                            Quat::IDENTITY,
                            [0.98, 0.56, 0.72, 0.42 * (1.0 - 0.55 * phase)],
                            [5.0, 0.38, 0.55, 0.0],
                        );
                    }
                    out.callouts.push(CalloutAnchor {
                        kind: OrganelleKind::MotorCargoVesicle,
                        world_pos: Vec3::new(m.half_axis_x_um + 1.8, 1.9, 0.0),
                        label: "Histamine Degranulation",
                    });
                }
            }
            ImmuneCellSubtype::HscStemProgenitor
            | ImmuneCellSubtype::CommonMyeloidProgenitor
            | ImmuneCellSubtype::CommonLymphoidProgenitor
            | ImmuneCellSubtype::GranulocyteProgenitor => {
                // Progenitor CD34 / c-Kit / IL-3Ra / IL-7Ra homing sensors outside cutaway gap
                for r_i in 0..14 {
                    let y = 1.0 - 2.0 * (r_i as f32 + 0.5) / 14.0;
                    let r = (1.0 - y * y).max(0.0).sqrt();
                    let th = r_i as f32 * golden;
                    let dir = Vec3::new(r * th.cos(), y, r * th.sin()).normalize_or_zero();
                    let p0 = surf_pt(dir, 0.99);
                    if in_cutaway_gap(p0) {
                        continue;
                    }
                    push_capsule_inst(&mut out.opaque_capsules, p0, p0 + dir * 0.36, 0.055, sub_col, [5.0, 0.24, 0.55, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, p0 + dir * 0.40, Vec3::splat(0.095), Quat::IDENTITY, [0.98, 0.84, 0.38, 1.0], [5.0, 0.22, 0.60, 0.0]);
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: Vec3::new(0.0, m.radius_yz_um + 1.2, 0.0),
                    label: sub.short_label(),
                });
            }
        }
    }

    // 14c. Bone Osteocyte: Radiating Canalicular Dendrites, Bone Tunnel Cuffs & Cx43 Gap Plaques
    // (The smooth cutaway-aware Mineralized Hydroxyapatite Lacunar Shell is assembled in MembraneMeshCache.)
    let t_s = world.sim_time_s as f32;
    if ct == CellType::Osteocyte {
        let bone_col = [0.92, 0.86, 0.70, 0.48];
        let dend_col = [0.18, 0.88, 0.90, 1.0];
        let cx43_col = [0.98, 0.82, 0.36, 1.0];
        // Radiating osteocytic canalicular dendrites + Cx43 gap junctions piercing through mineralized bone matrix
        if vis.is_visible(OrganelleKind::ActomyosinCortex) {
            let (d_col, d_mat) = highlight_if_selected(
                OrganelleKind::ActomyosinCortex,
                selected_kind,
                dend_col,
                [2.25, 0.26, 0.52, 0.0],
            );
            let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
            let shear = world.params.turgor_pressure_mpa;
            let wave_speed = 1.2 + 2.4 * shear;
            for d_i in 0..24usize {
                let y = 1.0 - 2.0 * (d_i as f32 + 0.5) / 24.0;
                let r = (1.0 - y * y).max(0.0).sqrt();
                let th = d_i as f32 * golden;
                let dir = Vec3::new(r * th.cos(), y, r * th.sin()).normalize_or_zero();
                let start = Vec3::new(
                    dir.x * m.half_axis_x_um * 0.94,
                    dir.y * m.radius_yz_um * 0.94,
                    dir.z * m.radius_yz_um * 0.94,
                );
                let dend_len = 5.4 + 1.8 * ((d_i % 3) as f32 * 0.5);
                let end = start + dir * dend_len;
                let lateral = dir.cross(Vec3::Y).normalize_or(Vec3::Z);
                let sway = if m.motility_active {
                    0.35 * (t_s * 2.2 + d_i as f32 * 0.7).sin()
                } else {
                    0.18
                };
                let ctrl = start.lerp(end, 0.52) + lateral * (0.48 * if d_i % 2 == 0 { 1.0 } else { -1.0 } + sway);
                push_curved_branch(&mut out.opaque_capsules, start, ctrl, end, 0.165, 0.055, 5, d_col, d_mat);
                // Canalicular bone tunnel sleeves carved across the pericellular gap into mineralized hydroxyapatite (+1.25..+2.95 um)
                let cuff_p0 = start + dir * 1.25;
                let cuff_p1 = start + dir * 2.10;
                let cuff_p2 = start + dir * 2.95;
                push_capsule_inst(&mut out.translucent_capsules, cuff_p0, cuff_p1, 0.30, bone_col, [2.25, 0.46, 0.32, 0.0]);
                push_capsule_inst(&mut out.translucent_capsules, cuff_p1, cuff_p2, 0.22, bone_col, [2.25, 0.46, 0.32, 0.0]);
                // Terminal Cx43 gap-junction plaque bead beyond mineralized bone tunnel
                push_sphere_inst(&mut out.opaque_spheres, end, Vec3::splat(0.16), Quat::IDENTITY, cx43_col, [2.25, 0.22, 0.58, 0.0]);
                if d_i % 3 == 0 {
                    let pulse = (((d_i as f32 * 0.27 + t_s * 0.45 * wave_speed) % 1.0) + 1.0) % 1.0;
                    let bp = start.lerp(ctrl, (pulse * 2.0).min(1.0)).lerp(end, (pulse * 2.0 - 1.0).max(0.0));
                    push_sphere_inst(&mut out.opaque_spheres, bp, Vec3::splat(0.11), Quat::IDENTITY, [0.98, 0.94, 0.46, 1.0], [5.0, 0.20, 0.65, 0.0]);
                }
            }
        }
        out.pickables.push(PickableBody {
            kind: OrganelleKind::ActomyosinCortex,
            center: Vec3::new(m.half_axis_x_um + 3.2, 1.5, 0.0),
            radius_um: 1.4,
            speed_um_s: 0.0,
            extra_note: "Canalicular Dendrites, Piezo1 Fluid Shear & Cx43 Gap Plaques".to_string(),
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::ActomyosinCortex,
            world_pos: Vec3::new(m.half_axis_x_um + 3.4, 2.2, 0.0),
            label: "Canalicular Dendrites & Cx43",
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::PlasmaMembrane,
            world_pos: Vec3::new(-m.half_axis_x_um - 1.6, 3.8, 0.0),
            label: "Mineralized Bone Lacuna",
        });
    }

    // 14d. Striated Skeletal Muscle Myocyte: Periodic Z-Discs, Myosin-II A-Bands, F-Actin I-Bands & T-Tubule/SR Triads
    if ct == CellType::SkeletalMyocyte {
        let drive = world.params.turgor_pressure_mpa;
        let contr = if m.motility_active {
            0.08 + 0.09 * drive * (0.5 + 0.5 * (t_s * 3.8).sin())
        } else {
            0.03 * drive
        };
        let sac_len = 5.1 * (1.0 - contr);
        let x_z: [f32; 5] = [
            -2.0 * sac_len,
            -1.0 * sac_len,
            0.0,
            1.0 * sac_len,
            2.0 * sac_len,
        ];
        let z_col = [0.98, 0.78, 0.24, 1.0];
        let myosin_col = [0.88, 0.24, 0.34, 1.0];
        let actin_col = [0.46, 0.88, 0.96, 1.0];
        let t_tub_col = [0.58, 0.62, 0.98, 1.0];
        // Clean 3-myofibril layout inside radius_yz_um=5.6 leaving central sarcoplasm corridors & crisp sarcomere bands
        let fibril_centers = [
            Vec3::new(0.0, 2.15, -1.65),
            Vec3::new(0.0, -2.15, -1.65),
            Vec3::new(0.0, 0.0, 2.05),
        ];

        if vis.is_visible(OrganelleKind::ActomyosinCortex) {
            let (m_col, m_mat) = highlight_if_selected(
                OrganelleKind::ActomyosinCortex,
                selected_kind,
                myosin_col,
                [5.0, 0.28, 0.45, 14.0],
            );
            let s1_head_col = [0.96, 0.44, 0.50, 1.0];
            let titin_col = [0.92, 0.74, 0.34, 1.0];
            // 5 Transverse cylindrical Z-Disc rings & 4 Sarcomere bays per myofibril
            for &xz in &x_z {
                for &fc in &fibril_centers {
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(xz, fc.y, fc.z),
                        Vec3::X,
                        0.82,
                        0.072,
                        18,
                        z_col,
                        [5.0, 0.24, 0.55, 0.0],
                    );
                }
            }
            for bay in 0..4usize {
                let x_l = x_z[bay];
                let x_r = x_z[bay + 1];
                let x_mid = 0.5 * (x_l + x_r);
                let a_half = sac_len * 0.28;
                let thin_reach = sac_len * 0.39;
                let stroke_lean = 0.085 * (0.5 - (contr * 4.5).clamp(0.0, 1.0));
                for &fc in &fibril_centers {
                    // M-line center ring
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(x_mid, fc.y, fc.z),
                        Vec3::X,
                        0.56,
                        0.046,
                        16,
                        [0.98, 0.52, 0.60, 1.0],
                        [5.0, 0.28, 0.42, 0.0],
                    );
                    // 4 Myosin-II A-band thick filaments + paired S1 cross-bridge heads + Titin tethers + 4 F-actin thin filaments from each Z-disc
                    for f_i in 0..4usize {
                        let a = f_i as f32 * std::f32::consts::FRAC_PI_2 + 0.35;
                        let off_myo = Vec3::new(0.0, 0.32 * a.cos(), 0.32 * a.sin());
                        let myo_l = Vec3::new(x_mid - a_half, fc.y, fc.z) + off_myo;
                        let myo_r = Vec3::new(x_mid + a_half, fc.y, fc.z) + off_myo;
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            myo_l,
                            myo_r,
                            0.084,
                            m_col,
                            m_mat,
                        );
                        // Elastic Titin spring tethers anchoring thick filament tips to flanking Z-discs
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            Vec3::new(x_l + 0.06, fc.y, fc.z) + off_myo,
                            myo_l,
                            0.022,
                            titin_col,
                            [5.0, 0.26, 0.46, 0.0],
                        );
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            myo_r,
                            Vec3::new(x_r - 0.06, fc.y, fc.z) + off_myo,
                            0.022,
                            titin_col,
                            [5.0, 0.26, 0.46, 0.0],
                        );
                        let off_act = Vec3::new(0.0, 0.54 * a.cos(), 0.54 * a.sin());
                        // Paired Myosin-II S1 cross-bridge heads bridging thick filament -> F-actin outside the bare H-zone
                        for side in [-1.0_f32, 1.0_f32] {
                            for frac in [0.46_f32, 0.78_f32] {
                                let x_root = x_mid + side * a_half * frac;
                                let p_root = Vec3::new(x_root, fc.y, fc.z) + off_myo;
                                let p_head = Vec3::new(x_root + side * stroke_lean, fc.y, fc.z)
                                    + off_myo.lerp(off_act, 0.84);
                                push_capsule_inst(
                                    &mut out.opaque_capsules,
                                    p_root,
                                    p_head,
                                    0.032,
                                    s1_head_col,
                                    [5.0, 0.24, 0.50, 0.0],
                                );
                            }
                        }
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            Vec3::new(x_l + 0.08, fc.y, fc.z) + off_act,
                            Vec3::new(x_l + thin_reach, fc.y, fc.z) + off_act,
                            0.040,
                            actin_col,
                            [5.0, 0.24, 0.50, 0.0],
                        );
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            Vec3::new(x_r - 0.08, fc.y, fc.z) + off_act,
                            Vec3::new(x_r - thin_reach, fc.y, fc.z) + off_act,
                            0.040,
                            actin_col,
                            [5.0, 0.24, 0.50, 0.0],
                        );
                    }
                }
            }
        }
        // Organized T-Tubule sarcolemmal triads (single central T-tubule per bay + crisp SR sleeves, free of tangles)
        if vis.is_visible(OrganelleKind::SmoothEr) || vis.is_visible(OrganelleKind::PlasmaMembrane) {
            let (sr_col, sr_mat) = highlight_if_selected(
                OrganelleKind::SmoothEr,
                selected_kind,
                OrganelleKind::SmoothEr.rgba_f32(),
                [5.0, 0.28, 0.48, 0.0],
            );
            for bay in 0..4usize {
                let x_l = x_z[bay];
                let x_r = x_z[bay + 1];
                let x_mid = 0.5 * (x_l + x_r);
                let triad_off = sac_len * 0.26;
                if bay == 1 || bay == 2 {
                    for sign in [-1.0_f32, 1.0_f32] {
                        let xt = x_mid + sign * triad_off;
                        push_ring_capsules(
                            &mut out.opaque_capsules,
                            Vec3::new(xt, 0.0, 0.0),
                            Vec3::X,
                            m.radius_yz_um * 0.88,
                            0.055,
                            28,
                            t_tub_col,
                            [2.25, 0.26, 0.52, 0.0],
                        );
                        // Radial sarcolemmal T-tubule invagination mouths anchoring the transverse ring to the outer sarcolemma
                        let r_in = m.radius_yz_um * 0.88;
                        let r_out = m.radius_yz_um * 0.99;
                        for spoke_i in 0..6usize {
                            let ang = (spoke_i as f32 + 0.5) * (std::f32::consts::TAU / 6.0);
                            let p_in = Vec3::new(xt, r_in * ang.cos(), r_in * ang.sin());
                            let p_out = Vec3::new(xt, r_out * ang.cos(), r_out * ang.sin());
                            push_capsule_inst(
                                &mut out.opaque_capsules,
                                p_in,
                                p_out,
                                0.052,
                                t_tub_col,
                                [2.25, 0.26, 0.52, 0.0],
                            );
                        }
                        if vis.is_visible(OrganelleKind::SmoothEr) {
                            for &fc in &fibril_centers {
                                push_ring_capsules(
                                    &mut out.opaque_capsules,
                                    Vec3::new(xt, fc.y, fc.z),
                                    Vec3::X,
                                    0.74,
                                    0.042,
                                    16,
                                    sr_col,
                                    sr_mat,
                                );
                            }
                        }
                        if m.motility_active || drive > 0.55 {
                            for ca_i in 0..3usize {
                                let ca = ca_i as f32 * (std::f32::consts::TAU / 3.0) + t_s * 1.6;
                                let r_ca = 1.6 + 1.0 * (t_s * 3.8 + ca_i as f32).sin().abs();
                                push_sphere_inst(
                                    &mut out.opaque_spheres,
                                    Vec3::new(xt, r_ca * ca.cos(), r_ca * ca.sin()),
                                    Vec3::splat(0.11),
                                    Quat::IDENTITY,
                                    [0.98, 0.92, 0.34, 1.0],
                                    [5.0, 0.18, 0.70, 0.0],
                                );
                            }
                        }
                    }
                }
                if vis.is_visible(OrganelleKind::SmoothEr) {
                    let sr_x0 = x_mid - triad_off + 0.18;
                    let sr_x1 = x_mid + triad_off - 0.18;
                    for &fc in &fibril_centers {
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            Vec3::new(sr_x0, fc.y + 0.74, fc.z),
                            Vec3::new(sr_x1, fc.y + 0.74, fc.z),
                            0.036,
                            sr_col,
                            sr_mat,
                        );
                    }
                }
            }
            if vis.is_visible(OrganelleKind::SmoothEr) {
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::SmoothEr,
                    center: Vec3::new(x_z[1] + sac_len * 0.26, -2.15, -1.65),
                    radius_um: 0.95,
                    speed_um_s: 0.0,
                    extra_note: "T-Tubule (Cav1.1) & Paired SR Terminal Cisternae (RyR1 Ca2+ Release)".to_string(),
                });
            }
        }
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::ActomyosinCortex,
            world_pos: Vec3::new(x_z[3], 2.9, 0.0),
            label: "Z-Disc & Myosin A-Band",
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::SmoothEr,
            world_pos: Vec3::new(x_z[1] + sac_len * 0.26, -3.6, 0.0),
            label: "T-Tubule / SR Triad",
        });
        if let Some(&(n0, _)) = nuclei.first() {
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::NucleusEnvelope,
                world_pos: n0 + Vec3::Y * 1.45,
                label: "Subsarcolemmal Myonuclei",
            });
        }
    }

    // 14e. Small Intestinal Enterocyte: 49 Brush-Border Apical Microvilli, Terminal Web, Tight Junctions & Basal Lamina
    if ct == CellType::IntestinalEnterocyte {
        let hy = crate::organelles::enterocyte_half_y(m);
        let hx = m.half_axis_x_um;
        let rz = m.radius_yz_um;
        let mut mv_col = [0.95, 0.70, 0.44, 0.92];
        let mut actin_core_col = [0.98, 0.86, 0.36, 1.0];
        let mut mv_mat = [2.25, 0.30, 0.45, 0.0];
        if selected_kind == Some(OrganelleKind::ActomyosinCortex)
            || selected_kind == Some(OrganelleKind::PlasmaMembrane)
        {
            mv_col = [1.0, 0.90, 0.56, 1.0];
            actin_core_col = [1.0, 0.96, 0.62, 1.0];
            mv_mat[1] = 0.20;
        }
        if vis.is_visible(OrganelleKind::PlasmaMembrane) || vis.is_visible(OrganelleKind::ActomyosinCortex) {
            let corner_r = 1.35_f32;
            let inner_x = (hx - corner_r).max(0.5);
            let inner_z = (rz - corner_r).max(0.5);
            let clamp_xz_to_plateau = |mut px: f32, mut pz: f32, pad: f32| -> (f32, f32, f32) {
                let mut qx = (px.abs() - inner_x).max(0.0);
                let mut qz = (pz.abs() - inner_z).max(0.0);
                let mut d = (qx * qx + qz * qz).sqrt();
                let max_r = (corner_r - pad).max(0.1);
                if d > max_r && d > 1e-4 {
                    let s = max_r / d;
                    if px.abs() > inner_x {
                        px = px.signum() * (inner_x + qx * s);
                    }
                    if pz.abs() > inner_z {
                        pz = pz.signum() * (inner_z + qz * s);
                    }
                    qx = (px.abs() - inner_x).max(0.0);
                    qz = (pz.abs() - inner_z).max(0.0);
                    d = (qx * qx + qz * qz).sqrt();
                }
                let y_surf = hy - corner_r + (corner_r * corner_r - d * d).max(0.0).sqrt();
                (px, pz, y_surf)
            };
            // 7 x 7 dense brush-border microvilli array anchored flush onto the apical rounded-box plateau.
            // Slightly staggered Z distribution keeps every microvillus (r=0.24) clear of the z=0 cutaway knife-edge.
            const MV_FZ: [f32; 7] = [-1.0, -0.72, -0.44, -0.16, 0.20, 0.60, 1.0];
            for ix in 0..7usize {
                let fx = (ix as f32 / 6.0) * 2.0 - 1.0;
                let raw_x = fx * (hx - 1.22);
                for iz in 0..7usize {
                    let fz = MV_FZ[iz];
                    let raw_z = fz * (rz - 1.28);
                    let (x, z, y_surf) = clamp_xz_to_plateau(raw_x, raw_z, 0.54);
                    // Continuous cilia-like metachronal brush-border microvilli wave
                    let wave_amp = if m.motility_active { 0.34 } else { 0.22 };
                    let wave_freq = if m.motility_active { 4.2 } else { 2.8 };
                    let phase = t_s * wave_freq - ix as f32 * 0.62 - iz as f32 * 0.32;
                    let sway_x = wave_amp * phase.sin();
                    let sway_z = wave_amp * 0.38 * (phase + 0.8).cos();
                    let base = Vec3::new(x, y_surf - 0.14, z);
                    let tip = Vec3::new(
                        x + sway_x,
                        y_surf + 2.95 + 0.12 * ((ix + iz) % 2) as f32,
                        z + sway_z,
                    );
                    push_capsule_inst(&mut out.opaque_capsules, base, tip, 0.24, mv_col, mv_mat);
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        base - Vec3::Y * 0.55,
                        tip - Vec3::Y * 0.12,
                        0.082,
                        actin_core_col,
                        [2.25, 0.24, 0.52, 0.0],
                    );
                    // Apical glycocalyx tip fuzz
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        tip + Vec3::Y * 0.08,
                        Vec3::splat(0.22),
                        Quat::IDENTITY,
                        [0.98, 0.84, 0.68, 0.20],
                        [2.25, 0.45, 0.30, 0.0],
                    );
                }
            }
            // Directional luminal chyme food particles (glucose, amino acids, lipid micelles) drifting left -> right (+X) above brush border
            let flow_rate = 0.7 + 1.2 * world.params.turgor_pressure_mpa;
            for f_i in 0..18usize {
                let phase = (((f_i as f32 / 18.0) + t_s * 0.16 * flow_rate) % 1.0 + 1.0) % 1.0;
                let span_x = hx * 2.4 + 2.0;
                let fx = -span_x * 0.5 + phase * span_x;
                let fy = hy + 3.45 + 0.45 * (f_i % 3) as f32 + 0.22 * (t_s * 2.4 + f_i as f32).sin();
                let fz = ((f_i % 5) as f32 - 2.0) * 1.15;
                let food_col = match f_i % 3 {
                    0 => [0.98, 0.84, 0.32, 1.0], // mixed lipid micelle (gold)
                    1 => [0.36, 0.90, 0.52, 1.0], // D-glucose bolus (emerald)
                    _ => [0.42, 0.78, 0.98, 1.0], // oligopeptide / amino acids (sky)
                };
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    Vec3::new(fx, fy, fz),
                    Vec3::splat(0.18 + 0.04 * (f_i % 2) as f32),
                    Quat::IDENTITY,
                    food_col,
                    [5.0, 0.24, 0.56, 0.0],
                );
                // Short velocity streak pointing +X
                push_capsule_inst(
                    &mut out.translucent_capsules,
                    Vec3::new(fx - 0.45, fy, fz),
                    Vec3::new(fx - 0.12, fy, fz),
                    0.055,
                    [food_col[0], food_col[1], food_col[2], 0.58],
                    [5.0, 0.30, 0.45, 0.0],
                );
            }
            // Horizontal F-actin Terminal Web deck clipped flush inside the rounded-box cortex at y = web_y
            let web_y = hy - 0.65;
            let qy_web = (web_y.abs() - (hy - corner_r)).max(0.0);
            let web_corner_r = (corner_r * corner_r - qy_web * qy_web).max(0.0).sqrt();
            let web_span_at = |coord: f32, half_main: f32, half_cross: f32| -> f32 {
                let c_inner = (half_cross - corner_r).max(0.5);
                let excess = (coord.abs() - c_inner).max(0.0);
                let arc = (web_corner_r * web_corner_r - excess * excess).max(0.0).sqrt();
                ((half_main - corner_r).max(0.5) + arc - 0.44).max(0.5)
            };
            for line_i in 0..5usize {
                let f = (line_i as f32 / 4.0) * 2.0 - 1.0;
                let z_pos = f * (rz - 1.42);
                let x_lim = web_span_at(z_pos, hx, rz);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    Vec3::new(-x_lim, web_y, z_pos),
                    Vec3::new(x_lim, web_y, z_pos),
                    0.072,
                    actin_core_col,
                    [2.25, 0.28, 0.40, 0.0],
                );
                let x_pos = f * (hx - 1.42);
                let z_lim = web_span_at(x_pos, rz, hx);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    Vec3::new(x_pos, web_y, -z_lim),
                    Vec3::new(x_pos, web_y, z_lim),
                    0.072,
                    actin_core_col,
                    [2.25, 0.28, 0.40, 0.0],
                );
            }
            // Circumferential ZO-1 Tight Junction belt + E-cadherin Adherens Junction belt hugging the rounded perimeter
            let belt_pts = |y_j: f32| -> Vec<Vec3> {
                let qy = (y_j.abs() - (hy - corner_r)).max(0.0);
                let r_eff = ((corner_r * corner_r - qy * qy).max(0.04).sqrt() - 0.09).max(0.2);
                let corners = [
                    (inner_x, inner_z, 0.0_f32),
                    (-inner_x, inner_z, std::f32::consts::FRAC_PI_2),
                    (-inner_x, -inner_z, std::f32::consts::PI),
                    (inner_x, -inner_z, 3.0 * std::f32::consts::FRAC_PI_2),
                ];
                let mut pts = Vec::with_capacity(20);
                for &(cx, cz, a0) in &corners {
                    for s_i in 0..=4usize {
                        let a = a0 + (s_i as f32 / 4.0) * std::f32::consts::FRAC_PI_2;
                        pts.push(Vec3::new(cx + r_eff * a.cos(), y_j, cz + r_eff * a.sin()));
                    }
                }
                pts
            };
            for (y_j, j_col) in [(hy - 0.95, [0.36, 0.92, 0.82, 1.0]), (hy - 1.75, [0.54, 0.72, 0.98, 1.0])] {
                let pts = belt_pts(y_j);
                for w in 0..pts.len() {
                    let a = pts[w];
                    let b = pts[(w + 1) % pts.len()];
                    push_capsule_inst(&mut out.opaque_capsules, a, b, 0.125, j_col, [2.25, 0.24, 0.52, 0.0]);
                }
            }
        }
        // Woven Type IV collagen / laminin Basal Lamina ECM mat tucked strictly inside the flat basal footprint + hemidesmosome plaques
        let bl_col = [0.72, 0.80, 0.62, 0.50];
        let bl_mat = [5.0, 0.42, 0.32, 0.0];
        let bl_y = -hy - 0.09;
        // At y = -hy, the rounded-box flat basal contact face spans (hx - 1.35) x (rz - 1.35)
        let bl_hx = (hx - 1.38).max(1.0);
        let bl_rz = (rz - 1.38).max(1.0);
        let bl_corner = 0.62_f32;
        let bl_span = |coord: f32, half_main: f32, half_cross: f32| -> f32 {
            let c_inner = (half_cross - bl_corner).max(0.4);
            let excess = (coord.abs() - c_inner).max(0.0);
            let arc = (bl_corner * bl_corner - excess * excess).max(0.0).sqrt();
            ((half_main - bl_corner).max(0.4) + arc).max(0.4)
        };
        for f_i in 0..5usize {
            let f = (f_i as f32 / 4.0) * 2.0 - 1.0;
            let z_bar = f * (bl_rz - 0.18);
            let x_span = bl_span(z_bar, bl_hx, bl_rz);
            push_capsule_inst(
                &mut out.translucent_capsules,
                Vec3::new(-x_span, bl_y, z_bar),
                Vec3::new(x_span, bl_y, z_bar),
                0.092,
                bl_col,
                bl_mat,
            );
            let x_bar = f * (bl_hx - 0.18);
            let z_span = bl_span(x_bar, bl_rz, bl_hx);
            push_capsule_inst(
                &mut out.translucent_capsules,
                Vec3::new(x_bar, bl_y, -z_span),
                Vec3::new(x_bar, bl_y, z_span),
                0.080,
                bl_col,
                bl_mat,
            );
        }
        let plaque_x = (bl_hx - 0.55).max(0.4) * 0.68;
        let plaque_z = (bl_rz - 0.55).max(0.4) * 0.68;
        for (px, pz) in [
            (-plaque_x, -plaque_z),
            (plaque_x, -plaque_z),
            (-plaque_x, plaque_z),
            (plaque_x, plaque_z),
        ] {
            push_sphere_inst(
                &mut out.opaque_spheres,
                Vec3::new(px, -hy - 0.03, pz),
                Vec3::new(0.26, 0.10, 0.26),
                Quat::IDENTITY,
                [0.44, 0.84, 0.72, 1.0],
                [5.0, 0.26, 0.48, 0.0],
            );
        }
        let nut_rate = 0.5 + 1.6 * world.params.turgor_pressure_mpa;
        for n_i in 0..14usize {
            let phase = (((n_i as f32 * 0.19 + t_s * 0.32 * nut_rate) % 1.0) + 1.0) % 1.0;
            let x = ((n_i as f32 * 1.43) % 7.2) - 3.6;
            let z = ((n_i as f32 * 2.11) % 6.0) - 3.0;
            let y = (hy + 3.45) - phase * 5.2;
            push_sphere_inst(
                &mut out.opaque_spheres,
                Vec3::new(x, y, z),
                Vec3::splat(0.14),
                Quat::IDENTITY,
                if n_i % 2 == 0 { [0.98, 0.88, 0.34, 1.0] } else { [0.42, 0.90, 0.72, 1.0] },
                [5.0, 0.22, 0.58, 0.0],
            );
        }
        // Sub-basal lymphatic lacteal rings & basolateral chylomicron transcytosis entering the lacteal lumen
        let lac_y = -hy - 1.45;
        let lac_r = 0.96_f32;
        for l_ring in 0..4usize {
            let x_ring = (l_ring as f32 - 1.5) * 4.0;
            push_ring_capsules(
                &mut out.translucent_capsules,
                Vec3::new(x_ring, lac_y, 0.0),
                Vec3::X,
                lac_r,
                0.058,
                18,
                [0.72, 0.86, 0.64, 0.42],
                [5.0, 0.40, 0.52, 0.0],
            );
        }
        for c_i in 0..6usize {
            let phase = (((c_i as f32 * 0.21 + t_s * 0.24 * nut_rate) % 1.0) + 1.0) % 1.0;
            let x_start = ((c_i as f32) - 2.5) * 1.35;
            let z_start = if c_i % 2 == 0 { 0.85 } else { -0.85 };
            let p_start = Vec3::new(x_start, -hy + 1.45, z_start);
            let p_ctrl = Vec3::new(x_start * 1.05, -hy - 0.45, z_start * 0.45);
            let p_end = Vec3::new(x_start * 1.10 + 0.5, lac_y, 0.0);
            let p = eval_quad_bezier(p_start, p_ctrl, p_end, phase);
            push_sphere_inst(&mut out.opaque_spheres, p, Vec3::splat(0.22), Quat::IDENTITY, [0.98, 0.84, 0.42, 1.0], [5.0, 0.28, 0.48, 0.0]);
        }
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::ActomyosinCortex,
            world_pos: Vec3::new(0.0, hy + 3.4, 0.0),
            label: "Brush-Border Microvilli (49)",
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::PlasmaMembrane,
            world_pos: Vec3::new(hx + 0.5, hy - 1.1, 0.0),
            label: "ZO-1 Tight Junction Belt",
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::LipidDropletErgosterol,
            world_pos: Vec3::new(0.0, lac_y - 1.1, 0.0),
            label: "Chylomicrons -> Lacteal",
        });
    }

    // 14f. Pulmonary Alveolar Pneumocyte: DPPC Surfactant Film, Tubular Myelin, Apical Microvilli & Capillary RBC Gas Exchange
    if ct == CellType::AlveolarPneumocyte {
        let hx = m.half_axis_x_um;
        let ryz = m.radius_yz_um;
        let surf_col = [0.74, 0.94, 0.98, 0.36];
        let myelin_col = [0.94, 0.96, 0.78, 0.92];
        // Translucent apical DPPC alveolar air-liquid surfactant meniscus dome + tubular myelin lattice conformed to ellipsoid dome
        if vis.is_visible(OrganelleKind::PlasmaMembrane) || vis.is_visible(OrganelleKind::LipidDropletErgosterol) {
            for arc_i in 0..7usize {
                let x = (arc_i as f32 - 3.0) * 1.95;
                let r_x = cell_transverse_radius_at_x(x, hx, ryz, m.furrow_pinch).max(2.4);
                let z_edge = (r_x * 0.76).min(3.5);
                let y_edge = (r_x * r_x - z_edge * z_edge).max(0.4).sqrt() + 0.14;
                let y_peak = r_x + 0.34;
                let p_back = Vec3::new(x, y_edge, -z_edge);
                let p_ctrl = Vec3::new(x, y_peak + 0.24, 0.0);
                let p_front = Vec3::new(x, y_edge, z_edge);
                push_curved_branch(
                    &mut out.translucent_capsules,
                    p_back,
                    p_ctrl,
                    p_front,
                    0.115,
                    0.115,
                    6,
                    surf_col,
                    [2.25, 0.44, 0.52, 0.0],
                );
                // Tubular myelin crisscrossed phospholipid lattice draped cleanly over the arched surfactant dome
                if arc_i > 0 && arc_i < 6 {
                    let z_m = z_edge * 0.62;
                    let y_edge_m = (r_x * r_x - z_m * z_m).max(0.4).sqrt() + 0.22;
                    let y_peak_m = y_peak + 0.12;
                    push_curved_branch(
                        &mut out.opaque_capsules,
                        Vec3::new(x - 0.75, y_edge_m, -z_m),
                        Vec3::new(x, y_peak_m, 0.0),
                        Vec3::new(x + 0.75, y_edge_m, z_m),
                        0.038,
                        0.038,
                        4,
                        myelin_col,
                        [2.25, 0.25, 0.48, 0.0],
                    );
                    push_curved_branch(
                        &mut out.opaque_capsules,
                        Vec3::new(x - 0.75, y_edge_m, z_m),
                        Vec3::new(x, y_peak_m, 0.0),
                        Vec3::new(x + 0.75, y_edge_m, -z_m),
                        0.038,
                        0.038,
                        4,
                        myelin_col,
                        [2.25, 0.25, 0.48, 0.0],
                    );
                }
            }
            // Apical Type II pneumocyte border microvilli tufts rooted flush onto the true ellipsoid dome
            // Half-step angular offset keeps microvilli off the z = 0 cutaway knife-edge
            for m_i in 0..14usize {
                let th = (m_i as f32 + 0.5) * std::f32::consts::TAU / 14.0;
                let bx = 5.2 * th.cos();
                let r_bx = cell_transverse_radius_at_x(bx, hx, ryz, m.furrow_pinch);
                let bz = (r_bx * 0.62) * th.sin();
                let by = (r_bx * r_bx - bz * bz).max(0.4).sqrt();
                let dir = Vec3::new(bx / (hx * hx), by / (ryz * ryz), bz / (ryz * ryz)).normalize_or(Vec3::Y);
                let p0 = Vec3::new(bx, by - 0.08, bz);
                push_capsule_inst(&mut out.opaque_capsules, p0, p0 + dir * 0.95, 0.12, [0.90, 0.78, 0.56, 1.0], [2.25, 0.30, 0.42, 0.0]);
            }
            // Live DPPC lamellar exocytosis beads rising from apical surface into surfactant layer
            let vent = 0.5 + 1.5 * world.params.turgor_pressure_mpa;
            for s_i in 0..8usize {
                let phase = (((s_i as f32 * 0.17 + t_s * 0.35 * vent) % 1.0) + 1.0) % 1.0;
                let x = (s_i as f32 - 3.5) * 1.1;
                let y = cell_transverse_radius_at_x(x, hx, ryz, m.furrow_pinch) - 0.15 + phase * 1.05;
                push_sphere_inst(&mut out.opaque_spheres, Vec3::new(x, y, 0.35 * (s_i as f32).sin()), Vec3::splat(0.14), Quat::IDENTITY, [0.98, 0.86, 0.44, 1.0], [5.0, 0.24, 0.55, 0.0]);
            }
        }
        // Underlying pulmonary capillary endothelial junction collars + fused basal lamina + 5 animated biconcave discoid RBCs
        // (The translucent capillary endothelial tube itself is assembled in MembraneMeshCache.)
        let cap_y = -ryz - 2.35;
        let cap_r = 1.62_f32;
        let endo_col = [0.86, 0.42, 0.48, 0.42];
        let endo_mat = [5.0, 0.42, 0.55, 0.0];
        for r_ring in 0..5usize {
            let x_ring = (r_ring as f32 - 2.0) * 4.8;
            push_ring_capsules(
                &mut out.translucent_capsules,
                Vec3::new(x_ring, cap_y, 0.0),
                Vec3::X,
                cap_r,
                0.075,
                22,
                endo_col,
                endo_mat,
            );
        }
        // Woven Type IV collagen / laminin fused basal lamina bridge spanning the <0.5 um blood-air interface
        let lamina_col = [0.76, 0.88, 0.84, 0.44];
        let y_cap_top = cap_y + cap_r - 0.02;
        for z_off in [-0.72_f32, 0.0, 0.72] {
            let p_l = Vec3::new(-4.8, -cell_transverse_radius_at_x(-4.8, hx, ryz, m.furrow_pinch) + 0.15, z_off);
            let p_m = Vec3::new(0.0, 0.5 * (-ryz + y_cap_top), z_off);
            let p_r = Vec3::new(4.8, -cell_transverse_radius_at_x(4.8, hx, ryz, m.furrow_pinch) + 0.15, z_off);
            push_curved_branch(&mut out.translucent_capsules, p_l, p_m, p_r, 0.068, 0.068, 6, lamina_col, endo_mat);
        }
        for px in [-3.8_f32, -1.9, 0.0, 1.9, 3.8] {
            let r_base = cell_transverse_radius_at_x(px, hx, ryz, m.furrow_pinch);
            let y_base = -(r_base * r_base - 0.52 * 0.52).max(0.4).sqrt();
            push_capsule_inst(
                &mut out.translucent_capsules,
                Vec3::new(px, y_base + 0.06, -0.72),
                Vec3::new(px, y_cap_top, -0.42),
                0.058,
                lamina_col,
                endo_mat,
            );
            push_capsule_inst(
                &mut out.translucent_capsules,
                Vec3::new(px, y_base + 0.06, 0.72),
                Vec3::new(px, y_cap_top, 0.42),
                0.058,
                lamina_col,
                endo_mat,
            );
        }
        let blood_rate = 0.45 + 1.45 * world.params.turgor_pressure_mpa;
        for r_i in 0..5usize {
            let phase = (((r_i as f32 * 0.20 + t_s * 0.10 * blood_rate) % 1.0) + 1.0) % 1.0;
            let x = -8.4 + phase * 16.8;
            let y = cap_y + 0.18 * (r_i as f32 * 1.7 + t_s).sin();
            let z = 0.28 * (r_i as f32 * 2.1).cos();
            let axis = Vec3::new(0.88, 0.32 * (r_i as f32).sin(), 0.25).normalize_or_zero();
            let rot = Quat::from_rotation_arc(Vec3::Y, axis);
            // Venous-to-arterial hemoglobin oxygenation gradient (deoxy plum-red -> oxy bright scarlet)
            let o2_sat = phase.clamp(0.0, 1.0);
            let rbc_col = [
                0.56 + 0.38 * o2_sat,
                0.08 + 0.10 * o2_sat,
                0.22 - 0.06 * o2_sat,
                1.0,
            ];
            let rbc_dimple = [
                rbc_col[0] * 0.72,
                rbc_col[1] * 0.68,
                rbc_col[2] * 0.78,
                1.0,
            ];
            // Smooth plump biconcave discoid RBC (smooth torus hemoglobin rim + recessed biconcave center)
            push_torus_inst(&mut out.opaque_tori, Vec3::new(x, y, z), axis, 0.74, 1.12, rbc_col, [5.0, 0.34, 0.46, 0.0]);
            push_sphere_inst(&mut out.opaque_spheres, Vec3::new(x, y, z), Vec3::new(0.62, 0.16, 0.62), rot, rbc_dimple, [5.0, 0.38, 0.34, 0.0]);
        }
        // O2 (ruby crimson) diffusing downward from air -> capillary; CO2 (violet-cyan) diffusing upward capillary -> air
        for g_i in 0..10usize {
            let p = (((g_i as f32 * 0.19 + t_s * 0.45 * blood_rate) % 1.0) + 1.0) % 1.0;
            let x = -4.5 + (g_i as f32) * 1.0;
            let r_x = cell_transverse_radius_at_x(x, hx, ryz, m.furrow_pinch);
            let y_air = r_x + 0.85;
            let y_cap = cap_y + 0.35;
            if g_i % 2 == 0 {
                let y = y_air - p * (y_air - y_cap);
                push_sphere_inst(&mut out.opaque_spheres, Vec3::new(x, y, 0.4), Vec3::splat(0.14), Quat::IDENTITY, [0.98, 0.26, 0.26, 1.0], [5.0, 0.18, 0.65, 0.0]);
            } else {
                let y = y_cap + p * (y_air - y_cap);
                push_sphere_inst(&mut out.opaque_spheres, Vec3::new(x, y, -0.4), Vec3::splat(0.13), Quat::IDENTITY, [0.54, 0.66, 0.98, 1.0], [5.0, 0.20, 0.62, 0.0]);
            }
        }
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::PlasmaMembrane,
            world_pos: Vec3::new(0.0, ryz + 1.35, 0.0),
            label: "DPPC Surfactant Film",
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::LipidDropletErgosterol,
            world_pos: Vec3::new(3.2, 2.2, 0.0),
            label: "Lamellar Surfactant Bodies",
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::MotorCargoVesicle,
            world_pos: Vec3::new(0.0, cap_y - 1.6, 0.0),
            label: "Capillary RBCs (O2 / CO2)",
        });
    }

    // 14g. Cnidarian Cnidocyte: 150-Bar Pressurized Nematocyst Capsule, Cnidocil Trigger & Barbed Harpoon Eversion
    if ct == CellType::CnidarianCnidocyte {
        let hy = crate::organelles::cnidocyte_half_y(m);
        let bend = m.cnidocyte_trigger_bend;
        let dis = m.cnidocyte_discharge;
        let (cap_c, cap_scale) = crate::organelles::cnidocyte_nematocyst_capsule(m);
        let (cap_col, cap_mat) = highlight_if_selected(
            OrganelleKind::ActomyosinCortex,
            selected_kind,
            [0.44, 0.86, 0.88, 0.34],
            [5.0, 0.34, 0.62, 12.0],
        );
        let minicol_col = [0.76, 0.94, 0.92, 1.0];
        let venom_col = [0.92, 0.26, 0.56, 1.0];
        let gold_col = [0.98, 0.80, 0.34, 1.0];

        if vis.is_visible(OrganelleKind::ActomyosinCortex) {
            // Pressurized minicollagen nematocyst capsule + 3 reinforcing circumferential bands
            push_sphere_inst(
                &mut out.translucent_spheres,
                cap_c,
                cap_scale,
                Quat::IDENTITY,
                cap_col,
                cap_mat,
            );
            for ring_i in [-1.0_f32, 0.0, 1.0] {
                let ry = cap_c.y + ring_i * (cap_scale.y * 0.54);
                let rr = cap_scale.x * (1.0 - (ring_i * 0.54).powi(2)).max(0.25).sqrt() * 1.02;
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(cap_c.x, ry, cap_c.z),
                    Vec3::Y,
                    rr,
                    0.068,
                    24,
                    minicol_col,
                    [5.0, 0.24, 0.55, 0.0],
                );
            }
            // Osmotic poly-gamma-glutamate glowing pressurized core (diminishes cleanly upon discharge)
            let osm_alpha = (0.48 * (1.0 - 0.72 * dis)).clamp(0.10, 0.50);
            push_sphere_inst(
                &mut out.translucent_spheres,
                cap_c,
                cap_scale * 0.62,
                Quat::IDENTITY,
                [0.24, 0.86, 0.96, osm_alpha],
                [5.0, 0.38, 0.65, 0.0],
            );

            // Tightly coiled internal harpoon tubule (unwinds top-down as 1.0 - dis decreases)
            let total_coil = 34usize;
            let active_coil = ((1.0 - dis * 0.94) * total_coil as f32).round().max(2.0) as usize;
            let mut prev_coil: Option<Vec3> = None;
            for c_i in 0..=active_coil {
                let f = c_i as f32 / total_coil as f32;
                let a = f * 5.2 * std::f32::consts::TAU;
                let py = cap_c.y - cap_scale.y * 0.68 + f * cap_scale.y * 1.28;
                let r_profile = cap_scale.x * 0.62 * (1.0 - ((f - 0.48) * 1.65).powi(2)).max(0.28).sqrt();
                let pt = Vec3::new(cap_c.x + r_profile * a.cos(), py, cap_c.z + r_profile * a.sin());
                if let Some(p0) = prev_coil {
                    push_capsule_inst(&mut out.opaque_capsules, p0, pt, 0.088, gold_col, [5.0, 0.25, 0.52, 0.0]);
                }
                prev_coil = Some(pt);
            }
        }

        // Apical Nematocyst Collar & Hinged Operculum Lid (snaps open to 117 deg on fire)
        let pore_pos = Vec3::new(0.0, hy - 0.08, -0.25);
        push_ring_capsules(
            &mut out.opaque_capsules,
            pore_pos,
            Vec3::Y,
            1.15,
            0.13,
            22,
            gold_col,
            [5.0, 0.24, 0.55, 0.0],
        );
        let hinge = Vec3::new(-1.15, hy + 0.06, -0.25);
        let open_rad = (dis * 4.2).clamp(0.0, 1.0) * 2.05;
        let lid_rot = Quat::from_rotation_z(open_rad);
        let lid_center = hinge + lid_rot * Vec3::new(1.15, 0.08, 0.0);
        let lid_norm = lid_rot * Vec3::Y;
        push_sphere_inst(
            &mut out.opaque_spheres,
            lid_center,
            Vec3::new(1.15, 0.16, 1.15),
            lid_rot,
            [0.92, 0.42, 0.48, 1.0],
            [5.0, 0.28, 0.48, 0.0],
        );
        push_torus_inst(
            &mut out.opaque_tori,
            lid_center,
            lid_norm,
            1.12,
            0.12,
            [0.98, 0.84, 0.62, 1.0],
            [5.0, 0.24, 0.52, 0.0],
        );

        // Mechanosensory Cnidocil Trigger Hair & 8 Stepped Stereovilli Collar
        let cil_base = Vec3::new(2.35, hy - 0.12, 0.45);
        for sv_i in 0..8usize {
            let a = sv_i as f32 * std::f32::consts::TAU / 8.0;
            let sv_p0 = cil_base + Vec3::new(0.62 * a.cos(), -0.10, 0.62 * a.sin());
            let sv_h = 1.45 + 0.35 * ((sv_i % 3) as f32 * 0.5);
            let sv_p1 = sv_p0 + Vec3::new(0.22 * bend + 0.08 * a.cos(), sv_h, 0.08 * a.sin());
            push_capsule_inst(&mut out.opaque_capsules, sv_p0, sv_p1, 0.075, [0.96, 0.64, 0.44, 1.0], [5.0, 0.28, 0.45, 0.0]);
        }
        let cil_tip = cil_base + Vec3::new(2.75 * bend, 4.15 - 1.35 * bend, 0.32 * bend);
        let cil_ctrl = cil_base.lerp(cil_tip, 0.52) + Vec3::new(-0.35 * bend, 0.85, 0.0);
        push_curved_branch(
            &mut out.opaque_capsules,
            cil_base,
            cil_ctrl,
            cil_tip,
            0.145,
            0.052,
            6,
            [0.24, 0.94, 0.90, 1.0],
            [5.0, 0.22, 0.60, 0.0],
        );
        push_sphere_inst(&mut out.opaque_spheres, cil_tip, Vec3::splat(0.14), Quat::IDENTITY, gold_col, [5.0, 0.20, 0.65, 0.0]);

        // Prey stimulus contact orb + Ca2+ trigger sparks racing from bent cnidocil into the capsule collar
        if bend > 0.15 {
            push_sphere_inst(
                &mut out.translucent_spheres,
                cil_tip + Vec3::new(0.85, 0.35, 0.12),
                Vec3::splat(0.82),
                Quat::IDENTITY,
                [0.98, 0.72, 0.36, 0.38 * bend],
                [5.0, 0.38, 0.52, 0.0],
            );
            for sp_i in 0..5usize {
                let frac = (((sp_i as f32 * 0.22 + t_s * 1.8) % 1.0) + 1.0) % 1.0;
                let p = cil_tip.lerp(cil_base, frac).lerp(pore_pos, (frac - 0.5).max(0.0));
                push_sphere_inst(&mut out.opaque_spheres, p, Vec3::splat(0.115), Quat::IDENTITY, [0.98, 0.94, 0.36, 1.0], [5.0, 0.18, 0.72, 0.0]);
            }
        }

        // Explosive Harpoon Eversion: Butt Shaft, 3 Splaying Stylet Barbs, Barbed Venom Tubule & Venom Jet Spray
        if dis > 0.02 {
            let butt_ext = (dis * 2.5).clamp(0.0, 1.0);
            let butt_p0 = Vec3::new(0.0, hy - 0.25, -0.25);
            let butt_p1 = Vec3::new(0.0, hy + 2.95 * butt_ext, -0.25);
            push_capsule_inst(&mut out.opaque_capsules, butt_p0, butt_p1, 0.26, [0.94, 0.78, 0.44, 1.0], [5.0, 0.24, 0.52, 0.0]);

            // 3 Flaring Basal Stylets (Trocar spines)
            let flare_frac = ((dis - 0.08) / 0.35).clamp(0.0, 1.0);
            let splay = 0.22 + flare_frac * 0.95;
            for b_i in 0..3usize {
                let a = b_i as f32 * std::f32::consts::TAU / 3.0 + 0.4;
                let root = butt_p1 - Vec3::Y * 0.35;
                let dir = Vec3::new(splay.sin() * a.cos(), splay.cos(), splay.sin() * a.sin()).normalize_or_zero();
                let barb_tip = root + dir * (1.75 * butt_ext);
                push_capsule_inst(&mut out.opaque_capsules, root, barb_tip, 0.13, venom_col, [5.0, 0.22, 0.58, 0.0]);
                push_sphere_inst(&mut out.opaque_spheres, barb_tip, Vec3::splat(0.11), Quat::IDENTITY, gold_col, [5.0, 0.20, 0.62, 0.0]);
            }

            // Everting Barbed Venom Tubule rising +9.2 um cleanly out of the butt
            let tub_ext = ((dis - 0.20) / 0.80).clamp(0.0, 1.0);
            if tub_ext > 0.01 {
                let total_segs = 18usize;
                let mut prev_t = butt_p1;
                for t_i in 1..=total_segs {
                    let frac = t_i as f32 / total_segs as f32;
                    let cur_y = butt_p1.y + frac * (9.2 * tub_ext);
                    let w_x = 0.28 * (frac * 5.0 - t_s * 3.5).sin() * frac * tub_ext;
                    let w_z = 0.24 * (frac * 4.2 + t_s * 3.0).cos() * frac * tub_ext;
                    let pt = Vec3::new(w_x, cur_y, -0.25 + w_z);
                    let r_seg = (0.14 - 0.07 * frac).max(0.055);
                    push_capsule_inst(&mut out.opaque_capsules, prev_t, pt, r_seg, [0.98, 0.68, 0.34, 1.0], [5.0, 0.24, 0.56, 0.0]);
                    // Staggered recurved helical micro-barbs along the everted shaft
                    if t_i < total_segs && tub_ext > 0.25 {
                        let ba = t_i as f32 * 1.15;
                        let barb_vec = Vec3::new(0.42 * ba.cos(), -0.34, 0.42 * ba.sin());
                        push_capsule_inst(&mut out.opaque_capsules, pt, pt + barb_vec, 0.036, venom_col, [5.0, 0.22, 0.58, 0.0]);
                    }
                    prev_t = pt;
                }
                push_sphere_inst(&mut out.opaque_spheres, prev_t, Vec3::splat(0.16), Quat::IDENTITY, gold_col, [5.0, 0.18, 0.68, 0.0]);

                // Neurotoxin / Actinoporin venom spray plume jetting out from needle tip
                if dis > 0.52 {
                    let spray_gain = ((dis - 0.52) / 0.48).clamp(0.0, 1.0);
                    for v_i in 0..14usize {
                        let phase = (((v_i as f32 * 0.14 + t_s * 1.6) % 1.0) + 1.0) % 1.0;
                        let a = v_i as f32 * 2.39996 + t_s * 1.2;
                        let spread = 0.25 + 1.45 * phase;
                        let vp = prev_t + Vec3::new(spread * a.cos(), 0.35 + phase * 2.1, spread * a.sin());
                        let v_col = if v_i % 2 == 0 {
                            [0.98, 0.28, 0.62, 0.92 * spray_gain]
                        } else {
                            [0.36, 0.96, 0.72, 0.92 * spray_gain]
                        };
                        push_sphere_inst(&mut out.opaque_spheres, vp, Vec3::splat(0.11 * spray_gain), Quat::IDENTITY, v_col, [5.0, 0.20, 0.64, 0.0]);
                    }
                }
            }
        }

        // Basal tentacle ectodermal mesoglea lamina pad + 6 radially tucked myoneme hemidesmosome anchors
        let basal_y = -hy - 0.18;
        push_sphere_inst(
            &mut out.translucent_spheres,
            Vec3::new(0.0, basal_y, 0.0),
            Vec3::new(2.85, 0.16, 2.85),
            Quat::IDENTITY,
            [0.44, 0.72, 0.82, 0.34],
            [5.0, 0.42, 0.38, 0.0],
        );
        push_ring_capsules(
            &mut out.translucent_capsules,
            Vec3::new(0.0, basal_y, 0.0),
            Vec3::Y,
            2.75,
            0.095,
            20,
            [0.52, 0.80, 0.88, 0.52],
            [5.0, 0.38, 0.42, 0.0],
        );
        for m_i in 0..6usize {
            let a = m_i as f32 * std::f32::consts::TAU / 6.0 + 0.25;
            let p_inner = Vec3::new(0.45 * a.cos(), basal_y + 0.14, 0.45 * a.sin());
            let p_outer = Vec3::new(2.65 * a.cos(), basal_y + 0.02, 2.65 * a.sin());
            push_capsule_inst(
                &mut out.translucent_capsules,
                p_inner,
                p_outer,
                0.105,
                [0.56, 0.84, 0.90, 0.56],
                [5.0, 0.36, 0.44, 0.0],
            );
        }

        out.pickables.push(PickableBody {
            kind: OrganelleKind::PlasmaMembrane,
            center: cil_base + Vec3::Y * 1.8,
            radius_um: 1.5,
            speed_um_s: 0.0,
            extra_note: "Mechanosensory Cnidocil Trigger & 8 Stereovilli".to_string(),
        });
        out.pickables.push(PickableBody {
            kind: OrganelleKind::ActomyosinCortex,
            center: cap_c,
            radius_um: 2.8,
            speed_um_s: 0.0,
            extra_note: format!(
                "150-Bar Minicollagen Capsule (Eversion {:.0}%)",
                dis * 100.0
            ),
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::PlasmaMembrane,
            world_pos: cil_tip + Vec3::new(1.1, 0.5, 0.0),
            label: if bend > 0.3 { "Cnidocil Trigger (FIRING!)" } else { "Cnidocil Trigger & Stereovilli" },
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::ActomyosinCortex,
            world_pos: Vec3::new(-3.2, 1.4, 0.0),
            label: "150-Bar Nematocyst Capsule",
        });
        if dis > 0.25 {
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::MotorCargoVesicle,
                world_pos: Vec3::new(0.2, hy + 3.2 + 6.5 * ((dis - 0.20) / 0.80).clamp(0.0, 1.0), 0.0),
                label: "Everting Barbed Venom Harpoon",
            });
        } else {
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ActomyosinCortex,
                world_pos: Vec3::new(-1.5, hy + 0.8, 0.0),
                label: "Hinged Operculum Lid",
            });
        }
    }

    // 14h. Mature Anucleate Erythrocyte (Red Blood Cell): Spectrin-Ankyrin Cortical Mesh & Hemoglobin
    if ct == CellType::Erythrocyte {
        let r_max = m.half_axis_x_um.max(3.5);
        let spec_col = [0.96, 0.72, 0.42, 1.0];
        let ank_col = [0.98, 0.86, 0.48, 1.0];
        if vis.is_visible(OrganelleKind::ActomyosinCortex) {
            let (s_col, s_mat) = highlight_if_selected(
                OrganelleKind::ActomyosinCortex,
                selected_kind,
                spec_col,
                [2.25, 0.28, 0.48, 0.0],
            );
            let band3_col = [0.94, 0.56, 0.34, 1.0];
            let spectrin_visible = |p: Vec3| -> bool {
                match vis.cutaway_mode {
                    CutawayMode::EquatorialWedge => !(p.y > -0.05 && p.z > -0.05),
                    CutawayMode::CoronalHalf => p.z <= 0.02,
                    CutawayMode::InteractiveZSlice => p.z <= vis.slice_z_um + 0.08,
                    CutawayMode::IntactCell => true,
                }
            };
            // 3-tier staggered triangulated geodesic alpha2-beta2 spectrin-actin-ankyrin cortical lattice
            // contoured flush inside both upper & lower biconcave plasma membrane leaflets.
            let tiers: [(f32, f32); 3] = [
                (r_max * 0.28, 0.0),
                (r_max * 0.56, std::f32::consts::PI / 16.0),
                (r_max * 0.80, 0.0),
            ];
            const N_TIER: usize = 16;
            let eval_tier_pt = |tier_idx: usize, v_idx: usize, sign_y: f32| -> Vec3 {
                let (r_t, phase) = tiers[tier_idx];
                let a = (v_idx % N_TIER) as f32 * std::f32::consts::TAU / N_TIER as f32 + phase;
                let half_t =
                    (crate::organelles::erythrocyte_half_thickness_at_r(r_t, r_max) - 0.26).max(0.14);
                let cy = crate::organelles::erythrocyte_camber_y(r_t, r_max, m) + sign_y * half_t;
                Vec3::new(r_t * a.cos(), cy, r_t * a.sin())
            };
            for sign_y in [-1.0_f32, 1.0_f32] {
                // Circumferential spectrin tetramers + 4.1R / short F-actin junctional complexes at every vertex
                for t_i in 0..tiers.len() {
                    for v_i in 0..N_TIER {
                        let p0 = eval_tier_pt(t_i, v_i, sign_y);
                        let p1 = eval_tier_pt(t_i, v_i + 1, sign_y);
                        if spectrin_visible(p0) {
                            push_sphere_inst(
                                &mut out.opaque_spheres,
                                p0,
                                Vec3::splat(if t_i == 2 { 0.082 } else { 0.074 }),
                                Quat::IDENTITY,
                                ank_col,
                                [2.25, 0.22, 0.58, 0.0],
                            );
                        }
                        if spectrin_visible(p0) && spectrin_visible(p1) {
                            push_capsule_inst(&mut out.opaque_capsules, p0, p1, 0.038, s_col, s_mat);
                            if (v_i + t_i) % 2 == 0 {
                                let mid = 0.5 * (p0 + p1);
                                push_sphere_inst(
                                    &mut out.opaque_spheres,
                                    mid,
                                    Vec3::splat(0.052),
                                    Quat::IDENTITY,
                                    band3_col,
                                    [2.25, 0.24, 0.54, 0.0],
                                );
                            }
                        }
                    }
                }
                // Staggered diagonal triangulated spectrin struts forming pseudo-hexagonal tiles between tiers
                for t_i in 0..(tiers.len() - 1) {
                    for v_i in 0..N_TIER {
                        let p_in = eval_tier_pt(t_i, v_i, sign_y);
                        let (out_a, out_b) = if t_i == 0 {
                            (v_i, (v_i + N_TIER - 1) % N_TIER)
                        } else {
                            (v_i, (v_i + 1) % N_TIER)
                        };
                        for o_idx in [out_a, out_b] {
                            let p_out = eval_tier_pt(t_i + 1, o_idx, sign_y);
                            if spectrin_visible(p_in) && spectrin_visible(p_out) {
                                push_capsule_inst(&mut out.opaque_capsules, p_in, p_out, 0.036, s_col, s_mat);
                            }
                        }
                    }
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ActomyosinCortex,
                center: Vec3::new(r_max * 0.60, -(crate::organelles::erythrocyte_half_thickness_at_r(r_max * 0.60, r_max) - 0.22), 0.0),
                radius_um: 1.2,
                speed_um_s: 0.0,
                extra_note: "Spectrin-Actin-Ankyrin Triangulated Geodesic Lattice (4.1R & Band 3 Anchors)".to_string(),
            });
        }
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::PlasmaMembrane,
            world_pos: Vec3::new(0.0, crate::organelles::erythrocyte_half_thickness_at_r(0.0, r_max) + 0.45, 0.0),
            label: "Biconcave Pallor Dimple",
        });
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::MotorCargoVesicle,
            world_pos: Vec3::new(r_max * 0.72, 1.35, 0.0),
            label: "Hemoglobin Tetramers (270M/cell)",
        });
    }

    // 14i..14w. Distinct 3D Ultrastructure for All 15 Expanded Cell Lineages
    let anim_t = world.sim_time_s as f32;
    let trig_p = m.cnidocyte_discharge;
    match ct {
        CellType::Photoreceptor => {
            // 14 stacked luminous Rhodopsin Outer-Segment discs (+Y) with basal-to-apical maturation gradient &
            // photon-flux bleaching response (world.params.turgor_pressure_mpa), peripherin-2/ROM1 rim rings,
            // 9+0 connecting cilium + axoneme backbone, & basal synaptic ribbon
            let photon_flux = world.params.turgor_pressure_mpa.clamp(0.0, 1.0);
            for d_i in 0..14usize {
                let u_age = d_i as f32 / 13.0;
                let y = 3.2 + d_i as f32 * 0.46;
                let alt = if d_i % 2 == 0 { 1.0 } else { 0.94 };
                let bleach = photon_flux * (0.35 + 0.65 * (0.5 + 0.5 * (anim_t * 3.0 - u_age * 2.5).sin()));
                let disc_col = [
                    ((0.76 - 0.18 * u_age) + 0.20 * bleach).min(1.0) * alt,
                    ((0.42 - 0.08 * u_age) + 0.46 * bleach).min(1.0) * alt,
                    ((0.96 - 0.06 * u_age) - 0.34 * bleach).max(0.20) * alt,
                    1.0,
                ];
                let disc_r = 2.42 - 0.08 * u_age;
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    Vec3::new(0.0, y, 0.0),
                    Vec3::new(disc_r, 0.12, disc_r),
                    Quat::IDENTITY,
                    disc_col,
                    [5.0, 0.24, 0.66, 17.0],
                );
                let rim_col = [
                    (0.92 - 0.14 * u_age + 0.08 * bleach).min(1.0),
                    (0.66 - 0.12 * u_age + 0.28 * bleach).min(1.0),
                    1.0 - 0.24 * bleach,
                    1.0,
                ];
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(0.0, y, 0.0),
                    Vec3::Y,
                    disc_r * 0.98,
                    0.048,
                    28,
                    rim_col,
                    [5.0, 0.18, 0.72, 0.0],
                );
            }
            // Incident photon wavelets striking outer-segment discs proportional to Photon Flux slider
            let n_photons = 3 + (photon_flux * 7.0) as usize;
            for p_i in 0..n_photons {
                let phase = (((p_i as f32 / n_photons as f32) + anim_t * (0.65 + photon_flux)) % 1.0 + 1.0) % 1.0;
                let a = p_i as f32 * golden;
                let y = 3.4 + (p_i as f32 % 5.0) * 1.35;
                let x = 6.2 - phase * 4.4;
                let z = 1.6 * a.sin();
                push_capsule_inst(
                    &mut out.translucent_capsules,
                    Vec3::new(x + 0.45, y + 0.15, z),
                    Vec3::new(x - 0.45, y - 0.15, z),
                    0.06,
                    [0.98, 0.92, 0.36, 0.68],
                    [5.0, 0.18, 0.85, 0.0],
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    Vec3::new(x - 0.45, y - 0.15, z),
                    Vec3::splat(0.11),
                    Quat::IDENTITY,
                    [1.0, 0.96, 0.48, 1.0],
                    [5.0, 0.16, 0.88, 0.0],
                );
            }
            // 9+0 Connecting cilium bridging Inner Segment ellipsoid (y<=2.15) to Outer Segment discs (y>=3.2)
            // plus distal 9+0 axoneme backbone ascending along the lateral edge of the outer-segment stack
            push_capsule_inst(
                &mut out.opaque_capsules,
                Vec3::new(-0.9, 1.65, 0.0),
                Vec3::new(-0.9, 3.35, 0.0),
                0.24,
                [0.46, 0.84, 0.86, 1.0],
                [5.0, 0.24, 0.58, 0.0],
            );
            push_capsule_inst(
                &mut out.opaque_capsules,
                Vec3::new(-0.9, 3.35, 0.0),
                Vec3::new(-2.35, 3.65, 0.0),
                0.15,
                [0.46, 0.84, 0.86, 1.0],
                [5.0, 0.24, 0.58, 0.0],
            );
            push_capsule_inst(
                &mut out.opaque_capsules,
                Vec3::new(-2.35, 3.65, 0.0),
                Vec3::new(-2.30, 8.65, 0.0),
                0.13,
                [0.44, 0.82, 0.88, 1.0],
                [5.0, 0.24, 0.58, 0.0],
            );
            // Basal body ring at base of connecting cilium + 9-fold ciliary transition-zone Y-links + striated ciliary rootlet
            push_ring_capsules(
                &mut out.opaque_capsules,
                Vec3::new(-0.9, 1.65, 0.0),
                Vec3::Y,
                0.38,
                0.08,
                14,
                [0.58, 0.92, 0.88, 1.0],
                [5.0, 0.22, 0.62, 0.0],
            );
            for y_i in 0..9usize {
                let a = y_i as f32 * std::f32::consts::TAU / 9.0;
                let (sa, ca) = a.sin_cos();
                let y_link_y = 2.48;
                let p_in = Vec3::new(-0.9 + 0.24 * ca, y_link_y, 0.24 * sa);
                let p_out = Vec3::new(-0.9 + 0.56 * ca, y_link_y, 0.56 * sa);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    p_in,
                    p_out,
                    0.036,
                    [0.64, 0.96, 0.92, 1.0],
                    [5.0, 0.20, 0.68, 0.0],
                );
            }
            // Crown of 8 actin-cored Calyceal Processes rising from apical inner-segment shoulder, contouring strictly
            // inside the pinched 9+0 connecting-cilium waist (y = 2.48) and fanning gently around the nascent basal discs.
            // Cutaway-clipped (mat_params.x = 2.25) so the front cutaway window stays completely unobstructed.
            let r_base_cp = (crate::organelles::photoreceptor_radius_at_y(1.62, m) - 0.96).clamp(2.25, 2.74);
            let r_waist_cp = (crate::organelles::photoreceptor_radius_at_y(2.48, m) - 0.24).clamp(1.78, 2.08);
            let r_tip_cp = (crate::organelles::photoreceptor_radius_at_y(3.88, m) - 0.50).clamp(2.46, 2.62);
            for cp_i in 0..8usize {
                let a = (cp_i as f32 + 0.35) * std::f32::consts::TAU / 8.0;
                let (sa, ca) = a.sin_cos();
                let p0 = Vec3::new(r_base_cp * ca, 1.62, r_base_cp * sa);
                let p1 = Vec3::new(r_waist_cp * ca, 2.48, r_waist_cp * sa);
                let p2 = Vec3::new(r_tip_cp * ca, 3.88, r_tip_cp * sa);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    p0,
                    p1,
                    0.062,
                    [0.72, 0.88, 0.78, 1.0],
                    [2.25, 0.28, 0.56, 0.0],
                );
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    p1,
                    p2,
                    0.048,
                    [0.78, 0.92, 0.84, 1.0],
                    [2.25, 0.26, 0.58, 0.0],
                );
            }
            push_capsule_inst(
                &mut out.opaque_capsules,
                Vec3::new(-0.9, 1.60, 0.0),
                Vec3::new(-0.75, -0.25, 0.0),
                0.11,
                [0.52, 0.78, 0.82, 1.0],
                [5.0, 0.30, 0.50, 0.0],
            );
            // Basal synaptic spherule: curved horseshoe synaptic ribbon + tethered glutamate vesicles
            let mut prev_r = Vec3::new(-0.85, -8.55, 0.0);
            for r_i in 1..=8usize {
                let u = r_i as f32 / 8.0;
                let a = std::f32::consts::PI * u;
                let next_r = Vec3::new(-0.85 * a.cos(), -8.55 - 0.42 * a.sin(), 0.0);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    prev_r,
                    next_r,
                    0.15,
                    [0.98, 0.82, 0.38, 1.0],
                    [5.0, 0.22, 0.62, 0.0],
                );
                prev_r = next_r;
            }
            for v_i in 0..6usize {
                let a = std::f32::consts::PI * (v_i as f32 + 0.5) / 6.0;
                let vp = Vec3::new(-1.05 * a.cos(), -8.45 - 0.68 * a.sin(), if v_i % 2 == 0 { 0.24 } else { -0.24 });
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    vp,
                    Vec3::splat(0.14),
                    Quat::IDENTITY,
                    [0.96, 0.88, 0.54, 1.0],
                    [5.0, 0.24, 0.64, 0.0],
                );
            }
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::LipidDropletErgosterol,
                world_pos: Vec3::new(0.0, 6.8, 0.0),
                label: "Rhodopsin Outer-Segment Discs",
            });
        }
        CellType::Cardiomyocyte => {
            // 4 striated cardiac myofibrils (pattern_id = 14 Myosin-II A-band helical crowns + M-line + F-actin I-band + Z-discs)
            // + transverse T-tubule / SR dyad Ca2+ sparks paced by Pacemaker Rhythm slider + folded Cx43 intercalated discs
            let rhythm = 2.2 + 5.6 * world.params.turgor_pressure_mpa.clamp(0.0, 1.0);
            let sys_wave = (0.5 + 0.5 * (anim_t * rhythm).sin()).powf(1.4);
            let beat = if m.motility_active {
                1.0 - 0.16 * sys_wave
            } else {
                1.0 - 0.07 * sys_wave
            };
            let sac_len = 4.65 * beat;
            let x_z = [-2.0 * sac_len, -sac_len, 0.0, sac_len, 2.0 * sac_len];
            let fibril_centers = [
                (1.95_f32, -1.45_f32),
                (-1.95_f32, -1.45_f32),
                (1.45_f32, 1.75_f32),
                (-1.45_f32, 1.75_f32),
            ];
            let z_col = [0.98, 0.80, 0.28, 1.0];
            let myosin_col = [0.88, 0.24, 0.34, 1.0];
            let actin_col = [0.46, 0.88, 0.96, 1.0];
            let sr_col = [0.54, 0.74, 0.98, 1.0];
            for &(fy, fz) in &fibril_centers {
                for &zx in &x_z {
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(zx, fy, fz),
                        Vec3::X,
                        0.72,
                        0.095,
                        18,
                        z_col,
                        [5.0, 0.24, 0.58, 0.0],
                    );
                }
                for s_i in 0..4usize {
                    let xa = x_z[s_i];
                    let xb = x_z[s_i + 1];
                    let xc = 0.5 * (xa + xb);
                    let a_half = 1.48 * (0.94 + 0.06 * beat);
                    // Central Myosin-II A-band thick filaments (pattern_id = 14) + M-line ring
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        Vec3::new(xc - a_half, fy, fz),
                        Vec3::new(xc + a_half, fy, fz),
                        0.28,
                        myosin_col,
                        [5.0, 0.26, 0.58, 14.0],
                    );
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(xc, fy, fz),
                        Vec3::X,
                        0.42,
                        0.065,
                        14,
                        [0.96, 0.52, 0.56, 1.0],
                        [5.0, 0.24, 0.55, 0.0],
                    );
                    // 6 thin F-actin filaments anchored into adjacent Z-discs overlapping the A-band
                    for a_i in 0..6usize {
                        let ang = a_i as f32 * std::f32::consts::TAU / 6.0;
                        let oy = 0.52 * ang.cos();
                        let oz = 0.52 * ang.sin();
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            Vec3::new(xa + 0.05, fy + oy, fz + oz),
                            Vec3::new(xc - 0.22 * beat, fy + oy, fz + oz),
                            0.048,
                            actin_col,
                            [5.0, 0.28, 0.52, 0.0],
                        );
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            Vec3::new(xb - 0.05, fy + oy, fz + oz),
                            Vec3::new(xc + 0.22 * beat, fy + oy, fz + oz),
                            0.048,
                            actin_col,
                            [5.0, 0.28, 0.52, 0.0],
                        );
                    }
                }
            }
            // Wide Z-disc-plane T-Tubules & Dyad SR Ca2+ release sparks
            for &zx in &x_z[1..4] {
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(zx, 0.0, 0.0),
                    Vec3::X,
                    m.radius_yz_um * 0.90,
                    0.088,
                    28,
                    sr_col,
                    [2.25, 0.26, 0.56, 0.0],
                );
                if sys_wave > 0.45 {
                    for &(fy, fz) in &fibril_centers {
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            Vec3::new(zx, fy + 0.55, fz),
                            Vec3::splat(0.14 + 0.14 * sys_wave),
                            Quat::IDENTITY,
                            [0.42, 0.98, 0.72, 1.0],
                            [5.0, 0.14, 0.88, 0.0],
                        );
                    }
                }
            }
            // Stepped folded Cx43 / N-cadherin Intercalated Discs seated flush at ±hx inside sarcolemma bevel
            for sx in [-1.0_f32, 1.0_f32] {
                let px = sx * (m.half_axis_x_um - 0.55);
                for (step_i, &r_disc) in [3.45_f32, 2.25, 1.15].iter().enumerate() {
                    let step_x = px - sx * (step_i as f32 * 0.22);
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(step_x, 0.0, 0.0),
                        Vec3::X,
                        r_disc,
                        0.15,
                        24,
                        [0.98, 0.82, 0.34, 1.0],
                        [5.0, 0.20, 0.72, 0.0],
                    );
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ActomyosinCortex,
                center: Vec3::new(m.half_axis_x_um - 0.65, 0.0, 0.0),
                radius_um: 2.2,
                speed_um_s: 0.0,
                extra_note: "Stepped Cx43 Gap-Junction Intercalated Disc & Striated Sarcomeres".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ActomyosinCortex,
                world_pos: Vec3::new(m.half_axis_x_um - 0.6, 3.6, 0.0),
                label: "Intercalated Disc (Cx43) & Sarcomeres",
            });
        }
        CellType::Spermatozoon => {
            // Sculpted cutaway-clipped crescent Acrosomal Cap hood (rendered in MembraneMeshCache)
            // framed by crisp equatorial segment collar & delicate outer-acrosomal contour rim rings
            let acro_rim_col = if trig_p > 0.05 { [1.0, 0.92, 0.44, 1.0] } else { [0.58, 0.96, 0.88, 1.0] };
            for &(ax, thick) in &[
                (-1.25_f32, 0.072_f32),
                (-2.55_f32, 0.036_f32),
                (-3.95_f32, 0.032_f32),
                (-5.05_f32, 0.030_f32),
            ] {
                let u = ((ax + 5.78) / 4.53).clamp(0.0, 1.0);
                let nose = (u / 0.16).clamp(0.0, 1.0);
                let nose_cap = (1.0 - (1.0 - nose).powi(2)).max(0.0).sqrt();
                let eq_taper = 0.78 - 0.20 * u * u;
                let ar = cell_transverse_radius_at_x(ax, m.half_axis_x_um, m.radius_yz_um, 0.0)
                    * eq_taper
                    * nose_cap;
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(ax, 0.0, 0.0),
                    Vec3::X,
                    ar,
                    thick,
                    22,
                    acro_rim_col,
                    [2.25, 0.22, 0.68, 0.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::GolgiApparatus,
                center: Vec3::new(-3.85, 0.0, 0.0),
                radius_um: 2.1,
                speed_um_s: 0.0,
                extra_note: "Golgi-Derived Acrosomal Cap (Acrosin & Hyaluronidase Secretory Vesicle)".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::GolgiApparatus,
                world_pos: Vec3::new(-4.35, 2.35, 0.0),
                label: "Acrosomal Cap (Modified Golgi)",
            });
            if trig_p > 0.05 {
                // Forward-dispersing acrosin/hyaluronidase exocytosis plume during acrosome reaction
                for b_i in 0..14usize {
                    let a = b_i as f32 * golden;
                    let frac = (b_i as f32 + 1.0) / 14.0;
                    let radial = (0.35 + 1.45 * frac) * trig_p;
                    let spread = Vec3::new(
                        -6.05 - trig_p * (0.45 + 2.6 * frac),
                        radial * a.sin(),
                        radial * a.cos(),
                    );
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        spread,
                        Vec3::splat(0.16 - 0.04 * frac),
                        Quat::IDENTITY,
                        [0.98, 0.88, 0.32, 1.0],
                        [5.0, 0.20, 0.75, 0.0],
                    );
                }
            }
            // Neck centriole collar + continuous central 9+2 axoneme core running from neck through midpiece to annulus
            push_ring_capsules(
                &mut out.opaque_capsules,
                Vec3::new(5.15, 0.0, 0.0),
                Vec3::X,
                0.55,
                0.10,
                16,
                [0.54, 0.88, 0.84, 1.0],
                [5.0, 0.24, 0.60, 0.0],
            );
            push_capsule_inst(
                &mut out.opaque_capsules,
                Vec3::new(5.0, 0.0, 0.0),
                Vec3::new(10.6, 0.0, 0.0),
                0.24,
                [0.38, 0.82, 0.68, 1.0],
                [5.0, 0.28, 0.54, 0.0],
            );
            // Continuous tight helical mitochondrial sheath (7.5 turns, 72 connected segments) coiled snugly around the midpiece axoneme
            let helix_segs = 72usize;
            let helix_turns = 7.5_f32;
            let mut prev_h = {
                let x = 5.35_f32;
                let r = 0.72_f32;
                Vec3::new(x, 0.0, r)
            };
            for s_i in 1..=helix_segs {
                let u = s_i as f32 / helix_segs as f32;
                let ang = u * std::f32::consts::TAU * helix_turns;
                let x = 5.35 + u * 5.15;
                let taper = 0.84 + 0.16 * (u * std::f32::consts::PI).sin();
                let r = 0.86 * taper;
                let next_h = Vec3::new(x, r * ang.sin(), r * ang.cos());
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    prev_h,
                    next_h,
                    0.22,
                    [0.78, 0.40, 0.24, 1.0],
                    [5.0, 0.32, 0.50, 19.0],
                );
                prev_h = next_h;
            }
            // Annulus ring marking the midpiece -> principal piece junction
            push_ring_capsules(
                &mut out.opaque_capsules,
                Vec3::new(10.6, 0.0, 0.0),
                Vec3::X,
                0.76,
                0.10,
                18,
                [0.86, 0.68, 0.38, 1.0],
                [5.0, 0.24, 0.60, 0.0],
            );
            // Smoothly emerging undulating 9+2 flagellum principal piece (with fibrous sheath ribs) & tapered end piece
            let tail_segs = 36usize;
            let mut prev = Vec3::new(10.6, 0.0, 0.0);
            for t_i in 1..=tail_segs {
                let u = t_i as f32 / tail_segs as f32;
                let x = 10.6 + u * 15.4;
                let env = (u * 1.6).min(1.0);
                let phase = u * 7.6 - anim_t * 6.2;
                let wave_y = 1.85 * env * phase.sin();
                let wave_z = 0.32 * env * (phase * 0.88).cos();
                let next = Vec3::new(x, wave_y, wave_z);
                let rad = (0.24 * (1.0 - 0.72 * u)).max(0.065);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    prev,
                    next,
                    rad,
                    [0.38, 0.82, 0.68, 1.0],
                    [5.0, 0.28, 0.54, 0.0],
                );
                // Circumferential fibrous-sheath ribs along the proximal principal piece (past annulus -> end piece)
                if (2..=20).contains(&t_i) && t_i % 2 == 0 {
                    let tang = (next - prev).normalize_or(Vec3::X);
                    let mid_p = 0.5 * (prev + next);
                    let rib_r = rad + 0.075 * (1.0 - 0.35 * u);
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        mid_p,
                        tang,
                        rib_r,
                        0.036,
                        12,
                        [0.74, 0.66, 0.44, 1.0],
                        [5.0, 0.26, 0.58, 0.0],
                    );
                }
                prev = next;
            }
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::CiliaMetachronalKineties,
                world_pos: Vec3::new(16.0, 1.6, 0.0),
                label: "9+2 Flagellum, Fibrous Sheath & Helical Midpiece",
            });
        }
        CellType::Hepatocyte => {
            // Flush apical green Bile Canaliculus groove (y = hy - 0.14) with 18 canalicular microvilli & ZO-1 sealing belts,
            // basolateral sinusoidal microvilli (y = -hy + 0.10), abundant CYP450 Smooth ER cisternae, & 12 alpha-glycogen rosettes
            let top_y = m.radius_yz_um - 0.14;
            let bot_y = -m.radius_yz_um + 0.10;
            push_capsule_inst(&mut out.opaque_capsules, Vec3::new(-5.8, top_y, 0.0), Vec3::new(5.8, top_y, 0.0), 0.36, [0.34, 0.86, 0.48, 1.0], [5.0, 0.26, 0.58, 0.0]);
            for mv_i in 0..18usize {
                let x = -5.2 + (mv_i as f32 / 17.0) * 10.4;
                let side = if mv_i % 2 == 0 { 0.46 } else { -0.46 };
                let p0 = Vec3::new(x, top_y - 0.10, side * 0.4);
                let p1 = Vec3::new(x + 0.12 * (anim_t * 2.2 + mv_i as f32).sin(), top_y + 0.78, side * 0.95);
                push_capsule_inst(&mut out.opaque_capsules, p0, p1, 0.085, [0.46, 0.94, 0.58, 1.0], [2.25, 0.28, 0.54, 0.0]);
            }
            // Paired ZO-1 tight-junction belts sealing both banks of the bile canaliculus
            for z_off in [-0.88_f32, 0.88] {
                push_capsule_inst(&mut out.opaque_capsules, Vec3::new(-6.0, top_y - 0.35, z_off), Vec3::new(6.0, top_y - 0.35, z_off), 0.11, [0.36, 0.90, 0.84, 1.0], [2.25, 0.24, 0.56, 0.0]);
            }
            // Basolateral sinusoidal microvilli bordering the Space of Disse
            for s_i in 0..16usize {
                let a = s_i as f32 * golden;
                let r = 1.6 + 3.8 * ((s_i as f32 + 0.5) / 16.0).sqrt();
                let x = r * a.cos();
                let z = r * 0.78 * a.sin();
                push_capsule_inst(&mut out.opaque_capsules, Vec3::new(x, bot_y + 0.08, z), Vec3::new(x, bot_y - 0.88, z), 0.095, [0.88, 0.68, 0.48, 1.0], [5.0, 0.30, 0.48, 0.0]);
            }
            // Clustered multi-granule alpha-glycogen rosettes (4 clustered beta particles each)
            for r_i in 0..12usize {
                let a = r_i as f32 * golden;
                let center = clamp_point_inside_cell_fast(
                    Vec3::new(5.6 * a.cos(), -3.4 + (r_i % 4) as f32 * 2.1, 4.4 * a.sin()),
                    m,
                    amoeba_lobes,
                    amoeba_lut,
                    0.65,
                );
                for sub_i in 0..4usize {
                    let sa = sub_i as f32 * std::f32::consts::FRAC_PI_2 + r_i as f32 * 0.4;
                    let sub_p = center + Vec3::new(0.24 * sa.cos(), 0.16 * (sa * 2.0).sin(), 0.24 * sa.sin());
                    push_sphere_inst(&mut out.opaque_spheres, sub_p, Vec3::splat(0.16), Quat::IDENTITY, [0.98, 0.86, 0.36, 1.0], [5.0, 0.28, 0.54, 0.0]);
                }
            }
            // Amplified Hepatic CYP450 Smooth ER anastomosing tubule network
            if vis.is_visible(OrganelleKind::SmoothEr) {
                for e_i in 0..10usize {
                    let a0 = e_i as f32 * golden;
                    let a1 = a0 + 0.55;
                    let p0 = Vec3::new(-4.8 + (e_i % 5) as f32 * 2.3, -4.4 + (e_i / 5) as f32 * 1.4, -2.8 + 1.8 * a0.sin());
                    let p1 = p0 + Vec3::new(1.4 * a1.cos(), 0.9 * a1.sin(), 1.2 * a0.cos());
                    push_curved_branch(&mut out.opaque_capsules, p0, p0.lerp(p1, 0.5) + Vec3::Y * 0.45, p1, 0.11, 0.095, 4, [0.42, 0.84, 0.88, 1.0], [5.0, 0.28, 0.48, 0.0]);
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ActomyosinCortex,
                center: Vec3::new(0.0, top_y, 0.0),
                radius_um: 1.6,
                speed_um_s: 0.0,
                extra_note: "Apical Bile Canaliculus, Microvilli & ZO-1 Tight-Junction Sealing Belt".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ActomyosinCortex,
                world_pos: Vec3::new(0.0, top_y + 1.4, 0.0),
                label: "Bile Canaliculus & Glycogen Rosettes",
            });
        }
        CellType::PancreaticBeta => {
            // 24 Dense-Core Zinc-Insulin Secretory Granules (translucent halo vesicles enclosing eccentric golden crystalline hexamer cores),
            // membrane K_ATP/Cav1.2 channel complexes, and Ca2+-triggered fusion exocytosis plume on Glucose Spike trigger
            let ca_wave = trig_p.max(((world.params.turgor_pressure_mpa - 0.62) / 0.35).clamp(0.0, 1.0));
            for ins_i in 0..24usize {
                let a = ins_i as f32 * golden;
                let r = 4.4 + (ins_i % 3) as f32 * 1.15 + ca_wave * 2.2;
                let y = 3.8 * ((ins_i as f32 * 1.13).sin());
                let gp = clamp_point_inside_cell_fast(Vec3::new(r * a.cos(), y, r * a.sin()), m, amoeba_lobes, amoeba_lut, 0.55);
                push_sphere_inst(&mut out.translucent_spheres, gp, Vec3::splat(0.52), Quat::IDENTITY, [0.96, 0.96, 0.90, 0.38], [5.0, 0.36, 0.56, 0.0]);
                push_sphere_inst(&mut out.opaque_crystals, gp + Vec3::new(0.06 * a.cos(), -0.04, 0.06 * a.sin()), Vec3::splat(0.28), Quat::from_rotation_y(a), [0.98, 0.88, 0.36, 1.0], [5.0, 0.16, 0.78, 8.0]);
            }
            // Sub-membrane docked readily-releasable pool (RRP) with SNARE collars + surface K_ATP / Cav1.2 ion channels
            for ch_i in 0..8usize {
                let a = ch_i as f32 * std::f32::consts::TAU / 8.0;
                let cp = Vec3::new((m.half_axis_x_um - 0.12) * a.cos(), 1.8 * (ch_i as f32 * 0.9).sin(), (m.radius_yz_um - 0.45) * a.sin());
                push_ring_capsules(&mut out.opaque_capsules, cp, cp.normalize_or(Vec3::X), 0.34, 0.068, 12, if ca_wave > 0.15 { [0.42, 0.98, 0.76, 1.0] } else { [0.54, 0.78, 0.96, 1.0] }, [2.25, 0.22, 0.66, 0.0]);
            }
            if trig_p > 0.05 {
                for p_i in 0..16usize {
                    let a = p_i as f32 * golden;
                    let ep = Vec3::new((9.2 + trig_p * 4.2) * a.cos(), 3.6 * a.sin(), (9.2 + trig_p * 4.2) * a.sin());
                    push_sphere_inst(&mut out.opaque_crystals, ep, Vec3::splat(0.20), Quat::from_rotation_z(a), [0.98, 0.88, 0.34, 1.0], [5.0, 0.18, 0.78, 8.0]);
                    push_sphere_inst(&mut out.translucent_spheres, ep, Vec3::splat(0.36), Quat::IDENTITY, [0.46, 0.96, 0.82, 0.32], [5.0, 0.24, 0.65, 0.0]);
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::MotorCargoVesicle,
                center: Vec3::new(4.8, 1.6, 2.2),
                radius_um: 1.5,
                speed_um_s: 0.0,
                extra_note: "Dense-Core Crystalline Zinc-Insulin Secretory Granules & K_ATP/Cav1.2".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::MotorCargoVesicle,
                world_pos: Vec3::new(5.2, 3.2, 1.8),
                label: "Zinc-Insulin Granules",
            });
        }
        CellType::InnerEarHairCell => {
            // Cuticular F-actin plate seated strictly within apical plateau (hx=6.4, corner_r=4.61 -> rounded surface height),
            // 3 ranked V-chevron rows of graded stereocilia with narrowed ankle rootlets (zero floating tips!),
            // tall 9+2 Kinocilium, actual cadherin-23/PCDH15 Tip Links + MET channel glow, & 2 basal RIBEYE synaptic ribbons
            let hx = m.half_axis_x_um;
            let hy = m.radius_yz_um;
            let corner_r = (hx * 0.72).min(hx * 0.65).max(0.2);
            let flat_r = (hx - corner_r).max(0.2);
            let surface_top_y = |x: f32, z: f32| -> f32 {
                let qx = (x.abs() - flat_r).max(0.0);
                let qz = (z.abs() - (hx * 0.96 - corner_r).max(0.2)).max(0.0);
                let dy = (corner_r * corner_r - qx * qx - qz * qz).max(0.0).sqrt();
                (hy - corner_r) + dy - 0.10
            };
            let sound_sway = 0.72 * (0.3 + 0.85 * world.params.turgor_pressure_mpa) * (anim_t * 6.5).sin();
            // F-actin Cuticular Plate plaque
            push_sphere_inst(&mut out.opaque_spheres, Vec3::new(0.0, hy - 0.42, 0.0), Vec3::new(2.75, 0.24, 2.55), Quat::IDENTITY, [0.92, 0.66, 0.44, 1.0], [2.25, 0.30, 0.48, 0.0]);
            let mut tip_peaks: [[Vec3; 5]; 3] = [[Vec3::ZERO; 5]; 3];
            for row_i in 0..3usize {
                let row_x_off = (row_i as f32 - 1.0) * 0.92;
                let row_h = 1.9 + row_i as f32 * 1.45;
                for c_i in 0..5usize {
                    let z = -1.6 + c_i as f32 * 0.80;
                    // Characteristic cochlear V-chevron stair pattern
                    let v_curve = -0.35 * ((c_i as f32 - 2.0).abs());
                    let x = row_x_off + v_curve;
                    let y0 = surface_top_y(x, z);
                    let p0 = Vec3::new(x, y0 - 0.12, z);
                    let p_ankle = Vec3::new(x, y0 + 0.38, z);
                    let h = row_h + 0.25 * (2.0 - (c_i as f32 - 2.0).abs());
                    let p1 = Vec3::new(x + sound_sway * (0.45 + row_i as f32 * 0.22), y0 + h, z);
                    push_capsule_inst(&mut out.opaque_capsules, p0, p_ankle, 0.11, [0.84, 0.68, 0.40, 1.0], [5.0, 0.28, 0.56, 0.0]);
                    push_capsule_inst(&mut out.opaque_capsules, p_ankle, p1, 0.20, [0.92, 0.80, 0.46, 1.0], [5.0, 0.28, 0.56, 0.0]);
                    tip_peaks[row_i][c_i] = p1;
                }
            }
            // Actual Cadherin-23 / Protocadherin-15 Tip Links spanning adjacent stereocilia ranks + glowing MET channel pores
            let met_open = (0.5 + 0.5 * (anim_t * 6.5).sin()) * (0.3 + 0.7 * world.params.turgor_pressure_mpa);
            for row_i in 0..2usize {
                for c_i in 0..5usize {
                    let tip_short = tip_peaks[row_i][c_i];
                    let side_tall = tip_peaks[row_i + 1][c_i] - Vec3::new(0.0, 0.95, 0.0);
                    push_capsule_inst(&mut out.opaque_capsules, tip_short, side_tall, 0.032, [0.98, 0.94, 0.68, 1.0], [5.0, 0.20, 0.72, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, tip_short, Vec3::splat(0.08 + 0.05 * met_open), Quat::IDENTITY, [0.36, 0.98, 0.86, 1.0], [5.0, 0.16, 0.85, 0.0]);
                }
            }
            // Tall 9+2 Kinocilium anchored cleanly inside the apical surface behind the tallest row
            let kx = 2.05_f32;
            let ky0 = surface_top_y(kx, 0.0);
            let kp0 = Vec3::new(kx, ky0 - 0.15, 0.0);
            let kp1 = Vec3::new(kx + sound_sway * 1.25, ky0 + 6.4, 0.0);
            push_capsule_inst(&mut out.opaque_capsules, kp0, kp1, 0.24, [0.38, 0.88, 0.94, 1.0], [5.0, 0.24, 0.62, 0.0]);
            // Twin basal RIBEYE synaptic ribbons & tethered glutamate vesicles
            for sx in [-1.55_f32, 1.55] {
                let rc = Vec3::new(sx, -hy + 1.55, 0.25);
                push_sphere_inst(&mut out.opaque_spheres, rc, Vec3::splat(0.34), Quat::IDENTITY, [0.98, 0.78, 0.28, 1.0], [5.0, 0.22, 0.66, 0.0]);
                for v_i in 0..6usize {
                    let va = v_i as f32 * std::f32::consts::TAU / 6.0;
                    push_sphere_inst(&mut out.opaque_spheres, rc + Vec3::new(0.50 * va.cos(), 0.24 * va.sin(), 0.50 * va.sin()), Vec3::splat(0.13), Quat::IDENTITY, [0.96, 0.92, 0.58, 1.0], [5.0, 0.24, 0.62, 0.0]);
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::SynapticBoutonsVesicles,
                center: Vec3::new(0.0, -hy + 1.55, 0.25),
                radius_um: 1.5,
                speed_um_s: 0.0,
                extra_note: "Basal RIBEYE Synaptic Ribbons & Mechano-Gated MET Tip Links".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ActomyosinCortex,
                world_pos: Vec3::new(1.2, hy + 5.8, 0.0),
                label: "Stereocilia Staircase & Tip Links",
            });
        }
        CellType::Adipocyte => {
            // Toggleable White Unilocular TAG droplet (cutaway-clipped mat_params.x = 2.0, clear of eccentric nucleus)
            // + Perilipin-1 lipid-monolayer coat & caveolae vs Brown Multilocular + bright glowing UCP1 thermogenic mitos
            if m.protoplast_turgor_scale < 0.85 {
                let dc = Vec3::new(1.35, 0.0, 0.0);
                push_sphere_inst(&mut out.translucent_spheres, dc, Vec3::splat(5.65), Quat::IDENTITY, [0.96, 0.82, 0.34, 0.76], [2.0, 0.24, 0.58, 15.0]);
                push_sphere_inst(&mut out.opaque_spheres, dc, Vec3::splat(3.95), Quat::IDENTITY, [0.94, 0.76, 0.22, 1.0], [2.0, 0.28, 0.52, 15.0]);
                // Perilipin-1 phospholipid-monolayer girdle & surface pinocytic caveolae beads
                push_ring_capsules(&mut out.opaque_capsules, dc, Vec3::Y, 5.72, 0.085, 32, [0.98, 0.92, 0.56, 1.0], [2.25, 0.24, 0.62, 0.0]);
                for c_i in 0..14usize {
                    let fy = 1.0 - 2.0 * (c_i as f32 + 0.5) / 14.0;
                    let fr = (1.0 - fy * fy).max(0.0).sqrt();
                    let th = c_i as f32 * golden;
                    let cp = Vec3::new(fr * th.cos() * (m.half_axis_x_um - 0.35), fy * (m.radius_yz_um - 0.35), fr * th.sin() * (m.radius_yz_um - 0.35));
                    push_sphere_inst(&mut out.opaque_spheres, cp, Vec3::splat(0.18), Quat::IDENTITY, [0.76, 0.92, 0.96, 1.0], [2.25, 0.24, 0.65, 0.0]);
                }
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::LipidDropletErgosterol,
                    center: dc,
                    radius_um: 5.2,
                    speed_um_s: 0.0,
                    extra_note: "Unilocular Triacylglycerol (TAG) Lipid Vacuole & Perilipin-1 Coat".to_string(),
                });
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::LipidDropletErgosterol,
                    world_pos: Vec3::new(1.35, 5.9, 0.0),
                    label: "Unilocular TAG Droplet (White Fat)",
                });
            } else {
                // Non-overlapping multilocular droplets + glowing UCP1 heat-dissipating mitochondria aura
                let locs: [(Vec3, f32); 10] = [
                    (Vec3::new(3.6, 3.2, 2.2), 1.85),
                    (Vec3::new(4.2, -2.8, 2.4), 1.75),
                    (Vec3::new(3.4, 2.4, -3.2), 1.65),
                    (Vec3::new(4.6, -2.2, -2.8), 1.70),
                    (Vec3::new(-4.8, 3.4, 2.4), 1.65),
                    (Vec3::new(-4.4, -3.2, 2.2), 1.75),
                    (Vec3::new(-4.2, 2.8, -3.4), 1.60),
                    (Vec3::new(-4.6, -2.8, -3.0), 1.55),
                    (Vec3::new(0.6, 5.2, 0.4), 1.50),
                    (Vec3::new(0.4, -5.0, -0.6), 1.55),
                ];
                for &(lp, lr) in &locs {
                    push_sphere_inst(&mut out.opaque_spheres, lp, Vec3::splat(lr), Quat::IDENTITY, [0.92, 0.72, 0.28, 1.0], [2.25, 0.28, 0.54, 15.0]);
                }
                // Warm UCP1 thermogenic heat dissipation halos
                for h_i in 0..10usize {
                    let (lp, lr) = locs[h_i];
                    let pulse = 0.5 + 0.5 * (anim_t * 3.4 + h_i as f32).sin();
                    push_sphere_inst(&mut out.translucent_spheres, lp + Vec3::new(0.25, 0.25, 0.0), Vec3::splat(lr * (1.22 + 0.08 * pulse)), Quat::IDENTITY, [1.0, 0.46, 0.16, 0.18 + 0.08 * pulse], [2.25, 0.26, 0.72, 0.0]);
                }
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::LipidDropletErgosterol,
                    center: locs[0].0,
                    radius_um: 2.0,
                    speed_um_s: 0.0,
                    extra_note: "Multilocular TAG Droplets + UCP1 Thermogenic Mitochondria".to_string(),
                });
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::LipidDropletErgosterol,
                    world_pos: Vec3::new(3.6, 5.2, 2.2),
                    label: "Brown Fat Multilocular + UCP1 Mitos",
                });
            }
        }
        CellType::Platelet => {
            // Double-coiled Marginal Tubulin Band (constricts inward upon activation), Open Canalicular System (OCS) pores,
            // distinct alpha-granules (vWF/PDGF) & dense delta-granules (ADP/Ca2+/5-HT), GPIIb/IIIa surface studs, &
            // curved organic spreading filopodia when activated
            let activated = world.params.turgor_pressure_mpa > 0.62 || trig_p > 0.05;
            let coil_shrink = if activated { 1.0 - 0.28 * trig_p.max(0.55) } else { 1.0 };
            for dy in [-0.14_f32, 0.14] {
                push_ring_capsules(&mut out.opaque_capsules, Vec3::new(0.0, dy, 0.0), Vec3::Y, m.half_axis_x_um * 0.86 * coil_shrink, 0.12, 32, [0.44, 0.86, 0.72, 1.0], [5.0, 0.26, 0.58, 0.0]);
            }
            // Open Canalicular System (OCS) surface pores & tubular membrane invaginations
            for o_i in 0..8usize {
                let a = o_i as f32 * golden;
                let r = 1.8 + (o_i % 3) as f32 * 1.1;
                let p_top = Vec3::new(r * a.cos(), m.radius_yz_um * 0.72, r * 0.82 * a.sin());
                let p_in = Vec3::new(r * 0.65 * a.cos(), 0.15, r * 0.55 * a.sin());
                push_curved_branch(&mut out.opaque_capsules, p_top, p_top.lerp(p_in, 0.5) + Vec3::X * 0.3, p_in, 0.085, 0.065, 3, [0.76, 0.62, 0.92, 1.0], [2.25, 0.30, 0.54, 0.0]);
            }
            // Alpha-granules (warm lilac-amber) & electron-dense delta-granules (compact bright gold)
            for g_i in 0..16usize {
                let a = g_i as f32 * golden;
                let r = (1.5 + (g_i % 4) as f32 * 0.95) * (if activated { 0.72 } else { 1.0 });
                let gp = clamp_point_inside_cell_fast(Vec3::new(r * a.cos(), (g_i % 3) as f32 * 0.55 - 0.55, r * 0.82 * a.sin()), m, amoeba_lobes, amoeba_lut, 0.38);
                if g_i % 3 == 0 {
                    push_sphere_inst(&mut out.opaque_spheres, gp, Vec3::splat(0.22), Quat::IDENTITY, [0.98, 0.86, 0.34, 1.0], [5.0, 0.20, 0.68, 0.0]);
                } else {
                    push_sphere_inst(&mut out.opaque_spheres, gp, Vec3::splat(0.30), Quat::IDENTITY, [0.88, 0.68, 0.96, 1.0], [5.0, 0.28, 0.54, 0.0]);
                }
            }
            if activated {
                let act = trig_p.max(world.params.turgor_pressure_mpa).clamp(0.45, 1.0);
                let len_f = 3.2 + 2.8 * act;
                for f_i in 0..14usize {
                    let a = f_i as f32 * std::f32::consts::TAU / 14.0;
                    let p0 = Vec3::new(m.half_axis_x_um * 0.84 * a.cos(), 0.22 * (f_i as f32).sin(), m.half_axis_x_um * 0.74 * a.sin());
                    let dir_out = Vec3::new(a.cos(), 0.34 * (f_i as f32 * 1.7).cos(), a.sin()).normalize();
                    let side = dir_out.cross(Vec3::Y).normalize_or(Vec3::Z);
                    let tip = p0 + dir_out * len_f;
                    let ctrl = p0.lerp(tip, 0.52) + side * (0.72 * (f_i as f32 * 2.1 + anim_t * 2.0).sin());
                    push_curved_branch(&mut out.opaque_capsules, p0, ctrl, tip, 0.20, 0.052, 5, [0.94, 0.64, 0.92, 1.0], [5.0, 0.24, 0.58, 0.0]);
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ActomyosinCortex,
                center: Vec3::new(m.half_axis_x_um * 0.72, 0.0, 0.0),
                radius_um: 1.5,
                speed_um_s: 0.0,
                extra_note: "Marginal Microtubule Coil, OCS & Spreading Filopodial Cortex".to_string(),
            });
            out.pickables.push(PickableBody {
                kind: OrganelleKind::MotorCargoVesicle,
                center: Vec3::new(-2.0, 0.2, 1.5),
                radius_um: 1.4,
                speed_um_s: 0.0,
                extra_note: "Platelet Alpha-Granules (vWF/PDGF) & Dense Delta-Granules (ADP/Ca2+)".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ActomyosinCortex,
                world_pos: Vec3::new(0.0, 1.5, m.half_axis_x_um * 0.65),
                label: if activated { "Activated Filopodia & Constricted MT Ring" } else { "Marginal Tubulin Coil & OCS" },
            });
        }
        CellType::Bacterium => {
            // Smooth 168-segment Frenet/Bishop-frame double-braided plectonemic supercoiled circular nucleoid chromosome
            // (zero jagged world-axis kinks, strictly inside inner cytoplasmic membrane, no nuclear envelope)
            let nuc_segs = 168usize;
            let eval_backbone = |th: f32| -> Vec3 {
                Vec3::new(
                    4.05 * th.sin() + 0.30 * (3.0 * th).sin(),
                    0.82 * (2.0 * th).cos() + 0.18 * (4.0 * th).sin(),
                    0.86 * (3.0 * th).sin() + 0.20 * (2.0 * th).cos(),
                )
            };
            let mut centers = Vec::with_capacity(nuc_segs);
            let mut tangents = Vec::with_capacity(nuc_segs);
            for i in 0..nuc_segs {
                let th = i as f32 * std::f32::consts::TAU / nuc_segs as f32;
                let c = eval_backbone(th);
                let dt = 0.015_f32;
                let t_dir = (eval_backbone(th + dt) - eval_backbone(th - dt)).normalize_or(Vec3::X);
                centers.push(c);
                tangents.push(t_dir);
            }
            // Parallel-transport (Bishop) frame around the closed supercoil backbone with holonomy closure
            let mut normals = Vec::with_capacity(nuc_segs);
            let mut binormals = Vec::with_capacity(nuc_segs);
            let n0 = (Vec3::Y - tangents[0] * tangents[0].y).normalize_or(Vec3::Z);
            normals.push(n0);
            binormals.push(tangents[0].cross(n0).normalize_or(Vec3::Z));
            for i in 1..nuc_segs {
                let rot = Quat::from_rotation_arc(tangents[i - 1], tangents[i]);
                let raw_n = rot * normals[i - 1];
                let n_i = (raw_n - tangents[i] * raw_n.dot(tangents[i])).normalize_or(Vec3::Y);
                let b_i = tangents[i].cross(n_i).normalize_or(Vec3::Z);
                normals.push(n_i);
                binormals.push(b_i);
            }
            let n_wrap_raw = Quat::from_rotation_arc(tangents[nuc_segs - 1], tangents[0]) * normals[nuc_segs - 1];
            let n_wrap = (n_wrap_raw - tangents[0] * n_wrap_raw.dot(tangents[0])).normalize_or(normals[0]);
            let holonomy = n_wrap.dot(binormals[0]).atan2(n_wrap.dot(normals[0]));

            let coil_r = 0.25_f32;
            let eval_nuc = |idx: usize, strand_phase: f32| -> Vec3 {
                let i = idx % nuc_segs;
                let frac = i as f32 / nuc_segs as f32;
                let twist = 10.0 * frac * std::f32::consts::TAU - holonomy * frac + strand_phase;
                centers[i] + (normals[i] * twist.cos() + binormals[i] * twist.sin()) * coil_r
            };

            let ribo_col = OrganelleKind::RibosomePolysome.rgba_f32();
            let mut rnap_idx = 0usize;
            for strand_i in 0..2usize {
                let phase = strand_i as f32 * std::f32::consts::PI;
                let dna_col = if strand_i == 0 {
                    [0.82, 0.48, 0.88, 1.0]
                } else {
                    [0.70, 0.42, 0.84, 1.0]
                };
                for n_i in 0..nuc_segs {
                    let p0 = eval_nuc(n_i, phase);
                    let p1 = eval_nuc(n_i + 1, phase);
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        p0,
                        p1,
                        0.098,
                        dna_col,
                        [5.0, 0.24, 0.58, 0.0],
                    );
                    // Periodic HU / H-NS nucleoid-associated protein beads compacting plectonemic chromosomal domains
                    if strand_i == 0 && n_i % 14 == 0 {
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            p0,
                            Vec3::splat(0.165),
                            Quat::IDENTITY,
                            [0.94, 0.72, 0.98, 1.0],
                            [5.0, 0.26, 0.62, 0.0],
                        );
                    }
                    // Active bacterial RNA polymerase (RNAP) transcription foci + coupled transcription-translation polysomes
                    if strand_i == 0 && n_i % 28 == 6 {
                        let out_dir = (normals[n_i] * 0.72 + binormals[n_i] * 0.69).normalize_or(Vec3::Y);
                        let rnap_pos = p0 + out_dir * 0.14;
                        push_sphere_inst(
                            &mut out.opaque_spheres,
                            rnap_pos,
                            Vec3::splat(0.20),
                            Quat::IDENTITY,
                            [0.94, 0.78, 0.36, 1.0],
                            [5.0, 0.22, 0.66, 0.0],
                        );
                        // 4 coupled prokaryotic polysomes (nascent mRNA filament + 4 translating 70S ribosomes)
                        if rnap_idx < 4 {
                            let mut prev_mrna = rnap_pos;
                            let tangent_side = tangents[n_i];
                            for s_i in 1..=4usize {
                                let sf = s_i as f32 / 4.0;
                                let raw_pt = rnap_pos
                                    + out_dir * (0.28 + 0.85 * sf)
                                    + tangent_side * (0.36 * (sf * std::f32::consts::PI).sin());
                                let (sd, sn) = cell_envelope_sdf_and_normal(raw_pt, m);
                                let mrna_pt = if sd > -0.35 {
                                    raw_pt - sn * (sd + 0.35)
                                } else {
                                    raw_pt
                                };
                                push_capsule_inst(
                                    &mut out.opaque_capsules,
                                    prev_mrna,
                                    mrna_pt,
                                    0.028,
                                    [0.96, 0.84, 0.42, 1.0],
                                    [5.0, 0.24, 0.60, 0.0],
                                );
                                // 70S bacterial ribosome translating the nascent mRNA chain in real time
                                push_sphere_inst(
                                    &mut out.opaque_spheres,
                                    mrna_pt,
                                    Vec3::splat(0.115),
                                    Quat::IDENTITY,
                                    ribo_col,
                                    [5.0, 0.28, 0.50, 0.0],
                                );
                                prev_mrna = mrna_pt;
                            }
                        }
                        rnap_idx += 1;
                    }
                }
            }
            // Two crisp circular extrachromosomal plasmid DNA rings (double-stranded closed loops)
            for &(px, py, pz, axis) in &[
                (-5.6_f32, -0.85_f32, 0.75_f32, Vec3::new(0.25, 0.94, 0.22)),
                (5.3_f32, 0.75_f32, -0.65_f32, Vec3::new(-0.30, 0.88, 0.36)),
            ] {
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(px, py, pz),
                    axis,
                    0.72,
                    0.085,
                    22,
                    [0.46, 0.94, 0.86, 1.0],
                    [5.0, 0.22, 0.64, 0.0],
                );
            }
            // Three smooth helical rotary flagella anchored flush on the intact -X hemispherical pole
            // (z < 0 avoids floating over the front-upper cutaway wedge) with dual MS/C + L/P stator rings
            let flag_seeds = [
                (-0.42_f32, -0.58_f32),
                (0.05_f32, -0.96_f32),
                (0.52_f32, -0.56_f32),
            ];
            for (fl_i, &(y0, z0)) in flag_seeds.iter().enumerate() {
                let mut base_p = Vec3::new(-m.half_axis_x_um, y0, z0);
                let mut out_n = -Vec3::X;
                for _ in 0..3 {
                    let (d, n) = cell_envelope_sdf_and_normal(base_p, m);
                    base_p -= n * d;
                    out_n = n;
                }
                // Inner cytoplasmic MS/C-ring + outer LPS membrane L/P-ring stator complex spanning peptidoglycan periplasm
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    base_p - out_n * 0.14,
                    out_n,
                    0.28,
                    0.062,
                    14,
                    [0.92, 0.76, 0.36, 1.0],
                    [5.0, 0.22, 0.66, 0.0],
                );
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    base_p + out_n * 0.34,
                    out_n,
                    0.22,
                    0.052,
                    14,
                    [0.98, 0.86, 0.48, 1.0],
                    [5.0, 0.20, 0.70, 0.0],
                );
                // Curved FlgE hook exiting smoothly past the outer LPS membrane into the helical filament
                let hook_mid = base_p + out_n * 0.82 + Vec3::new(-0.22, 0.10, 0.0);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    base_p - out_n * 0.14,
                    hook_mid,
                    0.11,
                    [0.86, 0.72, 0.42, 1.0],
                    [5.0, 0.24, 0.60, 0.0],
                );
                let segs = 36usize;
                let mut prev = hook_mid;
                for s_i in 1..=segs {
                    let frac = s_i as f32 / segs as f32;
                    let u = frac * 11.4;
                    let env = (frac * 3.2).min(1.0);
                    let ang = u * 1.25 + anim_t * 9.0 + fl_i as f32 * 2.1;
                    let next = Vec3::new(
                        hook_mid.x - u,
                        hook_mid.y + 0.74 * env * ang.sin(),
                        hook_mid.z + 0.74 * env * ang.cos(),
                    );
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        prev,
                        next,
                        0.092 * (1.0 - 0.25 * frac),
                        [0.56, 0.92, 0.68, 1.0],
                        [5.0, 0.26, 0.56, 0.0],
                    );
                    prev = next;
                }
            }
            // Type-1 adhesive fimbriae / pili radiating cleanly from intact outer LPS membrane flanks
            for p_i in 0..22usize {
                let frac = (p_i as f32 + 0.5) / 22.0;
                let px = -5.8 + frac * 11.6;
                let ang = p_i as f32 * golden;
                let seed = Vec3::new(px, m.radius_yz_um * ang.sin(), m.radius_yz_um * ang.cos());
                let mut surf_p = seed;
                let mut surf_n = Vec3::new(0.0, ang.sin(), ang.cos()).normalize_or(Vec3::Y);
                for _ in 0..2 {
                    let (d, n) = cell_envelope_sdf_and_normal(surf_p, m);
                    surf_p -= n * d;
                    surf_n = n;
                }
                let outer_base = surf_p + surf_n * 0.34;
                let tip = outer_base + surf_n * (0.95 + 0.35 * (p_i % 3) as f32 * 0.5);
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    outer_base - surf_n * 0.05,
                    tip,
                    0.036,
                    [0.64, 0.90, 0.66, 1.0],
                    [2.25, 0.28, 0.56, 0.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ChromatinChromosomes,
                center: Vec3::ZERO,
                radius_um: 2.2,
                speed_um_s: 0.0,
                extra_note: "Supercoiled Circular Nucleoid DNA (No Nuclear Envelope)".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ChromatinChromosomes,
                world_pos: Vec3::new(0.0, 1.6, 0.0),
                label: "Circular Nucleoid DNA (No Nuclear Envelope)",
            });
        }
        CellType::Cyanobacterium => {
            // Cutaway-clipped layered concentric Thylakoid lamellae studded with phycobilisome antenna beads (pattern_id = 23),
            // smooth 120-segment supercoiled circular nucleoid DNA, faceted RuBisCO Carboxysomes, & bundled Gas Buoyancy Vesicles
            for t_i in 0..4usize {
                let rx = -4.2 + t_i as f32 * 2.8;
                for &r_ring in &[3.65_f32, 4.45_f32] {
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(rx, 0.0, 0.0),
                        Vec3::X,
                        r_ring,
                        0.19,
                        32,
                        [0.20, 0.80, 0.68, 1.0],
                        [2.25, 0.30, 0.54, 23.0],
                    );
                }
                for pb_i in 0..10usize {
                    let a = pb_i as f32 * std::f32::consts::TAU / 10.0 + t_i as f32 * 0.3;
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        Vec3::new(rx, 3.85 * a.sin(), 3.85 * a.cos()),
                        Vec3::splat(0.14),
                        Quat::IDENTITY,
                        [0.36, 0.72, 0.98, 1.0],
                        [2.25, 0.24, 0.64, 0.0],
                    );
                }
            }
            let nuc_segs = 120usize;
            for n_i in 0..nuc_segs {
                let th0 = n_i as f32 * std::f32::consts::TAU / nuc_segs as f32;
                let th1 = ((n_i + 1) % nuc_segs) as f32 * std::f32::consts::TAU / nuc_segs as f32;
                let p0 = Vec3::new(3.2 * th0.sin(), 1.15 * (2.0 * th0).cos() + 0.18 * (4.0 * th0).sin(), 1.15 * (3.0 * th0).sin());
                let p1 = Vec3::new(3.2 * th1.sin(), 1.15 * (2.0 * th1).cos() + 0.18 * (4.0 * th1).sin(), 1.15 * (3.0 * th1).sin());
                push_capsule_inst(&mut out.opaque_capsules, p0, p1, 0.11, [0.78, 0.54, 0.94, 1.0], [5.0, 0.24, 0.58, 0.0]);
            }
            // Polyhedral RuBisCO Carboxysomes
            for c_i in 0..8usize {
                let a = c_i as f32 * golden;
                push_sphere_inst(&mut out.opaque_crystals, Vec3::new(2.4 * a.cos(), 1.6 * a.sin(), 1.4 * (c_i as f32 * 1.1).cos()), Vec3::splat(0.52), Quat::from_rotation_y(a), [0.94, 0.88, 0.42, 1.0], [5.0, 0.20, 0.70, 8.0]);
            }
            // Bundled cylindrical Gas Buoyancy Vesicles regulating photic-zone depth
            for &(gx, gy, gz) in &[(-5.6_f32, 2.2_f32, -1.2_f32), (-5.2, 2.5, -1.6), (5.2, -2.0, 1.1), (5.6, -2.3, 0.7)] {
                push_capsule_inst(&mut out.opaque_capsules, Vec3::new(gx - 0.65, gy, gz), Vec3::new(gx + 0.65, gy, gz), 0.22, [0.78, 0.92, 0.98, 1.0], [2.25, 0.18, 0.78, 0.0]);
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ChromatinChromosomes,
                center: Vec3::ZERO,
                radius_um: 2.0,
                speed_um_s: 0.0,
                extra_note: "Circular Cyanobacterial Nucleoid DNA (Center within Thylakoids)".to_string(),
            });
            out.pickables.push(PickableBody {
                kind: OrganelleKind::Chloroplast,
                center: Vec3::new(1.4, 3.2, -1.4),
                radius_um: 2.2,
                speed_um_s: 0.0,
                extra_note: "Thylakoid Lamellae, Phycobilisomes, Carboxysomes & Gas Vesicles".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::Chloroplast,
                world_pos: Vec3::new(0.0, 4.4, 0.0),
                label: "Thylakoids, Carboxysomes & Gas Vesicles",
            });
        }
        CellType::Archaeon => {
            // Raised cutaway-clipped Hexagonal Crystalline S-Layer Glycoprotein studs across full exterior (Zero bald spot in Intact!),
            // Violet Bacteriorhodopsin proton-pump patches, smooth 120-segment Histone-bound Circular Chromosome + HMf beads, &
            // 36-segment rotary Archaellum with FlaI/FlaJ ATPase collar
            for s_i in 0..34usize {
                let fy = 1.0 - 2.0 * (s_i as f32 + 0.5) / 34.0;
                let fr = (1.0 - fy * fy).max(0.0).sqrt();
                let th = s_i as f32 * golden;
                let p = Vec3::new(m.half_axis_x_um * fr * th.cos(), m.radius_yz_um * fy, m.radius_yz_um * fr * th.sin());
                if s_i % 4 == 0 {
                    push_sphere_inst(&mut out.opaque_spheres, p * 0.96, Vec3::splat(0.55), Quat::IDENTITY, [0.58, 0.24, 0.86, 1.0], [2.25, 0.30, 0.58, 0.0]);
                } else {
                    push_sphere_inst(&mut out.opaque_crystals, p, Vec3::splat(0.34), Quat::from_rotation_y(th), [0.80, 0.46, 0.96, 1.0], [2.25, 0.24, 0.68, 8.0]);
                }
            }
            // Smooth 120-segment circular archaeal chromosome bound by HMf archaeal histone beads
            let nuc_segs = 120usize;
            for n_i in 0..nuc_segs {
                let th0 = n_i as f32 * std::f32::consts::TAU / nuc_segs as f32;
                let th1 = ((n_i + 1) % nuc_segs) as f32 * std::f32::consts::TAU / nuc_segs as f32;
                let eval_c = |t: f32| Vec3::new(2.85 * t.sin() + 0.22 * (3.0 * t).sin(), 1.35 * (2.0 * t).cos(), 1.35 * (3.0 * t).sin());
                let p0 = eval_c(th0);
                let p1 = eval_c(th1);
                push_capsule_inst(&mut out.opaque_capsules, p0, p1, 0.11, [0.84, 0.52, 0.92, 1.0], [5.0, 0.24, 0.58, 0.0]);
                if n_i % 10 == 0 {
                    push_sphere_inst(&mut out.opaque_spheres, p0, Vec3::splat(0.19), Quat::IDENTITY, [0.96, 0.80, 0.38, 1.0], [5.0, 0.22, 0.64, 0.0]);
                }
            }
            // FlaI/FlaJ ATPase motor collar + smooth 36-segment helical rotary Archaellum
            let arch_base = Vec3::new(-m.half_axis_x_um, 0.0, 0.0);
            push_ring_capsules(&mut out.opaque_capsules, arch_base, Vec3::X, 0.44, 0.09, 16, [0.96, 0.78, 0.36, 1.0], [5.0, 0.20, 0.68, 0.0]);
            let mut prev = arch_base;
            for s_i in 1..=36usize {
                let frac = s_i as f32 / 36.0;
                let u = frac * 11.0;
                let env = (frac * 3.0).min(1.0);
                let ang = u * 1.15 + anim_t * 8.2;
                let next = Vec3::new(arch_base.x - u, 1.15 * env * ang.sin(), 1.15 * env * ang.cos());
                push_capsule_inst(&mut out.opaque_capsules, prev, next, 0.11 * (1.0 - 0.35 * frac), [0.88, 0.52, 0.96, 1.0], [5.0, 0.24, 0.60, 0.0]);
                prev = next;
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ChromatinChromosomes,
                center: Vec3::ZERO,
                radius_um: 2.2,
                speed_um_s: 0.0,
                extra_note: "Histone-Bound (HMf) Circular Archaeal Chromosome (No Nucleus)".to_string(),
            });
            out.pickables.push(PickableBody {
                kind: OrganelleKind::CellWallPlasmodesmata,
                center: Vec3::new(0.0, -m.radius_yz_um, 0.0),
                radius_um: 1.8,
                speed_um_s: 0.0,
                extra_note: "Hexagonal Glycoprotein S-Layer & Violet Bacteriorhodopsin".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::CellWallPlasmodesmata,
                world_pos: Vec3::new(0.0, m.radius_yz_um + 0.6, 0.0),
                label: "Hexagonal S-Layer & Archaellum",
            });
        }
        CellType::PlantGuardCell => {
            // Smooth 36-segment bowed radial cellulose microfibril hoops hugging the curved kidney guard-cell profile!
            for y_i in -3..=3 {
                let y = y_i as f32 * 2.15;
                let profile_s = (1.0 - (y / m.radius_yz_um).powi(2)).max(0.18).sqrt();
                let x_shift = crate::organelles::guard_cell_x_shift(y, m);
                let rx_ring = m.half_axis_x_um * profile_s * 0.985;
                let rz_ring = m.radius_yz_um * profile_s * 0.985;
                let segs = 36usize;
                let mut prev = Vec3::new(x_shift + rx_ring / 1.18, y, 0.0);
                for s_i in 1..=segs {
                    let a = (s_i as f32 / segs as f32) * std::f32::consts::TAU;
                    let lx_raw = rx_ring * a.cos();
                    let lx = if lx_raw > 0.0 { lx_raw / 1.18 } else { lx_raw };
                    let next = Vec3::new(x_shift + lx, y, rz_ring * a.sin());
                    push_capsule_inst(&mut out.opaque_capsules, prev, next, 0.072, [0.46, 0.74, 0.34, 1.0], [2.25, 0.36, 0.44, 0.0]);
                    prev = next;
                }
            }
            // Thickened curved ventral stomatal wall lip facing the central pore (+X)
            let lip_segs = 18usize;
            let eval_lip = |y: f32| -> Vec3 {
                let profile_s = (1.0 - (y / m.radius_yz_um).powi(2)).max(0.12).sqrt();
                let x_shift = crate::organelles::guard_cell_x_shift(y, m);
                Vec3::new(x_shift + (m.half_axis_x_um * profile_s * 0.99) / 1.18, y, 0.0)
            };
            let mut prev_lip = eval_lip(-0.88 * m.radius_yz_um);
            for l_i in 1..=lip_segs {
                let u = l_i as f32 / lip_segs as f32;
                let next_lip = eval_lip((-0.88 + 1.76 * u) * m.radius_yz_um);
                push_capsule_inst(&mut out.opaque_capsules, prev_lip, next_lip, 0.19, [0.58, 0.86, 0.42, 1.0], [5.0, 0.30, 0.52, 0.0]);
                prev_lip = next_lip;
            }
        }
        CellType::MarineDiatom => {
            // Ornate upper Epitheca & lower Hypotheca opaline silica frustule rims aligned flush with the beveled glass mesh,
            // central girdle band seam, 16 radial silica costae ribs on both valves, and dual concentric rings of areolae/punctae pores.
            // Upper epitheca ornamentation uses mat_params.x = 2.25 so the front-upper cutaway opens cleanly with zero floating spokes or rim overhang.
            let rx = m.half_axis_x_um;
            let hy = m.radius_yz_um;
            let rx_bot = rx * 0.955;
            let bevel = 0.75_f32.min(hy * 0.42).min(rx_bot * 0.35);
            let top_rim_r = rx - bevel * 0.28;
            let top_rim_y = hy - bevel * 0.28;
            let bot_rim_r = rx_bot - bevel * 0.28;
            let bot_rim_y = -hy + bevel * 0.28;
            push_ring_capsules(&mut out.opaque_capsules, Vec3::new(0.0, top_rim_y, 0.0), Vec3::Y, top_rim_r, 0.19, 48, [0.72, 0.96, 1.0, 1.0], [2.25, 0.18, 0.78, 0.0]);
            push_ring_capsules(&mut out.opaque_capsules, Vec3::new(0.0, -0.22, 0.0), Vec3::Y, 0.5 * (rx + rx_bot), 0.14, 48, [0.62, 0.90, 0.96, 1.0], [5.0, 0.20, 0.76, 0.0]);
            push_ring_capsules(&mut out.opaque_capsules, Vec3::new(0.0, bot_rim_y, 0.0), Vec3::Y, bot_rim_r, 0.18, 48, [0.56, 0.84, 0.92, 1.0], [5.0, 0.18, 0.74, 0.0]);
            // Central hyaline ring + 16 radial silica costae on the epitheca (cutaway-clipped) & hypotheca (intact base) valve faces
            let central_r = rx * 0.22;
            push_ring_capsules(&mut out.opaque_capsules, Vec3::new(0.0, hy - 0.04, 0.0), Vec3::Y, central_r, 0.09, 24, [0.78, 0.96, 1.0, 1.0], [2.25, 0.16, 0.80, 0.0]);
            push_ring_capsules(&mut out.opaque_capsules, Vec3::new(0.0, -hy + 0.04, 0.0), Vec3::Y, central_r * 0.92, 0.08, 24, [0.60, 0.88, 0.95, 1.0], [5.0, 0.18, 0.74, 0.0]);
            for c_i in 0..16usize {
                let a = c_i as f32 * std::f32::consts::TAU / 16.0;
                let p0 = Vec3::new(central_r * a.cos(), hy - 0.04, central_r * a.sin());
                let p1 = Vec3::new((top_rim_r - 0.16) * a.cos(), hy - 0.08, (top_rim_r - 0.16) * a.sin());
                push_capsule_inst(&mut out.opaque_capsules, p0, p1, 0.055, [0.68, 0.92, 0.98, 1.0], [2.25, 0.18, 0.78, 0.0]);
                // Matching subtle radial silica costae on lower hypotheca valve base
                let b0 = Vec3::new(central_r * 0.92 * a.cos(), -hy + 0.04, central_r * 0.92 * a.sin());
                let b1 = Vec3::new((bot_rim_r - 0.16) * a.cos(), -hy + 0.08, (bot_rim_r - 0.16) * a.sin());
                push_capsule_inst(&mut out.opaque_capsules, b0, b1, 0.048, [0.54, 0.82, 0.90, 1.0], [5.0, 0.20, 0.72, 0.0]);
            }
            // Dual concentric areolae/punctae pore rings on epitheca valve (cutaway-clipped)
            for p_i in 0..12usize {
                let a = (p_i as f32 + 0.5) * std::f32::consts::TAU / 12.0;
                push_sphere_inst(&mut out.opaque_spheres, Vec3::new(rx * 0.46 * a.cos(), hy - 0.04, rx * 0.46 * a.sin()), Vec3::splat(0.15), Quat::IDENTITY, [0.84, 0.98, 1.0, 1.0], [2.25, 0.16, 0.82, 0.0]);
            }
            for p_i in 0..24usize {
                let a = (p_i as f32 + 0.5) * std::f32::consts::TAU / 24.0;
                push_sphere_inst(&mut out.opaque_spheres, Vec3::new(rx * 0.74 * a.cos(), hy - 0.06, rx * 0.74 * a.sin()), Vec3::splat(0.16), Quat::IDENTITY, [0.82, 0.98, 1.0, 1.0], [2.25, 0.16, 0.80, 0.0]);
            }
        }
        CellType::Dinoflagellate => {
            // Double-flanged equatorial Cingulum belt groove + undulating transverse ribbon flagellum
            let cing_r = m.half_axis_x_um * 0.98;
            for cy in [-0.42_f32, 0.42_f32] {
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(0.0, cy, 0.0),
                    Vec3::Y,
                    cing_r,
                    0.14,
                    44,
                    [0.36, 0.84, 0.94, 1.0],
                    [5.0, 0.24, 0.65, 0.0],
                );
            }
            // Transverse ribbon flagellum undulating inside the equatorial cingulum groove
            let tf_segs = 40usize;
            let tf_r = cing_r + 0.16;
            let mut prev_tf = Vec3::new(tf_r, 0.0, 0.0);
            for s_i in 1..=tf_segs {
                let u = s_i as f32 / tf_segs as f32;
                let a = u * std::f32::consts::TAU * 0.86;
                let wave_y = 0.22 * (a * 6.0 - anim_t * 7.5).sin();
                let next_tf = Vec3::new(tf_r * a.cos(), wave_y, tf_r * a.sin());
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    prev_tf,
                    next_tf,
                    0.11,
                    [0.64, 0.96, 0.86, 1.0],
                    [5.0, 0.22, 0.68, 0.0],
                );
                prev_tf = next_tf;
            }
            // Armored polygonal cellulosic thecal plate suture ribs along the intact epitheca/hypotheca surface
            // (smooth tapered apical & paired antapical thecal horns are rendered as continuous swept surfaces in MembraneMeshCache)
            for rib_i in 0..6usize {
                let az = std::f32::consts::PI + (rib_i as f32 + 0.5) * (std::f32::consts::PI / 6.0);
                let (sa, ca) = az.sin_cos();
                let mut prev_rib = Vec3::new(
                    m.half_axis_x_um * 0.99 * ca,
                    0.45,
                    m.half_axis_x_um * 0.99 * sa,
                );
                for s_i in 1..=5usize {
                    let phi = (s_i as f32 / 5.0) * (std::f32::consts::FRAC_PI_2 * 0.88);
                    let r_eq = m.half_axis_x_um * 0.99 * phi.cos();
                    let next_rib = Vec3::new(r_eq * ca, m.radius_yz_um * 0.99 * phi.sin(), r_eq * sa);
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        prev_rib,
                        next_rib,
                        0.055,
                        [0.44, 0.86, 0.95, 1.0],
                        [2.25, 0.22, 0.68, 0.0],
                    );
                    prev_rib = next_rib;
                }
            }
            // Trailing longitudinal sulcus flagellum streaming posteriorly (-Y)
            let lf_segs = 20usize;
            let mut prev_lf = Vec3::new(0.0, -m.radius_yz_um * 0.95, 0.35);
            for l_i in 1..=lf_segs {
                let u = l_i as f32 / lf_segs as f32;
                let env = (u * 1.8).min(1.0);
                let next_lf = Vec3::new(
                    0.75 * env * (u * 7.0 - anim_t * 6.5).sin(),
                    -m.radius_yz_um * 0.95 - u * 5.2,
                    0.35 + 0.35 * env * (u * 6.0 - anim_t * 6.5).cos(),
                );
                push_capsule_inst(
                    &mut out.opaque_capsules,
                    prev_lf,
                    next_lf,
                    (0.13 * (1.0 - 0.55 * u)).max(0.055),
                    [0.58, 0.94, 0.86, 1.0],
                    [5.0, 0.24, 0.62, 0.0],
                );
                prev_lf = next_lf;
            }
            // Bioluminescent Scintillons pulsing inside the cortex (+ translucent electric-blue flash halos on trigger)
            let flash = if trig_p > 0.05 { 1.0 } else { 0.35 + 0.35 * (anim_t * 3.0).sin() };
            let glow_col = [0.22 * flash, 0.78 + 0.22 * flash, 1.0, 1.0];
            for sc_i in 0..12usize {
                let a = sc_i as f32 * golden;
                let sp = clamp_point_inside_cell_fast(Vec3::new(5.5 * a.cos(), -1.5 + (sc_i % 3) as f32 * 1.5, 5.5 * a.sin()), m, amoeba_lobes, amoeba_lut, 0.3);
                push_sphere_inst(&mut out.opaque_spheres, sp, Vec3::splat(0.32 + 0.22 * flash), Quat::IDENTITY, glow_col, [5.0, 0.14, 0.88, 0.0]);
                if trig_p > 0.05 || flash > 0.60 {
                    push_sphere_inst(&mut out.translucent_spheres, sp, Vec3::splat(0.68 + 0.36 * flash), Quat::IDENTITY, [0.24, 0.88, 1.0, 0.34 * flash], [5.0, 0.18, 0.92, 0.0]);
                }
            }
        }
        CellType::Euglena => {
            // 1. Cutaway-clipped helical proteinaceous pellicle strip ridges hugging the fusiform profile
            let hx = m.half_axis_x_um;
            for p_strip in 0..8usize {
                let base_th = p_strip as f32 * std::f32::consts::TAU / 8.0;
                let segs = 20usize;
                let eval_p = |i: usize| -> Vec3 {
                    let u = -0.92 + (i as f32 / segs as f32) * 1.84;
                    let x = u * hx;
                    let r = crate::organelles::euglena_radius_at_x(x, m) * 0.985;
                    let th = base_th + u * 2.2;
                    Vec3::new(x, r * th.cos(), r * th.sin())
                };
                let mut prev = eval_p(0);
                for i in 1..=segs {
                    let next = eval_p(i);
                    push_capsule_inst(&mut out.opaque_capsules, prev, next, 0.048, [0.42, 0.82, 0.56, 1.0], [2.25, 0.28, 0.56, 0.0]);
                    prev = next;
                }
            }
            // 2. Anterior +X Reservoir Pocket & Contractile Vacuole + 12-globule Crimson Eyespot (Stigma) + Paraflagellar Crystal
            let res_c = Vec3::new(hx * 0.72, 0.0, 0.0);
            push_sphere_inst(&mut out.translucent_spheres, res_c, Vec3::new(1.35, 0.95, 0.95), Quat::IDENTITY, [0.56, 0.90, 0.98, 0.38], [5.0, 0.36, 0.62, 0.0]);
            push_sphere_inst(&mut out.translucent_spheres, Vec3::new(hx * 0.56, -0.92, -0.35), Vec3::splat(0.75 + 0.12 * (anim_t * 1.8).sin()), Quat::IDENTITY, [0.46, 0.86, 0.98, 0.44], [5.0, 0.38, 0.60, 0.0]);
            for st_i in 0..12usize {
                let sa = st_i as f32 * golden;
                let sp = Vec3::new(hx * 0.64 + 0.38 * (st_i as f32 / 12.0 - 0.5), 1.05 + 0.24 * sa.sin(), 0.55 + 0.24 * sa.cos());
                push_sphere_inst(&mut out.opaque_spheres, sp, Vec3::splat(0.16), Quat::IDENTITY, [0.96, 0.20, 0.16, 1.0], [5.0, 0.22, 0.65, 0.0]);
            }
            // Crystalline Paraflagellar Photoreceptor Swelling at flagellar base inside reservoir
            push_sphere_inst(&mut out.opaque_crystals, res_c + Vec3::new(0.45, 0.28, 0.18), Vec3::splat(0.28), Quat::IDENTITY, [0.98, 0.88, 0.38, 1.0], [5.0, 0.18, 0.76, 8.0]);
            // 3. Smooth 36-segment tapered emergent anterior tractellum flagellum + short non-emergent 2nd flagellum
            let mut prev = res_c + Vec3::new(0.65, 0.0, 0.0);
            for s_i in 1..=36usize {
                let frac = s_i as f32 / 36.0;
                let u = frac * 13.8;
                let env = (frac * 2.4).min(1.0);
                let phase = u * 0.72 - anim_t * 7.0;
                let next = Vec3::new(hx - 0.8 + u, 1.45 * env * phase.sin(), 0.85 * env * phase.cos());
                push_capsule_inst(&mut out.opaque_capsules, prev, next, (0.15 * (1.0 - 0.58 * frac)).max(0.05), [0.42, 0.92, 0.62, 1.0], [5.0, 0.26, 0.56, 0.0]);
                prev = next;
            }
            push_capsule_inst(&mut out.opaque_capsules, res_c - Vec3::X * 0.3, res_c + Vec3::new(0.95, -0.35, 0.15), 0.075, [0.48, 0.88, 0.68, 1.0], [5.0, 0.26, 0.56, 0.0]);
            // 4. Ten Ivory Beta-1,3-Glucan Paramylon Storage Rings (opaque_tori)
            for pm_i in 0..10usize {
                let a = pm_i as f32 * golden;
                let gp = clamp_point_inside_cell_fast(Vec3::new(-4.8 + (pm_i as f32 * 0.85), 2.1 * a.sin(), 1.9 * a.cos()), m, amoeba_lobes, amoeba_lut, 0.62);
                push_torus_inst(&mut out.opaque_tori, gp, Vec3::new(a.cos(), 0.4, a.sin()).normalize(), 0.42, 0.14, [0.96, 0.94, 0.82, 1.0], [5.0, 0.26, 0.60, 0.0]);
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ContractileVacuoleSpongiome,
                center: Vec3::new(hx * 0.56, -0.92, -0.35),
                radius_um: 1.2,
                speed_um_s: 0.0,
                extra_note: "Anterior Reservoir Contractile Vacuole & Crimson Eyespot (Stigma)".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::CiliaMetachronalKineties,
                world_pos: Vec3::new(hx * 0.72, 2.2, 0.65),
                label: "Crimson Eyespot, Reservoir & Flagellum",
            });
        }
        CellType::HumanOocyte => {
            // 1. Cutaway-clipped fibrous glycoprotein Zona Pellucida (ZP1-ZP3) outer matrix with generous perivitelline space
            let zp_outer_r = m.half_axis_x_um + 1.85;
            let zp_alpha = if trig_p > 0.05 { 0.30 } else { 0.18 };
            let zp_col = if trig_p > 0.05 {
                [0.64, 0.92, 0.98, zp_alpha]
            } else {
                [0.98, 0.88, 0.68, zp_alpha]
            };
            push_sphere_inst(
                &mut out.translucent_spheres,
                Vec3::ZERO,
                Vec3::splat(zp_outer_r),
                Quat::IDENTITY,
                zp_col,
                [1.5, 0.40, 0.62, 16.0],
            );
            // 2. First Polar Body nestled strictly inside the perivitelline space (between oolemma & ZP)
            let pb1_dir = Vec3::new(0.32, 0.94, 0.0).normalize();
            let pb1 = pb1_dir * (m.half_axis_x_um + 0.72);
            push_sphere_inst(
                &mut out.translucent_spheres,
                pb1,
                Vec3::splat(0.95),
                Quat::IDENTITY,
                [0.92, 0.72, 0.82, 0.48],
                [5.0, 0.38, 0.55, 0.0],
            );
            push_sphere_inst(
                &mut out.opaque_spheres,
                pb1,
                Vec3::splat(0.46),
                Quat::IDENTITY,
                [0.54, 0.42, 0.86, 1.0],
                [5.0, 0.36, 0.44, 0.0],
            );
            // 2b. Arrested Metaphase-II (MII) acentrosomal meiotic spindle anchored beneath the animal-pole Arp2/3 F-actin cortical cap
            let mii_center = Vec3::new(2.6, m.half_axis_x_um - 2.35, 0.45);
            let mii_axis = Vec3::new(0.88, -0.44, 0.18).normalize();
            let mii_u = mii_axis.cross(Vec3::Z).normalize_or(Vec3::Y);
            let mii_v = mii_axis.cross(mii_u).normalize();
            let pole_a = mii_center - mii_axis * 1.95;
            let pole_b = mii_center + mii_axis * 1.95;
            // Acentrosomal MTOC (aMTOC) polar caps focusing the smooth barrel-shaped MII spindle
            for &pole in &[pole_a, pole_b] {
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    pole,
                    Vec3::splat(0.16),
                    Quat::IDENTITY,
                    [0.64, 0.94, 0.82, 1.0],
                    [5.0, 0.22, 0.68, 0.0],
                );
            }
            for f_i in 0..12usize {
                let ang = f_i as f32 * std::f32::consts::TAU / 12.0;
                let bow = (mii_u * ang.cos() + mii_v * ang.sin()) * 0.86;
                let ctrl = mii_center + bow * 1.45;
                push_curved_branch(
                    &mut out.opaque_capsules,
                    pole_a,
                    ctrl,
                    pole_b,
                    0.044,
                    0.044,
                    4,
                    [0.44, 0.88, 0.74, 1.0],
                    [5.0, 0.24, 0.58, 10.0],
                );
            }
            // Paired Giemsa-banded (pattern_id = 6) sister-chromatid dyads + kinetochore plaques on MII equatorial plate
            for c_i in 0..10usize {
                let ang = c_i as f32 * std::f32::consts::TAU / 10.0;
                let radial_dir = mii_u * ang.cos() + mii_v * ang.sin();
                let cp = mii_center + radial_dir * 0.50;
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    cp,
                    Vec3::splat(0.082),
                    Quat::IDENTITY,
                    [0.98, 0.84, 0.40, 1.0],
                    [5.0, 0.22, 0.68, 0.0],
                );
                for &arm_s in &[-1.0_f32, 1.0_f32] {
                    let arm_end = cp + mii_axis * (arm_s * 0.25) + radial_dir * 0.16;
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        cp,
                        arm_end,
                        0.072,
                        [0.74, 0.46, 0.96, 1.0],
                        [5.0, 0.28, 0.52, 6.0],
                    );
                }
            }
            // 2c. Animal-pole Arp2/3 F-actin cortical cap & myosin-II collar ring anchoring the MII spindle (cortical granule-free domain)
            let cap_dir = Vec3::new(0.26, 0.91, -0.32).normalize();
            let cap_u = cap_dir.cross(Vec3::Z).normalize_or(Vec3::X);
            let cap_v = cap_dir.cross(cap_u).normalize_or(Vec3::Z);
            let cap_r_shell = m.half_axis_x_um - 0.48;
            let cap_collar_r = 1.78_f32;
            let cap_center_depth = (cap_r_shell * cap_r_shell - cap_collar_r * cap_collar_r).max(1.0).sqrt();
            let cap_collar_c = cap_dir * cap_center_depth;
            push_ring_capsules(
                &mut out.opaque_capsules,
                cap_collar_c,
                cap_dir,
                cap_collar_r,
                0.058,
                24,
                [0.92, 0.46, 0.62, 1.0],
                [2.25, 0.26, 0.56, 0.0],
            );
            for arc_i in 0..6usize {
                let a = arc_i as f32 * std::f32::consts::PI / 6.0;
                let dir_t = cap_u * a.cos() + cap_v * a.sin();
                let p_start = cap_collar_c + dir_t * cap_collar_r;
                let p_end = cap_collar_c - dir_t * cap_collar_r;
                let p_apex = cap_dir * (cap_r_shell - 0.05);
                push_curved_branch(
                    &mut out.opaque_capsules,
                    p_start,
                    p_apex,
                    p_end,
                    0.038,
                    0.038,
                    4,
                    [0.96, 0.62, 0.72, 1.0],
                    [2.25, 0.28, 0.52, 0.0],
                );
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ChromatinChromosomes,
                center: mii_center,
                radius_um: 1.9,
                speed_um_s: 0.0,
                extra_note: "Arrested Metaphase-II Acentrosomal Spindle & Sister-Chromatid Dyads".to_string(),
            });
            // 3. Docked sub-cortical granules around cortex (excluded from MII cortical granule-free domain) + Fertilization Ca2+ wave on trigger
            let wave_y = 10.0 - trig_p * 20.0;
            for cg_i in 0..38usize {
                let fy = 1.0 - 2.0 * (cg_i as f32 + 0.5) / 38.0;
                let fr = (1.0 - fy * fy).max(0.0).sqrt();
                let th = cg_i as f32 * golden;
                let p = Vec3::new(fr * th.cos(), fy, fr * th.sin()) * (m.half_axis_x_um - 0.55);
                // Biologically authentic Cortical Granule-Free Domain (CGFD) directly overlying the cortical MII spindle cap
                if p.distance(mii_center) < 2.85 {
                    continue;
                }
                if trig_p > 0.05 && p.y > wave_y {
                    // Exocytosed cortical granule contents hardening zona pellucida
                    let exo_p = p * 1.12;
                    push_sphere_inst(&mut out.opaque_spheres, exo_p, Vec3::splat(0.20), Quat::IDENTITY, [0.42, 0.96, 0.88, 1.0], [2.25, 0.16, 0.78, 0.0]);
                } else {
                    push_sphere_inst(&mut out.opaque_spheres, p, Vec3::splat(0.24), Quat::IDENTITY, [0.96, 0.78, 0.32, 1.0], [2.25, 0.24, 0.62, 0.0]);
                }
            }
            if trig_p > 0.05 {
                // Expanding intracellular Ca2+ fertilization wave ring + 2nd Polar Body extrusion inside perivitelline space
                let r_ring = (10.2 * (1.0 - (wave_y / 10.4).clamp(-0.98, 0.98).powi(2)).sqrt()).max(1.2);
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(0.0, wave_y, 0.0),
                    Vec3::Y,
                    r_ring,
                    0.16,
                    40,
                    [0.36, 0.96, 0.88, 1.0],
                    [2.25, 0.16, 0.80, 0.0],
                );
                let pb2_dir = Vec3::new(-0.32, 0.94, 0.0).normalize();
                let pb2 = pb2_dir * (m.half_axis_x_um + 0.72);
                push_sphere_inst(&mut out.translucent_spheres, pb2, Vec3::splat(0.85), Quat::IDENTITY, [0.84, 0.76, 0.94, 0.48], [5.0, 0.38, 0.55, 0.0]);
                push_sphere_inst(&mut out.opaque_spheres, pb2, Vec3::splat(0.40), Quat::IDENTITY, [0.62, 0.48, 0.92, 1.0], [5.0, 0.36, 0.44, 0.0]);
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::ActomyosinCortex,
                center: pb1,
                radius_um: 1.5,
                speed_um_s: 0.0,
                extra_note: "1st Polar Body (Asymmetric Meiosis I) & Docked Cortical Granules".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::ActomyosinCortex,
                world_pos: pb1 + Vec3::new(0.0, 1.6, 0.0),
                label: "1st Polar Body & Zona Pellucida",
            });
        }
        CellType::ReptileOvum => {
            // 1. Cutaway-clipped Concentric Macrolecithal Lipovitellin Yolk Shells (pattern_id = 15)
            //    revealing nested circadian white/yellow yolk lamellae around the smooth flask-shaped
            //    White-Yolk Latebra & Nucleus of Pander (rendered in MembraneMeshCache::opaque_vertices).
            let yolk_c = Vec3::new(0.0, -0.7, 0.0);
            let yolk_r = 8.4 + 0.65 * world.params.turgor_pressure_mpa;
            for &(scale_f, col, mat) in &[
                (1.00_f32, [0.96, 0.74, 0.22, 0.50], [2.0, 0.36, 0.44, 15.0]),
                (0.74_f32, [0.98, 0.84, 0.38, 0.34], [2.0, 0.34, 0.36, 15.0]),
                (0.48_f32, [0.94, 0.68, 0.18, 0.32], [2.0, 0.32, 0.30, 15.0]),
            ] {
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    yolk_c,
                    Vec3::splat(yolk_r * scale_f),
                    Quat::IDENTITY,
                    col,
                    mat,
                );
            }
            // 2. Apical Cytoplasmic Blastodisc (+Y active ooplasm meniscus cradling germinal vesicle or discoidal blastomeres)
            if trig_p > 0.05 {
                let pairs = [(0.9, 0.9), (-0.9, 0.9), (0.9, -0.9), (-0.9, -0.9), (2.4, 0.0), (-2.4, 0.0)];
                for (bx, bz) in pairs {
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        Vec3::new(bx, 8.6, bz),
                        Vec3::new(0.95, 0.75, 0.95),
                        Quat::IDENTITY,
                        [0.94, 0.90, 0.80, 0.72],
                        [5.0, 0.32, 0.56, 0.0],
                    );
                }
            } else {
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    Vec3::new(0.0, 8.58, 0.0),
                    Vec3::new(4.55, 1.15, 4.35),
                    Quat::IDENTITY,
                    [0.96, 0.92, 0.82, 0.30],
                    [2.0, 0.34, 0.50, 0.0],
                );
            }
            // 4. Smooth double-stranded braided albumen Chalazae stabilizers extending out along +-X
            //    anchored cleanly into the intact lower vitelline hemisphere (y = -0.55, z = -0.35) below the cutaway lip
            let ch_y0 = -0.55_f32;
            let ch_z0 = -0.35_f32;
            let ch_x_anchor = (m.half_axis_x_um.powi(2) - ch_y0 * ch_y0 - ch_z0 * ch_z0)
                .max(1.0)
                .sqrt()
                - 0.12;
            for side in [-1.0_f32, 1.0_f32] {
                let ch_segs = 32usize;
                let ch_len = 5.4_f32;
                for strand in 0..2usize {
                    let phase_off = strand as f32 * std::f32::consts::PI;
                    let strand_col = if strand == 0 {
                        [0.93, 0.95, 0.99, 1.0]
                    } else {
                        [0.84, 0.88, 0.94, 1.0]
                    };
                    let mut prev = Vec3::new(side * ch_x_anchor, ch_y0, ch_z0);
                    for c_i in 1..=ch_segs {
                        let t = c_i as f32 / ch_segs as f32;
                        let u = t * ch_len;
                        let env = (t * 2.8).min(1.0) * (1.0 - 0.25 * t);
                        let ang = side * t * std::f32::consts::TAU * 2.4 + phase_off;
                        let next = Vec3::new(
                            side * (ch_x_anchor + u),
                            ch_y0 + 0.52 * env * ang.sin(),
                            ch_z0 + 0.52 * env * ang.cos(),
                        );
                        let rad = (0.20 * (1.0 - 0.42 * t)).max(0.10);
                        push_capsule_inst(&mut out.opaque_capsules, prev, next, rad, strand_col, [5.0, 0.32, 0.54, 0.0]);
                        prev = next;
                    }
                }
            }
            out.pickables.push(PickableBody {
                kind: OrganelleKind::LipidDropletErgosterol,
                center: yolk_c,
                radius_um: 3.5,
                speed_um_s: 0.0,
                extra_note: "Macrolecithal Lipovitellin Yolk Mass & White-Yolk Latebra Core".to_string(),
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::LipidDropletErgosterol,
                world_pos: Vec3::new(0.0, -3.8, 0.0),
                label: "Giant Yolk & Latebra Core",
            });
            out.callouts.push(CalloutAnchor {
                kind: OrganelleKind::NucleusEnvelope,
                world_pos: Vec3::new(0.0, 9.8, 0.0),
                label: "Apical Blastodisc (Discoidal Site)",
            });
        }
        _ => {}
    }

    // 15. Mobile Cytoplasmic Organelles Routed to Dedicated Anatomical Unit Meshes
    for org in &world.mobile_organelles {
        if !vis.is_visible(org.kind) {
            continue;
        }
        match org.kind {
            OrganelleKind::Mitochondrion => {
                let scale = Vec3::new(
                    org.radius_um * org.aspect_ratio,
                    org.radius_um * 1.10,
                    org.radius_um * 1.10,
                );
                let psi_norm = ((org.membrane_potential_mv - 20.0) / 150.0).clamp(0.05, 1.0);
                let base_c = org.kind.rgba_f32();
                let depol_c = [0.38, 0.36, 0.38, 1.0];
                let live_col = [
                    depol_c[0] + (base_c[0] - depol_c[0]) * psi_norm,
                    depol_c[1] + (base_c[1] - depol_c[1]) * psi_norm,
                    depol_c[2] + (base_c[2] - depol_c[2]) * psi_norm,
                    1.0,
                ];
                let (live_col, mito_mat) = highlight_if_selected(
                    org.kind,
                    selected_kind,
                    live_col,
                    [5.0, 0.30, psi_norm, 1.0],
                );
                push_sphere_inst(
                    &mut out.opaque_mitos,
                    org.position_um,
                    scale,
                    org.orientation,
                    live_col,
                    mito_mat,
                );
            }
            OrganelleKind::Chloroplast => {
                let scale = Vec3::new(
                    org.radius_um * org.aspect_ratio,
                    org.radius_um * 1.25,
                    org.radius_um * org.aspect_ratio,
                );
            let base_c = if matches!(ct, CellType::MarineDiatom | CellType::Dinoflagellate) {
                [0.74, 0.56, 0.16, 1.0]
            } else {
                org.kind.rgba_f32()
            };
            let (ch_col, ch_mat) = highlight_if_selected(
                org.kind,
                selected_kind,
                base_c,
                [5.0, 0.32, 0.25, 2.0],
            );
                push_sphere_inst(
                    &mut out.opaque_chloros,
                    org.position_um,
                    scale,
                    org.orientation,
                    ch_col,
                    ch_mat,
                );
            }
            OrganelleKind::TriuretCrystalInclusion => {
                let scale = Vec3::new(
                    org.radius_um * org.aspect_ratio,
                    org.radius_um,
                    org.radius_um,
                );
                let (cr_col, cr_mat) = highlight_if_selected(
                    org.kind,
                    selected_kind,
                    org.kind.rgba_f32(),
                    [5.0, 0.15, 0.65, 8.0],
                );
                push_sphere_inst(
                    &mut out.opaque_crystals,
                    org.position_um,
                    scale,
                    org.orientation,
                    cr_col,
                    cr_mat,
                );
            }
            OrganelleKind::FoodVacuolePhagosome => {
                let mut vac_c = org.kind.rgba_f32();
                vac_c[3] = 0.42;
                let (vac_c, vac_mat) = highlight_if_selected(
                    org.kind,
                    selected_kind,
                    vac_c,
                    [5.0, 0.40, 0.60, 0.0],
                );
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    org.position_um,
                    Vec3::new(org.radius_um * org.aspect_ratio, org.radius_um, org.radius_um),
                    org.orientation,
                    vac_c,
                    vac_mat,
                );
                // Internal phagocytosed prey / hydrolase granules
                for g_i in 0..3 {
                    let off = Vec3::new(
                        (g_i as f32 - 1.0) * org.radius_um * 0.28,
                        ((g_i * 2) as f32 - 1.5) * org.radius_um * 0.16,
                        0.0,
                    );
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        org.position_um + off,
                        Vec3::splat(org.radius_um * 0.26),
                        Quat::IDENTITY,
                        [0.45, 0.62, 0.38, 1.0],
                        [5.0, 0.30, 0.22, 7.0],
                    );
                }
            }
            OrganelleKind::Peroxisome => {
                let mut env_c = org.kind.rgba_f32();
                env_c[3] = 0.52;
                let (env_c, env_mat) = highlight_if_selected(
                    org.kind,
                    selected_kind,
                    env_c,
                    [5.0, 0.36, 0.48, 0.0],
                );
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    org.position_um,
                    Vec3::splat(org.radius_um),
                    org.orientation,
                    env_c,
                    env_mat,
                );
                // Dense urate-oxidase crystalline core inside peroxisomal matrix
                push_sphere_inst(
                    &mut out.opaque_crystals,
                    org.position_um,
                    Vec3::new(0.56, 0.48, 0.48) * org.radius_um,
                    org.orientation,
                    [0.72, 0.96, 0.84, 1.0],
                    [5.0, 0.20, 0.60, 8.0],
                );
            }
            OrganelleKind::Endosome => {
                let mut env_c = org.kind.rgba_f32();
                env_c[3] = 0.44;
                let (env_c, env_mat) = highlight_if_selected(
                    org.kind,
                    selected_kind,
                    env_c,
                    [5.0, 0.38, 0.52, 0.0],
                );
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    org.position_um,
                    Vec3::new(org.radius_um * org.aspect_ratio, org.radius_um, org.radius_um),
                    org.orientation,
                    env_c,
                    env_mat,
                );
                // Multivesicular body (MVB) intraluminal vesicles (ILVs)
                let ilv_offsets = [
                    Vec3::new(0.28, 0.20, 0.14),
                    Vec3::new(-0.26, -0.18, 0.20),
                    Vec3::new(0.06, -0.24, -0.26),
                ];
                let ilv_col = [0.76, 0.64, 0.96, 1.0];
                for off in ilv_offsets {
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        org.position_um + org.orientation * (off * org.radius_um),
                        Vec3::splat(org.radius_um * 0.28),
                        Quat::IDENTITY,
                        ilv_col,
                        [5.0, 0.30, 0.32, 0.0],
                    );
                }
            }
            OrganelleKind::Lysosome => {
                let acid_norm = ((6.8 - org.lumen_ph) / 2.1).clamp(0.0, 1.0);
                let base_c = org.kind.rgba_f32();
                let alk_c = [0.55, 0.56, 0.66, 1.0];
                let mut env_c = [
                    alk_c[0] + (base_c[0] - alk_c[0]) * acid_norm,
                    alk_c[1] + (base_c[1] - alk_c[1]) * acid_norm,
                    alk_c[2] + (base_c[2] - alk_c[2]) * acid_norm,
                    0.54,
                ];
                let core_c = [
                    (env_c[0] * 0.85 + 0.10).clamp(0.0, 1.0),
                    (env_c[1] * 0.72).clamp(0.0, 1.0),
                    (env_c[2] * 0.76).clamp(0.0, 1.0),
                    1.0,
                ];
                let (hl_env, env_mat) = highlight_if_selected(
                    org.kind,
                    selected_kind,
                    env_c,
                    [5.0, 0.36, 0.50, 0.0],
                );
                env_c = hl_env;
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    org.position_um,
                    Vec3::new(org.radius_um * org.aspect_ratio, org.radius_um, org.radius_um),
                    org.orientation,
                    env_c,
                    env_mat,
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    org.position_um,
                    Vec3::splat(org.radius_um * 0.54),
                    org.orientation,
                    core_c,
                    [5.0, 0.28, 0.30, 0.0],
                );
                for g_sign in [-1.0_f32, 1.0_f32] {
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        org.position_um + Vec3::new(g_sign * 0.24, -g_sign * 0.16, 0.22) * org.radius_um,
                        Vec3::splat(org.radius_um * 0.22),
                        Quat::IDENTITY,
                        [0.95, 0.66, 0.72, 1.0],
                        [5.0, 0.28, 0.35, 0.0],
                    );
                }
            }
            OrganelleKind::LipidDropletErgosterol => {
                let base_c = org.kind.rgba_f32();
                let (live_col, mob_mat) = highlight_if_selected(
                    org.kind,
                    selected_kind,
                    base_c,
                    [5.0, 0.28, 0.42, 0.0],
                );
                if ct == CellType::AlveolarPneumocyte {
                    // Multilamellar DPPC surfactant body: concentric phospholipid lamellar onion-ring bilayers (pattern_id = 13)
                    let mut shell_c = [0.84, 0.94, 0.98, 0.56];
                    shell_c[3] = 0.56;
                    let mut core_mat = mob_mat;
                    core_mat[3] = 13.0;
                    push_sphere_inst(
                        &mut out.translucent_spheres,
                        org.position_um,
                        Vec3::splat(org.radius_um * 1.15),
                        Quat::IDENTITY,
                        shell_c,
                        [5.0, 0.36, 0.55, 13.0],
                    );
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        org.position_um,
                        Vec3::splat(org.radius_um * 0.68),
                        org.orientation,
                        live_col,
                        core_mat,
                    );
                    for ring_ax in [Vec3::X, Vec3::Y] {
                        push_ring_capsules(
                            &mut out.opaque_capsules,
                            org.position_um,
                            ring_ax,
                            org.radius_um * 0.88,
                            0.024,
                            16,
                            [0.98, 0.92, 0.68, 1.0],
                            [5.0, 0.24, 0.55, 0.0],
                        );
                    }
                } else {
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        org.position_um,
                        Vec3::splat(org.radius_um),
                        org.orientation,
                        live_col,
                        mob_mat,
                    );
                    if ct == CellType::IntestinalEnterocyte {
                        push_ring_capsules(
                            &mut out.opaque_capsules,
                            org.position_um,
                            Vec3::Y,
                            org.radius_um * 0.96,
                            0.022,
                            14,
                            [0.98, 0.94, 0.72, 1.0],
                            [5.0, 0.24, 0.50, 0.0],
                        );
                    }
                }
            }
            _ => {
                let scale = Vec3::new(org.radius_um * org.aspect_ratio, org.radius_um, org.radius_um);
                let live_col = org.kind.rgba_f32();
                let kind_mat_id = if org.kind == OrganelleKind::RibosomePolysome {
                    2.2
                } else {
                    5.0
                };
                let (live_col, mob_mat) = highlight_if_selected(
                    org.kind,
                    selected_kind,
                    live_col,
                    [kind_mat_id, 0.32, 0.28, 0.0],
                );
                push_sphere_inst(
                    &mut out.opaque_spheres,
                    org.position_um,
                    scale,
                    org.orientation,
                    live_col,
                    mob_mat,
                );
            }
        }
        out.pickables.push(PickableBody {
            kind: org.kind,
            center: org.position_um,
            radius_um: (org.radius_um * org.aspect_ratio).max(0.24),
            speed_um_s: org.velocity_um_s.length() * real_scale,
            extra_note: match org.kind {
                OrganelleKind::Mitochondrion => format!(
                    "Live Matrix pH {:.2} | dPsi {:.0} mV{}",
                    org.lumen_ph,
                    org.membrane_potential_mv,
                    if world.params.cccp_uncoupler_active { " (CCCP Uncoupled)" } else { "" }
                ),
                OrganelleKind::Lysosome | OrganelleKind::Endosome => format!(
                    "V-ATPase Lumen pH {:.2} | dPsi {:.0} mV",
                    org.lumen_ph, org.membrane_potential_mv
                ),
                _ => format!(
                    "Lumen pH {:.2} | dPsi {:.0} mV",
                    org.lumen_ph, org.membrane_potential_mv
                ),
            },
        });
    }

    // 16. Active Motor Cargo Vesicles
    if vis.is_visible(OrganelleKind::MotorCargoVesicle) {
        for (i, mv) in world.motor_vesicles.iter().enumerate() {
            let col = match mv.polarity {
                MotorPolarity::Kinesin1PlusEnd | MotorPolarity::YeastMyo2Polarized => {
                    [0.83, 0.64, 0.30, 1.0]
                }
                MotorPolarity::DyneinMinusEnd => [0.38, 0.58, 0.80, 1.0],
                MotorPolarity::MyosinXiCyclosis => [0.46, 0.74, 0.56, 1.0],
                MotorPolarity::AmoebaSolGelStream => [0.80, 0.52, 0.56, 1.0],
            };
            let (col, mv_mat) = highlight_if_selected(
                OrganelleKind::MotorCargoVesicle,
                selected_kind,
                col,
                [5.0, 0.25, 0.42, 0.0],
            );
            push_sphere_inst(
                &mut out.opaque_spheres,
                mv.position_um,
                Vec3::splat(mv.radius_um),
                Quat::IDENTITY,
                col,
                mv_mat,
            );
            if i % 4 == 0 {
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::MotorCargoVesicle,
                    center: mv.position_um,
                    radius_um: 0.22,
                    speed_um_s: mv.velocity_um_s.length(),
                    extra_note: format!("Active Motor Cargo ({:?})", mv.polarity),
                });
            }
        }
    }

    // 17. G0 Movement Phase: Locomotion Apparatus & Environmental Substrate Cues
    if m.motility_active {
        let t_m = m.motility_time_s;
        let paralyzed = world.cycle.furrow_inhibitor_active;
        let flow_t = if paralyzed { 0.0 } else { t_m };
        let push_focal_plaques = |opaque_spheres: &mut Vec<GpuInstanceRaw>,
                                  opaque_capsules: &mut Vec<GpuInstanceRaw>,
                                  hx: f32,
                                  ryz: f32,
                                  count: usize,
                                  draw_stress_fibers: bool| {
            let denom = (count.saturating_sub(1)).max(1) as f32;
            let mut plaque_pts = Vec::with_capacity(count);
            for fa_i in 0..count {
                let fx = -2.6 + (fa_i as f32 / denom) * 5.2;
                let fz = ((fa_i % 3) as f32 - 1.0) * 1.15;
                let fy = -ryz
                    * (1.0 - (fx / hx.max(1.0)).powi(2) - (fz / ryz.max(1.0)).powi(2))
                        .max(0.18)
                        .sqrt()
                    + 0.10;
                let fa_pos = Vec3::new(fx, fy, fz);
                plaque_pts.push(fa_pos);
                let fa_norm = Vec3::new(
                    fx / (hx * hx).max(1.0),
                    fy / (ryz * ryz).max(1.0),
                    fz / (ryz * ryz).max(1.0),
                )
                .normalize_or_zero();
                push_sphere_inst(
                    opaque_spheres,
                    fa_pos,
                    Vec3::new(0.38, 0.09, 0.22),
                    Quat::from_rotation_arc(Vec3::Y, fa_norm),
                    [0.95, 0.72, 0.34, 1.0],
                    [5.0, 0.25, 0.50, 0.0],
                );
            }
            if draw_stress_fibers && plaque_pts.len() >= 4 {
                let stress_col = [0.84, 0.36, 0.48, 0.90];
                let pairs = [(0usize, 3usize), (1, 4), (0, 2), (2, count - 1)];
                for (ia, ib) in pairs {
                    let pa = plaque_pts[ia] + Vec3::new(0.0, 0.16, 0.0);
                    let pb = plaque_pts[ib.min(plaque_pts.len() - 1)] + Vec3::new(0.0, 0.16, 0.0);
                    let mid = pa.lerp(pb, 0.5) + Vec3::new(0.0, 0.36, 0.0);
                    push_curved_branch(
                        opaque_capsules,
                        pa,
                        mid,
                        pb,
                        0.030,
                        0.024,
                        5,
                        stress_col,
                        [5.0, 0.28, 0.42, 0.0],
                    );
                }
            }
        };
        let push_woven_ecm = |translucent_capsules: &mut Vec<GpuInstanceRaw>, hx: f32, ryz: f32, rate: f32| {
            // Contoured organic collagen ECM mat tucked directly beneath the ventral contact patch
            let ecm_mat = [5.0, 0.38, 0.28, 0.0];
            let long_col = [0.42, 0.62, 0.78, 0.42];
            let cross_col = [0.34, 0.52, 0.68, 0.30];
            let ventral_y_at = |x: f32, z: f32| -> f32 {
                let rad_sq = ((x / hx.max(1.0)).powi(2) + (z / ryz.max(1.0)).powi(2)).min(0.65);
                -ryz * (1.0 - rad_sq).max(0.25).sqrt() - 0.16
            };
            for ecm_i in 0..5usize {
                let z_base = ((ecm_i as f32 / 4.0) * 2.0 - 1.0) * 1.45;
                let max_x = (3.4 * (1.0 - (z_base / 1.85).powi(2)).max(0.20).sqrt()).max(1.4);
                let shift = (((ecm_i as f32 * 1.6 + flow_t * rate) % (max_x * 2.0)) + max_x * 2.0) % (max_x * 2.0);
                let x_mid = (max_x - shift).clamp(-max_x * 0.55, max_x * 0.55);
                let und = 0.26 * (ecm_i as f32 * 1.35 + flow_t * 0.4).sin();
                let x_a = (x_mid - 1.45).max(-max_x);
                let x_b = (x_mid + 1.45).min(max_x);
                let a = Vec3::new(x_a, ventral_y_at(x_a, z_base), z_base - 0.16 * und);
                let b = Vec3::new(x_b, ventral_y_at(x_b, z_base), z_base + 0.16 * und);
                let ctrl = Vec3::new(0.5 * (x_a + x_b), ventral_y_at(0.5 * (x_a + x_b), z_base) - 0.05, z_base + 0.34 * und);
                push_curved_branch(translucent_capsules, a, ctrl, b, 0.038, 0.028, 4, long_col, ecm_mat);
            }
            for tr_i in 0..4usize {
                let shift = (((tr_i as f32 * 1.7 + flow_t * rate * 0.85) % 6.8) + 6.8) % 6.8;
                let x = 3.4 - shift;
                let max_z = (1.65 * (1.0 - (x / 3.8).powi(2)).max(0.20).sqrt()).max(0.8);
                let bend_x = if tr_i % 2 == 0 { 0.28 } else { -0.28 };
                let a = Vec3::new(x - bend_x * 0.35, ventral_y_at(x, -max_z), -max_z);
                let b = Vec3::new(x + bend_x * 0.35, ventral_y_at(x, max_z), max_z);
                let ctrl = Vec3::new(x + bend_x, ventral_y_at(x, 0.0) - 0.05, 0.0);
                push_curved_branch(translucent_capsules, a, ctrl, b, 0.030, 0.024, 4, cross_col, ecm_mat);
            }
        };
        match ct {
            CellType::AnimalMeiosis => {
                // 24-segment sinusoidal 9+2 axonemal flagellum + helical mitochondrial midpiece sheath + anterior acrosomal cap
                // Anchored flush on the intact lower-posterior plasma membrane so the basal body & sheath never float inside the cutaway
                let flag_col = [0.64, 0.84, 0.94, 1.0];
                let base_x = -m.half_axis_x_um * 0.982;
                let r_surf = cell_transverse_radius_at_x(base_x, m.half_axis_x_um, m.radius_yz_um, m.furrow_pinch);
                let dir_yz = Vec3::new(0.0, -1.52, -0.92).normalize_or_zero();
                let base_pt = Vec3::new(base_x, dir_yz.y * r_surf * 0.96, dir_yz.z * r_surf * 0.96);
                push_torus_inst(
                    &mut out.opaque_tori,
                    base_pt,
                    Vec3::X,
                    0.44,
                    0.18,
                    OrganelleKind::CentrosomeMicrotubules.rgba_f32(),
                    [5.0, 0.25, 0.45, 0.0],
                );
                // Caudal membrane neck collar around flagellar emergence
                push_torus_inst(
                    &mut out.opaque_tori,
                    base_pt + Vec3::new(0.16, 0.0, 0.0),
                    Vec3::X,
                    0.56,
                    0.12,
                    [0.52, 0.78, 0.88, 1.0],
                    [5.0, 0.30, 0.50, 0.0],
                );
                // Cutaway-aware translucent anterior acrosomal cap + hydrolytic acrosin enzyme foci
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    Vec3::new(m.half_axis_x_um * 0.88, 0.0, 0.0),
                    Vec3::new(0.88, 1.92, 1.92),
                    Quat::IDENTITY,
                    [0.95, 0.80, 0.40, 0.34],
                    [1.8, 0.36, 0.58, 0.0],
                );
                for a_i in 0..8usize {
                    let ang = a_i as f32 * std::f32::consts::TAU / 8.0;
                    let ap = Vec3::new(m.half_axis_x_um * 0.90, 1.28 * ang.cos(), 1.28 * ang.sin());
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        ap,
                        Vec3::splat(0.095),
                        Quat::IDENTITY,
                        [0.98, 0.84, 0.42, 1.0],
                        [2.25, 0.26, 0.52, 0.0],
                    );
                }
                // Helical mitochondrial sheath wrapping proximal 2.8 um of the flexing axoneme
                let flag_center_at = |x_dist: f32| -> Vec3 {
                    let f = (x_dist / 14.5).clamp(0.0, 1.0);
                    let amp = 0.25 + 1.55 * f;
                    let phase = f * 7.8 - flow_t * 14.0;
                    Vec3::new(
                        base_pt.x - x_dist,
                        base_pt.y + amp * phase.sin(),
                        base_pt.z + 0.42 * amp * (phase + 0.7).cos(),
                    )
                };
                let mut prev_h = flag_center_at(0.0) + Vec3::new(0.0, 0.36, 0.0);
                for s_i in 1..=20usize {
                    let frac = s_i as f32 / 20.0;
                    let c = flag_center_at(frac * 2.8);
                    let h_ang = frac * std::f32::consts::TAU * 4.5 + flow_t * 1.2;
                    let r_sheath = 0.36 - 0.14 * frac;
                    let cur_h = c + Vec3::new(0.0, r_sheath * h_ang.cos(), r_sheath * h_ang.sin());
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        prev_h,
                        cur_h,
                        0.115,
                        [0.84, 0.56, 0.30, 1.0],
                        [5.0, 0.28, 0.45, 19.0],
                    );
                    prev_h = cur_h;
                }
                let mut prev = base_pt;
                for s_i in 1..=24 {
                    let frac = s_i as f32 / 24.0;
                    let pt = flag_center_at(frac * 14.5);
                    let r_seg = 0.16 * (1.0 - 0.55 * frac).max(0.065);
                    push_capsule_inst(&mut out.opaque_capsules, prev, pt, r_seg, flag_col, [5.0, 0.25, 0.45, 0.0]);
                    prev = pt;
                }
                // Coherent hydrodynamic slipstream wake behind the beating flagellum
                for p_i in 0..16 {
                    let u = ((p_i as f32 * 0.0625 + flow_t * 0.75) % 1.0 + 1.0) % 1.0;
                    let x = base_pt.x - 1.5 - u * 13.5;
                    let cone_r = 0.65 + 1.45 * u;
                    let ang = p_i as f32 * golden + flow_t * 2.6;
                    let p = Vec3::new(x, base_pt.y + cone_r * ang.cos(), base_pt.z + cone_r * ang.sin());
                    push_sphere_inst(&mut out.opaque_spheres, p, Vec3::splat(0.085), Quat::IDENTITY, [0.46, 0.78, 0.95, 0.85], [5.0, 0.35, 0.50, 0.0]);
                }
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::CentrosomeMicrotubules,
                    center: base_pt + Vec3::new(-6.5, 0.0, 0.0),
                    radius_um: 1.0,
                    speed_um_s: world.motility_summary().1,
                    extra_note: "9+2 Axonemal Flagellum (Outer/Inner Dynein Arms)".to_string(),
                });
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::Mitochondrion,
                    world_pos: base_pt + Vec3::new(-1.5, 1.4, 0.0),
                    label: "Mitochondrial Midpiece",
                });
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::CentrosomeMicrotubules,
                    world_pos: base_pt + Vec3::new(-6.0, 1.8, 0.0),
                    label: "9+2 Flagellum",
                });
            }
            CellType::AnimalSomatic => {
                // Continuous curved leading-edge lamellipodium ruffle veil + 7 tapering curved filopodia + membrane-anchored focal adhesions
                let lam_col = [0.88, 0.46, 0.58, 0.52];
                let filo_col = [0.92, 0.62, 0.68, 1.0];
                let hx = m.half_axis_x_um;
                let ryz = m.radius_yz_um;
                for arc_idx in 0..2usize {
                    let y_off = if arc_idx == 0 { -ryz * 0.36 } else { -ryz * 0.24 };
                    let a_l = Vec3::new(hx * 0.88, y_off, -2.5);
                    let a_r = Vec3::new(hx * 0.88, y_off, 2.5);
                    let ruffle_wave = (flow_t * 2.8 + arc_idx as f32 * 1.4).sin() * 0.35;
                    let a_ctrl = Vec3::new(hx + 1.25 + ruffle_wave.abs(), y_off + 0.25 * ruffle_wave, 0.0);
                    push_curved_branch(
                        &mut out.translucent_capsules,
                        a_l,
                        a_ctrl,
                        a_r,
                        0.24,
                        0.16,
                        8,
                        lam_col,
                        [5.0, 0.45, 0.55, 0.0],
                    );
                }
                for f_i in 0..7 {
                    let s = (f_i as f32 / 6.0) * 2.0 - 1.0;
                    let wave = (flow_t * 3.2 + f_i as f32 * 1.1).sin();
                    let lat_sign = if f_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                    let p0 = Vec3::new(
                        hx * (0.94 - 0.06 * s * s),
                        -ryz * 0.34,
                        s * 2.25,
                    );
                    let p1 = p0 + Vec3::new(2.15 + 0.55 * wave.abs(), -0.18 + 0.24 * wave, s * 1.35);
                    let ctrl = p0.lerp(p1, 0.5)
                        + Vec3::new(0.25, 0.22 * wave, 0.32 * lat_sign);
                    push_curved_branch(
                        &mut out.opaque_capsules,
                        p0,
                        ctrl,
                        p1,
                        0.056,
                        0.020,
                        4,
                        filo_col,
                        [5.0, 0.28, 0.40, 0.0],
                    );
                }
                push_focal_plaques(&mut out.opaque_spheres, &mut out.opaque_capsules, hx, ryz, 6, true);
                push_woven_ecm(&mut out.translucent_capsules, hx, ryz, 2.2);
                out.pickables.push(PickableBody {
                    kind: OrganelleKind::ActomyosinCortex,
                    center: Vec3::new(hx + 1.35, -ryz * 0.25, 0.0),
                    radius_um: 1.55,
                    speed_um_s: world.motility_summary().1,
                    extra_note: "Arp2/3 Branched Lamellipodium & Leading-Edge Filopodia".to_string(),
                });
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::ActomyosinCortex,
                    world_pos: Vec3::new(hx + 1.8, -ryz * 0.25, 0.0),
                    label: "Lamellipodium + Filopodia",
                });
            }
            CellType::ApicomplexanTachyzoite => {
                // Continuous helical MIC2/AMA1 adhesin ribbon wrapping the pellicle + extruded conoid collar + retrograde glideosome chevrons
                let mut prev_rib: Option<Vec3> = None;
                for h_i in 0..=32usize {
                    let u = h_i as f32 / 32.0;
                    let x = m.half_axis_x_um * 0.86 - u * (m.half_axis_x_um * 1.92);
                    let th = u * 3.0 * std::f32::consts::TAU + flow_t * 6.0;
                    let (sy, r_s) = apicomplexan_spine_and_radius(x.clamp(-m.half_axis_x_um * 0.96, m.half_axis_x_um * 0.96), m);
                    let r_rib = (r_s + 0.14).max(1.2);
                    let pt = Vec3::new(x, sy + r_rib * th.sin(), r_rib * th.cos());
                    if let Some(p0) = prev_rib {
                        push_capsule_inst(&mut out.opaque_capsules, p0, pt, 0.082, [0.36, 0.88, 0.96, 1.0], [5.0, 0.24, 0.56, 0.0]);
                    }
                    if h_i % 5 == 0 {
                        // Retrograde MyoA-actin translocation adhesin plaque along ribbon
                        push_sphere_inst(&mut out.opaque_spheres, pt, Vec3::splat(0.14), Quat::IDENTITY, [0.98, 0.84, 0.36, 1.0], [5.0, 0.22, 0.58, 0.0]);
                    }
                    prev_rib = Some(pt);
                }
                // Anterior extruded apical conoid + forward glide velocity arrows (+X)
                let tip_x = m.half_axis_x_um + 0.45;
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(tip_x, apicomplexan_spine_and_radius(m.half_axis_x_um * 0.95, m).0, 0.0),
                    Vec3::X,
                    0.46,
                    0.075,
                    16,
                    [0.98, 0.78, 0.32, 1.0],
                    [5.0, 0.22, 0.58, 0.0],
                );
                for b_i in 0..8usize {
                    let x = 11.5 - (((b_i as f32 * 2.9 + flow_t * 5.2) % 23.0) + 23.0) % 23.0;
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(x - 0.65, -3.85, -3.2), Vec3::new(x + 0.25, -3.85, -3.2), 0.055, [0.36, 0.58, 0.76, 0.85], [5.0, 0.35, 0.25, 0.0]);
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(x - 0.65, -3.85, 3.2), Vec3::new(x + 0.25, -3.85, 3.2), 0.055, [0.36, 0.58, 0.76, 0.85], [5.0, 0.35, 0.25, 0.0]);
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::InnerMembraneComplexGlideosome,
                    world_pos: Vec3::new(0.0, 3.2, 0.0),
                    label: "Helical Glideosome Trail",
                });
            }
            CellType::CiliateParamecium => {
                // 32 helical freshwater slipstream particles & wake streaks
                let rev = if world.params.turgor_pressure_mpa > 0.78 { 1.0 } else { -1.0 };
                for p_i in 0..32 {
                    let shift = (((p_i as f32 * 0.95 + flow_t * 14.0) % 30.0) + 30.0) % 30.0;
                    let x = if rev < 0.0 { 15.0 - shift } else { -15.0 + shift };
                    let a = p_i as f32 * golden + flow_t * 2.2;
                    let r = 5.4 + (p_i % 4) as f32 * 0.85;
                    let p0 = Vec3::new(x, r * a.cos(), r * a.sin());
                    let p1 = p0 + Vec3::X * (0.9 * rev);
                    push_capsule_inst(&mut out.opaque_capsules, p0, p1, 0.052, [0.42, 0.85, 0.94, 0.88], [5.0, 0.30, 0.45, 0.0]);
                }
            }
            CellType::ProtistAmoebaProteus => {
                // Scrolling benthic glass-slide reference grid at y = -2.2 & detritus grains
                for g_i in 0..9 {
                    let x = 14.0 - (((g_i as f32 * 3.1 + flow_t * 1.8) % 28.0) + 28.0) % 28.0;
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(x, -2.25, -10.5), Vec3::new(x, -2.25, 10.5), 0.048, [0.32, 0.44, 0.58, 0.78], [5.0, 0.35, 0.25, 0.0]);
                }
                for d_i in 0..18 {
                    let x = 13.0 - (((d_i as f32 * 1.55 + flow_t * 1.8) % 26.0) + 26.0) % 26.0;
                    let z = ((d_i * 7) as f32).sin() * 9.5;
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(x, -2.18, z), Vec3::splat(0.14), Quat::IDENTITY, [0.58, 0.64, 0.52, 0.85], [5.0, 0.32, 0.25, 0.0]);
                }
            }
            CellType::MammalianNeuron => {
                // Distal axonal growth-cone lamellipodial veil & probing filopodia + dendritic searching tips seeking synaptic partners
                let base_x = 14.8;
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    Vec3::new(base_x + 0.65, 0.0, 0.0),
                    Vec3::new(1.15, 1.55, 1.45),
                    Quat::IDENTITY,
                    [0.44, 0.86, 0.72, 0.36],
                    [5.0, 0.38, 0.55, 0.0],
                );
                for f_i in 0..8 {
                    let a = f_i as f32 * std::f32::consts::TAU / 8.0;
                    let wave = (flow_t * 2.8 + f_i as f32 * 0.9).sin();
                    let p0 = Vec3::new(base_x, 0.4 * a.cos(), 0.4 * a.sin());
                    let p1 = p0 + Vec3::new(2.0 + 0.65 * wave.abs(), (1.65 + 0.55 * wave) * a.cos(), (1.65 + 0.55 * wave) * a.sin());
                    push_capsule_inst(&mut out.opaque_capsules, p0, p1, 0.058, [0.46, 0.88, 0.68, 1.0], [5.0, 0.28, 0.40, 0.0]);
                }
                // Anchor dendritic searching filopodia directly onto the real distal dendrite branch tips
                for (d_i, tree) in neuron_dendrite_trees(m.neuron_outgrowth).into_iter().enumerate() {
                    let base_dir = (tree.tip_a - tree.fork).normalize_or(Vec3::new(-1.0, 0.3, 0.0));
                    for &(dtip, dir_hint) in &[
                        (tree.tip_b, (tree.tip_b - tree.fork).normalize_or(base_dir)),
                        (tree.sub_tip, (tree.sub_tip - tree.tip_a).normalize_or(base_dir)),
                    ] {
                        let lat_u = dir_hint.cross(Vec3::Y).normalize_or(Vec3::Z);
                        let lat_v = dir_hint.cross(lat_u).normalize_or(Vec3::Y);
                        for sub_i in 0..3usize {
                            let s = (sub_i as f32) - 1.0;
                            let wag = (flow_t * 3.1 + d_i as f32 * 1.1 + sub_i as f32 * 0.8).sin();
                            let seek_end = dtip
                                + dir_hint * (1.15 + 0.35 * wag.abs())
                                + lat_u * (s * 0.52 + 0.24 * wag)
                                + lat_v * (0.28 * wag);
                            push_capsule_inst(&mut out.opaque_capsules, dtip, seek_end, 0.046, [0.48, 0.86, 0.96, 1.0], [5.0, 0.26, 0.45, 0.0]);
                            push_sphere_inst(&mut out.opaque_spheres, seek_end, Vec3::splat(0.10), Quat::IDENTITY, [0.98, 0.84, 0.42, 1.0], [5.0, 0.24, 0.56, 0.0]);
                        }
                    }
                }
                for n_i in 0..12 {
                    let th = n_i as f32 * golden + flow_t * 0.6;
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(17.5 + (n_i % 3) as f32 * 0.9, 2.2 * th.sin(), 2.2 * th.cos()), Vec3::splat(0.11), Quat::IDENTITY, [0.95, 0.82, 0.40, 1.0], [5.0, 0.25, 0.55, 0.0]);
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::SynapticBoutonsVesicles,
                    world_pos: Vec3::new(16.2, 2.2, 0.0),
                    label: "Axonal Growth Cone",
                });
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::ActomyosinCortex,
                    world_pos: Vec3::new(-10.8, 4.4, 0.0),
                    label: "Searching Dendritic Tips",
                });
            }
            CellType::PlantParenchyma => {
                // Neighboring tissue cellulose frame bars (sessile anchorage) + descending phototaxis photons
                let frame_col = [0.46, 0.62, 0.34, 0.72];
                for y in [-9.2_f32, 9.2] {
                    for z in [-9.2_f32, 9.2] {
                        push_capsule_inst(&mut out.opaque_capsules, Vec3::new(-12.2, y, z), Vec3::new(12.2, y, z), 0.11, frame_col, [5.0, 0.35, 0.25, 0.0]);
                    }
                }
                for p_i in 0..10 {
                    let y = 11.5 - (((p_i as f32 * 1.8 + flow_t * 2.5) % 8.0) + 8.0) % 8.0;
                    let x = ((p_i as f32 * 2.1) - 9.5).clamp(-9.5, 9.5);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(x, y, 0.0), Vec3::splat(0.12), Quat::IDENTITY, [0.42, 0.78, 0.98, 1.0], [5.0, 0.22, 0.65, 0.0]);
                }
            }
            CellType::FungalBuddingYeast => {
                // Drifting aqueous Brownian suspension particles & subtle +X pheromone gradient cues
                for b_i in 0..24 {
                    let ang = b_i as f32 * golden + flow_t * 0.8;
                    let x = 9.5 * (b_i as f32 * 0.41 + flow_t * 0.7).sin();
                    let r = 8.4 + (b_i % 3) as f32 * 0.9;
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(x, r * ang.cos(), r * ang.sin()), Vec3::splat(0.10), Quat::IDENTITY, [0.76, 0.72, 0.56, 0.92], [5.0, 0.30, 0.40, 0.0]);
                }
            }
            CellType::ImmuneLeukocyte => {
                // Chemotactic billowing lamellipodium veil + curved probing filopodia + LFA-1 plaques + chemokine gradient + woven ECM
                let hx = m.half_axis_x_um;
                let ryz = m.radius_yz_um;
                let sub = m.immune_subtype;
                let [ar, ag, ab] = sub.accent_rgb();
                let imm_col = [ar as f32 / 255.0, ag as f32 / 255.0, ab as f32 / 255.0, 1.0];
                let imm_veil = [ar as f32 / 255.0, ag as f32 / 255.0, ab as f32 / 255.0, 0.36];
                let cue_rate = if matches!(sub, ImmuneCellSubtype::Neutrophil | ImmuneCellSubtype::CytotoxicTCell | ImmuneCellSubtype::NkCell) {
                    4.2
                } else {
                    2.0
                };
                if sub != ImmuneCellSubtype::DendriticCell {
                    for arc_i in 0..6usize {
                        let frac = (arc_i as f32 / 5.0) * 2.0 - 1.0;
                        let y_off = -ryz * (0.20 + 0.14 * (arc_i % 2) as f32);
                        let ruffle = (flow_t * 3.0 + arc_i as f32 * 0.95).sin() * 0.28;
                        let z_a = (frac - 0.38).clamp(-1.0, 1.0) * 2.15;
                        let z_b = (frac + 0.38).clamp(-1.0, 1.0) * 2.15;
                        let a_l = Vec3::new(hx * (0.94 - 0.08 * (z_a / 2.2).powi(2)), y_off, z_a);
                        let a_r = Vec3::new(hx * (0.94 - 0.08 * (z_b / 2.2).powi(2)), y_off, z_b);
                        let z_m = 0.5 * (z_a + z_b);
                        let a_ctrl = Vec3::new(hx + 1.15 + ruffle.abs(), y_off + 0.24 * ruffle, z_m * 1.12);
                        push_curved_branch(
                            &mut out.translucent_capsules,
                            a_l,
                            a_ctrl,
                            a_r,
                            0.22,
                            0.10,
                            4,
                            imm_veil,
                            [5.0, 0.44, 0.55, 0.0],
                        );
                    }
                    for f_i in 0..6usize {
                        let s = (f_i as f32 / 5.0) * 2.0 - 1.0;
                        let wave = (flow_t * 3.6 + f_i as f32 * 1.15).sin();
                        let lat_sign = if f_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                        let p0 = Vec3::new(hx * (0.95 - 0.06 * s * s), -ryz * 0.26, s * 2.0);
                        let p1 = p0 + Vec3::new(1.95 + 0.55 * wave.abs(), -0.14 + 0.22 * wave, s * 1.25);
                        let ctrl = p0.lerp(p1, 0.48) + Vec3::new(0.22, 0.20 * wave, 0.28 * lat_sign);
                        push_curved_branch(
                            &mut out.opaque_capsules,
                            p0,
                            ctrl,
                            p1,
                            0.042,
                            0.016,
                            4,
                            imm_col,
                            [5.0, 0.28, 0.45, 0.0],
                        );
                    }
                }
                push_focal_plaques(&mut out.opaque_spheres, &mut out.opaque_capsules, hx, ryz, 5, false);
                // Directional anterior +X chemotactic chemokine gradient plume (CCL19/CCL21 or CXCL8)
                let plume_x_start = hx + (if sub == ImmuneCellSubtype::DendriticCell { 3.55 } else { 1.45 });
                for c_i in 0..16 {
                    let phase = ((c_i as f32 * 0.0625 + flow_t * 0.14 * cue_rate) % 1.0 + 1.0) % 1.0;
                    let x = plume_x_start + (1.0 - phase) * 4.8;
                    let ang = c_i as f32 * golden + flow_t * 0.55;
                    let cone_r = 0.65 + (1.0 - phase) * 2.85;
                    let p = Vec3::new(x, cone_r * ang.cos(), cone_r * ang.sin());
                    push_sphere_inst(
                        &mut out.opaque_spheres,
                        p,
                        Vec3::splat(0.085 + 0.025 * (1.0 - phase)),
                        Quat::IDENTITY,
                        [0.34, 0.92, 0.72, 1.0],
                        [5.0, 0.25, 0.55, 0.0],
                    );
                }
                push_woven_ecm(&mut out.translucent_capsules, hx, ryz, cue_rate * 0.8);
            }
            CellType::Osteocyte => {
                // Oscillatory interstitial bone canalicular fluid-shear stream particles passing around lacuna
                let shear = 0.5 + 1.5 * world.params.turgor_pressure_mpa;
                for s_i in 0..16 {
                    let phase = (((s_i as f32 * 0.125 + flow_t * 0.38 * shear) % 1.0) + 1.0) % 1.0;
                    let ang = s_i as f32 * golden;
                    let dir = Vec3::new(ang.cos(), 0.45 * (s_i as f32).sin(), ang.sin()).normalize_or_zero();
                    let p = dir * (6.8 + phase * 5.8);
                    push_sphere_inst(&mut out.opaque_spheres, p, Vec3::splat(0.11), Quat::IDENTITY, [0.46, 0.92, 0.96, 1.0], [5.0, 0.22, 0.62, 0.0]);
                }
            }
            CellType::SkeletalMyocyte => {
                // Propagating sarcolemmal action-potential wave ring sweeping along +X across T-tubules
                let drive = 0.5 + 1.4 * world.params.turgor_pressure_mpa;
                let phase = (((flow_t * 0.55 * drive) % 1.0) + 1.0) % 1.0;
                let x_ap = -m.half_axis_x_um + phase * (2.0 * m.half_axis_x_um);
                push_ring_capsules(
                    &mut out.opaque_capsules,
                    Vec3::new(x_ap, 0.0, 0.0),
                    Vec3::X,
                    m.radius_yz_um * 1.04,
                    0.09,
                    24,
                    [0.98, 0.88, 0.26, 1.0],
                    [5.0, 0.18, 0.70, 0.0],
                );
            }
            CellType::IntestinalEnterocyte => {
                // Peristaltic luminal flow chevrons sweeping past brush border
                let hx = m.half_axis_x_um;
                let hy = crate::organelles::enterocyte_half_y(m);
                let flow_rate = 0.6 + 1.5 * world.params.turgor_pressure_mpa;
                for c_i in 0..12 {
                    let phase = (((c_i as f32 * 0.16 + flow_t * 0.42 * flow_rate) % 1.0) + 1.0) % 1.0;
                    let x = -hx - 1.5 + phase * (2.0 * hx + 3.0);
                    let y = hy + 3.85 + 0.35 * (c_i % 3) as f32;
                    let z = ((c_i % 4) as f32 - 1.5) * 2.0;
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(x - 0.35, y, z), Vec3::new(x + 0.35, y, z), 0.08, [0.98, 0.84, 0.38, 1.0], [5.0, 0.22, 0.58, 0.0]);
                }
            }
            CellType::AlveolarPneumocyte => {
                // Rhythmic inspiratory/expiratory air-space tidal rings expanding above surfactant film
                let vent = 0.6 + 1.2 * world.params.turgor_pressure_mpa;
                let pulse = (flow_t * 1.6 * vent).sin();
                for r_i in 0..3 {
                    let r = 3.2 + r_i as f32 * 2.1 + 0.65 * pulse;
                    push_ring_capsules(
                        &mut out.translucent_capsules,
                        Vec3::new(0.0, m.radius_yz_um + 1.8 + r_i as f32 * 0.55, 0.0),
                        Vec3::Y,
                        r,
                        0.055,
                        24,
                        [0.64, 0.92, 0.98, 0.42],
                        [5.0, 0.35, 0.52, 0.0],
                    );
                }
            }
            CellType::CnidarianCnidocyte => {
                // Drifting marine tentacle plankton/prey cues sweeping past the cnidocil trigger
                let hy = crate::organelles::cnidocyte_half_y(m);
                for p_i in 0..14 {
                    let phase = (((p_i as f32 * 0.14 + flow_t * 0.34) % 1.0) + 1.0) % 1.0;
                    let x = -7.0 + phase * 14.0;
                    let y = hy + 1.4 + (p_i % 4) as f32 * 1.35 + 0.35 * (flow_t * 1.8 + p_i as f32).sin();
                    let z = ((p_i % 3) as f32 - 1.0) * 2.1;
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(x, y, z), Vec3::splat(0.11), Quat::IDENTITY, [0.56, 0.94, 0.88, 1.0], [5.0, 0.24, 0.55, 0.0]);
                }
            }
            CellType::Erythrocyte => {
                // Hydrodynamic shear plasma flow rings & O2/CO2 Band 3 exchange indicators during capillary transit
                let flow_rate = 0.6 + 1.4 * world.params.turgor_pressure_mpa;
                for p_i in 0..16usize {
                    let phase = (((p_i as f32 / 16.0) + flow_t * 0.36 * flow_rate) % 1.0 + 1.0) % 1.0;
                    let x = -9.5 + phase * 19.0;
                    let a = p_i as f32 * golden;
                    let y = 2.6 * a.sin();
                    let z = 3.8 * a.cos();
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(x - 0.55, y, z), Vec3::new(x + 0.25, y, z), 0.048, [0.96, 0.42, 0.44, 0.85], [5.0, 0.24, 0.52, 0.0]);
                }
            }
            CellType::Spermatozoon => {
                // Hydrodynamic slipstream wake capsules trailing posteriorly along the beating +X principal-piece flagellum
                for p_i in 0..12usize {
                    let phase = (((p_i as f32 / 12.0) + flow_t * 0.42) % 1.0 + 1.0) % 1.0;
                    let x = 10.6 + phase * 13.5;
                    let side = if p_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                    let wave = 1.45 * (phase * 7.6 - flow_t * 6.2).sin();
                    let y = wave + side * (1.25 + 0.65 * phase);
                    let z = (((p_i % 3) as f32) - 1.0) * 0.95;
                    push_capsule_inst(
                        &mut out.translucent_capsules,
                        Vec3::new(x - 0.55, y, z),
                        Vec3::new(x + 0.55, y, z),
                        0.052,
                        [0.46, 0.88, 0.96, 0.58],
                        [5.0, 0.24, 0.60, 0.0],
                    );
                }
            }
            CellType::Dinoflagellate => {
                // Helical corkscrew wake streamlines trailing posteriorly (-Y) from the cingulum & sulcus flagellum
                let ryz = m.radius_yz_um;
                for p_i in 0..12usize {
                    let phase = (((p_i as f32 / 12.0) + flow_t * 0.38) % 1.0 + 1.0) % 1.0;
                    let ang = phase * std::f32::consts::TAU * 1.6 + p_i as f32 * golden;
                    let r = 1.65 + 1.85 * phase;
                    let y0 = -ryz - 0.8 - phase * 6.2;
                    let p0 = Vec3::new(r * ang.cos(), y0 + 0.42, r * ang.sin());
                    let p1 = Vec3::new(r * (ang + 0.22).cos(), y0 - 0.42, r * (ang + 0.22).sin());
                    push_capsule_inst(
                        &mut out.translucent_capsules,
                        p0,
                        p1,
                        0.055,
                        [0.42, 0.92, 0.98, 0.56],
                        [5.0, 0.22, 0.65, 0.0],
                    );
                }
            }
            CellType::Bacterium | CellType::Archaeon => {
                // Helical run-and-tumble propulsion slipstream trailing behind the -X flagellar/archaellar pole
                let hx = m.half_axis_x_um;
                for p_i in 0..10usize {
                    let phase = (((p_i as f32 / 10.0) + flow_t * 0.45) % 1.0 + 1.0) % 1.0;
                    let x = -hx - 1.4 - phase * 7.2;
                    let ang = phase * std::f32::consts::TAU * 1.8 + p_i as f32 * golden;
                    let r = 1.15 + 0.95 * phase;
                    let p0 = Vec3::new(x + 0.45, r * ang.sin(), r * ang.cos());
                    let p1 = Vec3::new(x - 0.45, r * (ang + 0.26).sin(), r * (ang + 0.26).cos());
                    push_capsule_inst(
                        &mut out.translucent_capsules,
                        p0,
                        p1,
                        0.048,
                        [0.46, 0.90, 0.94, 0.54],
                        [5.0, 0.24, 0.58, 0.0],
                    );
                }
            }
            CellType::Euglena => {
                // Helical anterior tractellar wake flowing posteriorly from +X toward -X + golden phototactic photons
                let hx = m.half_axis_x_um;
                for p_i in 0..12usize {
                    let phase = (((p_i as f32 / 12.0) + flow_t * 0.42) % 1.0 + 1.0) % 1.0;
                    let x = hx + 2.5 - phase * (2.0 * hx + 4.5);
                    let ang = phase * std::f32::consts::TAU * 2.0 + p_i as f32 * golden;
                    let r = 3.2 + 1.8 * phase;
                    let p0 = Vec3::new(x + 0.45, r * ang.sin(), r * ang.cos());
                    let p1 = Vec3::new(x - 0.45, r * (ang + 0.24).sin(), r * (ang + 0.24).cos());
                    push_capsule_inst(&mut out.translucent_capsules, p0, p1, 0.052, [0.44, 0.94, 0.72, 0.56], [5.0, 0.24, 0.60, 0.0]);
                }
                for l_i in 0..4usize {
                    let y = 7.5 - (((l_i as f32 * 0.25 + flow_t * 0.4) % 1.0 + 1.0) % 1.0) * 5.0;
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(hx * 0.62, y, 0.65), Vec3::splat(0.14), Quat::IDENTITY, [0.98, 0.90, 0.36, 1.0], [5.0, 0.16, 0.85, 0.0]);
                }
            }
            CellType::Cyanobacterium => {
                // Vertical photic-zone gas-vesicle buoyancy rise & subtle EPS mucilage gliding wake
                for p_i in 0..10usize {
                    let phase = (((p_i as f32 / 10.0) + flow_t * 0.25) % 1.0 + 1.0) % 1.0;
                    let a = p_i as f32 * golden;
                    let x = (a.cos()) * (m.half_axis_x_um * 0.85);
                    let y = -4.2 + phase * 8.4;
                    let z = m.radius_yz_um + 1.2 + 0.6 * a.sin();
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(x, y, z), Vec3::splat(0.16), Quat::IDENTITY, [0.64, 0.96, 0.94, 0.48], [5.0, 0.22, 0.72, 0.0]);
                }
            }
            CellType::MarineDiatom => {
                // Raphe EPS mucilage gliding trails along ±X + sinking-resist upwelling streaks
                let rx = m.half_axis_x_um;
                for p_i in 0..10usize {
                    let phase = (((p_i as f32 / 10.0) + flow_t * 0.28) % 1.0 + 1.0) % 1.0;
                    let x = -rx - 1.2 - phase * 6.5;
                    let z = ((p_i % 3) as f32 - 1.0) * 1.4;
                    push_capsule_inst(&mut out.translucent_capsules, Vec3::new(x + 0.5, -m.radius_yz_um - 0.35, z), Vec3::new(x - 0.5, -m.radius_yz_um - 0.35, z), 0.06, [0.58, 0.92, 0.96, 0.50], [5.0, 0.24, 0.65, 0.0]);
                }
            }
            CellType::Platelet => {
                // Arterial hemodynamic shear streamlines + von Willebrand factor (vWF) unfolding tethers
                let rx = m.half_axis_x_um + 2.5;
                for p_i in 0..12usize {
                    let phase = (((p_i as f32 / 12.0) + flow_t * 0.55) % 1.0 + 1.0) % 1.0;
                    let a = p_i as f32 * golden;
                    let x = -rx + phase * (2.0 * rx);
                    let y = 3.2 * a.sin();
                    let z = 3.6 * a.cos();
                    push_capsule_inst(&mut out.translucent_capsules, Vec3::new(x - 0.6, y, z), Vec3::new(x + 0.6, y, z), 0.048, [0.96, 0.54, 0.78, 0.58], [5.0, 0.24, 0.62, 0.0]);
                }
            }
            CellType::Cardiomyocyte => {
                // Propagating myocardial action potential depolarization ring sweeping -X -> +X synced to rhythm
                let rhythm = 2.2 + 5.6 * world.params.turgor_pressure_mpa.clamp(0.0, 1.0);
                let phase = (((world.sim_time_s as f32 * rhythm * 0.18) % 1.0) + 1.0) % 1.0;
                let ap_x = -m.half_axis_x_um + phase * (2.0 * m.half_axis_x_um);
                push_ring_capsules(&mut out.opaque_capsules, Vec3::new(ap_x, 0.0, 0.0), Vec3::X, m.radius_yz_um + 0.52, 0.14, 28, [0.42, 0.98, 0.76, 1.0], [5.0, 0.16, 0.85, 0.0]);
            }
            _ => {
                // Subtle oriented hydrodynamic flux streamlines outside expanded motile/signaling lineages
                let rx = (m.half_axis_x_um + 1.8).max(8.5);
                let ry = (m.radius_yz_um + 1.5).max(5.5);
                for p_i in 0..10usize {
                    let phase = (((p_i as f32 * 0.1 + flow_t * 0.35) % 1.0) + 1.0) % 1.0;
                    let a = p_i as f32 * golden;
                    let x = -rx + phase * (2.0 * rx);
                    let p0 = Vec3::new(x - 0.42, ry * a.sin(), ry * a.cos());
                    let p1 = Vec3::new(x + 0.42, ry * a.sin(), ry * a.cos());
                    push_capsule_inst(
                        &mut out.translucent_capsules,
                        p0,
                        p1,
                        0.05,
                        [0.46, 0.88, 0.96, 0.52],
                        [5.0, 0.24, 0.55, 0.0],
                    );
                }
            }
        }
    }

    // 18. Direct Tissue & Niche Environment View (Multi-cell & Glial/Vascular Neighborhood)
    if m.environment_mode {
        let t_env = world.sim_time_s as f32;
        match ct {
            CellType::MammalianNeuron => {
                // Star-shaped Protoplasmic Astrocytes (translucent somas + NPC nuclei + bifurcated endfeet),
                // Myelinating Oligodendrocyte (paranodal sheath cuffs), & Ramified Microglia sentinel
                let astro_col = [0.36, 0.84, 0.72, 1.0];
                let astro_soma_col = [0.36, 0.84, 0.72, 0.36];
                let oligo_col = [0.46, 0.72, 0.98, 1.0];
                let oligo_soma_col = [0.46, 0.72, 0.98, 0.38];
                let micro_col = [0.96, 0.66, 0.34, 1.0];
                let micro_soma_col = [0.96, 0.66, 0.34, 0.40];
                let mut glia_nuc_col = OrganelleKind::NucleusEnvelope.rgba_f32();
                glia_nuc_col[3] = 0.52;
                let nucleolus_col = OrganelleKind::Nucleolus.rgba_f32();

                for &(ac, endfoot_target) in &[
                    (Vec3::new(-4.5, 8.2, -2.5), Vec3::new(-3.2, 4.15, -0.55)),
                    (Vec3::new(-3.2, -8.5, 2.0), Vec3::new(-1.8, -4.10, 0.25)),
                ] {
                    push_sphere_inst(&mut out.translucent_spheres, ac, Vec3::splat(1.32), Quat::IDENTITY, astro_soma_col, [5.0, 0.40, 0.64, 5.0]);
                    push_sphere_inst(&mut out.translucent_spheres, ac, Vec3::splat(0.68), Quat::IDENTITY, glia_nuc_col, [5.0, 0.40, 0.56, 3.0]);
                    push_sphere_inst(&mut out.opaque_spheres, ac + Vec3::new(0.10, 0.08, 0.0), Vec3::splat(0.24), Quat::IDENTITY, nucleolus_col, [5.0, 0.36, 0.44, 7.0]);
                    for b_i in 0..7usize {
                        let ang = b_i as f32 * std::f32::consts::TAU / 7.0 + 0.3;
                        let dir_b = Vec3::new(ang.cos(), 0.72 * (ang * 1.3).sin(), 0.86 * ang.sin()).normalize_or(Vec3::X);
                        let start_b = ac + dir_b * 1.05;
                        let mid_b = ac + dir_b * 2.55 + Vec3::Y * 0.35;
                        let tip = ac + dir_b * 3.85 + Vec3::Y * 0.20;
                        push_curved_branch(&mut out.opaque_capsules, start_b, mid_b, tip, 0.14, 0.048, 4, astro_col, [5.0, 0.32, 0.46, 0.0]);
                        // Secondary protoplasmic bifurcation
                        let side_v = dir_b.cross(Vec3::Y).normalize_or(Vec3::Z);
                        let sub_tip = mid_b + (dir_b * 0.68 + side_v * (if b_i % 2 == 0 { 0.72 } else { -0.72 })) * 1.45;
                        push_capsule_inst(&mut out.opaque_capsules, mid_b, sub_tip, 0.042, astro_col, [5.0, 0.32, 0.46, 0.0]);
                    }
                    let stalk_dir = (endfoot_target - ac).normalize_or(-Vec3::Y);
                    let stalk_mid = ac.lerp(endfoot_target, 0.5) + Vec3::new(0.35, 0.0, -0.25);
                    push_curved_branch(&mut out.opaque_capsules, ac + stalk_dir * 1.05, stalk_mid, endfoot_target, 0.16, 0.10, 5, astro_col, [5.0, 0.30, 0.48, 0.0]);
                    let endfoot_rot = Quat::from_rotation_arc(Vec3::Y, -stalk_dir);
                    push_sphere_inst(&mut out.opaque_spheres, endfoot_target, Vec3::new(0.62, 0.22, 0.62), endfoot_rot, astro_col, [5.0, 0.30, 0.52, 0.0]);
                }
                // Myelinating Oligodendrocyte with NPC nucleus, curved processes, & paranodal myelin-wrapping collars
                let oligo_c = Vec3::new(8.2, 6.2, -2.8);
                push_sphere_inst(&mut out.translucent_spheres, oligo_c, Vec3::splat(1.28), Quat::IDENTITY, oligo_soma_col, [5.0, 0.40, 0.64, 5.0]);
                push_sphere_inst(&mut out.translucent_spheres, oligo_c, Vec3::splat(0.66), Quat::IDENTITY, glia_nuc_col, [5.0, 0.40, 0.56, 3.0]);
                push_sphere_inst(&mut out.opaque_spheres, oligo_c + Vec3::new(-0.08, 0.06, 0.0), Vec3::splat(0.24), Quat::IDENTITY, nucleolus_col, [5.0, 0.36, 0.44, 7.0]);
                for &(ax_x, curve_dx) in &[(5.5_f32, -0.95_f32), (10.6_f32, 0.85_f32)] {
                    let target = Vec3::new(ax_x, 1.38, 0.0);
                    let p_dir = (target - oligo_c).normalize_or(-Vec3::Y);
                    let ctrl = oligo_c.lerp(target, 0.48) + Vec3::new(curve_dx, 0.55, -0.35);
                    push_curved_branch(&mut out.opaque_capsules, oligo_c + p_dir * 1.05, ctrl, target, 0.14, 0.082, 6, oligo_col, [5.0, 0.30, 0.52, 0.0]);
                    // Paranodal myelin-wrapping collar cuff embracing the axon internode sheath
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(ax_x, 0.0, 0.0),
                        Vec3::X,
                        1.42,
                        0.085,
                        20,
                        [0.58, 0.82, 1.0, 1.0],
                        [5.0, 0.28, 0.58, 0.0],
                    );
                }
                // Ramified Microglia sentinel patrolling neuropil with translucent soma, elongated NPC nucleus, & Y-bifurcated filopodia
                let mg_c = Vec3::new(4.2, -7.8, -3.0);
                push_sphere_inst(&mut out.translucent_spheres, mg_c, Vec3::new(1.16, 0.78, 0.78), Quat::IDENTITY, micro_soma_col, [5.0, 0.38, 0.60, 5.0]);
                push_sphere_inst(&mut out.translucent_spheres, mg_c, Vec3::new(0.62, 0.42, 0.42), Quat::IDENTITY, glia_nuc_col, [5.0, 0.40, 0.54, 3.0]);
                for m_i in 0..6usize {
                    let a = m_i as f32 * std::f32::consts::TAU / 6.0;
                    let dir_m = Vec3::new(a.cos(), 0.58 * (a * 1.5).sin(), 0.82 * a.sin()).normalize_or(Vec3::X);
                    let start_m = mg_c + dir_m * 0.78;
                    let fork_p = mg_c + dir_m * 2.15;
                    push_curved_branch(&mut out.opaque_capsules, start_m, start_m.lerp(fork_p, 0.5) + Vec3::Y * 0.22, fork_p, 0.075, 0.048, 3, micro_col, [5.0, 0.32, 0.46, 0.0]);
                    let ortho = dir_m.cross(Vec3::Y).normalize_or(Vec3::Z);
                    for s_sign in [-1.0_f32, 1.0_f32] {
                        let twig = fork_p + (dir_m * 0.76 + ortho * (0.58 * s_sign) + Vec3::Y * 0.18 * s_sign) * 1.15;
                        push_capsule_inst(&mut out.opaque_capsules, fork_p, twig, 0.036, micro_col, [5.0, 0.30, 0.48, 0.0]);
                    }
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::SynapticBoutonsVesicles,
                    world_pos: Vec3::new(-4.5, 9.8, -2.5),
                    label: "Astrocytes & Oligodendrocytes",
                });
            }
            CellType::IntestinalEnterocyte => {
                // Flush side-by-side columnar neighbor enterocyte membranes rendered in MembraneMeshCache;
                // render NPC-pored neighbor nuclei, nucleoli, chromatin, anatomical mitochondria, terminal web,
                // paired ZO-1 tight-junction & E-cadherin adherens-junction belts, and continuous brush-border microvilli.
                let hx = m.half_axis_x_um;
                let hy = crate::organelles::enterocyte_half_y(m);
                let rz = m.radius_yz_um;
                let villus_col = [0.92, 0.68, 0.42, 0.90];
                let mut nb_nuc_col = OrganelleKind::NucleusEnvelope.rgba_f32();
                nb_nuc_col[3] = 0.44;
                let nucleolus_col = OrganelleKind::Nucleolus.rgba_f32();
                let chrom_col = OrganelleKind::ChromatinChromosomes.rgba_f32();
                let mito_col = OrganelleKind::Mitochondrion.rgba_f32();
                for side in [-1.0_f32, 1.0_f32] {
                    let cx = side * (hx * 2.0 + 0.45);
                    let nuc_c = Vec3::new(cx, -1.85, -0.35);
                    push_sphere_inst(&mut out.translucent_spheres, nuc_c, Vec3::splat(1.78), Quat::IDENTITY, nb_nuc_col, [5.0, 0.42, 0.56, 3.0]);
                    push_sphere_inst(&mut out.opaque_spheres, nuc_c + Vec3::new(0.18 * side, 0.12, 0.0), Vec3::splat(0.62), Quat::IDENTITY, nucleolus_col, [5.0, 0.38, 0.44, 7.0]);
                    for ch_i in 0..6usize {
                        let a0 = ch_i as f32 * std::f32::consts::TAU / 6.0;
                        let a1 = a0 + 0.95;
                        let p0 = nuc_c + Vec3::new(1.02 * a0.cos(), 0.52 * (a0 * 2.0).sin(), 1.02 * a0.sin());
                        let p1 = nuc_c + Vec3::new(1.06 * a1.cos(), -0.45 * (a1 * 2.0).cos(), 1.06 * a1.sin());
                        push_capsule_inst(&mut out.opaque_capsules, p0, p1, 0.062, chrom_col, [5.0, 0.34, 0.42, 6.0]);
                    }
                    // Anatomical sub-apical & basal mitochondria inside each flanking enterocyte
                    for &(dx, dy, dz, yaw, pitch) in &[
                        (-1.45_f32, 3.8_f32, 1.15_f32, 0.5_f32, 0.8_f32),
                        (1.50, 3.2, -1.05, 1.4, -0.7),
                        (-1.35, 1.4, -1.25, 2.2, 0.4),
                        (1.65, 1.1, 1.30, 0.9, 1.1),
                        (-1.55, -4.6, 0.95, 1.8, -0.5),
                        (1.40, -4.9, -1.00, 2.6, 0.6),
                    ] {
                        push_sphere_inst(
                            &mut out.opaque_mitos,
                            Vec3::new(cx + dx, dy, dz),
                            Vec3::new(0.68, 0.26, 0.26),
                            Quat::from_rotation_y(yaw) * Quat::from_rotation_z(pitch),
                            mito_col,
                            [5.0, 0.30, 0.86, 1.0],
                        );
                    }
                    // Apical actin terminal web bars anchoring neighbor microvillar rootlets
                    for z_bar in [-1.55_f32, 0.0, 1.55] {
                        push_capsule_inst(
                            &mut out.opaque_capsules,
                            Vec3::new(cx - (hx - 1.35), hy - 0.36, z_bar),
                            Vec3::new(cx + (hx - 1.35), hy - 0.36, z_bar),
                            0.085,
                            [0.94, 0.88, 0.52, 1.0],
                            [5.0, 0.28, 0.50, 0.0],
                        );
                    }
                    // Paired ZO-1 Tight Junction (apical cyan) & E-cadherin Adherens Junction (sub-apical sky-blue) seams
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        Vec3::new(side * (hx + 0.22), hy - 0.88, -rz * 0.68),
                        Vec3::new(side * (hx + 0.22), hy - 0.88, rz * 0.68),
                        0.15,
                        [0.36, 0.92, 0.82, 1.0],
                        [2.25, 0.24, 0.52, 0.0],
                    );
                    push_capsule_inst(
                        &mut out.opaque_capsules,
                        Vec3::new(side * (hx + 0.22), hy - 1.52, -rz * 0.66),
                        Vec3::new(side * (hx + 0.22), hy - 1.52, rz * 0.66),
                        0.13,
                        [0.44, 0.72, 0.96, 1.0],
                        [2.25, 0.26, 0.50, 0.0],
                    );
                    for ix in 0..5usize {
                        for iz in 0..4usize {
                            let vx = cx + ((ix as f32 / 4.0) * 2.0 - 1.0) * (hx - 1.55);
                            let vz = ((iz as f32 / 3.0) * 2.0 - 1.0) * (rz - 1.55);
                            let sway = 0.26 * (t_env * 3.4 - vx * 0.6).sin();
                            push_capsule_inst(
                                &mut out.opaque_capsules,
                                Vec3::new(vx, hy - 0.12, vz),
                                Vec3::new(vx + sway, hy + 2.85, vz),
                                0.22,
                                villus_col,
                                [5.0, 0.30, 0.45, 0.0],
                            );
                        }
                    }
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: Vec3::new(hx * 2.0 + 0.45, hy + 3.4, 0.0),
                    label: "Neighboring Enterocyte Sheet",
                });
            }
            CellType::AlveolarPneumocyte => {
                // 3-cell alveolar epithelial cluster (cleanly spaced Type I squamous gas-exchange neighbor +
                // flanking Type II cuboidal surfactant neighbor with NPC nuclei, lamellar bodies, mitochondria & TJ collars)
                let hx = m.half_axis_x_um;
                let ryz = m.radius_yz_um;
                let left_x = -(hx + 5.05);
                let right_x = hx + 5.10;
                let mut nb_nuc_col = OrganelleKind::NucleusEnvelope.rgba_f32();
                nb_nuc_col[3] = 0.44;
                let nucleolus_col = OrganelleKind::Nucleolus.rgba_f32();
                let chrom_col = OrganelleKind::ChromatinChromosomes.rgba_f32();
                let mito_col = OrganelleKind::Mitochondrion.rgba_f32();
                for &(nc, nr, is_type2) in &[
                    (Vec3::new(left_x, -1.05, -0.35), Vec3::new(4.35, 2.35, 3.45), false),
                    (Vec3::new(right_x, -0.25, 0.30), Vec3::new(4.40, 3.55, 3.80), true),
                ] {
                    push_sphere_inst(&mut out.translucent_spheres, nc, nr, Quat::IDENTITY, [0.70, 0.88, 0.96, 0.30], [5.0, 0.42, 0.66, 5.0]);
                    let nuc_scale = if is_type2 {
                        Vec3::splat(1.48)
                    } else {
                        Vec3::new(1.55, 1.05, 1.32)
                    };
                    let nuc_c = nc + Vec3::new(0.0, -0.25, -0.20);
                    push_sphere_inst(&mut out.translucent_spheres, nuc_c, nuc_scale, Quat::IDENTITY, nb_nuc_col, [5.0, 0.42, 0.56, 3.0]);
                    push_sphere_inst(&mut out.opaque_spheres, nuc_c + Vec3::new(0.15, 0.08, 0.0), Vec3::splat(0.48), Quat::IDENTITY, nucleolus_col, [5.0, 0.38, 0.44, 7.0]);
                    for ch_i in 0..5usize {
                        let a0 = ch_i as f32 * std::f32::consts::TAU / 5.0;
                        let a1 = a0 + 1.05;
                        let p0 = nuc_c + Vec3::new(0.76 * a0.cos(), 0.38 * (a0 * 2.0).sin(), 0.76 * a0.sin());
                        let p1 = nuc_c + Vec3::new(0.80 * a1.cos(), -0.34 * (a1 * 2.0).cos(), 0.80 * a1.sin());
                        push_capsule_inst(&mut out.opaque_capsules, p0, p1, 0.055, chrom_col, [5.0, 0.34, 0.42, 6.0]);
                    }
                    // Claudin/ZO-1 epithelial tight-junction collar bridging neighbor to central hero pneumocyte
                    let tj_x = if is_type2 { hx + 0.35 } else { -(hx + 0.35) };
                    push_ring_capsules(
                        &mut out.opaque_capsules,
                        Vec3::new(tj_x, -0.75, 0.0),
                        Vec3::X,
                        1.15,
                        0.082,
                        18,
                        [0.42, 0.92, 0.86, 1.0],
                        [5.0, 0.24, 0.56, 0.0],
                    );
                    if is_type2 {
                        // Concentric DPPC surfactant lamellar bodies (pattern_id = 13) inside flanking Type II pneumocyte
                        for &(lx, ly, lz) in &[
                            (-1.85_f32, 1.45_f32, 0.95_f32),
                            (1.75, 1.55, 1.10),
                            (0.25, 2.05, -1.15),
                            (-1.95, -0.35, -1.25),
                            (1.85, -0.65, 1.25),
                        ] {
                            push_sphere_inst(
                                &mut out.opaque_spheres,
                                nc + Vec3::new(lx, ly, lz),
                                Vec3::splat(0.50),
                                Quat::IDENTITY,
                                [0.96, 0.94, 0.86, 1.0],
                                [5.0, 0.28, 0.60, 13.0],
                            );
                        }
                        for &(dx, dy, dz, yaw) in &[
                            (-2.1_f32, -1.45_f32, 0.95_f32, 0.5_f32),
                            (2.0, -1.50, -0.90, 1.8),
                            (-1.6, 1.25, -1.40, 2.4),
                            (1.7, 0.85, -1.35, 0.9),
                        ] {
                            push_sphere_inst(
                                &mut out.opaque_mitos,
                                nc + Vec3::new(dx, dy, dz),
                                Vec3::new(0.62, 0.24, 0.24),
                                Quat::from_rotation_y(yaw),
                                mito_col,
                                [5.0, 0.30, 0.86, 1.0],
                            );
                        }
                        for m_i in 0..8usize {
                            let a = m_i as f32 * std::f32::consts::TAU / 8.0;
                            let dx = 1.9 * a.cos();
                            let dz = 1.8 * a.sin();
                            let y_surf = nc.y + nr.y * (1.0 - (dx / nr.x).powi(2) - (dz / nr.z).powi(2)).max(0.1).sqrt();
                            let p0 = Vec3::new(nc.x + dx, y_surf - 0.10, nc.z + dz);
                            push_capsule_inst(&mut out.opaque_capsules, p0, p0 + Vec3::Y * 0.88, 0.11, [0.90, 0.78, 0.56, 1.0], [2.25, 0.30, 0.42, 0.0]);
                        }
                    } else {
                        // Sparse mitochondria inside thin gas-exchange Type I squamous pneumocyte
                        for &(dx, dy, dz, yaw) in &[
                            (-2.25_f32, -0.15_f32, 0.95_f32, 0.4_f32),
                            (2.15, 0.20, -0.85, 1.5),
                            (0.20, -0.85, 1.55, 2.3),
                        ] {
                            push_sphere_inst(
                                &mut out.opaque_mitos,
                                nc + Vec3::new(dx, dy, dz),
                                Vec3::new(0.58, 0.22, 0.22),
                                Quat::from_rotation_y(yaw),
                                mito_col,
                                [5.0, 0.30, 0.84, 1.0],
                            );
                        }
                    }
                }
                let cap_y = -ryz - 2.35;
                for x_collar in [-14.4_f32, 14.4_f32] {
                    push_ring_capsules(
                        &mut out.translucent_capsules,
                        Vec3::new(x_collar, cap_y, 0.0),
                        Vec3::X,
                        1.62,
                        0.075,
                        22,
                        [0.86, 0.42, 0.48, 0.42],
                        [5.0, 0.42, 0.55, 0.0],
                    );
                }
                for r_i in 0..6usize {
                    let phase = (((r_i as f32 / 6.0) + t_env * 0.08) % 1.0 + 1.0) % 1.0;
                    let rx = -14.6 + phase * 29.2;
                    if rx.abs() > hx + 1.4 {
                        let axis = Vec3::new(0.9, 0.25, 0.15).normalize();
                        let rot = Quat::from_rotation_arc(Vec3::Y, axis);
                        let rc = Vec3::new(rx, cap_y, 0.15);
                        push_torus_inst(&mut out.opaque_tori, rc, axis, 0.74, 1.08, [0.88, 0.16, 0.20, 1.0], [5.0, 0.34, 0.46, 0.0]);
                        push_sphere_inst(&mut out.opaque_spheres, rc, Vec3::new(0.62, 0.16, 0.62), rot, [0.62, 0.11, 0.15, 1.0], [5.0, 0.38, 0.34, 0.0]);
                    }
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: Vec3::new(right_x, 4.2, 0.0),
                    label: "3-Cell Alveolar Cluster",
                });
            }
            CellType::Osteocyte => {
                // Concentric mineralized bone osteon lamellae arcs + neighbor osteocyte lacunae linked via dendritic Cx43 bridges
                for ring_r in [15.5_f32, 18.0] {
                    push_ring_capsules(&mut out.translucent_capsules, Vec3::new(0.0, 0.0, -3.5), Vec3::Z, ring_r, 0.12, 32, [0.92, 0.86, 0.70, 0.34], [5.0, 0.40, 0.48, 0.0]);
                }
                for &nc in &[Vec3::new(-14.5, 2.2, -1.8), Vec3::new(14.5, -1.8, -1.5)] {
                    push_sphere_inst(&mut out.translucent_spheres, nc, Vec3::new(3.8, 3.2, 3.2), Quat::IDENTITY, [0.92, 0.86, 0.72, 0.38], [1.5, 0.38, 0.56, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, nc, Vec3::new(2.2, 1.8, 1.8), Quat::IDENTITY, [0.22, 0.76, 0.86, 0.90], [5.0, 0.34, 0.48, 0.0]);
                    let bridge_dir = -nc.normalize_or_zero();
                    push_capsule_inst(&mut out.opaque_capsules, nc + bridge_dir * 2.2, bridge_dir * 6.5, 0.12, [0.20, 0.86, 0.88, 1.0], [5.0, 0.26, 0.52, 0.0]);
                    for d_i in 0..4usize {
                        let da = d_i as f32 * 1.4 - 2.1;
                        let out_d = (bridge_dir + Vec3::new(0.0, da.sin(), da.cos()) * 0.55).normalize();
                        push_capsule_inst(&mut out.opaque_capsules, nc + out_d * 2.1, nc + out_d * 4.5, 0.075, [0.20, 0.86, 0.88, 1.0], [5.0, 0.26, 0.52, 0.0]);
                    }
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::ActomyosinCortex,
                    world_pos: Vec3::new(14.5, 2.2, -1.5),
                    label: "Neighbor Osteon Lacunae & Lamellae",
                });
            }
            CellType::Erythrocyte => {
                // Smooth capillary endothelial tight-junction collars + plump solid biconcave companion RBCs in laminar rouleaux flow
                for ring_x in [-12.5_f32, -6.5, 6.5, 12.5] {
                    push_ring_capsules(&mut out.translucent_capsules, Vec3::new(ring_x, 0.0, 0.0), Vec3::X, 5.1, 0.095, 40, [0.86, 0.44, 0.50, 0.42], [5.0, 0.40, 0.58, 0.0]);
                }
                for (i, offset_x) in [-10.2_f32, 8.6, 12.2].iter().enumerate() {
                    let axis = Vec3::new(0.86, 0.32 * (i as f32).sin(), 0.24).normalize_or_zero();
                    let rot = Quat::from_rotation_arc(Vec3::Y, axis);
                    let rc = Vec3::new(*offset_x, 0.35 * (i as f32).cos(), 0.2);
                    push_torus_inst(&mut out.opaque_tori, rc, axis, 0.88, 1.15, [0.84, 0.14, 0.20, 1.0], [5.0, 0.32, 0.50, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, rc, Vec3::new(0.76, 0.22, 0.76), rot, [0.62, 0.10, 0.14, 1.0], [5.0, 0.38, 0.34, 0.0]);
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: Vec3::new(8.2, 3.6, 0.0),
                    label: "Capillary Lumen & Companion RBCs",
                });
            }
            CellType::SkeletalMyocyte => {
                // Parallel flanking fascicle myofibers with Z-discs, neuromuscular ACh motor-axon terminal bouton at +Y, & endomysial capillary with RBCs
                for side_y in [-9.6_f32, 9.6] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(0.0, side_y, -2.5), Vec3::new(13.5, 2.6, 2.6), Quat::IDENTITY, [0.84, 0.32, 0.36, 0.30], [5.0, 0.42, 0.55, 0.0]);
                    for zx in [-8.0_f32, -4.0, 0.0, 4.0, 8.0] {
                        push_ring_capsules(&mut out.opaque_capsules, Vec3::new(zx, side_y, -2.5), Vec3::X, 2.25, 0.075, 16, [0.98, 0.80, 0.32, 0.75], [5.0, 0.28, 0.52, 0.0]);
                    }
                }
                // Neuromuscular Junction (NMJ) motor endplate axon descending onto central sarcolemma
                push_curved_branch(&mut out.opaque_capsules, Vec3::new(-4.5, 11.2, 1.4), Vec3::new(-1.8, 8.4, 1.1), Vec3::new(0.0, 5.85, 0.8), 0.34, 0.22, 5, [0.46, 0.88, 0.76, 1.0], [5.0, 0.26, 0.56, 0.0]);
                push_sphere_inst(&mut out.opaque_spheres, Vec3::new(0.0, 5.85, 0.8), Vec3::new(1.15, 0.45, 0.85), Quat::IDENTITY, [0.58, 0.94, 0.82, 1.0], [5.0, 0.24, 0.62, 0.0]);
                // Endomysial capillary carrying oxygenated RBCs beneath the myofiber
                let cap_y = -6.8_f32;
                for cx in [-10.0_f32, -3.5, 3.5, 10.0] {
                    push_ring_capsules(&mut out.translucent_capsules, Vec3::new(cx, cap_y, 2.4), Vec3::X, 1.35, 0.07, 18, [0.88, 0.42, 0.48, 0.42], [5.0, 0.40, 0.56, 0.0]);
                }
                for rx in [-7.2_f32, 0.0, 7.2] {
                    let axis = Vec3::new(0.92, 0.25, 0.15).normalize();
                    push_torus_inst(&mut out.opaque_tori, Vec3::new(rx, cap_y, 2.4), axis, 0.68, 0.24, [0.88, 0.16, 0.20, 1.0], [5.0, 0.32, 0.50, 0.0]);
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: Vec3::new(0.0, 7.2, 0.8),
                    label: "NMJ Motor Endplate & Endomysial Capillary",
                });
            }
            CellType::CnidarianCnidocyte => {
                // Flanking ectodermal tentacle battery cells + basal collagenous mesoglea cushion + drifting crustacean/plankton prey cue
                for sx in [-7.8_f32, 7.8] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, -0.4, -0.5), Vec3::new(3.1, 5.8, 3.2), Quat::IDENTITY, [0.46, 0.74, 0.82, 0.28], [5.0, 0.42, 0.60, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(sx, -2.4, -0.5), Vec3::splat(1.25), Quat::IDENTITY, [0.44, 0.46, 0.72, 0.88], [5.0, 0.46, 0.32, 0.0]);
                    for c_i in 0..4usize {
                        let bx = sx - 1.2 + c_i as f32 * 0.8;
                        push_capsule_inst(&mut out.opaque_capsules, Vec3::new(bx, 5.1, -0.5), Vec3::new(bx + 0.3 * (t_env * 2.8 + c_i as f32).sin(), 6.8, -0.5), 0.065, [0.56, 0.92, 0.94, 1.0], [5.0, 0.26, 0.56, 0.0]);
                    }
                }
                // Drifting tentacle plankton prey above cnidocil
                let px = 3.2 * (t_env * 0.8).sin();
                push_sphere_inst(&mut out.opaque_spheres, Vec3::new(px, 11.8, 0.6), Vec3::new(0.95, 0.55, 0.55), Quat::IDENTITY, [0.98, 0.72, 0.38, 1.0], [5.0, 0.30, 0.56, 0.0]);
                for leg in -1..=1 {
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(px + leg as f32 * 0.35, 11.4, 0.6), Vec3::new(px + leg as f32 * 0.65, 10.4, 0.8), 0.045, [0.98, 0.82, 0.46, 1.0], [5.0, 0.28, 0.52, 0.0]);
                }
            }
            CellType::Photoreceptor => {
                // Dark melanin-granule Retinal Pigment Epithelium (RPE) engulfing shed rhodopsin disc + basal Bipolar & Horizontal dendrites
                let rpe_c = Vec3::new(0.0, 12.6, 0.0);
                push_sphere_inst(&mut out.translucent_spheres, rpe_c, Vec3::new(6.4, 2.1, 5.6), Quat::IDENTITY, [0.46, 0.34, 0.56, 0.42], [5.0, 0.42, 0.56, 0.0]);
                push_sphere_inst(&mut out.opaque_spheres, rpe_c + Vec3::new(-1.8, 0.4, -0.6), Vec3::splat(0.95), Quat::IDENTITY, [0.48, 0.46, 0.76, 1.0], [5.0, 0.38, 0.42, 0.0]);
                for m_i in 0..8usize {
                    let a = m_i as f32 * golden;
                    let mx = 3.6 * a.cos();
                    let mz = 3.0 * a.sin();
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(mx, 10.9, mz), Vec3::new(mx * 0.82, 9.2, mz * 0.82), 0.14, [0.56, 0.42, 0.64, 1.0], [5.0, 0.30, 0.48, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(mx * 0.75, 12.1 + 0.4 * a.sin(), mz * 0.75), Vec3::splat(0.22), Quat::IDENTITY, [0.22, 0.14, 0.20, 1.0], [5.0, 0.36, 0.32, 0.0]);
                }
                let bip_c = Vec3::new(0.0, -13.4, 0.0);
                push_sphere_inst(&mut out.translucent_spheres, bip_c, Vec3::new(3.6, 2.4, 3.4), Quat::IDENTITY, [0.36, 0.74, 0.94, 0.34], [5.0, 0.42, 0.56, 0.0]);
                for dx in [-1.1_f32, 0.0, 1.1] {
                    push_curved_branch(&mut out.opaque_capsules, bip_c + Vec3::new(dx * 0.5, 2.0, 0.0), Vec3::new(dx, -10.8, 0.0), Vec3::new(dx * 0.85, -9.6, 0.0), 0.14, 0.075, 4, [0.44, 0.86, 0.98, 1.0], [5.0, 0.26, 0.58, 0.0]);
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::LipidDropletErgosterol,
                    world_pos: Vec3::new(0.0, 13.6, 0.0),
                    label: "RPE Melanin Microvilli & Shed Disc",
                });
            }
            CellType::Cardiomyocyte => {
                // Coupled neighboring Cardiomyocytes joined at golden Cx43 intercalated discs + parallel coronary capillary w/ RBCs
                for sx in [-22.5_f32, 22.5] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, 0.0, 0.0), Vec3::new(9.8, 5.2, 5.0), Quat::IDENTITY, [0.88, 0.42, 0.44, 0.28], [5.0, 0.42, 0.58, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(sx - sx.signum() * 2.4, 0.2, 0.0), Vec3::splat(1.45), Quat::IDENTITY, [0.46, 0.46, 0.74, 0.90], [5.0, 0.38, 0.42, 0.0]);
                    let bridge_x0 = sx.signum() * m.half_axis_x_um;
                    let bridge_x1 = sx - sx.signum() * 9.5;
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(bridge_x0, 0.0, 0.0), Vec3::new(bridge_x1, 0.0, 0.0), 0.42, [0.98, 0.82, 0.34, 1.0], [5.0, 0.22, 0.68, 0.0]);
                }
                for cx in [-11.0_f32, -4.0, 4.0, 11.0] {
                    push_ring_capsules(&mut out.translucent_capsules, Vec3::new(cx, -7.8, 0.0), Vec3::X, 1.35, 0.07, 18, [0.88, 0.42, 0.48, 0.42], [5.0, 0.40, 0.56, 0.0]);
                }
                for rx in [-7.5_f32, 0.0, 7.5] {
                    push_torus_inst(&mut out.opaque_tori, Vec3::new(rx, -7.8, 0.0), Vec3::new(0.92, 0.22, 0.14).normalize(), 0.68, 0.24, [0.88, 0.16, 0.20, 1.0], [5.0, 0.32, 0.50, 0.0]);
                }
            }
            CellType::Spermatozoon => {
                // Fibrous ZP1-ZP3 Zona Pellucida target wall (pattern_id = 16) + outer Corona Radiata granulosa cells ahead of acrosome (-X)
                for a_i in -4..=4 {
                    let ang = a_i as f32 * 0.16;
                    let p = Vec3::new(-10.5 - (1.0 - ang.cos()) * 6.0, 12.0 * ang.sin(), 0.0);
                    push_sphere_inst(&mut out.translucent_spheres, p, Vec3::new(2.2, 3.2, 6.2), Quat::IDENTITY, [0.96, 0.86, 0.68, 0.30], [5.0, 0.40, 0.62, 16.0]);
                }
                for c_i in 0..8usize {
                    let y = -9.0 + c_i as f32 * 2.55;
                    let cp = Vec3::new(-14.2 - 0.15 * y * y * 0.15, y, if c_i % 2 == 0 { 2.4 } else { -2.4 });
                    push_sphere_inst(&mut out.translucent_spheres, cp, Vec3::splat(1.75), Quat::IDENTITY, [0.46, 0.82, 0.76, 0.34], [5.0, 0.40, 0.58, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, cp, Vec3::splat(0.65), Quat::IDENTITY, [0.44, 0.46, 0.74, 0.90], [5.0, 0.44, 0.32, 0.0]);
                }
            }
            CellType::InnerEarHairCell => {
                // Shearing striated Tectorial Membrane overhead + flanking Deiters supporting cups + spiral ganglion afferent boutons
                push_sphere_inst(&mut out.translucent_spheres, Vec3::new(0.0, 16.5, 0.0), Vec3::new(11.0, 1.4, 5.5), Quat::IDENTITY, [0.76, 0.92, 0.98, 0.32], [5.0, 0.38, 0.62, 0.0]);
                for sx in [-9.6_f32, 9.6] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, -2.5, 0.0), Vec3::new(2.8, 6.4, 3.2), Quat::IDENTITY, [0.46, 0.76, 0.84, 0.28], [5.0, 0.42, 0.56, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(sx, -4.5, 0.0), Vec3::splat(1.15), Quat::IDENTITY, [0.44, 0.48, 0.76, 0.90], [5.0, 0.38, 0.44, 0.0]);
                }
                for bx in [-1.55_f32, 1.55] {
                    push_curved_branch(&mut out.opaque_capsules, Vec3::new(bx, -m.radius_yz_um - 0.1, 0.2), Vec3::new(bx * 1.4, -m.radius_yz_um - 2.2, 0.4), Vec3::new(bx * 2.2, -m.radius_yz_um - 4.5, 0.0), 0.24, 0.14, 4, [0.42, 0.88, 0.96, 1.0], [5.0, 0.26, 0.58, 0.0]);
                }
            }
            CellType::PlantGuardCell => {
                // Paired opposing kidney Guard Cell (membrane + organelles) + turgor-gated CO2/H2O stomatal gas exchange stream!
                let pore_gap = 1.2 + 2.6 * world.params.turgor_pressure_mpa;
                let opp_rx = 6.2_f32;
                let opp_ry = m.radius_yz_um * 0.98;
                let opp_rz = 6.8_f32;
                let opp_x = m.half_axis_x_um + pore_gap + opp_rx;
                let opp_shift_at = |y: f32| -crate::organelles::guard_cell_x_shift(y, m);
                let clamp_opp = |dx: f32, dy: f32, dz: f32, margin: f32| -> Vec3 {
                    let rx_in = (opp_rx - margin).max(1.2);
                    let ry_in = (opp_ry - margin).max(2.0);
                    let rz_in = (opp_rz - margin).max(1.4);
                    let mut lx = if dx < 0.0 { dx / 1.18 } else { dx };
                    let mut y = dy;
                    let mut z = dz;
                    let lx_eff = if lx < 0.0 { lx * 1.18 } else { lx };
                    let q2 = (lx_eff / rx_in).powi(2) + (y / ry_in).powi(2) + (z / rz_in).powi(2);
                    if q2 > 0.94 {
                        let s = (0.94 / q2).sqrt();
                        lx *= s;
                        y *= s;
                        z *= s;
                    }
                    Vec3::new(opp_x + opp_shift_at(y) + lx, y, z)
                };
                let opp_nuc = clamp_opp(0.75, 2.85, -0.15, 2.15);
                let mut opp_nuc_col = OrganelleKind::NucleusEnvelope.rgba_f32();
                opp_nuc_col[3] = 0.42;
                push_sphere_inst(&mut out.translucent_spheres, opp_nuc, Vec3::splat(1.80), Quat::IDENTITY, opp_nuc_col, [5.0, 0.42, 0.54, 3.0]);
                push_sphere_inst(&mut out.opaque_spheres, opp_nuc + Vec3::new(0.16, 0.10, -0.08), Vec3::splat(0.50), Quat::IDENTITY, OrganelleKind::Nucleolus.rgba_f32(), [5.0, 0.38, 0.44, 7.0]);
                let chrom_col = OrganelleKind::ChromatinChromosomes.rgba_f32();
                for ch_i in 0..6usize {
                    let a0 = ch_i as f32 * std::f32::consts::TAU / 6.0 + 0.25;
                    let a1 = a0 + 0.65;
                    let a2 = a0 + 1.30;
                    let y_s = if ch_i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                    let p0 = opp_nuc + Vec3::new(1.02 * a0.cos(), 0.52 * y_s, 1.02 * a0.sin());
                    let ctrl = opp_nuc + Vec3::new(1.22 * a1.cos(), -0.36 * y_s, 1.22 * a1.sin());
                    let p2 = opp_nuc + Vec3::new(0.98 * a2.cos(), 0.30 * y_s, 0.98 * a2.sin());
                    push_curved_branch(&mut out.opaque_capsules, p0, ctrl, p2, 0.058, 0.048, 3, chrom_col, [5.0, 0.34, 0.42, 6.0]);
                }
                let opp_vac_s = (0.72 + 0.34 * m.protoplast_turgor_scale).clamp(0.70, 1.12);
                let opp_vac_c = clamp_opp(-0.35, -2.35, -0.10, 2.55 * opp_vac_s);
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    opp_vac_c,
                    Vec3::new(2.25 * opp_vac_s, 3.20 * opp_vac_s, 2.15 * opp_vac_s),
                    Quat::IDENTITY,
                    [0.46, 0.78, 0.86, 0.28],
                    [5.0, 0.42, 0.58, 5.0],
                );
                let chloro_col = OrganelleKind::Chloroplast.rgba_f32();
                for &(dx, dy, dz, yaw) in &[
                    (-2.15_f32, 4.4_f32, 1.65_f32, 0.4_f32),
                    (2.35, 0.9, 2.05, 1.2),
                    (-1.95, -4.3, 1.75, 2.1),
                    (1.95, -4.8, -1.65, 0.8),
                    (-1.85, 1.4, -2.15, 2.7),
                    (0.45, 5.5, -1.45, 1.7),
                ] {
                    push_sphere_inst(
                        &mut out.opaque_chloros,
                        clamp_opp(dx, dy, dz, 1.32),
                        Vec3::new(1.12, 0.70, 1.12),
                        Quat::from_rotation_y(yaw) * Quat::from_rotation_x(0.35),
                        chloro_col,
                        [5.0, 0.32, 0.25, 2.0],
                    );
                }
                let mito_col = OrganelleKind::Mitochondrion.rgba_f32();
                for &(dx, dy, dz, yaw, pitch) in &[
                    (-1.25_f32, 5.8_f32, 1.25_f32, 0.6_f32, 0.4_f32),
                    (2.35, 3.6, 1.50, 1.4, -0.3),
                    (-2.25, -1.1, 1.85, 2.2, 0.5),
                    (2.05, -2.3, 2.05, 0.3, -0.4),
                    (-1.25, -5.8, -1.05, 1.9, 0.3),
                    (1.40, 4.9, -1.90, 2.8, -0.2),
                ] {
                    push_sphere_inst(
                        &mut out.opaque_mitos,
                        clamp_opp(dx, dy, dz, 0.92),
                        Vec3::new(0.68, 0.26, 0.26),
                        Quat::from_rotation_y(yaw) * Quat::from_rotation_z(pitch),
                        mito_col,
                        [5.0, 0.30, 0.86, 1.0],
                    );
                }
                for y_i in -3..=3 {
                    let y = y_i as f32 * 2.15;
                    let profile_s = (1.0 - (y / opp_ry).powi(2)).max(0.18).sqrt();
                    let opp_shift = -crate::organelles::guard_cell_x_shift(y, m);
                    let rx_r = opp_rx * profile_s * 0.985;
                    let rz_r = opp_rz * profile_s * 0.985;
                    let segs = 36usize;
                    let mut prev = Vec3::new(opp_x + opp_shift + rx_r, y, 0.0);
                    for s_i in 1..=segs {
                        let a = (s_i as f32 / segs as f32) * std::f32::consts::TAU;
                        let lx_raw = rx_r * a.cos();
                        let lx = if lx_raw < 0.0 { lx_raw / 1.18 } else { lx_raw };
                        let next = Vec3::new(opp_x + opp_shift + lx, y, rz_r * a.sin());
                        push_capsule_inst(&mut out.opaque_capsules, prev, next, 0.070, [0.46, 0.74, 0.34, 0.92], [5.0, 0.36, 0.44, 0.0]);
                        prev = next;
                    }
                }
                let lip_segs = 18usize;
                let eval_opp_lip = |y: f32| -> Vec3 {
                    let profile_s = (1.0 - (y / opp_ry).powi(2)).max(0.12).sqrt();
                    let opp_shift = -crate::organelles::guard_cell_x_shift(y, m);
                    Vec3::new(opp_x + opp_shift - (opp_rx * profile_s * 0.99) / 1.18, y, 0.0)
                };
                let mut prev_lip = eval_opp_lip(-0.88 * opp_ry);
                for l_i in 1..=lip_segs {
                    let u = l_i as f32 / lip_segs as f32;
                    let next_lip = eval_opp_lip((-0.88 + 1.76 * u) * opp_ry);
                    push_capsule_inst(&mut out.opaque_capsules, prev_lip, next_lip, 0.19, [0.58, 0.86, 0.42, 1.0], [5.0, 0.30, 0.52, 0.0]);
                    prev_lip = next_lip;
                }
                // Animated CO2 & H2O transpiration stream diffusing through open stomatal pore
                let pore_cx = m.half_axis_x_um + 0.5 * pore_gap;
                if pore_gap > 1.6 {
                    for g_i in 0..10usize {
                        let phase = (((g_i as f32 / 10.0) + t_env * 0.35) % 1.0 + 1.0) % 1.0;
                        let z = -3.8 + phase * 7.6;
                        let col = if g_i % 2 == 0 { [0.44, 0.88, 0.98, 1.0] } else { [0.76, 0.96, 0.54, 1.0] };
                        push_sphere_inst(&mut out.opaque_spheres, Vec3::new(pore_cx + 0.4 * (g_i as f32).sin(), (g_i as f32 * 1.3).cos() * 2.4, z), Vec3::splat(0.19), Quat::IDENTITY, col, [5.0, 0.22, 0.68, 0.0]);
                    }
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::CellWallPlasmodesmata,
                    world_pos: Vec3::new(pore_cx, 0.0, 0.0),
                    label: "Stomatal Pore & Paired Guard Cell",
                });
            }
            CellType::Platelet => {
                // Injured collagen subendothelium, cross-linked golden Fibrin clot mesh, & trapped biconcave RBCs
                for f_i in 0..12usize {
                    let y = -4.2 + (f_i % 6) as f32 * 1.65;
                    let z_s = if f_i < 6 { -4.5 } else { 4.5 };
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(-12.5, y, z_s), Vec3::new(12.5, y + (if f_i < 6 { 1.4 } else { -1.4 }), -z_s), 0.14, [0.96, 0.88, 0.54, 0.94], [5.0, 0.30, 0.52, 0.0]);
                }
                for &(rc, ax) in &[
                    (Vec3::new(-9.6, 1.4, -2.8), Vec3::new(0.6, 0.7, 0.4)),
                    (Vec3::new(9.2, -1.6, -2.5), Vec3::new(0.7, -0.5, 0.5)),
                    (Vec3::new(0.8, 3.8, -3.6), Vec3::new(0.2, 0.9, 0.4)),
                ] {
                    let axis = ax.normalize();
                    let rot = Quat::from_rotation_arc(Vec3::Y, axis);
                    push_torus_inst(&mut out.opaque_tori, rc, axis, 1.15, 0.38, [0.88, 0.16, 0.20, 1.0], [5.0, 0.32, 0.50, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, rc, Vec3::new(0.95, 0.26, 0.95), rot, [0.62, 0.10, 0.14, 1.0], [5.0, 0.38, 0.34, 0.0]);
                }
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: Vec3::new(9.2, 1.8, -2.5),
                    label: "Fibrin Mesh & Trapped RBCs",
                });
            }
            CellType::HumanOocyte => {
                // Corona Radiata cumulus granulosa cells + detailed sculpted approaching spermatozoon (acrosome + midpiece + tail)
                for c_i in 0..14usize {
                    let a = c_i as f32 * std::f32::consts::TAU / 14.0;
                    let dy = 2.6 * (c_i as f32 * 1.3).sin();
                    let cp = Vec3::new(14.8 * a.cos(), dy, 14.8 * a.sin());
                    if cp.z < 5.5 {
                        push_sphere_inst(&mut out.translucent_spheres, cp, Vec3::splat(2.1), Quat::IDENTITY, [0.46, 0.82, 0.76, 0.34], [5.0, 0.40, 0.60, 0.0]);
                        push_sphere_inst(&mut out.opaque_spheres, cp, Vec3::splat(0.75), Quat::IDENTITY, [0.44, 0.46, 0.74, 0.90], [5.0, 0.44, 0.32, 0.0]);
                    }
                }
                let sh = Vec3::new(11.4, 4.8, 0.0);
                let s_dir = Vec3::new(0.88, 0.44, 0.14).normalize();
                push_sphere_inst(&mut out.opaque_spheres, sh, Vec3::new(1.15, 0.62, 0.56), Quat::from_rotation_arc(Vec3::X, -s_dir), [0.96, 0.84, 0.42, 1.0], [5.0, 0.28, 0.62, 0.0]);
                push_capsule_inst(&mut out.opaque_capsules, sh + s_dir * 0.9, sh + s_dir * 3.0, 0.28, [0.82, 0.44, 0.24, 1.0], [5.0, 0.30, 0.52, 19.0]);
                let mut prev = sh + s_dir * 3.0;
                for t_i in 1..=10usize {
                    let f = t_i as f32 / 10.0;
                    let next = prev + s_dir * 0.65 + Vec3::new(0.0, 0.38 * (f * 6.0 - t_env * 6.5).sin(), 0.22 * (f * 6.0).cos());
                    push_capsule_inst(&mut out.opaque_capsules, prev, next, (0.14 * (1.0 - 0.5 * f)).max(0.05), [0.46, 0.88, 0.98, 1.0], [5.0, 0.26, 0.58, 0.0]);
                    prev = next;
                }
            }
            CellType::ReptileOvum => {
                // Cutaway-clipped Translucent Albumen Envelope + Calcareous/Leathery Reptile Eggshell Outer Rings
                push_sphere_inst(
                    &mut out.translucent_spheres,
                    Vec3::ZERO,
                    Vec3::new(17.5, 13.5, 13.5),
                    Quat::IDENTITY,
                    [0.84, 0.92, 0.98, 0.16],
                    [1.5, 0.44, 0.62, 0.0],
                );
                for sh_i in -3..=3 {
                    let y = sh_i as f32 * 3.8;
                    let rx = 18.6 * (1.0 - (y / 14.6).powi(2)).max(0.15).sqrt();
                    push_ring_capsules(&mut out.opaque_capsules, Vec3::new(0.0, y, 0.0), Vec3::Y, rx, 0.18, 32, [0.92, 0.88, 0.78, 1.0], [2.25, 0.36, 0.42, 0.0]);
                }
            }
            CellType::Bacterium => {
                // Biofilm EPS strands + sibling Gram-negative rods + F-pilus conjugation bridge
                for &(sx, sy) in &[(-15.5_f32, 0.0_f32), (15.5, 0.4)] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, sy, -1.5), Vec3::new(5.2, 3.2, 3.2), Quat::IDENTITY, [0.54, 0.86, 0.64, 0.28], [5.0, 0.42, 0.58, 0.0]);
                }
                push_capsule_inst(&mut out.opaque_capsules, Vec3::new(m.half_axis_x_um - 0.2, 0.2, -0.4), Vec3::new(10.8, 0.4, -1.2), 0.085, [0.78, 0.96, 0.62, 1.0], [5.0, 0.24, 0.62, 0.0]);
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::CellWallPlasmodesmata,
                    world_pos: Vec3::new(10.2, 1.4, -0.8),
                    label: "Conjugation Sex Pilus & Biofilm",
                });
            }
            CellType::Cyanobacterium => {
                // Filamentous Nostoc trichome chain + specialized thick-walled golden-amber nitrogen-fixing Heterocyst at +X
                push_sphere_inst(&mut out.translucent_spheres, Vec3::new(-16.5, 0.0, 0.0), Vec3::new(6.8, 5.2, 5.2), Quat::IDENTITY, [0.34, 0.84, 0.78, 0.26], [5.0, 0.42, 0.58, 0.0]);
                let het_c = Vec3::new(16.2, 0.0, 0.0);
                push_sphere_inst(&mut out.translucent_spheres, het_c, Vec3::new(6.4, 5.4, 5.4), Quat::IDENTITY, [0.94, 0.78, 0.34, 0.34], [5.0, 0.38, 0.64, 0.0]);
                push_torus_inst(&mut out.opaque_tori, Vec3::new(10.2, 0.0, 0.0), Vec3::X, 2.2, 0.22, [0.96, 0.86, 0.44, 1.0], [5.0, 0.26, 0.60, 0.0]);
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::CellWallPlasmodesmata,
                    world_pos: het_c + Vec3::new(0.0, 5.6, 0.0),
                    label: "N2-Fixing Heterocyst & Nostoc Chain",
                });
            }
            CellType::Archaeon => {
                // Hydrothermal vent sulfide mineral ridge + rising bubbles + purple neighbor archaea
                for vx in [-13.5_f32, 0.0, 13.5] {
                    push_sphere_inst(&mut out.opaque_crystals, Vec3::new(vx, -10.8, -2.5), Vec3::new(4.2, 2.8, 3.6), Quat::IDENTITY, [0.38, 0.34, 0.42, 1.0], [5.0, 0.42, 0.36, 8.0]);
                }
                for sx in [-15.2_f32, 15.2] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, 0.4, -1.6), Vec3::new(4.8, 4.4, 4.4), Quat::IDENTITY, [0.76, 0.44, 0.94, 0.30], [5.0, 0.40, 0.62, 22.0]);
                }
                for b_i in 0..8usize {
                    let y = -7.5 + (((b_i as f32 / 8.0 + t_env * 0.25) % 1.0 + 1.0) % 1.0) * 16.0;
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(-9.5 + b_i as f32 * 2.6, y, -3.0), Vec3::splat(0.45), Quat::IDENTITY, [0.84, 0.94, 1.0, 0.42], [5.0, 0.20, 0.82, 0.0]);
                }
            }
            CellType::Hepatocyte => {
                // Polarized hepatic cord neighbor cells sharing apical bile canaliculus + basal sinusoid & Kupffer cell
                for sx in [-16.8_f32, 16.8] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, 0.0, 0.0), Vec3::new(6.8, 7.6, 6.8), Quat::IDENTITY, [0.86, 0.66, 0.52, 0.26], [5.0, 0.42, 0.56, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(sx, 0.0, 0.0), Vec3::splat(1.65), Quat::IDENTITY, [0.46, 0.46, 0.74, 0.90], [5.0, 0.38, 0.42, 0.0]);
                }
                push_capsule_inst(&mut out.opaque_capsules, Vec3::new(-20.0, m.radius_yz_um - 0.14, 0.0), Vec3::new(20.0, m.radius_yz_um - 0.14, 0.0), 0.26, [0.34, 0.86, 0.48, 1.0], [5.0, 0.26, 0.58, 0.0]);
                push_sphere_inst(&mut out.translucent_spheres, Vec3::new(-3.2, -12.6, 0.8), Vec3::new(2.8, 1.6, 2.2), Quat::IDENTITY, [0.96, 0.58, 0.38, 0.38], [5.0, 0.40, 0.56, 0.0]);
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::PlasmaMembrane,
                    world_pos: Vec3::new(-3.2, -13.8, 0.8),
                    label: "Hepatic Sinusoid & Kupffer Cell",
                });
            }
            CellType::PancreaticBeta => {
                // Pancreatic Islet alpha (glucagon, warm coral) & delta neighbors + fenestrated endocrine capillary
                for &(nx, ny, col, lbl_r) in &[
                    (-14.2_f32, 1.2_f32, [0.96, 0.48, 0.42, 0.28], 5.0_f32),
                    (14.2, -0.8, [0.44, 0.76, 0.96, 0.28], 4.6),
                ] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(nx, ny, -0.6), Vec3::splat(lbl_r), Quat::IDENTITY, col, [5.0, 0.42, 0.58, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(nx, ny, -0.6), Vec3::splat(1.45), Quat::IDENTITY, [0.46, 0.46, 0.74, 0.90], [5.0, 0.38, 0.42, 0.0]);
                }
                for cx in [-9.0_f32, -3.0, 3.0, 9.0] {
                    push_ring_capsules(&mut out.translucent_capsules, Vec3::new(cx, -11.8, 0.4), Vec3::X, 1.45, 0.07, 18, [0.88, 0.42, 0.48, 0.42], [5.0, 0.40, 0.56, 0.0]);
                }
            }
            CellType::Adipocyte => {
                // Adipose honeycomb cluster packed around white/brown adipocytes + microvascular capillary
                for &(ax, ay, az) in &[
                    (-17.8_f32, 3.5_f32, -1.5_f32),
                    (17.8, -2.5, -1.5),
                    (0.0, -17.2, -2.0),
                ] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(ax, ay, az), Vec3::splat(6.8), Quat::IDENTITY, [0.96, 0.84, 0.42, 0.26], [5.0, 0.38, 0.56, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(ax + 0.6, ay, az), Vec3::splat(4.4), Quat::IDENTITY, [0.94, 0.76, 0.24, 0.85], [5.0, 0.28, 0.48, 15.0]);
                }
            }
            CellType::MarineDiatom => {
                // Chain-forming companion daughter silica frustules + sparkling orthosilicic acid (H4SiO4) molecules
                for sx in [-18.5_f32, 18.5] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, 0.0, -0.5), Vec3::new(7.4, 3.9, 7.4), Quat::IDENTITY, [0.54, 0.88, 0.96, 0.26], [5.0, 0.34, 0.78, 18.0]);
                    push_ring_capsules(&mut out.opaque_capsules, Vec3::new(sx, 3.4, -0.5), Vec3::Y, 6.8, 0.14, 28, [0.72, 0.96, 1.0, 1.0], [5.0, 0.18, 0.78, 0.0]);
                }
                for si_i in 0..10usize {
                    let a = si_i as f32 * golden;
                    push_sphere_inst(&mut out.opaque_crystals, Vec3::new(11.5 * a.cos(), 6.8 + 1.5 * a.sin(), 8.5 * a.sin()), Vec3::splat(0.24), Quat::IDENTITY, [0.76, 0.98, 1.0, 1.0], [5.0, 0.16, 0.82, 8.0]);
                }
            }
            CellType::Dinoflagellate => {
                // Pelagic bioluminescent night bloom with glowing companion dinoflagellates & cyan shear wave sparkles
                for &(dx, dy) in &[(-17.0_f32, 2.5_f32), (17.0, -2.5)] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(dx, dy, -2.0), Vec3::new(5.8, 6.6, 5.8), Quat::IDENTITY, [0.42, 0.86, 0.98, 0.26], [5.0, 0.38, 0.70, 21.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(dx, dy, -2.0), Vec3::splat(0.55), Quat::IDENTITY, [0.28, 0.94, 1.0, 1.0], [5.0, 0.14, 0.90, 0.0]);
                }
            }
            CellType::Euglena => {
                // Golden phototactic light shaft beams descending + companion swimming Euglena
                for b_i in 0..5usize {
                    let bx = 3.5 + b_i as f32 * 2.2;
                    push_capsule_inst(&mut out.translucent_capsules, Vec3::new(bx + 2.5, 13.5, 0.0), Vec3::new(bx - 1.5, 1.5, 0.0), 0.38, [0.98, 0.92, 0.42, 0.24], [5.0, 0.20, 0.78, 0.0]);
                }
                push_sphere_inst(&mut out.translucent_spheres, Vec3::new(-16.5, -5.5, -3.0), Vec3::new(7.2, 2.8, 2.8), Quat::from_rotation_z(0.22), [0.56, 0.88, 0.62, 0.26], [5.0, 0.40, 0.75, 24.0]);
            }
            CellType::AnimalSomatic => {
                // Woven Collagen/Fibronectin ECM mesh + flanking stromal fibroblasts with adherens junctions
                for sx in [-16.2_f32, 16.2] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, -1.2, -1.8), Vec3::new(5.2, 4.0, 4.0), Quat::IDENTITY, [0.64, 0.82, 0.94, 0.24], [5.0, 0.42, 0.56, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(sx, -1.2, -1.8), Vec3::splat(1.35), Quat::IDENTITY, [0.46, 0.46, 0.74, 0.88], [5.0, 0.38, 0.42, 0.0]);
                }
                for f_i in 0..8usize {
                    let y = -5.5 + (f_i % 4) as f32 * 3.5;
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(-14.0, y, -4.5), Vec3::new(14.0, y + 1.2, -4.5), 0.11, [0.84, 0.78, 0.62, 0.75], [5.0, 0.34, 0.46, 0.0]);
                }
            }
            CellType::AnimalMeiosis => {
                // Nursing gonadal Sertoli / granulosa cells + tight blood-testis / follicular barrier
                for sx in [-15.8_f32, 15.8] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, -0.5, -1.5), Vec3::new(4.8, 6.2, 4.6), Quat::IDENTITY, [0.84, 0.72, 0.92, 0.26], [5.0, 0.42, 0.58, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(sx, -2.0, -1.5), Vec3::splat(1.45), Quat::IDENTITY, [0.46, 0.46, 0.74, 0.90], [5.0, 0.38, 0.42, 0.0]);
                }
            }
            CellType::ImmuneLeukocyte => {
                // Post-capillary venule endothelial cells + selectin rolling tethers + pathogenic bacterial/stressed target cue
                for sx in [-15.5_f32, 15.5] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, -5.8, -1.0), Vec3::new(6.8, 2.2, 4.2), Quat::IDENTITY, [0.86, 0.56, 0.64, 0.30], [5.0, 0.42, 0.56, 0.0]);
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(sx, -5.8, -1.0), Vec3::splat(1.15), Quat::IDENTITY, [0.46, 0.46, 0.74, 0.90], [5.0, 0.38, 0.42, 0.0]);
                }
                for b_i in 0..5usize {
                    let bx = 11.5 + (b_i % 3) as f32 * 1.4;
                    let by = 3.2 + (b_i / 3) as f32 * 1.8;
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(bx - 0.5, by, 0.5), Vec3::new(bx + 0.5, by, 0.5), 0.24, [0.64, 0.92, 0.46, 1.0], [5.0, 0.28, 0.56, 0.0]);
                }
            }
            CellType::PlantParenchyma => {
                // Flanking mesophyll parenchyma walled boxes + aligned plasmodesmata bridges + CO2 intercellular air space
                for sx in [-22.8_f32, 22.8] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(sx, 0.0, -1.0), Vec3::new(8.8, 7.6, 7.6), Quat::IDENTITY, [0.56, 0.84, 0.52, 0.26], [5.0, 0.40, 0.56, 0.0]);
                    push_capsule_inst(&mut out.opaque_capsules, Vec3::new(sx.signum() * (m.half_axis_x_um + 0.5), 1.4, -0.4), Vec3::new(sx - sx.signum() * 8.5, 1.4, -0.4), 0.14, [0.46, 0.88, 0.72, 1.0], [5.0, 0.26, 0.56, 0.0]);
                }
            }
            CellType::FungalBuddingYeast => {
                // Budding colony neighbors + secreted alpha-factor mating pheromone dots + shmoo neighbor
                for &(nx, ny, nr) in &[(-15.5_f32, -2.5_f32, 4.4_f32), (16.5, 2.0, 4.2)] {
                    push_sphere_inst(&mut out.translucent_spheres, Vec3::new(nx, ny, -1.5), Vec3::splat(nr), Quat::IDENTITY, [0.92, 0.82, 0.58, 0.28], [5.0, 0.42, 0.56, 0.0]);
                }
                for p_i in 0..8usize {
                    let a = p_i as f32 * golden;
                    push_sphere_inst(&mut out.opaque_spheres, Vec3::new(8.5 * a.cos(), 6.8 + 1.2 * a.sin(), 2.5 * a.sin()), Vec3::splat(0.16), Quat::IDENTITY, [0.98, 0.58, 0.88, 1.0], [5.0, 0.20, 0.72, 0.0]);
                }
            }
            CellType::ProtistAmoebaProteus => {
                // Freshwater benthic slide biofilm substrate + pinnate diatom prey & ciliate prey near advancing pseudopod
                for gx in [-14.0_f32, -7.0, 0.0, 7.0, 14.0] {
                    push_capsule_inst(&mut out.translucent_capsules, Vec3::new(gx, -4.6, -12.0), Vec3::new(gx, -4.6, 12.0), 0.08, [0.46, 0.74, 0.86, 0.34], [5.0, 0.36, 0.48, 0.0]);
                }
                push_capsule_inst(&mut out.opaque_capsules, Vec3::new(11.5, -1.5, 3.2), Vec3::new(14.5, -1.2, 4.2), 0.58, [0.64, 0.88, 0.96, 1.0], [5.0, 0.24, 0.68, 18.0]);
            }
            CellType::CiliateParamecium => {
                // Freshwater bacterial prey plume drawn rapidly into the ventral oral groove cytostome
                for b_i in 0..14usize {
                    let phase = (((b_i as f32 / 14.0) + t_env * 0.45) % 1.0 + 1.0) % 1.0;
                    let bp = Vec3::new(9.5 - phase * 10.5, -7.8 + phase * 4.6, 1.5 * (b_i as f32).sin());
                    push_capsule_inst(&mut out.opaque_capsules, bp - Vec3::X * 0.28, bp + Vec3::X * 0.28, 0.16, [0.64, 0.94, 0.56, 1.0], [5.0, 0.28, 0.56, 0.0]);
                }
            }
            CellType::ApicomplexanTachyzoite => {
                // Host cell cortex surface ahead of extruded +X conoid + RON2/AMA1 Moving-Junction ring
                push_sphere_inst(&mut out.translucent_spheres, Vec3::new(16.8, 0.0, 0.0), Vec3::new(6.8, 8.2, 8.2), Quat::IDENTITY, [0.68, 0.82, 0.96, 0.28], [5.0, 0.42, 0.58, 0.0]);
                push_ring_capsules(&mut out.opaque_capsules, Vec3::new(m.half_axis_x_um - 0.6, 0.8, 0.0), Vec3::X, 1.45, 0.13, 20, [0.98, 0.78, 0.32, 1.0], [5.0, 0.22, 0.68, 0.0]);
                out.callouts.push(CalloutAnchor {
                    kind: OrganelleKind::ApicalConoidPolarRings,
                    world_pos: Vec3::new(m.half_axis_x_um + 1.5, 2.2, 0.0),
                    label: "Host Moving Junction (RON2/AMA1)",
                });
            }
        }
    }
}

pub fn project_point(vp: &Mat4, rect: Rect, world: Vec3) -> Option<(Pos2, f32, f32)> {
    let clip: Vec4 = *vp * world.extend(1.0);
    if clip.w <= 0.2 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.z < -1.0 || ndc.z > 1.0 {
        return None;
    }
    let sx = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
    let sy = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
    Some((Pos2::new(sx, sy), clip.w, ndc.z))
}

pub fn pick_organelle_at_screen_pos(
    click_pos: Pos2,
    rect: Rect,
    scene: &Scene3DFrame,
    cam: &OrbitCamera3D,
) -> Option<PickedOrganelleInfo> {
    let aspect = rect.width() / rect.height().max(1.0);
    let vp = cam.view_proj_matrix(aspect);
    let focal_px = 0.5 * rect.height() / (0.5 * cam.fov_y_rad).tan();
    let mut best: Option<(f32, PickedOrganelleInfo)> = None;

    for body in &scene.pickables {
        if let Some((sc, w, _)) = project_point(&vp, rect, body.center) {
            let hit_r = ((body.radius_um * focal_px) / w).clamp(14.0, 120.0);
            let dist_px = sc.distance(click_pos);
            if dist_px <= hit_r {
                // Penalize outer enclosure proxies & off-center neighbors so tapping/clicking an interior
                // target (Chromatin, Nucleolus, Mitochondria, Golgi, etc.) selects precisely what is under the cursor.
                let shell_penalty = match body.kind {
                    OrganelleKind::PlasmaMembrane
                    | OrganelleKind::CellWallPlasmodesmata
                    | OrganelleKind::FungalCellWallBudScars
                    | OrganelleKind::CentralVacuole
                    | OrganelleKind::InnerMembraneComplexGlideosome
                    | OrganelleKind::PellicleAlveoliTrichocysts
                    | OrganelleKind::EctoplasmGelHyalineCap
                    | OrganelleKind::FungalVacuole
                    | OrganelleKind::MyelinInternodeSheath => 7.5,
                    OrganelleKind::LipidDropletErgosterol if body.radius_um > 3.5 => 7.5,
                    OrganelleKind::NucleusEnvelope => 4.2,
                    _ => 0.0,
                };
                let norm_dist = dist_px / hit_r.max(1.0);
                let score = w + shell_penalty + norm_dist * 10.0;
                if best.as_ref().map_or(true, |(bs, _)| score < *bs) {
                    best = Some((
                        score,
                        PickedOrganelleInfo {
                            kind: body.kind,
                            position_um: body.center,
                            speed_um_s: body.speed_um_s,
                            radius_um: body.radius_um,
                            extra_note: body.extra_note.clone(),
                        },
                    ));
                }
            }
        }
    }

    best.map(|(_, info)| info)
}

/// Renders streamlines, velocity vector arrows, selection rings, callout labels,
/// calibrated `um` scale bar, orientation triad, and live FPS/perf telemetry over the GPU 3D viewport.
#[allow(clippy::too_many_arguments)]
pub fn paint_scientific_2d_overlay(
    painter: &Painter,
    rect: Rect,
    world: &IntracellularWorld,
    cam: &OrbitCamera3D,
    scene: &Scene3DFrame,
    cached_streamlines: Option<&[Vec<Vec3>]>,
    selected_kind: Option<OrganelleKind>,
    label_mode: LabelMode,
    fps: f32,
    render_ms: f32,
    gpu_active: bool,
) {
    let aspect = rect.width() / rect.height().max(1.0);
    let vp = cam.view_proj_matrix(aspect);
    let focal_px = 0.5 * rect.height() / (0.5 * cam.fov_y_rad).tan();
    let vis = &world.visibility;

    // 1. 3D Cytosolic Stokes Flow Streamlines (zero-alloc cache when supplied)
    if vis.show_fluid_streamlines {
        let stroke = Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(56, 189, 248, 125));
        let draw_lines = |lines: &[Vec<Vec3>]| {
            for poly in lines {
                for w in poly.windows(2) {
                    if let (Some((s0, _, _)), Some((s1, _, _))) =
                        (project_point(&vp, rect, w[0]), project_point(&vp, rect, w[1]))
                    {
                        if rect.contains(s0) || rect.contains(s1) {
                            painter.line_segment([s0, s1], stroke);
                        }
                    }
                }
            }
        };
        if let Some(lines) = cached_streamlines {
            draw_lines(lines);
        } else {
            let steps = world.perf_profile.streamline_steps();
            let lines = world.fluid.trace_streamlines(&world.streamline_seeds, steps, 0.44);
            draw_lines(&lines);
        }
    }

    // 2. 3D Cytosolic Velocity Vector Arrows (when toggled)
    if vis.show_velocity_vectors {
        let n = world.fluid.n;
        let arrow_stroke = Stroke::new(1.3_f32, Color32::from_rgba_unmultiplied(34, 211, 238, 185));
        for i in (2..n.saturating_sub(2)).step_by(3) {
            for j in (2..n.saturating_sub(2)).step_by(3) {
                for k in (2..n.saturating_sub(2)).step_by(3) {
                    let id = world.fluid.idx(i, j, k);
                    if world.fluid.fluid_mask[id] == 0 {
                        continue;
                    }
                    let v = world.fluid.vel[id];
                    let spd = v.length();
                    if spd < 0.08 {
                        continue;
                    }
                    let p0 = world.fluid.voxel_center_um(i, j, k);
                    let p1 = p0 + v.normalize() * (0.45 + spd * 0.45).min(1.65);
                    if let (Some((s0, _, _)), Some((s1, _, _))) =
                        (project_point(&vp, rect, p0), project_point(&vp, rect, p1))
                    {
                        if rect.contains(s0) {
                            painter.line_segment([s0, s1], arrow_stroke);
                            painter.circle_filled(s1, 2.0_f32, Color32::from_rgb(103, 232, 249));
                        }
                    }
                }
            }
        }
    }

    // 3. Selection Highlight Reticles (crisp white + pulsing semantic halo)
    if let Some(sel) = selected_kind {
        let [sr, sg, sb, _] = sel.rgba_u8();
        let pulse = 0.5 + 0.5 * (world.sim_time_s as f32 * 4.5).sin();
        let halo_alpha = (115.0 + 95.0 * (1.0 - pulse)) as u8;
        let halo_col = Color32::from_rgba_unmultiplied(sr, sg, sb, halo_alpha);
        for body in &scene.pickables {
            if body.kind != sel {
                continue;
            }
            if let Some((sc, w, _)) = project_point(&vp, rect, body.center) {
                if rect.contains(sc) {
                    let r_px = ((body.radius_um * focal_px) / w).clamp(6.0, 96.0);
                    painter.circle_stroke(
                        sc,
                        r_px + 3.0,
                        Stroke::new(1.6_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 215)),
                    );
                    painter.circle_stroke(
                        sc,
                        r_px + 6.0 + 3.0 * pulse,
                        Stroke::new(1.4_f32, halo_col),
                    );
                }
            }
        }
    }

    // 4. Anti-Overlapping 3D Callout Labels
    if label_mode != LabelMode::Off {
        let mut placed: Vec<Rect> = Vec::new();
        for anchor in &scene.callouts {
            if label_mode == LabelMode::SelectedOnly && Some(anchor.kind) != selected_kind {
                continue;
            }
            if !vis.is_visible(anchor.kind) {
                continue;
            }
            if let Some((sc, _, _)) = project_point(&vp, rect, anchor.world_pos) {
                if !rect.shrink(28.0).contains(sc) {
                    continue;
                }
                let est_w = (anchor.label.len() as f32 * 6.8 + 14.0).clamp(48.0, 175.0);
                let box_rect = Rect::from_center_size(sc, egui::Vec2::new(est_w, 18.0));
                if placed.iter().any(|r| r.expand(4.0).intersects(box_rect)) {
                    continue;
                }
                placed.push(box_rect);
                let [r, g, b, _] = anchor.kind.rgba_u8();
                painter.rect_filled(
                    box_rect,
                    egui::CornerRadius::same(4),
                    Color32::from_rgba_unmultiplied(10, 15, 28, 195),
                );
                painter.rect_stroke(
                    box_rect,
                    egui::CornerRadius::same(4),
                    Stroke::new(1.0_f32, Color32::from_rgb(r, g, b)),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    box_rect.center(),
                    Align2::CENTER_CENTER,
                    anchor.label,
                    FontId::proportional(11.0),
                    Color32::from_rgb(241, 245, 249),
                );
            }
        }
    }

    // 5. Calibrated Physical Scale Bar (bottom-left)
    let um_per_model = world.params.cell_type.model_unit_to_real_um();
    let px_per_model = (focal_px / cam.distance_um.max(2.0)).max(4.0);
    let px_per_real_um = px_per_model / um_per_model.max(0.05);
    let target_bar_px = 92.0_f32;
    let raw_um = target_bar_px / px_per_real_um.max(0.2);
    let nice_um = [0.5_f32, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
        .into_iter()
        .min_by(|a, b| (a - raw_um).abs().partial_cmp(&(b - raw_um).abs()).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or(5.0);
    let bar_px = (nice_um * px_per_real_um).clamp(32.0, 150.0);
    let bar_left = Pos2::new(rect.left() + 18.0, rect.bottom() - 22.0);
    let bar_right = Pos2::new(bar_left.x + bar_px, bar_left.y);
    let bar_bg = Rect::from_min_max(
        Pos2::new(bar_left.x - 8.0, bar_left.y - 24.0),
        Pos2::new(bar_right.x + 10.0, bar_left.y + 10.0),
    );
    painter.rect_filled(
        bar_bg,
        egui::CornerRadius::same(5),
        Color32::from_rgba_unmultiplied(10, 15, 28, 175),
    );
    painter.line_segment([bar_left, bar_right], Stroke::new(2.5_f32, Color32::WHITE));
    painter.line_segment(
        [Pos2::new(bar_left.x, bar_left.y - 4.0), Pos2::new(bar_left.x, bar_left.y + 4.0)],
        Stroke::new(2.0_f32, Color32::WHITE),
    );
    painter.line_segment(
        [Pos2::new(bar_right.x, bar_right.y - 4.0), Pos2::new(bar_right.x, bar_right.y + 4.0)],
        Stroke::new(2.0_f32, Color32::WHITE),
    );
    painter.text(
        Pos2::new((bar_left.x + bar_right.x) * 0.5, bar_left.y - 13.0),
        Align2::CENTER_CENTER,
        format!("{nice_um:.1} um"),
        FontId::proportional(11.5),
        Color32::from_rgb(241, 245, 249),
    );

    // 6. Compact 3D Axis Triad (bottom-right)
    let triad_origin = Pos2::new(rect.right() - 42.0, rect.bottom() - 42.0);
    let view = Mat4::look_at_rh(cam.eye_position(), cam.target_um, Vec3::Y);
    for (axis, lbl, col) in [
        (Vec3::X, "X", Color32::from_rgb(248, 113, 113)),
        (Vec3::Y, "Y", Color32::from_rgb(74, 222, 128)),
        (Vec3::Z, "Z", Color32::from_rgb(96, 165, 250)),
    ] {
        let v_cam = (view * axis.extend(0.0)).truncate();
        let tip = Pos2::new(triad_origin.x + v_cam.x * 22.0, triad_origin.y - v_cam.y * 22.0);
        painter.line_segment([triad_origin, tip], Stroke::new(1.8_f32, col));
        painter.text(tip, Align2::CENTER_CENTER, lbl, FontId::proportional(10.0), col);
    }

    // 7. Live FPS & Performance Telemetry Pill (top-right)
    let backend = if gpu_active { "WGPU 3D" } else { "SW 2D" };
    let perf_txt = format!(
        "{backend} | {:.0} FPS | Phys {:.2} ms | Draw {:.2} ms | {} inst",
        fps,
        world.last_physics_ms,
        render_ms,
        scene.total_gpu_instances()
    );
    let pill_rect = Rect::from_min_size(
        Pos2::new(rect.right() - 366.0, rect.top() + 10.0),
        egui::Vec2::new(356.0, 22.0),
    );
    painter.rect_filled(
        pill_rect,
        egui::CornerRadius::same(5),
        Color32::from_rgba_unmultiplied(10, 15, 28, 185),
    );
    painter.text(
        pill_rect.center(),
        Align2::CENTER_CENTER,
        perf_txt,
        FontId::monospace(10.5),
        Color32::from_rgb(148, 163, 184),
    );

    // 8. Top-Left Context Stack (Always-visible Lineage/Stage + active Z-Slice/Stain + Movement telemetry)
    let draw_hud_pill = |x: f32,
                         y: f32,
                         text: &str,
                         fill: Color32,
                         stroke: Color32,
                         txt_col: Color32| {
        let w = (text.len() as f32 * 6.6 + 18.0).clamp(120.0, 420.0);
        let r = Rect::from_min_size(Pos2::new(x, y), egui::Vec2::new(w, 22.0));
        painter.rect_filled(r, egui::CornerRadius::same(5), fill);
        painter.rect_stroke(r, egui::CornerRadius::same(5), Stroke::new(1.0_f32, stroke), egui::StrokeKind::Inside);
        painter.text(r.center(), Align2::CENTER_CENTER, text, FontId::monospace(10.5), txt_col);
    };
    let mut hud_y = rect.top() + 10.0;
    let hud_x = rect.left() + 12.0;
    let stage_code = world.cycle.current_stage().short_code();
    let ctx_badge = if world.params.cell_type == CellType::ImmuneLeukocyte {
        format!(
            "Immune — {} | {}",
            world.params.immune_subtype.short_label(),
            stage_code
        )
    } else {
        format!("{} | {}", world.params.cell_type.short_label(), stage_code)
    };
    draw_hud_pill(
        hud_x,
        hud_y,
        &ctx_badge,
        Color32::from_rgba_unmultiplied(10, 15, 28, 195),
        Color32::from_rgb(71, 85, 105),
        Color32::from_rgb(226, 232, 240),
    );
    hud_y += 28.0;

    let mode_badge = match (
        vis.cutaway_mode == CutawayMode::InteractiveZSlice,
        vis.microscopy_mode,
    ) {
        (true, MicroscopyMode::BioPbr) => format!("Z-Slice z = {:.1} um", vis.slice_z_um),
        (true, MicroscopyMode::ConfocalFluorescence) => {
            format!("Z-Slice z = {:.1} um | Confocal", vis.slice_z_um)
        }
        (true, MicroscopyMode::CryoEm) => {
            format!("Z-Slice z = {:.1} um | Cryo-EM", vis.slice_z_um)
        }
        (false, MicroscopyMode::ConfocalFluorescence) => "Confocal Fluorescence".to_string(),
        (false, MicroscopyMode::CryoEm) => "Cryo-EM Tomography".to_string(),
        (false, MicroscopyMode::BioPbr) => String::new(),
    };
    if !mode_badge.is_empty() {
        draw_hud_pill(
            hud_x,
            hud_y,
            &mode_badge,
            Color32::from_rgba_unmultiplied(10, 15, 28, 195),
            Color32::from_rgb(56, 189, 248),
            Color32::from_rgb(186, 230, 253),
        );
        hud_y += 28.0;
    }
    if world.morphology.motility_active {
        let (mot_lbl, mot_v) = world.motility_summary();
        let mot_txt = format!("Movement: {mot_lbl} ({mot_v:.2} um/s)");
        draw_hud_pill(
            hud_x,
            hud_y,
            &mot_txt,
            Color32::from_rgba_unmultiplied(10, 28, 26, 200),
            Color32::from_rgb(52, 211, 153),
            Color32::from_rgb(167, 243, 208),
        );
    }
}

/// Software fallback viewport painter when `wgpu` is unavailable (also renders full scene pickables).
pub fn paint_cell_3d_viewport(
    painter: &Painter,
    rect: Rect,
    world: &IntracellularWorld,
    cam: &OrbitCamera3D,
    selected_kind: Option<OrganelleKind>,
) {
    painter.rect_filled(rect, egui::CornerRadius::ZERO, Color32::from_rgb(8, 13, 24));
    let mut scene = Scene3DFrame::default();
    assemble_scene_3d(world, selected_kind, &mut scene);

    let aspect = rect.width() / rect.height().max(1.0);
    let vp = cam.view_proj_matrix(aspect);
    let eye = cam.eye_position();
    let focal_px = 0.5 * rect.height() / (0.5 * cam.fov_y_rad).tan();

    let mut sorted: Vec<(f32, Pos2, f32, Color32)> = Vec::with_capacity(scene.opaque_spheres.len());
    for inst in scene
        .opaque_spheres
        .iter()
        .chain(scene.translucent_spheres.iter())
    {
        let center = Vec3::new(
            inst.model_cols[3][0],
            inst.model_cols[3][1],
            inst.model_cols[3][2],
        );
        let r = Vec3::new(
            inst.model_cols[0][0],
            inst.model_cols[1][1],
            inst.model_cols[2][2],
        )
        .length()
            * 0.58;
        if let Some((sc, w, _)) = project_point(&vp, rect, center) {
            let r_px = ((r * focal_px) / w).clamp(1.4, 220.0);
            let col = Color32::from_rgba_unmultiplied(
                (inst.base_color[0] * 255.0) as u8,
                (inst.base_color[1] * 255.0) as u8,
                (inst.base_color[2] * 255.0) as u8,
                (inst.base_color[3] * 255.0) as u8,
            );
            sorted.push((eye.distance(center), sc, r_px, col));
        }
    }
    sorted.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    for (_, sc, r_px, col) in sorted {
        painter.circle_filled(sc, r_px, col);
    }
    paint_scientific_2d_overlay(
        painter,
        rect,
        world,
        cam,
        &scene,
        None,
        selected_kind,
        LabelMode::KeyStructures,
        60.0,
        0.5,
        false,
    );
}
