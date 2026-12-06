//! 3D Low-Reynolds-Number (`Re ~ 1e-5`) Incompressible Viscous Cytosol Fluid Solver
//! across Animal (motor Stokeslets + furrow squeeze), Plant (Myosin-XI cortical cyclosis),
//! and Fungal Budding Yeast (polarized Myo2p mother-to-bud actin-cable transport stream).

use crate::cell_cycle::{CellCycleStage, CycleMorphology};
use crate::constants::effective_viscosity_pn_s_um2;
use crate::organelles::{
    active_plant_vacuoles, amoeba_dynamic_lobes, amoeba_envelope_sdf_only_lut,
    cell_envelope_sdf_only, vacuole_sdf_and_normal, AmoebaRadiusLut,
};
use crate::palette::{CellType, ImmuneCellSubtype};
use glam::Vec3;

pub const FLUID_GRID_N: usize = 20;
pub const FLUID_HALF_EXTENT_UM: f32 = 15.5;

#[derive(Debug, Clone)]
pub struct StokesFluidGrid {
    pub n: usize,
    pub half_extent_um: f32,
    pub dx_um: f32,
    pub vel: Vec<Vec3>,
    prev_vel: Vec<Vec3>,
    pub force_density: Vec<Vec3>,
    pressure: Vec<f32>,
    divergence: Vec<f32>,
    pub fluid_mask: Vec<u8>,
    active_fluid_voxels: Vec<(usize, Vec3)>,
    last_mask_key: Option<(
        CellType,
        ImmuneCellSubtype,
        i32,
        i32,
        i32,
        bool,
        bool,
        bool,
        i32,
        i32,
    )>,
    pub field_version: u64,
    pub rms_speed_um_s: f32,
    pub peak_speed_um_s: f32,
    pub reynolds_number: f32,
}

impl Default for StokesFluidGrid {
    fn default() -> Self {
        Self::new(FLUID_GRID_N, FLUID_HALF_EXTENT_UM)
    }
}

impl StokesFluidGrid {
    pub fn new(n: usize, half_extent_um: f32) -> Self {
        let total = n * n * n;
        let dx_um = (2.0 * half_extent_um) / (n as f32 - 1.0);
        Self {
            n,
            half_extent_um,
            dx_um,
            vel: vec![Vec3::ZERO; total],
            prev_vel: vec![Vec3::ZERO; total],
            force_density: vec![Vec3::ZERO; total],
            pressure: vec![0.0; total],
            divergence: vec![0.0; total],
            fluid_mask: vec![0; total],
            active_fluid_voxels: Vec::with_capacity(total / 3),
            last_mask_key: None,
            field_version: 0,
            rms_speed_um_s: 0.0,
            peak_speed_um_s: 0.0,
            reynolds_number: 0.0,
        }
    }

    fn rebuild_active_voxels_from_mask(&mut self) {
        self.active_fluid_voxels.clear();
        let n = self.n;
        for i in 1..(n - 1) {
            for j in 1..(n - 1) {
                let row = (i * n + j) * n;
                for k in 1..(n - 1) {
                    let id = row + k;
                    if self.fluid_mask[id] != 0 {
                        self.active_fluid_voxels
                            .push((id, self.voxel_center_um(i, j, k)));
                    }
                }
            }
        }
        self.field_version = self.field_version.wrapping_add(1);
    }

    pub fn resize(&mut self, n: usize) {
        let n = n.max(8);
        if self.n == n {
            return;
        }
        *self = Self::new(n, self.half_extent_um);
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.n + j) * self.n + k
    }

    #[inline]
    pub fn voxel_center_um(&self, i: usize, j: usize, k: usize) -> Vec3 {
        Vec3::new(
            -self.half_extent_um + i as f32 * self.dx_um,
            -self.half_extent_um + j as f32 * self.dx_um,
            -self.half_extent_um + k as f32 * self.dx_um,
        )
    }

    pub fn prepare_step(&mut self, morph: &CycleMorphology, nuclei: &[(Vec3, f32)], atp_mm: f32) {
        self.force_density.fill(Vec3::ZERO);
        let n = self.n;
        let half = self.half_extent_um;
        let dx = self.dx_um;
        let vacuoles = active_plant_vacuoles(morph);
        let amoeba_lobes = if morph.cell_type == CellType::ProtistAmoebaProteus {
            Some(amoeba_dynamic_lobes(morph))
        } else {
            None
        };

        let phi_key = match morph.stage {
            CellCycleStage::Environment => -3,
            CellCycleStage::Movement => -2,
            CellCycleStage::G0Quiescence => -1,
            _ => (morph.phi * 500.0) as i32,
        };
        let mask_key = (
            morph.cell_type,
            morph.immune_subtype,
            phi_key,
            (morph.protoplast_turgor_scale * 200.0) as i32,
            if morph.cell_type == CellType::ProtistAmoebaProteus {
                (morph.amoeba_motility_time_s * 4.0) as i32
            } else {
                0
            },
            morph.twin_daughter_nuclei,
            morph.abscission_complete,
            (morph.furrow_pinch * 200.0) as i32 > 0,
            (morph.yeast_bud_growth.max(morph.apicomplexan_bud_growth) * 40.0) as i32,
            (morph.cnidocyte_discharge * 20.0) as i32,
        );

        if self.last_mask_key != Some(mask_key) {
            self.last_mask_key = Some(mask_key);
            self.active_fluid_voxels.clear();
            let amoeba_lut = amoeba_lobes.as_ref().map(|l| AmoebaRadiusLut::build(morph, l));
            let amoeba_flat = morph.cell_type == CellType::ProtistAmoebaProteus
                && morph.amoeba_division_sphere < 0.25;
            for i in 0..n {
                for j in 0..n {
                    let row = (i * n + j) * n;
                    for k in 0..n {
                        let id = row + k;
                        if i == 0 || j == 0 || k == 0 || i == n - 1 || j == n - 1 || k == n - 1 {
                            self.fluid_mask[id] = 0;
                            continue;
                        }
                        let p = Vec3::new(
                            -half + i as f32 * dx,
                            -half + j as f32 * dx,
                            -half + k as f32 * dx,
                        );
                        if amoeba_flat && p.y.abs() > 2.4 {
                            self.fluid_mask[id] = 0;
                            continue;
                        }
                        let sdf_cell = if let Some(lut) = &amoeba_lut {
                            amoeba_envelope_sdf_only_lut(p, morph, lut)
                        } else {
                            cell_envelope_sdf_only(p, morph, amoeba_lobes.as_ref())
                        };
                        if sdf_cell >= -0.15 {
                            self.fluid_mask[id] = 0;
                            continue;
                        }
                        let mut blocked = false;
                        for &(nuc_c, nuc_r) in nuclei {
                            if p.distance_squared(nuc_c) < (nuc_r * 0.90) * (nuc_r * 0.90) {
                                blocked = true;
                                break;
                            }
                        }
                        if !blocked {
                            for &(vac_c, vac_r) in &vacuoles {
                                if vacuole_sdf_and_normal(p, vac_c, vac_r, morph).0 < -0.18 {
                                    blocked = true;
                                    break;
                                }
                            }
                        }
                        if !blocked {
                            blocked = match morph.cell_type {
                                CellType::Adipocyte if morph.protoplast_turgor_scale < 0.85 => {
                                    p.distance_squared(Vec3::new(1.35, 0.0, 0.0)) < 5.45 * 5.45
                                }
                                CellType::ReptileOvum => {
                                    p.distance_squared(Vec3::new(0.0, -0.7, 0.0)) < 8.40 * 8.40
                                }
                                CellType::CnidarianCnidocyte => {
                                    crate::organelles::cnidocyte_nematocyst_sdf_and_normal(p, morph).0
                                        < -0.12
                                }
                                CellType::Photoreceptor => {
                                    p.y > crate::organelles::photoreceptor_inner_segment_ceiling_y()
                                        + 0.25
                                }
                                CellType::IntestinalEnterocyte => {
                                    p.y > crate::organelles::enterocyte_apical_organelle_ceiling_y(
                                        morph,
                                    ) + 0.20
                                }
                                _ => false,
                            };
                        }
                        if blocked {
                            self.fluid_mask[id] = 0;
                        } else {
                            self.fluid_mask[id] = 1;
                            self.active_fluid_voxels.push((id, p));
                        }
                    }
                }
            }
        }

        if matches!(
            morph.cell_type,
            CellType::AnimalSomatic
                | CellType::AnimalMeiosis
                | CellType::ImmuneLeukocyte
                | CellType::Osteocyte
                | CellType::SkeletalMyocyte
                | CellType::IntestinalEnterocyte
                | CellType::AlveolarPneumocyte
                | CellType::CnidarianCnidocyte
                | CellType::FungalBuddingYeast
                | CellType::Hepatocyte
                | CellType::PancreaticBeta
                | CellType::Bacterium
                | CellType::Cyanobacterium
                | CellType::Archaeon
                | CellType::MarineDiatom
                | CellType::Dinoflagellate
                | CellType::Euglena
        ) && morph.contractile_ring_tension > 0.05
        {
            let squeeze_gain = morph.contractile_ring_tension * 0.85;
            for &(id, p) in &self.active_fluid_voxels {
                if p.x.abs() < 3.2 {
                    let radial_yz = Vec3::new(0.0, p.y, p.z);
                    let r_len = radial_yz.length();
                    let inward = if r_len > 0.1 {
                        -radial_yz / r_len
                    } else {
                        Vec3::ZERO
                    };
                    let axial_sign = if p.x >= 0.0 { 1.0 } else { -1.0 };
                    let gauss_x = (-(p.x * p.x) / 4.5).exp();
                    self.force_density[id] += (inward * 0.55 + Vec3::X * axial_sign * 0.85)
                        * squeeze_gain
                        * gauss_x;
                }
            }
        }

        if morph.motility_active {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            if morph.cell_type == CellType::AnimalSomatic {
                let lam_gain = 0.54 * mm_atp;
                for &(id, p) in &self.active_fluid_voxels {
                    let r_yz = (p.y * p.y + p.z * p.z).sqrt();
                    let dir_x = if r_yz < 3.8 { 1.0 } else { -0.45 };
                    self.force_density[id] += Vec3::new(dir_x * lam_gain, 0.0, 0.0);
                }
            } else if morph.cell_type == CellType::AnimalMeiosis {
                let flag_gain = 0.48 * mm_atp;
                for &(id, p) in &self.active_fluid_voxels {
                    let tail_pull = if p.x < 0.0 { -1.0 } else { -0.35 };
                    self.force_density[id] += Vec3::new(tail_pull * flag_gain, 0.0, 0.0);
                }
            } else if morph.cell_type == CellType::ImmuneLeukocyte {
                let fast_mult = if matches!(
                    morph.immune_subtype,
                    ImmuneCellSubtype::Neutrophil
                        | ImmuneCellSubtype::CytotoxicTCell
                        | ImmuneCellSubtype::NkCell
                ) {
                    1.4
                } else {
                    1.0
                };
                let imm_gain = 0.56 * mm_atp * fast_mult;
                for &(id, p) in &self.active_fluid_voxels {
                    let r_yz = (p.y * p.y + p.z * p.z).sqrt();
                    let dir_x = if r_yz < 3.6 { 1.0 } else { -0.45 };
                    self.force_density[id] += Vec3::new(dir_x * imm_gain, 0.0, 0.0);
                }
            }
        }

        if morph.cell_type == CellType::PlantParenchyma {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let mot_boost = if morph.motility_active { 1.85 } else { 1.0 };
            let cyclosis_gain = 0.52 * mm_atp * mot_boost * (1.0 - 0.55 * morph.spindle_intensity);
            for &(id, p) in &self.active_fluid_voxels {
                let tangent =
                    Vec3::new(-p.y, p.x * 0.65, (p.x * 0.25).sin()).normalize_or_zero();
                self.force_density[id] += tangent * cyclosis_gain;
            }
        }

        // Protist Amoeba proteus: Uroid actomyosin contraction driving central Newtonian Poiseuille forward fountain flow
        // into extending lobopodia + slow rearward cortical ectoplasm gel return (Rogers, Waigh & Lu 2008, PMC2275677)
        if morph.cell_type == CellType::ProtistAmoebaProteus && morph.amoeba_lobopod_extension > 0.15 {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let mot_boost = if morph.motility_active { 1.45 } else { 1.0 };
            let fountain_gain = 0.72 * mm_atp * mot_boost * morph.amoeba_lobopod_extension;
            let lobes = amoeba_lobes.unwrap_or_else(|| amoeba_dynamic_lobes(morph));
            let mut lobe_vecs = [(0.0_f32, 0.0_f32, 0.0_f32); 5];
            for (idx, &(ang, ext, rate, _)) in lobes.iter().take(5).enumerate() {
                lobe_vecs[idx] = (ang.cos(), ang.sin(), 0.38 * ext + 0.95 * rate);
            }
            for &(id, p) in &self.active_fluid_voxels {
                let r_xz_sq = p.x * p.x + p.z * p.z;
                if r_xz_sq < 1e-6 {
                    continue;
                }
                let inv_r = 1.0 / r_xz_sq.sqrt();
                let px_u = p.x * inv_r;
                let pz_u = p.z * inv_r;
                let mut f_xz = Vec3::ZERO;
                for &(ux, uz, drive) in &lobe_vecs {
                    let cos_d = (px_u * ux + pz_u * uz).clamp(-1.0, 1.0);
                    let d_phi_sq = 2.0 * (1.0 - cos_d);
                    let w = (-d_phi_sq / 0.35).exp();
                    f_xz += Vec3::new(ux, 0.0, uz) * (w * drive);
                }
                if p.y.abs() < 1.15 {
                    let crawl_bias = if morph.motility_active {
                        Vec3::X * (0.25 * fountain_gain)
                    } else {
                        Vec3::ZERO
                    };
                    self.force_density[id] += f_xz * fountain_gain + crawl_bias;
                } else {
                    self.force_density[id] -= f_xz * (0.35 * fountain_gain);
                }
            }
        }

        // Apicomplexan Tachyzoite: Cortical TgMyoA glideosome rearward (-X) translocation paired with central
        // forward (+X) secretory streaming toward the apical conoid (PMC125985 / PMC3954763)
        if morph.cell_type == CellType::ApicomplexanTachyzoite {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let mot_boost = if morph.motility_active { 1.45 } else { 1.0 };
            let glide_gain = 0.52 * mm_atp * mot_boost * (1.0 - 0.45 * morph.apicomplexan_bud_growth);
            for &(id, p) in &self.active_fluid_voxels {
                let (sy, env_r) = crate::organelles::apicomplexan_spine_and_radius(p.x, morph);
                let r_local = ((p.y - sy).powi(2) + p.z.powi(2)).sqrt();
                let dir_x = if r_local > env_r * 0.62 { -1.0 } else { 0.55 };
                self.force_density[id] += Vec3::new(dir_x * glide_gain, 0.0, 0.08 * glide_gain);
            }
        }

        // Ciliate Paramecium: Closed-loop cytoplasmic cyclosis (posteriorward along ventral oral side y < 0,
        // curving dorsally at -X, streaming anteriorward along dorsal aboral side y > 0, PMC11839807 / PMC3623435)
        if morph.cell_type == CellType::CiliateParamecium {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let mot_boost = if morph.motility_active { 1.35 } else { 1.0 };
            let cyc_gain = 0.62 * mm_atp * mot_boost * (1.0 - 0.35 * morph.furrow_pinch);
            for &(id, p) in &self.active_fluid_voxels {
                let vx = p.y / 3.2;
                let vy = -p.x / 11.5;
                let dir = Vec3::new(vx, vy, 0.08 * (p.x * 0.3).sin()).normalize_or_zero();
                self.force_density[id] += dir * cyc_gain;
            }
        }

        // Mammalian Neuron: Gentle slow axoplasmic bulk flow (+X) along the axon shaft driven by bidirectional motor traffic
        if morph.cell_type == CellType::MammalianNeuron && morph.neuron_outgrowth > 0.25 {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let axo_gain = 0.28 * mm_atp * morph.neuron_outgrowth;
            for &(id, p) in &self.active_fluid_voxels {
                if p.x > -1.0 {
                    self.force_density[id] += Vec3::X * axo_gain;
                }
            }
        }

        // Fungal Budding Yeast: Polarized axial Myo2p jet along central mother-to-bud axis with cortical return flow
        if morph.cell_type == CellType::FungalBuddingYeast
            && (morph.yeast_bud_growth > 0.08 || morph.motility_active)
        {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let base_gain = if morph.motility_active { 0.24 } else { 0.48 };
            let pol_gain = base_gain * mm_atp * (1.0 - 0.85 * morph.yeast_primary_septum);
            for &(id, p) in &self.active_fluid_voxels {
                let r_yz = (p.y * p.y + p.z * p.z).sqrt();
                if r_yz < 2.6 {
                    self.force_density[id] += Vec3::X * pol_gain;
                } else {
                    self.force_density[id] -= Vec3::X * (pol_gain * 0.35);
                }
            }
        }

        // Osteocyte: Lacunar fluid-shear induced cytoplasmic circulation & dendritic exchange
        if morph.cell_type == CellType::Osteocyte {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let shear_gain = 0.28 * mm_atp * if morph.motility_active { 1.6 } else { 0.85 };
            for &(id, p) in &self.active_fluid_voxels {
                let swirl = Vec3::new(-p.z, 0.25 * p.y, p.x).normalize_or_zero();
                self.force_density[id] += swirl * shear_gain;
            }
        }

        // Skeletal Myocyte: Sarcoplasmic Ca2+ transient pumping radially between SR cisternae & myofibril cores
        if morph.cell_type == CellType::SkeletalMyocyte {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let wave = (morph.motility_time_s * 3.8).sin();
            let myo_gain = 0.42 * mm_atp * if morph.motility_active { 1.85 } else { 0.7 };
            for &(id, p) in &self.active_fluid_voxels {
                let axial = -p.x.signum() * wave;
                let swirl_yz = Vec3::new(0.0, -p.z, p.y).normalize_or_zero() * 0.35;
                self.force_density[id] += (Vec3::X * axial + swirl_yz) * myo_gain;
            }
        }

        // Intestinal Enterocyte: Gentle closed basal convective swirl strictly beneath apical terminal web
        // (avoids pushing mitochondria up into the microvilli zone)
        if morph.cell_type == CellType::IntestinalEnterocyte {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let flux_gain = 0.34 * mm_atp * if morph.motility_active { 1.5 } else { 0.85 };
            let cy_mid = -1.2_f32;
            let ceil_y = crate::organelles::enterocyte_apical_organelle_ceiling_y(morph) - 0.6;
            for &(id, p) in &self.active_fluid_voxels {
                let rel_y = p.y - cy_mid;
                let swirl = Vec3::new(-rel_y * 0.65, p.x * 0.55 - 0.12 * (p.y - ceil_y).max(0.0), -0.15 * p.z)
                    .normalize_or_zero();
                self.force_density[id] += swirl * flux_gain;
            }
        }

        // Alveolar Pneumocyte: Divergence-free closed recirculation vortex around cell center (prevents +X bunching)
        if morph.cell_type == CellType::AlveolarPneumocyte {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let resp_gain = 0.28 * mm_atp * if morph.motility_active { 1.55 } else { 0.85 };
            for &(id, p) in &self.active_fluid_voxels {
                let dir = Vec3::new(-p.y, p.x * 0.72, 0.25 * (p.z * 0.6).sin()).normalize_or_zero();
                self.force_density[id] += dir * resp_gain;
            }
        }

        // Cnidarian Cnidocyte: Gentle basal maintenance circulation when armed; upward osmotic discharge surge on trigger fire
        if morph.cell_type == CellType::CnidarianCnidocyte {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let fire_boost = 1.0 + 3.2 * morph.cnidocyte_discharge;
            let cnid_gain = 0.28 * mm_atp * fire_boost;
            for &(id, p) in &self.active_fluid_voxels {
                let dir = if morph.cnidocyte_discharge > 0.12 {
                    Vec3::new(-0.18 * p.x, 1.0, -0.18 * p.z).normalize_or_zero()
                } else {
                    Vec3::new(-p.z * 0.45, 0.25, p.x * 0.45).normalize_or_zero()
                };
                self.force_density[id] += dir * cnid_gain;
            }
        }

        // Erythrocyte: Shear-driven hemoglobin tank-treading azimuthal circulation inside biconcave disc
        if morph.cell_type == CellType::Erythrocyte {
            let shear_gain = if morph.motility_active { 0.36 } else { 0.16 };
            for &(id, p) in &self.active_fluid_voxels {
                let swirl = Vec3::new(-p.z, 0.08 * (p.x * 0.7).sin(), p.x).normalize_or_zero();
                self.force_density[id] += swirl * shear_gain;
            }
        }

        // Specialized tissue, sensory, endocrine, prokaryotic, marine & egg lineages: physiological cytoplasmic circulation
        if matches!(
            morph.cell_type,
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
                | CellType::ReptileOvum
        ) {
            let mm_atp = atp_mm / (0.08 + atp_mm.max(0.0));
            let drive = 0.26 * mm_atp * if morph.motility_active { 1.65 } else { 0.92 };
            let phase = (morph.motility_time_s * 3.8).sin();
            for &(id, p) in &self.active_fluid_voxels {
                let dir = match morph.cell_type {
                    CellType::Photoreceptor => {
                        // Apical-basal rhodopsin-transport inner-segment loop
                        Vec3::new(-p.z * 0.40, 0.72 * (p.x * 0.45).cos(), p.x * 0.40).normalize_or_zero()
                    }
                    CellType::InnerEarHairCell => {
                        // Bidirectional vesicle traffic between cuticular plate (+Y) and basal ribbon synapse (-Y)
                        Vec3::new(-p.z * 0.38, 0.75 * (p.x * 0.5).cos(), p.x * 0.38).normalize_or_zero()
                    }
                    CellType::Cardiomyocyte => {
                        // Systolic contraction-relaxation longitudinal pumping along myofibrils
                        Vec3::new(-p.x * 0.55 * phase, p.y * 0.32 * phase, -p.z * 0.24 * phase)
                            .normalize_or_zero()
                    }
                    CellType::Spermatozoon => {
                        Vec3::new(0.45, -p.z * 0.4, p.y * 0.4).normalize_or_zero()
                    }
                    CellType::Hepatocyte => {
                        // Polarized sinusoidal (-Y) to bile canalicular (+Y) transcytosis
                        Vec3::new(-p.z * 0.28, 0.74 * (p.x * 0.32).cos(), p.x * 0.28).normalize_or_zero()
                    }
                    CellType::PancreaticBeta => {
                        let ex_boost = 0.25 + 1.15 * morph.cnidocyte_discharge;
                        Vec3::new(p.x, p.y * 0.75, p.z).normalize_or_zero() * ex_boost
                    }
                    CellType::Adipocyte => {
                        // Thin peripheral cortical cytosolic circulation hugging beneath membrane
                        Vec3::new(-p.z, 0.28 * (p.x * 0.4).sin(), p.x).normalize_or_zero()
                    }
                    CellType::Platelet => {
                        // Shear-induced cortical flow and OCS granule mobilization on activation
                        let act = 1.0 + 1.4 * morph.cnidocyte_discharge;
                        Vec3::new(-p.z, 0.16 * p.x, p.x).normalize_or_zero() * act
                    }
                    CellType::PlantGuardCell => {
                        // Turgor-coupled cortical cyclosis orbiting around central vacuole toward dorsal/ventral walls
                        Vec3::new(-p.z * 0.45, 0.65 * (p.x * 0.4).cos(), p.x * 0.45).normalize_or_zero()
                    }
                    CellType::Bacterium | CellType::Archaeon | CellType::Euglena => {
                        // Axial flagellar wake + counter-rotating internal helical swirl
                        Vec3::new(
                            if morph.motility_active { -0.45 } else { 0.0 },
                            -p.z * 0.65,
                            p.y * 0.65,
                        )
                        .normalize_or_zero()
                    }
                    CellType::Cyanobacterium => {
                        // Peripheral thylakoid lamellar streaming
                        Vec3::new(-p.z * 0.35, 0.42 * (p.x * 0.35).sin(), p.x * 0.35).normalize_or_zero()
                    }
                    CellType::MarineDiatom => {
                        // Longitudinal cytoplasmic shuttle along valve raphe fissure
                        Vec3::new(0.75 * (p.z * 0.4).cos(), -p.z * 0.22, p.x * 0.28).normalize_or_zero()
                    }
                    CellType::Dinoflagellate => {
                        // Cingulum-belt toroidal swirl matching transverse flagellar rotation
                        Vec3::new(-p.z * 0.85, 0.22 * (p.x * 0.5).sin(), p.x * 0.85).normalize_or_zero()
                    }
                    CellType::HumanOocyte => {
                        // Cortical F-actin cytoplasmic flow anchoring MII spindle + Ca2+ wave sweep
                        let ca_boost = 1.0 + 1.4 * morph.cnidocyte_discharge;
                        Vec3::new(-p.z * 0.72, -0.35 * morph.cnidocyte_discharge, p.x * 0.72)
                            .normalize_or_zero()
                            * ca_boost
                    }
                    CellType::ReptileOvum => {
                        // Sub-vitelline apical blastodisc fountain circulation above yolk pole
                        Vec3::new(-p.z * 0.75, 0.18 * (p.x * 0.45).cos(), p.x * 0.75)
                            .normalize_or_zero()
                    }
                    _ => Vec3::new(-p.z * 0.55, 0.35 * (p.x * 0.5).sin(), p.x * 0.55).normalize_or_zero(),
                };
                self.force_density[id] += dir * drive;
            }
        }
    }

    pub fn deposit_point_force_pn(&mut self, pos_um: Vec3, force_pn: Vec3) {
        let gx = (pos_um.x + self.half_extent_um) / self.dx_um;
        let gy = (pos_um.y + self.half_extent_um) / self.dx_um;
        let gz = (pos_um.z + self.half_extent_um) / self.dx_um;

        let n_max = (self.n - 2) as f32;
        if gx < 1.0 || gy < 1.0 || gz < 1.0 || gx >= n_max || gy >= n_max || gz >= n_max {
            return;
        }

        let i0 = gx.floor() as usize;
        let j0 = gy.floor() as usize;
        let k0 = gz.floor() as usize;
        let tx = gx - i0 as f32;
        let ty = gy - j0 as f32;
        let tz = gz - k0 as f32;

        let inv_vol = 1.0 / (self.dx_um * self.dx_um * self.dx_um);
        let density = force_pn * inv_vol;

        for di in 0..=1 {
            let wx = if di == 0 { 1.0 - tx } else { tx };
            for dj in 0..=1 {
                let wy = if dj == 0 { 1.0 - ty } else { ty };
                for dk in 0..=1 {
                    let wz = if dk == 0 { 1.0 - tz } else { tz };
                    let id = self.idx(i0 + di, j0 + dj, k0 + dk);
                    if self.fluid_mask[id] != 0 {
                        self.force_density[id] += density * (wx * wy * wz);
                    }
                }
            }
        }
    }

    pub fn solve_incompressible_stokes(
        &mut self,
        cell_type: CellType,
        base_viscosity_cp: f32,
        crowding_phi: f32,
    ) {
        let eta = effective_viscosity_pn_s_um2(base_viscosity_cp, crowding_phi).max(1.0e-4);
        let n = self.n;
        let dx = self.dx_um;
        let dx2 = dx * dx;

        self.prev_vel.copy_from_slice(&self.vel);
        for (u, &m) in self.vel.iter_mut().zip(self.fluid_mask.iter()) {
            if m == 0 {
                *u = Vec3::ZERO;
            }
        }

        if self.active_fluid_voxels.is_empty() {
            self.rebuild_active_voxels_from_mask();
        }

        let si = n * n;
        let sj = n;
        let inv_eta_dx2 = dx2 / eta;
        let omega_v = 1.25_f32;

        for _ in 0..5 {
            for &(id, _) in &self.active_fluid_voxels {
                let sum_nb = self.vel[id - si]
                    + self.vel[id + si]
                    + self.vel[id - sj]
                    + self.vel[id + sj]
                    + self.vel[id - 1]
                    + self.vel[id + 1];
                let gs = (sum_nb + self.force_density[id] * inv_eta_dx2) * (1.0 / 6.0);
                self.vel[id] = self.vel[id].lerp(gs, omega_v).clamp_length_max(3.5);
            }
        }

        let inv_2dx = 0.5 / dx;
        self.divergence.fill(0.0);
        for &(id, _) in &self.active_fluid_voxels {
            let dudx = (self.vel[id + si].x - self.vel[id - si].x) * inv_2dx;
            let dvdy = (self.vel[id + sj].y - self.vel[id - sj].y) * inv_2dx;
            let dwdz = (self.vel[id + 1].z - self.vel[id - 1].z) * inv_2dx;
            self.divergence[id] = dudx + dvdy + dwdz;
        }

        self.pressure.fill(0.0);
        let omega_p = 1.35_f32;
        for _ in 0..6 {
            for &(id, _) in &self.active_fluid_voxels {
                let sum_p = self.pressure[id - si]
                    + self.pressure[id + si]
                    + self.pressure[id - sj]
                    + self.pressure[id + sj]
                    + self.pressure[id - 1]
                    + self.pressure[id + 1];
                let gs = (sum_p - self.divergence[id] * dx2) * (1.0 / 6.0);
                let p_old = self.pressure[id];
                self.pressure[id] = p_old + omega_p * (gs - p_old);
            }
        }

        let mut sum_sq = 0.0_f32;
        let mut peak = 0.0_f32;
        let active_voxels = self.active_fluid_voxels.len();
        for &(id, _) in &self.active_fluid_voxels {
            let grad_p = Vec3::new(
                (self.pressure[id + si] - self.pressure[id - si]) * inv_2dx,
                (self.pressure[id + sj] - self.pressure[id - sj]) * inv_2dx,
                (self.pressure[id + 1] - self.pressure[id - 1]) * inv_2dx,
            );
            let raw_u = (self.vel[id] - grad_p).clamp_length_max(3.5);
            let u = self.prev_vel[id].lerp(raw_u, 0.14);
            self.vel[id] = u;
            let spd = u.length();
            sum_sq += spd * spd;
            if spd > peak {
                peak = spd;
            }
        }

        self.rms_speed_um_s = if active_voxels > 0 {
            (sum_sq / active_voxels as f32).sqrt()
        } else {
            0.0
        };
        self.peak_speed_um_s = peak;
        let char_len_m = cell_type.characteristic_length_um() * 1e-6;
        self.reynolds_number =
            (1000.0 * (self.rms_speed_um_s * 1e-6) * char_len_m) / eta.max(1e-5);
        self.field_version = self.field_version.wrapping_add(1);
    }

    pub fn sample_velocity(&self, pos_um: Vec3) -> Vec3 {
        let gx = (pos_um.x + self.half_extent_um) / self.dx_um;
        let gy = (pos_um.y + self.half_extent_um) / self.dx_um;
        let gz = (pos_um.z + self.half_extent_um) / self.dx_um;

        let max_idx = (self.n - 2) as f32;
        if gx < 0.0 || gy < 0.0 || gz < 0.0 || gx >= max_idx || gy >= max_idx || gz >= max_idx {
            return Vec3::ZERO;
        }

        let i0 = gx.floor() as usize;
        let j0 = gy.floor() as usize;
        let k0 = gz.floor() as usize;
        let tx = gx - i0 as f32;
        let ty = gy - j0 as f32;
        let tz = gz - k0 as f32;

        let c000 = self.vel[self.idx(i0, j0, k0)];
        let c100 = self.vel[self.idx(i0 + 1, j0, k0)];
        let c010 = self.vel[self.idx(i0, j0 + 1, k0)];
        let c110 = self.vel[self.idx(i0 + 1, j0 + 1, k0)];
        let c001 = self.vel[self.idx(i0, j0, k0 + 1)];
        let c101 = self.vel[self.idx(i0 + 1, j0, k0 + 1)];
        let c011 = self.vel[self.idx(i0, j0 + 1, k0 + 1)];
        let c111 = self.vel[self.idx(i0 + 1, j0 + 1, k0 + 1)];

        let c00 = c000.lerp(c100, tx);
        let c10 = c010.lerp(c110, tx);
        let c01 = c001.lerp(c101, tx);
        let c11 = c011.lerp(c111, tx);

        let c0 = c00.lerp(c10, ty);
        let c1 = c01.lerp(c11, ty);
        c0.lerp(c1, tz)
    }

    #[inline]
    pub fn is_fluid_voxel(&self, pos_um: Vec3) -> bool {
        let gx = ((pos_um.x + self.half_extent_um) / self.dx_um).round() as isize;
        let gy = ((pos_um.y + self.half_extent_um) / self.dx_um).round() as isize;
        let gz = ((pos_um.z + self.half_extent_um) / self.dx_um).round() as isize;
        let lim = self.n as isize;
        if gx <= 0 || gy <= 0 || gz <= 0 || gx >= lim - 1 || gy >= lim - 1 || gz >= lim - 1 {
            return false;
        }
        self.fluid_mask[self.idx(gx as usize, gy as usize, gz as usize)] != 0
    }

    pub fn trace_streamlines_into(
        &self,
        seeds: &[Vec3],
        steps: usize,
        step_dt: f32,
        out: &mut Vec<Vec<Vec3>>,
    ) -> usize {
        let mut write_idx = 0usize;
        for &seed in seeds {
            if !self.is_fluid_voxel(seed) {
                continue;
            }
            if out.len() <= write_idx {
                out.push(Vec::with_capacity(steps + 1));
            }
            let line = &mut out[write_idx];
            line.clear();
            let mut p = seed;
            line.push(p);
            for _ in 0..steps {
                let v1 = self.sample_velocity(p);
                if v1.length_squared() < 1e-6 {
                    break;
                }
                let mid = p + v1.normalize() * (step_dt * 0.5);
                if !self.is_fluid_voxel(mid) {
                    break;
                }
                let v2 = self.sample_velocity(mid);
                if v2.length_squared() < 1e-6 {
                    break;
                }
                let next_p = p + v2.normalize() * step_dt;
                if !self.is_fluid_voxel(next_p) {
                    break;
                }
                p = next_p;
                line.push(p);
            }
            if line.len() >= 3 {
                write_idx += 1;
            }
        }
        write_idx
    }

    pub fn trace_streamlines(&self, seeds: &[Vec3], steps: usize, step_dt: f32) -> Vec<Vec<Vec3>> {
        let mut out = Vec::with_capacity(seeds.len());
        let count = self.trace_streamlines_into(seeds, steps, step_dt, &mut out);
        out.truncate(count);
        out
    }
}
