//! Interactive 3D Embryogenesis & Cleavage Division Visualizer across all 6 classic
//! developmental cleavage strategies from Division 0 (1-cell fertilized zygote) up to
//! Division 16 (65,536 cells / blastula / blastocyst / blastoderm).

use crate::palette::{CellType, OrganelleKind};
use crate::renderer::{CalloutAnchor, GpuInstanceRaw, Scene3DFrame};
use egui::{Color32, CornerRadius, Frame, RichText, Stroke};
use glam::{Quat, Vec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CleavageStrategy {
    RadialHoloblastic,
    RotationalHoloblastic,
    SpiralHoloblastic,
    BilateralHoloblastic,
    DiscoidalMeroblastic,
    SuperficialMeroblastic,
}

impl CleavageStrategy {
    pub const ALL: [CleavageStrategy; 6] = [
        Self::RadialHoloblastic,
        Self::RotationalHoloblastic,
        Self::SpiralHoloblastic,
        Self::BilateralHoloblastic,
        Self::DiscoidalMeroblastic,
        Self::SuperficialMeroblastic,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::RadialHoloblastic => "Radial",
            Self::RotationalHoloblastic => "Rotational",
            Self::SpiralHoloblastic => "Spiral",
            Self::BilateralHoloblastic => "Bilateral",
            Self::DiscoidalMeroblastic => "Discoidal",
            Self::SuperficialMeroblastic => "Superficial",
        }
    }

    pub fn full_name(self) -> &'static str {
        match self {
            Self::RadialHoloblastic => "Radial Holoblastic (Echinoderm / Amphibian)",
            Self::RotationalHoloblastic => "Rotational Holoblastic (Human / Mammal)",
            Self::SpiralHoloblastic => "Spiral Holoblastic (Mollusk / Annelid)",
            Self::BilateralHoloblastic => "Bilateral Holoblastic (Tunicate / Ascidian)",
            Self::DiscoidalMeroblastic => "Discoidal Meroblastic (Reptile / Bird / Fish)",
            Self::SuperficialMeroblastic => "Superficial Meroblastic (Insect / Drosophila)",
        }
    }

    pub fn yolk_class(self) -> &'static str {
        match self {
            Self::RadialHoloblastic => "Isolecithal / Mesolecithal (Complete Cleavage)",
            Self::RotationalHoloblastic => "Isolecithal (~120 um Oocyte Inside Zona Pellucida)",
            Self::SpiralHoloblastic => "Isolecithal / Moderately Telolecithal (Complete)",
            Self::BilateralHoloblastic => "Isolecithal With Yellow Myoplasm Crescent",
            Self::DiscoidalMeroblastic => "Macrolecithal Telolecithal (Apical Blastodisc Only)",
            Self::SuperficialMeroblastic => "Centrolecithal (Syncytial Nuclei -> Cortical Rim)",
        }
    }

    pub fn symmetry_rule(self) -> &'static str {
        match self {
            Self::RadialHoloblastic => {
                "Spindle axes lie strictly parallel or perpendicular to the Animal-Vegetal (Y) axis, stacking blastomeres in aligned orthogonal columns around a hollow blastocoel."
            }
            Self::RotationalHoloblastic => {
                "First division is meridional; in the second cleavage one blastomere divides meridionally while its sister rotates 90 degrees to divide equatorially, followed by compaction into a Morula and Blastocyst (ICM + Trophectoderm)."
            }
            Self::SpiralHoloblastic => {
                "Mitotic spindles tilt at +/-45 degrees in alternating dextral and sinistral tiers so animal micromeres nestle into the furrows between vegetal macromeres."
            }
            Self::BilateralHoloblastic => {
                "The very first cleavage plane establishes the sagittal Left-Right mirror axis, bisecting the golden muscle-forming myoplasm crescent symmetrically across both embryo halves."
            }
            Self::DiscoidalMeroblastic => {
                "Dense golden lipovitellin yolk blocks full cytokinesis, restricting mitotic furrows to the flat apical cytoplasmic blastodisc cap before epiboly sweeps cells over the yolk."
            }
            Self::SuperficialMeroblastic => {
                "Karyokinesis repeats rapidly for 8 syncytial divisions without cell membranes; nuclei migrate radially to the yolk-free cortex in Divisions 9-10 before cellularizing into a blastoderm."
            }
        }
    }

    pub fn accent_rgb(self) -> [u8; 3] {
        match self {
            Self::RadialHoloblastic => [56, 189, 248],
            Self::RotationalHoloblastic => [244, 114, 182],
            Self::SpiralHoloblastic => [74, 222, 128],
            Self::BilateralHoloblastic => [250, 204, 21],
            Self::DiscoidalMeroblastic => [251, 146, 60],
            Self::SuperficialMeroblastic => [192, 132, 252],
        }
    }
}

pub struct EmbryoLabState {
    pub open: bool,
    pub strategy: CleavageStrategy,
    /// Continuous embryonic division index in `0.0..=16.0` (2^n cells for integer n).
    pub division_progress: f32,
    pub playing: bool,
    pub play_speed_div_per_sec: f32,
    pub cutaway_half: bool,
    pub show_symmetry_planes: bool,
    pub show_nuclei_and_spindles: bool,
    pub turntable_spin: bool,
    pub prev_left_panel: bool,
    pub prev_right_panel: bool,
}

impl Default for EmbryoLabState {
    fn default() -> Self {
        Self {
            open: false,
            strategy: CleavageStrategy::RadialHoloblastic,
            division_progress: 3.0,
            playing: false,
            play_speed_div_per_sec: 0.70,
            cutaway_half: true,
            show_symmetry_planes: true,
            show_nuclei_and_spindles: true,
            turntable_spin: false,
            prev_left_panel: !cfg!(target_os = "android"),
            prev_right_panel: true,
        }
    }
}

impl EmbryoLabState {
    pub fn current_division(&self) -> u32 {
        (self.division_progress.round() as i32).clamp(0, 16) as u32
    }

    pub fn exact_cell_count(&self) -> u32 {
        1u32 << self.current_division()
    }

    pub fn step_time(&mut self, dt_s: f32) {
        if !self.playing {
            return;
        }
        self.division_progress += dt_s.clamp(0.0, 0.1) * self.play_speed_div_per_sec;
        if self.division_progress >= 16.0 {
            self.division_progress = 16.0;
            self.playing = false;
        }
    }

    pub fn stage_label(&self) -> &'static str {
        let d = self.current_division();
        match (self.strategy, d) {
            (_, 0) => "Fertilized Zygote (1 Cell)",
            (_, 1) => "2-Cell Cleavage",
            (_, 2) => "4-Cell Cleavage",
            (_, 3) => "8-Cell Cleavage",
            (CleavageStrategy::RotationalHoloblastic, 4) => "16-Cell Compacted Morula",
            (CleavageStrategy::RotationalHoloblastic, 5) => "32-Cell Early Cavitation",
            (CleavageStrategy::RotationalHoloblastic, 6..=12) => "Cavitating Blastocyst (ICM + Trophectoderm)",
            (CleavageStrategy::RotationalHoloblastic, 13..=16) => "Zona-Hatched Expanded Blastocyst",
            (CleavageStrategy::DiscoidalMeroblastic, 4) => "16-Cell Blastodisc Cluster",
            (CleavageStrategy::DiscoidalMeroblastic, 5..=9) => "Multilayered Blastoderm & Subgerminal Cavity",
            (CleavageStrategy::DiscoidalMeroblastic, 10..=16) => "Epiboly Sheet Advancing Over Yolk",
            (CleavageStrategy::SuperficialMeroblastic, 4..=8) => "Syncytial Nuclear Mitosis Waves",
            (CleavageStrategy::SuperficialMeroblastic, 9..=10) => "Cortical Migration & Pole Cells",
            (CleavageStrategy::SuperficialMeroblastic, 11..=16) => "Cellular Blastoderm Epithelium",
            (CleavageStrategy::SpiralHoloblastic, 4) => "16-Cell Spiral Quartet Tiers",
            (CleavageStrategy::SpiralHoloblastic, 5..=16) => "Spiral Stereoblastula",
            (CleavageStrategy::BilateralHoloblastic, 4) => "16-Cell Mirrored Blastomeres + Myoplasm",
            (CleavageStrategy::BilateralHoloblastic, 5..=16) => "Bilaterally Symmetric Ascidian Blastula",
            (CleavageStrategy::RadialHoloblastic, 4) => "16-Cell Mesomere/Macromere/Micromere",
            (CleavageStrategy::RadialHoloblastic, 5..=11) => "Hollow Coeloblastula Around Blastocoel",
            (CleavageStrategy::RadialHoloblastic, 12..=16) => "Late Blastula -> Vegetal Gastrulation Plate",
            _ => "Cleaving Embryo",
        }
    }
}

pub enum EmbryoAction {
    None,
    Close,
    InspectEgg(CellType),
}

#[derive(Clone, Copy)]
struct BlastomereCell {
    pos: Vec3,
    radius: f32,
    color: [f32; 4],
    split_axis: Vec3,
    nuc_col: [f32; 4],
}

#[inline]
fn push_em_sphere(dst: &mut Vec<GpuInstanceRaw>, pos: Vec3, scale: Vec3, color: [f32; 4], rough: f32) {
    let model = glam::Mat4::from_scale_rotation_translation(scale, Quat::IDENTITY, pos);
    dst.push(GpuInstanceRaw {
        model_cols: model.to_cols_array_2d(),
        base_color: color,
        mat_params: [5.0, rough, 0.52, 0.0],
    });
}

#[inline]
fn push_em_capsule(dst: &mut Vec<GpuInstanceRaw>, p0: Vec3, p1: Vec3, radius: f32, color: [f32; 4]) {
    let diff = p1 - p0;
    let len = diff.length();
    if len < 1e-4 {
        return;
    }
    let dir = diff / len;
    let mid = 0.5 * (p0 + p1);
    let rot = Quat::from_rotation_arc(Vec3::Y, dir);
    let model = glam::Mat4::from_scale_rotation_translation(Vec3::new(radius, len * 0.5, radius), rot, mid);
    dst.push(GpuInstanceRaw {
        model_cols: model.to_cols_array_2d(),
        base_color: color,
        mat_params: [5.0, 0.24, 0.58, 0.0],
    });
}

#[inline]
fn push_em_ring(dst: &mut Vec<GpuInstanceRaw>, center: Vec3, normal: Vec3, ring_r: f32, tube_r: f32, segs: usize, color: [f32; 4]) {
    let n = normal.normalize_or_zero();
    let basis_u = if n.y.abs() < 0.9 {
        n.cross(Vec3::Y).normalize_or_zero()
    } else {
        n.cross(Vec3::X).normalize_or_zero()
    };
    let basis_v = n.cross(basis_u).normalize_or_zero();
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
        let p0 = center + (basis_u * a0.cos() + basis_v * a0.sin()) * ring_r;
        let p1 = center + (basis_u * a1.cos() + basis_v * a1.sin()) * ring_r;
        push_em_capsule(dst, p0, p1, tube_r, color);
    }
}

fn subdivide_radial(div: u32) -> Vec<BlastomereCell> {
    let animal_col = [0.42, 0.80, 0.98, 1.0];
    let veg_col = [0.96, 0.72, 0.34, 1.0];
    let micro_col = [0.84, 0.48, 0.94, 1.0];
    let nuc_col = [0.22, 0.28, 0.64, 1.0];
    let r_emb = 8.0_f32;

    if div == 0 {
        return vec![BlastomereCell {
            pos: Vec3::ZERO,
            radius: r_emb,
            color: animal_col,
            split_axis: Vec3::X,
            nuc_col,
        }];
    }
    if div == 1 {
        let off = 4.1_f32;
        return [-1.0_f32, 1.0]
            .into_iter()
            .map(|sx| BlastomereCell {
                pos: Vec3::new(sx * off, 0.0, 0.0),
                radius: 4.35,
                color: animal_col,
                split_axis: Vec3::Z,
                nuc_col,
            })
            .collect();
    }
    if div == 2 {
        let off = 3.55_f32;
        return [-1.0_f32, 1.0]
            .into_iter()
            .flat_map(|sx| {
                [-1.0_f32, 1.0].into_iter().map(move |sz| BlastomereCell {
                    pos: Vec3::new(sx * off, 0.0, sz * off),
                    radius: 3.70,
                    color: if sz > 0.0 { animal_col } else { [0.38, 0.74, 0.94, 1.0] },
                    split_axis: Vec3::Y,
                    nuc_col,
                })
            })
            .collect();
    }
    if div == 3 {
        let off_xz = 3.2_f32;
        let off_y = 3.15_f32;
        let mut out = Vec::with_capacity(8);
        for &sy in &[1.0_f32, -1.0] {
            for &sx in &[-1.0_f32, 1.0] {
                for &sz in &[-1.0_f32, 1.0] {
                    out.push(BlastomereCell {
                        pos: Vec3::new(sx * off_xz, sy * off_y, sz * off_xz),
                        radius: 2.85,
                        color: if sy > 0.0 { animal_col } else { veg_col },
                        split_axis: Vec3::X,
                        nuc_col,
                    });
                }
            }
        }
        return out;
    }
    if div == 4 {
        let mut out = Vec::with_capacity(16);
        // 8 animal mesomeres in 2x4 ring at y = +3.3
        for i in 0..8 {
            let a = i as f32 * std::f32::consts::TAU / 8.0;
            out.push(BlastomereCell {
                pos: Vec3::new(5.1 * a.cos(), 3.3, 5.1 * a.sin()),
                radius: 1.95,
                color: animal_col,
                split_axis: Vec3::Y,
                nuc_col,
            });
        }
        // 4 macromeres around y = -1.6
        for i in 0..4 {
            let a = (i as f32 + 0.5) * std::f32::consts::TAU / 4.0;
            out.push(BlastomereCell {
                pos: Vec3::new(4.2 * a.cos(), -1.6, 4.2 * a.sin()),
                radius: 2.55,
                color: veg_col,
                split_axis: Vec3::Y,
                nuc_col,
            });
        }
        // 4 small vegetal micromeres at bottom y = -5.6
        for i in 0..4 {
            let a = (i as f32 + 0.5) * std::f32::consts::TAU / 4.0;
            out.push(BlastomereCell {
                pos: Vec3::new(2.2 * a.cos(), -5.5, 2.2 * a.sin()),
                radius: 1.25,
                color: micro_col,
                split_axis: Vec3::X,
                nuc_col,
            });
        }
        return out;
    }

    // Divisions 5..=16: Coeloblastula sphere (capped visually <= 420 instances, gastrulation dimple at Div 12+)
    let count = ((1u32 << div) as usize).clamp(32, 420);
    let shell_r = 8.4 + ((div as f32 - 5.0) / 11.0) * 1.4;
    let cell_r = (shell_r * 2.25 / (count as f32).sqrt()).clamp(0.42, 1.55);
    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    let gastrula_indent = if div >= 12 { (div - 11) as f32 / 5.0 } else { 0.0 };
    (0..count)
        .map(|i| {
            let fy = 1.0 - 2.0 * (i as f32 + 0.5) / count as f32;
            let fr = (1.0 - fy * fy).max(0.0).sqrt();
            let th = i as f32 * golden;
            let mut p = Vec3::new(fr * th.cos(), fy, fr * th.sin()) * shell_r;
            if gastrula_indent > 0.0 && fy < -0.58 {
                let d_inv = ((-0.58 - fy) / 0.42).clamp(0.0, 1.0);
                p.y += gastrula_indent * 4.8 * d_inv;
                p.x *= 1.0 - 0.18 * gastrula_indent * d_inv;
                p.z *= 1.0 - 0.18 * gastrula_indent * d_inv;
            }
            let color = if fy > 0.1 {
                animal_col
            } else if fy > -0.6 {
                veg_col
            } else {
                micro_col
            };
            BlastomereCell {
                pos: p,
                radius: cell_r,
                color,
                split_axis: Vec3::Y,
                nuc_col,
            }
        })
        .collect()
}

fn subdivide_rotational(div: u32) -> Vec<BlastomereCell> {
    let te_col = [0.36, 0.84, 0.78, 1.0];
    let icm_col = [0.96, 0.48, 0.66, 1.0];
    let nuc_col = [0.22, 0.24, 0.58, 1.0];
    match div {
        0 => vec![BlastomereCell {
            pos: Vec3::ZERO,
            radius: 7.4,
            color: icm_col,
            split_axis: Vec3::X,
            nuc_col,
        }],
        1 => vec![
            BlastomereCell { pos: Vec3::new(-3.8, 0.0, 0.0), radius: 4.1, color: icm_col, split_axis: Vec3::Y, nuc_col },
            BlastomereCell { pos: Vec3::new(3.8, 0.0, 0.0), radius: 4.1, color: [0.46, 0.82, 0.94, 1.0], split_axis: Vec3::Z, nuc_col },
        ],
        2 => vec![
            // Left daughter divided meridionally along Y; right daughter rotated 90 deg along Z!
            BlastomereCell { pos: Vec3::new(-3.6, 3.2, 0.0), radius: 3.35, color: icm_col, split_axis: Vec3::Z, nuc_col },
            BlastomereCell { pos: Vec3::new(-3.6, -3.2, 0.0), radius: 3.35, color: icm_col, split_axis: Vec3::Z, nuc_col },
            BlastomereCell { pos: Vec3::new(3.6, 0.0, 3.2), radius: 3.35, color: te_col, split_axis: Vec3::Y, nuc_col },
            BlastomereCell { pos: Vec3::new(3.6, 0.0, -3.2), radius: 3.35, color: te_col, split_axis: Vec3::Y, nuc_col },
        ],
        3 => {
            // 8-cell starting compaction inward
            let pts = [
                (-3.3, 2.7, 2.2), (-3.3, 2.7, -2.2), (-3.3, -2.7, 2.2), (-3.3, -2.7, -2.2),
                (3.3, 2.2, 2.7), (3.3, 2.2, -2.7), (3.3, -2.2, 2.7), (3.3, -2.2, -2.7),
            ];
            pts.into_iter()
                .map(|(x, y, z)| BlastomereCell {
                    pos: Vec3::new(x, y, z),
                    radius: 2.55,
                    color: if x < 0.0 { icm_col } else { te_col },
                    split_axis: Vec3::X,
                    nuc_col,
                })
                .collect()
        }
        4 => {
            // 16-cell Morula: 12 outer Trophectoderm + 4 inner Inner Cell Mass
            let mut out = Vec::with_capacity(16);
            let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
            for i in 0..12 {
                let fy = 1.0 - 2.0 * (i as f32 + 0.5) / 12.0;
                let fr = (1.0 - fy * fy).max(0.0).sqrt();
                let th = i as f32 * golden;
                out.push(BlastomereCell {
                    pos: Vec3::new(fr * th.cos(), fy, fr * th.sin()) * 5.8,
                    radius: 2.05,
                    color: te_col,
                    split_axis: Vec3::Y,
                    nuc_col,
                });
            }
            for &(x, y, z) in &[(-1.6, 1.2, -1.0), (1.6, 1.2, 1.0), (0.0, -1.6, 1.2), (0.0, -1.4, -1.4)] {
                out.push(BlastomereCell {
                    pos: Vec3::new(x, y, z),
                    radius: 1.85,
                    color: icm_col,
                    split_axis: Vec3::X,
                    nuc_col,
                });
            }
            out
        }
        _ => {
            // Div 5..=16: Blastocyst with polarized ICM at +Y pole & outer Trophectoderm shell
            let n_te = ((1u32 << div) as usize).saturating_sub(18).clamp(24, 340);
            let expand = if div >= 13 { 1.15 } else { 1.0 };
            let r_te = 8.4 * expand;
            let cell_r = (r_te * 2.1 / (n_te as f32).sqrt()).clamp(0.45, 1.55);
            let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
            let mut out = Vec::with_capacity(n_te + 32);
            for i in 0..n_te {
                let fy = 1.0 - 2.0 * (i as f32 + 0.5) / n_te as f32;
                let fr = (1.0 - fy * fy).max(0.0).sqrt();
                let th = i as f32 * golden;
                out.push(BlastomereCell {
                    pos: Vec3::new(fr * th.cos(), fy, fr * th.sin()) * r_te,
                    radius: cell_r,
                    color: te_col,
                    split_axis: Vec3::Y,
                    nuc_col,
                });
            }
            let n_icm = if div == 5 { 10 } else { 28 };
            for i in 0..n_icm {
                let fy = 0.25 + 0.72 * ((i as f32 + 0.5) / n_icm as f32);
                let fr = (1.0 - fy * fy).max(0.0).sqrt();
                let th = i as f32 * golden * 1.4;
                let rad_in = r_te * (0.42 + 0.26 * ((i % 3) as f32 / 2.0));
                out.push(BlastomereCell {
                    pos: Vec3::new(fr * th.cos() * rad_in, fy * r_te * 0.72, fr * th.sin() * rad_in),
                    radius: (cell_r * 1.35).clamp(0.75, 1.55),
                    color: icm_col,
                    split_axis: Vec3::X,
                    nuc_col,
                });
            }
            out
        }
    }
}

fn subdivide_spiral(div: u32) -> Vec<BlastomereCell> {
    let c_mac = [0.28, 0.78, 0.58, 1.0];
    let c_mic1 = [0.44, 0.90, 0.94, 1.0];
    let c_mic2 = [0.96, 0.76, 0.36, 1.0];
    let nuc_col = [0.22, 0.30, 0.62, 1.0];
    match div {
        0 => vec![BlastomereCell { pos: Vec3::ZERO, radius: 7.8, color: c_mac, split_axis: Vec3::new(0.7, 0.0, 0.7).normalize(), nuc_col }],
        1 => vec![
            BlastomereCell { pos: Vec3::new(-3.8, 0.0, 0.6), radius: 4.2, color: c_mac, split_axis: Vec3::new(-0.6, 0.4, 0.7).normalize(), nuc_col },
            BlastomereCell { pos: Vec3::new(3.8, 0.0, -0.6), radius: 4.2, color: c_mac, split_axis: Vec3::new(0.6, 0.4, -0.7).normalize(), nuc_col },
        ],
        2 => {
            let mut out = Vec::with_capacity(4);
            for i in 0..4 {
                let a = i as f32 * std::f32::consts::FRAC_PI_2 + 0.25;
                out.push(BlastomereCell {
                    pos: Vec3::new(4.2 * a.cos(), if i % 2 == 0 { 0.4 } else { -0.4 }, 4.2 * a.sin()),
                    radius: 3.45,
                    color: c_mac,
                    split_axis: Vec3::new(-a.sin() * 0.55, 0.80, a.cos() * 0.55).normalize(),
                    nuc_col,
                });
            }
            out
        }
        3 => {
            let mut out = Vec::with_capacity(8);
            for i in 0..4 {
                let a = i as f32 * std::f32::consts::FRAC_PI_2;
                out.push(BlastomereCell {
                    pos: Vec3::new(4.3 * a.cos(), -2.0, 4.3 * a.sin()),
                    radius: 3.15,
                    color: c_mac,
                    split_axis: Vec3::Y,
                    nuc_col,
                });
                // 45-degree dextral twist into grooves between macromeres
                let a_mic = a + std::f32::consts::FRAC_PI_4;
                out.push(BlastomereCell {
                    pos: Vec3::new(3.5 * a_mic.cos(), 2.9, 3.5 * a_mic.sin()),
                    radius: 2.15,
                    color: c_mic1,
                    split_axis: Vec3::new(-a_mic.sin(), 0.7, a_mic.cos()).normalize(),
                    nuc_col,
                });
            }
            out
        }
        4 => {
            let mut out = Vec::with_capacity(16);
            for i in 0..4 {
                let a = i as f32 * std::f32::consts::FRAC_PI_2;
                out.push(BlastomereCell { pos: Vec3::new(4.5 * a.cos(), -3.0, 4.5 * a.sin()), radius: 2.95, color: c_mac, split_axis: Vec3::Y, nuc_col });
                let a1 = a + std::f32::consts::FRAC_PI_4;
                out.push(BlastomereCell { pos: Vec3::new(4.2 * a1.cos(), 0.8, 4.2 * a1.sin()), radius: 1.95, color: c_mic1, split_axis: Vec3::Y, nuc_col });
                let a2 = a;
                out.push(BlastomereCell { pos: Vec3::new(3.1 * a2.cos(), 3.6, 3.1 * a2.sin()), radius: 1.55, color: c_mic2, split_axis: Vec3::Y, nuc_col });
                let a3 = a - std::f32::consts::FRAC_PI_4;
                out.push(BlastomereCell { pos: Vec3::new(1.8 * a3.cos(), 5.8, 1.8 * a3.sin()), radius: 1.25, color: [0.94, 0.56, 0.84, 1.0], split_axis: Vec3::Y, nuc_col });
            }
            out
        }
        _ => {
            let count = ((1u32 << div) as usize).clamp(32, 420);
            let r_emb = 8.4;
            let cell_r = (r_emb * 2.15 / (count as f32).sqrt()).clamp(0.45, 1.50);
            let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
            (0..count)
                .map(|i| {
                    let fy = 1.0 - 2.0 * (i as f32 + 0.5) / count as f32;
                    let fr = (1.0 - fy * fy).max(0.0).sqrt();
                    let spiral_phase = fy * 2.4;
                    let th = i as f32 * golden + spiral_phase;
                    let color = match ((fy + 1.0) * 2.2) as usize % 4 {
                        0 => c_mac,
                        1 => c_mic1,
                        2 => c_mic2,
                        _ => [0.94, 0.56, 0.84, 1.0],
                    };
                    BlastomereCell {
                        pos: Vec3::new(fr * th.cos(), fy, fr * th.sin()) * r_emb,
                        radius: cell_r,
                        color,
                        split_axis: Vec3::Y,
                        nuc_col,
                    }
                })
                .collect()
        }
    }
}

fn subdivide_bilateral(div: u32) -> Vec<BlastomereCell> {
    let ecto_col = [0.46, 0.84, 0.96, 1.0];
    let myoplasm_col = [0.98, 0.82, 0.18, 1.0];
    let endo_col = [0.94, 0.52, 0.58, 1.0];
    let nuc_col = [0.22, 0.28, 0.62, 1.0];
    match div {
        0 => vec![BlastomereCell { pos: Vec3::ZERO, radius: 7.8, color: ecto_col, split_axis: Vec3::X, nuc_col }],
        1 => vec![
            BlastomereCell { pos: Vec3::new(-4.0, 0.0, 0.0), radius: 4.3, color: myoplasm_col, split_axis: Vec3::Z, nuc_col },
            BlastomereCell { pos: Vec3::new(4.0, 0.0, 0.0), radius: 4.3, color: myoplasm_col, split_axis: Vec3::Z, nuc_col },
        ],
        2 => vec![
            BlastomereCell { pos: Vec3::new(-3.6, 0.3, 3.3), radius: 3.45, color: ecto_col, split_axis: Vec3::Y, nuc_col },
            BlastomereCell { pos: Vec3::new(3.6, 0.3, 3.3), radius: 3.45, color: ecto_col, split_axis: Vec3::Y, nuc_col },
            BlastomereCell { pos: Vec3::new(-3.6, -0.3, -3.3), radius: 3.45, color: myoplasm_col, split_axis: Vec3::Y, nuc_col },
            BlastomereCell { pos: Vec3::new(3.6, -0.3, -3.3), radius: 3.45, color: myoplasm_col, split_axis: Vec3::Y, nuc_col },
        ],
        3 | 4 => {
            let mut out = Vec::with_capacity(16);
            let pairs = if div == 3 {
                vec![
                    (2.8, 3.0, 2.8, ecto_col, 2.5),
                    (2.8, 3.0, -2.8, ecto_col, 2.5),
                    (2.8, -3.0, 2.8, endo_col, 2.7),
                    (2.8, -3.0, -2.8, myoplasm_col, 2.7),
                ]
            } else {
                vec![
                    (2.2, 4.6, 2.4, ecto_col, 1.75),
                    (5.2, 2.4, 2.0, ecto_col, 1.75),
                    (2.2, 4.6, -2.4, ecto_col, 1.75),
                    (5.2, 2.4, -2.0, myoplasm_col, 1.75),
                    (2.4, -2.8, 2.8, endo_col, 2.05),
                    (5.4, -2.0, 1.8, endo_col, 1.95),
                    (2.4, -2.8, -2.8, myoplasm_col, 2.05),
                    (5.4, -2.0, -1.8, myoplasm_col, 1.95),
                ]
            };
            for (x, y, z, col, rad) in pairs {
                out.push(BlastomereCell { pos: Vec3::new(-x, y, z), radius: rad, color: col, split_axis: Vec3::Y, nuc_col });
                out.push(BlastomereCell { pos: Vec3::new(x, y, z), radius: rad, color: col, split_axis: Vec3::Y, nuc_col });
            }
            out
        }
        _ => {
            let half_n = ((1u32 << div) as usize / 2).clamp(16, 200);
            let r_emb = 8.4;
            let cell_r = (r_emb * 2.15 / ((half_n * 2) as f32).sqrt()).clamp(0.45, 1.50);
            let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
            let mut out = Vec::with_capacity(half_n * 2);
            for i in 0..half_n {
                let fy = 1.0 - 2.0 * (i as f32 + 0.5) / half_n as f32;
                let fr = (1.0 - fy * fy).max(0.0).sqrt();
                let th = (i as f32 * golden).rem_euclid(std::f32::consts::PI) - std::f32::consts::FRAC_PI_2;
                let x_abs = (fr * th.cos()).abs() * r_emb + 0.45;
                let z = fr * th.sin() * r_emb;
                let y = fy * r_emb;
                let col = if fy < -0.1 && z < 0.0 {
                    myoplasm_col
                } else if fy < 0.0 {
                    endo_col
                } else {
                    ecto_col
                };
                out.push(BlastomereCell { pos: Vec3::new(-x_abs, y, z), radius: cell_r, color: col, split_axis: Vec3::Y, nuc_col });
                out.push(BlastomereCell { pos: Vec3::new(x_abs, y, z), radius: cell_r, color: col, split_axis: Vec3::Y, nuc_col });
            }
            out
        }
    }
}

fn subdivide_discoidal_cap(div: u32) -> Vec<BlastomereCell> {
    let disc_col = [0.96, 0.92, 0.78, 1.0];
    let epi_col = [0.44, 0.88, 0.92, 1.0];
    let nuc_col = [0.36, 0.30, 0.74, 1.0];
    let cap_y = 7.45_f32;
    if div == 0 {
        return vec![BlastomereCell { pos: Vec3::new(0.0, cap_y, 0.0), radius: 2.35, color: disc_col, split_axis: Vec3::X, nuc_col }];
    }
    if div <= 4 {
        let count = 1usize << div;
        let ring_r = if div <= 1 { 1.4 } else { 2.55 };
        let rad = match div {
            1 => 1.65,
            2 => 1.35,
            3 => 1.05,
            _ => 0.82,
        };
        if div == 4 {
            // 16-cell: 4 central + 12 outer marginal blastomeres in the apical blastodisc
            let mut out = Vec::with_capacity(16);
            for i in 0..4 {
                let a = i as f32 * std::f32::consts::FRAC_PI_2 + 0.3;
                out.push(BlastomereCell { pos: Vec3::new(1.15 * a.cos(), cap_y + 0.15, 1.15 * a.sin()), radius: 0.85, color: epi_col, split_axis: Vec3::X, nuc_col });
            }
            for i in 0..12 {
                let a = i as f32 * std::f32::consts::TAU / 12.0;
                out.push(BlastomereCell { pos: Vec3::new(3.2 * a.cos(), cap_y - 0.35, 3.2 * a.sin()), radius: 0.80, color: disc_col, split_axis: Vec3::Z, nuc_col });
            }
            return out;
        }
        return (0..count)
            .map(|i| {
                let a = i as f32 * std::f32::consts::TAU / count as f32;
                BlastomereCell {
                    pos: Vec3::new(ring_r * a.cos(), cap_y, ring_r * a.sin()),
                    radius: rad,
                    color: if i < count / 2 { epi_col } else { disc_col },
                    split_axis: Vec3::Z,
                    nuc_col,
                }
            })
            .collect();
    }
    // Div 5..=16: Blastoderm spreading in Epiboly cap over upper hemisphere of giant yolk (r=8.4 centered at y=-1.6)
    let count = ((1u32 << div) as usize).clamp(32, 360);
    let epiboly_max_theta = (0.58 + 1.52 * ((div as f32 - 5.0) / 11.0)).clamp(0.58, 2.25);
    let yolk_c = Vec3::new(0.0, -1.6, 0.0);
    let shell_r = 8.95_f32;
    let cell_r = (3.4 / (count as f32).sqrt()).clamp(0.32, 0.72);
    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    (0..count)
        .map(|i| {
            let frac = (i as f32 + 0.5) / count as f32;
            let theta = epiboly_max_theta * frac.sqrt();
            let phi = i as f32 * golden;
            let dir = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
            let pos = yolk_c + dir * shell_r;
            BlastomereCell {
                pos,
                radius: cell_r,
                color: if theta < epiboly_max_theta * 0.55 { epi_col } else { disc_col },
                split_axis: Vec3::Y,
                nuc_col,
            }
        })
        .collect()
}

/// Builds a 3D `Scene3DFrame` for the active Embryo cleavage strategy & division progress (`0..=16`).
pub fn assemble_embryo_scene_3d(state: &EmbryoLabState, out: &mut Scene3DFrame) {
    out.clear();
    let div = state.current_division();
    let frac = state.division_progress.fract();
    let cutaway = state.cutaway_half;
    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());

    // Rotational Embryo keeps an outer translucent Zona Pellucida until blastocyst hatching (Div 13+)
    if state.strategy == CleavageStrategy::RotationalHoloblastic {
        let zp_col = if div >= 13 { [0.68, 0.90, 0.96, 0.10] } else { [0.98, 0.88, 0.68, 0.16] };
        push_em_sphere(&mut out.translucent_spheres, Vec3::ZERO, Vec3::splat(9.8), zp_col, 0.44);
        if (6..=16).contains(&div) {
            // Cyan Blastocoel cavity inside the blastocyst
            push_em_sphere(&mut out.translucent_spheres, Vec3::new(0.0, -1.6, 0.0), Vec3::splat(5.8), [0.32, 0.84, 0.96, 0.24], 0.36);
        }
    } else if state.strategy == CleavageStrategy::RadialHoloblastic && div >= 5 {
        push_em_sphere(&mut out.translucent_spheres, Vec3::ZERO, Vec3::splat(6.2), [0.34, 0.82, 0.98, 0.22], 0.36);
    }

    if state.strategy == CleavageStrategy::DiscoidalMeroblastic {
        // Giant Macrolecithal Gold Yolk Sphere + inner white-yolk Latebra core visible in Cutaway
        let yolk_c = Vec3::new(0.0, -1.6, 0.0);
        push_em_sphere(
            &mut out.translucent_spheres,
            yolk_c,
            Vec3::splat(8.4),
            [0.96, 0.72, 0.20, if cutaway { 0.50 } else { 0.86 }],
            0.36,
        );
        push_em_sphere(&mut out.opaque_spheres, yolk_c, Vec3::splat(2.3), [0.98, 0.95, 0.76, 1.0], 0.38);
        push_em_capsule(&mut out.opaque_capsules, yolk_c, Vec3::new(0.0, 6.6, 0.0), 0.72, [0.98, 0.94, 0.74, 1.0]);

        let cells = subdivide_discoidal_cap(div);
        for c in &cells {
            if cutaway && div >= 3 && c.pos.z > 0.35 {
                continue;
            }
            push_em_sphere(&mut out.opaque_spheres, c.pos, Vec3::new(c.radius, c.radius * 0.76, c.radius), c.color, 0.26);
            if state.show_nuclei_and_spindles && div <= 5 {
                push_em_sphere(&mut out.opaque_spheres, c.pos + Vec3::new(0.0, 0.1, 0.0), Vec3::splat(c.radius * 0.36), c.nuc_col, 0.28);
            }
        }
    } else if state.strategy == CleavageStrategy::SuperficialMeroblastic {
        // Centrolecithal Prolate Egg (11.2 x 5.4 x 5.4) with translucent golden yolk & dividing syncytial nuclei -> cortical cellular blastoderm
        push_em_sphere(&mut out.translucent_spheres, Vec3::ZERO, Vec3::new(11.2, 5.4, 5.4), [0.94, 0.76, 0.30, 0.22], 0.42);
        let n_nuc = ((1u32 << div) as usize).clamp(1, 360);
        let cortical_t = if div < 8 {
            0.0
        } else if div == 8 {
            0.35
        } else if div == 9 {
            0.78
        } else {
            1.0
        };
        let cellular = div >= 11;
        for i in 0..n_nuc {
            let fy = 1.0 - 2.0 * (i as f32 + 0.5) / n_nuc as f32;
            let fr = (1.0 - fy * fy).max(0.0).sqrt();
            let th = i as f32 * golden;
            let inner_rad = 0.28 + 0.38 * ((i as f32 * 1.7).sin().abs());
            let frac_r = inner_rad + (0.94 - inner_rad) * cortical_t;
            let p = Vec3::new(
                if n_nuc == 1 { -1.8 } else { 10.6 * fy * (0.42 + 0.58 * cortical_t) },
                4.9 * fr * th.sin() * frac_r,
                4.9 * fr * th.cos() * frac_r,
            );
            if cutaway && p.z > 0.35 {
                continue;
            }
            if cellular {
                let rad = (3.6 / (n_nuc as f32).sqrt()).clamp(0.32, 0.85);
                push_em_sphere(&mut out.opaque_spheres, p, Vec3::splat(rad), [0.46, 0.86, 0.96, 0.96], 0.28);
            } else {
                let nr = if n_nuc <= 8 { 0.85 } else if n_nuc <= 32 { 0.56 } else { 0.34 };
                push_em_sphere(&mut out.opaque_spheres, p, Vec3::splat(nr), [0.84, 0.46, 0.96, 1.0], 0.22);
                if state.show_nuclei_and_spindles && n_nuc <= 32 {
                    push_em_capsule(&mut out.opaque_capsules, p - Vec3::X * nr * 1.6, p + Vec3::X * nr * 1.6, 0.08, [0.48, 0.92, 0.96, 1.0]);
                }
            }
        }
        // Posterior Pole Cells (germline primordia) at +X end from Div 9+
        if div >= 9 {
            for pc in 0..8usize {
                let a = pc as f32 * golden;
                let pp = Vec3::new(10.5, 1.1 * a.cos(), 1.1 * a.sin());
                if !cutaway || pp.z <= 0.35 {
                    push_em_sphere(&mut out.opaque_spheres, pp, Vec3::splat(0.45), [0.98, 0.84, 0.26, 1.0], 0.24);
                }
            }
        }
    } else {
        let cells = match state.strategy {
            CleavageStrategy::RadialHoloblastic => subdivide_radial(div),
            CleavageStrategy::RotationalHoloblastic => subdivide_rotational(div),
            CleavageStrategy::SpiralHoloblastic => subdivide_spiral(div),
            CleavageStrategy::BilateralHoloblastic => subdivide_bilateral(div),
            _ => Vec::new(),
        };
        for c in &cells {
            if cutaway && div >= 1 && c.pos.z > 0.35 {
                // Keep 2-cell/4-cell visible clearly even when cutaway is on by letting equatorial X cells remain
                if div >= 3 || c.pos.z > 2.2 {
                    continue;
                }
            }
            push_em_sphere(&mut out.translucent_spheres, c.pos, Vec3::splat(c.radius), [c.color[0], c.color[1], c.color[2], 0.86], 0.28);
            if state.show_nuclei_and_spindles && div <= 5 {
                let nuc_r = (c.radius * 0.34).clamp(0.24, 1.75);
                push_em_sphere(&mut out.opaque_spheres, c.pos, Vec3::splat(nuc_r), c.nuc_col, 0.26);
                if frac > 0.15 && frac < 0.85 {
                    let s0 = c.pos - c.split_axis * (c.radius * 0.58);
                    let s1 = c.pos + c.split_axis * (c.radius * 0.58);
                    push_em_capsule(&mut out.opaque_capsules, s0, s1, 0.08, [0.46, 0.94, 0.88, 1.0]);
                }
            }
        }
    }

    // Symmetry & Cleavage Plane Guides
    if state.show_symmetry_planes {
        let g_col = [0.98, 0.86, 0.36, 0.95];
        match state.strategy {
            CleavageStrategy::RadialHoloblastic => {
                push_em_ring(&mut out.opaque_capsules, Vec3::ZERO, Vec3::Y, 10.6, 0.08, 36, g_col);
                push_em_ring(&mut out.opaque_capsules, Vec3::ZERO, Vec3::Z, 10.6, 0.08, 36, [0.46, 0.88, 0.98, 0.90]);
            }
            CleavageStrategy::RotationalHoloblastic => {
                push_em_ring(&mut out.opaque_capsules, Vec3::new(-3.6, 0.0, 0.0), Vec3::Y, 5.2, 0.09, 28, [0.96, 0.48, 0.72, 0.95]);
                push_em_ring(&mut out.opaque_capsules, Vec3::new(3.6, 0.0, 0.0), Vec3::Z, 5.2, 0.09, 28, [0.38, 0.88, 0.82, 0.95]);
            }
            CleavageStrategy::SpiralHoloblastic => {
                let mut prev = Vec3::new(9.2, -5.0, 0.0);
                for s_i in 1..=28usize {
                    let t = s_i as f32 / 28.0;
                    let ang = t * std::f32::consts::TAU * 1.5;
                    let next = Vec3::new(9.2 * ang.cos(), -5.0 + 10.0 * t, 9.2 * ang.sin());
                    push_em_capsule(&mut out.opaque_capsules, prev, next, 0.09, [0.48, 0.94, 0.62, 0.95]);
                    prev = next;
                }
            }
            CleavageStrategy::BilateralHoloblastic => {
                // Sagittal X = 0 Mirror Symmetry Ring
                push_em_ring(&mut out.opaque_capsules, Vec3::ZERO, Vec3::X, 10.8, 0.11, 40, [0.98, 0.84, 0.22, 1.0]);
            }
            CleavageStrategy::DiscoidalMeroblastic => {
                push_em_ring(&mut out.opaque_capsules, Vec3::new(0.0, 7.2, 0.0), Vec3::Y, 5.2, 0.10, 32, [0.98, 0.68, 0.28, 1.0]);
            }
            CleavageStrategy::SuperficialMeroblastic => {
                for a_i in 0..6usize {
                    let a = a_i as f32 * std::f32::consts::TAU / 6.0;
                    let p0 = Vec3::new(0.0, 1.2 * a.sin(), 1.2 * a.cos());
                    let p1 = Vec3::new(0.0, 4.8 * a.sin(), 4.8 * a.cos());
                    push_em_capsule(&mut out.opaque_capsules, p0, p1, 0.09, [0.84, 0.56, 0.98, 0.95]);
                }
            }
        }
    }

    // Informative 3D Callouts
    out.callouts.push(CalloutAnchor {
        kind: OrganelleKind::NucleusEnvelope,
        world_pos: Vec3::new(0.0, 9.6, 0.0),
        label: match state.strategy {
            CleavageStrategy::DiscoidalMeroblastic => "Apical Blastodisc (Animal Pole)",
            CleavageStrategy::SuperficialMeroblastic => "Syncytial / Cortical Blastoderm",
            _ => "Animal Pole Blastomeres",
        },
    });
    if state.strategy == CleavageStrategy::DiscoidalMeroblastic {
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::LipidDropletErgosterol,
            world_pos: Vec3::new(0.0, -5.0, 0.0),
            label: "Uncleaved Macrolecithal Yolk & Latebra",
        });
    } else if state.strategy == CleavageStrategy::BilateralHoloblastic {
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::ActomyosinCortex,
            world_pos: Vec3::new(0.0, -2.5, -5.8),
            label: "Mirrored Yellow Myoplasm Crescent",
        });
    } else if state.strategy == CleavageStrategy::RotationalHoloblastic && div >= 6 {
        out.callouts.push(CalloutAnchor {
            kind: OrganelleKind::Mitochondrion,
            world_pos: Vec3::new(0.0, 4.5, 0.0),
            label: "Inner Cell Mass (Embryoblast)",
        });
    }
}

const COL_BG: Color32 = Color32::from_rgb(12, 18, 30);
const COL_ACCENT: Color32 = Color32::from_rgb(56, 189, 248);
const COL_TEXT: Color32 = Color32::from_rgb(232, 240, 250);
const COL_MUTED: Color32 = Color32::from_rgb(172, 192, 214);

pub fn draw_embryo_overlay(ctx: &egui::Context, state: &mut EmbryoLabState) -> EmbryoAction {
    let mut action = EmbryoAction::None;
    let frame = Frame::NONE
        .fill(COL_BG)
        .stroke(Stroke::new(1.5_f32, Color32::from_rgb(72, 118, 178)))
        .inner_margin(12);

    let screen_w = ctx.screen_rect().width();
    let narrow = screen_w < 920.0;
    let panel_w = if narrow { (screen_w * 0.44).clamp(250.0, 325.0) } else { 355.0 };

    egui::SidePanel::left("embryo_lab_panel")
        .resizable(false)
        .exact_width(panel_w)
        .frame(frame)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("EMBRYO CLEAVAGE (DIV 0..16)")
                        .size(15.5)
                        .strong()
                        .color(COL_ACCENT),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Back to Cells").strong().color(Color32::WHITE))
                                .fill(Color32::from_rgb(36, 72, 116))
                                .corner_radius(CornerRadius::same(6)),
                        )
                        .clicked()
                    {
                        action = EmbryoAction::Close;
                    }
                });
            });
            ui.separator();

            egui::ScrollArea::vertical()
                .id_salt("embryo_panel_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.label(RichText::new("1. DIVISION STRATEGY (6 SYMMETRIES)").size(11.5).strong().color(COL_MUTED));
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        for strat in CleavageStrategy::ALL {
                            let active = state.strategy == strat;
                            let [ar, ag, ab] = strat.accent_rgb();
                            let accent = Color32::from_rgb(ar, ag, ab);
                            let btn = egui::Button::new(
                                RichText::new(strat.title()).strong().color(Color32::WHITE),
                            )
                            .fill(if active {
                                Color32::from_rgb(28, 78, 130)
                            } else {
                                Color32::from_rgb(24, 36, 58)
                            })
                            .stroke(Stroke::new(if active { 2.0_f32 } else { 1.2_f32 }, accent))
                            .corner_radius(CornerRadius::same(7));
                            if ui.add(btn).on_hover_text(strat.full_name()).clicked() {
                                state.strategy = strat;
                            }
                        }
                    });

                    ui.add_space(8.0);
                    let div = state.current_division();
                    let cells = state.exact_cell_count();
                    let [sr, sg, sb] = state.strategy.accent_rgb();
                    let s_col = Color32::from_rgb(sr, sg, sb);

                    Frame::group(ui.style())
                        .fill(Color32::from_rgb(18, 28, 48))
                        .stroke(Stroke::new(1.2_f32, s_col))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(8)
                        .show(ui, |ui| {
                            ui.label(RichText::new(state.strategy.full_name()).strong().color(s_col));
                            ui.label(
                                RichText::new(format!("Division {div} / 16   ·   {cells} Cells"))
                                    .size(16.0)
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                            ui.small(RichText::new(state.stage_label()).color(Color32::from_rgb(156, 232, 200)));
                        });

                    ui.add_space(6.0);
                    ui.label(RichText::new("2. CLEAVAGE TIMELINE (0 TO 16 DIVISIONS)").size(11.5).strong().color(COL_MUTED));
                    ui.add(
                        egui::Slider::new(&mut state.division_progress, 0.0..=16.0)
                            .step_by(0.25)
                            .text("Divisions"),
                    );

                    ui.horizontal_wrapped(|ui| {
                        let play_btn = egui::Button::new(
                            RichText::new(if state.playing { "Pause" } else { "Play 0->16" })
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(if state.playing {
                            Color32::from_rgb(164, 58, 72)
                        } else {
                            Color32::from_rgb(24, 118, 92)
                        });
                        if ui.add(play_btn).clicked() {
                            if !state.playing && state.division_progress >= 15.95 {
                                state.division_progress = 0.0;
                            }
                            state.playing = !state.playing;
                        }
                        if ui.button("-1 Div").clicked() {
                            state.playing = false;
                            state.division_progress = (state.division_progress.floor() - 1.0).clamp(0.0, 16.0);
                        }
                        if ui.button("+1 Div").clicked() {
                            state.playing = false;
                            state.division_progress = (state.division_progress.floor() + 1.0).clamp(0.0, 16.0);
                        }
                        if ui.button("Reset (1)").clicked() {
                            state.playing = false;
                            state.division_progress = 0.0;
                        }
                    });

                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        for (lbl, target) in [
                            ("1", 0.0_f32),
                            ("2", 1.0),
                            ("4", 2.0),
                            ("8", 3.0),
                            ("16", 4.0),
                            ("256 (Div 8)", 8.0),
                            ("4k (Div 12)", 12.0),
                            ("65k (Div 16)", 16.0),
                        ] {
                            if ui.selectable_label((state.division_progress - target).abs() < 0.4, lbl).clicked() {
                                state.playing = false;
                                state.division_progress = target;
                            }
                        }
                    });

                    ui.add_space(8.0);
                    ui.label(RichText::new("3. 3D VISUALIZATION & GUIDES").size(11.5).strong().color(COL_MUTED));
                    ui.checkbox(&mut state.cutaway_half, "Cutaway Half-Section (Expose Interior)");
                    ui.checkbox(&mut state.show_symmetry_planes, "Cleavage Plane & Symmetry Guides");
                    ui.checkbox(&mut state.show_nuclei_and_spindles, "Nuclei & Mitotic Spindles (Div 0-5)");
                    ui.checkbox(&mut state.turntable_spin, "Slow 3D Turntable Rotation");

                    ui.add_space(8.0);
                    Frame::group(ui.style())
                        .fill(Color32::from_rgb(16, 26, 44))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(8)
                        .show(ui, |ui| {
                            ui.label(RichText::new("DEVELOPMENTAL MECHANISM").size(11.5).strong().color(COL_ACCENT));
                            ui.small(RichText::new(state.strategy.yolk_class()).color(Color32::from_rgb(245, 204, 108)));
                            ui.add(egui::Label::new(RichText::new(state.strategy.symmetry_rule()).size(12.0).color(COL_TEXT)).wrap());
                        });

                    ui.add_space(8.0);
                    ui.label(RichText::new("4. COMPARE SOURCE GAMETES").size(11.5).strong().color(COL_MUTED));
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Inspect Human Egg").clicked() {
                            action = EmbryoAction::InspectEgg(CellType::HumanOocyte);
                        }
                        if ui.button("Inspect Reptile Egg").clicked() {
                            action = EmbryoAction::InspectEgg(CellType::ReptileOvum);
                        }
                    });
                });
        });

    action
}
