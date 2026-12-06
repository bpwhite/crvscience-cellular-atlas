//! 3D structural & mobile intracellular organelle representations across Animal, Plant, and Fungal Budding Yeast.

use crate::cell_cycle::CycleMorphology;
use crate::palette::{CellType, ImmuneCellSubtype, OrganelleKind};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

pub fn cell_transverse_radius_at_x(
    x_um: f32,
    half_axis_x_um: f32,
    radius_yz_um: f32,
    furrow_pinch: f32,
) -> f32 {
    let a = half_axis_x_um.max(2.0);
    let u = (x_um / a).clamp(-0.9999, 0.9999);
    let spheroid_profile = (1.0 - u * u).max(0.0).sqrt();
    let furrow_sigma = 0.24;
    let notch = 1.0
        - furrow_pinch.clamp(0.0, 0.92) * (-(u * u) / (2.0 * furrow_sigma * furrow_sigma)).exp();
    let lobe_boost = 1.0 + 0.18 * furrow_pinch * (u.abs() * std::f32::consts::PI).sin().max(0.0);
    radius_yz_um * spheroid_profile * notch * lobe_boost
}

/// Smooth minimum (`smin`) blending mother ovoid and emerging daughter bud across the narrow septin bud neck!
fn smin_smooth(a: f32, b: f32, k: f32) -> f32 {
    let h = (0.5 + 0.5 * (b - a) / k.max(1e-4)).clamp(0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}

fn yeast_envelope_raw_sdf(p: Vec3, morph: &CycleMorphology) -> f32 {
    let s = morph.protoplast_turgor_scale;
    // Mother ovoid centered at x = -3.8, semi-axes (7.4, 6.3, 6.3) -> spans [-11.2, +3.6]
    let m_c = Vec3::new(-3.8, 0.0, 0.0);
    let m_r = Vec3::new(7.4 * s, 6.3 * s, 6.3 * s);
    let qm = (p - m_c) / m_r;
    let d_mother = (qm.length() - 1.0) * 6.3 * s;

    if morph.yeast_bud_growth < 0.03 {
        return d_mother;
    }
    let bg = morph.yeast_bud_growth;
    let bud_rx = (5.8 * bg * s).max(0.45);
    let bud_ryz = (5.0 * bg * s).max(0.42);
    let b_c = Vec3::new(morph.yeast_neck_x_um + bud_rx * 0.78, 0.0, 0.0);
    let qb = (p - b_c) / Vec3::new(bud_rx, bud_ryz, bud_ryz);
    let d_bud = (qb.length() - 1.0) * bud_ryz;

    smin_smooth(d_mother, d_bud, 1.05)
}

/// 4-lobed meiotic tetrad `(lobe_centers, lobe_radius_um)` for `AnimalMeiosis` Meiosis II / Cytokinesis II.
pub fn meiosis_tetrad_lobes(morph: &CycleMorphology) -> ([Vec3; 4], f32) {
    let t = morph.meiosis_tetrad_split.clamp(0.0, 1.0);
    let cx = 5.4 + 0.75 * t;
    let cy = 3.65 * t;
    let r_lobe = 5.5 - 0.85 * t;
    (
        [
            Vec3::new(-cx, cy, 0.0),
            Vec3::new(-cx, -cy, 0.0),
            Vec3::new(cx, cy, 0.0),
            Vec3::new(cx, -cy, 0.0),
        ],
        r_lobe,
    )
}

fn meiosis_envelope_raw_sdf(pos: Vec3, morph: &CycleMorphology) -> f32 {
    if morph.meiosis_tetrad_split < 0.08 {
        return animal_envelope_sdf_and_normal(pos, morph).0;
    }
    let t = morph.meiosis_tetrad_split.clamp(0.0, 1.0);
    let (cs, r) = meiosis_tetrad_lobes(morph);
    let d0 = pos.distance(cs[0]) - r;
    let d1 = pos.distance(cs[1]) - r;
    let d2 = pos.distance(cs[2]) - r;
    let d3 = pos.distance(cs[3]) - r;
    let k_y = (1.6 - 0.95 * t).max(0.35);
    let k_x = (1.3 - 0.85 * t).max(0.28);
    smin_smooth(smin_smooth(d0, d1, k_y), smin_smooth(d2, d3, k_y), k_x)
}

/// Signed distance (`um`; `< 0` inside plasma membrane, `> 0` outside) across all 3 eukaryotic kingdoms.
/// Dynamic `(angle_rad, extension_0_1, ext_rate, max_len_um)` for the 6 autonomous horizontal `(X, Z)` pseudopodia of *Amoeba proteus*.
pub fn amoeba_dynamic_lobes(morph: &CycleMorphology) -> [(f32, f32, f32, f32); 6] {
    let t = morph.amoeba_motility_time_s;
    let specs: [(f32, f32, f32, f32, f32, f32); 6] = [
        (0.05, 0.38, 0.31, 0.52, 0.2, 8.2),
        (0.92, 0.36, 0.37, 0.44, 1.9, 7.6),
        (-0.86, 0.40, 0.29, 0.58, 3.7, 7.9),
        (1.96, 0.34, 0.34, 0.47, 4.9, 6.6),
        (-2.02, 0.35, 0.41, 0.51, 1.1, 6.8),
        (3.10, 0.24, 0.23, 0.36, 2.8, 3.5),
    ];
    let mut out = [(0.0, 0.0, 0.0, 0.0); 6];
    for (i, &(base_a, sw_amp, w_sw, w_ex, ph_e, max_l)) in specs.iter().enumerate() {
        let ang = base_a
            + sw_amp * (w_sw * t + ph_e * 0.7).sin()
            + 0.16 * (w_sw * 1.7 * t + i as f32).cos();
        let raw_w = 0.5 + 0.5 * (w_ex * t + ph_e).sin() + 0.16 * (2.0 * w_ex * t + ph_e).sin();
        let u = ((raw_w - 0.10) / 0.82).clamp(0.0, 1.0);
        let ext = u * u * (3.0 - 2.0 * u);
        let rate = w_ex * (w_ex * t + ph_e).cos();
        out[i] = (ang, ext, rate, max_l);
    }
    out
}

/// Horizontal `(X, Z)` contour radius (`um`) of the dorsoventrally flattened *Amoeba proteus* at azimuth `phi`,
/// using precomputed lobe kinematics.
pub fn amoeba_horizontal_radius_cached(
    phi: f32,
    morph: &CycleMorphology,
    lobes: &[(f32, f32, f32, f32); 6],
) -> f32 {
    let lobo = morph.amoeba_lobopod_extension;
    let div_s = morph.amoeba_division_sphere;
    let r_soma = 4.35 * (1.0 - div_s) + 6.85 * div_s;
    let t = morph.amoeba_motility_time_s;

    let mut lobe_sum = 0.0_f32;
    for (idx, &(ang, ext, _, max_l)) in lobes.iter().enumerate() {
        let d_phi = (phi - ang).sin().atan2((phi - ang).cos());
        let sigma = if idx == 5 { 0.42 } else { 0.33 + 0.06 * ext };
        let prof = (-(d_phi.abs() / sigma).powf(1.95)).exp();
        let mut contrib = max_l * (0.16 + 0.84 * ext) * prof;
        if idx < 2 {
            // Dynamic bifurcating fork on leading lobopodia
            let fork_off = d_phi - 0.28 * (0.48 * t + idx as f32 * 2.1).sin();
            contrib += max_l * 0.44 * ext * (-(fork_off.abs() / 0.22).powf(1.95)).exp();
        }
        if idx == 5 {
            // Wrinkled posterior contractile uroid
            contrib *= 1.0 + 0.12 * (10.0 * phi + t).sin();
        }
        // Smooth maximum across adjacent pseudopodia
        let k = 1.35;
        let h = (k - (lobe_sum - contrib).abs()).max(0.0) / k;
        lobe_sum = lobe_sum.max(contrib) + h * h * k * 0.25;
    }

    let pinch = morph.furrow_pinch;
    let cos_p = phi.cos();
    let eq_lobe_damp = if pinch > 0.02 {
        1.0 - 0.68 * pinch * (-(cos_p * cos_p) / 0.14).exp()
    } else {
        1.0
    };
    let fission_elong = if pinch > 0.02 { 3.6 * pinch * cos_p * cos_p } else { 0.0 };
    let furrow_notch = 1.0 - 0.74 * pinch * (-(cos_p * cos_p) / 0.08).exp();
    let div_blebs = div_s * 0.42 * (7.0 * phi).cos().abs();
    (r_soma + lobe_sum * lobo * eq_lobe_damp + fission_elong + div_blebs) * furrow_notch
}

/// Horizontal `(X, Z)` contour radius (`um`) of the dorsoventrally flattened *Amoeba proteus* at azimuth `phi`.
pub fn amoeba_horizontal_radius(phi: f32, morph: &CycleMorphology) -> f32 {
    let lobes = amoeba_dynamic_lobes(morph);
    amoeba_horizontal_radius_cached(phi, morph, &lobes)
}

/// 128-bin periodic azimuthal lookup table replacing expensive `powf`/`exp` sums during physics & fluid voxelization.
#[derive(Debug, Clone)]
pub struct AmoebaRadiusLut {
    table: [f32; 128],
}

impl AmoebaRadiusLut {
    pub fn build(morph: &CycleMorphology, lobes: &[(f32, f32, f32, f32); 6]) -> Self {
        let mut table = [0.0_f32; 128];
        for i in 0..128 {
            let phi = -std::f32::consts::PI
                + (i as f32 / 128.0) * std::f32::consts::TAU;
            table[i] = amoeba_horizontal_radius_cached(phi, morph, lobes);
        }
        Self { table }
    }

    #[inline]
    pub fn sample(&self, phi: f32) -> f32 {
        let u = ((phi + std::f32::consts::PI) / std::f32::consts::TAU).rem_euclid(1.0) * 128.0;
        let i0 = (u.floor() as usize) & 127;
        let i1 = (i0 + 1) & 127;
        let frac = u - u.floor();
        self.table[i0] * (1.0 - frac) + self.table[i1] * frac
    }
}

#[inline]
pub fn amoeba_envelope_sdf_only_lut(
    pos: Vec3,
    morph: &CycleMorphology,
    lut: &AmoebaRadiusLut,
) -> f32 {
    let r_xz = (pos.x * pos.x + pos.z * pos.z).sqrt();
    let phi = pos.z.atan2(pos.x);
    let r_max = lut.sample(phi).max(1.5);
    let u = r_xz / r_max;
    let (h_top, h_bot) = amoeba_vertical_half_heights(u.min(1.0), morph);
    if u < 1.0 {
        let prof = (1.0 - u.powf(2.6)).max(0.0).sqrt();
        let y_max = h_top * prof;
        let y_min = -h_bot * prof;
        let y_mid = 0.5 * (y_max + y_min);
        let y_half = (0.5 * (y_max - y_min)).max(0.12);
        let d_y = (pos.y - y_mid).abs() - y_half;
        let d_r = (r_xz - r_max) * 0.78;
        d_r.max(d_y)
    } else {
        let d_r = (r_xz - r_max) * 0.85;
        (d_r * d_r + pos.y * pos.y).sqrt()
    }
}

#[inline]
pub fn amoeba_envelope_sdf_and_normal_lut(
    pos: Vec3,
    morph: &CycleMorphology,
    lut: &AmoebaRadiusLut,
) -> (f32, Vec3) {
    let d = amoeba_envelope_sdf_only_lut(pos, morph, lut);
    let eps = 0.09_f32;
    let gx = amoeba_envelope_sdf_only_lut(pos + Vec3::X * eps, morph, lut)
        - amoeba_envelope_sdf_only_lut(pos - Vec3::X * eps, morph, lut);
    let gy = amoeba_envelope_sdf_only_lut(pos + Vec3::Y * eps, morph, lut)
        - amoeba_envelope_sdf_only_lut(pos - Vec3::Y * eps, morph, lut);
    let gz = amoeba_envelope_sdf_only_lut(pos + Vec3::Z * eps, morph, lut)
        - amoeba_envelope_sdf_only_lut(pos - Vec3::Z * eps, morph, lut);
    let n = Vec3::new(gx, gy, gz).normalize_or_zero();
    (d, if n.length_squared() > 0.0 { n } else { Vec3::X })
}

#[derive(Debug, Clone, Copy)]
pub struct NeuronDendriteTree {
    pub root: Vec3,
    pub fork: Vec3,
    pub tip_a: Vec3,
    pub tip_b: Vec3,
    pub sub_tip: Vec3,
}

/// Shared branching dendritic arbor geometry used by both dendritic microtubule physics and 3D mesh assembly.
pub fn neuron_dendrite_trees(out_g: f32) -> [NeuronDendriteTree; 6] {
    let soma_cx = -4.2 * out_g;
    let raw: [(Vec3, Vec3, Vec3, Vec3); 6] = [
        (Vec3::new(-10.2, 1.4, 0.2), Vec3::new(-13.8, 2.8, 1.4), Vec3::new(-14.2, 0.2, -1.2), Vec3::new(-15.2, 1.6, 0.4)),
        (Vec3::new(-8.6, 4.2, -1.8), Vec3::new(-11.4, 6.9, -2.6), Vec3::new(-9.8, 6.2, -0.6), Vec3::new(-12.2, 7.8, -1.9)),
        (Vec3::new(-8.4, -4.0, 1.6), Vec3::new(-11.2, -6.4, 2.8), Vec3::new(-9.6, -5.8, 0.5), Vec3::new(-12.1, -7.2, 2.2)),
        (Vec3::new(-7.6, 2.6, 3.4), Vec3::new(-9.8, 4.8, 5.4), Vec3::new(-8.6, 1.8, 5.1), Vec3::new(-10.6, 3.6, 6.2)),
        (Vec3::new(-7.5, -2.8, -3.4), Vec3::new(-9.6, -4.7, -5.2), Vec3::new(-8.2, -1.9, -5.0), Vec3::new(-10.4, -3.5, -5.8)),
        (Vec3::new(-5.8, 4.6, 0.8), Vec3::new(-7.2, 7.6, 1.6), Vec3::new(-5.2, 7.4, -0.8), Vec3::new(-6.6, 8.6, 0.8)),
    ];
    let mut out = [NeuronDendriteTree {
        root: Vec3::ZERO,
        fork: Vec3::ZERO,
        tip_a: Vec3::ZERO,
        tip_b: Vec3::ZERO,
        sub_tip: Vec3::ZERO,
    }; 6];
    for (i, (fork_raw, ta_raw, tb_raw, sub_raw)) in raw.into_iter().enumerate() {
        let root = Vec3::new(soma_cx - 2.6, fork_raw.y * 0.24, fork_raw.z * 0.24);
        let fork = root.lerp(fork_raw, out_g);
        let tip_a = fork.lerp(ta_raw, out_g);
        let tip_b = fork.lerp(tb_raw, out_g);
        let sub_tip = tip_a.lerp(sub_raw, out_g);
        out[i] = NeuronDendriteTree {
            root,
            fork,
            tip_a,
            tip_b,
            sub_tip,
        };
    }
    out
}

/// Vertical dorsal & ventral half-thicknesses `(h_top, h_bot)` of the flattened substrate-crawling *Amoeba proteus*.
pub fn amoeba_vertical_half_heights(r_frac: f32, morph: &CycleMorphology) -> (f32, f32) {
    let div_s = morph.amoeba_division_sphere;
    if div_s > 0.85 {
        return (6.65, 6.65);
    }
    let u = r_frac.clamp(0.0, 1.0);
    // Low central perinuclear dorsal dome (~2.25 um) tapering to flat ~1.25 um pseudopodial sheets, hugging substrate!
    let soma_hump = 0.95 * (-(u * u) / 0.22).exp();
    let flat_top = 1.32 + soma_hump;
    let flat_bot = 1.48 + 0.25 * (-(u * u) / 0.30).exp();
    let h_top = flat_top * (1.0 - div_s) + 6.65 * div_s;
    let h_bot = flat_bot * (1.0 - div_s) + 6.65 * div_s;
    (h_top, h_bot)
}

pub fn amoeba_radius_in_dir(dir_unit: Vec3, morph: &CycleMorphology) -> f32 {
    let d = dir_unit.normalize_or_zero();
    let phi = d.z.atan2(d.x);
    let r_xz = amoeba_horizontal_radius(phi, morph);
    let (h_top, h_bot) = amoeba_vertical_half_heights(0.5, morph);
    let ry = if d.y >= 0.0 { h_top } else { h_bot };
    let denom = ((d.x * d.x + d.z * d.z) / (r_xz * r_xz).max(1.0) + (d.y * d.y) / (ry * ry).max(0.5))
        .sqrt()
        .max(1e-4);
    1.0 / denom
}

fn amoeba_envelope_raw_sdf_cached(
    pos: Vec3,
    morph: &CycleMorphology,
    lobes: &[(f32, f32, f32, f32); 6],
) -> f32 {
    let r_xz = (pos.x * pos.x + pos.z * pos.z).sqrt();
    let phi = pos.z.atan2(pos.x);
    let r_max = amoeba_horizontal_radius_cached(phi, morph, lobes).max(1.5);
    let u = r_xz / r_max;
    let (h_top, h_bot) = amoeba_vertical_half_heights(u.min(1.0), morph);
    if u < 1.0 {
        let prof = (1.0 - u.powf(2.6)).max(0.0).sqrt();
        let y_max = h_top * prof;
        let y_min = -h_bot * prof;
        let y_mid = 0.5 * (y_max + y_min);
        let y_half = (0.5 * (y_max - y_min)).max(0.12);
        let d_y = (pos.y - y_mid).abs() - y_half;
        let d_r = (r_xz - r_max) * 0.78;
        d_r.max(d_y)
    } else {
        let d_r = (r_xz - r_max) * 0.85;
        (d_r * d_r + pos.y * pos.y).sqrt()
    }
}

pub fn neuron_radius_at_x(x_um: f32, morph: &CycleMorphology) -> f32 {
    let out = morph.neuron_outgrowth;
    if out <= 0.05 {
        return cell_transverse_radius_at_x(x_um, morph.half_axis_x_um, morph.radius_yz_um, morph.furrow_pinch);
    }
    let soma_cx = -4.2 * out;
    let soma_rx = 4.85;
    let soma_ryz = 4.55;
    let u_s = (x_um - soma_cx) / soma_rx;
    let r_soma = if u_s.abs() < 1.0 {
        soma_ryz * (1.0 - u_s * u_s).max(0.0).sqrt()
    } else {
        0.0
    };
    let axon_max_x = soma_cx + soma_rx + 12.8 * out;
    let r_axon = if x_um >= soma_cx && x_um <= axon_max_x {
        let tip_taper = ((axon_max_x - x_um) / 0.45).clamp(0.0, 1.0);
        0.78 * tip_taper.sqrt()
    } else {
        0.0
    };
    let k = 1.35 * out;
    let h = (k - (r_soma - r_axon).abs()).max(0.0) / k.max(1e-4);
    r_soma.max(r_axon) + h * h * k * 0.25
}

fn neuron_envelope_raw_sdf(pos: Vec3, morph: &CycleMorphology) -> f32 {
    let out = morph.neuron_outgrowth;
    let x_min = if out > 0.05 {
        -4.2 * out - 4.85
    } else {
        -morph.half_axis_x_um
    };
    let x_max = if out > 0.05 {
        -4.2 * out + 4.85 + 12.8 * out
    } else {
        morph.half_axis_x_um
    };
    let r_yz = (pos.y * pos.y + pos.z * pos.z).sqrt();
    if pos.x <= x_min {
        let dx = x_min - pos.x;
        return (dx * dx + r_yz * r_yz).sqrt();
    }
    if pos.x >= x_max {
        let dx = pos.x - x_max;
        return (dx * dx + r_yz * r_yz).sqrt();
    }
    r_yz - neuron_radius_at_x(pos.x, morph)
}

/// Slipper-shaped *Paramecium caudatum* transverse radius at `(x_um, theta_yz)` with blunt +X anterior,
/// fuller mid-posterior body, pointed -X tail, ventral diagonal oral groove, and equatorial binary fission pinch.
pub fn paramecium_radius_at_x_theta(x_um: f32, theta_yz: f32, morph: &CycleMorphology) -> f32 {
    let hx = morph.half_axis_x_um.max(6.0);
    let u = (x_um / hx).clamp(-0.9995, 0.9995);
    let base_sph = (1.0 - u * u).max(0.0).sqrt();
    // Slipper asymmetry: blunt rounded +X anterior, wider mid-body, pointed -X posterior tail
    let taper = if u < 0.0 {
        1.0 + 0.14 * (-u) - 0.34 * u * u
    } else {
        1.0 - 0.13 * u + 0.05 * u * u
    };
    let pinch_gauss = (-((u / 0.15) * (u / 0.15))).exp();
    let pinch_factor = (1.0 - morph.furrow_pinch * pinch_gauss).max(0.16);
    let mut r = morph.radius_yz_um * base_sph * taper * pinch_factor;

    // Ventral diagonal oral groove trough running from anterior (+0.68) to equatorial cytostome (-0.05)
    if u > -0.10 && u < 0.72 {
        let g_u = ((u + 0.10) / 0.82).clamp(0.0, 1.0);
        let groove_ang = -std::f32::consts::FRAC_PI_2 + 0.55 * (1.0 - g_u);
        let d_ang = (theta_yz - groove_ang).sin().atan2((theta_yz - groove_ang).cos());
        let env_u = (g_u * std::f32::consts::PI).sin();
        let indent = 0.26 * env_u * (-(d_ang * d_ang) / 0.22).exp() * (1.0 - 0.5 * morph.furrow_pinch);
        r *= 1.0 - indent;
    }
    r.max(0.12)
}

fn paramecium_envelope_raw_sdf(pos: Vec3, morph: &CycleMorphology) -> f32 {
    let hx = morph.half_axis_x_um.max(6.0);
    let r_yz = (pos.y * pos.y + pos.z * pos.z).sqrt();
    if pos.x.abs() >= hx {
        let dx = pos.x.abs() - hx;
        return (dx * dx + r_yz * r_yz).sqrt();
    }
    let theta = pos.z.atan2(pos.y);
    r_yz - paramecium_radius_at_x_theta(pos.x, theta, morph)
}

/// Crescent/bow-shaped *Toxoplasma gondii* tachyzoite dorsal-arched spine `y_center(x)` and transverse radius `r(x)`:
/// `+X` tapers to the narrow apical polar ring / conoid snout, while `-X` rounds to the basal complex pole.
pub fn apicomplexan_spine_and_radius(x_um: f32, morph: &CycleMorphology) -> (f32, f32) {
    let hx = morph.half_axis_x_um.max(5.0);
    let u = (x_um / hx).clamp(-0.9995, 0.9995);
    let arch_scale = 1.0 - 0.35 * morph.apicomplexan_bud_growth;
    let spine_y = 1.32 * (1.0 - u * u) * arch_scale;
    let base_sph = (1.0 - u * u).max(0.0).sqrt();
    // Pointed apical snout (+X) vs fuller rounded posterior (-X)
    let taper = if u >= 0.0 {
        1.0 - 0.42 * u * u
    } else {
        1.0 + 0.08 * (-u) - 0.16 * u * u
    };
    let r = (morph.radius_yz_um * base_sph * taper).max(0.14);
    (spine_y, r)
}

fn apicomplexan_envelope_raw_sdf(pos: Vec3, morph: &CycleMorphology) -> f32 {
    let hx = morph.half_axis_x_um.max(5.0);
    let (sy, env_r) = apicomplexan_spine_and_radius(pos.x, morph);
    let dy = pos.y - sy;
    let r_yz = (dy * dy + pos.z * pos.z).sqrt();
    if pos.x.abs() >= hx {
        let dx = pos.x.abs() - hx;
        return (dx * dx + r_yz * r_yz).sqrt();
    }
    r_yz - env_r
}

/// Signed distance (`um`; `< 0` inside, `> 0` outside) and outward normal for an axis-aligned rounded box.
#[inline]
pub fn rounded_box_sdf_and_normal(
    local_pos: Vec3,
    half_extents: Vec3,
    corner_r: f32,
) -> (f32, Vec3) {
    let r = corner_r.min(half_extents.min_element() * 0.65).max(0.2);
    let half_box = (half_extents - Vec3::splat(r)).max(Vec3::splat(0.2));
    let q = local_pos.abs() - half_box;
    let outside = q.max(Vec3::ZERO);
    let outside_len = outside.length();
    let inside_term = q.x.max(q.y.max(q.z)).min(0.0);
    let sdf = outside_len + inside_term - r;

    let sign_vec = Vec3::new(
        local_pos.x.signum(),
        local_pos.y.signum(),
        local_pos.z.signum(),
    );
    let normal = if outside_len > 1e-5 {
        (outside / outside_len) * sign_vec
    } else if q.x >= q.y && q.x >= q.z {
        Vec3::new(sign_vec.x, 0.0, 0.0)
    } else if q.y >= q.z {
        Vec3::new(0.0, sign_vec.y, 0.0)
    } else {
        Vec3::new(0.0, 0.0, sign_vec.z)
    };
    (sdf, normal.normalize_or_zero())
}

/// Corner radius (`um`) used by both the rendered plant tonoplast mesh and physics/fluid exclusion SDF.
#[inline]
pub fn plant_vacuole_corner_radius(morph: &CycleMorphology) -> f32 {
    let base = if morph.vacuole_bipolar_split < 0.35 {
        1.50
    } else {
        1.25
    };
    base * morph.protoplast_turgor_scale
}

/// Signed distance (`um`; `< 0` inside, `> 0` outside) and outward normal for an active vacuole compartment.
#[inline]
pub fn vacuole_sdf_and_normal(
    pos: Vec3,
    vac_c: Vec3,
    vac_r: Vec3,
    morph: &CycleMorphology,
) -> (f32, Vec3) {
    if morph.cell_type == CellType::PlantParenchyma {
        return rounded_box_sdf_and_normal(
            pos - vac_c,
            vac_r,
            plant_vacuole_corner_radius(morph),
        );
    }
    let safe_r = vac_r.max(Vec3::splat(0.4));
    let rel = pos - vac_c;
    let q = rel / safe_r;
    let q_len = q.length();
    let min_r = safe_r.min_element();
    let sdf = (q_len - 1.0) * min_r;
    let normal = if q_len > 1e-4 {
        (q / safe_r).normalize_or_zero()
    } else {
        Vec3::Y
    };
    (sdf, normal)
}

fn plant_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    if morph.abscission_complete {
        return separated_daughters_sdf_and_normal_for(pos, morph);
    }
    let s = morph.protoplast_turgor_scale;
    let half_extents = Vec3::new(
        (morph.half_axis_x_um * s).max(1.4),
        (morph.radius_yz_um * s).max(1.4),
        (morph.radius_yz_um * s).max(1.4),
    );
    rounded_box_sdf_and_normal(pos, half_extents, 1.8 * s)
}

#[inline]
pub fn separated_daughter_radius(morph: &CycleMorphology) -> f32 {
    (morph.radius_yz_um * 0.72).clamp(4.4, 5.4)
}

/// Curvature X-shift (`um`, `< 0` bowing away from `+X` stomatal pore) for curved kidney `PlantGuardCell`.
#[inline]
pub fn guard_cell_x_shift(y_um: f32, morph: &CycleMorphology) -> f32 {
    let hy = morph.radius_yz_um.max(3.5);
    let uy = (y_um / hy).clamp(-1.0, 1.0);
    let bow = 1.65 * (0.45 + 0.55 * morph.protoplast_turgor_scale.clamp(0.35, 1.25));
    -bow * (1.0 - uy * uy)
}

fn guard_cell_envelope_sdf_only(pos: Vec3, morph: &CycleMorphology) -> f32 {
    let x_shift = guard_cell_x_shift(pos.y, morph);
    let local_x = pos.x - x_shift;
    let hx = morph.half_axis_x_um.max(2.0);
    let hy = morph.radius_yz_um.max(2.0);
    // Asymmetric ventral flattening on the +X stomatal pore side vs rounder -X dorsal wall
    let ax = if local_x > 0.0 { hx / 1.18 } else { hx };
    let r = Vec3::new(ax, hy, hy);
    let q = Vec3::new(local_x, pos.y, pos.z);
    let k0 = (q / r).length();
    if k0 < 1e-5 {
        return -ax.min(hy);
    }
    let k1 = (q / (r * r)).length();
    if k1 < 1e-6 {
        -ax.min(hy)
    } else {
        k0 * (k0 - 1.0) / k1
    }
}

fn guard_cell_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    let d = guard_cell_envelope_sdf_only(pos, morph);
    let eps = 0.07;
    let gx = guard_cell_envelope_sdf_only(pos + Vec3::X * eps, morph)
        - guard_cell_envelope_sdf_only(pos - Vec3::X * eps, morph);
    let gy = guard_cell_envelope_sdf_only(pos + Vec3::Y * eps, morph)
        - guard_cell_envelope_sdf_only(pos - Vec3::Y * eps, morph);
    let gz = guard_cell_envelope_sdf_only(pos + Vec3::Z * eps, morph)
        - guard_cell_envelope_sdf_only(pos - Vec3::Z * eps, morph);
    let n = Vec3::new(gx, gy, gz).normalize_or(Vec3::X);
    (d, n)
}

/// Fusiform longitudinal radius profile (`um`) for *Euglena gracilis*:
/// blunt rounded anterior reservoir pole (`+X`) and gracefully tapered posterior tip (`-X`).
#[inline]
pub fn euglena_radius_at_x(x_um: f32, morph: &CycleMorphology) -> f32 {
    let a = morph.half_axis_x_um.max(3.0);
    let u = (x_um / a).clamp(-0.9999, 0.9999);
    let sph = (1.0 - u * u).max(0.0).sqrt();
    // Taper posterior (-X, u < 0) into sleek fusiform tail; keep anterior (+X, u > 0) fuller
    let taper = if u < 0.0 {
        (1.0 + 0.14 * (-u) - 0.56 * u * u).max(0.18)
    } else {
        1.0 + 0.08 * u - 0.18 * u * u
    };
    let pinch_sigma = 0.24_f32;
    let notch = 1.0 - morph.furrow_pinch.clamp(0.0, 0.92) * (-(u * u) / (2.0 * pinch_sigma * pinch_sigma)).exp();
    (morph.radius_yz_um * sph * taper * notch).max(0.12)
}

fn euglena_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    let a = morph.half_axis_x_um.max(3.0);
    let r_yz = (pos.y * pos.y + pos.z * pos.z).sqrt();
    if pos.x.abs() >= a {
        let excess_x = pos.x.abs() - a;
        let dist = (excess_x * excess_x + r_yz * r_yz).sqrt();
        let n = pos.normalize_or(Vec3::X);
        return (dist, n);
    }
    let env_r = euglena_radius_at_x(pos.x, morph);
    let eps = 0.08;
    let r_p = euglena_radius_at_x((pos.x + eps).clamp(-a * 0.995, a * 0.995), morph);
    let r_m = euglena_radius_at_x((pos.x - eps).clamp(-a * 0.995, a * 0.995), morph);
    let dr_dx = (r_p - r_m) / (2.0 * eps);
    let radial_dir = if r_yz > 1e-5 {
        Vec3::new(0.0, pos.y / r_yz, pos.z / r_yz)
    } else {
        Vec3::Y
    };
    let n = (radial_dir - Vec3::X * dr_dx).normalize_or(Vec3::Y);
    let d = (r_yz - env_r) / (1.0 + dr_dx * dr_dx).sqrt();
    (d, n)
}

#[inline]
pub fn separated_daughters_sdf_and_normal_for(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    let sep_um = if morph.cell_type == CellType::FungalBuddingYeast {
        morph.daughter_separation_um.max(5.8)
    } else {
        morph.daughter_separation_um.max(6.8)
    };
    let r_daughter = separated_daughter_radius(morph);
    let cx = if pos.x >= 0.0 { sep_um } else { -sep_um };
    let rel = pos - Vec3::new(cx, 0.0, 0.0);
    match morph.cell_type {
        CellType::PlantParenchyma | CellType::IntestinalEnterocyte | CellType::Hepatocyte => {
            rounded_box_sdf_and_normal(rel, Vec3::splat(r_daughter * 0.94), 1.45)
        }
        CellType::Bacterium | CellType::Cyanobacterium => rounded_box_sdf_and_normal(
            rel,
            Vec3::new(r_daughter * 1.18, r_daughter * 0.78, r_daughter * 0.78),
            r_daughter * 0.62,
        ),
        CellType::MarineDiatom => frustule_pillbox_sdf_and_normal(
            rel,
            &CycleMorphology {
                abscission_complete: false,
                half_axis_x_um: r_daughter * 0.95,
                radius_yz_um: r_daughter * 0.68,
                ..*morph
            },
        ),
        _ => {
            let len = rel.length();
            if len < 1e-5 {
                (-r_daughter, Vec3::Y)
            } else {
                (len - r_daughter, rel / len)
            }
        }
    }
}

#[inline]
fn separated_daughters_sdf_and_normal(pos: Vec3, sep_um: f32, r_daughter: f32) -> (f32, Vec3) {
    let cx = if pos.x >= 0.0 { sep_um } else { -sep_um };
    let rel = pos - Vec3::new(cx, 0.0, 0.0);
    let len = rel.length();
    if len < 1e-5 {
        (-r_daughter, Vec3::Y)
    } else {
        (len - r_daughter, rel / len)
    }
}

fn animal_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    if morph.abscission_complete {
        return separated_daughters_sdf_and_normal(
            pos,
            morph.daughter_separation_um.max(6.8),
            separated_daughter_radius(morph),
        );
    }
    let a = morph.half_axis_x_um.max(2.0);
    let r_yz = (pos.y * pos.y + pos.z * pos.z).sqrt();
    if pos.x.abs() >= a {
        let excess_x = pos.x.abs() - a;
        let dist = (excess_x * excess_x + r_yz * r_yz).sqrt();
        let n = pos.normalize_or_zero();
        return (dist, if n.length_squared() > 0.0 { n } else { Vec3::X });
    }

    let env_r = cell_transverse_radius_at_x(pos.x, a, morph.radius_yz_um, morph.furrow_pinch);
    let eps = 0.08;
    let env_r_plus = cell_transverse_radius_at_x(
        (pos.x + eps).clamp(-a * 0.995, a * 0.995),
        a,
        morph.radius_yz_um,
        morph.furrow_pinch,
    );
    let env_r_minus = cell_transverse_radius_at_x(
        (pos.x - eps).clamp(-a * 0.995, a * 0.995),
        a,
        morph.radius_yz_um,
        morph.furrow_pinch,
    );
    let dr_dx = (env_r_plus - env_r_minus) / (2.0 * eps);

    let radial_dir = if r_yz > 1e-5 {
        Vec3::new(0.0, pos.y / r_yz, pos.z / r_yz)
    } else {
        Vec3::Y
    };
    let normal = (radial_dir - Vec3::X * dr_dx).normalize_or_zero();
    let signed_dist = (r_yz - env_r) / (1.0 + dr_dx * dr_dx).sqrt();
    (signed_dist, normal)
}

pub fn enterocyte_half_y(morph: &CycleMorphology) -> f32 {
    8.4 * (1.0 + 0.14 * (morph.volume_scale.cbrt() - 1.0))
}

#[inline]
pub fn enterocyte_apical_organelle_ceiling_y(morph: &CycleMorphology) -> f32 {
    enterocyte_half_y(morph) - 1.35
}

/// Upper Y ceiling of the Photoreceptor Inner Segment (ellipsoid), strictly below
/// the 9+0 connecting cilium and stacked Outer-Segment Rhodopsin discs (y >= 3.2).
#[inline]
pub fn photoreceptor_inner_segment_ceiling_y() -> f32 {
    2.15
}

#[inline]
pub fn erythrocyte_half_thickness_at_r(r_xz: f32, r_max: f32) -> f32 {
    let rm = r_max.max(2.0);
    let u = (r_xz / rm).clamp(0.0, 1.0);
    let u2 = u * u;
    let u4 = u2 * u2;
    (1.0 - u2).max(0.0).sqrt() * (0.48 + 1.65 * u2 - 0.72 * u4) * 2.25
}

#[inline]
pub fn erythrocyte_camber_y(r_xz: f32, r_max: f32, morph: &CycleMorphology) -> f32 {
    if !morph.motility_active {
        return 0.0;
    }
    let rm = r_max.max(2.0);
    let u = (r_xz / rm).clamp(0.0, 1.0);
    0.85 * (1.0 - u * u)
}

fn erythrocyte_envelope_sdf_only(pos: Vec3, morph: &CycleMorphology) -> f32 {
    let r_max = morph.radius_yz_um.max(3.5);
    let r_xz = (pos.x * pos.x + pos.z * pos.z).sqrt();
    let y_mid = erythrocyte_camber_y(r_xz, r_max, morph);
    let rel_y = (pos.y - y_mid).abs();
    if r_xz >= r_max {
        let dr = r_xz - r_max;
        return (dr * dr + rel_y * rel_y).sqrt();
    }
    let h = erythrocyte_half_thickness_at_r(r_xz, r_max);
    let d_vert = rel_y - h;
    let d_rad = r_xz - r_max;
    d_vert.max(d_rad)
}

fn erythrocyte_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    let d = erythrocyte_envelope_sdf_only(pos, morph);
    let eps = 0.06;
    let gx = erythrocyte_envelope_sdf_only(pos + Vec3::X * eps, morph)
        - erythrocyte_envelope_sdf_only(pos - Vec3::X * eps, morph);
    let gy = erythrocyte_envelope_sdf_only(pos + Vec3::Y * eps, morph)
        - erythrocyte_envelope_sdf_only(pos - Vec3::Y * eps, morph);
    let gz = erythrocyte_envelope_sdf_only(pos + Vec3::Z * eps, morph)
        - erythrocyte_envelope_sdf_only(pos - Vec3::Z * eps, morph);
    let n = Vec3::new(gx, gy, gz).normalize_or(if pos.y >= 0.0 { Vec3::Y } else { -Vec3::Y });
    (d, n)
}

fn myocyte_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    let hx = morph.half_axis_x_um.max(2.0);
    let ryz = morph.radius_yz_um.max(2.0);
    rounded_box_sdf_and_normal(pos, Vec3::new(hx, ryz, ryz), ryz * 0.85)
}

fn enterocyte_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    if morph.abscission_complete {
        return separated_daughters_sdf_and_normal_for(pos, morph);
    }
    let half_extents = Vec3::new(
        morph.half_axis_x_um.max(2.0),
        enterocyte_half_y(morph),
        morph.radius_yz_um.max(2.0),
    );
    rounded_box_sdf_and_normal(pos, half_extents, 1.35)
}

pub fn cnidocyte_half_y(morph: &CycleMorphology) -> f32 {
    7.6 * (1.0 + 0.14 * (morph.volume_scale.cbrt() - 1.0))
}

pub fn cnidocyte_corner_r(morph: &CycleMorphology) -> f32 {
    let hx = morph.half_axis_x_um.max(2.0);
    let ryz = morph.radius_yz_um.max(2.0);
    (hx.min(ryz) * 0.78).max(1.2)
}

fn cnidocyte_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    let half_extents = Vec3::new(
        morph.half_axis_x_um.max(2.0),
        cnidocyte_half_y(morph),
        morph.radius_yz_um.max(2.0),
    );
    rounded_box_sdf_and_normal(pos, half_extents, cnidocyte_corner_r(morph))
}

/// Smooth axisymmetric outer-radius profile (`um`) for a vertebrate retinal Rod Photoreceptor:
/// snug cylindrical Outer Segment (`y >= 3.0`), pinched 9+0 Connecting-Cilium waist (`y ~ 2.45`),
/// fuller Inner-Segment ellipsoid/myoid/soma (`y in [-6.4, 1.7]`), and tapered basal Synaptic Spherule.
#[inline]
pub fn photoreceptor_radius_at_y(y: f32, morph: &CycleMorphology) -> f32 {
    let hx = morph.half_axis_x_um.max(2.2);
    let hy = morph.radius_yz_um.max(4.0);
    let smooth = |edge0: f32, edge1: f32, x: f32| -> f32 {
        let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let r_is = (hx * 0.96).max(4.2);
    let r_os = (hx * 0.68).max(3.12);
    // Smooth transition from Inner Segment to narrower Outer Segment across connecting cilium
    let to_os = smooth(1.55, 3.25, y);
    let mut r = r_is * (1.0 - to_os) + r_os * to_os;
    // Pinched 9+0 connecting-cilium waist separating Inner and Outer Segments
    let waist_u = (y - 2.45) / 0.68;
    let waist_dip = (-waist_u * waist_u).exp();
    r -= (r - 2.12).max(0.0) * 0.88 * waist_dip;
    // Basal outer-fiber neck narrowing into the synaptic spherule bulb around y = -8.45
    let to_axon = smooth(-5.2, -7.2, y);
    r = r * (1.0 - to_axon) + (hx * 0.58).max(2.65) * to_axon;
    let spherule_u = (y + 8.55) / 0.95;
    r += 0.42 * (-spherule_u * spherule_u).exp();
    // Smooth hemispherical polar caps at +hy (outer-segment tip) and -hy (synaptic spherule floor)
    let cap_h = 0.98_f32;
    if y > hy - cap_h {
        let u = ((y - (hy - cap_h)) / cap_h).clamp(0.0, 1.0);
        r *= (1.0 - u * u).max(0.0).sqrt();
    } else if y < -hy + cap_h {
        let u = (((-hy + cap_h) - y) / cap_h).clamp(0.0, 1.0);
        r *= (1.0 - u * u).max(0.0).sqrt();
    }
    r
}

fn photoreceptor_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    let hy = morph.radius_yz_um.max(4.0);
    let r_xz = (pos.x * pos.x + pos.z * pos.z).sqrt();
    if pos.y.abs() >= hy {
        let excess_y = pos.y.abs() - hy;
        let dist = (excess_y * excess_y + r_xz * r_xz).sqrt();
        let n = Vec3::new(pos.x, pos.y.signum() * excess_y.max(1e-4), pos.z)
            .normalize_or(if pos.y >= 0.0 { Vec3::Y } else { -Vec3::Y });
        return (dist, n);
    }
    let env_r = photoreceptor_radius_at_y(pos.y, morph);
    let eps = 0.06;
    let r_plus = photoreceptor_radius_at_y((pos.y + eps).clamp(-hy * 0.996, hy * 0.996), morph);
    let r_minus = photoreceptor_radius_at_y((pos.y - eps).clamp(-hy * 0.996, hy * 0.996), morph);
    let dr_dy = (r_plus - r_minus) / (2.0 * eps);
    let radial_dir = if r_xz > 1e-5 {
        Vec3::new(pos.x / r_xz, 0.0, pos.z / r_xz)
    } else {
        Vec3::X
    };
    let normal = (radial_dir - Vec3::Y * dr_dy).normalize_or(Vec3::X);
    let signed_dist = (r_xz - env_r) / (1.0 + dr_dy * dr_dy).sqrt();
    (signed_dist, normal)
}

fn vertical_column_envelope_sdf_and_normal(
    pos: Vec3,
    morph: &CycleMorphology,
) -> (f32, Vec3) {
    let hx = morph.half_axis_x_um.max(2.2);
    let hy = morph.radius_yz_um.max(4.0);
    rounded_box_sdf_and_normal(pos, Vec3::new(hx, hy, hx * 0.96), hx * 0.72)
}

fn hepatocyte_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    if morph.abscission_complete {
        return separated_daughters_sdf_and_normal_for(pos, morph);
    }
    let hx = morph.half_axis_x_um.max(3.0);
    let hy = morph.radius_yz_um.max(3.0);
    rounded_box_sdf_and_normal(pos, Vec3::new(hx, hy, hy * 0.92), 2.35)
}

fn frustule_pillbox_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    if morph.abscission_complete {
        return separated_daughters_sdf_and_normal_for(pos, morph);
    }
    let rx_top = morph.half_axis_x_um.max(3.0);
    let rx = if pos.y < -0.10 {
        rx_top * 0.955
    } else {
        rx_top
    };
    let hy = morph.radius_yz_um.max(2.5);
    let r_xz = (pos.x * pos.x + pos.z * pos.z).sqrt();
    let d_xz = r_xz - rx;
    let d_y = pos.y.abs() - hy;
    let round_r = 0.75;
    let q_x = d_xz + round_r;
    let q_y = d_y + round_r;
    let out = glam::Vec2::new(q_x.max(0.0), q_y.max(0.0));
    let outside = out.length();
    let inside = q_x.max(q_y).min(0.0);
    let sdf = outside + inside - round_r;
    let normal = if outside > 1e-5 {
        let dir_xz = if r_xz > 1e-5 {
            Vec3::new(pos.x / r_xz, 0.0, pos.z / r_xz)
        } else {
            Vec3::X
        };
        (dir_xz * out.x + Vec3::Y * pos.y.signum() * out.y).normalize_or(Vec3::Y)
    } else if q_x >= q_y {
        if r_xz > 1e-5 {
            Vec3::new(pos.x / r_xz, 0.0, pos.z / r_xz)
        } else {
            Vec3::X
        }
    } else {
        Vec3::new(0.0, if pos.y >= 0.0 { 1.0 } else { -1.0 }, 0.0)
    };
    (sdf, normal)
}

fn platelet_discoid_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    let semi = Vec3::new(
        morph.half_axis_x_um.max(2.5),
        morph.radius_yz_um.max(1.8),
        morph.half_axis_x_um.max(2.5) * 0.88,
    );
    let inv = Vec3::ONE / semi;
    let u = pos * inv;
    let k0 = u.length();
    if k0 < 1e-5 {
        return (-semi.min_element(), Vec3::Y);
    }
    let grad = pos * (inv * inv);
    let k1 = grad.length().max(1e-5);
    (k0 * (k0 - 1.0) / k1, grad / k1)
}

/// Center and semi-axes (`um`) of the pressurized minicollagen nematocyst capsule
/// inside `CellType::CnidarianCnidocyte` (shared between physics exclusion and 3D rendering).
#[inline]
pub fn cnidocyte_nematocyst_capsule(morph: &CycleMorphology) -> (Vec3, Vec3) {
    let dis = morph.cnidocyte_discharge.clamp(0.0, 1.0);
    let center = Vec3::new(0.0, 1.35, -0.25);
    let semi_axes = Vec3::new(
        3.15 * (1.0 - 0.16 * dis),
        4.05 * (1.0 - 0.10 * dis),
        3.15 * (1.0 - 0.16 * dis),
    );
    (center, semi_axes)
}

/// Signed distance (`um`; `< 0` inside capsule, `> 0` outside) and outward unit normal
/// for the cnidocyte's pressurized nematocyst capsule.
#[inline]
pub fn cnidocyte_nematocyst_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    let (center, semi_axes) = cnidocyte_nematocyst_capsule(morph);
    let q = pos - center;
    let inv_r = Vec3::ONE / semi_axes;
    let inv_r2 = inv_r * inv_r;
    let u = q * inv_r;
    let k0 = u.length();
    if k0 < 1e-5 {
        return (-semi_axes.min_element(), Vec3::X);
    }
    let grad = q * inv_r2;
    let k1 = grad.length().max(1e-5);
    let sdf = k0 * (k0 - 1.0) / k1;
    let normal = grad / k1;
    (sdf, normal)
}

/// Fast scalar-only plasma-membrane signed distance (`um`; `< 0` inside, `> 0` outside),
/// optionally reusing precomputed *Amoeba proteus* lobe kinematics.
pub fn cell_envelope_sdf_only(
    pos: Vec3,
    morph: &CycleMorphology,
    amoeba_lobes: Option<&[(f32, f32, f32, f32); 6]>,
) -> f32 {
    if morph.abscission_complete
        && matches!(
            morph.cell_type,
            CellType::AnimalSomatic
                | CellType::ImmuneLeukocyte
                | CellType::PlantParenchyma
                | CellType::FungalBuddingYeast
                | CellType::ProtistAmoebaProteus
                | CellType::IntestinalEnterocyte
                | CellType::AlveolarPneumocyte
                | CellType::CiliateParamecium
                | CellType::Hepatocyte
                | CellType::PancreaticBeta
                | CellType::Bacterium
                | CellType::Cyanobacterium
                | CellType::Archaeon
                | CellType::MarineDiatom
                | CellType::Dinoflagellate
                | CellType::Euglena
        )
    {
        return separated_daughters_sdf_and_normal_for(pos, morph).0;
    }
    match morph.cell_type {
        CellType::ApicomplexanTachyzoite => apicomplexan_envelope_raw_sdf(pos, morph),
        CellType::CiliateParamecium => paramecium_envelope_raw_sdf(pos, morph),
        CellType::MammalianNeuron => neuron_envelope_raw_sdf(pos, morph),
        CellType::ProtistAmoebaProteus => {
            if let Some(lobes) = amoeba_lobes {
                amoeba_envelope_raw_sdf_cached(pos, morph, lobes)
            } else {
                let lobes = amoeba_dynamic_lobes(morph);
                amoeba_envelope_raw_sdf_cached(pos, morph, &lobes)
            }
        }
        CellType::FungalBuddingYeast => yeast_envelope_raw_sdf(pos, morph),
        CellType::PlantParenchyma => plant_envelope_sdf_and_normal(pos, morph).0,
        CellType::PlantGuardCell => guard_cell_envelope_sdf_only(pos, morph),
        CellType::Euglena => euglena_envelope_sdf_and_normal(pos, morph).0,
        CellType::AnimalSomatic
        | CellType::ImmuneLeukocyte
        | CellType::Osteocyte
        | CellType::AlveolarPneumocyte
        | CellType::Spermatozoon
        | CellType::PancreaticBeta
        | CellType::Adipocyte
        | CellType::Archaeon
        | CellType::Dinoflagellate
        | CellType::HumanOocyte
        | CellType::ReptileOvum => animal_envelope_sdf_and_normal(pos, morph).0,
        CellType::SkeletalMyocyte
        | CellType::Cardiomyocyte
        | CellType::Bacterium
        | CellType::Cyanobacterium => myocyte_envelope_sdf_and_normal(pos, morph).0,
        CellType::Photoreceptor => photoreceptor_envelope_sdf_and_normal(pos, morph).0,
        CellType::InnerEarHairCell => vertical_column_envelope_sdf_and_normal(pos, morph).0,
        CellType::Hepatocyte => hepatocyte_envelope_sdf_and_normal(pos, morph).0,
        CellType::MarineDiatom => frustule_pillbox_sdf_and_normal(pos, morph).0,
        CellType::Platelet => platelet_discoid_sdf_and_normal(pos, morph).0,
        CellType::IntestinalEnterocyte => enterocyte_envelope_sdf_and_normal(pos, morph).0,
        CellType::CnidarianCnidocyte => cnidocyte_envelope_sdf_and_normal(pos, morph).0,
        CellType::AnimalMeiosis => meiosis_envelope_raw_sdf(pos, morph),
        CellType::Erythrocyte => erythrocyte_envelope_sdf_only(pos, morph),
    }
}

/// Signed distance (`um`) and outward normal with optional cached *Amoeba proteus* lobes.
pub fn cell_envelope_sdf_and_normal_cached(
    pos: Vec3,
    morph: &CycleMorphology,
    amoeba_lobes: Option<&[(f32, f32, f32, f32); 6]>,
) -> (f32, Vec3) {
    if morph.cell_type == CellType::AnimalMeiosis && morph.meiosis_tetrad_split < 0.08 {
        return animal_envelope_sdf_and_normal(pos, morph);
    }
    if morph.abscission_complete
        && matches!(
            morph.cell_type,
            CellType::AnimalSomatic
                | CellType::ImmuneLeukocyte
                | CellType::PlantParenchyma
                | CellType::FungalBuddingYeast
                | CellType::ProtistAmoebaProteus
                | CellType::IntestinalEnterocyte
                | CellType::AlveolarPneumocyte
                | CellType::CiliateParamecium
                | CellType::Hepatocyte
                | CellType::PancreaticBeta
                | CellType::Bacterium
                | CellType::Cyanobacterium
                | CellType::Archaeon
                | CellType::MarineDiatom
                | CellType::Dinoflagellate
                | CellType::Euglena
        )
    {
        return separated_daughters_sdf_and_normal_for(pos, morph);
    }
    match morph.cell_type {
        CellType::PlantParenchyma => plant_envelope_sdf_and_normal(pos, morph),
        CellType::PlantGuardCell => guard_cell_envelope_sdf_and_normal(pos, morph),
        CellType::Euglena => euglena_envelope_sdf_and_normal(pos, morph),
        CellType::AnimalSomatic
        | CellType::ImmuneLeukocyte
        | CellType::Osteocyte
        | CellType::AlveolarPneumocyte
        | CellType::Spermatozoon
        | CellType::PancreaticBeta
        | CellType::Adipocyte
        | CellType::Archaeon
        | CellType::Dinoflagellate
        | CellType::HumanOocyte
        | CellType::ReptileOvum => animal_envelope_sdf_and_normal(pos, morph),
        CellType::SkeletalMyocyte
        | CellType::Cardiomyocyte
        | CellType::Bacterium
        | CellType::Cyanobacterium => myocyte_envelope_sdf_and_normal(pos, morph),
        CellType::Photoreceptor => photoreceptor_envelope_sdf_and_normal(pos, morph),
        CellType::InnerEarHairCell => vertical_column_envelope_sdf_and_normal(pos, morph),
        CellType::Hepatocyte => hepatocyte_envelope_sdf_and_normal(pos, morph),
        CellType::MarineDiatom => frustule_pillbox_sdf_and_normal(pos, morph),
        CellType::Platelet => platelet_discoid_sdf_and_normal(pos, morph),
        CellType::IntestinalEnterocyte => enterocyte_envelope_sdf_and_normal(pos, morph),
        CellType::CnidarianCnidocyte => cnidocyte_envelope_sdf_and_normal(pos, morph),
        CellType::Erythrocyte => erythrocyte_envelope_sdf_and_normal(pos, morph),
        CellType::AnimalMeiosis
        | CellType::ApicomplexanTachyzoite
        | CellType::CiliateParamecium
        | CellType::MammalianNeuron
        | CellType::ProtistAmoebaProteus
        | CellType::FungalBuddingYeast => {
            let local_lobes;
            let lobes_ref = if morph.cell_type == CellType::ProtistAmoebaProteus {
                if let Some(l) = amoeba_lobes {
                    Some(l)
                } else {
                    local_lobes = amoeba_dynamic_lobes(morph);
                    Some(&local_lobes)
                }
            } else {
                None
            };
            let d = cell_envelope_sdf_only(pos, morph, lobes_ref);
            let eps = if morph.cell_type == CellType::ProtistAmoebaProteus {
                0.09
            } else {
                0.08
            };
            let gx = cell_envelope_sdf_only(pos + Vec3::X * eps, morph, lobes_ref)
                - cell_envelope_sdf_only(pos - Vec3::X * eps, morph, lobes_ref);
            let gy = cell_envelope_sdf_only(pos + Vec3::Y * eps, morph, lobes_ref)
                - cell_envelope_sdf_only(pos - Vec3::Y * eps, morph, lobes_ref);
            let gz = cell_envelope_sdf_only(pos + Vec3::Z * eps, morph, lobes_ref)
                - cell_envelope_sdf_only(pos - Vec3::Z * eps, morph, lobes_ref);
            let n = Vec3::new(gx, gy, gz).normalize_or_zero();
            let fallback = if matches!(
                morph.cell_type,
                CellType::ProtistAmoebaProteus | CellType::FungalBuddingYeast
            ) {
                Vec3::X
            } else {
                Vec3::Y
            };
            (d, if n.length_squared() > 0.0 { n } else { fallback })
        }
    }
}

pub fn cell_envelope_sdf_and_normal(pos: Vec3, morph: &CycleMorphology) -> (f32, Vec3) {
    cell_envelope_sdf_and_normal_cached(pos, morph, None)
}

pub fn clamp_point_inside_cell_cached(
    mut pos: Vec3,
    morph: &CycleMorphology,
    lobes: Option<&[(f32, f32, f32, f32); 6]>,
    margin_um: f32,
) -> Vec3 {
    for _ in 0..6 {
        let (sdf, n) = cell_envelope_sdf_and_normal_cached(pos, morph, lobes);
        if sdf <= -margin_um {
            return pos;
        }
        pos -= n * (sdf + margin_um);
    }
    let sign = if pos.x < 0.0 { -1.0_f32 } else { 1.0_f32 };
    let anchor = if morph.twin_daughter_nuclei || morph.abscission_complete || morph.furrow_pinch > 0.35 {
        Vec3::new(sign * morph.centrosome_pole_x_um.min(morph.half_axis_x_um * 0.55), 0.0, 0.0)
    } else {
        Vec3::ZERO
    };
    for _ in 0..4 {
        if cell_envelope_sdf_only(pos, morph, lobes) <= -0.05 {
            break;
        }
        pos = pos.lerp(anchor, 0.50);
    }
    pos
}

pub fn clamp_point_inside_cell(pos: Vec3, morph: &CycleMorphology, margin_um: f32) -> Vec3 {
    clamp_point_inside_cell_cached(pos, morph, None, margin_um)
}

#[inline]
pub fn clamp_point_inside_cell_fast(
    mut pos: Vec3,
    morph: &CycleMorphology,
    lobes: Option<&[(f32, f32, f32, f32); 6]>,
    lut: Option<&AmoebaRadiusLut>,
    margin_um: f32,
) -> Vec3 {
    let sdf0 = if let Some(lut_ref) = lut {
        amoeba_envelope_sdf_only_lut(pos, morph, lut_ref)
    } else {
        cell_envelope_sdf_only(pos, morph, lobes)
    };
    if sdf0 <= -margin_um {
        return pos;
    }
    for _ in 0..3 {
        let (d, n) = if let Some(lut_ref) = lut {
            amoeba_envelope_sdf_and_normal_lut(pos, morph, lut_ref)
        } else {
            cell_envelope_sdf_and_normal_cached(pos, morph, lobes)
        };
        if d <= -margin_um {
            break;
        }
        pos -= n * (d + margin_um);
    }
    pos
}

pub fn active_plant_vacuoles(morph: &CycleMorphology) -> Vec<(Vec3, Vec3)> {
    match morph.cell_type {
        CellType::PlantParenchyma => {
            let s = morph.protoplast_turgor_scale;
            if morph.vacuole_bipolar_split < 0.45 {
                let shrink = 1.0 - 0.35 * morph.vacuole_bipolar_split;
                vec![(
                    Vec3::new(1.1 * s, -0.3 * s, 0.0),
                    Vec3::new(
                        morph.half_axis_x_um * 0.64 * s * shrink,
                        morph.radius_yz_um * 0.72 * s,
                        morph.radius_yz_um * 0.72 * s,
                    ),
                )]
            } else {
                let lobe_x = morph.half_axis_x_um * 0.76 * s;
                let rx = (morph.half_axis_x_um * 0.17 * s).min(2.15 * s);
                let ry = morph.radius_yz_um * 0.48 * s;
                let rz = morph.radius_yz_um * 0.52 * s;
                let y_off = -morph.radius_yz_um * 0.08 * s;
                vec![
                    (Vec3::new(-lobe_x, y_off, -0.15 * s), Vec3::new(rx, ry, rz)),
                    (Vec3::new(lobe_x, y_off, -0.15 * s), Vec3::new(rx, ry, rz)),
                ]
            }
        }
        CellType::FungalBuddingYeast => {
            // Yeast acidic polyphosphate vacuole (~9.5% vol) in mother (-6.6, -1.8, -0.8) + Vac17/Myo2p daughter vacuole in bud!
            let s = morph.protoplast_turgor_scale;
            let mut v = vec![(Vec3::new(-6.6 * s, -1.7 * s, -0.6 * s), Vec3::splat(2.35 * s))];
            if morph.yeast_bud_growth > 0.38 {
                let b_r = 1.65 * morph.yeast_bud_growth * s;
                let bud_cx = morph.yeast_neck_x_um + 5.8 * morph.yeast_bud_growth * s * 0.85;
                v.push((Vec3::new(bud_cx, -0.9 * s, -0.3 * s), Vec3::splat(b_r)));
            }
            v
        }
        CellType::ProtistAmoebaProteus => {
            // Posterior Contractile Vacuole Complex bladder (~45 um equivalent scaled in model space)
            vec![(Vec3::new(-2.8, -0.1, -1.3), Vec3::new(1.55, 1.05, 1.55))]
        }
        CellType::CiliateParamecium => {
            // Twin dorsal star-shaped Contractile Vacuole bladders (anterior +6.2, posterior -6.0)
            vec![
                (Vec3::new(6.2, 1.75, -0.35), Vec3::splat(0.95)),
                (Vec3::new(-6.0, 1.85, -0.35), Vec3::splat(0.95)),
            ]
        }
        CellType::PlantGuardCell => {
            // Turgor-responsive central vacuole nestled below the eccentric curved-guard-cell nucleus
            // that inflates asymmetrically along radial cellulose microfibrils to open the stomatal pore.
            let vac_s = (0.72 + 0.34 * morph.protoplast_turgor_scale).clamp(0.70, 1.12);
            vec![(
                Vec3::new(guard_cell_x_shift(-2.35, morph) + 0.55, -2.35, -0.10),
                Vec3::new(2.35 * vac_s, 3.30 * vac_s, 2.25 * vac_s),
            )]
        }
        CellType::AnimalSomatic
        | CellType::AnimalMeiosis
        | CellType::ImmuneLeukocyte
        | CellType::MammalianNeuron
        | CellType::ApicomplexanTachyzoite
        | CellType::Osteocyte
        | CellType::SkeletalMyocyte
        | CellType::IntestinalEnterocyte
        | CellType::AlveolarPneumocyte
        | CellType::CnidarianCnidocyte
        | CellType::Erythrocyte
        | CellType::Photoreceptor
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
        | CellType::MarineDiatom
        | CellType::Dinoflagellate
        | CellType::Euglena
        | CellType::HumanOocyte
        | CellType::ReptileOvum => Vec::new(),
    }
}

pub fn active_nuclei_spheres(morph: &CycleMorphology, base_nuc_radius_um: f32) -> Vec<(Vec3, f32)> {
    if morph.cell_type.is_anucleate() || morph.cell_type.is_prokaryote() {
        return Vec::new();
    }
    if morph.abscission_complete
        && matches!(
            morph.cell_type,
            CellType::AnimalSomatic
                | CellType::ImmuneLeukocyte
                | CellType::PlantParenchyma
                | CellType::FungalBuddingYeast
                | CellType::ProtistAmoebaProteus
                | CellType::IntestinalEnterocyte
                | CellType::AlveolarPneumocyte
                | CellType::CiliateParamecium
                | CellType::Hepatocyte
                | CellType::PancreaticBeta
                | CellType::MarineDiatom
                | CellType::Dinoflagellate
                | CellType::Euglena
        )
    {
        let sep = if morph.cell_type == CellType::FungalBuddingYeast {
            morph.daughter_separation_um.max(5.8)
        } else {
            morph.daughter_separation_um.max(6.8)
        };
        let r = (base_nuc_radius_um * 0.72).clamp(1.75, 2.35);
        return vec![(Vec3::new(-sep, 0.0, 0.0), r), (Vec3::new(sep, 0.0, 0.0), r)];
    }
    match morph.cell_type {
        CellType::FungalBuddingYeast => {
            // Closed mitosis: Nuclear envelope is ALWAYS intact (`integrity == 1.0`).
            if morph.twin_daughter_nuclei {
                let bud_nuc_x = morph.yeast_neck_x_um + 5.8 * morph.yeast_bud_growth * 0.72;
                return vec![
                    (Vec3::new(-4.2, 0.4, 0.0), 2.15),
                    (Vec3::new(bud_nuc_x, 0.2, 0.0), 1.95),
                ];
            }
            if morph.yeast_closed_dumbbell > 0.25 {
                let span = morph.yeast_closed_dumbbell;
                return vec![
                    (Vec3::new(0.4 - 3.6 * span, 0.2, 0.0), 2.05),
                    (Vec3::new(morph.yeast_neck_x_um + 3.0 * span, 0.2, 0.0), 1.85),
                ];
            }
            let neck_approach = morph.spindle_intensity.clamp(0.0, 1.0);
            let nx = -3.4 * (1.0 - neck_approach) + 0.8 * neck_approach;
            let ny = 1.1 * (1.0 - neck_approach) + 0.2 * neck_approach;
            vec![(Vec3::new(nx, ny, 0.0), 2.45)]
        }
        CellType::ApicomplexanTachyzoite => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            if morph.twin_daughter_nuclei || morph.apicomplexan_bud_growth > 0.62 {
                let z_sep = 1.15 * morph.apicomplexan_bud_growth.max(0.65);
                vec![
                    (Vec3::new(-1.8, 0.95, -z_sep), 1.48),
                    (Vec3::new(-1.8, 0.95, z_sep), 1.48),
                ]
            } else {
                vec![(Vec3::new(-2.35, 1.05, 0.0), 1.92)]
            }
        }
        CellType::CiliateParamecium => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            if morph.twin_daughter_nuclei {
                let sep = (morph.half_axis_x_um * 0.42).max(4.4);
                vec![
                    (Vec3::new(-sep, 0.45, -0.25), 1.75),
                    (Vec3::new(sep, 0.45, -0.25), 1.75),
                ]
            } else {
                vec![(Vec3::new(0.35, 0.55, -0.30), 2.35)]
            }
        }
        CellType::MammalianNeuron => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let cx = -4.2 * morph.neuron_outgrowth;
            vec![(
                Vec3::new(cx, 0.0, 0.0),
                2.35 * (0.72 + 0.28 * morph.nuclear_envelope_integrity),
            )]
        }
        CellType::ProtistAmoebaProteus => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let r_neg_x = amoeba_horizontal_radius(std::f32::consts::PI, morph).max(3.0);
            let r_pos_x = amoeba_horizontal_radius(0.0, morph).max(3.0);
            if morph.twin_daughter_nuclei {
                let r = 1.08 + 0.65 * morph.amoeba_division_sphere;
                let x_left = -(r_neg_x * 0.48).clamp(1.6, (r_neg_x - r * 1.55).max(1.6));
                let x_right = (r_pos_x * 0.48).clamp(1.6, (r_pos_x - r * 1.55).max(1.6));
                vec![
                    (Vec3::new(x_left, 0.0, 0.0), r),
                    (Vec3::new(x_right, 0.0, 0.0), r),
                ]
            } else {
                let r = 1.42 + 1.35 * morph.amoeba_division_sphere;
                vec![(Vec3::new(-0.35, 0.0, 0.0), r)]
            }
        }
        CellType::PlantParenchyma => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            if morph.twin_daughter_nuclei {
                let pole_x = (morph.centrosome_pole_x_um * 0.36)
                    .min(morph.half_axis_x_um * 0.30)
                    * morph.protoplast_turgor_scale;
                let daughter_r =
                    base_nuc_radius_um * 0.72 * (0.55 + 0.45 * morph.nuclear_envelope_integrity);
                let nuc_y = 0.55 * morph.protoplast_turgor_scale;
                vec![
                    (Vec3::new(-pole_x, nuc_y, -0.20), daughter_r),
                    (Vec3::new(pole_x, nuc_y, -0.20), daughter_r),
                ]
            } else {
                let center_mig = morph.vacuole_bipolar_split;
                let periph = Vec3::new(
                    -morph.half_axis_x_um * 0.58 * morph.protoplast_turgor_scale,
                    2.1 * morph.protoplast_turgor_scale,
                    0.0,
                );
                let pos = periph.lerp(Vec3::ZERO, center_mig);
                let r =
                    base_nuc_radius_um * 0.86 * (0.72 + 0.28 * morph.nuclear_envelope_integrity);
                vec![(pos, r)]
            }
        }
        CellType::AnimalSomatic => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            if morph.twin_daughter_nuclei {
                let pole_x =
                    (morph.centrosome_pole_x_um * 0.66).min(morph.half_axis_x_um * 0.56);
                let daughter_r =
                    base_nuc_radius_um * 0.76 * (0.55 + 0.45 * morph.nuclear_envelope_integrity);
                vec![
                    (Vec3::new(-pole_x, 0.0, 0.0), daughter_r),
                    (Vec3::new(pole_x, 0.0, 0.0), daughter_r),
                ]
            } else {
                let growth = morph.volume_scale.cbrt();
                let r =
                    base_nuc_radius_um * growth * (0.70 + 0.30 * morph.nuclear_envelope_integrity);
                vec![(Vec3::new(-0.6, 0.0, 0.0), r)]
            }
        }
        CellType::AnimalMeiosis => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            if morph.meiosis_tetrad_split >= 0.35 {
                let (cs, _) = meiosis_tetrad_lobes(morph);
                let r = 1.65 * (0.65 + 0.35 * morph.nuclear_envelope_integrity);
                return cs.into_iter().map(|c| (c, r)).collect();
            }
            if morph.twin_daughter_nuclei {
                let pole_x =
                    (morph.centrosome_pole_x_um * 0.66).min(morph.half_axis_x_um * 0.56);
                let daughter_r =
                    base_nuc_radius_um * 0.72 * (0.55 + 0.45 * morph.nuclear_envelope_integrity);
                vec![
                    (Vec3::new(-pole_x, 0.0, 0.0), daughter_r),
                    (Vec3::new(pole_x, 0.0, 0.0), daughter_r),
                ]
            } else {
                let growth = morph.volume_scale.cbrt();
                let r =
                    base_nuc_radius_um * growth * (0.70 + 0.30 * morph.nuclear_envelope_integrity);
                vec![(Vec3::new(-0.6, 0.0, 0.0), r)]
            }
        }
        CellType::ImmuneLeukocyte => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let ne_scale = 0.72 + 0.28 * morph.nuclear_envelope_integrity;
            if morph.twin_daughter_nuclei {
                let pole_x =
                    (morph.centrosome_pole_x_um * 0.64).min(morph.half_axis_x_um * 0.54);
                let daughter_r = base_nuc_radius_um * 0.70 * ne_scale;
                return vec![
                    (Vec3::new(-pole_x, 0.0, 0.0), daughter_r),
                    (Vec3::new(pole_x, 0.0, 0.0), daughter_r),
                ];
            }
            match morph.immune_subtype {
                ImmuneCellSubtype::Neutrophil => {
                    let r = 1.12 * ne_scale;
                    vec![
                        (Vec3::new(-2.85, 0.55, -0.35), r),
                        (Vec3::new(-0.95, 2.35, 0.35), r),
                        (Vec3::new(1.55, 2.00, -0.30), r),
                        (Vec3::new(2.70, -0.35, 0.35), r),
                    ]
                }
                ImmuneCellSubtype::MonocyteProgenitor | ImmuneCellSubtype::GranulocyteProgenitor => {
                    let r = 1.95 * ne_scale;
                    vec![
                        (Vec3::new(-1.3, 0.95, 0.0), r),
                        (Vec3::new(-1.3, -0.95, 0.0), r),
                    ]
                }
                ImmuneCellSubtype::PlasmaCell => {
                    vec![(Vec3::new(-3.4, 0.0, 0.0), 2.25 * ne_scale)]
                }
                ImmuneCellSubtype::HscStemProgenitor
                | ImmuneCellSubtype::CommonLymphoidProgenitor
                | ImmuneCellSubtype::ProTCellNkProgenitor
                | ImmuneCellSubtype::ProBCellProgenitor
                | ImmuneCellSubtype::CytotoxicTCell
                | ImmuneCellSubtype::NkCell
                | ImmuneCellSubtype::MemoryBCell => {
                    let r = (base_nuc_radius_um * 1.18).min(3.75) * ne_scale;
                    vec![(Vec3::new(-0.4, 0.0, 0.0), r)]
                }
                ImmuneCellSubtype::CommonMyeloidProgenitor
                | ImmuneCellSubtype::MastCell
                | ImmuneCellSubtype::Macrophage
                | ImmuneCellSubtype::DendriticCell => {
                    vec![(Vec3::new(-0.8, 0.0, 0.0), base_nuc_radius_um * 0.96 * ne_scale)]
                }
            }
        }
        CellType::Osteocyte => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let ne_scale = 0.72 + 0.28 * morph.nuclear_envelope_integrity;
            if morph.twin_daughter_nuclei {
                let pole_x = (morph.centrosome_pole_x_um * 0.50).min(morph.half_axis_x_um * 0.48);
                let daughter_r = (base_nuc_radius_um * 0.56).min(1.85) * ne_scale;
                vec![
                    (Vec3::new(-pole_x, 0.0, 0.0), daughter_r),
                    (Vec3::new(pole_x, 0.0, 0.0), daughter_r),
                ]
            } else {
                vec![(Vec3::new(-0.3, 0.0, 0.0), 2.35 * ne_scale)]
            }
        }
        CellType::SkeletalMyocyte => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let ne_scale = 0.74 + 0.26 * morph.nuclear_envelope_integrity;
            let r = 1.18 * ne_scale;
            let x_spread = (morph.half_axis_x_um * 0.54).clamp(4.8, 7.6);
            let y_periph = (morph.radius_yz_um * 0.68).clamp(3.3, 4.1);
            vec![
                (Vec3::new(-x_spread, y_periph, -0.8), r),
                (Vec3::new(0.4, -y_periph, -0.8), r),
                (Vec3::new(x_spread, y_periph, -0.8), r),
            ]
        }
        CellType::IntestinalEnterocyte => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let ne_scale = 0.72 + 0.28 * morph.nuclear_envelope_integrity;
            if morph.twin_daughter_nuclei {
                let pole_x = (morph.centrosome_pole_x_um * 0.52).min(morph.half_axis_x_um * 0.46);
                let daughter_r = 1.85 * ne_scale;
                vec![
                    (Vec3::new(-pole_x, -3.4, 0.0), daughter_r),
                    (Vec3::new(pole_x, -3.4, 0.0), daughter_r),
                ]
            } else {
                vec![(Vec3::new(-0.3, -4.4, 0.0), 2.45 * ne_scale)]
            }
        }
        CellType::AlveolarPneumocyte => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let ne_scale = 0.72 + 0.28 * morph.nuclear_envelope_integrity;
            if morph.twin_daughter_nuclei {
                let pole_x = (morph.centrosome_pole_x_um * 0.58).min(morph.half_axis_x_um * 0.50);
                let daughter_r = 1.95 * ne_scale;
                vec![
                    (Vec3::new(-pole_x, -0.6, 0.0), daughter_r),
                    (Vec3::new(pole_x, -0.6, 0.0), daughter_r),
                ]
            } else {
                vec![(Vec3::new(-1.8, -0.9, 0.0), 2.45 * ne_scale)]
            }
        }
        CellType::CnidarianCnidocyte => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let ne_scale = 0.72 + 0.28 * morph.nuclear_envelope_integrity;
            if morph.twin_daughter_nuclei {
                let pole_x = (morph.centrosome_pole_x_um * 0.48).min(morph.half_axis_x_um * 0.46);
                let daughter_r = 1.75 * ne_scale;
                vec![
                    (Vec3::new(-pole_x, -3.2, 0.0), daughter_r),
                    (Vec3::new(pole_x, -3.2, 0.0), daughter_r),
                ]
            } else {
                vec![(Vec3::new(-0.6, -4.4, -0.35), 2.05 * ne_scale)]
            }
        }
        CellType::Erythrocyte
        | CellType::Platelet
        | CellType::Bacterium
        | CellType::Cyanobacterium
        | CellType::Archaeon => Vec::new(),
        CellType::Photoreceptor => {
            vec![(Vec3::new(0.0, -3.6, 0.0), 1.85)]
        }
        CellType::InnerEarHairCell => {
            vec![(Vec3::new(0.0, -3.2, 0.0), 2.05)]
        }
        CellType::Spermatozoon => {
            // Condensed protamine-packaged haploid nucleus nestled cleanly inside the crescent acrosomal cap
            vec![(Vec3::new(-1.35, 0.0, 0.0), 2.05)]
        }
        CellType::Cardiomyocyte => vec![
            (Vec3::new(-3.8, 0.2, 0.0), 1.85),
            (Vec3::new(3.8, -0.2, 0.0), 1.85),
        ],
        CellType::Hepatocyte => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let ne_scale = 0.72 + 0.28 * morph.nuclear_envelope_integrity;
            if morph.twin_daughter_nuclei {
                let pole_x = (morph.centrosome_pole_x_um * 0.58).min(morph.half_axis_x_um * 0.52);
                vec![
                    (Vec3::new(-pole_x, 0.0, 0.0), 1.9 * ne_scale),
                    (Vec3::new(pole_x, 0.0, 0.0), 1.9 * ne_scale),
                ]
            } else {
                vec![
                    (Vec3::new(-2.4, 0.35, -0.25), 1.95 * ne_scale),
                    (Vec3::new(2.2, -0.35, 0.25), 1.95 * ne_scale),
                ]
            }
        }
        CellType::Adipocyte => {
            // White fat pushes nucleus to peripheral rim strictly clear of unilocular droplet; Brown fat holds central nucleus
            if morph.protoplast_turgor_scale < 0.85 {
                vec![(Vec3::new(-6.8, 0.35, -0.35), 1.55)]
            } else {
                vec![(Vec3::new(-0.8, 0.2, 0.0), 2.15)]
            }
        }
        CellType::PlantGuardCell => {
            let gy = 3.35_f32;
            vec![(Vec3::new(guard_cell_x_shift(gy, morph) - 1.25, gy, -0.20), 1.75)]
        }
        CellType::HumanOocyte => {
            // Eccentric cytoplasmic germinal-vesicle/pronucleus anchor clear of the cortical MII spindle
            vec![(Vec3::new(0.0, 4.2, -0.4), 1.80)]
        }
        CellType::ReptileOvum => {
            // Apical germinal vesicle nestled strictly inside the cytoplasmic blastodisc meniscus (y=8.58, ry=1.15) above the giant yolk
            vec![(Vec3::new(-0.35, 8.58, -0.18), 1.04)]
        }
        CellType::PancreaticBeta
        | CellType::MarineDiatom
        | CellType::Dinoflagellate
        | CellType::Euglena => {
            if morph.nuclear_envelope_integrity < 0.15 {
                return Vec::new();
            }
            let ne_scale = 0.72 + 0.28 * morph.nuclear_envelope_integrity;
            let nr = if morph.cell_type == CellType::MarineDiatom {
                1.85
            } else if morph.cell_type == CellType::Euglena {
                2.05
            } else {
                2.35
            } * ne_scale;
            if morph.twin_daughter_nuclei {
                let pole_x = (morph.centrosome_pole_x_um * 0.56).min(morph.half_axis_x_um * 0.48);
                vec![
                    (Vec3::new(-pole_x, 0.0, 0.0), nr * 0.82),
                    (Vec3::new(pole_x, 0.0, 0.0), nr * 0.82),
                ]
            } else {
                vec![(Vec3::new(-1.2, 0.15, 0.0), nr)]
            }
        }
    }
}

/// Shared interphase `(mtoc_primary, mtoc_secondary, golgi_base)` coordinates computed relative to
/// active nuclear spheres so the centrosome and cis-Golgi stay strictly perinuclear (never embedded
/// inside the nucleoplasm) and polarize toward the immunological synapse in CTL / NK effectors.
pub fn interphase_mtoc_and_golgi(
    ct: CellType,
    morph: &CycleMorphology,
    base_nuc_radius_um: f32,
) -> (Vec3, Vec3, Vec3) {
    let nuclei = active_nuclei_spheres(morph, base_nuc_radius_um);
    let primary_nuc = nuclei.first().copied().unwrap_or((Vec3::new(-0.6, 0.0, 0.0), base_nuc_radius_um));

    match ct {
        CellType::MammalianNeuron => {
            let sx = -4.2 * morph.neuron_outgrowth;
            (
                Vec3::new(sx + 2.45, 1.35, -0.35),
                Vec3::new(sx - 2.60, -1.05, 0.0),
                Vec3::new(sx + 2.75, 0.35, -1.15),
            )
        }
        CellType::IntestinalEnterocyte => (
            Vec3::new(0.8, -0.4, -0.4),
            Vec3::new(-1.8, -1.6, 0.2),
            Vec3::new(1.1, 0.2, -0.8),
        ),
        CellType::Osteocyte => {
            let (nc, nr) = primary_nuc;
            let mtoc_dir = Vec3::new(0.88, 0.45, -0.14).normalize();
            let golgi_dir = Vec3::new(0.95, 0.05, -0.29).normalize();
            (
                nc + mtoc_dir * (nr + 0.58),
                nc + Vec3::new(-0.82, -0.32, 0.0).normalize() * (nr + 0.58),
                nc + golgi_dir * (nr + 0.85),
            )
        }
        CellType::SkeletalMyocyte => (
            Vec3::new(-3.2, 1.6, -0.2),
            Vec3::new(3.2, -1.6, -0.2),
            Vec3::new(-4.8, 1.5, -0.6),
        ),
        CellType::AlveolarPneumocyte => (
            Vec3::new(1.8, 1.1, -0.2),
            Vec3::new(-3.2, -0.8, 0.2),
            Vec3::new(2.5, 0.2, -0.9),
        ),
        CellType::CnidarianCnidocyte => (
            Vec3::new(1.5, -2.6, -0.3),
            Vec3::new(-2.4, -2.4, 0.2),
            Vec3::new(1.85, -2.35, -0.75),
        ),
        CellType::ImmuneLeukocyte => match morph.immune_subtype {
            ImmuneCellSubtype::CytotoxicTCell | ImmuneCellSubtype::NkCell => (
                Vec3::new(4.95, 0.45, -0.25),
                Vec3::new(-4.2, -1.1, 0.0),
                Vec3::new(4.15, -0.25, -0.95),
            ),
            ImmuneCellSubtype::PlasmaCell => (
                Vec3::new(0.55, 1.15, -0.35),
                Vec3::new(-0.4, -1.4, -0.2),
                Vec3::new(-0.95, 0.35, -0.45),
            ),
            ImmuneCellSubtype::Neutrophil => (
                Vec3::new(0.15, 0.15, -0.45),
                Vec3::new(-1.2, -1.35, -0.2),
                Vec3::new(0.65, -0.95, -1.05),
            ),
            ImmuneCellSubtype::MonocyteProgenitor | ImmuneCellSubtype::GranulocyteProgenitor => (
                Vec3::new(1.55, 0.35, -0.35),
                Vec3::new(-3.5, -0.8, 0.0),
                Vec3::new(2.25, -0.35, -1.05),
            ),
            _ => {
                let (nc, nr) = primary_nuc;
                let mtoc_dir = Vec3::new(0.78, 0.56, -0.18).normalize();
                let golgi_dir = Vec3::new(0.95, 0.08, -0.28).normalize();
                let opp_dir = Vec3::new(-0.84, -0.48, -0.10).normalize();
                (
                    nc + mtoc_dir * (nr + 0.72),
                    nc + opp_dir * (nr + 0.72),
                    nc + golgi_dir * (nr + 0.72),
                )
            }
        },
        CellType::Photoreceptor => {
            let (nc, nr) = primary_nuc;
            // Basal body MTOC docked directly at the base of the 9+0 connecting cilium (-0.9, 1.65, 0.0)
            // while Golgi sits supranuclear in the inner-segment myoid trafficking rhodopsin vesicles upward.
            (
                Vec3::new(-0.9, 1.65, 0.0),
                nc + Vec3::new(-0.45, -(nr + 0.65), 0.15),
                nc + Vec3::new(0.95, nr + 0.55, -0.65),
            )
        }
        CellType::InnerEarHairCell => {
            let (nc, nr) = primary_nuc;
            (
                nc + Vec3::new(0.45, nr + 0.68, -0.25),
                nc + Vec3::new(-0.45, -(nr + 0.65), 0.15),
                nc + Vec3::new(0.85, nr + 0.55, -0.65),
            )
        }
        CellType::Spermatozoon => {
            // Proximal centriole docked cleanly at the posterior nuclear implantation fossa / neck
            (
                Vec3::new(3.55, 0.0, 0.0),
                Vec3::new(4.35, 0.0, 0.0),
                Vec3::new(-3.45, 0.0, 0.0),
            )
        }
        CellType::Adipocyte => {
            let (nc, nr) = primary_nuc;
            (
                nc + Vec3::new(0.35, nr + 0.65, -0.20),
                nc + Vec3::new(-0.30, -(nr + 0.65), 0.15),
                nc + Vec3::new(0.80, nr + 0.50, -0.65),
            )
        }
        CellType::PlantGuardCell => {
            let (nc, nr) = primary_nuc;
            (
                nc + Vec3::new(0.55, nr + 0.60, -0.20),
                nc + Vec3::new(-(nr + 0.55), -0.45, 0.15),
                nc + Vec3::new(nr + 0.70, 0.25, -0.55),
            )
        }
        CellType::HumanOocyte => {
            let (nc, nr) = primary_nuc;
            (
                nc + Vec3::new(nr + 0.65, 0.35, -0.20),
                nc + Vec3::new(-(nr + 0.65), -0.35, 0.20),
                nc + Vec3::new(nr + 0.85, -0.30, -0.55),
            )
        }
        CellType::Hepatocyte => (
            Vec3::new(0.0, 2.75, -0.35),
            Vec3::new(-2.4, -2.55, 0.20),
            Vec3::new(0.0, 2.95, -0.85),
        ),
        CellType::ReptileOvum => {
            let (nc, nr) = primary_nuc;
            (
                nc + Vec3::new(nr + 0.55, -0.12, -0.12),
                nc + Vec3::new(-(nr + 0.55), -0.12, 0.12),
                nc + Vec3::new(nr + 0.72, -0.18, -0.22),
            )
        }
        _ => {
            let (nc, nr) = primary_nuc;
            let mtoc_dir = Vec3::new(0.78, 0.56, -0.18).normalize();
            let golgi_dir = Vec3::new(0.95, 0.08, -0.28).normalize();
            let opp_dir = Vec3::new(-0.84, -0.48, -0.10).normalize();
            (
                nc + mtoc_dir * (nr + 0.72),
                nc + opp_dir * (nr + 0.72),
                nc + golgi_dir * (nr + 0.72),
            )
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MicrotubuleRole {
    InterphaseRadial,
    PlantCorticalHoop,
    YeastForminActinCable,
    YeastIntranuclearSpindle,
    AstralPolar,
    KinetochoreFiber,
    InterpolarMidzone,
    PhragmoplastArray,
    AmoebaFountainStream,
    NeuronAxonalNeurotubule,
    NeuronDendriticMicrotubule,
    ParameciumPostoralRibbon,
    ParameciumIntranuclearDivision,
    ApicomplexanSubpellicularMt,
    ApicomplexanCentroconeSpindle,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MicrotubuleTrack {
    pub id: u32,
    pub role: MicrotubuleRole,
    pub p0_minus: Vec3,
    pub p1_ctrl: Vec3,
    pub p2_ctrl: Vec3,
    pub p3_plus: Vec3,
    pub length_um: f32,
}

impl MicrotubuleTrack {
    pub fn sample_point_and_tangent(&self, s: f32) -> (Vec3, Vec3) {
        let t = s.clamp(0.0, 1.0);
        let omt = 1.0 - t;
        let pos = omt * omt * omt * self.p0_minus
            + 3.0 * omt * omt * t * self.p1_ctrl
            + 3.0 * omt * t * t * self.p2_ctrl
            + t * t * t * self.p3_plus;

        let deriv = 3.0 * omt * omt * (self.p1_ctrl - self.p0_minus)
            + 6.0 * omt * t * (self.p2_ctrl - self.p1_ctrl)
            + 3.0 * t * t * (self.p3_plus - self.p2_ctrl);
        (pos, deriv.normalize_or_zero())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MotorPolarity {
    Kinesin1PlusEnd,
    DyneinMinusEnd,
    MyosinXiCyclosis,
    YeastMyo2Polarized,
    AmoebaSolGelStream,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotorCargoVesicle {
    pub id: u32,
    pub polarity: MotorPolarity,
    pub track_index: usize,
    pub track_s: f32,
    pub position_um: Vec3,
    pub velocity_um_s: Vec3,
    pub radius_um: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobileOrganelle {
    pub id: u32,
    pub kind: OrganelleKind,
    pub position_um: Vec3,
    pub velocity_um_s: Vec3,
    pub orientation: Quat,
    pub radius_um: f32,
    pub aspect_ratio: f32,
    pub lumen_ph: f32,
    pub membrane_potential_mv: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChromosomePair {
    pub index: u32,
    pub plate_yz_unit: [f32; 2],
    pub interphase_offset_unit: [f32; 3],
    pub left_chromatid_pos_um: Vec3,
    pub right_chromatid_pos_um: Vec3,
    pub condensation: f32,
    pub replicated: bool,
    pub separated: bool,
}

mod serde_bool_array_39 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(arr: &[bool; 39], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        arr.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[bool; 39], D::Error>
    where
        D: Deserializer<'de>,
    {
        let vec = Vec::<bool>::deserialize(deserializer)?;
        vec.try_into().map_err(|v: Vec<bool>| {
            serde::de::Error::invalid_length(v.len(), &"an array of 39 booleans")
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisibilityConfig {
    #[serde(with = "serde_bool_array_39")]
    pub visible: [bool; 39],
    pub show_fluid_streamlines: bool,
    pub show_velocity_vectors: bool,
    pub cutaway_mode: CutawayMode,
    #[serde(default)]
    pub slice_z_um: f32,
    #[serde(default)]
    pub microscopy_mode: MicroscopyMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MicroscopyMode {
    #[default]
    BioPbr,
    ConfocalFluorescence,
    CryoEm,
}

impl MicroscopyMode {
    pub const ALL: [MicroscopyMode; 3] = [
        Self::BioPbr,
        Self::ConfocalFluorescence,
        Self::CryoEm,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::BioPbr => "PBR",
            Self::ConfocalFluorescence => "Confocal",
            Self::CryoEm => "Cryo-EM",
        }
    }

    pub fn shader_id(self) -> f32 {
        match self {
            Self::BioPbr => 0.0,
            Self::ConfocalFluorescence => 1.0,
            Self::CryoEm => 2.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CutawayMode {
    EquatorialWedge,
    CoronalHalf,
    IntactCell,
    InteractiveZSlice,
}

impl Default for VisibilityConfig {
    fn default() -> Self {
        Self {
            visible: [true; 39],
            show_fluid_streamlines: true,
            show_velocity_vectors: false,
            cutaway_mode: CutawayMode::EquatorialWedge,
            slice_z_um: 0.0,
            microscopy_mode: MicroscopyMode::BioPbr,
        }
    }
}

impl VisibilityConfig {
    pub fn is_visible(&self, kind: OrganelleKind) -> bool {
        let idx = OrganelleKind::ALL
            .iter()
            .position(|&k| k == kind)
            .unwrap_or(0);
        self.visible[idx]
    }

    pub fn set_visible(&mut self, kind: OrganelleKind, state: bool) {
        if let Some(idx) = OrganelleKind::ALL.iter().position(|&k| k == kind) {
            self.visible[idx] = state;
        }
    }
}
