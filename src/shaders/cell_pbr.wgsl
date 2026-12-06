// CytoHearth v1.6.0 — wgpu 24.0 Bio-Microscopy PBR / Subsurface Organelle, Cutaway Membrane, & Blit Shader

struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    // x = cutaway_mode (0=wedge, 1=coronal, 2=intact, 3=z_slice), y = time_s, z = stain_mode, w = slice_z_um
    render_flags: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct VertexInput {
    @location(0) local_pos: vec3<f32>,
    @location(1) local_normal: vec3<f32>,
};

struct InstanceInput {
    @location(2) model_col0: vec4<f32>,
    @location(3) model_col1: vec4<f32>,
    @location(4) model_col2: vec4<f32>,
    @location(5) model_col3: vec4<f32>,
    @location(6) base_color: vec4<f32>,
    // x = kind_id (<2.5 = cutaway-clipped shell), y = subsurface_wrap, z = fresnel_boost, w = surface_pattern_id
    @location(7) mat_params: vec4<f32>,
};

struct SurfaceVertexInput {
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) base_color: vec4<f32>,
    @location(3) mat_params: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) local_pos: vec3<f32>,
    @location(3) base_color: vec4<f32>,
    @location(4) mat_params: vec4<f32>,
};

@vertex
fn vs_instanced(vert: VertexInput, inst: InstanceInput) -> VertexOutput {
    let model = mat4x4<f32>(
        inst.model_col0,
        inst.model_col1,
        inst.model_col2,
        inst.model_col3,
    );
    let world_p4 = model * vec4<f32>(vert.local_pos, 1.0);
    let inv_sq = vec3<f32>(
        1.0 / max(dot(inst.model_col0.xyz, inst.model_col0.xyz), 1e-6),
        1.0 / max(dot(inst.model_col1.xyz, inst.model_col1.xyz), 1e-6),
        1.0 / max(dot(inst.model_col2.xyz, inst.model_col2.xyz), 1e-6),
    );
    let normal_mat = mat3x3<f32>(
        inst.model_col0.xyz * inv_sq.x,
        inst.model_col1.xyz * inv_sq.y,
        inst.model_col2.xyz * inv_sq.z,
    );
    var out: VertexOutput;
    out.clip_pos = camera.view_proj * world_p4;
    out.world_pos = world_p4.xyz;
    out.world_normal = normalize(normal_mat * vert.local_normal);
    out.local_pos = vert.local_pos;
    out.base_color = inst.base_color;
    out.mat_params = inst.mat_params;
    return out;
}

@vertex
fn vs_surface(vert: SurfaceVertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_pos = camera.view_proj * vec4<f32>(vert.world_pos, 1.0);
    out.world_pos = vert.world_pos;
    out.world_normal = normalize(vert.world_normal);
    out.local_pos = vert.world_pos * 0.25;
    out.base_color = vert.base_color;
    out.mat_params = vert.mat_params;
    return out;
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + vec3<f32>(b))) / (x * (c * x + vec3<f32>(d)) + vec3<f32>(e)), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let cutaway = i32(round(camera.render_flags.x));
    let pattern_id = i32(round(in.mat_params.w));
    let is_clipped_shell = in.mat_params.x < 2.5;
    let is_outer_membrane = in.mat_params.x < 1.75;
    let is_double_bilayer = is_outer_membrane || pattern_id == 3;
    let is_cutaway_particle = in.mat_params.x > 2.1 && in.mat_params.x < 2.4;
    var cut_rim = 0.0;
    if cutaway == 3 {
        if in.world_pos.z > camera.render_flags.w {
            discard;
        }
        let d_slice = abs(in.world_pos.z - camera.render_flags.w);
        let slice_w = select(0.085, 0.15, is_outer_membrane);
        cut_rim = smoothstep(slice_w, 0.0, d_slice) * 0.62;
    } else if is_clipped_shell {
        if cutaway == 0 && in.world_pos.y > -0.10 && in.world_pos.z > 0.0 {
            discard;
        }
        if cutaway == 1 && in.world_pos.z > 0.0 {
            discard;
        }
        if !is_cutaway_particle {
            let rim_w = select(0.065, 0.11, is_double_bilayer);
            if cutaway == 0 {
                let d_y = abs(in.world_pos.y + 0.10);
                let d_z = abs(in.world_pos.z);
                let edge_band = min(
                    select(10.0, d_y, in.world_pos.z >= -0.05),
                    select(10.0, d_z, in.world_pos.y >= -0.15),
                );
                let outer_band = smoothstep(rim_w, 0.0, edge_band);
                let inner_band = smoothstep(0.032, 0.0, abs(edge_band - 0.048));
                cut_rim = outer_band * 0.42 + select(0.0, inner_band * 0.28, is_double_bilayer);
            } else if cutaway == 1 {
                let edge_band = abs(in.world_pos.z);
                let outer_band = smoothstep(rim_w, 0.0, edge_band);
                let inner_band = smoothstep(0.032, 0.0, abs(edge_band - 0.048));
                cut_rim = outer_band * 0.42 + select(0.0, inner_band * 0.28, is_double_bilayer);
            }
        }
    }

    var n = normalize(in.world_normal);
    let inner_face = !front_facing;
    if inner_face {
        n = -n;
    }

    let v = normalize(camera.eye_pos.xyz - in.world_pos);
    let key_dir = normalize(vec3<f32>(0.50, 0.78, 0.38));
    let fill_dir = normalize(vec3<f32>(-0.62, -0.28, 0.72));
    let back_dir = normalize(vec3<f32>(0.10, 0.45, -0.88));

    let wrap = clamp(in.mat_params.y, 0.0, 0.85);
    let ndotl_key = max((dot(n, key_dir) + wrap) / (1.0 + wrap), 0.0);
    let ndotl_fill = max(dot(n, fill_dir), 0.0);
    let ndotl_back = max(dot(n, back_dir), 0.0);
    let ndotv = max(dot(n, v), 0.0);

    var albedo = in.base_color.rgb;
    let is_z_section_interior = cutaway == 3 && inner_face && !is_outer_membrane;
    var spec_pow = 40.0;
    var spec_strength = 0.24;

    if pattern_id == 1 {
        // Mitochondrion smooth bean OMM outside; interdigitating serpentine cristae fold loops inside cutaway
        let win_mask = smoothstep(-0.08, 0.16, in.local_pos.y)
            * smoothstep(-0.10, 0.14, in.local_pos.z)
            * smoothstep(0.76, 0.56, abs(in.local_pos.x));
        let in_win = select(win_mask, 1.0, is_z_section_interior);
        // Alternating top/bottom invaginated serpentine folds rather than uniform breadstick stripes
        let serp_x = in.local_pos.x * 10.5 + sin(in.local_pos.y * 4.5) * 0.85;
        let fold_crest = 1.0 - smoothstep(0.08, 0.42, abs(sin(serp_x)));
        let psi_glow = clamp(in.mat_params.z, 0.05, 1.0);
        let matrix_col = mix(vec3<f32>(0.24, 0.11, 0.08), vec3<f32>(0.54, 0.22, 0.10), psi_glow);
        let imm_ridge = mix(vec3<f32>(0.76, 0.46, 0.22), vec3<f32>(0.98, 0.72, 0.28), psi_glow);
        let omm_smooth = albedo * (1.04 + 0.06 * sin(in.local_pos.y * 2.0));
        let inner_col = mix(matrix_col, imm_ridge, fold_crest);
        albedo = mix(omm_smooth, inner_col, in_win);
        spec_pow = mix(64.0, 32.0, in_win);
        spec_strength = mix(0.32, 0.18, in_win);
    } else if pattern_id == 2 {
        // Chloroplast internal 5-stack thylakoid grana coins, stromal lamellae, and starch granule
        let p_xz = in.local_pos.xz;
        let d0 = length(p_xz - vec2<f32>(-0.42, -0.16));
        let d1 = length(p_xz - vec2<f32>(0.04, 0.24));
        let d2 = length(p_xz - vec2<f32>(0.44, -0.10));
        let d3 = length(p_xz - vec2<f32>(-0.12, -0.28));
        let d4 = length(p_xz - vec2<f32>(0.18, -0.04));
        let min_d = min(min(min(d0, d1), min(d2, d3)), d4);
        let in_granum = smoothstep(0.19, 0.12, min_d);
        let coin_band = 0.5 + 0.5 * sin(in.local_pos.y * 78.0);
        let lamella = smoothstep(0.42, 0.86, 0.5 + 0.5 * sin(in.local_pos.y * 34.0 + in.local_pos.x * 6.0)) * 0.18;
        let grana_col = mix(vec3<f32>(0.12, 0.40, 0.21), vec3<f32>(0.34, 0.72, 0.40), coin_band);
        albedo = mix(albedo * (0.86 + lamella), grana_col, in_granum * 0.78);
        let d_starch = length(p_xz - vec2<f32>(-0.24, 0.20));
        let in_starch = smoothstep(0.15, 0.08, d_starch) * smoothstep(0.36, 0.08, abs(in.local_pos.y));
        albedo = mix(albedo, vec3<f32>(0.86, 0.88, 0.74), in_starch * 0.52);
        spec_pow = 42.0;
        spec_strength = 0.22;
    } else if pattern_id == 9 {
        // Golgi cisternal fenestrated lipid-bilayer micro-texture with warm rim specular sheen
        let fen = smoothstep(0.45, 0.86, 0.5 + 0.5 * sin(in.world_pos.x * 18.0 + in.world_pos.z * 6.0) * cos(in.world_pos.y * 18.0));
        albedo = mix(albedo * 0.90, albedo * 1.18 + vec3<f32>(0.10, 0.06, 0.01), fen * 0.36);
        spec_pow = 46.0;
        spec_strength = 0.28;
    } else if pattern_id == 3 {
        // Nuclear envelope octagonal Nuclear Pore Complex (NPC) basket sheen + lamina relief
        let p_npc = in.local_pos * 13.5;
        let cell_val = sin(p_npc.x) * sin(p_npc.y) * cos(p_npc.z);
        let pore_ring = smoothstep(0.18, 0.05, abs(cell_val - 0.56)) * step(0.25, cell_val);
        let pore_core = smoothstep(0.68, 0.88, cell_val);
        albedo = mix(albedo, albedo * 1.28 + vec3<f32>(0.10, 0.14, 0.20), pore_ring * 0.34);
        albedo = mix(albedo, albedo * 0.80, pore_core * 0.24);
        spec_pow = 54.0;
        spec_strength = 0.26;
    } else if pattern_id == 4 {
        // Rough ER Sec61 fine membrane ripple + subtle ribosome granulation
        let gran = smoothstep(0.62, 0.90, sin(in.world_pos.x * 11.0) * cos(in.world_pos.y * 11.0) * sin(in.world_pos.z * 11.0));
        albedo = mix(albedo * 0.92, albedo * 1.18 + vec3<f32>(0.10, 0.12, 0.06), gran * 0.28);
        spec_pow = 22.0;
        spec_strength = 0.12;
    } else if pattern_id == 5 {
        // Bilayer / Cell wall semipermeable membrane with delicate thickness cue
        let wave = 0.5 + 0.5 * sin(in.world_pos.x * 0.55 + in.world_pos.y * 0.45);
        albedo = mix(albedo * 0.92, albedo * 1.10 + vec3<f32>(0.04, 0.08, 0.12), wave * 0.20);
        spec_pow = 72.0;
        spec_strength = 0.32;
    } else if pattern_id == 6 {
        // Chromosome Giemsa cytogenetic G-banding
        let band = smoothstep(0.30, 0.75, 0.5 + 0.5 * sin(in.local_pos.x * 11.0));
        albedo = mix(albedo * 0.68, vec3<f32>(0.84, 0.68, 0.88), band * 0.38);
        spec_pow = 24.0;
        spec_strength = 0.14;
    } else if pattern_id == 7 {
        // 3D isotropic granular component (GC) & dense fibrillar center (DFC) RNP micro-clusters
        let p = in.local_pos * 7.5;
        let g1 = sin(p.x) * cos(p.y) + sin(p.y) * cos(p.z) + sin(p.z) * cos(p.x);
        let q = vec3<f32>(
            p.x * 0.866 - p.z * 0.500,
            p.y * 0.819 + p.z * 0.574,
            p.z * 0.766 - p.x * 0.643,
        ) * 1.75;
        let g2 = sin(q.x) * cos(q.y) + sin(q.y) * cos(q.z) + sin(q.z) * cos(q.x);
        let gran = clamp(0.5 + 0.22 * g1 + 0.14 * g2, 0.0, 1.0);
        albedo = mix(albedo * 0.78, albedo * 1.20, gran * 0.44);
        spec_pow = 22.0;
        spec_strength = 0.12;
    } else if pattern_id == 8 {
        // Crisp crystalline facet sheen (triuret / guanine crystals)
        spec_pow = 96.0;
        spec_strength = 0.55;
    } else if pattern_id == 11 {
        // Plant Cell Plate: central lamellar callose maturation + peripheral fenestrated tubulo-vesicular pores
        let r_plate = length(in.world_pos.yz);
        let ang_plate = atan2(in.world_pos.z, in.world_pos.y);
        let ring_band = 0.5 + 0.5 * sin(r_plate * 5.2);
        let tvn_pore = smoothstep(0.42, 0.86, 0.5 + 0.5 * sin(r_plate * 9.5) * cos(ang_plate * 14.0));
        let outer_zone = smoothstep(1.8, 5.2, r_plate);
        albedo = mix(albedo * (0.90 + 0.16 * ring_band), vec3<f32>(0.94, 0.78, 0.44), outer_zone * tvn_pore * 0.42);
        spec_pow = 48.0;
        spec_strength = 0.24;
    } else if pattern_id == 12 {
        // Cnidocyte Pressurized Minicollagen Nematocyst Capsule: disulfide-crosslinked tri-axial fibril weave
        let p_mc = in.local_pos * 18.0;
        let w1 = sin(p_mc.x + p_mc.y * 0.58);
        let w2 = sin(p_mc.z - p_mc.y * 0.58);
        let w3 = cos((p_mc.x - p_mc.z) * 0.85 + p_mc.y * 1.15);
        let weave = smoothstep(0.32, 0.84, 0.5 + 0.22 * (w1 * w2 + w3));
        albedo = mix(albedo * 0.86, albedo * 1.22 + vec3<f32>(0.08, 0.18, 0.16), weave * 0.48);
        spec_pow = 64.0;
        spec_strength = 0.34;
    } else if pattern_id == 13 {
        // Alveolar Type II Pneumocyte DPPC Surfactant Lamellar Body: concentric phospholipid onion-ring bilayers
        let p_lb = in.local_pos;
        let r_eq = length(vec2<f32>(p_lb.x, p_lb.z));
        let lam_band = 0.5 + 0.5 * sin(p_lb.y * 26.0 + r_eq * 14.0);
        let lam_ridge = smoothstep(0.28, 0.78, lam_band);
        albedo = mix(albedo * 0.74, vec3<f32>(0.98, 0.96, 0.84), lam_ridge * 0.52);
        spec_pow = 58.0;
        spec_strength = 0.30;
    } else if pattern_id == 14 {
        // Skeletal Myocyte Myosin-II A-Band Thick Filament: 14.3 nm 3-start helical S1 crown banding + smooth bare H-zone
        let bare_h_mask = smoothstep(0.10, 0.22, abs(in.local_pos.x));
        let theta = atan2(in.local_pos.z, in.local_pos.y);
        let crown = 0.5 + 0.5 * sin(in.local_pos.x * 42.0 + theta * 3.0);
        let crown_ridge = smoothstep(0.32, 0.82, crown) * bare_h_mask;
        albedo = mix(albedo * 0.84, albedo * 1.24 + vec3<f32>(0.10, 0.04, 0.03), crown_ridge * 0.48);
        spec_pow = mix(36.0, 56.0, crown_ridge);
        spec_strength = mix(0.20, 0.34, crown_ridge);
    } else if pattern_id == 15 {
        // Macrolecithal Lipovitellin Yolk: circadian white/yellow yolk strata + fine yolk-platelet granulation
        let p_yolk = in.local_pos;
        let ripple = 0.45 * sin(p_yolk.x * 7.5) * cos(p_yolk.z * 7.5);
        let strata = 0.5 + 0.5 * sin(p_yolk.y * 22.0 + ripple);
        let band = smoothstep(0.26, 0.78, strata);
        let platelet = smoothstep(0.40, 0.86, 0.5 + 0.5 * sin(p_yolk.x * 26.0) * cos(p_yolk.y * 24.0) * sin(p_yolk.z * 26.0));
        let light_yolk = albedo * 1.12 + vec3<f32>(0.08, 0.06, 0.02);
        let deep_yolk = albedo * vec3<f32>(0.84, 0.72, 0.56);
        albedo = mix(deep_yolk, light_yolk, band * 0.65 + platelet * 0.16);
        spec_pow = 38.0;
        spec_strength = 0.20;
    } else if pattern_id == 16 {
        // Mammalian Zona Pellucida (ZP1-ZP3): cross-linked filamentous glycoprotein matrix pores
        let p_zp = in.local_pos * 18.0;
        let f1 = sin(p_zp.x + p_zp.y * 0.62) * cos(p_zp.z - p_zp.y * 0.48);
        let f2 = cos(p_zp.y * 1.15 - p_zp.z * 0.72) * sin(p_zp.x * 0.82);
        let mesh_weave = smoothstep(0.28, 0.82, 0.5 + 0.35 * (f1 + f2));
        albedo = mix(albedo * 0.86, albedo * 1.18 + vec3<f32>(0.06, 0.05, 0.04), mesh_weave * 0.52);
        spec_pow = 62.0;
        spec_strength = 0.28;
    } else if pattern_id == 17 {
        // Retinal Rod Photoreceptor Outer-Segment Disc: rhodopsin GPCR micro-rafts & peripherin-2 hairpin rim sheen
        let r_disc = length(in.local_pos.xz);
        let ang_disc = atan2(in.local_pos.z, in.local_pos.x);
        let opsin_raft = smoothstep(0.28, 0.82, 0.5 + 0.32 * sin(r_disc * 18.0 + ang_disc * 5.0) * cos(r_disc * 11.0 - ang_disc * 7.0));
        let rim_sheen = smoothstep(0.76, 0.98, r_disc);
        albedo = mix(albedo * 0.86, albedo * 1.18 + vec3<f32>(0.08, 0.04, 0.12), opsin_raft * 0.42 + rim_sheen * 0.35);
        spec_pow = mix(44.0, 76.0, rim_sheen);
        spec_strength = mix(0.22, 0.40, rim_sheen);
    } else if pattern_id == 18 {
        // Marine Diatom Opaline Biogenic Silica Frustule (SiO2·nH2O): hexagonal areolae pore lattice & photonic iridescence
        let p_si = in.world_pos * 2.65;
        let h1 = sin(p_si.x) * cos(p_si.z * 0.866 + p_si.x * 0.5);
        let h2 = sin(p_si.y * 2.2) * cos(p_si.x * 0.866 - p_si.z * 0.5);
        let pore_grid = smoothstep(0.26, 0.82, 0.5 + 0.32 * (h1 + h2));
        let irid_phase = (1.0 - ndotv) * 4.2 + length(in.world_pos.xz) * 0.25;
        let irid_tint = vec3<f32>(
            0.50 + 0.50 * sin(irid_phase),
            0.60 + 0.40 * sin(irid_phase + 2.1),
            0.70 + 0.30 * sin(irid_phase + 4.2),
        );
        albedo = mix(albedo * 0.84, albedo * 1.16 + irid_tint * 0.16, pore_grid * 0.52);
        spec_pow = 88.0;
        spec_strength = 0.44;
    } else if pattern_id == 19 {
        // Spermatozoon Helical Mitochondrial Sheath: end-to-end mitochondrial gyre seams & inner cristae micro-bands
        let gyre_phase = in.world_pos.x * 16.5 + atan2(in.world_pos.z, in.world_pos.y) * 2.0;
        let seam = smoothstep(0.18, 0.72, abs(sin(gyre_phase)));
        let crista = 0.5 + 0.5 * sin(in.local_pos.x * 24.0 + in.local_pos.y * 8.0);
        let deep_om = albedo * vec3<f32>(0.68, 0.58, 0.52);
        let bright_gyre = albedo * 1.18 + vec3<f32>(0.14, 0.07, 0.02);
        albedo = mix(deep_om, bright_gyre, seam * (0.62 + 0.38 * crista));
        spec_pow = 54.0;
        spec_strength = 0.30;
    } else if pattern_id == 20 {
        // Gram-negative Peptidoglycan Sacculus & Outer LPS Membrane: cross-linked glycan-peptide mesh + OmpF porins
        let p_pg = in.world_pos * 3.8;
        let glycan = sin(p_pg.x * 1.4) * cos(p_pg.y * 1.2 + p_pg.z * 1.2);
        let peptide = cos(p_pg.y * 1.6 - p_pg.z * 1.4) * sin(p_pg.x * 0.9);
        let murein_mesh = smoothstep(0.28, 0.82, 0.5 + 0.32 * (glycan + peptide));
        let porin = smoothstep(0.76, 0.94, sin(p_pg.x * 2.1) * sin(p_pg.y * 2.1) * cos(p_pg.z * 2.1));
        albedo = mix(albedo * 0.86, albedo * 1.18 + vec3<f32>(0.05, 0.12, 0.06), murein_mesh * 0.52);
        albedo = mix(albedo, albedo * 0.74, porin * 0.28);
        spec_pow = 66.0;
        spec_strength = 0.30;
    } else if pattern_id == 21 {
        // Dinoflagellate Cellulosic Thecal Armor Plates: Kofoid polygonal plate sutures + trichocyst pore dimples
        let p_th = in.world_pos * 1.15;
        let s1 = abs(sin(p_th.x * 0.85 + p_th.z * 0.52));
        let s2 = abs(sin(p_th.z * 0.85 - p_th.x * 0.52 + p_th.y * 0.44));
        let s3 = abs(sin(p_th.y * 0.78 - p_th.x * 0.36));
        let plate_edge = 1.0 - smoothstep(0.05, 0.19, min(min(s1, s2), s3));
        let pore_grid = sin(in.world_pos.x * 5.2) * cos(in.world_pos.y * 5.2) * sin(in.world_pos.z * 5.2);
        let trichocyst_pore = smoothstep(0.70, 0.92, pore_grid);
        let bio_tint = vec3<f32>(0.10, 0.24, 0.30) * (0.45 + 0.55 * (1.0 - ndotv));
        albedo = mix(albedo * 0.88, albedo * 1.24 + bio_tint, plate_edge * 0.58);
        albedo = mix(albedo, albedo * 0.72, trichocyst_pore * 0.30);
        spec_pow = 78.0;
        spec_strength = 0.38;
    } else if pattern_id == 22 {
        // Archaeal Hexagonal S-Layer Glycoprotein Lattice + Violet Bacteriorhodopsin Trimer Patches
        let p_sl = in.world_pos * 2.85;
        let q1 = abs(sin(p_sl.x + p_sl.y * 0.577));
        let q2 = abs(sin(p_sl.z - p_sl.y * 0.577));
        let q3 = abs(sin(p_sl.x - p_sl.z + p_sl.y * 0.866));
        let hex_ridge = 1.0 - smoothstep(0.08, 0.28, min(min(q1, q2), q3));
        let domain_patch = smoothstep(0.45, 0.88, sin(in.world_pos.x * 0.7) * cos(in.world_pos.z * 0.7));
        albedo = mix(albedo * 0.88, albedo * 1.22 + vec3<f32>(0.12, 0.04, 0.16), hex_ridge * 0.46 + domain_patch * 0.24);
        spec_pow = 72.0;
        spec_strength = 0.36;
    } else if pattern_id == 23 {
        // Cyanobacterial Concentric Thylakoid Lamellae & Phycobilisome Rods
        let r_cyl = length(in.world_pos.yz);
        let lam_wave = 0.5 + 0.5 * sin(r_cyl * 7.8 + sin(in.world_pos.x * 1.6) * 0.45);
        let pbs = smoothstep(0.68, 0.92, sin(in.world_pos.x * 5.2) * cos(atan2(in.world_pos.z, in.world_pos.y) * 9.0));
        albedo = mix(albedo * 0.86, vec3<f32>(0.18, 0.88, 0.72), lam_wave * 0.42);
        albedo = mix(albedo, vec3<f32>(0.42, 0.74, 0.98), pbs * 0.38);
        spec_pow = 48.0;
        spec_strength = 0.24;
    } else if pattern_id == 24 {
        // Euglena Helical Proteinaceous Pellicle Strips (Articulated Interlocking Grooves)
        let theta_eu = atan2(in.world_pos.z, in.world_pos.y);
        let helic = 0.5 + 0.5 * sin(theta_eu * 12.0 + in.world_pos.x * 1.45);
        let groove = smoothstep(0.18, 0.84, helic);
        albedo = mix(albedo * 0.80, albedo * 1.20 + vec3<f32>(0.04, 0.14, 0.08), groove * 0.52);
        spec_pow = mix(36.0, 68.0, groove);
        spec_strength = mix(0.18, 0.34, groove);
    }

    let half_vec = normalize(key_dir + v);
    let spec = select(pow(max(dot(n, half_vec), 0.0), spec_pow) * spec_strength, 0.0, is_z_section_interior);
    let fresnel = select(pow(1.0 - ndotv, 2.8) * in.mat_params.z, 0.0, is_z_section_interior);

    // Directional microscopy studio lighting (warm key + cool fill + rim + vertical cavity AO)
    let key_col = vec3<f32>(1.04, 1.00, 0.94);
    let fill_col = vec3<f32>(0.68, 0.82, 1.02);
    let cavity_ao = 0.86 + 0.14 * smoothstep(-0.65, 0.85, n.y);
    let hemi_col = mix(vec3<f32>(0.18, 0.21, 0.28), vec3<f32>(0.34, 0.37, 0.44), n.y * 0.5 + 0.5) * cavity_ao;

    var lit = albedo * (hemi_col + key_col * (ndotl_key * 0.78) + fill_col * (ndotl_fill * 0.30) + vec3<f32>(ndotl_back * 0.18))
        + key_col * spec
        + albedo * fresnel * 0.65
        + select(vec3<f32>(0.76, 0.92, 0.98), vec3<f32>(0.42, 0.96, 1.00), cutaway == 3) * cut_rim;

    if is_z_section_interior {
        // Optical cross-section interior fill preserving ultrastructural patterns on Z-sliced organelles
        lit = albedo * (0.40 + 0.34 * ndotl_key + 0.14 * ndotl_fill)
            + vec3<f32>(0.46, 0.98, 1.00) * (cut_rim * 0.82);
    } else if inner_face {
        lit *= 0.74;
    }

    // Gentle microscopy depth fog (pushed back so wide & Environment framings remain crisp)
    let stain_mode = i32(round(camera.render_flags.z));
    let dist = length(camera.eye_pos.xyz - in.world_pos);
    let fog = smoothstep(52.0, 145.0, dist) * 0.28;
    var bg = vec3<f32>(0.031, 0.047, 0.078);
    if stain_mode == 1 {
        bg = vec3<f32>(0.005, 0.008, 0.015);
    } else if stain_mode == 2 {
        bg = vec3<f32>(0.038, 0.044, 0.054);
    }
    lit = mix(lit, bg, fog);
    lit = aces_filmic(lit);

    var alpha = in.base_color.a + fresnel * 0.42 + cut_rim * 0.50;
    if is_outer_membrane && (pattern_id == 5 || pattern_id == 16 || pattern_id == 18 || pattern_id == 20 || pattern_id == 21 || pattern_id == 22 || pattern_id == 23 || pattern_id == 24) {
        let back_fade = select(1.0, 0.80, inner_face);
        alpha = clamp((in.base_color.a * 0.70 * back_fade) + fresnel * 0.48 + cut_rim * 0.56, 0.07, 0.88);
    } else if is_clipped_shell && (pattern_id == 5 || pattern_id == 15 || pattern_id == 18 || pattern_id == 20 || pattern_id == 21 || pattern_id == 22 || pattern_id == 23 || pattern_id == 24) && inner_face {
        alpha = clamp((in.base_color.a * 0.82) + fresnel * 0.36 + cut_rim * 0.48, 0.06, 0.92);
    } else {
        alpha = clamp(alpha, 0.06, 1.0);
    }

    if stain_mode == 1 {
        // Confocal Fluorescence mode: DAPI nucleus/chromatin, MitoTracker dPsi_m cristae, Chlorophyll, Golgi GM130, ER Calnexin
        let rim = pow(1.0 - ndotv, 1.8) * 0.95 + 0.30;
        if pattern_id == 3 || pattern_id == 6 || pattern_id == 7 {
            let boost = select(1.05, 1.55, pattern_id == 6 || pattern_id == 7);
            let luma_mod = clamp(dot(albedo, vec3<f32>(0.33, 0.34, 0.33)) * 1.65, 0.58, 1.24);
            lit = vec3<f32>(0.12, 0.32, 1.00) * (0.48 + 0.88 * rim) * boost * luma_mod;
            if pattern_id == 3 {
                lit += vec3<f32>(0.24, 0.56, 1.00) * cut_rim * 0.42;
            }
        } else if pattern_id == 1 {
            let mito_amp = clamp(in.mat_params.z * 1.4, 0.14, 1.25);
            let serp_x = in.local_pos.x * 10.5 + sin(in.local_pos.y * 4.5) * 0.85;
            let ridge_t = 1.0 - smoothstep(0.08, 0.44, abs(sin(serp_x)));
            let mito_col = mix(vec3<f32>(0.92, 0.18, 0.05), vec3<f32>(1.00, 0.58, 0.14), ridge_t);
            lit = mito_col * mito_amp * (0.52 + 0.72 * rim);
        } else if pattern_id == 2 {
            let grana_luma = clamp(dot(albedo, vec3<f32>(0.25, 0.55, 0.20)) * 2.1, 0.52, 1.32);
            lit = vec3<f32>(0.15, 0.95, 0.35) * grana_luma * (0.55 + 0.65 * rim);
        } else if pattern_id == 9 {
            let fen = smoothstep(0.45, 0.86, 0.5 + 0.5 * sin(in.world_pos.x * 18.0 + in.world_pos.z * 6.0) * cos(in.world_pos.y * 18.0));
            let golgi_tint = mix(vec3<f32>(0.92, 0.56, 0.10), vec3<f32>(1.00, 0.80, 0.22), fen);
            lit = golgi_tint * (0.52 + 0.78 * rim);
        } else if pattern_id == 4 {
            lit = vec3<f32>(0.14, 0.82, 0.90) * (0.48 + 0.72 * rim);
        } else if pattern_id == 16 {
            // WGA-lectin / anti-ZP3 filamentous glycoprotein Zona Pellucida fluorescence
            let p_zp = in.local_pos * 18.0;
            let weave = smoothstep(0.28, 0.82, 0.5 + 0.35 * (sin(p_zp.x + p_zp.y * 0.62) * cos(p_zp.z - p_zp.y * 0.48)));
            lit = mix(vec3<f32>(0.76, 0.68, 0.24), vec3<f32>(0.42, 0.96, 0.88), weave * 0.55) * (fresnel * 0.72 + cut_rim * 0.75 + 0.22);
            alpha = clamp(fresnel * 0.48 + cut_rim * 0.48 + 0.06, 0.06, 0.58);
        } else if is_outer_membrane {
            lit = vec3<f32>(0.12, 0.55, 0.72) * (fresnel * 0.65 + cut_rim * 0.70 + 0.12);
            alpha = clamp(fresnel * 0.45 + cut_rim * 0.45 + 0.05, 0.05, 0.55);
        } else if pattern_id == 10 {
            // Alexa-488 anti-alpha-tubulin confocal microtubule channel
            lit = vec3<f32>(0.16, 1.00, 0.54) * (0.68 + 0.82 * rim);
        } else if pattern_id == 11 {
            // Aniline-Blue / FM4-64 callose & nascent cell plate fluorescence
            let r_plate = length(in.world_pos.yz);
            let ring_band = 0.5 + 0.5 * sin(r_plate * 5.2);
            lit = mix(vec3<f32>(0.24, 0.88, 0.98), vec3<f32>(0.98, 0.78, 0.24), ring_band * 0.55) * (0.55 + 0.70 * rim);
        } else if pattern_id == 12 {
            // Minicollagen capsule wall anti-Ncol1 / poly-gamma-glutamate cyan fluorescence
            let p_mc = in.local_pos * 18.0;
            let weave = smoothstep(0.32, 0.84, 0.5 + 0.22 * (sin(p_mc.x + p_mc.y * 0.58) * sin(p_mc.z - p_mc.y * 0.58)));
            lit = mix(vec3<f32>(0.14, 0.84, 0.92), vec3<f32>(0.44, 1.00, 0.94), weave) * (0.52 + 0.82 * rim);
        } else if pattern_id == 13 {
            // Nile-Red / BODIPY-PC neutral-lipid lamellar surfactant body fluorescence
            let lam_band = 0.5 + 0.5 * sin(in.local_pos.y * 26.0 + length(in.local_pos.xz) * 14.0);
            lit = mix(vec3<f32>(0.96, 0.64, 0.16), vec3<f32>(1.00, 0.92, 0.48), lam_band) * (0.54 + 0.76 * rim);
        } else if pattern_id == 14 {
            // Alexa-594 anti-Myosin Heavy Chain (MYH2) A-band helical crown fluorescence
            let bare_h_mask = smoothstep(0.10, 0.22, abs(in.local_pos.x));
            let theta = atan2(in.local_pos.z, in.local_pos.y);
            let crown = (0.5 + 0.5 * sin(in.local_pos.x * 42.0 + theta * 3.0)) * bare_h_mask;
            lit = mix(vec3<f32>(0.82, 0.14, 0.30), vec3<f32>(1.00, 0.42, 0.56), crown) * (0.52 + 0.78 * rim);
        } else if pattern_id == 15 {
            // Nile-Red / BODIPY-493 neutral-lipid concentric lipovitellin yolk strata fluorescence
            let strata = 0.5 + 0.5 * sin(in.local_pos.y * 22.0 + 0.45 * sin(in.local_pos.x * 7.5) * cos(in.local_pos.z * 7.5));
            lit = mix(vec3<f32>(0.88, 0.48, 0.08), vec3<f32>(1.00, 0.88, 0.34), strata) * (0.50 + 0.74 * rim);
        } else if pattern_id == 17 {
            // Alexa-568 anti-Rhodopsin outer-segment disc fluorescence
            let r_disc = length(in.local_pos.xz);
            let rim_sheen = smoothstep(0.74, 0.98, r_disc);
            lit = mix(vec3<f32>(0.74, 0.16, 0.92), vec3<f32>(1.00, 0.54, 0.98), rim_sheen) * (0.56 + 0.82 * rim);
        } else if pattern_id == 18 {
            // PDMPO-stained biogenic silica frustule cyan-emerald fluorescence
            let p_si = in.world_pos * 2.65;
            let pore_grid = smoothstep(0.26, 0.82, 0.5 + 0.32 * (sin(p_si.x) * cos(p_si.z * 0.866 + p_si.x * 0.5)));
            lit = mix(vec3<f32>(0.12, 0.74, 0.86), vec3<f32>(0.42, 1.00, 0.82), pore_grid * 0.60) * (fresnel * 0.76 + cut_rim * 0.78 + 0.24);
            alpha = clamp(fresnel * 0.48 + cut_rim * 0.48 + 0.07, 0.06, 0.62);
        } else if pattern_id == 19 {
            // MitoTracker Red-Orange helical midpiece mitochondrial sheath fluorescence
            let gyre_phase = in.world_pos.x * 16.5 + atan2(in.world_pos.z, in.world_pos.y) * 2.0;
            let seam = smoothstep(0.18, 0.72, abs(sin(gyre_phase)));
            lit = mix(vec3<f32>(0.88, 0.16, 0.04), vec3<f32>(1.00, 0.56, 0.14), seam) * (0.56 + 0.78 * rim);
        } else if pattern_id == 20 {
            // WGA-Alexa488 / FM4-64 Gram-negative peptidoglycan & outer LPS membrane fluorescence
            let p_pg = in.world_pos * 3.8;
            let murein_mesh = smoothstep(0.28, 0.82, 0.5 + 0.32 * (sin(p_pg.x * 1.4) * cos(p_pg.y * 1.2 + p_pg.z * 1.2)));
            lit = mix(vec3<f32>(0.10, 0.68, 0.44), vec3<f32>(0.36, 1.00, 0.64), murein_mesh * 0.58) * (fresnel * 0.74 + cut_rim * 0.76 + 0.20);
            alpha = clamp(fresnel * 0.46 + cut_rim * 0.46 + 0.06, 0.06, 0.58);
        } else if pattern_id == 21 {
            // Calcofluor-White / Solophenyl Flavine cellulosic dinoflagellate thecal armor fluorescence
            let p_th = in.world_pos * 1.15;
            let s1 = abs(sin(p_th.x * 0.85 + p_th.z * 0.52));
            let s2 = abs(sin(p_th.z * 0.85 - p_th.x * 0.52 + p_th.y * 0.44));
            let plate_edge = 1.0 - smoothstep(0.05, 0.19, min(s1, s2));
            lit = mix(vec3<f32>(0.10, 0.62, 0.92), vec3<f32>(0.52, 0.96, 1.00), plate_edge * 0.72) * (fresnel * 0.76 + cut_rim * 0.76 + 0.22);
            alpha = clamp(fresnel * 0.46 + cut_rim * 0.46 + 0.07, 0.06, 0.60);
        } else if pattern_id == 22 {
            // Hexagonal archaeal S-layer lectin/violet bacteriorhodopsin fluorescence
            let p_sl = in.world_pos * 2.85;
            let hex_ridge = 1.0 - smoothstep(0.08, 0.28, min(abs(sin(p_sl.x + p_sl.y * 0.577)), abs(sin(p_sl.z - p_sl.y * 0.577))));
            lit = mix(vec3<f32>(0.56, 0.22, 0.88), vec3<f32>(0.88, 0.58, 1.00), hex_ridge * 0.65) * (fresnel * 0.76 + cut_rim * 0.74 + 0.20);
            alpha = clamp(fresnel * 0.46 + cut_rim * 0.46 + 0.07, 0.06, 0.60);
        } else if pattern_id == 23 {
            // Phycobilisome / chlorophyll-a crimson-cyan cyanobacterial autofluorescence
            let r_cyl = length(in.world_pos.yz);
            let lam_wave = 0.5 + 0.5 * sin(r_cyl * 7.8);
            lit = mix(vec3<f32>(0.14, 0.86, 0.72), vec3<f32>(0.92, 0.34, 0.62), lam_wave * 0.55) * (0.56 + 0.78 * rim);
        } else if pattern_id == 24 {
            // Euglena helical pellicle strip autofluorescence
            let helic = 0.5 + 0.5 * sin(atan2(in.world_pos.z, in.world_pos.y) * 12.0 + in.world_pos.x * 1.45);
            lit = mix(vec3<f32>(0.16, 0.78, 0.56), vec3<f32>(0.48, 0.98, 0.76), smoothstep(0.2, 0.8, helic)) * (fresnel * 0.72 + cut_rim * 0.74 + 0.18);
            alpha = clamp(fresnel * 0.44 + cut_rim * 0.44 + 0.06, 0.06, 0.56);
        } else {
            let sat = pow(max(in.base_color.rgb, vec3<f32>(0.02)), vec3<f32>(1.45));
            let fluor = sat / max(max(sat.r, max(sat.g, sat.b)), 0.08);
            lit = fluor * (0.50 + 0.80 * rim);
        }
        if cutaway == 3 {
            lit += vec3<f32>(0.45, 0.95, 1.00) * cut_rim * 0.50;
        }
        lit = aces_filmic(lit * 1.15);
    } else if stain_mode == 2 {
        // Cryo-EM / Cryo-ET phase-contrast electron-tomography mode (no plastic specular)
        let base_luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
        let edge = 1.0 - ndotv;
        let phase_bright = pow(edge, 2.3);
        let phase_dark = smoothstep(0.28, 0.62, edge) * (1.0 - smoothstep(0.62, 0.92, edge));
        let beam_shade = 0.28 + 0.48 * ndotl_key + 0.20 * ndotl_fill;
        var density = base_luma * beam_shade;
        if pattern_id == 1 {
            // Cryo-ET mitochondrial outer membrane (OMM) + exposed serpentine cristae baffles inside cutaway/Z-slice
            let win_mask = smoothstep(-0.12, 0.14, in.local_pos.y)
                * smoothstep(-0.08, 0.14, in.local_pos.z)
                * smoothstep(0.82, 0.64, abs(in.local_pos.x));
            let in_win = select(win_mask, 1.0, is_z_section_interior);
            let serp_x = in.local_pos.x * 10.5 + sin(in.local_pos.y * 4.5) * 0.85;
            let ridge = 1.0 - smoothstep(0.08, 0.44, abs(sin(serp_x)));
            let crista_d = mix(0.26, 0.66, ridge) * beam_shade;
            let omm_d = (0.38 + 0.24 * base_luma) * beam_shade;
            density = clamp(mix(omm_d, crista_d, in_win) + phase_bright * 0.30 - phase_dark * 0.12, 0.0, 1.0);
        } else if pattern_id == 2 {
            // Chloroplast thylakoid grana electron density
            density = clamp(base_luma * beam_shade * 1.15 + phase_bright * 0.24, 0.0, 1.0);
        } else if pattern_id == 6 || pattern_id == 7 {
            // Condensed chromatin & fibrillar nucleolus high electron scattering
            density = clamp(base_luma * beam_shade * 1.28 + phase_bright * 0.18, 0.0, 1.0);
        } else if pattern_id == 11 {
            // Callose/vesicle fusion lattice in plant cell plate
            let r_plate = length(in.world_pos.yz);
            let lattice = smoothstep(0.35, 0.85, 0.5 + 0.5 * sin(r_plate * 8.0));
            density = clamp((0.46 + 0.24 * lattice) * beam_shade + phase_bright * 0.34, 0.0, 1.0);
        } else if pattern_id == 12 {
            // High-density disulfide-crosslinked minicollagen capsule wall in Cryo-EM
            let p_mc = in.local_pos * 18.0;
            let weave = smoothstep(0.32, 0.84, 0.5 + 0.22 * (sin(p_mc.x + p_mc.y * 0.58) * sin(p_mc.z - p_mc.y * 0.58)));
            density = clamp((0.42 + 0.26 * weave) * beam_shade + phase_bright * 0.52 - phase_dark * 0.14, 0.0, 1.0);
        } else if pattern_id == 13 {
            // Classic alternating osmophilic electron-dense phospholipid lamellae in Cryo-EM
            let lam_band = smoothstep(0.28, 0.78, 0.5 + 0.5 * sin(in.local_pos.y * 26.0 + length(in.local_pos.xz) * 14.0));
            density = clamp(mix(0.24, 0.76, lam_band) * beam_shade + phase_bright * 0.30, 0.0, 1.0);
        } else if pattern_id == 14 {
            // 14.3 nm myosin-II thick filament crown electron-density repeats in Cryo-EM
            let bare_h_mask = smoothstep(0.10, 0.22, abs(in.local_pos.x));
            let theta = atan2(in.local_pos.z, in.local_pos.y);
            let crown = smoothstep(0.32, 0.82, 0.5 + 0.5 * sin(in.local_pos.x * 42.0 + theta * 3.0)) * bare_h_mask;
            density = clamp((0.36 + 0.36 * crown) * beam_shade + phase_bright * 0.32 - phase_dark * 0.08, 0.0, 1.0);
        } else if pattern_id == 15 {
            // Osmophilic alternating white/yellow lipovitellin yolk platelet strata in Cryo-EM
            let strata = smoothstep(0.26, 0.78, 0.5 + 0.5 * sin(in.local_pos.y * 22.0 + 0.45 * sin(in.local_pos.x * 7.5) * cos(in.local_pos.z * 7.5)));
            density = clamp(mix(0.30, 0.70, strata) * beam_shade + phase_bright * 0.30 + cut_rim * 0.36, 0.0, 1.0);
        } else if pattern_id == 16 {
            // Fibrous ZP1-ZP3 glycoprotein meshwork electron scattering in Cryo-EM
            let p_zp = in.local_pos * 18.0;
            let weave = smoothstep(0.28, 0.82, 0.5 + 0.35 * (sin(p_zp.x + p_zp.y * 0.62) * cos(p_zp.z - p_zp.y * 0.48)));
            density = clamp((0.26 + 0.24 * weave) * beam_shade + phase_bright * 0.50 - phase_dark * 0.14 + cut_rim * 0.40, 0.0, 1.0);
        } else if pattern_id == 17 {
            // High-density stacked double-membrane rhodopsin disc bilayers in Cryo-EM
            let r_disc = length(in.local_pos.xz);
            let rim_sheen = smoothstep(0.76, 0.98, r_disc);
            density = clamp((0.40 + 0.34 * rim_sheen) * beam_shade + phase_bright * 0.44 - phase_dark * 0.10, 0.0, 1.0);
        } else if pattern_id == 18 {
            // High-Z biogenic silica frustule hexagonal areolae electron-scattering contrast in Cryo-EM
            let p_si = in.world_pos * 2.65;
            let pore_grid = smoothstep(0.26, 0.82, 0.5 + 0.32 * (sin(p_si.x) * cos(p_si.z * 0.866 + p_si.x * 0.5)));
            density = clamp((0.34 + 0.36 * pore_grid) * beam_shade + phase_bright * 0.54 - phase_dark * 0.12 + cut_rim * 0.42, 0.0, 1.0);
        } else if pattern_id == 19 {
            // High-density coiled midpiece mitochondrial gyres & cristae repeats in Cryo-EM
            let gyre_phase = in.world_pos.x * 16.5 + atan2(in.world_pos.z, in.world_pos.y) * 2.0;
            let seam = smoothstep(0.18, 0.72, abs(sin(gyre_phase)));
            density = clamp((0.34 + 0.36 * seam) * beam_shade + phase_bright * 0.36 - phase_dark * 0.10, 0.0, 1.0);
        } else if pattern_id == 20 {
            // Electron-dense Gram-negative peptidoglycan sacculus & LPS outer leaflet in Cryo-EM
            let p_pg = in.world_pos * 3.8;
            let murein_mesh = smoothstep(0.28, 0.82, 0.5 + 0.32 * (sin(p_pg.x * 1.4) * cos(p_pg.y * 1.2 + p_pg.z * 1.2)));
            density = clamp((0.30 + 0.28 * murein_mesh) * beam_shade + phase_bright * 0.54 - phase_dark * 0.14 + cut_rim * 0.42, 0.0, 1.0);
        } else if pattern_id == 21 {
            // Electron-dense cellulosic amphiesmal thecal armor plates & sutures in Cryo-EM
            let p_th = in.world_pos * 1.15;
            let s1 = abs(sin(p_th.x * 0.85 + p_th.z * 0.52));
            let s2 = abs(sin(p_th.z * 0.85 - p_th.x * 0.52 + p_th.y * 0.44));
            let plate_edge = 1.0 - smoothstep(0.05, 0.19, min(s1, s2));
            density = clamp((0.32 + 0.34 * plate_edge) * beam_shade + phase_bright * 0.52 - phase_dark * 0.14 + cut_rim * 0.42, 0.0, 1.0);
        } else if pattern_id == 22 {
            // Hexagonal crystalline S-layer periodic lattice contrast in Cryo-EM
            let p_sl = in.world_pos * 2.85;
            let hex_ridge = 1.0 - smoothstep(0.08, 0.28, min(abs(sin(p_sl.x + p_sl.y * 0.577)), abs(sin(p_sl.z - p_sl.y * 0.577))));
            density = clamp((0.34 + 0.32 * hex_ridge) * beam_shade + phase_bright * 0.52 - phase_dark * 0.14 + cut_rim * 0.42, 0.0, 1.0);
        } else if pattern_id == 23 {
            // High-contrast concentric thylakoid membrane sheets & phycobilisomes in Cryo-ET
            let lam_wave = 0.5 + 0.5 * sin(length(in.world_pos.yz) * 7.8);
            density = clamp((0.30 + 0.38 * lam_wave) * beam_shade + phase_bright * 0.38 - phase_dark * 0.10, 0.0, 1.0);
        } else if pattern_id == 24 {
            // Serrated interlocking helical pellicle strips in Euglena Cryo-EM
            let helic = 0.5 + 0.5 * sin(atan2(in.world_pos.z, in.world_pos.y) * 12.0 + in.world_pos.x * 1.45);
            density = clamp((0.28 + 0.34 * helic) * beam_shade + phase_bright * 0.50 - phase_dark * 0.12 + cut_rim * 0.40, 0.0, 1.0);
        } else if pattern_id == 10 {
            // 25 nm tubulin microtubule wall protofilament scattering density in Cryo-EM
            density = clamp(base_luma * beam_shade * 1.18 + phase_bright * 0.30 - phase_dark * 0.08, 0.0, 1.0);
        } else if is_outer_membrane || pattern_id == 3 || pattern_id == 4 || pattern_id == 5 || pattern_id == 9 {
            // Lipid bilayers & cisternal membranes: sharp Fresnel phase-contrast double fringe + Cryo-ET NPC/ribosome/Golgi density
            var mem_base = select(base_luma * beam_shade * 0.95, 0.22 * beam_shade, is_outer_membrane);
            if pattern_id == 3 {
                let p_npc = in.local_pos * 13.5;
                let npc = smoothstep(0.18, 0.04, abs(sin(p_npc.x) * sin(p_npc.y) * cos(p_npc.z) - 0.56));
                mem_base += npc * 0.16 * beam_shade;
            } else if pattern_id == 4 {
                let gran = smoothstep(0.62, 0.90, sin(in.world_pos.x * 11.0) * cos(in.world_pos.y * 11.0) * sin(in.world_pos.z * 11.0));
                mem_base += gran * 0.22 * beam_shade;
            } else if pattern_id == 9 {
                let fen = smoothstep(0.45, 0.86, 0.5 + 0.5 * sin(in.world_pos.x * 18.0 + in.world_pos.z * 6.0) * cos(in.world_pos.y * 18.0));
                mem_base *= 0.86 + 0.28 * fen;
            }
            density = clamp(mem_base + phase_bright * 0.56 - phase_dark * 0.18 + cut_rim * 0.40, 0.0, 1.0);
        } else {
            density = clamp(density * 1.04 + phase_bright * 0.24 - phase_dark * 0.08, 0.0, 1.0);
        }
        if is_z_section_interior {
            let z_luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
            density = clamp(z_luma * 0.54 + cut_rim * 0.42, 0.0, 1.0);
        } else if inner_face {
            density *= 0.76;
        }
        let em_tone = smoothstep(0.03, 0.94, density);
        let cryo_col = vec3<f32>(0.84, 0.89, 0.94) * em_tone;
        lit = aces_filmic(mix(cryo_col, vec3<f32>(0.038, 0.044, 0.054), fog));
    }

    // Smooth translucent attachment-seam fade-in (identity 1.0 for all standard surfaces with base_color.a >= 0.06)
    let skirt_fade = smoothstep(0.0, 0.06, in.base_color.a);
    alpha *= skirt_fade;

    return vec4<f32>(lit, alpha);
}

// Fullscreen blit pass from offscreen 3D depth-buffered render target into egui pass
struct BlitOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0)
var blit_tex: texture_2d<f32>;
@group(0) @binding(1)
var blit_sampler: sampler;

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOutput {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: BlitOutput;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_blit(in: BlitOutput) -> @location(0) vec4<f32> {
    let c = textureSample(blit_tex, blit_sampler, in.uv);
    return vec4<f32>(c.rgb, 1.0);
}
