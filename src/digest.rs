// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

#![forbid(unsafe_code)]
//! Deterministic Cross-Lineage Verification Digest across all 32 Cellular Lineages
//! (`CellType::ALL`), coupled Stokes fluid telemetry, and pure-Rust FIPS 180-4 SHA-256
//! integrity checksums (zero external crypto dependencies).

use crate::cell_cycle::CellCycleStage;
use crate::palette::{CellType, OrganelleKind};
use crate::physics::{IntracellularWorld, PerformanceProfile};
use serde::{Deserialize, Serialize};

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Pure safe-Rust FIPS 180-4 SHA-256 hex digest helper.
pub fn sha256_hex(input: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = input.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let b = i * 4;
            w[i] = u32::from_be_bytes([chunk[b], chunk[b + 1], chunk[b + 2], chunk[b + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageDigestRow {
    pub index: usize,
    pub short_name: String,
    pub label: String,
    pub stage_code: String,
    pub length_um: f32,
    pub organelle_count: usize,
    pub fluid_rms_um_s: f32,
    pub reynolds_number: f32,
    pub mito_delta_psi_mv: f32,
    pub lysosome_ph: f32,
    pub atp_production_mm_s: f32,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossLineageDigest {
    pub app: String,
    pub crate_name: String,
    pub version: String,
    pub lineage_count: usize,
    pub organelle_palette_count: usize,
    pub steps_per_lineage: usize,
    pub lineages: Vec<LineageDigestRow>,
    pub composite_sha256: String,
}

pub fn build_cross_lineage_digest(steps: usize) -> CrossLineageDigest {
    let sim_steps = steps.clamp(4, 120);
    let mut rows = Vec::with_capacity(CellType::ALL.len());
    let mut digest_input = String::from("cyto-hearth:1.7.0");

    for (idx, &ct) in CellType::ALL.iter().enumerate() {
        let mut world = IntracellularWorld::new_with_type(42, ct);
        world.set_performance_profile(PerformanceProfile::DesktopHigh);
        let stage = if ct.is_post_mitotic_g0() {
            CellCycleStage::G0Quiescence
        } else {
            CellCycleStage::G1Growth
        };
        world.set_cell_cycle_stage(stage);

        for _ in 0..sim_steps {
            world.step_physics(0.02);
        }

        let stable = world.fluid.rms_speed_um_s.is_finite()
            && world.fluid.reynolds_number.is_finite()
            && world.mean_mito_delta_psi_mv.is_finite()
            && world.mean_lysosome_ph.is_finite()
            && !world.mobile_organelles.is_empty();

        let status = if stable { "PASS" } else { "FAIL" }.to_string();
        let row = LineageDigestRow {
            index: idx + 1,
            short_name: ct.short_label().to_string(),
            label: ct.label().to_string(),
            stage_code: world.cycle.current_stage().short_code().to_string(),
            length_um: ct.characteristic_length_um(),
            organelle_count: world.mobile_organelles.len(),
            fluid_rms_um_s: world.fluid.rms_speed_um_s,
            reynolds_number: world.fluid.reynolds_number,
            mito_delta_psi_mv: world.mean_mito_delta_psi_mv,
            lysosome_ph: world.mean_lysosome_ph,
            atp_production_mm_s: world.atp_production_mm_s,
            status,
        };

        digest_input.push_str(&format!(
            "|{}:{}:{}:{}:{:.4}:{:.2e}:{:.2}:{:.2}",
            row.index,
            row.short_name,
            row.stage_code,
            row.organelle_count,
            row.fluid_rms_um_s,
            row.reynolds_number,
            row.mito_delta_psi_mv,
            row.lysosome_ph
        ));
        rows.push(row);
    }

    let composite_sha256 = sha256_hex(digest_input.as_bytes());
    CrossLineageDigest {
        app: "Cellular Atlas (CytoHearth)".to_string(),
        crate_name: "cyto-hearth".to_string(),
        version: "1.7.0".to_string(),
        lineage_count: rows.len(),
        organelle_palette_count: OrganelleKind::ALL.len(),
        steps_per_lineage: sim_steps,
        lineages: rows,
        composite_sha256,
    }
}

pub fn digest_to_json(digest: &CrossLineageDigest) -> String {
    serde_json::to_string_pretty(digest).unwrap_or_else(|_| "{}".to_string())
}

pub fn digest_to_csv(digest: &CrossLineageDigest) -> String {
    let mut out = String::from(
        "index,short_name,label,stage_code,length_um,organelle_count,fluid_rms_um_s,reynolds_number,mito_delta_psi_mv,lysosome_ph,atp_production_mm_s,status\n",
    );
    for r in &digest.lineages {
        let esc_label = r.label.replace('"', "\"\"");
        let esc_short = r.short_name.replace('"', "\"\"");
        out.push_str(&format!(
            "{},\"{}\",\"{}\",\"{}\",{:.2},{},{:.5},{:.4e},{:.3},{:.3},{:.4},\"{}\"\n",
            r.index,
            esc_short,
            esc_label,
            r.stage_code,
            r.length_um,
            r.organelle_count,
            r.fluid_rms_um_s,
            r.reynolds_number,
            r.mito_delta_psi_mv,
            r.lysosome_ph,
            r.atp_production_mm_s,
            r.status
        ));
    }
    out
}
