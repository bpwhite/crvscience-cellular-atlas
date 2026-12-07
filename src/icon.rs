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
//! Procedural native desktop icon for Cellular Atlas (CytoHearth v1.7.0):
//! bioluminescent lipid bilayer sphere, nuclear chromatin envelope, and
//! peripheral mitochondria/organelle fluorescence accents.

/// Generates a crisp 64x64 RGBA cellular emblem.
pub fn app_icon_rgba_64() -> Vec<u8> {
    let w = 64usize;
    let h = 64usize;
    let mut rgba = vec![0u8; w * h * 4];
    let cx = 31.5_f64;
    let cy = 31.5_f64;

    for y in 0..h {
        for x in 0..w {
            let dx = (x as f64) - cx;
            let dy = (y as f64) - cy;
            let r = dx.hypot(dy);
            let angle = dy.atan2(dx);

            // Rounded-square dark navy badge SDF
            let sx = dx.abs() - 22.0;
            let sy = dy.abs() - 22.0;
            let box_sdf = sx.max(0.0).hypot(sy.max(0.0)) + sx.max(sy).min(0.0) - 6.0;
            let bg_alpha = (0.5 - box_sdf).clamp(0.0, 1.0);

            let radial_t = (1.0 - (r / 42.0).clamp(0.0, 1.0)).powf(1.3);
            let mut cr = 9.0 + 16.0 * radial_t;
            let mut cg = 22.0 + 38.0 * radial_t;
            let mut cb = 36.0 + 54.0 * radial_t;

            // Cell plasma membrane lipid-bilayer ring with subtle sinusoidal undulation
            let mem_r = 20.5 + 1.0 * (5.0 * angle).cos();
            let mem_dist = (r - mem_r).abs();
            let mem_glow = (-(mem_dist * mem_dist) / 2.6).exp();
            cr += 32.0 * mem_glow;
            cg += 205.0 * mem_glow;
            cb += 185.0 * mem_glow;

            // Interior cytosol translucent tint
            let in_cell = ((mem_r - r) * 0.7).clamp(0.0, 1.0);
            cr += 10.0 * in_cell;
            cg += 36.0 * in_cell;
            cb += 48.0 * in_cell;

            // Off-center glowing Nucleus & golden Nucleolus
            let ndx = dx + 3.2;
            let ndy = dy + 2.4;
            let nr = ndx.hypot(ndy);
            let nuc_fill = (-(nr * nr) / 62.0).exp();
            let nuc_rim = (-((nr - 7.8).powi(2)) / 2.2).exp();
            let nucleolus = (-((ndx + 1.5).hypot(ndy - 1.2)).powi(2) / 9.5).exp();
            cr += 130.0 * nuc_fill + 195.0 * nucleolus;
            cg += 95.0 * nuc_fill + 165.0 * nucleolus;
            cb += 220.0 * nuc_fill + 225.0 * nuc_rim;

            // Peripheral Mitochondria (coral-amber) & Lysosome/Chloroplast accents
            let m1 = (-(dx - 11.5).hypot(dy + 8.5).powi(2) / 10.0).exp();
            let m2 = (-(dx + 12.0).hypot(dy - 9.5).powi(2) / 10.0).exp();
            let m3 = (-(dx - 9.5).hypot(dy - 11.5).powi(2) / 8.5).exp();
            cr += 235.0 * (m1 + 0.85 * m2) + 45.0 * m3;
            cg += 110.0 * (m1 + 0.85 * m2) + 215.0 * m3;
            cb += 65.0 * (m1 + 0.85 * m2) + 145.0 * m3;

            let idx = (y * w + x) * 4;
            rgba[idx] = cr.clamp(0.0, 255.0).round() as u8;
            rgba[idx + 1] = cg.clamp(0.0, 255.0).round() as u8;
            rgba[idx + 2] = cb.clamp(0.0, 255.0).round() as u8;
            rgba[idx + 3] = (bg_alpha * 255.0).round() as u8;
        }
    }

    rgba
}

#[cfg(not(target_os = "android"))]
pub fn app_egui_icon() -> eframe::egui::IconData {
    eframe::egui::IconData {
        rgba: app_icon_rgba_64(),
        width: 64,
        height: 64,
    }
}
