//! Offline About & Privacy Policy modals modeled after sibling CRV Science Android releases.

use egui::{Color32, RichText};

pub const COPYRIGHT: &str = "© 2026 CRV Science. All rights reserved.";
pub const WEBSITE: &str = "crvscience.com";
pub const CONTACT_EMAIL: &str = "bpcwhite@gmail.com";
pub const PRIVACY_URL: &str = "https://crvscience.com/cytohearth/privacy";
pub const PRIVACY_POLICY_MD: &str = include_str!("../store/privacy-policy.md");

/// Open-source engine, UI, math, and storage crates powering CRV Science Cell Atlas.
pub const THIRD_PARTY: &[(&str, &str, &str)] = &[
    ("eframe & egui", "UI & touch workstation", "MIT / Apache-2.0"),
    ("wgpu", "cross-platform Vulkan/DX12 3D GPU", "MIT / Apache-2.0"),
    ("glam", "3D vector & quaternion math", "MIT / Apache-2.0"),
    ("rusqlite & SQLite", "on-device save-slot vault", "MIT / Public Domain"),
    ("clap & serde", "CLI & JSON serialization", "MIT / Apache-2.0"),
    ("Rust standard library & crates", "core simulation runtime", "MIT / Apache-2.0"),
];

const COL_ACCENT: Color32 = Color32::from_rgb(56, 189, 248);
const COL_TEXT: Color32 = Color32::from_rgb(222, 232, 244);
const COL_MUTED: Color32 = Color32::from_rgb(154, 172, 192);

pub fn show_about_modal(
    ctx: &egui::Context,
    open: &mut bool,
    open_privacy: &mut bool,
    start_tour: &mut bool,
) {
    if !*open {
        return;
    }
    let mut modal_open = *open;
    let mut close_clicked = false;
    let max_w = (ctx.screen_rect().width() - 36.0).clamp(320.0, 680.0);
    let max_h = (ctx.screen_rect().height() - 60.0).clamp(280.0, 620.0);

    egui::Window::new("About CRV Science Cell Atlas")
        .open(&mut modal_open)
        .collapsible(false)
        .resizable(true)
        .default_width(max_w)
        .max_width(max_w)
        .max_height(max_h)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("about_modal_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("CRV SCIENCE CELL ATLAS")
                            .size(20.0)
                            .strong()
                            .color(COL_ACCENT),
                    );
                    ui.label(
                        RichText::new(format!(
                            "Version {} · GPL-3.0-or-later · 32 Cell Lineages · Embryo Cleavage Atlas",
                            env!("CARGO_PKG_VERSION")
                        ))
                        .size(12.5)
                        .color(COL_MUTED),
                    );
                    ui.add_space(4.0);
                    ui.label(RichText::new(COPYRIGHT).size(13.5).strong().color(Color32::WHITE));
                    ui.label(
                        RichText::new(format!("{WEBSITE} · {CONTACT_EMAIL}"))
                            .size(12.5)
                            .color(COL_ACCENT),
                    );
                    ui.add_space(10.0);

                    section(ui, "THE CELLULAR ATLAS");
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "CRV Science Cell Atlas is a real-time 3D cellular biology workstation and natural-history atlas. \
                                 Organelles translate, stream, and divide continuously under Stokes intracellular \
                                 hydrodynamics, Michaelis-Menten ATP kinetics, thermal diffusion, and spindle checkpoint \
                                 regulation across 32 eukaryotic, oocyte/ovum, prokaryotic & marine lineages, an interactive Embryo Cleavage tab, \
                                 categorized radial menus, a 15-node Hematopoietic Immune Tree, 3 Microscopy stains, \
                                 a 3D Cell Codex, 20 Guided Labs, and a 53-question Study Quiz.",
                            )
                            .size(12.5)
                            .color(COL_TEXT),
                        )
                        .wrap(),
                    );
                    ui.add_space(10.0);

                    section(ui, "YOUR DATA & OFFLINE PRIVACY");
                    ui.add(
                        egui::Label::new(
                            RichText::new(
                                "One-time $9.99 USD purchase · Works 100% offline: zero accounts, zero ads, \
                                 zero analytics, zero data tracking, and zero Android permissions. \
                                 Simulation checkpoints remain on-device inside local SQLite app storage, \
                                 and uninstalling removes them.",
                            )
                            .size(12.5)
                            .color(COL_TEXT),
                        )
                        .wrap(),
                    );
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Open Full Privacy Policy").clicked() {
                            *open_privacy = true;
                            close_clicked = true;
                        }
                        if ui.button("Replay Guided Tour").clicked() {
                            *start_tour = true;
                            close_clicked = true;
                        }
                    });
                    ui.small(RichText::new(PRIVACY_URL).color(COL_MUTED));
                    ui.add_space(10.0);

                    section(ui, "BUILT WITH");
                    egui::Grid::new("cyto_about_third_party")
                        .num_columns(2)
                        .spacing([18.0, 5.0])
                        .show(ui, |ui| {
                            for (name, role, licence) in THIRD_PARTY {
                                let left = if role.is_empty() {
                                    (*name).to_string()
                                } else {
                                    format!("{name} ({role})")
                                };
                                ui.add(egui::Label::new(RichText::new(left).color(COL_TEXT)).wrap());
                                ui.add(
                                    egui::Label::new(RichText::new(*licence).color(COL_MUTED))
                                        .wrap(),
                                );
                                ui.end_row();
                            }
                        });
                    ui.add_space(10.0);
                    if ui.button("Close").clicked() {
                        close_clicked = true;
                    }
                });
        });

    *open = modal_open && !close_clicked;
}

pub fn show_privacy_modal(ctx: &egui::Context, open: &mut bool) {
    if !*open {
        return;
    }
    let mut modal_open = *open;
    let mut close_clicked = false;
    let max_w = (ctx.screen_rect().width() - 36.0).clamp(320.0, 720.0);
    let max_h = (ctx.screen_rect().height() - 60.0).clamp(300.0, 640.0);

    egui::Window::new("CRV Science Cell Atlas Privacy Policy")
        .open(&mut modal_open)
        .collapsible(false)
        .resizable(true)
        .default_width(max_w)
        .max_width(max_w)
        .max_height(max_h)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("privacy_modal_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for raw_line in PRIVACY_POLICY_MD.lines() {
                        let line = raw_line.trim_end();
                        if line.is_empty() {
                            ui.add_space(4.0);
                        } else if let Some(h1) = line.strip_prefix("# ") {
                            ui.label(RichText::new(h1).size(18.0).strong().color(COL_ACCENT));
                            ui.add_space(2.0);
                        } else if let Some(h2) = line.strip_prefix("## ") {
                            ui.add_space(6.0);
                            ui.separator();
                            ui.label(RichText::new(h2).size(14.5).strong().color(COL_ACCENT));
                        } else if let Some(item) = line.strip_prefix("- ") {
                            let clean = item.replace("**", "").replace('`', "");
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!("• {clean}"))
                                        .size(12.5)
                                        .color(COL_TEXT),
                                )
                                .wrap(),
                            );
                        } else {
                            let clean = line.replace("**", "").replace('`', "");
                            ui.add(
                                egui::Label::new(RichText::new(clean).size(12.5).color(COL_TEXT))
                                    .wrap(),
                            );
                        }
                    }
                    ui.add_space(10.0);
                    ui.separator();
                    if ui.button("Close Privacy Policy").clicked() {
                        close_clicked = true;
                    }
                });
        });

    *open = modal_open && !close_clicked;
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.label(RichText::new(title).size(14.5).strong().color(COL_ACCENT));
    ui.add_space(3.0);
}
