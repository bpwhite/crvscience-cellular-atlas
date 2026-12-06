//! Native `eframe`/`egui 0.31` + `wgpu 24.0` 3D Bio-Microscopy Workstation for
//! Undergraduate & Graduate Cellular Biology across 7 Eukaryotic Lineages (PC & Android).

use crate::about_page::{show_about_modal, show_privacy_modal};
use crate::biology_kb::{
    study_card_for, ALL_LAB_PROTOCOLS, ALL_LINEAGE_COMPARISONS, ALL_QUIZ_QUESTIONS, QuizQuestion,
};
use crate::cell_cycle::{CellCycleController, CellCycleStage};
use crate::codex::{draw_codex_overlay, CellCodexUi, CodexAction};
use crate::embryo::{
    assemble_embryo_scene_3d, draw_embryo_overlay, CleavageStrategy, EmbryoAction, EmbryoLabState,
};
use crate::constants::{
    effective_motor_speed_um_s, michaelis_menten_atp, q10_thermal_factor,
    stokes_einstein_d_um2_per_s, AMOEBA_PROTEUS_VOLUMES, APICOMPLEXAN_MYOA_GLIDE_UM_PER_S,
    APICOMPLEXAN_VOLUMES, BUDDING_YEAST_VOLUMES, HEPATOCYTE_TABLE_12_1, KINESIN1_VMAX_UM_PER_S,
    MAMMALIAN_NEURON_VOLUMES, PARAMECIUM_CILIA_BEAT_HZ, PARAMECIUM_VOLUMES, PLANT_MESOPHYLL_VOLUMES,
};
use crate::gpu_renderer::{CytoGpuCallback, CytoGpuResources, SceneGpuInstances};
use crate::guided_tour::{draw_guided_tour_card, GuidedTourState, TourAction};
use crate::organelles::{CutawayMode, MicroscopyMode};
use crate::palette::{CellType, ImmuneCellSubtype, OrganelleKind};
use crate::persistence::{CytoSnapshotV1, SaveSlotMeta, VaultDb};
use crate::physics::{IntracellularWorld, PerformanceProfile};
use crate::radial_menu::{
    draw_cell_atlas_radial, draw_tools_radial, CellRadialAction, RadialAtlasView, ToolsRadialAction,
};
use crate::renderer::{
    assemble_scene_3d, paint_cell_3d_viewport, paint_scientific_2d_overlay,
    pick_organelle_at_screen_pos, LabelMode, MembraneMeshCache, OrbitCamera3D,
    PickedOrganelleInfo, Scene3DFrame, StreamlineCache, SurfaceVertex,
};
use egui::{Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use glam::Vec3;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Applies high-contrast opaque dark-navy visuals so buttons & menus never vanish over bright 3D scenes.
pub fn apply_high_contrast_visuals(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(13, 20, 34);
    visuals.panel_fill = Color32::from_rgb(14, 22, 36);
    visuals.faint_bg_color = Color32::from_rgb(20, 30, 48);
    visuals.extreme_bg_color = Color32::from_rgb(8, 13, 24);
    visuals.window_stroke = Stroke::new(1.5_f32, Color32::from_rgb(76, 128, 186));

    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(18, 28, 46);
    visuals.widgets.noninteractive.weak_bg_fill = Color32::from_rgb(18, 28, 46);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.2_f32, Color32::from_rgb(64, 96, 142));
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.4_f32, Color32::from_rgb(232, 240, 252));

    visuals.widgets.inactive.bg_fill = Color32::from_rgb(28, 44, 72);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(28, 44, 72);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.4_f32, Color32::from_rgb(92, 144, 210));
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.5_f32, Color32::WHITE);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(42, 68, 112);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(42, 68, 112);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.8_f32, Color32::from_rgb(132, 214, 255));
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.6_f32, Color32::WHITE);

    visuals.widgets.active.bg_fill = Color32::from_rgb(30, 92, 152);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(30, 92, 152);
    visuals.widgets.active.bg_stroke = Stroke::new(2.0_f32, Color32::WHITE);
    visuals.widgets.active.fg_stroke = Stroke::new(1.8_f32, Color32::WHITE);

    visuals.selection.bg_fill = Color32::from_rgb(28, 86, 146);
    visuals.selection.stroke = Stroke::new(1.6_f32, Color32::from_rgb(132, 224, 255));
    ctx.set_visuals(visuals);
}

pub struct CytoHearthApp {
    pub world: IntracellularWorld,
    pub camera: OrbitCamera3D,
    camera_goal: Option<OrbitCamera3D>,
    pub selected_info: Option<PickedOrganelleInfo>,
    pub db: Option<VaultDb>,
    pub saved_slots: Vec<SaveSlotMeta>,
    pub slot_input: String,
    pub status_banner: String,
    pub show_color_rationale_modal: bool,
    pub color_key_lineage_only: bool,
    pub show_compare_modal: bool,
    pub show_shortcuts_modal: bool,
    pub show_about_modal: bool,
    pub show_privacy_modal: bool,
    pub show_immune_tree_modal: bool,
    pub show_cell_radial: bool,
    pub radial_view: RadialAtlasView,
    pub show_tools_radial: bool,
    pub show_stain_cut_modal: bool,
    immune_diff_anim_path: Vec<ImmuneCellSubtype>,
    immune_diff_anim_idx: usize,
    immune_diff_anim_elapsed_s: f32,
    pub show_labs_modal: bool,
    pub active_lab_idx: Option<usize>,
    pub show_quiz_modal: bool,
    pub quiz_idx: usize,
    pub quiz_selected_choice: Option<usize>,
    pub quiz_correct_count: usize,
    pub quiz_answered_count: usize,
    pub quiz_filter_current_lineage: bool,
    pub show_left_panel: bool,
    pub organelle_filter: String,
    pub show_right_panel: bool,
    pub codex: CellCodexUi,
    pub embryo: EmbryoLabState,
    pub guided_tour: GuidedTourState,
    pub oscilloscope_tab: u8,
    pub lab_inspected_organelle: bool,
    pub scene_frame: Scene3DFrame,
    pub membrane_cache: MembraneMeshCache,
    pub streamline_cache: StreamlineCache,
    empty_surface_verts: Arc<Vec<SurfaceVertex>>,
    empty_surface_indices: Arc<Vec<u32>>,
    gpu_instance_pool: [Arc<SceneGpuInstances>; 2],
    gpu_pool_cursor: usize,
    pub label_mode: LabelMode,
    pub fps: f32,
    pub last_render_ms: f32,
    pub gpu_enabled: bool,
    last_frame: Instant,
    last_perf_log: Instant,
}

impl CytoHearthApp {
    pub fn new(world: IntracellularWorld, db_path: PathBuf) -> Self {
        Self::init_internal(world, db_path, None)
    }

    pub fn new_with_cc(
        world: IntracellularWorld,
        db_path: PathBuf,
        cc: &eframe::CreationContext<'_>,
    ) -> Self {
        Self::init_internal(world, db_path, cc.wgpu_render_state.as_ref())
    }

    fn init_internal(
        world: IntracellularWorld,
        db_path: PathBuf,
        wgpu_state: Option<&egui_wgpu::RenderState>,
    ) -> Self {
        let mut gpu_enabled = false;
        if let Some(rs) = wgpu_state {
            let gpu_res = CytoGpuResources::new(&rs.device, rs.target_format);
            rs.renderer.write().callback_resources.insert(gpu_res);
            gpu_enabled = true;
        }
        let db = VaultDb::open(&db_path).ok();
        let saved_slots = db
            .as_ref()
            .and_then(|d| d.list_slots().ok())
            .unwrap_or_default();
        let now = Instant::now();
        Self {
            world,
            camera: OrbitCamera3D::default(),
            camera_goal: None,
            selected_info: None,
            db,
            saved_slots,
            slot_input: "lab_checkpoint".to_string(),
            status_banner:
                "Ready — Tap organelle for Study Card | Double-click: Zoom | Keys: 1-0/PgDn Lineages, F Focus, T Tree, C/V/L Cut/View/Labels, Arrows Orbit, Space Pause"
                    .to_string(),
            show_color_rationale_modal: false,
            color_key_lineage_only: false,
            show_compare_modal: false,
            show_shortcuts_modal: false,
            show_about_modal: false,
            show_privacy_modal: false,
            show_immune_tree_modal: false,
            show_cell_radial: true,
            radial_view: RadialAtlasView::Overview,
            show_tools_radial: false,
            show_stain_cut_modal: false,
            immune_diff_anim_path: Vec::new(),
            immune_diff_anim_idx: 0,
            immune_diff_anim_elapsed_s: 0.0,
            show_labs_modal: false,
            active_lab_idx: None,
            show_quiz_modal: false,
            quiz_idx: 0,
            quiz_selected_choice: None,
            quiz_correct_count: 0,
            quiz_answered_count: 0,
            quiz_filter_current_lineage: false,
            show_left_panel: !cfg!(target_os = "android"),
            organelle_filter: String::new(),
            show_right_panel: true,
            codex: CellCodexUi::default(),
            embryo: EmbryoLabState::default(),
            guided_tour: GuidedTourState::default(),
            oscilloscope_tab: 0,
            lab_inspected_organelle: false,
            scene_frame: Scene3DFrame::default(),
            membrane_cache: MembraneMeshCache::default(),
            streamline_cache: StreamlineCache::default(),
            empty_surface_verts: Arc::new(Vec::new()),
            empty_surface_indices: Arc::new(Vec::new()),
            gpu_instance_pool: [
                Arc::new(SceneGpuInstances::default()),
                Arc::new(SceneGpuInstances::default()),
            ],
            gpu_pool_cursor: 0,
            label_mode: LabelMode::KeyStructures,
            fps: 60.0,
            last_render_ms: 0.5,
            gpu_enabled,
            last_frame: now,
            last_perf_log: now,
        }
    }

    pub fn open_codex(&mut self) {
        self.close_embryo();
        if !self.codex.open {
            self.codex.prev_left_panel = self.show_left_panel;
            self.codex.prev_right_panel = self.show_right_panel;
            self.codex.open = true;
            self.show_labs_modal = false;
            self.show_quiz_modal = false;
            self.show_compare_modal = false;
            self.status_banner = format!(
                "Cell Codex — {} ({} of {})",
                self.world.params.cell_type.label(),
                CellType::ALL
                    .iter()
                    .position(|c| *c == self.world.params.cell_type)
                    .map_or(1, |i| i + 1),
                CellType::ALL.len()
            );
        }
    }

    pub fn close_codex(&mut self) {
        if self.codex.open {
            self.codex.open = false;
            self.show_left_panel = self.codex.prev_left_panel;
            self.show_right_panel = self.codex.prev_right_panel;
        }
    }

    pub fn open_embryo(&mut self, strategy: Option<CleavageStrategy>) {
        self.close_codex();
        if !self.embryo.open {
            self.embryo.prev_left_panel = self.show_left_panel;
            self.embryo.prev_right_panel = self.show_right_panel;
            self.embryo.open = true;
            self.show_left_panel = false;
            self.show_right_panel = false;
            self.show_cell_radial = false;
            self.show_tools_radial = false;
            self.show_immune_tree_modal = false;
            self.show_labs_modal = false;
            self.show_quiz_modal = false;
            self.show_compare_modal = false;
        }
        if let Some(s) = strategy {
            self.embryo.strategy = s;
        }
        let mut goal = self.camera.clone();
        goal.target_um = Vec3::ZERO;
        goal.yaw_rad = 0.56;
        goal.pitch_rad = 0.34;
        goal.distance_um = 28.0;
        self.camera_goal = Some(goal);
        self.status_banner = format!("Embryo Cleavage Lab — {}", self.embryo.strategy.full_name());
    }

    pub fn close_embryo(&mut self) {
        if self.embryo.open {
            self.embryo.open = false;
            self.embryo.playing = false;
            self.show_left_panel = self.embryo.prev_left_panel;
            self.show_right_panel = self.embryo.prev_right_panel;
        }
    }

    pub fn select_cell_type(&mut self, ct: CellType) {
        self.close_embryo();
        self.world.set_cell_type(ct);
        self.camera
            .apply_lineage_preset(ct, self.world.params.immune_subtype);
        self.camera_goal = None;
        self.selected_info = None;
        self.active_lab_idx = None;
        self.lab_inspected_organelle = false;
        self.show_cell_radial = false;
        self.radial_view = RadialAtlasView::Overview;
        self.show_tools_radial = false;
        self.show_immune_tree_modal = false;
        self.status_banner = format!("Cell Type: {}", ct.label());
    }

    fn copy_scene_instances_to_pool(&mut self) -> Arc<SceneGpuInstances> {
        let idx = self.gpu_pool_cursor % 2;
        self.gpu_pool_cursor = self.gpu_pool_cursor.wrapping_add(1);
        let dst = Arc::make_mut(&mut self.gpu_instance_pool[idx]);
        dst.opaque_spheres.clear();
        dst.opaque_spheres.extend_from_slice(&self.scene_frame.opaque_spheres);
        dst.opaque_capsules.clear();
        dst.opaque_capsules.extend_from_slice(&self.scene_frame.opaque_capsules);
        dst.opaque_mitos.clear();
        dst.opaque_mitos.extend_from_slice(&self.scene_frame.opaque_mitos);
        dst.opaque_chloros.clear();
        dst.opaque_chloros.extend_from_slice(&self.scene_frame.opaque_chloros);
        dst.opaque_tori.clear();
        dst.opaque_tori.extend_from_slice(&self.scene_frame.opaque_tori);
        dst.opaque_crystals.clear();
        dst.opaque_crystals.extend_from_slice(&self.scene_frame.opaque_crystals);
        dst.translucent_spheres.clear();
        dst.translucent_spheres
            .extend_from_slice(&self.scene_frame.translucent_spheres);
        dst.translucent_capsules.clear();
        dst.translucent_capsules
            .extend_from_slice(&self.scene_frame.translucent_capsules);
        Arc::clone(&self.gpu_instance_pool[idx])
    }

    fn lab_milestones(&self, lab_idx: usize) -> [(&'static str, bool); 2] {
        crate::biology_kb::evaluate_lab_milestones(lab_idx, &self.world, self.lab_inspected_organelle)
    }

    fn paint_biophysics_oscilloscope(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.strong("Oscilloscope:");
            if ui
                .selectable_label(self.oscilloscope_tab == 0, "Cell-Cycle")
                .clicked()
            {
                self.oscilloscope_tab = 0;
            }
            if ui
                .selectable_label(self.oscilloscope_tab == 1, "Bioenergetics")
                .clicked()
            {
                self.oscilloscope_tab = 1;
            }
            if ui
                .selectable_label(self.oscilloscope_tab == 2, "Transport")
                .clicked()
            {
                self.oscilloscope_tab = 2;
            }
            if ui.small_button("Export CSV").clicked() {
                let csv = self.world.export_telemetry_csv_string();
                match std::fs::write("cyto_telemetry.csv", csv) {
                    Ok(()) => {
                        self.status_banner = "Exported live telemetry -> cyto_telemetry.csv".to_string()
                    }
                    Err(e) => self.status_banner = format!("CSV export failed: {e}"),
                }
            }
        });

        let avail_w = ui.available_width().max(180.0);
        let (plot_rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, 102.0), Sense::hover());
        let p = ui.painter_at(plot_rect);
        p.rect_filled(plot_rect, CornerRadius::same(5), Color32::from_rgb(10, 17, 30));
        p.rect_stroke(
            plot_rect,
            CornerRadius::same(5),
            Stroke::new(1.0_f32, Color32::from_rgb(45, 60, 84)),
            egui::StrokeKind::Inside,
        );

        let inner = Rect::from_min_max(
            Pos2::new(plot_rect.left() + 6.0, plot_rect.top() + 18.0),
            Pos2::new(plot_rect.right() - 6.0, plot_rect.bottom() - 5.0),
        );
        let grid_col = Color32::from_rgba_unmultiplied(100, 116, 139, 55);
        for g in 1..4 {
            let gy = inner.top() + inner.height() * (g as f32 / 4.0);
            p.line_segment(
                [Pos2::new(inner.left(), gy), Pos2::new(inner.right(), gy)],
                Stroke::new(0.8_f32, grid_col),
            );
        }

        if self.oscilloscope_tab == 0 {
            let n = 44usize;
            let quiescent = self.world.cycle.quiescent_g0 || self.world.cycle.movement_mode;
            let sac_hold = self.world.cycle.enforce_sac_checkpoint
                && self.world.cycle.nocodazole_active
                && !quiescent;
            let mut pts_d = Vec::with_capacity(n + 1);
            let mut pts_b = Vec::with_capacity(n + 1);
            let mut pts_a = Vec::with_capacity(n + 1);
            let mut pts_c = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let u = i as f32 / n as f32;
                let st = CellCycleController::evaluate_molecular_state_at_phi(
                    u,
                    quiescent,
                    sac_hold && u >= 0.78,
                );
                let x = inner.left() + u * inner.width();
                let y_for = |val: f32| inner.bottom() - val.clamp(0.0, 1.0) * inner.height();
                pts_d.push(Pos2::new(x, y_for(st.cyclin_d_e)));
                pts_b.push(Pos2::new(x, y_for(st.cyclin_b_cdk1)));
                pts_a.push(Pos2::new(x, y_for(st.apc_c_cdc20)));
                pts_c.push(Pos2::new(x, y_for(st.cohesin_integrity)));
            }
            p.add(egui::Shape::line(
                pts_c,
                Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(251, 113, 133, 180)),
            ));
            p.add(egui::Shape::line(
                pts_d,
                Stroke::new(1.4_f32, Color32::from_rgb(56, 189, 248)),
            ));
            p.add(egui::Shape::line(
                pts_b,
                Stroke::new(1.8_f32, Color32::from_rgb(245, 158, 11)),
            ));
            p.add(egui::Shape::line(
                pts_a,
                Stroke::new(1.6_f32, Color32::from_rgb(52, 211, 153)),
            ));

            let cursor_u = if quiescent {
                0.02
            } else {
                self.world.morphology.phi.clamp(0.0, 0.999)
            };
            let cx = inner.left() + cursor_u * inner.width();
            p.line_segment(
                [Pos2::new(cx, inner.top()), Pos2::new(cx, inner.bottom())],
                Stroke::new(1.4_f32, Color32::from_rgba_unmultiplied(248, 250, 252, 210)),
            );
            p.text(
                Pos2::new(plot_rect.left() + 6.0, plot_rect.top() + 3.0),
                egui::Align2::LEFT_TOP,
                "CycB  APC/C  CycD/E  Cohesin",
                FontId::proportional(9.5),
                Color32::from_rgb(203, 213, 225),
            );
            let live = self.world.cycle.evaluate_molecular_state();
            ui.small(format!(
                "MPF {:.2} | APC/C {:.2} | Securin {:.2} | Cohesin {:.0}%",
                live.cyclin_b_cdk1,
                live.apc_c_cdc20,
                live.securin,
                live.cohesin_integrity * 100.0
            ));
        } else if self.oscilloscope_tab == 1 {
            let psi_hist = &self.world.history_delta_psi_mv;
            let ph_hist = &self.world.history_lysosome_ph;
            if psi_hist.len() >= 2 {
                let m = (psi_hist.len() - 1).max(1) as f32;
                let pts_psi: Vec<Pos2> = psi_hist
                    .iter()
                    .enumerate()
                    .map(|(i, &mv)| {
                        let x = inner.left() + (i as f32 / m) * inner.width();
                        let y_n = (mv / 200.0).clamp(0.0, 1.0);
                        Pos2::new(x, inner.bottom() - y_n * inner.height())
                    })
                    .collect();
                let pts_ph: Vec<Pos2> = ph_hist
                    .iter()
                    .enumerate()
                    .map(|(i, &ph)| {
                        let x = inner.left() + (i as f32 / m) * inner.width();
                        let y_n = ((ph - 4.0) / 3.5).clamp(0.0, 1.0);
                        Pos2::new(x, inner.bottom() - y_n * inner.height())
                    })
                    .collect();
                p.add(egui::Shape::line(
                    pts_psi,
                    Stroke::new(1.8_f32, Color32::from_rgb(251, 146, 60)),
                ));
                p.add(egui::Shape::line(
                    pts_ph,
                    Stroke::new(1.6_f32, Color32::from_rgb(192, 132, 252)),
                ));
            }
            p.text(
                Pos2::new(plot_rect.left() + 6.0, plot_rect.top() + 3.0),
                egui::Align2::LEFT_TOP,
                "Mito dPsi_m (0-200mV)   Lyso pH (4.0-7.5)",
                FontId::proportional(9.5),
                Color32::from_rgb(203, 213, 225),
            );
            ui.small(format!(
                "Mito dPsi_m: {:.0} mV | Matrix pH {:.2} | Lyso pH {:.2}",
                self.world.mean_mito_delta_psi_mv,
                self.world.mean_mito_matrix_ph,
                self.world.mean_lysosome_ph
            ));
        } else {
            let n = 40usize;
            let t_k = self.world.params.temperature_k;
            let eta_cp = self.world.params.cytosol_viscosity_cp;
            let d_zero = stokes_einstein_d_um2_per_s(t_k, eta_cp, 0.0, 0.55).max(1e-5);
            let mut pts_mm = Vec::with_capacity(n + 1);
            let mut pts_crowd = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let u = i as f32 / n as f32;
                let x = inner.left() + u * inner.width();
                let mm = michaelis_menten_atp(u * 5.0).clamp(0.0, 1.0);
                let d_rel =
                    (stokes_einstein_d_um2_per_s(t_k, eta_cp, 0.05 + u * 0.40, 0.55) / d_zero)
                        .clamp(0.0, 1.0);
                pts_mm.push(Pos2::new(x, inner.bottom() - mm * inner.height()));
                pts_crowd.push(Pos2::new(x, inner.bottom() - d_rel * inner.height()));
            }
            p.add(egui::Shape::line(
                pts_mm,
                Stroke::new(1.8_f32, Color32::from_rgb(56, 189, 248)),
            ));
            p.add(egui::Shape::line(
                pts_crowd,
                Stroke::new(1.6_f32, Color32::from_rgb(52, 211, 153)),
            ));

            let atp_u = (self.world.params.atp_mm / 5.0).clamp(0.0, 1.0);
            let atp_pt = Pos2::new(
                inner.left() + atp_u * inner.width(),
                inner.bottom() - michaelis_menten_atp(self.world.params.atp_mm).clamp(0.0, 1.0) * inner.height(),
            );
            p.line_segment(
                [Pos2::new(atp_pt.x, inner.top()), Pos2::new(atp_pt.x, inner.bottom())],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(250, 204, 21, 140)),
            );
            p.circle_filled(atp_pt, 3.8_f32, Color32::from_rgb(250, 204, 21));

            let phi_u = ((self.world.params.crowding_fraction - 0.05) / 0.40).clamp(0.0, 1.0);
            let d_live = stokes_einstein_d_um2_per_s(
                t_k,
                eta_cp,
                self.world.params.crowding_fraction,
                0.55,
            );
            let phi_pt = Pos2::new(
                inner.left() + phi_u * inner.width(),
                inner.bottom() - (d_live / d_zero).clamp(0.0, 1.0) * inner.height(),
            );
            p.circle_filled(phi_pt, 3.6_f32, Color32::from_rgb(52, 211, 153));

            p.text(
                Pos2::new(plot_rect.left() + 6.0, plot_rect.top() + 3.0),
                egui::Align2::LEFT_TOP,
                "MM Motor v([ATP])   Crowding D_eff(phi)",
                FontId::proportional(9.5),
                Color32::from_rgb(203, 213, 225),
            );
            let k1_v = effective_motor_speed_um_s(
                KINESIN1_VMAX_UM_PER_S,
                self.world.params.atp_mm,
                t_k,
                eta_cp,
                self.world.params.crowding_fraction,
            );
            let peclet = (self.world.fluid.rms_speed_um_s
                * self.world.params.cell_type.characteristic_length_um())
                / d_live.max(1e-4);
            let regime = if peclet >= 10.0 {
                "Advection"
            } else if peclet >= 1.0 {
                "Mixed"
            } else {
                "Diffusion"
            };
            ui.small(format!(
                "Kin-1 {:.2} um/s | Pe {:.1} ({regime}) | ATP {:.2} mM",
                k1_v, peclet, self.world.params.atp_mm
            ));
        }
    }

    fn refresh_slots(&mut self) {
        if let Some(db) = &self.db {
            if let Ok(list) = db.list_slots() {
                self.saved_slots = list;
            }
        }
    }

    fn select_organelle_from_scene(&mut self, kind: OrganelleKind) {
        if let Some(body) = self.scene_frame.pickables.iter().find(|p| p.kind == kind) {
            self.selected_info = Some(PickedOrganelleInfo {
                kind,
                position_um: body.center,
                speed_um_s: body.speed_um_s,
                radius_um: body.radius_um,
                extra_note: body.extra_note.clone(),
            });
        } else {
            self.selected_info = Some(PickedOrganelleInfo {
                kind,
                position_um: Vec3::ZERO,
                speed_um_s: 0.0,
                radius_um: 0.5,
                extra_note: "Structural / membrane compartment".to_string(),
            });
        }
        self.lab_inspected_organelle = true;
        self.show_right_panel = true;
    }

    fn apply_lab_protocol(&mut self, idx: usize) {
        let lab = ALL_LAB_PROTOCOLS[idx];
        self.world.set_cell_type(lab.cell_type);
        self.world.set_cell_cycle_stage(lab.stage);
        self.world.params.atp_mm = lab.atp_mm;
        self.world.params.cytosol_viscosity_cp = lab.viscosity_cp;
        self.world.params.turgor_pressure_mpa = lab.secondary_param;
        self.world.params.cccp_uncoupler_active = false;
        if idx == 8 {
            self.world.params.dynamic_atp_homeostasis = true;
            self.world.visibility.cutaway_mode = CutawayMode::InteractiveZSlice;
            self.world.visibility.slice_z_um = -0.3;
            self.world.visibility.microscopy_mode = MicroscopyMode::CryoEm;
        } else {
            self.world.params.dynamic_atp_homeostasis = false;
            self.world.visibility.cutaway_mode = CutawayMode::EquatorialWedge;
            self.world.visibility.microscopy_mode = MicroscopyMode::BioPbr;
        }
        self.world.cycle.nocodazole_active = lab.nocodazole;
        self.world.cycle.furrow_inhibitor_active = lab.inhibitor;
        self.world.cycle.auto_advance = lab.auto_cycle;
        self.camera.apply_preset("overview");
        self.active_lab_idx = Some(idx);
        self.lab_inspected_organelle = false;
        self.selected_info = None;
        self.show_cell_radial = false;
        self.radial_view = RadialAtlasView::Overview;
        self.show_tools_radial = false;
        self.show_immune_tree_modal = lab.cell_type == CellType::ImmuneLeukocyte;
        self.show_right_panel = true;
        if idx == 7 || idx == 8 {
            self.oscilloscope_tab = 1;
        }
        self.status_banner = format!("Loaded Lab: {}", lab.title);
    }

    fn filtered_quiz_indices(&self) -> Vec<usize> {
        let ct = self.world.params.cell_type;
        let matches: Vec<usize> = ALL_QUIZ_QUESTIONS
            .iter()
            .enumerate()
            .filter(|(_, q)| !self.quiz_filter_current_lineage || q.cell_type == ct)
            .map(|(i, _)| i)
            .collect();
        if matches.is_empty() {
            (0..ALL_QUIZ_QUESTIONS.len()).collect()
        } else {
            matches
        }
    }

    fn export_lab_report_to_disk(&mut self) {
        let (title_opt, milestones_arr) = if let Some(idx) = self.active_lab_idx {
            (Some(ALL_LAB_PROTOCOLS[idx].title), Some(self.lab_milestones(idx)))
        } else {
            (None, None)
        };
        let slice: &[(&str, bool)] = milestones_arr.as_ref().map_or(&[], |m| m.as_slice());
        let md = self.world.export_lab_report_markdown(
            title_opt,
            slice,
            self.quiz_correct_count,
            self.quiz_answered_count,
        );
        match std::fs::write("cyto_lab_report.md", md) {
            Ok(()) => {
                self.status_banner = "Exported study report -> cyto_lab_report.md".to_string()
            }
            Err(e) => self.status_banner = format!("Lab report export failed: {e}"),
        }
    }
}

impl eframe::App for CytoHearthApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let raw_dt = now.duration_since(self.last_frame).as_secs_f32();
        let dt = raw_dt.clamp(0.002, 0.05);
        self.last_frame = now;
        if raw_dt > 1e-4 {
            let inst_fps = (1.0 / raw_dt).clamp(1.0, 240.0);
            self.fps = self.fps * 0.90 + inst_fps * 0.10;
        }

        self.world.step_physics(dt);
        if self.embryo.open {
            self.embryo.step_time(dt);
            if self.embryo.turntable_spin && self.camera_goal.is_none() {
                self.camera.yaw_rad += dt * 0.30;
            }
            ctx.request_repaint();
        }
        if self.codex.open && self.codex.turntable_spin && self.camera_goal.is_none() {
            self.camera.yaw_rad += dt * 0.35;
        }
        if let Some(goal) = self.camera_goal.clone() {
            if self.camera.lerp_towards(&goal, (dt * 8.5).clamp(0.05, 0.45)) {
                self.camera_goal = None;
            }
        }
        if !ctx.wants_keyboard_input() {
            ctx.input(|i| {
                if i.key_pressed(egui::Key::Space) {
                    self.world.params.paused = !self.world.params.paused;
                }
                if i.key_pressed(egui::Key::R) {
                    let mut goal = self.camera.clone();
                    goal.apply_preset("overview");
                    self.camera_goal = Some(goal);
                }
                if i.key_pressed(egui::Key::F) {
                    let mut goal = self.camera.clone();
                    goal.apply_lineage_preset(
                        self.world.params.cell_type,
                        self.world.params.immune_subtype,
                    );
                    self.camera_goal = Some(goal);
                    self.status_banner = format!(
                        "Camera Focus: {}",
                        OrbitCamera3D::lineage_focus_label(
                            self.world.params.cell_type,
                            self.world.params.immune_subtype,
                        )
                    );
                }
                if i.key_pressed(egui::Key::M) {
                    if !self.world.params.cell_type.is_always_stationary() {
                        self.world.set_cell_cycle_stage(CellCycleStage::Movement);
                    }
                }
                if i.key_pressed(egui::Key::G) {
                    self.world.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
                }
                if i.key_pressed(egui::Key::T) {
                    let ct = self.world.params.cell_type;
                    if ct == CellType::CnidarianCnidocyte {
                        if self.world.cnidocyte_triggered
                            || self.world.morphology.cnidocyte_discharge > 0.2
                        {
                            self.world.reset_cnidocyte_capsule();
                            self.status_banner =
                                "Cnidocyte nematocyst re-armed (150 bar).".to_string();
                        } else {
                            self.world.trigger_lineage_action();
                            self.status_banner =
                                "Cnidocil triggered! Firing 150-bar nematocyst harpoon..."
                                    .to_string();
                        }
                    } else if let Some(lbl) = ct.has_interactive_trigger() {
                        self.world.trigger_lineage_action();
                        self.status_banner = format!("Triggered: {lbl}");
                    } else {
                        self.show_immune_tree_modal = !self.show_immune_tree_modal;
                    }
                }
                if i.key_pressed(egui::Key::C) {
                    let modes = [
                        CutawayMode::EquatorialWedge,
                        CutawayMode::CoronalHalf,
                        CutawayMode::IntactCell,
                        CutawayMode::InteractiveZSlice,
                    ];
                    let pos = modes
                        .iter()
                        .position(|m| *m == self.world.visibility.cutaway_mode)
                        .unwrap_or(0);
                    let next = modes[(pos + 1) % modes.len()];
                    self.world.visibility.cutaway_mode = next;
                    let label = match next {
                        CutawayMode::EquatorialWedge => "Wedge",
                        CutawayMode::CoronalHalf => "Coronal Half",
                        CutawayMode::IntactCell => "Intact",
                        CutawayMode::InteractiveZSlice => "Interactive Z-Slice",
                    };
                    self.status_banner = format!("Cutaway Mode: {label}");
                }
                if i.key_pressed(egui::Key::V) {
                    let pos = MicroscopyMode::ALL
                        .iter()
                        .position(|m| *m == self.world.visibility.microscopy_mode)
                        .unwrap_or(0);
                    let next = MicroscopyMode::ALL[(pos + 1) % MicroscopyMode::ALL.len()];
                    self.world.visibility.microscopy_mode = next;
                    self.status_banner = format!("Microscopy Mode: {}", next.label());
                }
                if i.key_pressed(egui::Key::L) {
                    let pos = LabelMode::ALL
                        .iter()
                        .position(|m| *m == self.label_mode)
                        .unwrap_or(0);
                    let next = LabelMode::ALL[(pos + 1) % LabelMode::ALL.len()];
                    self.label_mode = next;
                    self.status_banner = format!("3D Callouts: {}", next.label());
                }
                if i.key_pressed(egui::Key::OpenBracket) || i.key_pressed(egui::Key::CloseBracket) {
                    let ct = self.world.params.cell_type;
                    let cur_stage = self.world.cycle.current_stage();
                    let pos = CellCycleStage::ALL
                        .iter()
                        .position(|s| *s == cur_stage)
                        .unwrap_or(0);
                    let len = CellCycleStage::ALL.len();
                    let step_fwd = i.key_pressed(egui::Key::CloseBracket);
                    let mut next_stage = cur_stage;
                    for step in 1..=len {
                        let candidate_idx = if step_fwd {
                            (pos + step) % len
                        } else {
                            (pos + len - (step % len)) % len
                        };
                        let candidate = CellCycleStage::ALL[candidate_idx];
                        let is_cycle_stage = !matches!(
                            candidate,
                            CellCycleStage::Environment
                                | CellCycleStage::G0Quiescence
                                | CellCycleStage::Movement
                        );
                        let disallowed = (candidate == CellCycleStage::Movement
                            && ct.is_always_stationary())
                            || (is_cycle_stage && ct.is_post_mitotic_g0());
                        if !disallowed {
                            next_stage = candidate;
                            break;
                        }
                    }
                    self.world.set_cell_cycle_stage(next_stage);
                    self.status_banner = format!("Stage: {}", next_stage.full_title_for(ct));
                }
                if i.key_pressed(egui::Key::H) || i.key_pressed(egui::Key::F1) {
                    self.show_shortcuts_modal = !self.show_shortcuts_modal;
                }
                if i.key_pressed(egui::Key::X) {
                    if self.codex.open {
                        self.close_codex();
                    } else {
                        self.open_codex();
                    }
                }
                if i.key_pressed(egui::Key::Escape) {
                    let any_modal = self.show_color_rationale_modal
                        || self.show_compare_modal
                        || self.show_shortcuts_modal
                        || self.show_about_modal
                        || self.show_privacy_modal
                        || self.show_immune_tree_modal
                        || self.show_labs_modal
                        || self.show_quiz_modal
                        || self.show_cell_radial
                        || self.show_tools_radial
                        || self.show_stain_cut_modal
                        || self.codex.open
                        || self.embryo.open;
                    if any_modal {
                        self.show_color_rationale_modal = false;
                        self.show_compare_modal = false;
                        self.show_shortcuts_modal = false;
                        self.show_about_modal = false;
                        self.show_privacy_modal = false;
                        self.show_immune_tree_modal = false;
                        self.show_labs_modal = false;
                        self.show_quiz_modal = false;
                        self.show_cell_radial = false;
                        self.show_tools_radial = false;
                        self.show_stain_cut_modal = false;
                        self.close_codex();
                        self.close_embryo();
                    } else {
                        self.selected_info = None;
                    }
                }
                if i.key_down(egui::Key::ArrowLeft) {
                    self.camera_goal = None;
                    self.camera.yaw_rad -= 0.045_f32;
                }
                if i.key_down(egui::Key::ArrowRight) {
                    self.camera_goal = None;
                    self.camera.yaw_rad += 0.045_f32;
                }
                if i.key_down(egui::Key::ArrowUp) {
                    self.camera_goal = None;
                    self.camera.pitch_rad =
                        (self.camera.pitch_rad + 0.035_f32).clamp(-1.35_f32, 1.35_f32);
                }
                if i.key_down(egui::Key::ArrowDown) {
                    self.camera_goal = None;
                    self.camera.pitch_rad =
                        (self.camera.pitch_rad - 0.035_f32).clamp(-1.35_f32, 1.35_f32);
                }
                if i.key_down(egui::Key::Equals) || i.key_down(egui::Key::Plus) {
                    self.camera_goal = None;
                    self.camera.distance_um =
                        (self.camera.distance_um * 0.96_f32).clamp(6.0_f32, 62.0_f32);
                }
                if i.key_down(egui::Key::Minus) {
                    self.camera_goal = None;
                    self.camera.distance_um =
                        (self.camera.distance_um * 1.04_f32).clamp(6.0_f32, 62.0_f32);
                }
                let num_keys = [
                    egui::Key::Num1,
                    egui::Key::Num2,
                    egui::Key::Num3,
                    egui::Key::Num4,
                    egui::Key::Num5,
                    egui::Key::Num6,
                    egui::Key::Num7,
                    egui::Key::Num8,
                    egui::Key::Num9,
                    egui::Key::Num0,
                ];
                for (idx, &k) in num_keys.iter().enumerate() {
                    if i.key_pressed(k) {
                        if let Some(&ct) = CellType::ALL.get(idx) {
                            self.select_cell_type(ct);
                        }
                    }
                }
                if i.key_pressed(egui::Key::PageUp) || i.key_pressed(egui::Key::PageDown) {
                    let cur = self.world.params.cell_type;
                    let pos = CellType::ALL.iter().position(|c| *c == cur).unwrap_or(0);
                    let len = CellType::ALL.len();
                    let next_idx = if i.key_pressed(egui::Key::PageUp) {
                        (pos + len - 1) % len
                    } else {
                        (pos + 1) % len
                    };
                    let next_ct = CellType::ALL[next_idx];
                    self.select_cell_type(next_ct);
                }
            });
        }
        if !self.immune_diff_anim_path.is_empty() {
            if self.world.params.cell_type != CellType::ImmuneLeukocyte {
                self.immune_diff_anim_path.clear();
            } else {
                self.immune_diff_anim_elapsed_s += dt;
                if self.immune_diff_anim_elapsed_s >= 1.35 {
                    self.immune_diff_anim_elapsed_s = 0.0;
                    if self.immune_diff_anim_idx + 1 < self.immune_diff_anim_path.len() {
                        let prev_st = self.immune_diff_anim_path[self.immune_diff_anim_idx];
                        self.immune_diff_anim_idx += 1;
                        let next_st = self.immune_diff_anim_path[self.immune_diff_anim_idx];
                        self.world.set_immune_subtype(next_st);
                        self.selected_info = None;
                        self.status_banner = format!(
                            "Differentiating: {} -> {} via {}",
                            prev_st.short_label(),
                            next_st.short_label(),
                            next_st.branch_cue()
                        );
                        if self.immune_diff_anim_idx + 1 >= self.immune_diff_anim_path.len() {
                            self.immune_diff_anim_path.clear();
                        }
                    } else {
                        self.immune_diff_anim_path.clear();
                    }
                }
            }
        }
        ctx.request_repaint();

        if cfg!(target_os = "android") && now.duration_since(self.last_perf_log).as_secs_f32() >= 5.0
        {
            self.last_perf_log = now;
            eprintln!(
                "[cyto-perf] lineage={} fps={:.1} phys_ms={:.2} draw_ms={:.2} inst={}",
                self.world.params.cell_type.short_label(),
                self.fps,
                self.world.last_physics_ms,
                self.last_render_ms,
                self.scene_frame.total_gpu_instances()
            );
        }

        let cell_type = self.world.params.cell_type;
        let stage = self.world.cycle.current_stage();
        let compact_ui = ctx.screen_rect().width() < 1120.0;

        // 1. Compact Header & Radial Launchers
        egui::TopBottomPanel::top("top_menu_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("CRV Science Cell Atlas v1.7")
                        .strong()
                        .color(Color32::from_rgb(56, 189, 248)),
                );
                ui.separator();

                let atlas_btn = egui::Button::new(
                    RichText::new(if self.show_cell_radial {
                        "Close Atlas"
                    } else {
                        "Cell Atlas (32)"
                    })
                    .strong()
                    .color(Color32::WHITE),
                )
                .fill(Color32::from_rgb(24, 92, 148))
                .corner_radius(CornerRadius::same(8));
                if ui
                    .add(atlas_btn)
                    .on_hover_text("Open the 32-Lineage Categorized Cell Atlas Radial Menu")
                    .clicked()
                {
                    self.close_embryo();
                    self.show_cell_radial = !self.show_cell_radial;
                    if self.show_cell_radial {
                        self.radial_view = RadialAtlasView::Overview;
                    }
                    self.show_tools_radial = false;
                }

                let embryo_btn = egui::Button::new(
                    RichText::new(if self.embryo.open { "Embryo [Active]" } else { "Embryo" })
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(if self.embryo.open {
                    Color32::from_rgb(18, 128, 98)
                } else {
                    Color32::from_rgb(28, 72, 92)
                })
                .stroke(Stroke::new(1.2_f32, Color32::from_rgb(84, 224, 186)))
                .corner_radius(CornerRadius::same(8));
                if ui
                    .add(embryo_btn)
                    .on_hover_text("Interactive 3D Embryogenesis & Cleavage Divisions (Div 0 -> 16) across 6 Symmetries")
                    .clicked()
                {
                    if self.embryo.open {
                        self.close_embryo();
                    } else {
                        self.open_embryo(None);
                    }
                }

                let active_badge = if cell_type == CellType::ImmuneLeukocyte {
                    format!(
                        "{} [{}]",
                        cell_type.short_label(),
                        self.world.params.immune_subtype.short_label()
                    )
                } else {
                    cell_type.label().to_string()
                };
                if ui
                    .selectable_label(
                        cell_type == CellType::ImmuneLeukocyte && self.show_immune_tree_modal,
                        RichText::new(active_badge)
                            .strong()
                            .color(Color32::from_rgb(226, 240, 255)),
                    )
                    .on_hover_text(if cell_type == CellType::ImmuneLeukocyte {
                        "Click to toggle Hematopoietic Differentiation Tree"
                    } else {
                        "Click to switch cell lineage in Cell Atlas Radial"
                    })
                    .clicked()
                {
                    if cell_type == CellType::ImmuneLeukocyte {
                        self.show_immune_tree_modal = !self.show_immune_tree_modal;
                    } else {
                        self.show_cell_radial = true;
                    }
                }

                ui.separator();
                let play_label = if self.world.params.paused {
                    "Resume"
                } else {
                    "Pause"
                };
                if ui.button(play_label).clicked() {
                    self.world.params.paused = !self.world.params.paused;
                }

                let tools_btn = egui::Button::new(
                    RichText::new("Tools Radial")
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(if self.show_tools_radial {
                    Color32::from_rgb(92, 64, 156)
                } else {
                    Color32::from_rgb(44, 56, 82)
                })
                .corner_radius(CornerRadius::same(8));
                if ui
                    .add(tools_btn)
                    .on_hover_text("Codex, Tour, Labs, Quiz, Compare, Stain/Cut, Panels, File")
                    .clicked()
                {
                    self.show_tools_radial = !self.show_tools_radial;
                    self.show_cell_radial = false;
                }

                ui.menu_button("Camera", |ui| {
                    let lineage_title = format!(
                        "Focus: {} (F)",
                        OrbitCamera3D::lineage_focus_label(
                            cell_type,
                            self.world.params.immune_subtype
                        )
                    );
                    if ui.button(lineage_title).clicked() {
                        let mut goal = self.camera.clone();
                        goal.apply_lineage_preset(cell_type, self.world.params.immune_subtype);
                        self.camera_goal = Some(goal);
                        ui.close_menu();
                    }
                    ui.separator();
                    for (code, title) in [
                        ("overview", "Overview Cutaway (R)"),
                        ("nucleus", "Nucleus / SPBs"),
                        ("spindle", "Spindle / Bud Neck"),
                        ("golgi", "Golgi / Actin Cables"),
                        ("furrow", "Division Site (Furrow / Plate / Septum)"),
                    ] {
                        if ui.button(title).clicked() {
                            let mut goal = self.camera.clone();
                            goal.apply_preset(code);
                            self.camera_goal = Some(goal);
                            ui.close_menu();
                        }
                    }
                });

                ui.menu_button("File", |ui| {
                    if ui.button("Export Snapshot (cyto_snapshot.json)").clicked() {
                        let snap = CytoSnapshotV1::from_world(&self.world);
                        match snap.save_json_file("cyto_snapshot.json") {
                            Ok(()) => {
                                self.status_banner = "Exported cyto_snapshot.json".to_string()
                            }
                            Err(e) => self.status_banner = format!("Export failed: {e}"),
                        }
                        ui.close_menu();
                    }
                    if ui.button("Import Snapshot (cyto_snapshot.json)").clicked() {
                        match CytoSnapshotV1::load_json_file("cyto_snapshot.json") {
                            Ok(snap) => {
                                snap.apply_to_world(&mut self.world);
                                self.status_banner = "Imported cyto_snapshot.json".to_string();
                            }
                            Err(e) => self.status_banner = format!("Import failed: {e}"),
                        }
                        ui.close_menu();
                    }
                    if ui.button("Export Telemetry CSV (cyto_telemetry.csv)").clicked() {
                        let csv = self.world.export_telemetry_csv_string();
                        match std::fs::write("cyto_telemetry.csv", csv) {
                            Ok(()) => {
                                self.status_banner =
                                    "Exported live telemetry -> cyto_telemetry.csv".to_string()
                            }
                            Err(e) => self.status_banner = format!("CSV export failed: {e}"),
                        }
                        ui.close_menu();
                    }
                    if ui.button("Export Lab Report (cyto_lab_report.md)").clicked() {
                        self.export_lab_report_to_disk();
                        ui.close_menu();
                    }
                    if ui.button("39-Organelle Semantic Color Key").clicked() {
                        self.show_color_rationale_modal = true;
                        ui.close_menu();
                    }
                    if ui.button("Keyboard & Touch Controls (?)").clicked() {
                        self.show_shortcuts_modal = true;
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("About CRV Science Cell Atlas").clicked() {
                        self.show_about_modal = true;
                        ui.close_menu();
                    }
                    if ui.button("Privacy Policy (Offline)").clicked() {
                        self.show_privacy_modal = true;
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Reset Current Lineage Baseline").clicked() {
                        let prof = self.world.perf_profile;
                        self.world = IntracellularWorld::new_with_type(42, cell_type);
                        self.world.set_performance_profile(prof);
                        self.active_lab_idx = None;
                        self.selected_info = None;
                        self.status_banner =
                            "Reset simulation to physiological baseline.".to_string();
                        ui.close_menu();
                    }
                });

                ui.small(format!(
                    "t={:.1}s | {} | Re={:.1e}",
                    self.world.sim_time_s,
                    stage.short_code(),
                    self.world.fluid.reynolds_number
                ));
            });
        });

        // 2. Cell Cycle & Environment Stage Bar + Live Biological Narrative
        egui::TopBottomPanel::top("cell_cycle_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong("Stage:");
                for st in CellCycleStage::ALL {
                    let is_curr = stage == st;
                    let is_mitotic_stage = matches!(
                        st,
                        CellCycleStage::G1Growth
                            | CellCycleStage::SSynthesis
                            | CellCycleStage::G2Preparation
                            | CellCycleStage::Prophase
                            | CellCycleStage::Prometaphase
                            | CellCycleStage::Metaphase
                            | CellCycleStage::Anaphase
                            | CellCycleStage::Telophase
                            | CellCycleStage::Cytokinesis
                            | CellCycleStage::FinalCytokinesis
                    );
                    let crossed_out = (st == CellCycleStage::Movement
                        && cell_type.is_always_stationary())
                        || (is_mitotic_stage && cell_type.is_post_mitotic_g0());

                    let label_txt = if crossed_out {
                        RichText::new(st.short_code())
                            .strikethrough()
                            .color(Color32::from_rgb(108, 118, 138))
                    } else if is_curr {
                        RichText::new(st.short_code()).color(Color32::BLACK).strong()
                    } else {
                        RichText::new(st.short_code()).color(Color32::from_rgb(226, 232, 240))
                    };
                    let fill_col = if crossed_out {
                        Color32::from_rgb(20, 26, 38)
                    } else if is_curr {
                        if st == CellCycleStage::Movement || st == CellCycleStage::Environment {
                            Color32::from_rgb(52, 211, 153)
                        } else if st == CellCycleStage::FinalCytokinesis {
                            Color32::from_rgb(244, 178, 84)
                        } else {
                            Color32::from_rgb(56, 189, 248)
                        }
                    } else {
                        Color32::from_rgb(30, 41, 59)
                    };
                    let btn = egui::Button::new(label_txt)
                        .fill(fill_col)
                        .corner_radius(CornerRadius::same(6));
                    let tip = if st == CellCycleStage::Movement && cell_type.is_always_stationary()
                    {
                        format!(
                            "{} is anchored/non-motile — self-propulsion disabled (see Env tab instead).",
                            cell_type.short_label()
                        )
                    } else if is_mitotic_stage && cell_type.is_post_mitotic_g0() {
                        format!(
                            "{} is post-mitotic / anucleate (G0) — does not divide.",
                            cell_type.short_label()
                        )
                    } else {
                        st.biological_summary_for(cell_type).to_string()
                    };
                    if ui
                        .add_enabled(!crossed_out, btn)
                        .on_hover_text(tip)
                        .on_disabled_hover_text(if crossed_out {
                            "Unavailable for this cell's physiology (crossed out)"
                        } else {
                            ""
                        })
                        .clicked()
                    {
                        self.world.set_cell_cycle_stage(st);
                    }
                }
                ui.separator();
                ui.add_enabled(
                    !cell_type.is_post_mitotic_g0(),
                    egui::Checkbox::new(&mut self.world.cycle.auto_advance, "Auto-Cycle"),
                );
                ui.separator();
                ui.small("Stain:");
                for mm in MicroscopyMode::ALL {
                    if ui
                        .selectable_label(
                            self.world.visibility.microscopy_mode == mm,
                            mm.label(),
                        )
                        .on_hover_text("Cycle microscopy rendering mode (Shortcut: V)")
                        .clicked()
                    {
                        self.world.visibility.microscopy_mode = mm;
                        self.status_banner = format!("Microscopy Mode: {}", mm.label());
                    }
                }
                if !self.world.cycle.quiescent_g0 && !self.world.cycle.movement_mode {
                    let mut phi = self.world.cycle.phi;
                    if ui
                        .add(egui::Slider::new(&mut phi, 0.0..=0.999).text("phi"))
                        .changed()
                    {
                        self.world.cycle.phi = phi;
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(stage.full_title_for(cell_type))
                        .small()
                        .strong()
                        .color(Color32::from_rgb(125, 211, 252)),
                );
                ui.small("—");
                ui.small(stage.biological_summary_for(cell_type));
            });
        });

        // 3a. Samsung / Android Tablet Always-On Bottom Taskbar Spacer
        #[cfg(target_os = "android")]
        egui::TopBottomPanel::bottom("android_taskbar_spacer")
            .exact_height(40.0)
            .frame(egui::Frame::NONE.fill(Color32::from_rgb(6, 10, 18)))
            .show(ctx, |ui| {
                ui.allocate_space(ui.available_size());
            });

        // 3b. Bottom Status Bar
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if let Some(reason) = &self.world.cycle.checkpoint_arrested_reason {
                    ui.colored_label(
                        Color32::from_rgb(251, 113, 133),
                        format!("CHECKPOINT ARREST: {reason}"),
                    );
                    ui.separator();
                }
                ui.small(&self.status_banner);
            });
        });

        // 4. Collapsible Left Organelles Panel
        if !self.codex.open && self.show_left_panel {
            egui::SidePanel::left("organelles_left_panel")
                .default_width(if compact_ui { 245.0 } else { 285.0 })
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading(cell_type.short_label());
                        if ui
                            .small_button("Show All")
                            .on_hover_text("Restore visibility of all compartments")
                            .clicked()
                        {
                            for k in OrganelleKind::ALL {
                                self.world.visibility.set_visible(k, true);
                            }
                        }
                    });
                    ui.small(cell_type.label());
                    ui.horizontal(|ui| {
                        let w = (ui.available_width() - 28.0_f32).max(80.0_f32);
                        ui.add(
                            egui::TextEdit::singleline(&mut self.organelle_filter)
                                .desired_width(w)
                                .hint_text("Filter organelles..."),
                        );
                        if !self.organelle_filter.is_empty()
                            && ui
                                .small_button("x")
                                .on_hover_text("Clear organelle filter")
                                .clicked()
                        {
                            self.organelle_filter.clear();
                        }
                    });
                    ui.separator();

                    let filter_q = self.organelle_filter.trim().to_ascii_lowercase();
                    let mut inspect_kind: Option<OrganelleKind> = None;
                    let mut solo_kind: Option<OrganelleKind> = None;
                    let mut focus_kind: Option<OrganelleKind> = None;
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        let mut shown_count = 0usize;
                        for kind in OrganelleKind::ALL {
                            if !kind.present_in(cell_type) {
                                continue;
                            }
                            if !filter_q.is_empty()
                                && !kind
                                    .label_for(cell_type)
                                    .to_ascii_lowercase()
                                    .contains(&filter_q)
                                && !kind.label().to_ascii_lowercase().contains(&filter_q)
                            {
                                continue;
                            }
                            shown_count += 1;
                            let [r, g, b, _] = kind.rgba_u8();
                            let swatch = Color32::from_rgb(r, g, b);
                            let mut vis = self.world.visibility.is_visible(kind);
                            ui.horizontal(|ui| {
                                let (swatch_rect, _) =
                                    ui.allocate_exact_size(Vec2::new(14.0, 14.0), Sense::hover());
                                ui.painter().rect_filled(
                                    swatch_rect,
                                    CornerRadius::same(3),
                                    swatch,
                                );
                                if ui.checkbox(&mut vis, kind.label_for(cell_type)).changed() {
                                    self.world.visibility.set_visible(kind, vis);
                                }
                                if ui
                                    .small_button("Solo")
                                    .on_hover_text("Isolate this organelle with translucent membrane + nucleus context")
                                    .clicked()
                                {
                                    solo_kind = Some(kind);
                                }
                                if ui
                                    .small_button("Go")
                                    .on_hover_text("Select & glide 3D camera onto this organelle")
                                    .clicked()
                                {
                                    focus_kind = Some(kind);
                                }
                                if ui
                                    .small_button("i")
                                    .on_hover_text("Open Organelle Study Card")
                                    .clicked()
                                {
                                    inspect_kind = Some(kind);
                                }
                            });
                        }
                        if shown_count == 0 {
                            ui.small("No matching organelles.");
                        }

                        ui.separator();
                        match cell_type {
                            CellType::ApicomplexanTachyzoite => {
                                let av = APICOMPLEXAN_VOLUMES;
                                ui.strong("T. gondii Vol % (PMC99006)");
                                ui.small(format!(
                                    "Cytosol/Glideo {:.0}% | Nuc/ER/Golgi {:.0}% | Rhop/Mic/GRA {:.0}% | IMC/Conoid/SPMT {:.0}% | Mito/Apico {:.0}%",
                                    av.cytosol_and_glideosome_pct,
                                    av.nucleus_centrocone_er_golgi_pct,
                                    av.rhoptries_micronemes_dense_granules_pct,
                                    av.imc_pellicle_conoid_spmt_pct,
                                    av.lasso_mitochondrion_and_apicoplast_pct
                                ));
                            }
                            CellType::CiliateParamecium => {
                                let pv = PARAMECIUM_VOLUMES;
                                ui.strong("P. caudatum Vol % (PMC8208649)");
                                ui.small(format!(
                                    "Endoplasm {:.0}% | Pellicle/Cilia {:.0}% | CVCs & DVs {:.0}% | MAC+MIC {:.0}% | Mito/Cryst {:.0}%",
                                    pv.endoplasm_cyclosis_cytosol_pct,
                                    pv.pellicle_alveoli_cilia_trichocysts_pct,
                                    pv.star_contractile_and_digestive_vacuoles_pct,
                                    pv.macronucleus_and_micronucleus_pct,
                                    pv.mitochondria_er_golgi_crystals_pct
                                ));
                            }
                            CellType::MammalianNeuron => {
                                let nv = MAMMALIAN_NEURON_VOLUMES;
                                ui.strong("Multipolar Neuron Vol % (PMC4322369)");
                                ui.small(format!(
                                    "Soma/Axoplasm {:.0}% | Dendrites/Spines {:.0}% | Myelin/AIS {:.0}% | Nissl/Mito {:.0}% | Nucl/Syn {:.0}%",
                                    nv.somatodendritic_axoplasm_pct,
                                    nv.dendritic_arbor_spines_pct,
                                    nv.myelin_ais_axon_pct,
                                    nv.nissl_er_mito_golgi_pct,
                                    nv.nucleus_and_synaptic_pools_pct
                                ));
                            }
                            CellType::ProtistAmoebaProteus => {
                                let av = AMOEBA_PROTEUS_VOLUMES;
                                ui.strong("Amoeba proteus Vol % (BNID 117325)");
                                ui.small(format!(
                                    "Endoplasm Sol {:.0}% | Ectoplasm Gel {:.0}% | Vacuoles {:.0}% | Mito/Cryst {:.1}% | Nucleus {:.1}%",
                                    av.endoplasm_sol_pct,
                                    av.ectoplasm_gel_hyaline_pct,
                                    av.food_and_contractile_vacuoles_pct,
                                    av.mito_crystals_endomembrane_pct,
                                    av.discoid_nucleus_pct
                                ));
                            }
                            CellType::FungalBuddingYeast => {
                                let yv = BUDDING_YEAST_VOLUMES;
                                ui.strong("S. cerevisiae Vol % (BNID 110469)");
                                ui.small(format!(
                                    "Cytosol/ER/Golgi {:.1}% | Vacuole {:.1}% | Nucleus {:.1}% | Mito/Lipid {:.1}%",
                                    yv.cytosol_er_golgi_pct,
                                    yv.fungal_vacuole_pct,
                                    yv.nucleus_pct,
                                    yv.mito_lipid_bodies_pct
                                ));
                            }
                            CellType::PlantParenchyma => {
                                let pv = PLANT_MESOPHYLL_VOLUMES;
                                ui.strong("Spinach Mesophyll Vol % (BioNumbers)");
                                ui.small(format!(
                                    "Central Vacuole {:.0}% | Chloroplasts {:.1}% | Cytosol {:.1}% | Mitochondria {:.2}%",
                                    pv.central_vacuole_pct,
                                    pv.chloroplasts_pct,
                                    pv.cytosol_pct,
                                    pv.mitochondria_pct
                                ));
                            }
                            CellType::AnimalSomatic | CellType::AnimalMeiosis => {
                                let v = HEPATOCYTE_TABLE_12_1;
                                ui.strong(if cell_type == CellType::AnimalMeiosis {
                                    "Mammalian Gametocyte Compartments"
                                } else {
                                    "Hepatocyte Vol % (Table 12-1)"
                                });
                                ui.small(format!(
                                    "Cytosol {:.0}% | Mitochondria {:.0}% | Rough ER {:.0}% | SER+Golgi {:.0}% | Nucleus {:.0}%",
                                    v.cytosol_pct,
                                    v.mitochondria_pct,
                                    v.rough_er_pct,
                                    v.smooth_er_plus_golgi_pct,
                                    v.nucleus_pct
                                ));
                            }
                            CellType::ImmuneLeukocyte => {
                                let sub = self.world.params.immune_subtype;
                                ui.strong(sub.full_label());
                                ui.small(format!(
                                    "Markers: {} | TF: {}",
                                    sub.cd_markers(),
                                    sub.transcription_factors()
                                ));
                            }
                            CellType::Osteocyte => {
                                ui.strong("Bone Osteocyte Lacunar-Canalicular Pool");
                                ui.small("40-80 Canalicular Dendrites | Piezo1/Cx43 Mechanosensor | SOST/FGF23 Endocrine Control");
                            }
                            CellType::SkeletalMyocyte => {
                                ui.strong("Striated Skeletal Myofiber (~2.2 um Sarcomeres)");
                                ui.small("Myofibrils ~80% vol | SR/T-Tubule Triads ~8% | Intermyofibrillar Mito ~7% | Subsarcolemmal Myonuclei");
                            }
                            CellType::IntestinalEnterocyte => {
                                ui.strong("Intestinal Brush-Border Enterocyte Polarity");
                                ui.small("~2,000 Apical Microvilli (>20x area) | ZO-1 Tight Junctions | Apical SER & Chylomicron Export");
                            }
                            CellType::AlveolarPneumocyte => {
                                ui.strong("Alveolar Blood-Air Gas Exchange Unit");
                                ui.small("AT2 DPPC Lamellar Bodies -> Tubular Myelin | Barrier <0.5 um | Capillary RBC O2/CO2 Exchange");
                            }
                            CellType::CnidarianCnidocyte => {
                                ui.strong("Cnidarian Stinging Nematocyte (150 Bar)");
                                ui.small("Pressurized Minicollagen Capsule | Coiled Barbed Harpoon | Mechanosensory Cnidocil Trigger");
                            }
                            CellType::Erythrocyte => {
                                ui.strong("Mature Anucleate Erythrocyte (Biconcave Disc)");
                                ui.small("~8.0 um x 2.0 um | 270M Hemoglobin/Cell | Spectrin-Ankyrin Cortex | Zero Mitochondria/Nucleus");
                            }
                            CellType::Photoreceptor => {
                                ui.strong("Retinal Rod Photoreceptor (Opsin Stack)");
                                ui.small("~450 Rhodopsin Discs | Connecting Cilium |Ribbon Synapse | Dark Current ~-40 mV");
                            }
                            CellType::Cardiomyocyte => {
                                ui.strong("Striated Cardiomyocyte (Branched Syncytium)");
                                ui.small("Intercalated Discs (Cx43) | T-Tubule Dyads | Binucleate (~60% 2x2n) | High-Density Cristae");
                            }
                            CellType::Spermatozoon => {
                                ui.strong("Flagellated Spermatozoon (Haploid n=23)");
                                ui.small("Acrosome Cap (ZP3) | Helical Mitochondrial Sheath | 9+2 Axoneme & Outer Dense Fibers");
                            }
                            CellType::Hepatocyte => {
                                ui.strong("Polarized Hepatocyte (Metabolic Hub)");
                                ui.small("Basolateral Space of Disse | Apical Bile Canaliculus | CYP450 Smooth ER & Glycogen Rosettes");
                            }
                            CellType::PancreaticBeta => {
                                ui.strong("Islet Pancreatic Beta Cell (Insulin Secretor)");
                                ui.small("K_ATP/CaV1.2 Trigger | Zn2+-Crystalline Dense-Core Granules | Biphasic Exocytosis");
                            }
                            CellType::InnerEarHairCell => {
                                ui.strong("Cochlear Inner Ear Hair Cell (Mechanosensor)");
                                ui.small("Staircase Stereocilia Bundle | Cadherin-23/PCDH15 Tip Links | Kinocilium & Ribbon Synapse");
                            }
                            CellType::Adipocyte => {
                                if self.world.params.turgor_pressure_mpa >= 0.50 {
                                    ui.strong("Brown Thermogenic Adipocyte (UCP1-Active)");
                                    ui.small("Multilocular Lipid Droplets | UCP1 Proton-Leak Mitochondria | Non-Shivering Heat");
                                } else {
                                    ui.strong("White Storage Adipocyte (Unilocular TAG)");
                                    ui.small("Massive Central TAG Droplet | Compressed Signet-Ring Nucleus & Thin Rim Cytosol");
                                }
                            }
                            CellType::Platelet => {
                                ui.strong("Anucleate Thrombocyte / Platelet (Hemostasis)");
                                ui.small("Open Canalicular System | Marginal MT Coil | Alpha/Dense Granules & Filopodia");
                            }
                            CellType::Bacterium => {
                                ui.strong("Gram-Negative Rod Bacterium (E. coli-like)");
                                ui.small("Nucleoid (No Nucleus) | 70S Polysomes | FtsZ/ParABS Segregation | Proton-Driven Flagella");
                            }
                            CellType::Cyanobacterium => {
                                ui.strong("Photosynthetic Cyanobacterium (Oxygenic)");
                                ui.small("Concentric Thylakoid Lamellae | Phycobilisomes | Carboxysomes (RuBisCO) | Gas Vesicles");
                            }
                            CellType::Archaeon => {
                                ui.strong("Extremophile Archaeon (S-Layer Lattice)");
                                ui.small("Crystalline Hexagonal S-Layer | Ether-Linked Monolayer | Histone-Wrapped DNA & Archaellum");
                            }
                            CellType::PlantGuardCell => {
                                ui.strong("Stomatal Guard Cell (Reniform Valve)");
                                ui.small("Thickened Ventral Pore Wall | Radial Cellulose Microfibrils | K+/Malate Osmotic Turgor");
                            }
                            CellType::MarineDiatom => {
                                ui.strong("Silica Marine Diatom (Opaline Frustule)");
                                ui.small("Epitheca/Hypotheca Nanoporous SiO2 | Fucoxanthin Plastids | Gliding Raphe Mucilage");
                            }
                            CellType::Dinoflagellate => {
                                ui.strong("Armored Marine Dinoflagellate (Thecate)");
                                ui.small("Cellulose Thecal Plates | Condensed Dinokaryon (No Histones) | Bioluminescent Scintillons");
                            }
                            CellType::Euglena => {
                                ui.strong("Mixotrophic Euglena (Helical Pellicle)");
                                ui.small("Flexible Pellicle Strips | Red Stigma Eyespot & Paraflagellar Body | Paramylon Reserves");
                            }
                            CellType::HumanOocyte => {
                                ui.strong("Human MII Oocyte (Zona Pellucida)");
                                ui.small("Zona Pellucida & Corona Radiata | Eccentric MII Spindle | Cortical Granules (Ca2+ Wave)");
                            }
                            CellType::ReptileOvum => {
                                ui.strong("Macrolecithal Sauropsid Ovum (Megalecithal)");
                                ui.small("Massive Concentric Yolk Sphere | Apical Germinal Blastodisc | Discoidal Cleavage Pole");
                            }
                        }
                    });
                    if let Some(sk) = solo_kind {
                        for k in OrganelleKind::ALL {
                            let keep = k == sk
                                || k == OrganelleKind::PlasmaMembrane
                                || k == OrganelleKind::NucleusEnvelope;
                            self.world.visibility.set_visible(k, keep);
                        }
                        self.select_organelle_from_scene(sk);
                    }
                    if let Some(fk) = focus_kind {
                        self.select_organelle_from_scene(fk);
                        if let Some(info) = &self.selected_info {
                            let mut goal = self.camera.clone();
                            goal.focus_on(
                                info.position_um,
                                (info.radius_um * 3.8_f32).clamp(9.5_f32, 21.0_f32),
                            );
                            self.camera_goal = Some(goal);
                            self.status_banner =
                                format!("Focused on {}", fk.label_for(cell_type));
                        }
                    }
                    if let Some(k) = inspect_kind {
                        self.select_organelle_from_scene(k);
                    }
                    if cfg!(target_os = "android") {
                        ui.add_space(48.0);
                    }
                });
        }

        // 5. Collapsible Right Inspector, Study Card, & Physics Panel
        if !self.codex.open && self.show_right_panel {
            egui::SidePanel::right("physics_right_panel")
                .default_width(if compact_ui { 280.0 } else { 315.0 })
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        // Active Guided Lab Prompt Banner with Live Verification Checklist
                        if let Some(lab_idx) = self.active_lab_idx {
                            let lab = ALL_LAB_PROTOCOLS[lab_idx];
                            let milestones = self.lab_milestones(lab_idx);
                            let mut trigger_report = false;
                            egui::Frame::NONE
                                .fill(Color32::from_rgb(17, 29, 48))
                                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 189, 248)))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.strong(
                                            RichText::new(lab.title)
                                                .color(Color32::from_rgb(56, 189, 248)),
                                        );
                                        if ui.small_button("Report").clicked() {
                                            trigger_report = true;
                                        }
                                        if ui.small_button("Clear").clicked() {
                                            self.active_lab_idx = None;
                                        }
                                    });
                                    ui.small(lab.objective);
                                    ui.small(
                                        RichText::new(format!("Observe: {}", lab.observation_prompt))
                                            .color(Color32::from_rgb(186, 230, 253)),
                                    );
                                    ui.add_space(4.0);
                                    for (goal_lbl, done) in milestones {
                                        let col = if done {
                                            Color32::from_rgb(52, 211, 153)
                                        } else {
                                            Color32::from_rgb(148, 163, 184)
                                        };
                                        let mark = if done { "[DONE]" } else { "[ ]" };
                                        ui.small(
                                            RichText::new(format!("{mark} {goal_lbl}")).color(col),
                                        );
                                    }
                                });
                            if trigger_report {
                                self.export_lab_report_to_disk();
                            }
                            ui.add_space(6.0);
                        }

                        // Undergrad/Grad Organelle Study Card
                        let mut zoom_target: Option<(glam::Vec3, f32)> = None;
                        let mut reset_overview = false;
                        let mut solo_selected: Option<OrganelleKind> = None;
                        let mut show_all_organelles = false;
                        let mut close_card = false;
                        if let Some(info) = &self.selected_info {
                            let card = study_card_for(info.kind, cell_type);
                            let [r, g, b, _] = info.kind.rgba_u8();
                            let um_scale = cell_type.model_unit_to_real_um();
                            egui::Frame::NONE
                                .fill(Color32::from_rgb(15, 23, 42))
                                .stroke(Stroke::new(1.2_f32, Color32::from_rgb(r, g, b)))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    ui.strong(format!(
                                        "{} ({})",
                                        info.kind.label_for(cell_type),
                                        info.kind.hex_rgb()
                                    ));
                                    ui.horizontal_wrapped(|ui| {
                                        if ui
                                            .small_button("Zoom In")
                                            .on_hover_text("Glide camera directly onto this organelle")
                                            .clicked()
                                        {
                                            zoom_target = Some((
                                                info.position_um,
                                                (info.radius_um * 5.2).clamp(8.5, 16.5),
                                            ));
                                        }
                                        if ui
                                            .small_button("Overview")
                                            .on_hover_text("Glide back to whole-cell cutaway overview")
                                            .clicked()
                                        {
                                            reset_overview = true;
                                        }
                                        if ui
                                            .small_button("Solo")
                                            .on_hover_text("Isolate this organelle with membrane + nucleus context")
                                            .clicked()
                                        {
                                            solo_selected = Some(info.kind);
                                        }
                                        if ui
                                            .small_button("Show All")
                                            .on_hover_text("Restore visibility of all organelles")
                                            .clicked()
                                        {
                                            show_all_organelles = true;
                                        }
                                        if ui
                                            .small_button("x")
                                            .on_hover_text("Close Study Card (Esc)")
                                            .clicked()
                                        {
                                            close_card = true;
                                        }
                                    });
                                    ui.small(format!(
                                        "r ~ {:.2} um | |v| = {:.2} um/s | {}",
                                        info.radius_um * um_scale,
                                        info.speed_um_s,
                                        info.extra_note
                                    ));
                                    ui.separator();
                                    ui.small(format!("Structure: {}", card.structure));
                                    ui.small(format!("Function: {}", card.function));
                                    ui.small(format!("Markers: {}", card.molecular_markers));
                                    ui.small(format!("BioNumbers: {}", card.bionumbers));
                                    ui.small(
                                        RichText::new(format!("Refs: {}", card.citations))
                                            .color(Color32::from_rgb(125, 211, 252)),
                                    );
                                });
                            ui.separator();
                        }
                        if let Some((pos, dist)) = zoom_target {
                            let mut goal = self.camera.clone();
                            goal.focus_on(pos, dist);
                            self.camera_goal = Some(goal);
                        } else if reset_overview {
                            let mut goal = self.camera.clone();
                            goal.apply_preset("overview");
                            self.camera_goal = Some(goal);
                        }
                        if let Some(sk) = solo_selected {
                            for k in OrganelleKind::ALL {
                                let keep = k == sk
                                    || k == OrganelleKind::PlasmaMembrane
                                    || k == OrganelleKind::NucleusEnvelope;
                                self.world.visibility.set_visible(k, keep);
                            }
                            self.status_banner = format!("Solo view: {}", sk.label_for(cell_type));
                        } else if show_all_organelles {
                            for k in OrganelleKind::ALL {
                                self.world.visibility.set_visible(k, true);
                            }
                            self.status_banner = "Restored visibility of all organelles".to_string();
                        }
                        if close_card {
                            self.selected_info = None;
                        }

                        ui.horizontal(|ui| {
                            ui.heading("Biophysics & Viewport");
                            if ui
                                .small_button("Reset")
                                .on_hover_text("Restore physiological baseline biophysics")
                                .clicked()
                            {
                                self.world.params.temperature_k = 310.15_f32;
                                self.world.params.cytosol_viscosity_cp = 2.0_f32;
                                self.world.params.crowding_fraction = 0.22_f32;
                                self.world.params.atp_mm = 3.0_f32;
                                self.world.params.turgor_pressure_mpa = 0.65_f32;
                                self.world.params.time_scale = 0.30_f32;
                                self.status_banner =
                                    "Biophysics reset to physiological baseline (310 K, 2.0 cP, 3.0 mM ATP)"
                                        .to_string();
                            }
                        });
                        ui.add(
                            egui::Slider::new(&mut self.world.params.temperature_k, 285.0..=315.0)
                                .text("Temp (K)"),
                        );
                        ui.add(
                            egui::Slider::new(
                                &mut self.world.params.cytosol_viscosity_cp,
                                0.7..=8.0,
                            )
                            .text("Viscosity (cP)"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.world.params.crowding_fraction, 0.05..=0.45)
                                .text("Crowding phi"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.world.params.atp_mm, 0.05..=5.0)
                                .text("ATP (mM)"),
                        );
                        let (sec_lbl, sec_unit, sec_tip) = cell_type.secondary_slider_spec();
                        ui.add(
                            egui::Slider::new(
                                &mut self.world.params.turgor_pressure_mpa,
                                0.0..=1.0,
                            )
                            .text(format!("{sec_lbl} ({sec_unit})")),
                        )
                        .on_hover_text(sec_tip);
                        ui.add(
                            egui::Slider::new(&mut self.world.params.time_scale, 0.05..=2.0)
                                .text("Time Scale"),
                        );

                        ui.checkbox(
                            &mut self.world.visibility.show_fluid_streamlines,
                            "3D Cytosolic Flow Streamlines",
                        );
                        ui.checkbox(
                            &mut self.world.visibility.show_velocity_vectors,
                            "3D Fluid Velocity Vectors",
                        );

                        ui.horizontal_wrapped(|ui| {
                            ui.label("Labels:");
                            for lm in LabelMode::ALL {
                                ui.selectable_value(&mut self.label_mode, lm, lm.label());
                            }
                        });

                        ui.horizontal_wrapped(|ui| {
                            ui.label("Cutaway:");
                            ui.selectable_value(
                                &mut self.world.visibility.cutaway_mode,
                                CutawayMode::EquatorialWedge,
                                "Wedge",
                            );
                            ui.selectable_value(
                                &mut self.world.visibility.cutaway_mode,
                                CutawayMode::CoronalHalf,
                                "Half",
                            );
                            ui.selectable_value(
                                &mut self.world.visibility.cutaway_mode,
                                CutawayMode::IntactCell,
                                "Intact",
                            );
                            ui.selectable_value(
                                &mut self.world.visibility.cutaway_mode,
                                CutawayMode::InteractiveZSlice,
                                "Z-Slice",
                            );
                        });
                        if self.world.visibility.cutaway_mode == CutawayMode::InteractiveZSlice {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::Slider::new(
                                        &mut self.world.visibility.slice_z_um,
                                        -10.0..=10.0,
                                    )
                                    .text("Z-Slice (um)"),
                                );
                                if ui
                                    .small_button("Z=0")
                                    .on_hover_text("Reset optical Z-slice plane to equator (0.0 um)")
                                    .clicked()
                                {
                                    self.world.visibility.slice_z_um = 0.0;
                                }
                            });
                        }

                        ui.horizontal(|ui| {
                            ui.label("View:");
                            for mm in MicroscopyMode::ALL {
                                ui.selectable_value(
                                    &mut self.world.visibility.microscopy_mode,
                                    mm,
                                    mm.label(),
                                );
                            }
                        });

                        ui.horizontal(|ui| {
                            ui.label("Perf:");
                            let mut prof = self.world.perf_profile;
                            for p_opt in PerformanceProfile::ALL {
                                let short = match p_opt {
                                    PerformanceProfile::DesktopHigh => "PC",
                                    PerformanceProfile::AndroidBalanced => "Android",
                                    PerformanceProfile::UltraFast => "Fast",
                                };
                                if ui.selectable_label(prof == p_opt, short).clicked() {
                                    prof = p_opt;
                                }
                            }
                            if prof != self.world.perf_profile {
                                self.world.set_performance_profile(prof);
                            }
                        });

                        let d_mito = stokes_einstein_d_um2_per_s(
                            self.world.params.temperature_k,
                            self.world.params.cytosol_viscosity_cp,
                            self.world.params.crowding_fraction,
                            0.55,
                        );
                        ui.separator();
                        ui.strong("Live Intracellular Telemetry");
                        let base_vol = cell_type.baseline_volume_um3();
                        ui.small(format!(
                            "Vol: {:.0} um^3 | Streaming RMS: {:.3} um/s | {}",
                            base_vol * self.world.morphology.volume_scale,
                            self.world.fluid.rms_speed_um_s,
                            cell_type.ploidy_label()
                        ));
                        let peclet = (self.world.fluid.rms_speed_um_s
                            * cell_type.characteristic_length_um())
                            / d_mito.max(1e-4);
                        let mm_pct = michaelis_menten_atp(self.world.params.atp_mm) * 100.0;
                        let q10_f = q10_thermal_factor(self.world.params.temperature_k);
                        ui.small(format!(
                            "D_eff: {:.4} um^2/s | Pe: {:.1} | ATP Sat: {:.0}% | Q10: {:.2}x",
                            d_mito, peclet, mm_pct, q10_f
                        ));
                        ui.small(format!(
                            "ATP Flux: +{:.2} / -{:.2} mM/s ({})",
                            self.world.atp_production_mm_s,
                            self.world.atp_consumption_mm_s,
                            if self.world.params.dynamic_atp_homeostasis { "Auto" } else { "Manual" }
                        ));
                        if self.world.morphology.motility_active {
                            let (mot_lbl, mot_v) = self.world.motility_summary();
                            ui.small(
                                RichText::new(format!("Motility: {mot_lbl} ({mot_v:.2} um/s)"))
                                    .color(Color32::from_rgb(110, 231, 183)),
                            );
                        }
                        match cell_type {
                            CellType::ApicomplexanTachyzoite => {
                                let glide = if self.world.cycle.furrow_inhibitor_active {
                                    0.0
                                } else {
                                    effective_motor_speed_um_s(
                                        APICOMPLEXAN_MYOA_GLIDE_UM_PER_S,
                                        self.world.params.atp_mm,
                                        self.world.params.temperature_k,
                                        self.world.params.cytosol_viscosity_cp,
                                        self.world.params.crowding_fraction,
                                    )
                                };
                                ui.small(format!(
                                    "TgMyoA Glide: {:.2} um/s | DNA: {:.1}C | Buds: {:.0}%",
                                    glide,
                                    self.world.morphology.dna_c_value,
                                    self.world.morphology.apicomplexan_bud_growth * 100.0
                                ));
                            }
                            CellType::CiliateParamecium => {
                                let cbf = if self.world.cycle.furrow_inhibitor_active {
                                    0.0
                                } else {
                                    PARAMECIUM_CILIA_BEAT_HZ
                                        * michaelis_menten_atp(self.world.params.atp_mm)
                                        * q10_thermal_factor(self.world.params.temperature_k)
                                };
                                let stroke = if self.world.params.turgor_pressure_mpa > 0.78 {
                                    "Avoiding Reversal"
                                } else {
                                    "Forward Spiral"
                                };
                                ui.small(format!("Cilia CBF: {:.1} Hz ({})", cbf, stroke));
                            }
                            CellType::MammalianNeuron => {
                                ui.small(format!(
                                    "Neurite Maturity: {:.0}% | Saltatory Drive: {:.2}",
                                    self.world.morphology.neuron_outgrowth * 100.0,
                                    if self.world.cycle.furrow_inhibitor_active {
                                        0.0
                                    } else {
                                        self.world.params.turgor_pressure_mpa
                                    }
                                ));
                            }
                            CellType::ProtistAmoebaProteus => {
                                ui.small(format!(
                                    "Lobopodia Ext: {:.0}% | Honeycomb Lamina: {:.0}%",
                                    self.world.morphology.amoeba_lobopod_extension * 100.0,
                                    self.world.morphology.amoeba_honeycomb_lamina * 100.0
                                ));
                            }
                            CellType::FungalBuddingYeast => {
                                ui.small(format!(
                                    "Bud Size: {:.0}% | Chitin Septum: {:.0}%",
                                    self.world.morphology.yeast_bud_growth * 100.0,
                                    self.world.morphology.yeast_primary_septum * 100.0
                                ));
                            }
                            CellType::PlantParenchyma => {
                                ui.small(format!(
                                    "Turgor: {:.2} MPa | Cell Plate: {:.0}%",
                                    self.world.params.turgor_pressure_mpa,
                                    self.world.morphology.cell_plate_radius_frac * 100.0
                                ));
                            }
                            CellType::AnimalSomatic => {
                                ui.small(format!(
                                    "DNA: {:.1}C | Furrow Pinch: {:.0}%",
                                    self.world.morphology.dna_c_value,
                                    self.world.morphology.furrow_pinch * 100.0
                                ));
                            }
                            CellType::AnimalMeiosis => {
                                ui.small(format!(
                                    "DNA: {:.1}C | MII Tetrad Split: {:.0}% | Crossovers: {:.0}%",
                                    self.world.morphology.dna_c_value,
                                    self.world.morphology.meiosis_tetrad_split * 100.0,
                                    self.world.morphology.meiosis_crossover_rate * 100.0
                                ));
                            }
                            CellType::ImmuneLeukocyte => {
                                let st = self.world.params.immune_subtype;
                                ui.small(format!(
                                    "Lineage: {} | {}",
                                    st.full_label(),
                                    st.cd_markers()
                                ));
                                ui.small(format!("TFs: {}", st.transcription_factors()));
                                if ui.button("Open Differentiation Tree").clicked() {
                                    self.show_immune_tree_modal = true;
                                }
                            }
                            CellType::Osteocyte => {
                                ui.small(format!(
                                    "Fluid Shear Strain: {:.0}% | Piezo1/Cx43 Active | Diploid 2C G0",
                                    self.world.params.turgor_pressure_mpa * 100.0
                                ));
                            }
                            CellType::SkeletalMyocyte => {
                                ui.small(format!(
                                    "Tetanic Ca2+ Drive: {:.0}% | 4x Sarcomeres | 3 Visible Myonuclei",
                                    self.world.params.turgor_pressure_mpa * 100.0
                                ));
                            }
                            CellType::IntestinalEnterocyte => {
                                ui.small(format!(
                                    "Luminal Nutrient Load: {:.0}% | 49 Microvilli | ZO-1 Sealed",
                                    self.world.params.turgor_pressure_mpa * 100.0
                                ));
                            }
                            CellType::AlveolarPneumocyte => {
                                ui.small(format!(
                                    "Ventilation Drive: {:.0}% | DPPC Surfactant | Capillary RBC O2/CO2",
                                    self.world.params.turgor_pressure_mpa * 100.0
                                ));
                            }
                            CellType::CnidarianCnidocyte => {
                                let dis = self.world.morphology.cnidocyte_discharge;
                                let bend = self.world.morphology.cnidocyte_trigger_bend;
                                let bar = 150.0 - 128.0 * dis;
                                let state_lbl = if dis > 0.85 {
                                    "FIRED (Venom Everted)"
                                } else if dis > 0.05 {
                                    "EVERTING!"
                                } else if bend > 0.15 {
                                    "TRIGGER BENDING"
                                } else {
                                    "ARMED"
                                };
                                ui.small(format!(
                                    "Status: {state_lbl} | Capsule: {bar:.0} bar | Eversion: {:.0}%",
                                    dis * 100.0
                                ));
                                ui.horizontal(|ui| {
                                    if ui.button("Fire Cnidocil Trigger!").clicked() {
                                        self.world.trigger_cnidocyte_discharge();
                                        self.status_banner =
                                            "Cnidocil triggered! Firing 150-bar nematocyst harpoon..."
                                                .to_string();
                                    }
                                    if ui.button("Re-arm Capsule").clicked() {
                                        self.world.reset_cnidocyte_capsule();
                                        self.status_banner =
                                            "Cnidocyte nematocyst re-armed (150 bar).".to_string();
                                    }
                                });
                            }
                            CellType::Erythrocyte => {
                                ui.small(format!(
                                    "Shear Deformability: {:.0}% | Hb Tetramers: 270M | Anucleate G0",
                                    self.world.params.turgor_pressure_mpa * 100.0
                                ));
                            }
                            CellType::Photoreceptor => {
                                ui.small(format!(
                                    "Dark Current Gate: {:.0}% | Photobleaching Load: {:.2}",
                                    (1.0 - self.world.morphology.cnidocyte_discharge).max(0.0) * 100.0,
                                    self.world.params.turgor_pressure_mpa
                                ));
                            }
                            CellType::Cardiomyocyte => {
                                ui.small(format!(
                                    "Systolic Contraction Gain: {:.2} MPa | Syncytial Cx43 Pace",
                                    self.world.params.turgor_pressure_mpa
                                ));
                            }
                            CellType::Spermatozoon => {
                                ui.small(format!(
                                    "9+2 Axoneme Vigour: {:.0}% | Acrosome Reacted: {}",
                                    self.world.params.turgor_pressure_mpa * 100.0,
                                    if self.world.morphology.cnidocyte_discharge > 0.25 { "Yes (ZP3)" } else { "Intact" }
                                ));
                            }
                            CellType::Hepatocyte => {
                                ui.small(format!(
                                    "CYP450 / Bile Canalicular Flux: {:.2} | Ploidy: {}",
                                    self.world.params.turgor_pressure_mpa,
                                    cell_type.ploidy_label()
                                ));
                            }
                            CellType::PancreaticBeta => {
                                ui.small(format!(
                                    "Glycemic K_ATP Stimulus: {:.2} | Granule Docking: {:.0}%",
                                    self.world.params.turgor_pressure_mpa,
                                    (self.world.morphology.cnidocyte_discharge * 100.0).min(100.0)
                                ));
                            }
                            CellType::InnerEarHairCell => {
                                ui.small(format!(
                                    "Stereocilia Tip-Link Deflection: {:.2} | MET Channels Open",
                                    self.world.params.turgor_pressure_mpa
                                ));
                            }
                            CellType::Adipocyte => {
                                let is_brown = self.world.params.turgor_pressure_mpa >= 0.50;
                                ui.small(format!(
                                    "Phenotype: {} | UCP1 Index: {:.2}",
                                    if is_brown { "Brown (Multilocular)" } else { "White (Unilocular TAG)" },
                                    self.world.params.turgor_pressure_mpa
                                ));
                            }
                            CellType::Platelet => {
                                ui.small(format!(
                                    "Activation / Aggregation: {:.0}% | Anucleate G0",
                                    (self.world.morphology.cnidocyte_discharge.max(self.world.params.turgor_pressure_mpa) * 100.0).min(100.0)
                                ));
                            }
                            CellType::Bacterium | CellType::Cyanobacterium | CellType::Archaeon => {
                                ui.small(format!(
                                    "PMF / Envelope Turgor: {:.2} MPa | No Nucleus (Prokaryote)",
                                    self.world.params.turgor_pressure_mpa
                                ));
                            }
                            CellType::PlantGuardCell => {
                                ui.small(format!(
                                    "Stomatal Aperture Turgor: {:.2} MPa (K+/Malate)",
                                    self.world.params.turgor_pressure_mpa
                                ));
                            }
                            CellType::MarineDiatom => {
                                ui.small(format!(
                                    "Silica Frustule Tension: {:.2} MPa | Raphe Gliding",
                                    self.world.params.turgor_pressure_mpa
                                ));
                            }
                            CellType::Dinoflagellate => {
                                ui.small(format!(
                                    "Thecal Shear / Scintillon Flash: {:.0}%",
                                    (self.world.morphology.cnidocyte_discharge * 100.0).min(100.0)
                                ));
                            }
                            CellType::Euglena => {
                                ui.small(format!(
                                    "Pellicle Metaboly Flex: {:.2} | Stigma Phototaxis",
                                    self.world.params.turgor_pressure_mpa
                                ));
                            }
                            CellType::HumanOocyte => {
                                ui.small(format!(
                                    "Zona Pellucida Integrity: {:.2} | Ca2+ Cortical Wave: {:.0}%",
                                    self.world.params.turgor_pressure_mpa,
                                    (self.world.morphology.cnidocyte_discharge * 100.0).min(100.0)
                                ));
                            }
                            CellType::ReptileOvum => {
                                ui.small(format!(
                                    "Blastodisc Polarity: {:.2} | Meroblastic Halo: {:.0}%",
                                    self.world.params.turgor_pressure_mpa,
                                    (self.world.morphology.cnidocyte_discharge * 100.0).min(100.0)
                                ));
                            }
                        }

                        ui.separator();
                        ui.strong("Checkpoints & Perturbations");
                        let has_sac_mitosis = !cell_type.is_post_mitotic_g0()
                            && !cell_type.is_prokaryote()
                            && !cell_type.is_anucleate();
                        if has_sac_mitosis {
                            ui.checkbox(
                                &mut self.world.cycle.enforce_sac_checkpoint,
                                "Enforce START/G1 & SAC Checkpoints",
                            );
                        }
                        if !cell_type.is_prokaryote() && !cell_type.is_anucleate() {
                            ui.checkbox(
                                &mut self.world.cycle.nocodazole_active,
                                "Nocodazole / Benomyl (Depolymerize MTs)",
                            );
                        }
                        let div_inhibit_lbl = match cell_type {
                            CellType::FungalBuddingYeast => {
                                "Nikkomycin Z (Inhibit Chitin Primary Septum)"
                            }
                            CellType::PlantParenchyma => "Caffeine / BFA (Inhibit Cell Plate)",
                            CellType::AnimalSomatic => "Blebbistatin (Inhibit Cleavage Furrow)",
                            CellType::AnimalMeiosis => {
                                "Blebbistatin (Inhibit Meiotic I/II Furrows & Motility)"
                            }
                            CellType::ProtistAmoebaProteus => {
                                "Blebbistatin (Inhibit Uroid & Binary Fission)"
                            }
                            CellType::MammalianNeuron => {
                                "Tetrodotoxin / TTX (Block Nav1.6 Action Potentials)"
                            }
                            CellType::CiliateParamecium => {
                                "NiCl2 / AED (Arrest Cilia & Fire Trichocysts)"
                            }
                            CellType::ApicomplexanTachyzoite => {
                                "Cytochalasin D (Paralyze MyoA Glideosome & Conoid)"
                            }
                            CellType::ImmuneLeukocyte => {
                                "Brefeldin A / Cytochalasin (Block Chemotaxis & Cytokine Secretion)"
                            }
                            CellType::Osteocyte => {
                                "Gd3+ / Piezo1 Block (Silence Fluid Shear Waves)"
                            }
                            CellType::SkeletalMyocyte => {
                                "Blebbistatin (Arrest Sarcomeric Cross-Bridges)"
                            }
                            CellType::IntestinalEnterocyte => {
                                "Cytochalasin D (Disrupt Brush-Border Terminal Web)"
                            }
                            CellType::AlveolarPneumocyte => {
                                "Latrunculin A (Inhibit Lamellar Surfactant Fusion)"
                            }
                            CellType::CnidarianCnidocyte => {
                                "Gd3+ / Mg2+ (Inhibit Cnidocil Trigger & Eversion)"
                            }
                            CellType::Erythrocyte => {
                                "Diamide / ATP-Depletion (Stiffen Spectrin Mesh)"
                            }
                            CellType::Photoreceptor => {
                                "GTPgammaS / BLEB (Lock Transducin Bleaching)"
                            }
                            CellType::Cardiomyocyte => {
                                "Blebbistatin + Nifedipine (Arrest Ca2+ Contraction)"
                            }
                            CellType::Spermatozoon => {
                                "Dynein-ATPase Block (Arrest 9+2 Flagellar Beat)"
                            }
                            CellType::Hepatocyte => {
                                "Cytochalasin D (Collapse Bile Canalicular Contraction)"
                            }
                            CellType::PancreaticBeta => {
                                "Diazoxide / K_ATP Open (Halt Insulin Exocytosis)"
                            }
                            CellType::InnerEarHairCell => {
                                "BAPTA (Sever Cadherin-23/PCDH15 Tip Links)"
                            }
                            CellType::Adipocyte => {
                                "GDP / Norepinephrine Block (Silence UCP1 Proton Leak)"
                            }
                            CellType::Platelet => {
                                "Cytochalasin + Integrin Block (Halt Clot Retraction)"
                            }
                            CellType::Bacterium => {
                                "CCCP / Vancomycin (Stop Proton-Motive Rotor & Peptidoglycan)"
                            }
                            CellType::Cyanobacterium => {
                                "DCMU Photosystem II Block (Halt O2 Evolution)"
                            }
                            CellType::Archaeon => {
                                "Protonophore (Collapse S-Layer H+ Archaellum Torque)"
                            }
                            CellType::PlantGuardCell => {
                                "ABA Abscisic Acid (Trigger K+ Efflux & Stomatal Closure)"
                            }
                            CellType::MarineDiatom => {
                                "Germanic Acid (Block Biosilica Frustule Deposition)"
                            }
                            CellType::Dinoflagellate => {
                                "Luciferin Inhibitor (Quench Scintillon Flash & Flagella)"
                            }
                            CellType::Euglena => {
                                "DCMU / Dark-Adapt (Arrest Stigma Phototactic Swimming)"
                            }
                            CellType::HumanOocyte => {
                                "BAPTA / EGTA (Chelate Ca2+ & Block Cortical Reaction)"
                            }
                            CellType::ReptileOvum => {
                                "Cytochalasin B (Arrest Blastodisc Meroblastic Cleavage)"
                            }
                        };
                        ui.checkbox(
                            &mut self.world.cycle.furrow_inhibitor_active,
                            div_inhibit_lbl,
                        );
                        if !cell_type.is_prokaryote() && !cell_type.is_anucleate() {
                            ui.checkbox(
                                &mut self.world.params.cccp_uncoupler_active,
                                "CCCP Protonophore (Uncouple Mito dPsi_m)",
                            );
                        }
                        ui.checkbox(
                            &mut self.world.params.dynamic_atp_homeostasis,
                            "Auto-ATP Homeostasis (OXPHOS + Glycolysis)",
                        );

                        self.paint_biophysics_oscilloscope(ui);

                        if self.db.is_some() {
                            ui.separator();
                            ui.strong("SQLite WAL Save Slots");
                            let mut trigger_save = false;
                            ui.horizontal(|ui| {
                                ui.text_edit_singleline(&mut self.slot_input);
                                if ui.button("Save").clicked()
                                    && !self.slot_input.trim().is_empty()
                                {
                                    trigger_save = true;
                                }
                            });
                            if trigger_save {
                                let name = self.slot_input.trim().to_string();
                                if let Some(db) = &self.db {
                                    match db.save_slot(&name, &self.world) {
                                        Ok(()) => {
                                            self.status_banner =
                                                format!("Saved slot '{name}' to SQLite WAL.");
                                        }
                                        Err(e) => {
                                            self.status_banner =
                                                format!("SQLite save failed: {e}");
                                        }
                                    }
                                }
                                self.refresh_slots();
                            }

                            let mut slot_to_load: Option<String> = None;
                            for slot in &self.saved_slots {
                                ui.horizontal(|ui| {
                                    ui.small(format!("{} [{}]", slot.slot_name, slot.stage_code));
                                    if ui.small_button("Load").clicked() {
                                        slot_to_load = Some(slot.slot_name.clone());
                                    }
                                });
                            }
                            if let Some(load_name) = slot_to_load {
                                if let Some(db) = &self.db {
                                    match db.load_slot(&load_name) {
                                        Ok(snap) => {
                                            snap.apply_to_world(&mut self.world);
                                            self.status_banner = format!(
                                                "Loaded slot '{load_name}' (t = {:.1} s).",
                                                self.world.sim_time_s
                                            );
                                        }
                                        Err(e) => {
                                            self.status_banner =
                                                format!("SQLite load failed: {e}");
                                        }
                                    }
                                }
                            }
                        }
                        if cfg!(target_os = "android") {
                            ui.add_space(48.0);
                        }
                    });
                });
        }

        // 6. Modals: Guided Lab Protocols, Study Quiz, & 39-Color Key
        if self.show_labs_modal {
            let mut open = self.show_labs_modal;
            let mut launch_idx: Option<usize> = None;
            egui::Window::new("Guided Undergraduate & Graduate Lab Protocols")
                .open(&mut open)
                .default_width(580.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .max_height(460.0)
                        .show(ui, |ui| {
                            for (i, lab) in ALL_LAB_PROTOCOLS.iter().enumerate() {
                                egui::Frame::NONE
                                    .fill(Color32::from_rgb(15, 23, 42))
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        Color32::from_rgb(51, 65, 85),
                                    ))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(8.0)
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.strong(lab.title);
                                            ui.small(
                                                RichText::new(format!("[{}]", lab.level))
                                                    .color(Color32::from_rgb(125, 211, 252)),
                                            );
                                            if ui.button("Launch Lab").clicked() {
                                                launch_idx = Some(i);
                                            }
                                        });
                                        ui.small(lab.objective);
                                        ui.small(
                                            RichText::new(format!(
                                                "Observation: {}",
                                                lab.observation_prompt
                                            ))
                                            .color(Color32::from_rgb(148, 163, 184)),
                                        );
                                    });
                                ui.add_space(4.0);
                            }
                        });
                });
            self.show_labs_modal = open;
            if let Some(idx) = launch_idx {
                self.apply_lab_protocol(idx);
                self.show_labs_modal = false;
            }
        }

        if self.show_quiz_modal {
            let mut open = self.show_quiz_modal;
            let indices = self.filtered_quiz_indices();
            if self.quiz_idx >= indices.len() {
                self.quiz_idx = 0;
            }
            let q: QuizQuestion = ALL_QUIZ_QUESTIONS[indices[self.quiz_idx]];
            let mut jump_to_scene = false;
            let mut prev_q = false;
            let mut next_q = false;
            let mut reset_q = false;

            egui::Window::new("Cellular Biology Self-Check Study Quiz")
                .open(&mut open)
                .default_width(560.0)
                .show(ctx, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(format!(
                            "Question {} of {} | Score: {} / {}",
                            self.quiz_idx + 1,
                            indices.len(),
                            self.quiz_correct_count,
                            self.quiz_answered_count
                        ));
                        ui.separator();
                        if ui
                            .checkbox(
                                &mut self.quiz_filter_current_lineage,
                                "Current Lineage Only",
                            )
                            .changed()
                        {
                            self.quiz_idx = 0;
                            self.quiz_selected_choice = None;
                        }
                        if ui.button("Jump to 3D Scene").clicked() {
                            jump_to_scene = true;
                        }
                    });
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "[{} — {}]",
                            q.cell_type.short_label(),
                            q.stage.short_code()
                        ))
                        .small()
                        .color(Color32::from_rgb(56, 189, 248)),
                    );
                    ui.strong(q.prompt);
                    ui.add_space(6.0);

                    for (c_idx, choice_text) in q.choices.iter().enumerate() {
                        let answered = self.quiz_selected_choice.is_some();
                        let fill = if let Some(picked) = self.quiz_selected_choice {
                            if c_idx == q.correct_index {
                                Color32::from_rgb(22, 101, 52)
                            } else if c_idx == picked {
                                Color32::from_rgb(127, 29, 29)
                            } else {
                                Color32::from_rgb(30, 41, 59)
                            }
                        } else {
                            Color32::from_rgb(30, 41, 59)
                        };
                        let btn = egui::Button::new(
                            RichText::new(format!("{}. {}", (b'A' + c_idx as u8) as char, choice_text))
                                .color(Color32::from_rgb(241, 245, 249)),
                        )
                        .fill(fill)
                        .corner_radius(CornerRadius::same(6));
                        if ui.add(btn).clicked() && !answered {
                            self.quiz_selected_choice = Some(c_idx);
                            self.quiz_answered_count += 1;
                            if c_idx == q.correct_index {
                                self.quiz_correct_count += 1;
                            }
                        }
                    }

                    if let Some(picked) = self.quiz_selected_choice {
                        ui.add_space(6.0);
                        let is_ok = picked == q.correct_index;
                        ui.colored_label(
                            if is_ok {
                                Color32::from_rgb(74, 222, 128)
                            } else {
                                Color32::from_rgb(251, 113, 133)
                            },
                            if is_ok { "Correct!" } else { "Not quite — review below:" },
                        );
                        ui.label(q.explanation);
                    }

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("Prev Question").clicked() {
                            prev_q = true;
                        }
                        if ui.button("Next Question").clicked() {
                            next_q = true;
                        }
                        if ui.button("Reset Score").clicked() {
                            reset_q = true;
                        }
                    });
                });

            self.show_quiz_modal = open;
            if jump_to_scene {
                self.world.set_cell_type(q.cell_type);
                if q.cell_type == CellType::ImmuneLeukocyte {
                    let target_sub = match q.id {
                        "q25_neutrophil_plasma_ultrastructure" => Some(ImmuneCellSubtype::Neutrophil),
                        "q26_mast_cell_ige_degranulation" => Some(ImmuneCellSubtype::MastCell),
                        "q27_ctl_immunological_synapse" => Some(ImmuneCellSubtype::CytotoxicTCell),
                        "q24_hematopoietic_bifurcation_hsc" => {
                            Some(ImmuneCellSubtype::HscStemProgenitor)
                        }
                        _ => None,
                    };
                    if let Some(sub) = target_sub {
                        self.world.set_immune_subtype(sub);
                        self.world.params.turgor_pressure_mpa = 0.85;
                    }
                }
                self.world.set_cell_cycle_stage(q.stage);
                let mut goal = self.camera.clone();
                goal.apply_preset(if q.id == "q28_golgi_ribbon_polarity" {
                    "golgi"
                } else {
                    "overview"
                });
                self.camera_goal = Some(goal);
            }
            if prev_q {
                let n = indices.len().max(1);
                self.quiz_idx = (self.quiz_idx + n - 1) % n;
                self.quiz_selected_choice = None;
            }
            if next_q {
                self.quiz_idx = (self.quiz_idx + 1) % indices.len().max(1);
                self.quiz_selected_choice = None;
            }
            if reset_q {
                self.quiz_idx = 0;
                self.quiz_selected_choice = None;
                self.quiz_correct_count = 0;
                self.quiz_answered_count = 0;
            }
        }

        if self.show_compare_modal {
            let mut open = self.show_compare_modal;
            let mut switch_to: Option<CellType> = None;
            let max_w = (ctx.screen_rect().width() - 36.0).clamp(520.0, 960.0);
            egui::Window::new("32-Lineage Comparative Cell Biology Reference")
                .open(&mut open)
                .default_width(max_w)
                .max_width(max_w)
                .show(ctx, |ui| {
                    ui.small("Compare genomic ploidy, mitosis/meiosis topology, cell envelope mechanics, physical size, dominant motors, and pharmacological probes across all 32 cellular & microbial lineages:");
                    ui.separator();
                    egui::ScrollArea::both()
                        .max_height(400.0)
                        .show(ui, |ui| {
                            egui::Grid::new("lineage_comparison_grid")
                                .striped(true)
                                .spacing([12.0, 6.0])
                                .show(ui, |ui| {
                                    for h in [
                                        "Action",
                                        "Lineage",
                                        "Ploidy",
                                        "Mitosis / Division",
                                        "Envelope & Wall",
                                        "Size & Vol",
                                        "Primary Transport",
                                        "Key Diagnostic Probe",
                                    ] {
                                        ui.strong(h);
                                    }
                                    ui.end_row();

                                    for row in ALL_LINEAGE_COMPARISONS {
                                        let active = row.cell_type == cell_type;
                                        if ui
                                            .selectable_label(
                                                active,
                                                if active { "Active" } else { "Load" },
                                            )
                                            .clicked()
                                        {
                                            switch_to = Some(row.cell_type);
                                        }
                                        ui.strong(row.cell_type.short_label());
                                        ui.small(row.ploidy);
                                        ui.small(row.mitosis_mode);
                                        ui.small(row.envelope_wall);
                                        ui.small(row.volume_size);
                                        ui.small(row.primary_motors);
                                        ui.small(row.drug_probe);
                                        ui.end_row();
                                    }
                                });
                        });
                });
            self.show_compare_modal = open;
            if let Some(next_ct) = switch_to {
                self.select_cell_type(next_ct);
                self.show_compare_modal = false;
            }
        }

        if self.show_shortcuts_modal {
            let mut open = self.show_shortcuts_modal;
            let mut close_for_action = false;
            egui::Window::new("Keyboard & Touch Controls")
                .open(&mut open)
                .default_width(430.0_f32)
                .resizable(false)
                .show(ctx, |ui| {
                    egui::Grid::new("shortcuts_help_grid")
                        .striped(true)
                        .spacing([14.0_f32, 6.0_f32])
                        .show(ui, |ui| {
                            for (key, desc) in [
                                ("1 - 9, 0 / PgUp PgDn", "Switch across all 32 lineages & tissue cells"),
                                ("X", "Toggle 3D Turntable Cell Codex (32 Specimen Atlas)"),
                                ("T", "Fire Lineage Trigger (Cnidocyte, Egg, Platelet, Beta, Sperm, Dino, Fat) / Immune Tree"),
                                ("M / G", "Jump to Movement / G0 Quiescence phase"),
                                ("[ / ]", "Step backward / forward across all 13 stages (Env, G0..2 Cells)"),
                                ("C / V / L", "Cycle Cutaway / Microscopy Stain / 3D Labels"),
                                ("Space", "Pause or resume physics simulation"),
                                ("Arrows / + -", "Orbit 3D camera & zoom"),
                                ("F / R / Double-Click", "Lineage Ultrastructure Focus / Overview / Zoom Organelle"),
                                ("H / F1 / Esc", "Toggle this help dialog / close radial & modals"),
                                ("Drag / Pinch", "Touch or mouse orbit and zoom"),
                            ] {
                                ui.strong(key);
                                ui.label(desc);
                                ui.end_row();
                            }
                        });
                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("Start Guided Tour").clicked() {
                            self.guided_tour.start(&self.world, &self.camera);
                            close_for_action = true;
                        }
                        if ui.button("Open Cell Codex").clicked() {
                            self.open_codex();
                            close_for_action = true;
                        }
                    });
                });
            self.show_shortcuts_modal = open && !close_for_action;
        }

        if self.embryo.open {
            match draw_embryo_overlay(ctx, &mut self.embryo) {
                EmbryoAction::None => {}
                EmbryoAction::Close => self.close_embryo(),
                EmbryoAction::InspectEgg(egg_ct) => {
                    self.close_embryo();
                    self.select_cell_type(egg_ct);
                }
            }
        }

        if self.codex.open {
            match draw_codex_overlay(ctx, &self.world, &mut self.codex) {
                CodexAction::None => {}
                CodexAction::SelectCell(next_ct) => {
                    self.select_cell_type(next_ct);
                    self.status_banner = format!("Cell Codex: {}", next_ct.label());
                }
                CodexAction::SelectImmuneSubtype(sub) => {
                    if self.world.params.cell_type != CellType::ImmuneLeukocyte {
                        self.world.set_cell_type(CellType::ImmuneLeukocyte);
                    }
                    self.world.set_immune_subtype(sub);
                    self.selected_info = None;
                }
                CodexAction::SetMicroscopy(mode) => {
                    self.world.visibility.microscopy_mode = mode;
                    self.status_banner = format!("Microscopy Mode: {}", mode.label());
                }
                CodexAction::SetCutaway(cut) => {
                    self.world.visibility.cutaway_mode = cut;
                }
                CodexAction::TriggerCnidocyte => {
                    self.world.trigger_cnidocyte_discharge();
                    self.status_banner =
                        "Cnidocil triggered! Firing 150-bar nematocyst harpoon...".to_string();
                }
                CodexAction::ResetCnidocyte => {
                    self.world.reset_cnidocyte_capsule();
                    self.status_banner = "Cnidocyte nematocyst re-armed (150 bar).".to_string();
                }
                CodexAction::OpenInWorkbench | CodexAction::Close => {
                    self.close_codex();
                }
            }
        }

        let mut tour_from_about = false;
        show_about_modal(
            ctx,
            &mut self.show_about_modal,
            &mut self.show_privacy_modal,
            &mut tour_from_about,
        );
        if tour_from_about {
            self.close_codex();
            self.guided_tour.start(&self.world, &self.camera);
        }
        show_privacy_modal(ctx, &mut self.show_privacy_modal);

        if self.guided_tour.active {
            self.guided_tour.evaluate(
                &self.world,
                &self.camera,
                self.selected_info.is_some(),
                self.codex.open,
                self.show_labs_modal,
            );
            match draw_guided_tour_card(ctx, &self.guided_tour) {
                TourAction::None => {}
                TourAction::Back => self.guided_tour.back(&self.world, &self.camera),
                TourAction::Next => self.guided_tour.advance(&self.world, &self.camera),
                TourAction::Skip => self.guided_tour.skip(),
                TourAction::Demo(step_idx) => match step_idx {
                    1 => {
                        let mut goal = self.camera.clone();
                        goal.yaw_rad += 0.9;
                        goal.pitch_rad = 0.42;
                        goal.distance_um = (goal.distance_um * 0.82).clamp(16.0, 32.0);
                        self.camera_goal = Some(goal);
                    }
                    2 => {
                        if let Some(body) = self
                            .scene_frame
                            .pickables
                            .iter()
                            .find(|p| p.kind == OrganelleKind::NucleusEnvelope)
                            .or_else(|| self.scene_frame.pickables.first())
                            .cloned()
                        {
                            let mut goal = self.camera.clone();
                            goal.focus_on(body.center, (body.radius_um * 4.5).clamp(10.0, 18.0));
                            self.camera_goal = Some(goal);
                            self.selected_info = Some(PickedOrganelleInfo {
                                kind: body.kind,
                                position_um: body.center,
                                speed_um_s: body.speed_um_s,
                                radius_um: body.radius_um,
                                extra_note: body.extra_note,
                            });
                            self.show_right_panel = true;
                        }
                    }
                    3 => {
                        self.world.visibility.microscopy_mode =
                            if self.world.visibility.microscopy_mode
                                == MicroscopyMode::ConfocalFluorescence
                            {
                                MicroscopyMode::CryoEm
                            } else {
                                MicroscopyMode::ConfocalFluorescence
                            };
                        self.status_banner = format!(
                            "Microscopy Mode: {}",
                            self.world.visibility.microscopy_mode.label()
                        );
                    }
                    4 => {
                        self.open_codex();
                    }
                    5 => {
                        self.close_codex();
                        self.select_cell_type(CellType::CnidarianCnidocyte);
                        self.world.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
                        self.world.trigger_cnidocyte_discharge();
                        let mut goal = self.camera.clone();
                        goal.apply_preset("overview");
                        goal.distance_um = 44.0;
                        goal.target_um.y = 5.0;
                        self.camera_goal = Some(goal);
                        self.status_banner =
                            "Cnidocil triggered! Firing 150-bar nematocyst harpoon...".to_string();
                    }
                    6 => {
                        self.close_codex();
                        self.show_labs_modal = true;
                    }
                    _ => {}
                },
            }
        }

        self.paint_immune_tree_modal(ctx);

        if self.show_color_rationale_modal {
            let mut open = self.show_color_rationale_modal;
            egui::Window::new("39-Organelle Semantic Color Key & BioNumbers")
                .open(&mut open)
                .default_width(540.0)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.checkbox(
                            &mut self.color_key_lineage_only,
                            format!("Active Lineage Only ({})", cell_type.short_label()),
                        );
                    });
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .max_height(420.0)
                        .show(ui, |ui| {
                            for kind in OrganelleKind::ALL {
                                if self.color_key_lineage_only && !kind.present_in(cell_type) {
                                    continue;
                                }
                                let [r, g, b, _] = kind.rgba_u8();
                                ui.horizontal_wrapped(|ui| {
                                    let (rect, _) = ui
                                        .allocate_exact_size(Vec2::new(12.0, 12.0), Sense::hover());
                                    ui.painter().rect_filled(
                                        rect,
                                        CornerRadius::same(3),
                                        Color32::from_rgb(r, g, b),
                                    );
                                    ui.strong(format!(
                                        "{} ({})",
                                        kind.label_for(cell_type),
                                        kind.hex_rgb()
                                    ));
                                    ui.label(kind.color_rationale());
                                });
                            }
                        });
                });
            self.show_color_rationale_modal = open;
        }

        // 7. Central 3D Viewport (Hardware wgpu + Scientific Overlays + Multi-Touch)
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::from_rgb(8, 13, 24)))
            .show(ctx, |ui| {
                let (rect, response) =
                    ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());

                let multi_touch = ui.input(|i| i.multi_touch());
                if let Some(mt) = multi_touch {
                    self.camera_goal = None;
                    let z = mt.zoom_delta.clamp(0.5, 2.0);
                    if (z - 1.0).abs() > 1e-3 {
                        self.camera.distance_um = (self.camera.distance_um / z).clamp(7.0, 62.0);
                    }
                    self.camera.target_um.x -= mt.translation_delta.x * 0.02;
                    self.camera.target_um.y += mt.translation_delta.y * 0.02;
                } else {
                    if response.dragged_by(egui::PointerButton::Primary) {
                        self.camera_goal = None;
                        let delta = response.drag_delta();
                        self.camera.yaw_rad -= delta.x * 0.0052;
                        self.camera.pitch_rad =
                            (self.camera.pitch_rad + delta.y * 0.0052).clamp(-1.42, 1.42);
                    }
                    if response.dragged_by(egui::PointerButton::Secondary) {
                        self.camera_goal = None;
                        let delta = response.drag_delta();
                        self.camera.target_um.x -= delta.x * 0.02;
                        self.camera.target_um.y += delta.y * 0.02;
                    }
                }
                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        self.camera_goal = None;
                        self.camera.distance_um =
                            (self.camera.distance_um - scroll * 0.025).clamp(7.0, 62.0);
                    }
                }

                let t_draw = Instant::now();
                if self.embryo.open {
                    assemble_embryo_scene_3d(&self.embryo, &mut self.scene_frame);
                } else {
                    assemble_scene_3d(
                        &self.world,
                        self.selected_info.as_ref().map(|s| s.kind),
                        &mut self.scene_frame,
                    );
                    self.membrane_cache.update_if_needed(&self.world);
                    if self.world.visibility.show_fluid_streamlines {
                        self.streamline_cache.update_if_needed(&self.world);
                    }
                }

                let (sway_target, sway_yaw, sway_pitch) = if self.embryo.open {
                    (Vec3::ZERO, 0.0, 0.0)
                } else {
                    self.world.movement_camera_sway()
                };
                let mut render_cam = self.camera.clone();
                render_cam.target_um += sway_target;
                render_cam.yaw_rad += sway_yaw;
                render_cam.pitch_rad = (render_cam.pitch_rad + sway_pitch).clamp(-1.42, 1.42);

                if response.double_clicked() {
                    if let Some(pos) = response.interact_pointer_pos() {
                        if let Some(picked) = pick_organelle_at_screen_pos(
                            pos,
                            rect,
                            &self.scene_frame,
                            &render_cam,
                        ) {
                            let mut goal = self.camera.clone();
                            goal.focus_on(
                                picked.position_um,
                                (picked.radius_um * 5.2).clamp(8.5, 16.5),
                            );
                            self.camera_goal = Some(goal);
                            self.selected_info = Some(picked);
                            self.show_right_panel = true;
                            self.lab_inspected_organelle = true;
                        } else {
                            let mut goal = self.camera.clone();
                            goal.apply_preset("overview");
                            self.camera_goal = Some(goal);
                        }
                    }
                } else if response.clicked() {
                    if let Some(pos) = response.interact_pointer_pos() {
                        self.selected_info = pick_organelle_at_screen_pos(
                            pos,
                            rect,
                            &self.scene_frame,
                            &render_cam,
                        );
                        if self.selected_info.is_some() {
                            self.show_right_panel = true;
                            self.lab_inspected_organelle = true;
                        }
                    }
                }

                let painter = ui.painter_at(rect);
                if self.gpu_enabled {
                    let cutaway_id = if self.embryo.open {
                        2.0
                    } else {
                        match self.world.visibility.cutaway_mode {
                            CutawayMode::EquatorialWedge => 0.0,
                            CutawayMode::CoronalHalf => 1.0,
                            CutawayMode::IntactCell => 2.0,
                            CutawayMode::InteractiveZSlice => 3.0,
                        }
                    };
                    let instances = self.copy_scene_instances_to_pool();
                    let cb = egui_wgpu::Callback::new_paint_callback(
                        rect,
                        CytoGpuCallback {
                            camera: render_cam.clone(),
                            viewport_points: [rect.width(), rect.height()],
                            render_scale: self.world.perf_profile.render_scale(),
                            cutaway_mode_id: cutaway_id,
                            sim_time_s: self.world.sim_time_s as f32,
                            microscopy_mode_id: if self.embryo.open {
                                0.0
                            } else {
                                self.world.visibility.microscopy_mode.shader_id()
                            },
                            slice_z_um: self.world.visibility.slice_z_um,
                            instances,
                            opaque_surface_vertices: if self.embryo.open {
                                Arc::clone(&self.empty_surface_verts)
                            } else {
                                Arc::clone(&self.membrane_cache.opaque_vertices)
                            },
                            opaque_surface_indices: if self.embryo.open {
                                Arc::clone(&self.empty_surface_indices)
                            } else {
                                Arc::clone(&self.membrane_cache.opaque_indices)
                            },
                            membrane_vertices: if self.embryo.open {
                                Arc::clone(&self.empty_surface_verts)
                            } else {
                                Arc::clone(&self.membrane_cache.vertices)
                            },
                            membrane_indices: if self.embryo.open {
                                Arc::clone(&self.empty_surface_indices)
                            } else {
                                Arc::clone(&self.membrane_cache.indices)
                            },
                            membrane_version: if self.embryo.open {
                                0
                            } else {
                                self.membrane_cache.version
                            },
                        },
                    );
                    painter.add(egui::Shape::Callback(cb));
                    paint_scientific_2d_overlay(
                        &painter,
                        rect,
                        &self.world,
                        &render_cam,
                        &self.scene_frame,
                        if self.embryo.open {
                            None
                        } else {
                            Some(self.streamline_cache.active_lines())
                        },
                        self.selected_info.as_ref().map(|s| s.kind),
                        self.label_mode,
                        self.fps,
                        self.last_render_ms,
                        true,
                    );
                } else {
                    paint_cell_3d_viewport(
                        &painter,
                        rect,
                        &self.world,
                        &render_cam,
                        self.selected_info.as_ref().map(|s| s.kind),
                    );
                }
                let draw_ms = t_draw.elapsed().as_secs_f32() * 1000.0;
                self.last_render_ms = self.last_render_ms * 0.85 + draw_ms * 0.15;

                // Floating on-screen quick controls for Interactive Triggered Lineages & Immune Precursor Differentiation
                if !self.show_cell_radial && !self.show_tools_radial && !self.codex.open && !self.embryo.open {
                    if let Some(trig_lbl) = cell_type.has_interactive_trigger() {
                        let is_cnidocyte = cell_type == CellType::CnidarianCnidocyte;
                        let fired = is_cnidocyte
                            && (self.world.cnidocyte_triggered
                                || self.world.morphology.cnidocyte_discharge > 0.25);
                        let pulse_active = !is_cnidocyte
                            && self.world.morphology.cnidocyte_discharge > 0.20;
                        let anchor = rect.right_bottom() - Vec2::new(18.0, 22.0);
                        egui::Area::new(egui::Id::new("lineage_trigger_floating"))
                            .anchor(egui::Align2::RIGHT_BOTTOM, Vec2::new(anchor.x - ctx.screen_rect().right(), anchor.y - ctx.screen_rect().bottom()))
                            .order(egui::Order::Middle)
                            .fade_in(false)
                            .show(ctx, |ui| {
                                ui.vertical(|ui| {
                                    if matches!(cell_type, CellType::HumanOocyte | CellType::ReptileOvum) {
                                        let emb_btn = egui::Button::new(
                                            RichText::new("Open Embryo Cleavage ->")
                                                .size(13.5)
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(Color32::from_rgb(18, 128, 98))
                                        .stroke(Stroke::new(1.5_f32, Color32::WHITE))
                                        .min_size(Vec2::new(220.0, 36.0))
                                        .corner_radius(CornerRadius::same(10));
                                        if ui.add(emb_btn).clicked() {
                                            let strat = if cell_type == CellType::ReptileOvum {
                                                CleavageStrategy::DiscoidalMeroblastic
                                            } else {
                                                CleavageStrategy::RotationalHoloblastic
                                            };
                                            self.open_embryo(Some(strat));
                                        }
                                    }
                                    let dynamic_lbl = if cell_type == CellType::Adipocyte {
                                        if self.world.params.turgor_pressure_mpa < 0.50 {
                                            "Switch to Brown Fat (UCP1)"
                                        } else {
                                            "Switch to White Fat (Unilocular)"
                                        }
                                    } else {
                                        trig_lbl
                                    };
                                    let btn_txt = if fired {
                                        "RE-ARM NEMATOCYST (150 bar)"
                                    } else if pulse_active {
                                        match cell_type {
                                            CellType::HumanOocyte => "Fertilized! Pulse Ca2+ Again",
                                            CellType::ReptileOvum => "Blastodisc Active — Pulse",
                                            CellType::Platelet => "Clotting Active — Reset / Re-Pulse",
                                            CellType::PancreaticBeta => "Secreting Insulin — Pulse Again",
                                            CellType::Spermatozoon => "Acrosome Reacted — Pulse",
                                            CellType::Dinoflagellate => "Scintillons Lit — Flash Again",
                                            _ => dynamic_lbl,
                                        }
                                    } else {
                                        dynamic_lbl
                                    };
                                    let btn_col = if fired {
                                        Color32::from_rgb(38, 128, 146)
                                    } else if pulse_active {
                                        Color32::from_rgb(24, 134, 118)
                                    } else {
                                        Color32::from_rgb(214, 48, 92)
                                    };
                                    let fire_btn = egui::Button::new(
                                        RichText::new(btn_txt)
                                            .size(15.0)
                                            .strong()
                                            .color(Color32::WHITE),
                                    )
                                    .fill(btn_col)
                                    .stroke(Stroke::new(1.8_f32, Color32::WHITE))
                                    .min_size(Vec2::new(220.0, 46.0))
                                    .corner_radius(CornerRadius::same(14));
                                    if ui.add(fire_btn).clicked() {
                                        if fired {
                                            self.world.reset_cnidocyte_capsule();
                                            self.status_banner =
                                                "Cnidocyte nematocyst re-armed (150 bar).".to_string();
                                        } else {
                                            self.world.trigger_lineage_action();
                                            self.status_banner = if is_cnidocyte {
                                                "Cnidocil triggered! Firing 150-bar nematocyst harpoon..."
                                                    .to_string()
                                            } else {
                                                format!("Triggered: {dynamic_lbl}")
                                            };
                                        }
                                    }
                                });
                            });
                    } else if cell_type == CellType::ImmuneLeukocyte {
                        let sub = self.world.params.immune_subtype;
                        let children = sub.children();
                        let bottom_center = Pos2::new(rect.center().x, rect.bottom() - 18.0);
                        egui::Area::new(egui::Id::new("immune_diff_floating"))
                            .anchor(
                                egui::Align2::CENTER_BOTTOM,
                                Vec2::new(
                                    bottom_center.x - ctx.screen_rect().center().x,
                                    bottom_center.y - ctx.screen_rect().bottom(),
                                ),
                            )
                            .order(egui::Order::Middle)
                            .show(ctx, |ui| {
                                egui::Frame::popup(ui.style())
                                    .fill(Color32::from_rgba_unmultiplied(15, 22, 38, 228))
                                    .stroke(Stroke::new(1.2_f32, Color32::from_rgb(84, 198, 238)))
                                    .corner_radius(CornerRadius::same(12))
                                    .inner_margin(egui::Margin::symmetric(12, 8))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            if let Some(parent_sub) = sub.parent() {
                                                if ui
                                                    .button(format!("<- {}", parent_sub.short_label()))
                                                    .clicked()
                                                {
                                                    self.world.set_immune_subtype(parent_sub);
                                                    self.camera.apply_lineage_preset(CellType::ImmuneLeukocyte, parent_sub);
                                                    self.camera_goal = None;
                                                    self.selected_info = None;
                                                    self.status_banner = format!(
                                                        "Immune Lineage: {}",
                                                        parent_sub.short_label()
                                                    );
                                                }
                                            }
                                            if !children.is_empty() {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "Next Differentiation ({}):",
                                                        sub.short_label()
                                                    ))
                                                    .strong()
                                                    .color(Color32::from_rgb(165, 226, 255)),
                                                );
                                                for &child in children {
                                                    let [r, g, b] = child.accent_rgb();
                                                    let next_btn = egui::Button::new(
                                                        RichText::new(format!(
                                                            "-> {} ({})",
                                                            child.short_label(),
                                                            child.branch_cue()
                                                        ))
                                                        .strong()
                                                        .color(Color32::WHITE),
                                                    )
                                                    .fill(Color32::from_rgb(
                                                        (r as u16 / 2 + 24) as u8,
                                                        (g as u16 / 2 + 28) as u8,
                                                        (b as u16 / 2 + 36) as u8,
                                                    ))
                                                    .corner_radius(CornerRadius::same(8));
                                                    if ui.add(next_btn).clicked() {
                                                        self.world.set_immune_subtype(child);
                                                        self.camera.apply_lineage_preset(CellType::ImmuneLeukocyte, child);
                                                        self.camera_goal = None;
                                                        self.selected_info = None;
                                                        self.status_banner = format!(
                                                            "Differentiated: {} -> {} ({})",
                                                            sub.short_label(),
                                                            child.short_label(),
                                                            child.branch_cue()
                                                        );
                                                    }
                                                }
                                            } else {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "Terminal Effector: {}",
                                                        sub.short_label()
                                                    ))
                                                    .strong()
                                                    .color(Color32::from_rgb(165, 226, 255)),
                                                );
                                                if ui.button("Open Immune Tree").clicked() {
                                                    self.show_immune_tree_modal = true;
                                                }
                                            }
                                        });
                                    });
                            });
                    }
                }
            });

        // 8. Stain & Cutaway Quick Control Window (opened from Tools Radial)
        if self.show_stain_cut_modal {
            let mut open = self.show_stain_cut_modal;
            egui::Window::new("Stain, Cutaway & Overlay Controls")
                .open(&mut open)
                .default_width(340.0)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.strong("Cross-Section Cutaway (Shortcut: C)");
                    ui.horizontal_wrapped(|ui| {
                        for (mode, lbl) in [
                            (CutawayMode::EquatorialWedge, "Equatorial Wedge"),
                            (CutawayMode::CoronalHalf, "Coronal Half"),
                            (CutawayMode::IntactCell, "Intact Cell"),
                            (CutawayMode::InteractiveZSlice, "Z-Slice"),
                        ] {
                            if ui
                                .selectable_label(self.world.visibility.cutaway_mode == mode, lbl)
                                .clicked()
                            {
                                self.world.visibility.cutaway_mode = mode;
                            }
                        }
                    });
                    if self.world.visibility.cutaway_mode == CutawayMode::InteractiveZSlice {
                        ui.add(
                            egui::Slider::new(&mut self.world.visibility.slice_z_um, -10.0..=10.0)
                                .text("Slice Z (um)"),
                        );
                    }
                    ui.separator();
                    ui.strong("Microscopy Stain (Shortcut: V)");
                    ui.horizontal_wrapped(|ui| {
                        for mm in MicroscopyMode::ALL {
                            if ui
                                .selectable_label(
                                    self.world.visibility.microscopy_mode == mm,
                                    mm.label(),
                                )
                                .clicked()
                            {
                                self.world.visibility.microscopy_mode = mm;
                            }
                        }
                    });
                    ui.separator();
                    ui.strong("Labels & Flow Vectors");
                    ui.horizontal_wrapped(|ui| {
                        for lm in LabelMode::ALL {
                            if ui.selectable_label(self.label_mode == lm, lm.label()).clicked() {
                                self.label_mode = lm;
                            }
                        }
                    });
                    ui.checkbox(
                        &mut self.world.visibility.show_fluid_streamlines,
                        "Cytoplasmic Fluid Streamlines",
                    );
                    ui.checkbox(
                        &mut self.world.visibility.show_velocity_vectors,
                        "Hydrodynamic Velocity Arrows",
                    );
                });
            self.show_stain_cut_modal = open;
        }

        // 9. Categorized 30-Lineage Cell Atlas Radial & Secondary Tools Radial Overlays
        if self.show_cell_radial {
            match draw_cell_atlas_radial(
                ctx,
                self.world.params.cell_type,
                self.world.params.immune_subtype,
                &mut self.radial_view,
            ) {
                CellRadialAction::None => {}
                CellRadialAction::Close => {
                    self.show_cell_radial = false;
                }
                CellRadialAction::SelectCell(next_ct) => {
                    self.select_cell_type(next_ct);
                }
                CellRadialAction::OpenImmuneTree => {
                    self.select_cell_type(CellType::ImmuneLeukocyte);
                }
            }
        } else if self.show_tools_radial {
            match draw_tools_radial(
                ctx,
                self.codex.open,
                self.guided_tour.active,
                self.show_labs_modal,
                self.show_quiz_modal,
                self.show_compare_modal,
                self.show_stain_cut_modal,
                self.show_left_panel || self.show_right_panel,
                self.show_about_modal,
            ) {
                ToolsRadialAction::None => {}
                ToolsRadialAction::Close => {
                    self.show_tools_radial = false;
                }
                ToolsRadialAction::OpenCodex => {
                    self.show_tools_radial = false;
                    if self.codex.open {
                        self.close_codex();
                    } else {
                        self.open_codex();
                    }
                }
                ToolsRadialAction::OpenTour => {
                    self.show_tools_radial = false;
                    if self.guided_tour.active {
                        self.guided_tour.skip();
                    } else {
                        self.guided_tour.start(&self.world, &self.camera);
                    }
                }
                ToolsRadialAction::OpenLabs => {
                    self.show_tools_radial = false;
                    self.show_labs_modal = !self.show_labs_modal;
                }
                ToolsRadialAction::OpenQuiz => {
                    self.show_tools_radial = false;
                    self.show_quiz_modal = !self.show_quiz_modal;
                }
                ToolsRadialAction::OpenCompare => {
                    self.show_tools_radial = false;
                    self.show_compare_modal = !self.show_compare_modal;
                }
                ToolsRadialAction::ToggleStainCut => {
                    self.show_tools_radial = false;
                    self.show_stain_cut_modal = !self.show_stain_cut_modal;
                }
                ToolsRadialAction::ToggleInspector => {
                    self.show_tools_radial = false;
                    let any = self.show_left_panel || self.show_right_panel;
                    self.show_left_panel = !any;
                    self.show_right_panel = !any;
                }
                ToolsRadialAction::OpenAbout => {
                    self.show_tools_radial = false;
                    self.show_about_modal = !self.show_about_modal;
                }
            }
        }
    }
}

impl CytoHearthApp {
    /// Interactive bifurcating hematopoietic & immune differentiation tree modal.
    fn paint_immune_tree_modal(&mut self, ctx: &egui::Context) {
        if !self.show_immune_tree_modal {
            return;
        }
        let mut open = self.show_immune_tree_modal;
        let selected = self.world.params.immune_subtype;
        let ancestry = selected.ancestry_path();
        let mut picked: Option<ImmuneCellSubtype> = None;
        let mut action_watch_movement = false;
        let mut action_watch_mitosis = false;
        let mut action_enter_g0 = false;
        let mut close_clicked = false;

        let max_w = (ctx.screen_rect().width() - 32.0).clamp(560.0, 960.0);
        egui::Window::new("Hematopoietic & Immune Differentiation Tree (HSC -> 15 Lineages)")
            .open(&mut open)
            .default_width(max_w)
            .max_width(max_w)
            .resizable(false)
            .show(ctx, |ui| {
                ui.small(
                    "Select any progenitor or effector node to morph the 3D cell, surface receptors, nuclear lobulation, granules, and chemotaxis. Highlighted cyan branches trace the active cell's lineage from HSC.",
                );
                ui.separator();

                let avail_w = ui.available_width().max(520.0);
                let canvas_h = 330.0_f32;
                let (canvas_rect, _) =
                    ui.allocate_exact_size(Vec2::new(avail_w, canvas_h), Sense::hover());
                let painter = ui.painter_at(canvas_rect);

                painter.rect_filled(
                    canvas_rect,
                    CornerRadius::same(8),
                    Color32::from_rgb(10, 16, 28),
                );
                painter.rect_stroke(
                    canvas_rect,
                    CornerRadius::same(8),
                    egui::Stroke::new(1.0_f32, Color32::from_rgb(44, 62, 88)),
                    egui::StrokeKind::Inside,
                );

                let tier_y_norm = [0.13_f32, 0.37, 0.62, 0.87];
                let tier_labels = [
                    "Multipotent\nStem (HSC)",
                    "Oligopotent\nProgenitors",
                    "Committed\nPrecursors",
                    "Mature Immune\nEffectors",
                ];
                let left_margin = 84.0_f32;
                let usable_w = (canvas_rect.width() - left_margin - 24.0).max(320.0);

                let node_center = |st: ImmuneCellSubtype| -> egui::Pos2 {
                    let y_n = tier_y_norm[(st.tier() as usize).min(3)];
                    let x = canvas_rect.left() + left_margin + st.tree_x_norm() * usable_w;
                    let y = canvas_rect.top() + y_n * canvas_rect.height();
                    egui::pos2(x, y)
                };

                // Subtle tier guide bands + left axis labels
                for (t_idx, &y_n) in tier_y_norm.iter().enumerate() {
                    let y = canvas_rect.top() + y_n * canvas_rect.height();
                    painter.line_segment(
                        [
                            egui::pos2(canvas_rect.left() + 8.0, y),
                            egui::pos2(canvas_rect.right() - 8.0, y),
                        ],
                        egui::Stroke::new(
                            0.8_f32,
                            Color32::from_rgba_unmultiplied(71, 85, 105, 65),
                        ),
                    );
                    painter.text(
                        egui::pos2(canvas_rect.left() + 10.0, y),
                        egui::Align2::LEFT_CENTER,
                        tier_labels[t_idx],
                        egui::FontId::proportional(9.5),
                        Color32::from_rgb(148, 163, 184),
                    );
                }

                // Draw orthogonal bifurcating parent -> child branches and TF/cytokine fork cues
                for parent in ImmuneCellSubtype::ALL {
                    let p_pos = node_center(parent);
                    let p_on = ancestry.contains(&parent);
                    for &child in parent.children() {
                        let c_pos = node_center(child);
                        let c_on = ancestry.contains(&child);
                        let on_active_path = p_on && c_on;
                        let mid_y = 0.5 * (p_pos.y + c_pos.y);
                        let [cr, cg, cb] = child.accent_rgb();
                        let stroke = if on_active_path {
                            egui::Stroke::new(2.8_f32, Color32::from_rgb(56, 232, 255))
                        } else {
                            egui::Stroke::new(
                                1.5_f32,
                                Color32::from_rgba_unmultiplied(
                                    (cr as u16 / 2 + 48) as u8,
                                    (cg as u16 / 2 + 54) as u8,
                                    (cb as u16 / 2 + 68) as u8,
                                    170,
                                ),
                            )
                        };
                        painter.line_segment([p_pos, egui::pos2(p_pos.x, mid_y)], stroke);
                        painter.line_segment(
                            [egui::pos2(p_pos.x, mid_y), egui::pos2(c_pos.x, mid_y)],
                            stroke,
                        );
                        painter.line_segment([egui::pos2(c_pos.x, mid_y), c_pos], stroke);

                        let cue_col = if on_active_path {
                            Color32::from_rgb(186, 230, 253)
                        } else {
                            Color32::from_rgb(148, 163, 184)
                        };
                        painter.text(
                            egui::pos2(c_pos.x, mid_y - 2.0),
                            egui::Align2::CENTER_BOTTOM,
                            child.branch_cue(),
                            egui::FontId::proportional(8.8),
                            cue_col,
                        );
                    }
                }

                // Interactive node chips positioned cleanly by tier and x_norm
                for st in ImmuneCellSubtype::ALL {
                    let center = node_center(st);
                    let node_w = match st.tier() {
                        0 => 126.0_f32,
                        1 => 108.0_f32,
                        2 => 92.0_f32,
                        _ => (usable_w * 0.115).clamp(72.0, 94.0),
                    };
                    let node_h = 30.0_f32;
                    let node_rect = egui::Rect::from_center_size(center, Vec2::new(node_w, node_h));
                    let is_sel = st == selected;
                    let in_anc = ancestry.contains(&st);
                    let [ar, ag, ab] = st.accent_rgb();
                    let fill = if is_sel {
                        Color32::from_rgb(ar, ag, ab)
                    } else if in_anc {
                        Color32::from_rgb(
                            (ar as u16 / 2 + 24) as u8,
                            (ag as u16 / 2 + 30) as u8,
                            (ab as u16 / 2 + 36) as u8,
                        )
                    } else {
                        Color32::from_rgb(
                            (ar as u16 / 4 + 18) as u8,
                            (ag as u16 / 4 + 24) as u8,
                            (ab as u16 / 4 + 34) as u8,
                        )
                    };
                    let text_col = if is_sel {
                        Color32::from_rgb(10, 15, 25)
                    } else {
                        Color32::from_rgb(241, 245, 249)
                    };
                    let stroke = if is_sel {
                        egui::Stroke::new(2.2_f32, Color32::WHITE)
                    } else if in_anc {
                        egui::Stroke::new(1.8_f32, Color32::from_rgb(56, 232, 255))
                    } else {
                        egui::Stroke::new(1.0_f32, Color32::from_rgb(ar, ag, ab))
                    };

                    painter.rect_filled(node_rect, CornerRadius::same(6), fill);
                    painter.rect_stroke(
                        node_rect,
                        CornerRadius::same(6),
                        stroke,
                        egui::StrokeKind::Inside,
                    );

                    ui.scope_builder(egui::UiBuilder::new().max_rect(node_rect), |node_ui| {
                        let resp = node_ui
                            .allocate_rect(node_rect, Sense::click())
                            .on_hover_text(format!(
                                "{}\n{}\nTFs: {}\n{}",
                                st.full_label(),
                                st.cd_markers(),
                                st.transcription_factors(),
                                st.description()
                            ));
                        if resp.clicked() {
                            picked = Some(st);
                        }
                        node_ui.painter().text(
                            node_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            st.short_label(),
                            egui::FontId::proportional(if st.tier() >= 3 { 10.2 } else { 11.0 }),
                            text_col,
                        );
                    });
                }

                ui.separator();
                let [sr, sg, sb] = selected.accent_rgb();
                let path_str = ancestry
                    .iter()
                    .map(|s| s.short_label())
                    .collect::<Vec<_>>()
                    .join(" -> ");
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let (swatch, _) =
                            ui.allocate_exact_size(Vec2::new(14.0, 14.0), Sense::hover());
                        ui.painter().rect_filled(
                            swatch,
                            CornerRadius::same(3),
                            Color32::from_rgb(sr, sg, sb),
                        );
                        ui.strong(selected.full_label());
                        ui.small(format!("({})", selected.cd_markers()));
                    });
                    ui.small(format!("Differentiation Ancestry: {}", path_str));
                    ui.small(format!(
                        "Key Transcription Factors & Signals: {}",
                        selected.transcription_factors()
                    ));
                    ui.label(selected.description());
                });

                let mut toggle_diff_anim = false;
                let anim_running = !self.immune_diff_anim_path.is_empty();
                ui.horizontal_wrapped(|ui| {
                    if selected != ImmuneCellSubtype::HscStemProgenitor || anim_running {
                        let anim_lbl = if anim_running {
                            "Stop Differentiation Walkthrough".to_string()
                        } else {
                            format!("Animate HSC -> {}", selected.short_label())
                        };
                        if ui
                            .button(anim_lbl)
                            .on_hover_text(
                                "Step tier-by-tier from HSC Stem to this subtype while watching 3D morphogenesis",
                            )
                            .clicked()
                        {
                            toggle_diff_anim = true;
                        }
                    }
                    if ui
                        .button("Watch Chemotactic Movement (G0)")
                        .on_hover_text("Activate chemotactic crawling/swimming in G0 and close tree")
                        .clicked()
                    {
                        action_watch_movement = true;
                    }
                    if ui
                        .button("Watch Mitosis (Metaphase)")
                        .on_hover_text("Inspect clonal expansion spindle & condensed chromosomes")
                        .clicked()
                    {
                        action_watch_mitosis = true;
                    }
                    if ui.button("Quiescent G0").clicked() {
                        action_enter_g0 = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Close Tree").clicked() {
                            close_clicked = true;
                        }
                    });
                });

                if toggle_diff_anim {
                    if anim_running {
                        self.immune_diff_anim_path.clear();
                    } else if ancestry.len() >= 2 {
                        if self.world.params.cell_type != CellType::ImmuneLeukocyte {
                            self.world.set_cell_type(CellType::ImmuneLeukocyte);
                            self.camera.apply_preset("overview");
                        }
                        self.immune_diff_anim_path = ancestry.clone();
                        self.immune_diff_anim_idx = 0;
                        self.immune_diff_anim_elapsed_s = 0.0;
                        self.world.set_immune_subtype(self.immune_diff_anim_path[0]);
                        self.selected_info = None;
                        self.status_banner = format!(
                            "Differentiation walkthrough started: HSC Stem -> {}",
                            selected.short_label()
                        );
                    }
                }
            });

        if let Some(next_st) = picked {
            self.immune_diff_anim_path.clear();
            if self.world.params.cell_type != CellType::ImmuneLeukocyte {
                self.world.set_cell_type(CellType::ImmuneLeukocyte);
                self.camera.apply_preset("overview");
            }
            self.world.set_immune_subtype(next_st);
            self.camera.apply_lineage_preset(CellType::ImmuneLeukocyte, next_st);
            self.camera_goal = None;
            self.selected_info = None;
        }
        if action_watch_movement {
            if self.world.params.cell_type != CellType::ImmuneLeukocyte {
                self.world.set_cell_type(CellType::ImmuneLeukocyte);
            }
            self.world.set_cell_cycle_stage(CellCycleStage::Movement);
            open = false;
        } else if action_watch_mitosis {
            if self.world.params.cell_type != CellType::ImmuneLeukocyte {
                self.world.set_cell_type(CellType::ImmuneLeukocyte);
            }
            self.world.set_cell_cycle_stage(CellCycleStage::Metaphase);
            open = false;
        } else if action_enter_g0 {
            if self.world.params.cell_type != CellType::ImmuneLeukocyte {
                self.world.set_cell_type(CellType::ImmuneLeukocyte);
            }
            self.world.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
        }
        if close_clicked {
            open = false;
        }
        self.show_immune_tree_modal = open;
    }
}
