//! Interactive 8-step Guided Tour coach card modeled after `crvsceience-sim/crates/sim_app/src/tutorial.rs`.

use crate::organelles::{CutawayMode, MicroscopyMode};
use crate::palette::CellType;
use crate::physics::IntracellularWorld;
use crate::renderer::OrbitCamera3D;
use egui::{Align2, Color32, CornerRadius, Frame, ProgressBar, RichText, Stroke};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TourCheck {
    ManualNext,
    OrbitOrZoom,
    SelectOrganelle,
    ChangeViewMode,
    OpenCodex,
    FireCnidocyte,
    PerturbOrOpenLab,
}

#[derive(Debug, Clone, Copy)]
pub struct TourStep {
    pub title: &'static str,
    pub body: &'static str,
    pub hint: &'static str,
    pub demo_label: Option<&'static str>,
    pub check: TourCheck,
}

pub const GUIDED_TOUR_STEPS: [TourStep; 8] = [
    TourStep {
        title: "Welcome to CRV Science Cell Atlas",
        body: "Step inside 32 living eukaryotic, egg/ovum, prokaryotic & marine lineages built on Stokes intracellular fluid physics, Michaelis-Menten ATP kinetics, and color-coded compartments. Use the categorized Cell Atlas Radial, Embryo Cleavage tab, or compact stage bar to explore.",
        hint: "Tap Next whenever you are ready to begin.",
        demo_label: None,
        check: TourCheck::ManualNext,
    },
    TourStep {
        title: "Orbit & Zoom the 3D Cell",
        body: "Drag anywhere on the 3D cell to orbit around cutaways and scroll or pinch to zoom. Press R to reset or F to focus on a lineage's signature ultrastructure.",
        hint: "Try orbiting or zooming the 3D viewport (or tap Auto-Orbit Demo).",
        demo_label: Some("Auto-Orbit Demo"),
        check: TourCheck::OrbitOrZoom,
    },
    TourStep {
        title: "Inspect a Live Organelle",
        body: "Click or tap any mitochondrion, Golgi ribbon, nucleus, chloroplast, or motor vesicle in 3D to open its scientific Study Card with molecular markers, BioNumbers, and PMC citations.",
        hint: "Click/tap an organelle in 3D or tap Focus Nucleus.",
        demo_label: Some("Focus & Highlight Nucleus"),
        check: TourCheck::SelectOrganelle,
    },
    TourStep {
        title: "Microscopy Stains & Cutaway",
        body: "Switch between Bio-PBR 3D, Confocal Fluorescence, and Cryo-EM Electron Density (key V), or cycle Equatorial Wedge, Coronal Half, Intact, and Interactive Z-Slice optical sections (key C).",
        hint: "Change the Microscopy Stain or Cutaway Mode (or tap Switch to Confocal).",
        demo_label: Some("Switch to Confocal"),
        check: TourCheck::ChangeViewMode,
    },
    TourStep {
        title: "Browse the Cell Codex",
        body: "Open the Cell Codex (key X or Tools Radial) to spin all 32 lineages — from Human Oocytes, Reptile Ova, Bacteria, Archaea, and Diatoms to Photoreceptors, Immune, Erythrocytes, and Osteocytes — on a clean 3D turntable alongside natural history.",
        hint: "Open Cell Codex from the Tools Radial (or tap Open Cell Codex).",
        demo_label: Some("Open Cell Codex"),
        check: TourCheck::OpenCodex,
    },
    TourStep {
        title: "Fire the 150-Bar Cnidocyte Harpoon",
        body: "Jellyfish and Hydra cnidocytes store 150 bar osmotic pressure inside a minicollagen capsule. Deflecting the cnidocil trigger shoots the barbed harpoon inside-out in under 700 nanoseconds.",
        hint: "Switch to Cnidocyte and click the on-screen Fire button (or press T), or tap Load & Fire Cnidocyte.",
        demo_label: Some("Load & Fire Cnidocyte"),
        check: TourCheck::FireCnidocyte,
    },
    TourStep {
        title: "Live Biophysics & Guided Labs",
        body: "Adjust ATP, viscosity, turgor/drive, CCCP, Nocodazole, or Auto-ATP homeostasis to watch organelles and oscilloscopes react — or launch any of the 17 milestone-graded Guided Labs.",
        hint: "Tweak any biophysical control or open Guided Labs.",
        demo_label: Some("Open Guided Labs"),
        check: TourCheck::PerturbOrOpenLab,
    },
    TourStep {
        title: "You're Ready to Explore",
        body: "Explore the 15-node Immune Differentiation Tree (key T), inspect tissue niches under Env and separated daughters under 2 Cells, answer the 36-question Study Quiz, and export snapshots offline anytime.",
        hint: "Tap Finish Tour to close this card and explore freely.",
        demo_label: None,
        check: TourCheck::ManualNext,
    },
];

#[derive(Debug, Clone)]
pub struct GuidedTourState {
    pub active: bool,
    pub step_idx: usize,
    pub completed_ever: bool,
    pub current_step_done: bool,
    start_yaw: f32,
    start_pitch: f32,
    start_dist: f32,
    start_cutaway: CutawayMode,
    start_microscopy: MicroscopyMode,
    start_atp: f32,
    start_visc: f32,
    start_turgor: f32,
    start_cccp: bool,
    start_noco: bool,
    start_inhib: bool,
    saw_codex_open: bool,
    saw_labs_open: bool,
}

impl Default for GuidedTourState {
    fn default() -> Self {
        Self {
            active: false,
            step_idx: 0,
            completed_ever: false,
            current_step_done: false,
            start_yaw: 0.0,
            start_pitch: 0.0,
            start_dist: 33.5,
            start_cutaway: CutawayMode::EquatorialWedge,
            start_microscopy: MicroscopyMode::BioPbr,
            start_atp: 3.0,
            start_visc: 2.0,
            start_turgor: 0.65,
            start_cccp: false,
            start_noco: false,
            start_inhib: false,
            saw_codex_open: false,
            saw_labs_open: false,
        }
    }
}

impl GuidedTourState {
    pub fn start(&mut self, world: &IntracellularWorld, camera: &OrbitCamera3D) {
        self.active = true;
        self.step_idx = 0;
        self.capture_baseline(world, camera);
    }

    pub fn skip(&mut self) {
        self.active = false;
    }

    pub fn advance(&mut self, world: &IntracellularWorld, camera: &OrbitCamera3D) {
        if self.step_idx + 1 < GUIDED_TOUR_STEPS.len() {
            self.step_idx += 1;
            self.capture_baseline(world, camera);
        } else {
            self.completed_ever = true;
            self.active = false;
        }
    }

    pub fn back(&mut self, world: &IntracellularWorld, camera: &OrbitCamera3D) {
        if self.step_idx > 0 {
            self.step_idx -= 1;
            self.capture_baseline(world, camera);
        }
    }

    fn capture_baseline(&mut self, world: &IntracellularWorld, camera: &OrbitCamera3D) {
        self.start_yaw = camera.yaw_rad;
        self.start_pitch = camera.pitch_rad;
        self.start_dist = camera.distance_um;
        self.start_cutaway = world.visibility.cutaway_mode;
        self.start_microscopy = world.visibility.microscopy_mode;
        self.start_atp = world.params.atp_mm;
        self.start_visc = world.params.cytosol_viscosity_cp;
        self.start_turgor = world.params.turgor_pressure_mpa;
        self.start_cccp = world.params.cccp_uncoupler_active;
        self.start_noco = world.cycle.nocodazole_active;
        self.start_inhib = world.cycle.furrow_inhibitor_active;
        self.saw_codex_open = false;
        self.saw_labs_open = false;
        self.current_step_done = matches!(
            GUIDED_TOUR_STEPS[self.step_idx].check,
            TourCheck::ManualNext
        );
    }

    pub fn evaluate(
        &mut self,
        world: &IntracellularWorld,
        camera: &OrbitCamera3D,
        has_selected_organelle: bool,
        codex_open: bool,
        labs_open: bool,
    ) -> bool {
        if !self.active {
            return false;
        }
        if codex_open {
            self.saw_codex_open = true;
        }
        if labs_open {
            self.saw_labs_open = true;
        }
        let step = GUIDED_TOUR_STEPS[self.step_idx];
        let done_now = match step.check {
            TourCheck::ManualNext => true,
            TourCheck::OrbitOrZoom => {
                (camera.yaw_rad - self.start_yaw).abs() > 0.08
                    || (camera.pitch_rad - self.start_pitch).abs() > 0.06
                    || (camera.distance_um - self.start_dist).abs() > 0.8
            }
            TourCheck::SelectOrganelle => has_selected_organelle,
            TourCheck::ChangeViewMode => {
                world.visibility.cutaway_mode != self.start_cutaway
                    || world.visibility.microscopy_mode != self.start_microscopy
            }
            TourCheck::OpenCodex => self.saw_codex_open,
            TourCheck::FireCnidocyte => {
                world.params.cell_type == CellType::CnidarianCnidocyte
                    && (world.cnidocyte_triggered || world.morphology.cnidocyte_discharge > 0.25)
            }
            TourCheck::PerturbOrOpenLab => {
                self.saw_labs_open
                    || (world.params.atp_mm - self.start_atp).abs() > 0.15
                    || (world.params.cytosol_viscosity_cp - self.start_visc).abs() > 0.25
                    || (world.params.turgor_pressure_mpa - self.start_turgor).abs() > 0.08
                    || world.params.cccp_uncoupler_active != self.start_cccp
                    || world.cycle.nocodazole_active != self.start_noco
                    || world.cycle.furrow_inhibitor_active != self.start_inhib
            }
        };
        if done_now {
            self.current_step_done = true;
        }
        self.current_step_done
    }
}

pub enum TourAction {
    None,
    Back,
    Next,
    Skip,
    Demo(usize),
}

pub fn draw_guided_tour_card(ctx: &egui::Context, tour: &GuidedTourState) -> TourAction {
    if !tour.active {
        return TourAction::None;
    }
    let mut action = TourAction::None;
    let step = GUIDED_TOUR_STEPS[tour.step_idx];
    let total = GUIDED_TOUR_STEPS.len();
    let is_last = tour.step_idx + 1 == total;
    let card_w = if ctx.screen_rect().width() < 920.0 {
        308.0
    } else {
        360.0
    };

    egui::Area::new(egui::Id::new("cyto_guided_tour_card"))
        .anchor(Align2::LEFT_BOTTOM, egui::vec2(14.0, -42.0))
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_premultiplied(11, 18, 32, 238))
                .stroke(Stroke::new(1.5_f32, Color32::from_rgb(56, 189, 248)))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(12)
                .show(ui, |ui| {
                    ui.set_max_width(card_w);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("GUIDED TOUR · STEP {} / {}", tour.step_idx + 1, total))
                                .size(11.0)
                                .strong()
                                .color(Color32::from_rgb(56, 189, 248)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Skip").clicked() {
                                action = TourAction::Skip;
                            }
                        });
                    });
                    ui.add(
                        ProgressBar::new((tour.step_idx + 1) as f32 / total as f32)
                            .desired_height(4.0),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(step.title)
                            .size(15.5)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.add_space(3.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(step.body)
                                .size(12.2)
                                .color(Color32::from_rgb(218, 228, 240)),
                        )
                        .wrap(),
                    );
                    ui.add_space(5.0);

                    if step.check != TourCheck::ManualNext {
                        let (status_col, status_txt) = if tour.current_step_done {
                            (
                                Color32::from_rgb(74, 222, 128),
                                format!("Done — tap Next ({})", step.hint),
                            )
                        } else {
                            (Color32::from_rgb(251, 191, 36), step.hint.to_string())
                        };
                        ui.add(
                            egui::Label::new(RichText::new(status_txt).size(11.5).color(status_col))
                                .wrap(),
                        );
                    } else {
                        ui.add(
                            egui::Label::new(
                                RichText::new(step.hint)
                                    .size(11.5)
                                    .color(Color32::from_rgb(156, 176, 198)),
                            )
                            .wrap(),
                        );
                    }

                    ui.add_space(8.0);
                    ui.horizontal_wrapped(|ui| {
                        if let Some(demo_lbl) = step.demo_label {
                            if ui
                                .button(
                                    RichText::new(demo_lbl)
                                        .color(Color32::from_rgb(125, 211, 252)),
                                )
                                .clicked()
                            {
                                action = TourAction::Demo(tour.step_idx);
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let next_lbl = if is_last { "Finish Tour ✓" } else { "Next ▶" };
                            let next_btn = egui::Button::new(
                                RichText::new(next_lbl).strong().color(Color32::WHITE),
                            )
                            .fill(Color32::from_rgb(14, 116, 144));
                            if ui.add(next_btn).clicked() {
                                action = TourAction::Next;
                            }
                            if tour.step_idx > 0 && ui.button("◀ Back").clicked() {
                                action = TourAction::Back;
                            }
                        });
                    });
                });
        });

    action
}
