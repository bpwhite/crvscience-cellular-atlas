//! Automated Headless "Student Bot Player" for CRV Science Cell Atlas.
//!
//! Simulates realistic, reproducible student playthroughs directly against the real
//! simulation physics, 3D scene assembly, membrane meshes, screen-space picking,
//! knowledge base (14 lineages, 15 immune subtypes, 16 Guided Labs, 34 Quiz questions),
//! and JSON/CSV persistence layers — without opening a window.

use crate::biology_kb::{
    evaluate_lab_milestones, study_card_for, ALL_LAB_PROTOCOLS, ALL_QUIZ_QUESTIONS,
};
use crate::cell_cycle::CellCycleStage;
use crate::organelles::{
    amoeba_dynamic_lobes, cell_envelope_sdf_only, CutawayMode, MicroscopyMode,
};
use crate::palette::{CellType, ImmuneCellSubtype, OrganelleKind};
use crate::persistence::CytoSnapshotV1;
use crate::physics::{IntracellularWorld, PerformanceProfile};
use crate::renderer::{
    assemble_scene_3d, pick_organelle_at_screen_pos, project_point, MembraneMeshCache,
    OrbitCamera3D, PickedOrganelleInfo, Scene3DFrame,
};
use egui::{Pos2, Rect};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BotPersona {
    /// Exhaustive curriculum completion: all 14 lineages, all 15 immune subtypes,
    /// all 16 Guided Lab Protocols, all 34 Quiz questions, Cnidocyte trigger, and exports.
    HonorsStudent,
    /// Randomized discovery playthrough: samples lineages, camera orbits, 3D picks,
    /// microscopy stains, selected labs, and quiz questions with occasional misses.
    CuriousExplorer,
    /// Randomized stress-fuzzer across extreme parameters, all cell types, stages, and resets.
    ChaosFuzzer,
}

impl BotPersona {
    pub fn from_cli_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "honors" | "full" | "all" | "curriculum" => Some(Self::HonorsStudent),
            "curious" | "explorer" | "student" | "casual" => Some(Self::CuriousExplorer),
            "stress" | "chaos" | "fuzz" | "fuzzer" => Some(Self::ChaosFuzzer),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HonorsStudent => "Honors Student (Full 15-Lineage Curriculum)",
            Self::CuriousExplorer => "Curious Explorer (Guided Discovery)",
            Self::ChaosFuzzer => "Chaos Fuzzer (Biophysical Stress Test)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabPlaythroughResult {
    pub lab_id: String,
    pub title: String,
    pub milestones: Vec<(String, bool)>,
    pub completed: bool,
    pub steps_taken: u64,
    pub picks_succeeded: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuizPlaythroughResult {
    pub total_questions: usize,
    pub attempted: usize,
    pub correct: usize,
    pub accuracy_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InvariantViolation {
    pub action_index: usize,
    pub context: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudentPlaythroughReport {
    pub persona: String,
    pub seed: u64,
    pub elapsed_ms: f64,
    pub total_actions: usize,
    pub total_physics_steps: u64,
    pub total_3d_pick_attempts: u32,
    pub total_3d_pick_hits: u32,
    pub lineages_visited: Vec<String>,
    pub immune_subtypes_visited: Vec<String>,
    pub labs: Vec<LabPlaythroughResult>,
    pub labs_completed: usize,
    pub labs_total: usize,
    pub quiz: QuizPlaythroughResult,
    pub exports_verified: bool,
    pub violations: Vec<InvariantViolation>,
    pub transcript: Vec<String>,
}

impl StudentPlaythroughReport {
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str("# CRV Science Cell Atlas Automated Student Bot Playthrough Report\n\n");
        out.push_str(&format!("- **Persona**: {}\n", self.persona));
        out.push_str(&format!("- **Seed**: `{}`\n", self.seed));
        out.push_str(&format!("- **Duration**: `{:.2} ms`\n", self.elapsed_ms));
        out.push_str(&format!(
            "- **Actions / Physics Steps**: `{}` actions, `{}` simulation steps\n",
            self.total_actions, self.total_physics_steps
        ));
        out.push_str(&format!(
            "- **3D Organelle Picking**: `{}/{}` screen-space picks landed\n",
            self.total_3d_pick_hits, self.total_3d_pick_attempts
        ));
        out.push_str(&format!(
            "- **Lineages Explored**: `{}/{}` ({})\n",
            self.lineages_visited.len(),
            CellType::ALL.len(),
            self.lineages_visited.join(", ")
        ));
        out.push_str(&format!(
            "- **Immune Tree Subtypes**: `{}/{}`\n",
            self.immune_subtypes_visited.len(),
            ImmuneCellSubtype::ALL.len()
        ));
        out.push_str(&format!(
            "- **Guided Labs Completed**: `{}/{}`\n",
            self.labs_completed, self.labs_total
        ));
        out.push_str(&format!(
            "- **Quiz Score**: `{}/{}` (`{:.1}%`)\n",
            self.quiz.correct, self.quiz.attempted, self.quiz.accuracy_pct
        ));
        out.push_str(&format!(
            "- **JSON/CSV Exports Verified**: `{}`\n",
            self.exports_verified
        ));
        out.push_str(&format!(
            "- **Invariant Violations**: `{}`\n\n",
            self.violations.len()
        ));

        if !self.labs.is_empty() {
            out.push_str("## Guided Lab Results\n\n");
            for lab in &self.labs {
                let status = if lab.completed { "PASS" } else { "PARTIAL" };
                let ms_str: Vec<String> = lab
                    .milestones
                    .iter()
                    .map(|(lbl, ok)| format!("[{}] {}", if *ok { "x" } else { " " }, lbl))
                    .collect();
                out.push_str(&format!(
                    "- **{}** ({status} | {} steps | {} picks): {}\n",
                    lab.title,
                    lab.steps_taken,
                    lab.picks_succeeded,
                    ms_str.join(" ; ")
                ));
            }
            out.push('\n');
        }

        if !self.violations.is_empty() {
            out.push_str("## Invariant Violations\n\n");
            for v in &self.violations {
                out.push_str(&format!(
                    "- Action #{}: **{}** — {}\n",
                    v.action_index, v.context, v.detail
                ));
            }
            out.push('\n');
        }

        out.push_str("## Action Transcript (Sample)\n\n");
        for entry in self.transcript.iter().take(48) {
            out.push_str(&format!("- {entry}\n"));
        }
        if self.transcript.len() > 48 {
            out.push_str(&format!(
                "- _... ({} more transcript entries omitted)_\n",
                self.transcript.len() - 48
            ));
        }
        out
    }

    pub fn save_markdown(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        std::fs::write(path, self.to_markdown()).map_err(|e| e.to_string())
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| e.to_string())
    }

    pub fn print_summary(&self) {
        println!(
            "=== CRV Science Cell Atlas Student Bot [{}] (seed={}, {:.1} ms) ===",
            self.persona, self.seed, self.elapsed_ms
        );
        println!(
            "  Lineages: {}/{} | Immune Tree: {}/{} | Guided Labs: {}/{} | Quiz: {}/{} ({:.1}%)",
            self.lineages_visited.len(),
            CellType::ALL.len(),
            self.immune_subtypes_visited.len(),
            ImmuneCellSubtype::ALL.len(),
            self.labs_completed,
            self.labs_total,
            self.quiz.correct,
            self.quiz.attempted,
            self.quiz.accuracy_pct
        );
        println!(
            "  3D Screen Picks: {}/{} | Physics Steps: {} | Exports Verified: {} | Violations: {}",
            self.total_3d_pick_hits,
            self.total_3d_pick_attempts,
            self.total_physics_steps,
            self.exports_verified,
            self.violations.len()
        );
    }
}

pub struct StudentBotPlayer {
    world: IntracellularWorld,
    camera: OrbitCamera3D,
    scene: Scene3DFrame,
    mem_cache: MembraneMeshCache,
    viewport: Rect,
    rng: ChaCha8Rng,
    action_count: usize,
    total_physics_steps: u64,
    pick_attempts: u32,
    pick_hits: u32,
    lineages_visited: BTreeSet<String>,
    immune_visited: BTreeSet<String>,
    violations: Vec<InvariantViolation>,
    transcript: Vec<String>,
}

impl StudentBotPlayer {
    pub fn new(seed: u64) -> Self {
        let mut world = IntracellularWorld::new_with_type(seed, CellType::AnimalSomatic);
        world.set_performance_profile(PerformanceProfile::DesktopHigh);
        world.params.time_scale = 1.0;
        let camera = OrbitCamera3D::default();
        let viewport = Rect::from_min_size(Pos2::ZERO, egui::Vec2::new(1280.0, 720.0));
        Self {
            world,
            camera,
            scene: Scene3DFrame::default(),
            mem_cache: MembraneMeshCache::default(),
            viewport,
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678),
            action_count: 0,
            total_physics_steps: 0,
            pick_attempts: 0,
            pick_hits: 0,
            lineages_visited: BTreeSet::new(),
            immune_visited: BTreeSet::new(),
            violations: Vec::new(),
            transcript: Vec::new(),
        }
    }

    pub fn run_playthrough(persona: BotPersona, seed: u64) -> StudentPlaythroughReport {
        let t0 = Instant::now();
        let mut bot = Self::new(seed);
        let mut labs = Vec::new();
        let mut quiz = QuizPlaythroughResult {
            total_questions: ALL_QUIZ_QUESTIONS.len(),
            attempted: 0,
            correct: 0,
            accuracy_pct: 0.0,
        };
        let exports_verified = match persona {
            BotPersona::HonorsStudent => {
                bot.explore_all_lineages();
                bot.explore_immune_tree();
                labs = bot.run_all_guided_labs();
                quiz = bot.take_full_quiz(true);
                bot.verify_exports()
            }
            BotPersona::CuriousExplorer => {
                bot.explore_random_lineages(8);
                labs = bot.run_random_guided_labs(5);
                quiz = bot.take_random_quiz(14);
                bot.verify_exports()
            }
            BotPersona::ChaosFuzzer => {
                bot.run_chaos_fuzz(60);
                bot.verify_exports()
            }
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let labs_completed = labs.iter().filter(|l| l.completed).count();
        let labs_total = labs.len();

        StudentPlaythroughReport {
            persona: persona.label().to_string(),
            seed,
            elapsed_ms,
            total_actions: bot.action_count,
            total_physics_steps: bot.total_physics_steps,
            total_3d_pick_attempts: bot.pick_attempts,
            total_3d_pick_hits: bot.pick_hits,
            lineages_visited: bot.lineages_visited.into_iter().collect(),
            immune_subtypes_visited: bot.immune_visited.into_iter().collect(),
            labs,
            labs_completed,
            labs_total,
            quiz,
            exports_verified,
            violations: bot.violations,
            transcript: bot.transcript,
        }
    }

    fn log_action(&mut self, msg: impl Into<String>) {
        self.action_count += 1;
        let s = msg.into();
        self.transcript.push(format!("[#{:03}] {}", self.action_count, s));
    }

    fn step_n(&mut self, n: u64, dt_s: f32) {
        for _ in 0..n {
            self.world.step_physics(dt_s);
            self.total_physics_steps += 1;
        }
    }

    fn switch_cell(&mut self, ct: CellType, stage: Option<CellCycleStage>) {
        self.world.set_cell_type(ct);
        if let Some(st) = stage {
            self.world.set_cell_cycle_stage(st);
        }
        self.camera
            .apply_lineage_preset(ct, self.world.params.immune_subtype);
        self.lineages_visited.insert(ct.short_label().to_string());
    }

    fn sync_scene_and_check_invariants(&mut self, context: &str) {
        assemble_scene_3d(&self.world, None, &mut self.scene);
        self.mem_cache.update_if_needed(&self.world);

        if !self.world.fluid.rms_speed_um_s.is_finite()
            || !self.world.fluid.reynolds_number.is_finite()
            || !self.world.mean_mito_delta_psi_mv.is_finite()
            || !self.world.mean_lysosome_ph.is_finite()
        {
            self.violations.push(InvariantViolation {
                action_index: self.action_count,
                context: context.to_string(),
                detail: "Non-finite fluid or bioenergetic telemetry scalar".to_string(),
            });
        }

        let m = &self.world.morphology;
        let lobes = if m.cell_type == CellType::ProtistAmoebaProteus {
            Some(amoeba_dynamic_lobes(m))
        } else {
            None
        };
        for org in &self.world.mobile_organelles {
            if !org.position_um.is_finite() || !org.velocity_um_s.is_finite() {
                self.violations.push(InvariantViolation {
                    action_index: self.action_count,
                    context: context.to_string(),
                    detail: format!("Non-finite organelle {:?}", org.kind),
                });
                break;
            }
            let sdf = cell_envelope_sdf_only(org.position_um, m, lobes.as_ref());
            if sdf > 0.05 {
                self.violations.push(InvariantViolation {
                    action_index: self.action_count,
                    context: context.to_string(),
                    detail: format!(
                        "Organelle {:?} escaped {:?} envelope ({:?}): sdf={sdf:.3}",
                        org.kind, m.cell_type, m.stage
                    ),
                });
                break;
            }
        }

        if self.scene.total_gpu_instances() == 0 {
            self.violations.push(InvariantViolation {
                action_index: self.action_count,
                context: context.to_string(),
                detail: "Assembled 3D scene has 0 GPU instances".to_string(),
            });
        }
        for v in self.mem_cache.vertices.iter() {
            if !v.pos[0].is_finite() || !v.pos[1].is_finite() || !v.pos[2].is_finite() {
                self.violations.push(InvariantViolation {
                    action_index: self.action_count,
                    context: context.to_string(),
                    detail: "Non-finite vertex in membrane mesh".to_string(),
                });
                break;
            }
        }
    }

    fn click_organelle_in_3d(
        &mut self,
        preferred: Option<OrganelleKind>,
    ) -> Option<PickedOrganelleInfo> {
        self.pick_attempts += 1;
        assemble_scene_3d(&self.world, None, &mut self.scene);
        let aspect = self.viewport.width() / self.viewport.height().max(1.0);
        let vp = self.camera.view_proj_matrix(aspect);

        let mut candidate_screen = None;
        if let Some(pref) = preferred {
            for body in &self.scene.pickables {
                if body.kind == pref {
                    if let Some((sc, _, _)) = project_point(&vp, self.viewport, body.center) {
                        if self.viewport.contains(sc) {
                            candidate_screen = Some(sc);
                            break;
                        }
                    }
                }
            }
        }
        if candidate_screen.is_none() {
            for body in &self.scene.pickables {
                if let Some((sc, _, _)) = project_point(&vp, self.viewport, body.center) {
                    if self.viewport.contains(sc) {
                        candidate_screen = Some(sc);
                        break;
                    }
                }
            }
        }

        let sc = candidate_screen?;
        let picked = pick_organelle_at_screen_pos(sc, self.viewport, &self.scene, &self.camera)?;
        let card = study_card_for(picked.kind, self.world.params.cell_type);
        if card.structure.is_empty() || card.function.is_empty() {
            self.violations.push(InvariantViolation {
                action_index: self.action_count,
                context: format!("3D pick {:?}", picked.kind),
                detail: "Study card missing structure/function text".to_string(),
            });
        }
        self.pick_hits += 1;
        Some(picked)
    }

    fn explore_all_lineages(&mut self) {
        for &ct in &CellType::ALL {
            self.switch_cell(ct, None);
            self.step_n(6, 0.05);
            self.world.visibility.microscopy_mode = MicroscopyMode::ConfocalFluorescence;
            self.camera.yaw_rad += 0.25;
            self.sync_scene_and_check_invariants(&format!("Lineage {:?} Confocal", ct));

            self.world.visibility.microscopy_mode = MicroscopyMode::BioPbr;
            let pref_pick = if ct.is_anucleate() || ct.is_prokaryote() {
                Some(OrganelleKind::MotorCargoVesicle)
            } else {
                Some(OrganelleKind::Mitochondrion)
            };
            let picked = self.click_organelle_in_3d(pref_pick);
            let picked_lbl = picked
                .as_ref()
                .map(|p| p.kind.label())
                .unwrap_or("None");

            // Exercise Environment tissue niche & FinalCytokinesis (or Movement when motile)
            self.world.set_cell_cycle_stage(CellCycleStage::Environment);
            self.step_n(4, 0.05);
            self.sync_scene_and_check_invariants(&format!("Lineage {:?} Environment", ct));

            if !ct.is_always_stationary() {
                self.world.set_cell_cycle_stage(CellCycleStage::Movement);
                self.step_n(8, 0.05);
                self.sync_scene_and_check_invariants(&format!("Lineage {:?} Movement", ct));
            }

            if !ct.is_post_mitotic_g0() {
                self.world
                    .set_cell_cycle_stage(CellCycleStage::FinalCytokinesis);
                self.step_n(6, 0.05);
                self.sync_scene_and_check_invariants(&format!(
                    "Lineage {:?} FinalCytokinesis",
                    ct
                ));
            }

            // Exercise Cnidocyte one-shot trigger & reset
            if ct == CellType::CnidarianCnidocyte {
                self.world.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
                self.world.trigger_cnidocyte_discharge();
                self.step_n(24, 0.05);
                if self.world.morphology.cnidocyte_discharge < 0.85 {
                    self.violations.push(InvariantViolation {
                        action_index: self.action_count,
                        context: "Cnidocyte Trigger Verification".to_string(),
                        detail: format!(
                            "Expected discharge >= 0.85, got {:.2}",
                            self.world.morphology.cnidocyte_discharge
                        ),
                    });
                }
                self.sync_scene_and_check_invariants("Cnidocyte Fired");
                self.world.reset_cnidocyte_capsule();
                self.step_n(2, 0.05);
            }

            self.log_action(format!(
                "Explored {} | Picked: {}",
                ct.short_label(),
                picked_lbl
            ));
        }
    }

    fn explore_immune_tree(&mut self) {
        self.switch_cell(CellType::ImmuneLeukocyte, Some(CellCycleStage::G1Growth));
        for &sub in &ImmuneCellSubtype::ALL {
            let path = sub.ancestry_path();
            if path.first() != Some(&ImmuneCellSubtype::HscStemProgenitor)
                || path.last() != Some(&sub)
            {
                self.violations.push(InvariantViolation {
                    action_index: self.action_count,
                    context: format!("Immune Tree Path {:?}", sub),
                    detail: "Invalid lineage path endpoints".to_string(),
                });
            }
            self.world.set_immune_subtype(sub);
            self.immune_visited.insert(sub.short_label().to_string());
            self.step_n(4, 0.05);
            self.sync_scene_and_check_invariants(&format!("Immune {:?}", sub));
        }
        self.log_action(format!(
            "Traversed all {} hematopoietic immune subtypes",
            ImmuneCellSubtype::ALL.len()
        ));
    }

    fn run_all_guided_labs(&mut self) -> Vec<LabPlaythroughResult> {
        let mut results = Vec::with_capacity(ALL_LAB_PROTOCOLS.len());
        for idx in 0..ALL_LAB_PROTOCOLS.len() {
            results.push(self.execute_guided_lab(idx));
        }
        results
    }

    fn execute_guided_lab(&mut self, lab_idx: usize) -> LabPlaythroughResult {
        let lab = ALL_LAB_PROTOCOLS[lab_idx];
        let steps_before = self.total_physics_steps;
        let picks_before = self.pick_hits;

        self.world.set_cell_type(lab.cell_type);
        self.world.params.time_scale = 1.0;
        self.world.params.atp_mm = lab.atp_mm;
        self.world.params.cytosol_viscosity_cp = lab.viscosity_cp;
        self.world.params.turgor_pressure_mpa = lab.secondary_param;
        self.world.params.cccp_uncoupler_active = false;
        self.world.params.dynamic_atp_homeostasis = lab.id == "lab_coupled_atp_homeostasis";
        self.world.visibility.cutaway_mode = CutawayMode::CoronalHalf;
        self.world.visibility.slice_z_um = 0.0;
        self.world.set_cell_cycle_stage(lab.stage);
        self.world.cycle.auto_advance = lab.auto_cycle;
        self.world.cycle.nocodazole_active = lab.nocodazole;
        self.world.cycle.furrow_inhibitor_active = lab.inhibitor;
        self.world.cycle.cycle_period_seconds = 180.0;
        self.camera
            .apply_lineage_preset(lab.cell_type, self.world.params.immune_subtype);
        self.lineages_visited
            .insert(lab.cell_type.short_label().to_string());

        let mut inspected = false;
        let mut achieved = [false, false];
        let update_latched = |w: &IntracellularWorld, insp: bool, acc: &mut [bool; 2]| {
            let ms = evaluate_lab_milestones(lab_idx, w, insp);
            acc[0] |= ms[0].1;
            acc[1] |= ms[1].1;
            ms
        };

        // Run targeted experimental protocol steps for each lab
        match lab_idx {
            0 | 2 => {
                // Apicomplexan CytoD or Neuron TTX + inspect 3D organelle
                self.world.cycle.furrow_inhibitor_active = true;
                self.step_n(6, 0.05);
                if self.click_organelle_in_3d(None).is_some() {
                    inspected = true;
                }
            }
            1 => {
                // Paramecium: Ca2+ reversal > 0.78 then NiCl2/AED cilia arrest
                self.world.params.turgor_pressure_mpa = 0.85;
                self.step_n(4, 0.05);
                update_latched(&self.world, inspected, &mut achieved);
                self.world.cycle.furrow_inhibitor_active = true;
                self.step_n(4, 0.05);
            }
            3 => {
                // Amoeba: drop ATP < 0.25 or high viscosity + inspect vacuole/crystal
                self.world.params.atp_mm = 0.15;
                self.world.params.cytosol_viscosity_cp = 7.0;
                self.step_n(6, 0.05);
                if self.click_organelle_in_3d(Some(OrganelleKind::TriuretCrystalInclusion)).is_some() {
                    inspected = true;
                }
            }
            4 => {
                // Yeast: switch to Cytokinesis then block primary septum
                self.world.set_cell_cycle_stage(CellCycleStage::Cytokinesis);
                self.step_n(4, 0.05);
                update_latched(&self.world, inspected, &mut achieved);
                self.world.cycle.furrow_inhibitor_active = true;
                self.step_n(4, 0.05);
            }
            5 => {
                // Plant plasmolysis: turgor < 0.20 + Caffeine/BFA
                self.world.params.turgor_pressure_mpa = 0.08;
                self.step_n(20, 0.05);
                self.world.cycle.furrow_inhibitor_active = true;
                self.step_n(4, 0.05);
            }
            6 => {
                // Animal SAC arrest under Nocodazole, then clear & pass into Anaphase
                self.world.cycle.enforce_sac_checkpoint = true;
                self.world.cycle.nocodazole_active = true;
                self.world.cycle.auto_advance = true;
                self.world.cycle.cycle_period_seconds = 12.0;
                self.world.set_cell_cycle_stage(CellCycleStage::Metaphase);
                for _ in 0..40 {
                    self.step_n(1, 0.05);
                    update_latched(&self.world, inspected, &mut achieved);
                    if achieved[0] {
                        break;
                    }
                }
                self.world.cycle.nocodazole_active = false;
                for _ in 0..50 {
                    self.step_n(1, 0.05);
                    update_latched(&self.world, inspected, &mut achieved);
                    if achieved[1] {
                        break;
                    }
                }
            }
            7 => {
                // CCCP collapses mitochondrial dPsi_m & low ATP alkalinizes lysosomes
                self.world.params.cccp_uncoupler_active = true;
                self.world.params.atp_mm = 0.15;
                self.step_n(45, 0.08);
            }
            8 => {
                // Auto-ATP + CCCP drop below 2.2 mM & Z-slice sweep |z| > 1.5
                self.world.params.dynamic_atp_homeostasis = true;
                self.world.params.cccp_uncoupler_active = true;
                self.world.visibility.cutaway_mode = CutawayMode::InteractiveZSlice;
                self.world.visibility.slice_z_um = 2.4;
                for _ in 0..90 {
                    self.step_n(1, 0.08);
                    update_latched(&self.world, inspected, &mut achieved);
                    if achieved[0] && achieved[1] {
                        break;
                    }
                }
            }
            9 => {
                // Meiosis crossover rate > 0.50 & Cytokinesis 4-cell tetrad
                self.world.params.turgor_pressure_mpa = 0.75;
                self.world.set_cell_cycle_stage(CellCycleStage::Cytokinesis);
                self.step_n(6, 0.05);
            }
            10 => {
                // Immune differentiation + Inflammatory cue > 0.72
                self.world.set_immune_subtype(ImmuneCellSubtype::Neutrophil);
                self.immune_visited
                    .insert(ImmuneCellSubtype::Neutrophil.short_label().to_string());
                self.world.params.turgor_pressure_mpa = 0.85;
                self.step_n(6, 0.05);
            }
            11 | 13 | 14 => {
                // Osteocyte / Enterocyte / Alveolar high secondary drive + 3D pick
                self.world.params.turgor_pressure_mpa = 0.85;
                self.step_n(6, 0.05);
                if self.click_organelle_in_3d(None).is_some() {
                    inspected = true;
                }
            }
            12 => {
                // Muscle: Movement contraction + 3D pick
                self.world.set_cell_cycle_stage(CellCycleStage::Movement);
                self.world.params.turgor_pressure_mpa = 0.85;
                self.step_n(6, 0.05);
                if self.click_organelle_in_3d(None).is_some() {
                    inspected = true;
                }
            }
            15 => {
                // Cnidocyte: fire trigger (>80% eversion) + inspect 3D capsule/cnidocil
                self.world.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
                self.world.trigger_cnidocyte_discharge();
                self.step_n(24, 0.05);
                if self.click_organelle_in_3d(Some(OrganelleKind::ActomyosinCortex)).is_some() {
                    inspected = true;
                }
            }
            _ => {
                // Erythrocyte: capillary Environment view / high shear drive + inspect spectrin cortex / Hb
                self.world.set_cell_cycle_stage(CellCycleStage::Environment);
                self.world.params.turgor_pressure_mpa = 0.85;
                self.step_n(6, 0.05);
                if self.click_organelle_in_3d(Some(OrganelleKind::ActomyosinCortex)).is_some() {
                    inspected = true;
                }
            }
        }

        let final_ms = update_latched(&self.world, inspected, &mut achieved);
        let milestones = vec![
            (final_ms[0].0.to_string(), achieved[0]),
            (final_ms[1].0.to_string(), achieved[1]),
        ];
        let completed = achieved[0] && achieved[1];
        self.sync_scene_and_check_invariants(lab.id);
        let steps_taken = self.total_physics_steps - steps_before;
        let picks_succeeded = self.pick_hits - picks_before;
        self.log_action(format!(
            "Lab {} -> completed={} ({} steps, {} picks)",
            lab.id, completed, steps_taken, picks_succeeded
        ));

        LabPlaythroughResult {
            lab_id: lab.id.to_string(),
            title: lab.title.to_string(),
            milestones,
            completed,
            steps_taken,
            picks_succeeded,
        }
    }

    fn take_full_quiz(&mut self, answer_correctly: bool) -> QuizPlaythroughResult {
        let mut correct = 0usize;
        let total = ALL_QUIZ_QUESTIONS.len();
        for (qi, q) in ALL_QUIZ_QUESTIONS.iter().enumerate() {
            self.switch_cell(q.cell_type, Some(q.stage));
            self.step_n(3, 0.05);
            self.sync_scene_and_check_invariants(&format!("Quiz #{qi} {}", q.id));
            let choice = if answer_correctly {
                q.correct_index
            } else if self.rng.gen_bool(0.80) {
                q.correct_index
            } else {
                (q.correct_index + 1) % q.choices.len()
            };
            if choice == q.correct_index {
                correct += 1;
            }
        }
        let accuracy_pct = if total > 0 {
            100.0 * correct as f32 / total as f32
        } else {
            0.0
        };
        self.log_action(format!("Completed full quiz: {correct}/{total} ({accuracy_pct:.1}%)"));
        QuizPlaythroughResult {
            total_questions: total,
            attempted: total,
            correct,
            accuracy_pct,
        }
    }

    fn explore_random_lineages(&mut self, count: usize) {
        let cut_modes = [
            CutawayMode::IntactCell,
            CutawayMode::CoronalHalf,
            CutawayMode::EquatorialWedge,
            CutawayMode::InteractiveZSlice,
        ];
        let stains = [
            MicroscopyMode::BioPbr,
            MicroscopyMode::ConfocalFluorescence,
            MicroscopyMode::CryoEm,
        ];
        for step_i in 0..count {
            let ct = CellType::ALL[self.rng.gen_range(0..CellType::ALL.len())];
            let st = if self.rng.gen_bool(0.35) {
                CellCycleStage::Movement
            } else {
                CellCycleStage::ALL[self.rng.gen_range(0..CellCycleStage::ALL.len())]
            };
            self.switch_cell(ct, Some(st));
            if ct == CellType::ImmuneLeukocyte {
                let sub =
                    ImmuneCellSubtype::ALL[self.rng.gen_range(0..ImmuneCellSubtype::ALL.len())];
                self.world.set_immune_subtype(sub);
                self.immune_visited.insert(sub.short_label().to_string());
            }
            self.world.visibility.cutaway_mode =
                cut_modes[self.rng.gen_range(0..cut_modes.len())];
            self.world.visibility.microscopy_mode = stains[self.rng.gen_range(0..stains.len())];
            self.camera.yaw_rad += self.rng.gen_range(-0.6..0.6);
            self.camera.pitch_rad = self.rng.gen_range(-0.4..0.7);
            if ct == CellType::CnidarianCnidocyte && self.rng.gen_bool(0.6) {
                self.world.trigger_cnidocyte_discharge();
            }
            let steps = self.rng.gen_range(5..16);
            self.step_n(steps, 0.05);
            let picked = self.click_organelle_in_3d(None);
            self.sync_scene_and_check_invariants(&format!("Curious explore step #{step_i}"));
            self.log_action(format!(
                "Explored {} in {:?} | picked={}",
                ct.short_label(),
                st,
                picked.map(|p| p.kind.label()).unwrap_or("None")
            ));
        }
    }

    fn run_random_guided_labs(&mut self, count: usize) -> Vec<LabPlaythroughResult> {
        let mut results = Vec::with_capacity(count);
        for _ in 0..count {
            let idx = self.rng.gen_range(0..ALL_LAB_PROTOCOLS.len());
            results.push(self.execute_guided_lab(idx));
        }
        results
    }

    fn take_random_quiz(&mut self, count: usize) -> QuizPlaythroughResult {
        let total = ALL_QUIZ_QUESTIONS.len();
        let attempted = count.min(total);
        let mut correct = 0usize;
        for i in 0..attempted {
            let idx = self.rng.gen_range(0..total);
            let q = ALL_QUIZ_QUESTIONS[idx];
            self.switch_cell(q.cell_type, Some(q.stage));
            self.step_n(3, 0.05);
            self.sync_scene_and_check_invariants(&format!("Random Quiz #{i}"));
            if self.rng.gen_bool(0.82) {
                correct += 1;
            }
        }
        let accuracy_pct = if attempted > 0 {
            100.0 * correct as f32 / attempted as f32
        } else {
            0.0
        };
        self.log_action(format!("Answered {attempted} random quiz questions ({correct}/{attempted})"));
        QuizPlaythroughResult {
            total_questions: total,
            attempted,
            correct,
            accuracy_pct,
        }
    }

    fn run_chaos_fuzz(&mut self, turns: usize) {
        let profiles = [
            PerformanceProfile::DesktopHigh,
            PerformanceProfile::AndroidBalanced,
            PerformanceProfile::UltraFast,
        ];
        for turn in 0..turns {
            let ct = CellType::ALL[self.rng.gen_range(0..CellType::ALL.len())];
            let st = CellCycleStage::ALL[self.rng.gen_range(0..CellCycleStage::ALL.len())];
            self.switch_cell(ct, Some(st));
            if ct == CellType::ImmuneLeukocyte {
                let sub =
                    ImmuneCellSubtype::ALL[self.rng.gen_range(0..ImmuneCellSubtype::ALL.len())];
                self.world.set_immune_subtype(sub);
                self.immune_visited.insert(sub.short_label().to_string());
            }
            self.world
                .set_performance_profile(profiles[self.rng.gen_range(0..profiles.len())]);
            self.world.params.atp_mm = self.rng.gen_range(0.05..5.0);
            self.world.params.cytosol_viscosity_cp = self.rng.gen_range(0.8..9.0);
            self.world.params.turgor_pressure_mpa = self.rng.gen_range(0.0..1.0);
            self.world.cycle.nocodazole_active = self.rng.gen_bool(0.35);
            self.world.cycle.furrow_inhibitor_active = self.rng.gen_bool(0.35);
            self.world.params.cccp_uncoupler_active = self.rng.gen_bool(0.35);
            self.world.params.dynamic_atp_homeostasis = self.rng.gen_bool(0.5);
            self.world.visibility.cutaway_mode = if self.rng.gen_bool(0.4) {
                CutawayMode::InteractiveZSlice
            } else {
                CutawayMode::EquatorialWedge
            };
            self.world.visibility.slice_z_um = self.rng.gen_range(-4.5..4.5);
            if ct == CellType::CnidarianCnidocyte {
                if self.rng.gen_bool(0.5) {
                    self.world.trigger_cnidocyte_discharge();
                } else {
                    self.world.reset_cnidocyte_capsule();
                }
            }
            let steps = self.rng.gen_range(3..14);
            self.step_n(steps, 0.05);
            if turn % 3 == 0 {
                let _ = self.click_organelle_in_3d(None);
            }
            self.sync_scene_and_check_invariants(&format!("Chaos Fuzz turn #{turn} ({ct:?} / {st:?})"));
        }
        self.log_action(format!("Completed {turns} randomized stress-fuzz turns"));
    }

    fn verify_exports(&mut self) -> bool {
        let snap = CytoSnapshotV1::from_world(&self.world);
        let json_ok = serde_json::to_string(&snap)
            .ok()
            .and_then(|s| serde_json::from_str::<CytoSnapshotV1>(&s).ok())
            .map(|restored| {
                let mut clone_world = IntracellularWorld::new(42);
                restored.apply_to_world(&mut clone_world);
                clone_world.params.cell_type == self.world.params.cell_type
            })
            .unwrap_or(false);
        let csv = self.world.export_telemetry_csv_string();
        let csv_ok = csv.lines().count() >= 2 && csv.starts_with("time_s,");
        let ok = json_ok && csv_ok;
        if !ok {
            self.violations.push(InvariantViolation {
                action_index: self.action_count,
                context: "Persistence/CSV Export".to_string(),
                detail: format!("json_ok={json_ok}, csv_ok={csv_ok}"),
            });
        }
        self.log_action(format!("Verified JSON snapshot & telemetry CSV exports ({ok})"));
        ok
    }
}
