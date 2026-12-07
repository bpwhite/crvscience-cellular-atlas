//! Headless `clap 4.5` CLI supporting `--cell-type`, `--profile`, and `--benchmark`.

use crate::cell_cycle::CellCycleStage;
use crate::digest::{build_cross_lineage_digest, digest_to_csv, digest_to_json};
use crate::palette::{CellType, ImmuneCellSubtype};
use crate::persistence::CytoSnapshotV1;
use crate::physics::{IntracellularWorld, PerformanceProfile};
use crate::student_bot::{BotPersona, StudentBotPlayer};
use clap::Parser;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Parser)]
#[command(
    name = "cyto-hearth",
    version = "1.7.0",
    about = "High-resolution 3D 32-Lineage Cellular & Embryo Cleavage Atlas."
)]
pub struct CliArgs {
    /// Cell lineage slug (e.g. `animal`, `neuron`, `immune`, `human-egg`, `reptile-egg`, `photoreceptor`, `cardiomyocyte`, `sperm`, `hepatocyte`, `beta`, `hair-cell`, `adipocyte`, `platelet`, `bacterium`, `cyanobacteria`, `archaeon`, `guard-cell`, `diatom`, `dinoflagellate`, `euglena`, ...).
    #[arg(long, default_value = "animal")]
    pub cell_type: String,

    /// Immune cell subtype (`hsc`, `cmp`, `clp`, `gmp`, `monocyte`, `tnk`, `bcell`, `neutrophil`, `mast`, `macrophage`, `dendritic`, `tcell`, `nk`, `memory-b`, `plasma`).
    #[arg(long)]
    pub immune_subtype: Option<String>,

    /// Initial cell cycle stage (`env`, `movement`, `g0`, `g1`, `s`, `g2`, `prophase`, `prometaphase`, `metaphase`, `anaphase`, `telophase`, `cytokinesis`, `final`).
    #[arg(long, default_value = "g1")]
    pub stage: String,

    /// Performance profile (`desktop`, `android`, or `fast`).
    #[arg(long, default_value = "desktop")]
    pub profile: String,

    /// Run headless simulation for `N` physics steps and exit without opening the GUI.
    #[arg(long)]
    pub headless_steps: Option<u64>,

    /// Benchmark physics throughput across all 14 lineages under PC (DesktopHigh) and Android (AndroidBalanced) profiles.
    #[arg(long, default_value_t = false)]
    pub benchmark: bool,

    /// Benchmark offscreen hardware wgpu 3D rendering across all 14 lineages on the local GPU.
    #[arg(long, default_value_t = false)]
    pub gpu_benchmark: bool,

    /// Save a headless hardware wgpu 3D PNG snapshot (used with `--gpu-benchmark`).
    #[arg(long)]
    pub gpu_snapshot: Option<PathBuf>,

    /// Save headless hardware wgpu 3D PNG snapshots across all 14 lineages and verification scenes into the given directory.
    #[arg(long)]
    pub gpu_snapshot_all: Option<PathBuf>,

    /// Render high-res (1920x1080 & 1024x1024) raw Play Store graphics and screenshots into the given directory.
    #[arg(long)]
    pub play_store_assets: Option<PathBuf>,

    /// Render offscreen WGPU 3D + egui intro menu screenshots into the given directory.
    #[arg(long)]
    pub ui_menu_snapshots: Option<PathBuf>,

    /// Render itch.io release screenshots (1920x1080) and hero cutouts (1024x1024) into the given directory.
    #[arg(long)]
    pub itch_assets: Option<PathBuf>,

    /// Record a real-time 1080p30 hardware WGPU 3D + egui gameplay tour MP4 via ffmpeg pipe.
    #[arg(long)]
    pub record_gameplay_mp4: Option<PathBuf>,

    /// Duration in seconds for `--record-gameplay-mp4` (default = 300 = 5 minutes).
    #[arg(long, default_value_t = 300)]
    pub gameplay_seconds: u32,

    /// Enable automatic cell cycle progression during simulation.
    #[arg(long, default_value_t = false)]
    pub auto_cycle: bool,

    /// Cytosolic shear viscosity in centipoise (`cP`, default `2.0`).
    #[arg(long, default_value_t = 2.0)]
    pub viscosity_cp: f32,

    /// Intracellular ATP concentration in `mM` (`default = 3.0`).
    #[arg(long, default_value_t = 3.0)]
    pub atp_mm: f32,

    /// Vacuolar/osmotic turgor or secondary lineage drive in `0.0 ..= 1.0` (`default = 0.65`).
    #[arg(long, default_value_t = 0.65)]
    pub turgor_mpa: f32,

    /// Export a `CytoSnapshotV1` JSON state file after headless stepping.
    #[arg(long)]
    pub export_json: Option<PathBuf>,

    /// Path to local SQLite WAL save-slot vault (`default = cyto_hearth.db`).
    #[arg(long, default_value = "cyto_hearth.db")]
    pub db_path: PathBuf,

    /// Run an automated headless Student Bot Player playthrough (`honors`, `curious`, or `stress`).
    #[arg(long, num_args = 0..=1, default_missing_value = "honors")]
    pub student_bot: Option<String>,

    /// Deterministic PRNG seed for `--student-bot` playthroughs (`default = 42`).
    #[arg(long, default_value_t = 42)]
    pub bot_seed: u64,

    /// Save `--student-bot` playthrough report as JSON.
    #[arg(long)]
    pub bot_report_json: Option<PathBuf>,

    /// Save `--student-bot` playthrough report as Markdown.
    #[arg(long)]
    pub bot_report_md: Option<PathBuf>,

    /// Run a 32-lineage cross-validation digest and print or write JSON (`--digest-json` or `--digest-json out.json`).
    #[arg(long, num_args = 0..=1, default_missing_value = "-")]
    pub digest_json: Option<PathBuf>,

    /// Run a 32-lineage cross-validation digest and print or write CSV (`--digest-csv` or `--digest-csv out.csv`).
    #[arg(long, num_args = 0..=1, default_missing_value = "-")]
    pub digest_csv: Option<PathBuf>,
}

pub fn run_headless(args: &CliArgs, steps: u64) -> Result<(), String> {
    let ct = CellType::from_cli_name(&args.cell_type)
        .ok_or_else(|| format!("Unknown --cell-type '{}'", args.cell_type))?;
    let profile = PerformanceProfile::from_cli_name(&args.profile)
        .ok_or_else(|| format!("Unknown --profile '{}'", args.profile))?;

    let mut world = IntracellularWorld::new_with_type(42, ct);
    world.set_performance_profile(profile);
    if let Some(sub_str) = &args.immune_subtype {
        let sub = ImmuneCellSubtype::from_cli_name(sub_str)
            .ok_or_else(|| format!("Unknown --immune-subtype '{}'", sub_str))?;
        world.set_immune_subtype(sub);
    }
    if let Some(st) = CellCycleStage::from_cli_name(&args.stage) {
        world.set_cell_cycle_stage(st);
    } else {
        return Err(format!("Unknown --stage '{}'", args.stage));
    }
    world.cycle.auto_advance = args.auto_cycle;
    world.params.cytosol_viscosity_cp = args.viscosity_cp;
    world.params.atp_mm = args.atp_mm;
    world.params.turgor_pressure_mpa = args.turgor_mpa;

    let t0 = Instant::now();
    for _ in 0..steps {
        world.step_physics(0.02);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "CRV Science Cell Atlas v1.7.0 Headless Complete [{} | {}]: {} steps in {:.2} ms ({:.2} ms/step) | Stage={} | Cytosol RMS={:.4} um/s | Re={:.2e}",
        ct.label(),
        profile.label(),
        steps,
        elapsed_ms,
        elapsed_ms / steps.max(1) as f64,
        world.cycle.current_stage().short_code(),
        world.fluid.rms_speed_um_s,
        world.fluid.reynolds_number
    );

    if let Some(out_path) = &args.export_json {
        let snap = CytoSnapshotV1::from_world(&world);
        snap.save_json_file(out_path)?;
        println!("Exported CytoSnapshotV1 JSON -> {}", out_path.display());
    }
    Ok(())
}

pub fn run_benchmark() -> Result<(), String> {
    let steps = 120u64;
    println!("=== CRV Science Cell Atlas v1.7.0 Physics Benchmark ({steps} steps/lineage) ===");
    for profile in [
        PerformanceProfile::DesktopHigh,
        PerformanceProfile::AndroidBalanced,
    ] {
        println!("\nProfile: {}", profile.label());
        let mut total_ms = 0.0_f64;
        for &ct in &CellType::ALL {
            let mut world = IntracellularWorld::new_with_type(42, ct);
            world.set_performance_profile(profile);
            let stage = if matches!(
                ct,
                CellType::MammalianNeuron
                    | CellType::Osteocyte
                    | CellType::SkeletalMyocyte
                    | CellType::CnidarianCnidocyte
            ) {
                CellCycleStage::G0Quiescence
            } else {
                CellCycleStage::Anaphase
            };
            world.set_cell_cycle_stage(stage);
            // Warmup 5 steps so mask cache settles like steady-state runtime
            for _ in 0..5 {
                world.step_physics(0.02);
            }
            let t0 = Instant::now();
            for _ in 0..steps {
                world.step_physics(0.02);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ms_per_step = ms / steps as f64;
            let eq_fps = 1000.0 / ms_per_step.max(1e-4);
            total_ms += ms;
            println!(
                "  {:<12} | {:<9} | {:>6.2} ms/step ({:>6.0} eq FPS) | RMS={:.4} um/s | Re={:.2e}",
                ct.short_label(),
                stage.short_code(),
                ms_per_step,
                eq_fps,
                world.fluid.rms_speed_um_s,
                world.fluid.reynolds_number
            );
        }
        let avg_step_ms = total_ms / (steps as f64 * CellType::ALL.len() as f64);
        println!(
            "  => Average: {:.3} ms/step ({:.0} eq physics FPS)",
            avg_step_ms,
            1000.0 / avg_step_ms.max(1e-4)
        );
    }
    Ok(())
}

pub fn run_student_bot(args: &CliArgs) -> Result<(), String> {
    let persona_str = args.student_bot.as_deref().unwrap_or("honors");
    let persona = BotPersona::from_cli_name(persona_str)
        .ok_or_else(|| format!("Unknown --student-bot persona '{persona_str}' (use honors, curious, or stress)"))?;

    let report = StudentBotPlayer::run_playthrough(persona, args.bot_seed);
    report.print_summary();

    if let Some(json_path) = &args.bot_report_json {
        report.save_json(json_path)?;
        println!("Saved Student Bot JSON report -> {}", json_path.display());
    }
    if let Some(md_path) = &args.bot_report_md {
        report.save_markdown(md_path)?;
        println!("Saved Student Bot Markdown report -> {}", md_path.display());
    }

    if !report.violations.is_empty() {
        for v in &report.violations {
            eprintln!(
                "VIOLATION [action #{} | {}]: {}",
                v.action_index, v.context, v.detail
            );
        }
        return Err(format!(
            "Student Bot detected {} invariant violation(s) during {} playthrough",
            report.violations.len(),
            persona.label()
        ));
    }
    Ok(())
}

pub fn run_digest(args: &CliArgs) -> Result<(), String> {
    let digest = build_cross_lineage_digest(12);
    if let Some(target) = &args.digest_json {
        let json = digest_to_json(&digest);
        if target.as_os_str() == "-" {
            println!("{json}");
        } else {
            if let Some(parent) = target.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| format!("Failed creating dir: {e}"))?;
                }
            }
            std::fs::write(target, &json).map_err(|e| format!("Failed writing digest JSON: {e}"))?;
            println!(
                "Wrote 32-lineage SHA-256 digest ({}) to {}",
                digest.composite_sha256,
                target.display()
            );
        }
    }
    if let Some(target) = &args.digest_csv {
        let csv = digest_to_csv(&digest);
        if target.as_os_str() == "-" {
            print!("{csv}");
        } else {
            if let Some(parent) = target.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| format!("Failed creating dir: {e}"))?;
                }
            }
            std::fs::write(target, &csv).map_err(|e| format!("Failed writing digest CSV: {e}"))?;
            println!(
                "Wrote 32-lineage CSV digest ({}) to {}",
                digest.composite_sha256,
                target.display()
            );
        }
    }
    Ok(())
}
