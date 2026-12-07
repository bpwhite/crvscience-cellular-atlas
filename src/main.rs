#![forbid(unsafe_code)]

use clap::Parser;
use cyto_hearth::cell_cycle::CellCycleStage;
use cyto_hearth::cli::{run_benchmark, run_digest, run_headless, run_student_bot, CliArgs};
use cyto_hearth::gpu_renderer::{
    render_gameplay_mp4, render_itch_assets, render_play_store_assets, render_ui_menu_snapshots,
    run_offscreen_gpu_benchmark,
};
use cyto_hearth::gui::CytoHearthApp;
use cyto_hearth::palette::CellType;
use cyto_hearth::physics::{IntracellularWorld, PerformanceProfile};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = CliArgs::parse();

    if args.digest_json.is_some() || args.digest_csv.is_some() {
        run_digest(&args)?;
        return Ok(());
    }

    if args.benchmark {
        run_benchmark()?;
        return Ok(());
    }

    if let Some(out_dir) = args.play_store_assets.as_deref() {
        render_play_store_assets(out_dir)?;
        return Ok(());
    }

    if let Some(out_dir) = args.ui_menu_snapshots.as_deref() {
        render_ui_menu_snapshots(out_dir)?;
        return Ok(());
    }

    if let Some(out_dir) = args.itch_assets.as_deref() {
        render_itch_assets(out_dir)?;
        return Ok(());
    }

    if let Some(out_mp4) = args.record_gameplay_mp4.as_deref() {
        render_gameplay_mp4(out_mp4, args.gameplay_seconds)?;
        return Ok(());
    }

    if args.gpu_benchmark || args.gpu_snapshot.is_some() || args.gpu_snapshot_all.is_some() {
        run_offscreen_gpu_benchmark(
            args.gpu_snapshot.as_deref(),
            args.gpu_snapshot_all.as_deref(),
        )?;
        return Ok(());
    }

    if args.student_bot.is_some() {
        run_student_bot(&args)?;
        return Ok(());
    }

    if let Some(steps) = args.headless_steps {
        run_headless(&args, steps)?;
        return Ok(());
    }

    let ct = CellType::from_cli_name(&args.cell_type).unwrap_or(CellType::AnimalSomatic);
    let mut world = IntracellularWorld::new_with_type(42, ct);
    if let Some(profile) = PerformanceProfile::from_cli_name(&args.profile) {
        world.set_performance_profile(profile);
    }
    if let Some(stage) = CellCycleStage::from_cli_name(&args.stage) {
        world.set_cell_cycle_stage(stage);
    }
    world.cycle.auto_advance = args.auto_cycle;
    world.params.cytosol_viscosity_cp = args.viscosity_cp;
    world.params.atp_mm = args.atp_mm;
    world.params.turgor_pressure_mpa = args.turgor_mpa;

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("CRV Science Cell Atlas v1.7 — 32-Lineage 3D Cellular Biology Workstation")
            .with_inner_size([1460.0, 900.0])
            .with_min_inner_size([1024.0, 680.0])
            .with_icon(cyto_hearth::icon::app_egui_icon()),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    let db_path = args.db_path.clone();
    eframe::run_native(
        "cyto-hearth",
        native_options,
        Box::new(move |cc| {
            cyto_hearth::gui::apply_high_contrast_visuals(&cc.egui_ctx);
            Ok(Box::new(CytoHearthApp::new_with_cc(world, db_path, cc)))
        }),
    )?;

    Ok(())
}
