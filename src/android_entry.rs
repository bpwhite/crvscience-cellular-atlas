//! Android `NativeActivity` entry point for CRV Science Cell Atlas v1.7.0 (`wgpu` + `egui 0.31`).

use crate::gui::CytoHearthApp;
use crate::palette::CellType;
use crate::physics::IntracellularWorld;
use android_activity::AndroidApp;
use std::path::PathBuf;

#[allow(unsafe_code)]
#[no_mangle]
pub fn android_main(app: AndroidApp) {
    let db_path: PathBuf = app
        .internal_data_path()
        .unwrap_or_else(|| PathBuf::from("/data/local/tmp"))
        .join("cyto_hearth.db");

    let world = IntracellularWorld::new_with_type(42, CellType::AnimalSomatic);
    let mut native_options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    native_options.android_app = Some(app);

    let _ = eframe::run_native(
        "cyto-hearth",
        native_options,
        Box::new(move |cc| {
            crate::gui::apply_high_contrast_visuals(&cc.egui_ctx);
            Ok(Box::new(CytoHearthApp::new_with_cc(world, db_path, cc)))
        }),
    );
}
