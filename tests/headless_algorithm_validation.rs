#![forbid(unsafe_code)]

use cyto_hearth::digest::{build_cross_lineage_digest, digest_to_csv, digest_to_json, sha256_hex};
use cyto_hearth::icon::{app_egui_icon, app_icon_rgba_64};
use cyto_hearth::palette::{CellType, OrganelleKind};
use std::path::PathBuf;
use std::process::Command;

#[test]
fn validate_sha256_nist_abc_vector() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn validate_procedural_desktop_icon_rgba_and_opacity() {
    let rgba = app_icon_rgba_64();
    assert_eq!(rgba.len(), 64 * 64 * 4);
    let icon = app_egui_icon();
    assert_eq!(icon.width, 64);
    assert_eq!(icon.height, 64);
    let opaque_px = rgba.chunks_exact(4).filter(|p| p[3] > 0).count();
    assert!(opaque_px > 2000);
}

#[test]
fn validate_all_32_lineages_cross_digest_and_write_summary_json() {
    let d1 = build_cross_lineage_digest(10);
    let d2 = build_cross_lineage_digest(10);
    assert_eq!(d1.lineage_count, CellType::ALL.len());
    assert_eq!(d1.lineage_count, 32);
    assert_eq!(d1.organelle_palette_count, OrganelleKind::ALL.len());
    assert_eq!(d1.composite_sha256.len(), 64);
    assert_eq!(d1.composite_sha256, d2.composite_sha256);

    for row in &d1.lineages {
        assert_eq!(row.status, "PASS", "Lineage failed: {}", row.short_name);
        assert!(row.organelle_count > 0);
        assert!(row.fluid_rms_um_s.is_finite());
        assert!(row.reynolds_number.is_finite());
    }

    let csv = digest_to_csv(&d1);
    assert_eq!(csv.lines().count(), 33);

    let json = digest_to_json(&d1);
    assert!(json.len() < 384 * 1024);

    let val_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("validation");
    std::fs::create_dir_all(&val_dir).expect("create validation directory");
    let out_path = val_dir.join("cellular_atlas_validation_summary.json");
    std::fs::write(&out_path, &json).expect("write validation summary json");
    assert!(out_path.exists());
}

#[test]
fn validate_cli_digest_json_and_csv_outputs() {
    let bin = env!("CARGO_BIN_EXE_cyto-hearth");

    let out_json = Command::new(bin)
        .args(["--digest-json"])
        .output()
        .expect("run cyto-hearth --digest-json");
    assert!(out_json.status.success());
    let s_json = String::from_utf8_lossy(&out_json.stdout);
    assert!(s_json.contains("\"composite_sha256\""));
    assert!(s_json.contains("\"lineage_count\": 32"));

    let out_csv = Command::new(bin)
        .args(["--digest-csv"])
        .output()
        .expect("run cyto-hearth --digest-csv");
    assert!(out_csv.status.success());
    let s_csv = String::from_utf8_lossy(&out_csv.stdout);
    assert!(s_csv.contains("index,short_name,label"));
    assert_eq!(s_csv.lines().count(), 33);
}
