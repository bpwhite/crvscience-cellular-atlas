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

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/cellular_atlas.ico");
    println!("cargo:rerun-if-changed=build.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
    let ico_path = Path::new(&manifest_dir).join("assets").join("cellular_atlas.ico");
    if !ico_path.exists() {
        return;
    }

    let out_dir = match env::var("OUT_DIR") {
        Ok(d) => d,
        Err(_) => return,
    };
    let rc_path = Path::new(&out_dir).join("cellular_atlas.rc");
    let ico_escaped = ico_path.to_string_lossy().replace('\\', "/");

    let rc_content = format!(
        r#"1 ICON "{ico}"
1 VERSIONINFO
FILEVERSION 1,7,0,0
PRODUCTVERSION 1,7,0,0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904b0"
    BEGIN
      VALUE "CompanyName", "CRV Science Labs"
      VALUE "FileDescription", "Cellular Atlas (CytoHearth) - 32-Lineage 3D Eukaryotic, Microbial & Embryo Cleavage Workstation"
      VALUE "FileVersion", "1.7.0.0"
      VALUE "InternalName", "cyto-hearth"
      VALUE "LegalCopyright", "Copyright (C) 2026 CRV Science Network (GPL-3.0-or-later)"
      VALUE "OriginalFilename", "cyto-hearth.exe"
      VALUE "ProductName", "Cellular Atlas (CytoHearth)"
      VALUE "ProductVersion", "1.7.0.0"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x0409, 1200
  END
END
"#,
        ico = ico_escaped
    );

    if fs::write(&rc_path, rc_content).is_err() {
        return;
    }

    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_env == "gnu" {
        let res_path = Path::new(&out_dir).join("cellular_atlas_res.o");
        let windres_candidates = [
            env::var("WINDRES").ok(),
            Some("windres".to_string()),
            Some("x86_64-w64-mingw32-windres".to_string()),
        ];
        for cand in windres_candidates.into_iter().flatten() {
            let status = Command::new(&cand)
                .args([
                    rc_path.to_string_lossy().as_ref(),
                    "-O",
                    "coff",
                    "-o",
                    res_path.to_string_lossy().as_ref(),
                ])
                .status();
            if matches!(status, Ok(s) if s.success()) && res_path.exists() {
                println!("cargo:rustc-link-arg={}", res_path.display());
                return;
            }
        }
    } else if target_env == "msvc" {
        let res_path = Path::new(&out_dir).join("cellular_atlas.res");
        let rc_bin = find_msvc_rc().unwrap_or_else(|| "rc.exe".to_string());
        let status = Command::new(&rc_bin)
            .args([
                "/nologo",
                &format!("/fo{}", res_path.display()),
                rc_path.to_string_lossy().as_ref(),
            ])
            .status();
        if matches!(status, Ok(s) if s.success()) && res_path.exists() {
            println!("cargo:rustc-link-arg={}", res_path.display());
        }
    }
}

fn find_msvc_rc() -> Option<String> {
    if let Ok(kit_dir) = env::var("WindowsSdkDir") {
        let bin_dir = Path::new(&kit_dir).join("bin");
        if let Some(found) = search_rc_in_dir(&bin_dir) {
            return Some(found);
        }
    }
    let std_kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if std_kits.exists() {
        if let Some(found) = search_rc_in_dir(std_kits) {
            return Some(found);
        }
    }
    None
}

fn search_rc_in_dir(base: &Path) -> Option<String> {
    let entries = fs::read_dir(base).ok()?;
    let mut dirs: Vec<_> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.reverse();
    for dir in dirs {
        let x64_rc = dir.join("x64").join("rc.exe");
        if x64_rc.exists() {
            return Some(x64_rc.to_string_lossy().to_string());
        }
    }
    let direct = base.join("rc.exe");
    if direct.exists() {
        return Some(direct.to_string_lossy().to_string());
    }
    None
}
