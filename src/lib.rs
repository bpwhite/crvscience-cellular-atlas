#![cfg_attr(not(target_os = "android"), forbid(unsafe_code))]
#![cfg_attr(target_os = "android", deny(unsafe_code))]
#![doc = "CRV Science Cell Atlas v1.7.0 — 32-Lineage 3D Cellular Biology & Embryo Cleavage Atlas."]

pub mod about_page;
#[cfg(target_os = "android")]
pub mod android_entry;
pub mod biology_kb;
pub mod cell_cycle;
pub mod cli;
pub mod codex;
pub mod constants;
pub mod digest;
pub mod embryo;
pub mod fluid;
pub mod gpu_renderer;
pub mod gui;
pub mod guided_tour;
#[cfg(not(target_os = "android"))]
pub mod icon;
pub mod organelles;
pub mod palette;
pub mod persistence;
pub mod physics;
pub mod radial_menu;
pub mod renderer;
pub mod student_bot;
