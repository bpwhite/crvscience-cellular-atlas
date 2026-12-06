//! SQLite WAL save-slot persistence (`rusqlite 0.32`) and cross-platform `CytoSnapshotV1` JSON schema.

use crate::cell_cycle::CellCycleController;
use crate::organelles::{MobileOrganelle, MotorCargoVesicle, VisibilityConfig};
use crate::physics::{BiophysicalParams, IntracellularWorld};
use rusqlite::{params, Connection, Result as SqlResult};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const SNAPSHOT_SCHEMA_VERSION: &str = "cyto_hearth.snapshot.v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CytoSnapshotV1 {
    pub schema: String,
    pub sim_time_s: f64,
    pub step_count: u64,
    pub params: BiophysicalParams,
    pub cycle: CellCycleController,
    pub visibility: VisibilityConfig,
    pub mobile_organelles: Vec<MobileOrganelle>,
    pub motor_vesicles: Vec<MotorCargoVesicle>,
}

impl CytoSnapshotV1 {
    pub fn from_world(world: &IntracellularWorld) -> Self {
        Self {
            schema: SNAPSHOT_SCHEMA_VERSION.to_string(),
            sim_time_s: world.sim_time_s,
            step_count: world.step_count,
            params: world.params.clone(),
            cycle: world.cycle.clone(),
            visibility: world.visibility.clone(),
            mobile_organelles: world.mobile_organelles.clone(),
            motor_vesicles: world.motor_vesicles.clone(),
        }
    }

    pub fn apply_to_world(&self, world: &mut IntracellularWorld) {
        world.sim_time_s = self.sim_time_s;
        world.step_count = self.step_count;
        world.params = self.params.clone();
        world.cycle = self.cycle.clone();
        world.visibility = self.visibility.clone();
        if !self.mobile_organelles.is_empty() {
            world.mobile_organelles = self.mobile_organelles.clone();
        }
        world.refresh_non_ribo_indices();
        if !self.motor_vesicles.is_empty() {
            world.motor_vesicles = self.motor_vesicles.clone();
        }
        world.morphology = world.cycle.evaluate_morphology(
            world.params.cell_type,
            crate::constants::BASELINE_CELL_RADIUS_UM,
            world.params.turgor_pressure_mpa,
        );
        world.morphology.apply_immune_subtype(world.params.immune_subtype);
        world.refresh_non_ribo_indices();
        world.rebuild_microtubule_network();
    }

    pub fn save_json_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(path, json).map_err(|e| e.to_string())
    }

    pub fn load_json_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
        serde_json::from_str(&raw).map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone)]
pub struct SaveSlotMeta {
    pub slot_name: String,
    pub stage_code: String,
    pub sim_time_s: f64,
    pub updated_at_utc: String,
}

pub struct VaultDb {
    conn: Connection,
}

impl VaultDb {
    pub fn open<P: AsRef<Path>>(db_path: P) -> SqlResult<Self> {
        let conn = Connection::open(db_path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS cyto_save_slots (
                slot_name TEXT PRIMARY KEY,
                stage_code TEXT NOT NULL,
                sim_time_s REAL NOT NULL,
                snapshot_json TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
            );",
        )?;
        Ok(Self { conn })
    }

    pub fn save_slot(&self, slot_name: &str, world: &IntracellularWorld) -> Result<(), String> {
        let snap = CytoSnapshotV1::from_world(world);
        let json = serde_json::to_string(&snap).map_err(|e| e.to_string())?;
        let stage_code = world.cycle.current_stage().short_code();
        self.conn
            .execute(
                "INSERT INTO cyto_save_slots (slot_name, stage_code, sim_time_s, snapshot_json, updated_at_utc)
                 VALUES (?1, ?2, ?3, ?4, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
                 ON CONFLICT(slot_name) DO UPDATE SET
                   stage_code = excluded.stage_code,
                   sim_time_s = excluded.sim_time_s,
                   snapshot_json = excluded.snapshot_json,
                   updated_at_utc = excluded.updated_at_utc;",
                params![slot_name, stage_code, world.sim_time_s, json],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn load_slot(&self, slot_name: &str) -> Result<CytoSnapshotV1, String> {
        let raw: String = self
            .conn
            .query_row(
                "SELECT snapshot_json FROM cyto_save_slots WHERE slot_name = ?1",
                params![slot_name],
                |row| row.get(0),
            )
            .map_err(|e| e.to_string())?;
        serde_json::from_str(&raw).map_err(|e| e.to_string())
    }

    pub fn list_slots(&self) -> SqlResult<Vec<SaveSlotMeta>> {
        let mut stmt = self.conn.prepare(
            "SELECT slot_name, stage_code, sim_time_s, updated_at_utc
             FROM cyto_save_slots ORDER BY updated_at_utc DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(SaveSlotMeta {
                slot_name: row.get(0)?,
                stage_code: row.get(1)?,
                sim_time_s: row.get(2)?,
                updated_at_utc: row.get(3)?,
            })
        })?;
        rows.collect()
    }
}
