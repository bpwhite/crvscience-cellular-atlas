//! 7-Lineage Integration Test Suite verifying Apicomplexan (*Toxoplasma gondii* tachyzoite),
//! Ciliate (*Paramecium caudatum*), Mammalian Multipolar Neuron, Protist (*Amoeba proteus*),
//! Fungal Budding Yeast (*S. cerevisiae*), Mesophyll Plant, and Mammalian Animal cells across 39 unique colors.

use cyto_hearth::biology_kb::{study_card_for, ALL_LAB_PROTOCOLS, ALL_QUIZ_QUESTIONS};
use cyto_hearth::cell_cycle::CellCycleStage;
use cyto_hearth::constants::{
    stokes_einstein_d_um2_per_s, AMOEBA_PROTEUS_VOLUMES, APICOMPLEXAN_VOLUMES,
    BUDDING_YEAST_VOLUMES, HEPATOCYTE_TABLE_12_1, MAMMALIAN_NEURON_VOLUMES, PARAMECIUM_VOLUMES,
    PLANT_MESOPHYLL_VOLUMES,
};
use cyto_hearth::organelles::{
    amoeba_dynamic_lobes, amoeba_envelope_sdf_only_lut, amoeba_horizontal_radius_cached,
    apicomplexan_spine_and_radius, cell_envelope_sdf_and_normal, cell_envelope_sdf_only,
    paramecium_radius_at_x_theta, AmoebaRadiusLut, MicrotubuleRole,
};
use cyto_hearth::palette::{CellType, ImmuneCellSubtype, OrganelleKind};
use cyto_hearth::persistence::{CytoSnapshotV1, VaultDb};
use cyto_hearth::physics::{IntracellularWorld, PerformanceProfile};
use cyto_hearth::renderer::{
    assemble_scene_3d, pick_organelle_at_screen_pos, MembraneMeshCache, OrbitCamera3D,
    Scene3DFrame, CELL_PBR_WGSL,
};
use egui::{Pos2, Rect};
use glam::Vec3;

#[test]
fn all_seven_lineage_compartment_fractions_sum_to_100_percent() {
    assert!((HEPATOCYTE_TABLE_12_1.total_pct() - 100.0).abs() < 1e-4);
    assert!((PLANT_MESOPHYLL_VOLUMES.total_pct() - 100.0).abs() < 1e-4);
    assert!((BUDDING_YEAST_VOLUMES.total_pct() - 100.0).abs() < 1e-4);
    assert!((AMOEBA_PROTEUS_VOLUMES.total_pct() - 100.0).abs() < 1e-4);
    assert!((MAMMALIAN_NEURON_VOLUMES.total_pct() - 100.0).abs() < 1e-4);
    assert!((PARAMECIUM_VOLUMES.total_pct() - 100.0).abs() < 1e-4);
    assert!((APICOMPLEXAN_VOLUMES.total_pct() - 100.0).abs() < 1e-4);
}

#[test]
fn unique_semantic_hex_colors_for_all_39_organelles() {
    let mut hexes = std::collections::HashSet::new();
    for kind in OrganelleKind::ALL {
        assert!(
            hexes.insert(kind.hex_rgb()),
            "Duplicate hex color {} on {:?}",
            kind.hex_rgb(),
            kind
        );
    }
    assert_eq!(hexes.len(), 39);
}

#[test]
fn stokes_einstein_diffusivity_scales_inversely_with_viscosity_and_radius() {
    let d_base = stokes_einstein_d_um2_per_s(310.15, 2.0, 0.25, 0.25);
    let d_double_visc = stokes_einstein_d_um2_per_s(310.15, 4.0, 0.25, 0.25);
    let d_double_rad = stokes_einstein_d_um2_per_s(310.15, 2.0, 0.25, 0.50);
    assert!((d_base / d_double_visc - 2.0).abs() < 1e-3);
    assert!((d_base / d_double_rad - 2.0).abs() < 1e-3);
}

#[test]
fn all_seven_lineages_confine_organelles_across_ten_cell_cycle_stages() {
    for ct in CellType::ALL {
        let mut world = IntracellularWorld::new_with_type(7, ct);
        for stage in CellCycleStage::ALL {
            world.set_cell_cycle_stage(stage);
            for _ in 0..8 {
                world.step_physics(0.02);
            }
            assert_eq!(world.cycle.current_stage(), stage);
            for org in &world.mobile_organelles {
                let (sdf, _) = cell_envelope_sdf_and_normal(org.position_um, &world.morphology);
                assert!(
                    sdf <= 0.45,
                    "[{:?}] Organelle {:?} escaped plasma membrane at {:?} (sdf = {})",
                    ct,
                    org.kind,
                    stage,
                    sdf
                );
            }
        }
    }
}

#[test]
fn apicomplexan_has_22_subpellicular_mts_crescent_arch_and_closed_endodyogeny() {
    let mut world = IntracellularWorld::new_with_type(13, CellType::ApicomplexanTachyzoite);
    let spmt_count = world
        .microtubules
        .iter()
        .filter(|t| matches!(t.role, cyto_hearth::organelles::MicrotubuleRole::ApicomplexanSubpellicularMt))
        .count();
    assert_eq!(spmt_count, 22);

    let (mid_y, mid_r) = apicomplexan_spine_and_radius(0.0, &world.morphology);
    let (apical_y, apical_r) = apicomplexan_spine_and_radius(8.5, &world.morphology);
    assert!(mid_y > apical_y, "Crescent tachyzoite spine arches dorsally at mid-body");
    assert!(apical_r < mid_r, "Apical conoid snout tapers narrower than mid-body");

    world.set_cell_cycle_stage(CellCycleStage::Anaphase);
    world.step_physics(0.03);
    assert!((world.morphology.nuclear_envelope_integrity - 1.0).abs() < 1e-4);
    assert!(world.morphology.apicomplexan_bud_growth > 0.35);
    assert!(world.morphology.apicomplexan_apicoplast_split > 0.50);

    let mut para = IntracellularWorld::new_with_type(19, CellType::CiliateParamecium);
    para.step_physics(0.02);
    let r_dorsal = paramecium_radius_at_x_theta(4.0, std::f32::consts::FRAC_PI_2, &para.morphology);
    let r_groove = paramecium_radius_at_x_theta(4.0, -1.25, &para.morphology);
    assert!(r_groove < r_dorsal);
}

#[test]
fn sqlite_wal_and_json_snapshot_roundtrip_apicomplexan_and_paramecium() {
    for ct in [CellType::ApicomplexanTachyzoite, CellType::CiliateParamecium] {
        let mut world = IntracellularWorld::new_with_type(21, ct);
        world.step_physics(0.04);

        let db = VaultDb::open(":memory:").expect("in-memory sqlite");
        db.save_slot("lineage_test", &world).expect("save slot");
        let loaded = db.load_slot("lineage_test").expect("load slot");
        assert_eq!(loaded.params.cell_type, ct);

        let json = serde_json::to_string(&CytoSnapshotV1::from_world(&world)).expect("serialize");
        let decoded: CytoSnapshotV1 = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded.mobile_organelles.len(), world.mobile_organelles.len());
    }
}

#[test]
fn haploid_apicomplexan_vs_diploid_dna_c_values() {
    let mut api = IntracellularWorld::new_with_type(3, CellType::ApicomplexanTachyzoite);
    api.set_cell_cycle_stage(CellCycleStage::G1Growth);
    assert!((api.morphology.dna_c_value - 1.0).abs() < 1e-3);
    api.set_cell_cycle_stage(CellCycleStage::G2Preparation);
    assert!((api.morphology.dna_c_value - 2.0).abs() < 1e-3);
    assert!(api.chromosomes.iter().all(|c| c.replicated));

    let mut animal = IntracellularWorld::new_with_type(3, CellType::AnimalSomatic);
    animal.set_cell_cycle_stage(CellCycleStage::G1Growth);
    assert!((animal.morphology.dna_c_value - 2.0).abs() < 1e-3);
    animal.set_cell_cycle_stage(CellCycleStage::G2Preparation);
    assert!((animal.morphology.dna_c_value - 4.0).abs() < 1e-3);
}

#[test]
fn scalar_sdf_matches_sdf_and_normal_across_all_seven_lineages() {
    let sample_pts = [
        Vec3::ZERO,
        Vec3::new(2.0, 1.0, -1.0),
        Vec3::new(-3.5, -1.2, 2.0),
        Vec3::new(12.0, 8.0, 6.0),
    ];
    for ct in CellType::ALL {
        let world = IntracellularWorld::new_with_type(11, ct);
        for &p in &sample_pts {
            let d_fast = cell_envelope_sdf_only(p, &world.morphology, None);
            let (d_full, n) = cell_envelope_sdf_and_normal(p, &world.morphology);
            assert!(
                (d_fast - d_full).abs() < 1e-4,
                "SDF mismatch on {:?} at {:?}: {} vs {}",
                ct,
                p,
                d_fast,
                d_full
            );
            assert!(n.length() > 0.5);
        }
    }
}

#[test]
fn reynolds_number_scales_monotonically_with_characteristic_cell_length() {
    let mut grid = cyto_hearth::fluid::StokesFluidGrid::new(16, 15.5);
    grid.fluid_mask.fill(1);
    grid.force_density.fill(Vec3::new(0.25, 0.0, 0.0));
    grid.solve_incompressible_stokes(CellType::ApicomplexanTachyzoite, 2.0, 0.26);
    let re_api = grid.reynolds_number;

    grid.solve_incompressible_stokes(CellType::AnimalSomatic, 2.0, 0.26);
    let re_ani = grid.reynolds_number;

    grid.solve_incompressible_stokes(CellType::CiliateParamecium, 2.0, 0.26);
    let re_para = grid.reynolds_number;

    assert!(re_api > 0.0 && re_api < re_ani && re_ani < re_para);
}

#[test]
fn performance_profiles_confine_organelles_and_stay_finite() {
    for profile in PerformanceProfile::ALL {
        for ct in CellType::ALL {
            let mut world = IntracellularWorld::new_with_type(5, ct);
            world.set_performance_profile(profile);
            world.set_cell_cycle_stage(CellCycleStage::Anaphase);
            for _ in 0..10 {
                world.step_physics(0.02);
            }
            assert!(world.fluid.rms_speed_um_s.is_finite());
            assert!(world.fluid.reynolds_number.is_finite());
            for org in &world.mobile_organelles {
                let (sdf, _) = cell_envelope_sdf_and_normal(org.position_um, &world.morphology);
                assert!(sdf <= 0.45);
            }
        }
    }
}

#[test]
fn biology_knowledge_base_cards_labs_and_quizzes_are_complete() {
    for kind in OrganelleKind::ALL {
        for ct in CellType::ALL {
            if kind.present_in(ct) {
                let card = study_card_for(kind, ct);
                assert!(!card.structure.is_empty());
                assert!(!card.function.is_empty());
                assert!(!card.molecular_markers.is_empty());
                assert!(!card.bionumbers.is_empty());
                assert!(!card.citations.is_empty());
            }
        }
    }
    assert_eq!(ALL_LAB_PROTOCOLS.len(), 20);
    for ct in CellType::ALL {
        assert!(
            ALL_QUIZ_QUESTIONS.iter().any(|q| q.cell_type == ct),
            "Missing QuizQuestion for {:?}",
            ct
        );
    }
    for lab in ALL_LAB_PROTOCOLS {
        assert!(!lab.title.is_empty());
        assert!(!lab.objective.is_empty());
        assert!(!lab.observation_prompt.is_empty());
    }
    assert_eq!(ALL_QUIZ_QUESTIONS.len(), 53);
    for q in ALL_QUIZ_QUESTIONS {
        assert!(q.correct_index < 4);
        assert!(!q.prompt.is_empty());
        assert!(!q.explanation.is_empty());
    }
}

#[test]
fn scene_3d_assembly_and_membrane_meshes_cover_all_lineages_and_stages() {
    let mut scene = Scene3DFrame::default();
    let mut mem_cache = MembraneMeshCache::default();
    for ct in CellType::ALL {
        let mut world = IntracellularWorld::new_with_type(17, ct);
        for stage in [
            CellCycleStage::G1Growth,
            CellCycleStage::Metaphase,
            CellCycleStage::Anaphase,
            CellCycleStage::Cytokinesis,
        ] {
            world.set_cell_cycle_stage(stage);
            world.step_physics(0.02);
            assemble_scene_3d(&world, None, &mut scene);
            mem_cache.update_if_needed(&world);

            assert!(!scene.opaque_spheres.is_empty());
            assert!(!scene.opaque_capsules.is_empty());
            if !ct.lacks_endomembrane_organelles()
                && (world.morphology.nuclear_envelope_integrity > 0.25
                    || world.morphology.golgi_fragmentation <= 0.35
                    || ct == CellType::MammalianNeuron)
            {
                assert!(!mem_cache.opaque_vertices.is_empty());
                assert!(!mem_cache.opaque_indices.is_empty());
            }
            assert!(!mem_cache.vertices.is_empty());
            assert!(!mem_cache.indices.is_empty());
            if !cyto_hearth::organelles::active_nuclei_spheres(
                &world.morphology,
                cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM,
            )
            .is_empty()
            {
                assert!(scene.pickables.iter().any(|p| p.kind == OrganelleKind::NucleusEnvelope));
            }
            if !ct.lacks_endomembrane_organelles()
                && (world.morphology.nuclear_envelope_integrity > 0.25
                    || ct == CellType::MammalianNeuron)
            {
                assert!(scene.pickables.iter().any(|p| p.kind == OrganelleKind::RoughEr));
            }
            if !ct.lacks_endomembrane_organelles() {
                assert!(scene.pickables.iter().any(|p| p.kind == OrganelleKind::GolgiApparatus));
            }
            if !ct.is_anucleate() {
                assert!(scene.pickables.iter().any(|p| p.kind == OrganelleKind::ChromatinChromosomes));
            } else {
                assert!(scene.pickables.iter().any(|p| p.kind == OrganelleKind::ActomyosinCortex));
                assert!(scene.pickables.iter().any(|p| p.kind == OrganelleKind::MotorCargoVesicle));
            }
        }
    }
}

#[test]
fn full_scene_picking_finds_non_mobile_organelles_and_wgsl_has_entry_points() {
    let mut world = IntracellularWorld::new_with_type(31, CellType::ApicomplexanTachyzoite);
    world.set_cell_cycle_stage(CellCycleStage::G1Growth);
    let mut scene = Scene3DFrame::default();
    assemble_scene_3d(&world, None, &mut scene);

    let cam = OrbitCamera3D::default();
    let rect = Rect::from_min_size(Pos2::ZERO, egui::Vec2::new(1000.0, 700.0));
    let vp = cam.view_proj_matrix(rect.width() / rect.height());

    let conoid_body = scene
        .pickables
        .iter()
        .find(|p| p.kind == OrganelleKind::ApicalConoidPolarRings)
        .expect("ApicalConoidPolarRings pickable");
    let (screen_pt, _, _) =
        cyto_hearth::renderer::project_point(&vp, rect, conoid_body.center).expect("projected");
    let picked = pick_organelle_at_screen_pos(screen_pt, rect, &scene, &cam).expect("picked");
    assert_eq!(picked.kind, OrganelleKind::ApicalConoidPolarRings);

    for entry in ["vs_instanced", "vs_surface", "fs_main", "vs_blit", "fs_blit"] {
        assert!(CELL_PBR_WGSL.contains(entry), "Missing WGSL entry {entry}");
    }
}

#[test]
fn amoeba_lut_matches_exact_sdf_and_streamlines_stay_inside_all_lineages() {
    let mut amoeba = IntracellularWorld::new_with_type(9, CellType::ProtistAmoebaProteus);
    amoeba.step_physics(0.05);
    let lobes = amoeba_dynamic_lobes(&amoeba.morphology);
    let lut = AmoebaRadiusLut::build(&amoeba.morphology, &lobes);
    for i in 0..64 {
        let phi = -std::f32::consts::PI + (i as f32 / 64.0) * std::f32::consts::TAU;
        let r_exact = amoeba_horizontal_radius_cached(phi, &amoeba.morphology, &lobes);
        let r_lut = lut.sample(phi);
        assert!(
            (r_exact - r_lut).abs() < 0.05,
            "Amoeba LUT drift at phi={phi}: exact={r_exact} vs lut={r_lut}"
        );
        let probe = Vec3::new(phi.cos() * 4.2, 0.2, phi.sin() * 4.2);
        let d_exact = cell_envelope_sdf_only(probe, &amoeba.morphology, Some(&lobes));
        let d_lut = amoeba_envelope_sdf_only_lut(probe, &amoeba.morphology, &lut);
        assert!((d_exact - d_lut).abs() < 0.05);
    }

    for ct in CellType::ALL {
        let mut world = IntracellularWorld::new_with_type(14, ct);
        world.step_physics(0.05);
        let lines = world.fluid.trace_streamlines(&world.streamline_seeds, 14, 0.44);
        for poly in lines {
            for pt in poly {
                assert!(
                    world.fluid.is_fluid_voxel(pt),
                    "[{:?}] Streamline escaped fluid interior at {:?}",
                    ct,
                    pt
                );
            }
        }
    }
}

#[test]
fn cyclin_cdk_and_sac_kinetics_are_physiologically_coupled() {
    use cyto_hearth::cell_cycle::CellCycleController;

    let mut ctrl = CellCycleController::default();
    ctrl.set_stage(CellCycleStage::G1Growth);
    let g1_mol = ctrl.evaluate_molecular_state();
    assert!(g1_mol.cyclin_b_cdk1 < 0.25);
    assert!(g1_mol.cohesin_integrity > 0.90);

    ctrl.set_stage(CellCycleStage::Metaphase);
    let meta_mol = ctrl.evaluate_molecular_state();
    assert!(meta_mol.cyclin_b_cdk1 > 0.70, "MPF peaks at Metaphase");
    assert!(meta_mol.securin > 0.60);

    // Unattached kinetochores (Nocodazole + SAC) lock APC/C inactive and preserve Cohesin
    ctrl.nocodazole_active = true;
    ctrl.enforce_sac_checkpoint = true;
    let sac_mol = CellCycleController::evaluate_molecular_state_at_phi(0.81, false, true);
    assert!(sac_mol.apc_c_cdc20 < 0.10);
    assert!((sac_mol.cohesin_integrity - 1.0).abs() < 1e-4);

    // Satisfying SAC activates APC/C-Cdc20 and degrades Securin/Cohesin in Anaphase
    ctrl.nocodazole_active = false;
    ctrl.set_stage(CellCycleStage::Anaphase);
    let ana_mol = ctrl.evaluate_molecular_state();
    assert!(ana_mol.apc_c_cdc20 > 0.70);
    assert!(ana_mol.cohesin_integrity < 0.25);
    assert!(ana_mol.cyclin_b_cdk1 < 0.30);
}

#[test]
fn cccp_uncoupler_and_low_atp_drive_bioenergetic_equilibration() {
    let mut world = IntracellularWorld::new_with_type(12, CellType::AnimalSomatic);
    for _ in 0..40 {
        world.step_physics(0.05);
    }
    assert!(world.mean_mito_delta_psi_mv > 140.0);
    assert!(world.mean_lysosome_ph < 5.0);

    // CCCP collapses mitochondrial proton-motive force
    world.params.cccp_uncoupler_active = true;
    for _ in 0..80 {
        world.step_physics(0.05);
    }
    assert!(world.mean_mito_delta_psi_mv < 40.0);
    assert!(world.mean_mito_matrix_ph < 7.40);

    // ATP depletion blocks V-ATPase H+ pumping, alkalinizing lysosomes
    world.params.atp_mm = 0.05;
    for _ in 0..100 {
        world.step_physics(0.05);
    }
    assert!(world.mean_lysosome_ph > 6.0);
    assert!(!world.history_delta_psi_mv.is_empty());
    assert!(!world.history_lysosome_ph.is_empty());
}

#[test]
fn plant_plasmolysis_shrinks_protoplast_and_generates_hechtian_strands() {
    let mut world = IntracellularWorld::new_with_type(29, CellType::PlantParenchyma);
    world.params.turgor_pressure_mpa = 0.68;
    world.step_physics(0.02);
    let turgid_scale = world.morphology.protoplast_turgor_scale;
    assert!((turgid_scale - 1.0).abs() < 1e-3);

    world.params.turgor_pressure_mpa = 0.08;
    for _ in 0..48 {
        world.step_physics(0.05);
    }
    let plasmolyzed_scale = world.morphology.protoplast_turgor_scale;
    assert!(plasmolyzed_scale < 0.88);
    for org in &world.mobile_organelles {
        let sdf = cell_envelope_sdf_only(org.position_um, &world.morphology, None);
        assert!(
            sdf <= 0.05,
            "Plasmolyzed plant {:?} escaped protoplast SDF at {:?}: sdf={sdf}",
            org.kind,
            org.position_um
        );
    }
    for trk in &world.microtubules {
        if trk.role == MicrotubuleRole::PlantCorticalHoop {
            for pt in [trk.p0_minus, trk.sample_point_and_tangent(0.5).0, trk.p3_plus] {
                let sdf = cell_envelope_sdf_only(pt, &world.morphology, None);
                assert!(
                    sdf <= 0.15,
                    "Plasmolyzed plant cortical hoop escaped protoplast SDF at {pt:?}: sdf={sdf}"
                );
            }
        }
    }

    let mut scene = Scene3DFrame::default();
    let mut mem_cache = MembraneMeshCache::default();
    assemble_scene_3d(&world, None, &mut scene);
    mem_cache.update_if_needed(&world);
    assert!(!mem_cache.vertices.is_empty());
    assert!(scene.callouts.iter().any(|c| c.label == "Hechtian Strands"));

    // Plant Phragmoplast Cytokinesis partitions two distal daughter vacuoles disjoint from daughter nuclei
    world.params.turgor_pressure_mpa = 0.68;
    world.set_cell_cycle_stage(CellCycleStage::Cytokinesis);
    for _ in 0..8 {
        world.step_physics(0.05);
    }
    let plant_nucs = cyto_hearth::organelles::active_nuclei_spheres(
        &world.morphology,
        cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM,
    );
    let plant_vacs = cyto_hearth::organelles::active_plant_vacuoles(&world.morphology);
    assert_eq!(plant_nucs.len(), 2);
    assert_eq!(plant_vacs.len(), 2);
    for &(vc, vr) in &plant_vacs {
        let vac_sdf = cell_envelope_sdf_only(vc, &world.morphology, None);
        assert!(vac_sdf < -1.0, "Split plant vacuole center outside protoplast: sdf={vac_sdf}");
        for &(nc, nr) in &plant_nucs {
            let norm_d = ((nc - vc) / (vr + Vec3::splat(nr))).length();
            assert!(
                norm_d > 1.0,
                "Split plant vacuole at {vc:?} overlaps daughter nucleus at {nc:?} (norm_d={norm_d})"
            );
        }
    }
}

#[test]
fn telemetry_csv_export_and_sparse_fluid_solver_stay_accurate() {
    for ct in [CellType::ProtistAmoebaProteus, CellType::AnimalSomatic] {
        let mut world = IntracellularWorld::new_with_type(15, ct);
        for _ in 0..30 {
            world.step_physics(0.05);
        }
        assert!(world.fluid.rms_speed_um_s.is_finite() && world.fluid.rms_speed_um_s > 0.0);
        assert!(world.fluid.reynolds_number.is_finite() && world.fluid.reynolds_number > 0.0);
        let csv = world.export_telemetry_csv_string();
        let mut lines = csv.lines();
        assert_eq!(
            lines.next(),
            Some("time_s,mito_delta_psi_mv,lysosome_ph,cyclin_b_cdk1,apc_c_cdc20")
        );
        let first_row = lines.next().expect("at least one CSV row");
        assert_eq!(first_row.split(',').count(), 5);
    }
}

#[test]
fn yeast_actin_cables_and_plant_hoops_avoid_nucleus_and_vacuole_cores() {
    use cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM;
    use cyto_hearth::organelles::{active_nuclei_spheres, MicrotubuleRole};

    let mut yeast = IntracellularWorld::new_with_type(8, CellType::FungalBuddingYeast);
    yeast.set_cell_cycle_stage(CellCycleStage::G2Preparation);
    let nuc = active_nuclei_spheres(&yeast.morphology, BASELINE_NUCLEUS_RADIUS_UM)[0];
    let cables: Vec<_> = yeast
        .microtubules
        .iter()
        .filter(|t| t.role == MicrotubuleRole::YeastForminActinCable)
        .collect();
    assert_eq!(cables.len(), 16);
    for t in cables {
        let (mid, _) = t.sample_point_and_tangent(0.45);
        assert!(
            mid.distance(nuc.0) > 2.6,
            "Yeast actin cable midpoint sliced nucleus at {:?}",
            mid
        );
    }

    let mut plant = IntracellularWorld::new_with_type(8, CellType::PlantParenchyma);
    plant.set_cell_cycle_stage(CellCycleStage::G1Growth);
    let hoops: Vec<_> = plant
        .microtubules
        .iter()
        .filter(|t| t.role == MicrotubuleRole::PlantCorticalHoop)
        .collect();
    assert!(!hoops.is_empty());
    for t in hoops {
        let (mid, _) = t.sample_point_and_tangent(0.5);
        let r_yz = (mid.y * mid.y + mid.z * mid.z).sqrt();
        assert!(
            r_yz > 5.5 || mid.x.abs() > 7.0,
            "Plant cortical hoop dipped inside Central Vacuole at {:?}",
            mid
        );
    }
}

#[test]
fn dynamic_atp_homeostasis_cascades_cccp_to_atp_drop_and_lysosomal_alkalinization() {
    let mut world = IntracellularWorld::new_with_type(17, CellType::AnimalSomatic);
    world.params.dynamic_atp_homeostasis = true;
    for _ in 0..40 {
        world.step_physics(0.05);
    }
    assert!(world.params.atp_mm > 1.5, "Healthy respiring ATP should stay > 1.5 mM");
    assert!(world.mean_lysosome_ph < 5.2);

    world.params.cccp_uncoupler_active = true;
    for _ in 0..240 {
        world.step_physics(0.05);
    }
    assert!(
        world.mean_mito_delta_psi_mv < 40.0,
        "CCCP should collapse Delta Psi_m (got {})",
        world.mean_mito_delta_psi_mv
    );
    assert!(
        world.params.atp_mm < 0.50,
        "Uncoupled OXPHOS under Auto-ATP homeostasis should deplete [ATP] (got {})",
        world.params.atp_mm
    );
    assert!(
        world.mean_lysosome_ph > 5.8,
        "ATP crash should alkalinize V-ATPase lysosomes (got {})",
        world.mean_lysosome_ph
    );
}

#[test]
fn cached_amoeba_lut_and_z_slice_mode_preserve_invariants() {
    use cyto_hearth::organelles::CutawayMode;

    let mut amoeba = IntracellularWorld::new_with_type(25, CellType::ProtistAmoebaProteus);
    amoeba.visibility.cutaway_mode = CutawayMode::InteractiveZSlice;
    amoeba.visibility.slice_z_um = -0.75;
    for _ in 0..40 {
        amoeba.step_physics(0.05);
    }
    for org in &amoeba.mobile_organelles {
        let (sdf, _) = cell_envelope_sdf_and_normal(org.position_um, &amoeba.morphology);
        assert!(sdf <= 0.45);
    }

    let json = serde_json::to_string(&CytoSnapshotV1::from_world(&amoeba)).expect("serialize");
    let decoded: CytoSnapshotV1 = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded.visibility.cutaway_mode, CutawayMode::InteractiveZSlice);
    assert!((decoded.visibility.slice_z_um + 0.75).abs() < 1e-4);
}

#[test]
fn streamline_cache_tracks_fluid_field_version_and_reuses_buffers() {
    use cyto_hearth::renderer::StreamlineCache;

    let mut world = IntracellularWorld::new_with_type(11, CellType::AnimalSomatic);
    for _ in 0..12 {
        world.step_physics(0.05);
    }
    let v0 = world.fluid.field_version;
    assert!(v0 > 0);

    let mut cache = StreamlineCache::default();
    cache.update_if_needed(&world);
    let len0 = cache.active_lines().len();
    assert!(len0 > 0);
    let first0 = cache.active_lines()[0][0];

    // Calling update without stepping reuses the cached polylines identically
    cache.update_if_needed(&world);
    assert_eq!(cache.active_lines().len(), len0);
    assert_eq!(cache.active_lines()[0][0], first0);

    for _ in 0..4 {
        world.step_physics(0.05);
    }
    assert!(world.fluid.field_version > v0);
    cache.update_if_needed(&world);
    assert!(!cache.active_lines().is_empty());
    assert!(cache.active_lines()[0][0].is_finite());
}

#[test]
fn mitotic_sac_corona_yeast_spb_and_endodyogeny_daughter_buds_render() {
    let mut animal = IntracellularWorld::new_with_type(19, CellType::AnimalSomatic);
    animal.set_cell_cycle_stage(CellCycleStage::Metaphase);
    animal.cycle.enforce_sac_checkpoint = true;
    animal.cycle.nocodazole_active = false;
    let mut attached_scene = Scene3DFrame::default();
    assemble_scene_3d(&animal, None, &mut attached_scene);
    let attached_trans = attached_scene.translucent_spheres.len();
    assert!(!attached_scene.opaque_tori.is_empty());

    animal.cycle.nocodazole_active = true;
    let mut sac_scene = Scene3DFrame::default();
    assemble_scene_3d(&animal, None, &mut sac_scene);
    assert!(
        sac_scene.translucent_spheres.len() > attached_trans,
        "SAC arrest should emit outer kinetochore corona halos"
    );

    let mut yeast = IntracellularWorld::new_with_type(21, CellType::FungalBuddingYeast);
    yeast.set_cell_cycle_stage(CellCycleStage::Anaphase);
    let mut yeast_scene = Scene3DFrame::default();
    assemble_scene_3d(&yeast, None, &mut yeast_scene);
    assert!(!yeast_scene.opaque_tori.is_empty());

    let mut toxg = IntracellularWorld::new_with_type(23, CellType::ApicomplexanTachyzoite);
    toxg.set_cell_cycle_stage(CellCycleStage::Anaphase);
    let mut api_scene = Scene3DFrame::default();
    assemble_scene_3d(&toxg, None, &mut api_scene);
    assert!(
        api_scene.opaque_tori.len() >= 3,
        "Endodyogeny Anaphase should emit APR, MORN1 centrocone, and twin nascent daughter APR tori"
    );
}

#[test]
fn switching_cell_types_in_place_refreshes_non_ribo_indices_and_steps_safely() {
    let mut world = IntracellularWorld::new_with_type(42, CellType::FungalBuddingYeast);
    for ct in [
        CellType::ApicomplexanTachyzoite,
        CellType::CiliateParamecium,
        CellType::ProtistAmoebaProteus,
        CellType::AnimalSomatic,
        CellType::AnimalMeiosis,
        CellType::PlantParenchyma,
        CellType::MammalianNeuron,
        CellType::FungalBuddingYeast,
        CellType::ImmuneLeukocyte,
        CellType::ApicomplexanTachyzoite,
    ] {
        world.set_cell_type(ct);
        for _ in 0..10 {
            world.step_physics(0.05);
        }
        assert!(!world.mobile_organelles.is_empty());
    }
}

#[test]
fn scalar_sdf_fast_path_preserves_confinement_and_lab_report_markdown_exports() {
    for prof in [PerformanceProfile::AndroidBalanced, PerformanceProfile::DesktopHigh] {
        for ct in CellType::ALL {
            let mut world = IntracellularWorld::new_with_type(31, ct);
            world.set_performance_profile(prof);
            for _ in 0..40 {
                world.step_physics(0.05);
            }
            for org in &world.mobile_organelles {
                assert!(org.position_um.is_finite() && org.velocity_um_s.is_finite());
                let (sdf, _) = cell_envelope_sdf_and_normal(org.position_um, &world.morphology);
                assert!(
                    sdf <= 0.45,
                    "Organelle slipped out in {:?}/{:?}: sdf={}",
                    prof,
                    ct,
                    sdf
                );
            }
        }
    }

    let mut report_world = IntracellularWorld::new_with_type(17, CellType::AnimalSomatic);
    report_world.step_physics(0.05);
    let md = report_world.export_lab_report_markdown(
        Some("9. Cryo-ET Z-Slice & Auto-ATP Homeostasis"),
        &[("Enable CCCP", true), ("Sweep Z-Slice", false)],
        15,
        18,
    );
    assert!(md.contains("# CRV Science Cell Atlas"));
    assert!(md.contains("- [x] Enable CCCP"));
    assert!(md.contains("- [ ] Sweep Z-Slice"));
    assert!(md.contains("15 / 18"));
    assert!(md.contains("Delta Psi_m"));
    assert!(md.contains("Peclet"));
}

#[test]
fn all_seven_lineages_keep_nuclei_endomembranes_rings_and_organelles_inside_envelope() {
    use cyto_hearth::organelles::{
        active_nuclei_spheres, amoeba_horizontal_radius, amoeba_vertical_half_heights,
    };

    let mut scene = Scene3DFrame::default();
    let mut mem_cache = MembraneMeshCache::default();

    for ct in CellType::ALL {
        let mut world = IntracellularWorld::new_with_type(17, ct);
        for stage in CellCycleStage::ALL {
            world.set_cell_cycle_stage(stage);
            for _ in 0..8 {
                world.step_physics(0.05);
            }
            assemble_scene_3d(&world, None, &mut scene);
            mem_cache.update_if_needed(&world);

            let m = &world.morphology;
            let lobes = if ct == CellType::ProtistAmoebaProteus {
                Some(amoeba_dynamic_lobes(m))
            } else {
                None
            };
            let lobes_ref = lobes.as_ref();

            // 1. All rendered nucleus surface poles stay inside cell envelope
            let nuclei =
                active_nuclei_spheres(m, cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM);
            if ct == CellType::ProtistAmoebaProteus && stage == CellCycleStage::Cytokinesis {
                assert_eq!(nuclei.len(), 2, "Amoeba Cytokinesis must emit 2 daughter nuclei");
            }
            for &(nuc_c, nuc_r) in &nuclei {
                let scale = if ct == CellType::ProtistAmoebaProteus {
                    let r_xz = (nuc_c.x * nuc_c.x + nuc_c.z * nuc_c.z).sqrt();
                    let r_max = amoeba_horizontal_radius(nuc_c.z.atan2(nuc_c.x), m).max(2.0);
                    let u = (r_xz / r_max).clamp(0.0, 0.92);
                    let (h_top, h_bot) = amoeba_vertical_half_heights(u, m);
                    let prof = (1.0 - u.powf(2.6)).max(0.05).sqrt();
                    let y_avail = (0.5 * (h_top + h_bot) * prof).max(0.45);
                    let flat_factor =
                        0.50 * (1.0 - m.amoeba_division_sphere) + 0.95 * m.amoeba_division_sphere;
                    let horiz_r = (nuc_r * (1.15 - 0.15 * m.amoeba_division_sphere))
                        .min((r_max - r_xz - 0.35).max(0.65));
                    let vert_r = (nuc_r * flat_factor).min(y_avail * 0.78);
                    Vec3::new(horiz_r, vert_r, horiz_r)
                } else if ct == CellType::CiliateParamecium {
                    let sx = nuc_r * (1.28 + 0.55 * m.paramecium_mac_elongation);
                    let capped_x = if m.twin_daughter_nuclei { sx.min(2.6) } else { sx };
                    Vec3::new(capped_x, nuc_r * 0.78, nuc_r * 0.85)
                } else if ct == CellType::SkeletalMyocyte {
                    Vec3::new(nuc_r * 1.35, nuc_r * 0.65, nuc_r * 0.90)
                } else {
                    Vec3::splat(nuc_r)
                };
                for offset in [
                    Vec3::new(scale.x, 0.0, 0.0),
                    Vec3::new(-scale.x, 0.0, 0.0),
                    Vec3::new(0.0, scale.y, 0.0),
                    Vec3::new(0.0, -scale.y, 0.0),
                    Vec3::new(0.0, 0.0, scale.z),
                    Vec3::new(0.0, 0.0, -scale.z),
                ] {
                    let sdf = cell_envelope_sdf_only(nuc_c + offset, m, lobes_ref);
                    assert!(
                        sdf <= 0.12,
                        "Nucleus pole {:?} clipped outside {:?}/{:?}: sdf={}",
                        nuc_c + offset,
                        ct,
                        stage,
                        sdf
                    );
                }
            }

            // 2. All sculpted Rough ER & Golgi mesh vertices stay inside cell envelope
            for v in mem_cache.opaque_vertices.iter() {
                let p = Vec3::from_array(v.pos);
                let sdf = cell_envelope_sdf_only(p, m, lobes_ref);
                assert!(
                    sdf <= 0.20,
                    "Endomembrane vertex {:?} clipped outside {:?}/{:?}: sdf={}",
                    p,
                    ct,
                    stage,
                    sdf
                );
            }

            // 3. Mobile organelles maintain margin inside envelope
            for org in &world.mobile_organelles {
                let sdf = cell_envelope_sdf_only(org.position_um, m, lobes_ref);
                let limit = -(org.radius_um * 0.80).min(0.45);
                assert!(
                    sdf <= limit + 0.22,
                    "Organelle {:?} in {:?}/{:?} too close/outside membrane: sdf={} (limit={})",
                    org.kind,
                    ct,
                    stage,
                    sdf,
                    limit
                );
            }
        }
    }

    // 4. Amoeba Cytokinesis contractile ring capsules stay inside envelope
    let mut amoeba = IntracellularWorld::new_with_type(17, CellType::ProtistAmoebaProteus);
    amoeba.set_cell_cycle_stage(CellCycleStage::Cytokinesis);
    for _ in 0..8 {
        amoeba.step_physics(0.05);
    }
    assemble_scene_3d(&amoeba, None, &mut scene);
    let act_col = OrganelleKind::ActomyosinCortex.rgba_f32();
    let lobes = amoeba_dynamic_lobes(&amoeba.morphology);
    for inst in &scene.opaque_capsules {
        if (inst.base_color[0] - act_col[0]).abs() < 1e-4
            && (inst.base_color[1] - act_col[1]).abs() < 1e-4
        {
            let center = Vec3::new(
                inst.model_cols[3][0],
                inst.model_cols[3][1],
                inst.model_cols[3][2],
            );
            let sdf = cell_envelope_sdf_only(center, &amoeba.morphology, Some(&lobes));
            assert!(
                sdf <= 0.15,
                "Amoeba contractile ring segment clipped outside at {:?}: sdf={}",
                center,
                sdf
            );
        }
    }
}

#[test]
fn lut_fast_clamp_spindle_confinement_and_3d_selection_highlight() {
    use cyto_hearth::organelles::clamp_point_inside_cell_fast;

    let mut amoeba = IntracellularWorld::new_with_type(17, CellType::ProtistAmoebaProteus);
    let lut = amoeba
        .amoeba_lut()
        .expect("Amoeba LUT should be warmed immediately after construction");
    let lobes = amoeba_dynamic_lobes(&amoeba.morphology);
    let clamped = clamp_point_inside_cell_fast(
        Vec3::new(15.0, 4.0, 0.0),
        &amoeba.morphology,
        Some(&lobes),
        Some(lut),
        0.18,
    );
    let clamped_sdf = amoeba_envelope_sdf_only_lut(clamped, &amoeba.morphology, lut);
    assert!(
        clamped_sdf <= -0.17,
        "clamp_point_inside_cell_fast failed: sdf={}",
        clamped_sdf
    );

    for stage in [CellCycleStage::Telophase, CellCycleStage::Cytokinesis] {
        amoeba.set_cell_cycle_stage(stage);
        for _ in 0..8 {
            amoeba.step_physics(0.05);
        }
        let stage_lobes = amoeba_dynamic_lobes(&amoeba.morphology);
        for trk in &amoeba.microtubules {
            for pt in [trk.p0_minus, trk.p3_plus] {
                let d = cell_envelope_sdf_only(pt, &amoeba.morphology, Some(&stage_lobes));
                assert!(
                    d <= 0.15,
                    "Amoeba {:?} MT endpoint {:?} slipped outside: sdf={}",
                    stage,
                    pt,
                    d
                );
            }
        }
    }

    let animal = IntracellularWorld::new_with_type(17, CellType::AnimalSomatic);
    let mut base_scene = Scene3DFrame::default();
    assemble_scene_3d(&animal, None, &mut base_scene);
    let mut sel_scene = Scene3DFrame::default();
    assemble_scene_3d(&animal, Some(OrganelleKind::Mitochondrion), &mut sel_scene);

    let avg_fresnel = |s: &Scene3DFrame| -> f32 {
        let sum: f32 = s.opaque_mitos.iter().map(|i| i.mat_params[2]).sum();
        sum / s.opaque_mitos.len().max(1) as f32
    };
    assert!(
        avg_fresnel(&sel_scene) > avg_fresnel(&base_scene) + 0.1,
        "Selecting Mitochondrion should boost Fresnel rim intensity"
    );
}

#[test]
fn movement_phase_precedes_g0_and_simulates_all_eight_lineages() {
    assert_eq!(CellCycleStage::ALL[0], CellCycleStage::Environment);
    assert_eq!(CellCycleStage::ALL[1], CellCycleStage::Movement);
    assert_eq!(CellCycleStage::ALL[2], CellCycleStage::G0Quiescence);

    let mut scene = Scene3DFrame::default();
    for ct in CellType::ALL {
        let mut world = IntracellularWorld::new_with_type(17, ct);
        world.set_cell_cycle_stage(CellCycleStage::Movement);
        assert_eq!(world.cycle.current_stage(), CellCycleStage::Movement);
        assert!(world.morphology.motility_active);
        for _ in 0..10 {
            world.step_physics(0.05);
        }
        assert_eq!(world.cycle.current_stage(), CellCycleStage::Movement);

        let (label, speed_um_s) = world.motility_summary();
        assert!(!label.is_empty());
        if matches!(ct, CellType::PlantParenchyma | CellType::PlantGuardCell) {
            assert_eq!(speed_um_s, 0.0, "Walled plant cell whole-cell translation is sessile");
        } else {
            assert!(speed_um_s > 0.0, "{ct:?} should report positive G0 motility speed");
        }

        world.set_cell_cycle_stage(CellCycleStage::Movement);
        assemble_scene_3d(&world, None, &mut scene);
        assert!(
            scene.total_gpu_instances() > 40,
            "{ct:?} Movement scene should emit geometry + motility cues"
        );
    }

    let mut blocked = IntracellularWorld::new_with_type(17, CellType::AnimalMeiosis);
    blocked.set_cell_cycle_stage(CellCycleStage::Movement);
    blocked.cycle.furrow_inhibitor_active = true;
    blocked.step_physics(0.02);
    assert_eq!(blocked.motility_summary().1, 0.0);
    assert_eq!(blocked.movement_camera_sway().0, Vec3::ZERO);
}

#[test]
fn animal_meiosis_bivalents_reductional_anaphase_and_four_haploid_nuclei() {
    use cyto_hearth::organelles::active_nuclei_spheres;

    let mut world = IntracellularWorld::new_with_type(19, CellType::AnimalMeiosis);
    assert_eq!(world.chromosomes.len(), 12);

    world.set_cell_cycle_stage(CellCycleStage::G1Growth);
    assert!((world.morphology.dna_c_value - 2.0).abs() < 1e-3);

    world.set_cell_cycle_stage(CellCycleStage::Prophase);
    world.params.turgor_pressure_mpa = 0.80;
    world.step_physics(0.02);
    assert!(world.morphology.meiosis_synapsis > 0.5);
    assert!(world.morphology.meiosis_crossover_rate > 0.75);

    world.set_cell_cycle_stage(CellCycleStage::Metaphase);
    world.step_physics(0.02);
    assert!((world.morphology.dna_c_value - 4.0).abs() < 1e-3);

    world.set_cell_cycle_stage(CellCycleStage::Telophase);
    world.step_physics(0.02);
    assert!((world.morphology.dna_c_value - 2.0).abs() < 1e-3);
    assert!(world.morphology.meiosis_ii_progress > 0.1);
    assert!(world.microtubules.len() >= 24);

    world.set_cell_cycle_stage(CellCycleStage::Cytokinesis);
    for _ in 0..8 {
        world.step_physics(0.05);
    }
    assert!((world.morphology.dna_c_value - 1.0).abs() < 1e-3);
    let nuclei = active_nuclei_spheres(
        &world.morphology,
        cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM,
    );
    assert_eq!(
        nuclei.len(),
        4,
        "AnimalMeiosis Cytokinesis II must emit 4 haploid daughter nuclei"
    );

    let mut scene = Scene3DFrame::default();
    let mut mem = MembraneMeshCache::default();
    assemble_scene_3d(&world, None, &mut scene);
    mem.update_if_needed(&world);
    for v in mem.opaque_vertices.iter() {
        let p = Vec3::from_array(v.pos);
        let d = cell_envelope_sdf_only(p, &world.morphology, None);
        assert!(d <= 0.15, "AnimalMeiosis endomembrane clipped outside tetrad at {p:?}: sdf={d}");
    }
}

#[test]
fn immune_differentiation_tree_and_all_fifteen_subtypes_confine_and_render() {
    assert_eq!(ImmuneCellSubtype::ALL.len(), 15);
    assert_eq!(ImmuneCellSubtype::HscStemProgenitor.parent(), None);
    for st in ImmuneCellSubtype::ALL {
        let path = st.ancestry_path();
        assert_eq!(
            path.first().copied(),
            Some(ImmuneCellSubtype::HscStemProgenitor),
            "Every immune lineage must root at HSC: {st:?}"
        );
        assert_eq!(path.last().copied(), Some(st));
        assert!(!st.cd_markers().is_empty());
        assert!(!st.transcription_factors().is_empty());

        for &child in st.children() {
            assert_eq!(child.parent(), Some(st));
            assert_eq!(child.tier(), st.tier() + 1);
        }

        let mut world = IntracellularWorld::new_with_type(42, CellType::ImmuneLeukocyte);
        world.set_immune_subtype(st);
        world.set_cell_cycle_stage(if st.tier() == 3 {
            CellCycleStage::Movement
        } else {
            CellCycleStage::G1Growth
        });
        for _ in 0..8 {
            world.step_physics(0.02);
        }
        let mut scene = Scene3DFrame::default();
        let mut mem = MembraneMeshCache::default();
        assemble_scene_3d(&world, None, &mut scene);
        mem.update_if_needed(&world);
        assert!(!scene.opaque_spheres.is_empty(), "Missing spheres for {st:?}");
        for v in mem.opaque_vertices.iter() {
            let p = Vec3::from_array(v.pos);
            let d = cell_envelope_sdf_only(p, &world.morphology, None);
            assert!(
                d <= 0.25,
                "Immune subtype {st:?} endomembrane outside membrane at {p:?}: sdf={d}"
            );
        }
        let nuclei = cyto_hearth::organelles::active_nuclei_spheres(
            &world.morphology,
            cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM,
        );
        let expected_lobes = match st {
            ImmuneCellSubtype::Neutrophil => 4,
            ImmuneCellSubtype::MonocyteProgenitor | ImmuneCellSubtype::GranulocyteProgenitor => 2,
            _ => 1,
        };
        assert_eq!(nuclei.len(), expected_lobes, "Unexpected lobe count for {st:?}");
    }
}

#[test]
fn plant_organelles_stay_outside_rounded_box_vacuole_and_immune_chemokines_are_extracellular() {
    use cyto_hearth::organelles::{active_plant_vacuoles, vacuole_sdf_and_normal};

    for (stage, turgor, steps) in [
        (CellCycleStage::G1Growth, 0.68, 8),
        (CellCycleStage::G1Growth, 0.08, 48),
        (CellCycleStage::Cytokinesis, 0.68, 8),
    ] {
        let mut plant = IntracellularWorld::new_with_type(42, CellType::PlantParenchyma);
        plant.params.turgor_pressure_mpa = turgor;
        plant.set_cell_cycle_stage(stage);
        for _ in 0..steps {
            plant.step_physics(0.05);
        }
        let vacs = active_plant_vacuoles(&plant.morphology);
        assert!(!vacs.is_empty());
        for org in &plant.mobile_organelles {
            for &(vc, vr) in &vacs {
                let (v_sdf, _) = vacuole_sdf_and_normal(org.position_um, vc, vr, &plant.morphology);
                assert!(
                    v_sdf >= 0.05,
                    "Plant {:?} organelle {:?} clipped inside CentralVacuole at {:?} (turgor={turgor}, v_sdf={v_sdf})",
                    stage,
                    org.kind,
                    org.position_um
                );
            }
        }
    }

    let mut dc = IntracellularWorld::new_with_type(42, CellType::ImmuneLeukocyte);
    dc.set_immune_subtype(ImmuneCellSubtype::DendriticCell);
    dc.set_cell_cycle_stage(CellCycleStage::Movement);
    dc.step_physics(0.05);
    let mut scene = Scene3DFrame::default();
    assemble_scene_3d(&dc, None, &mut scene);
    for inst in &scene.opaque_spheres {
        // Extracellular chemokine cues use [0.34, 0.92, 0.72, 1.0]
        if (inst.base_color[0] - 0.34).abs() < 1e-3
            && (inst.base_color[1] - 0.92).abs() < 1e-3
            && (inst.base_color[2] - 0.72).abs() < 1e-3
        {
            let p = Vec3::new(
                inst.model_cols[3][0],
                inst.model_cols[3][1],
                inst.model_cols[3][2],
            );
            let sdf = cell_envelope_sdf_only(p, &dc.morphology, None);
            assert!(
                sdf > 0.25,
                "Extracellular chemokine cue entered DendriticCell cytoplasm at {p:?}: sdf={sdf}"
            );
        }
    }
}

#[test]
fn polar_surface_normals_point_outward_without_y_fallback_and_dendritic_veils_render() {
    let mut animal = IntracellularWorld::new_with_type(42, CellType::AnimalSomatic);
    animal.set_cell_cycle_stage(CellCycleStage::G1Growth);
    let mut mem = MembraneMeshCache::default();
    mem.update_if_needed(&animal);

    let hx = animal.morphology.half_axis_x_um;
    let left_poles: Vec<_> = mem
        .vertices
        .iter()
        .filter(|v| v.pos[0] <= -hx + 0.02 && v.pos[1].hypot(v.pos[2]) < 0.05)
        .collect();
    let right_poles: Vec<_> = mem
        .vertices
        .iter()
        .filter(|v| v.pos[0] >= hx - 0.02 && v.pos[1].hypot(v.pos[2]) < 0.05)
        .collect();
    assert!(!left_poles.is_empty(), "Expected left pole vertices on plasma membrane");
    assert!(!right_poles.is_empty(), "Expected right pole vertices on plasma membrane");
    for v in left_poles {
        assert!(
            v.normal[0] < -0.95 && v.normal[1].abs() < 0.10,
            "Left pole normal should point along -X, got {:?}",
            v.normal
        );
    }
    for v in right_poles {
        assert!(
            v.normal[0] > 0.95 && v.normal[1].abs() < 0.10,
            "Right pole normal should point along +X, got {:?}",
            v.normal
        );
    }

    let mut dc = IntracellularWorld::new_with_type(42, CellType::ImmuneLeukocyte);
    dc.set_immune_subtype(ImmuneCellSubtype::DendriticCell);
    dc.set_cell_cycle_stage(CellCycleStage::Movement);
    dc.step_physics(0.05);
    let mut scene = Scene3DFrame::default();
    assemble_scene_3d(&dc, None, &mut scene);
    assert!(
        !scene.translucent_spheres.is_empty(),
        "DendriticCell should emit translucent membrane veil sheets across Y-forks"
    );
}

#[test]
fn meiosis_tetrad_mesh_matches_sdf_and_stage_transition_confines_organelles() {
    let mut meiosis = IntracellularWorld::new_with_type(42, CellType::AnimalMeiosis);
    meiosis.params.turgor_pressure_mpa = 0.75;
    meiosis.set_cell_cycle_stage(CellCycleStage::Cytokinesis);

    for org in &meiosis.mobile_organelles {
        let sdf = cell_envelope_sdf_only(org.position_um, &meiosis.morphology, None);
        assert!(
            sdf < -0.10,
            "AnimalMeiosis Cytokinesis organelle {:?} escaped envelope immediately after stage switch: sdf={sdf}",
            org.kind
        );
    }
    for mv in &meiosis.motor_vesicles {
        let sdf = cell_envelope_sdf_only(mv.position_um, &meiosis.morphology, None);
        assert!(
            sdf < -0.10,
            "AnimalMeiosis Cytokinesis motor vesicle {} escaped envelope: sdf={sdf}",
            mv.id
        );
    }

    let mut mem = MembraneMeshCache::default();
    mem.update_if_needed(&meiosis);
    assert!(!mem.vertices.is_empty());
    for v in mem.vertices.iter() {
        let p = Vec3::from_array(v.pos);
        let sdf = cell_envelope_sdf_only(p, &meiosis.morphology, None);
        assert!(
            sdf.abs() < 0.03,
            "AnimalMeiosis tetrad membrane vertex at {p:?} deviated from SDF zero-isosurface: sdf={sdf}"
        );
    }

    // Also verify early connected tetrad regime (meiosis_tetrad_split ~ 0.22)
    meiosis.cycle.phi = 0.92;
    meiosis.morphology = meiosis.cycle.evaluate_morphology(
        CellType::AnimalMeiosis,
        cyto_hearth::constants::BASELINE_CELL_RADIUS_UM,
        0.75,
    );
    mem.update_if_needed(&meiosis);
    for v in mem.vertices.iter() {
        let p = Vec3::from_array(v.pos);
        let sdf = cell_envelope_sdf_only(p, &meiosis.morphology, None);
        assert!(
            sdf.abs() < 0.03,
            "Connected Meiosis tetrad vertex at {p:?} deviated from SDF: sdf={sdf}"
        );
    }

    // Verify MastCell degranulation emits 24 dispersed granules + histamine halos
    let mut mast = IntracellularWorld::new_with_type(42, CellType::ImmuneLeukocyte);
    mast.set_immune_subtype(ImmuneCellSubtype::MastCell);
    mast.params.turgor_pressure_mpa = 0.88;
    mast.set_cell_cycle_stage(CellCycleStage::G1Growth);
    mast.step_physics(0.05);
    let mut mast_scene = Scene3DFrame::default();
    assemble_scene_3d(&mast, None, &mut mast_scene);
    let halo_count = mast_scene
        .translucent_spheres
        .iter()
        .filter(|inst| {
            (inst.base_color[0] - 0.98).abs() < 1e-3 && (inst.base_color[1] - 0.56).abs() < 1e-3
        })
        .count();
    assert_eq!(halo_count, 24, "Expected 24 dispersed histamine diffusion halos");
}

#[test]
fn plant_cytokinesis_nuclei_clear_bipolar_vacuoles_and_movement_motility_anchors_hold() {
    use cyto_hearth::organelles::{active_nuclei_spheres, active_plant_vacuoles, vacuole_sdf_and_normal};

    let mut plant = IntracellularWorld::new_with_type(42, CellType::PlantParenchyma);
    plant.params.turgor_pressure_mpa = 0.68;
    plant.set_cell_cycle_stage(CellCycleStage::Cytokinesis);
    plant.step_physics(0.05);

    let nuclei = active_nuclei_spheres(&plant.morphology, cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM);
    let vacuoles = active_plant_vacuoles(&plant.morphology);
    assert_eq!(nuclei.len(), 2, "Expected 2 daughter nuclei in plant cytokinesis");
    assert_eq!(vacuoles.len(), 2, "Expected 2 bipolar vacuoles in plant cytokinesis");
    for &(nc, nr) in &nuclei {
        for &(vc, vr) in &vacuoles {
            let (v_sdf, _) = vacuole_sdf_and_normal(nc, vc, vr, &plant.morphology);
            assert!(
                v_sdf > nr,
                "Plant cytokinesis daughter nucleus ({nc:?}, r={nr:.2}) overlaps bipolar vacuole ({vc:?}, vr={vr:?}): v_sdf={v_sdf:.2}"
            );
        }
    }

    let mut sperm = IntracellularWorld::new_with_type(42, CellType::AnimalMeiosis);
    sperm.set_cell_cycle_stage(CellCycleStage::Movement);
    sperm.step_physics(0.05);
    let mut sperm_scene = Scene3DFrame::default();
    assemble_scene_3d(&sperm, None, &mut sperm_scene);
    assert!(
        sperm_scene.opaque_tori.iter().any(|t| {
            let pos = Vec3::new(t.model_cols[3][0], t.model_cols[3][1], t.model_cols[3][2]);
            pos.x < -9.0 && pos.y < -0.15 && pos.z < 0.0
        }),
        "Expected meiosis flagellar basal body anchored in intact lower-posterior hemisphere"
    );

    let mut soma = IntracellularWorld::new_with_type(42, CellType::AnimalSomatic);
    soma.set_cell_cycle_stage(CellCycleStage::Movement);
    soma.step_physics(0.05);
    let mut soma_scene = Scene3DFrame::default();
    assemble_scene_3d(&soma, None, &mut soma_scene);
    let has_stress_fiber = soma_scene.opaque_capsules.iter().any(|c| {
        (c.base_color[0] - 0.84).abs() < 1e-3
            && (c.base_color[1] - 0.36).abs() < 1e-3
            && (c.base_color[2] - 0.48).abs() < 1e-3
    });
    assert!(has_stress_fiber, "Expected ventral actin stress fibers in somatic movement");
}

#[test]
fn specialized_tissue_cells_confine_and_render() {
    use cyto_hearth::biology_kb::{
        study_card_for, ALL_LINEAGE_COMPARISONS, ALL_QUIZ_QUESTIONS,
    };
    use cyto_hearth::organelles::cell_envelope_sdf_only;
    use cyto_hearth::renderer::{assemble_scene_3d, Scene3DFrame};

    assert_eq!(CellType::ALL.len(), 32);
    assert_eq!(ALL_LINEAGE_COMPARISONS.len(), 32);
    assert_eq!(ALL_QUIZ_QUESTIONS.len(), 53);

    let specialized = [
        ("osteocyte", CellType::Osteocyte),
        ("muscle", CellType::SkeletalMyocyte),
        ("intestine", CellType::IntestinalEnterocyte),
        ("alveolae", CellType::AlveolarPneumocyte),
    ];

    for (cli_name, ct) in specialized {
        assert_eq!(CellType::from_cli_name(cli_name), Some(ct));
        let card = study_card_for(OrganelleKind::ActomyosinCortex, ct);
        assert!(!card.structure.is_empty());
        assert!(!card.citations.is_empty());

        let mut world = IntracellularWorld::new_with_type(42, ct);
        for stage in [
            CellCycleStage::Movement,
            CellCycleStage::G0Quiescence,
            CellCycleStage::G1Growth,
            CellCycleStage::Metaphase,
            CellCycleStage::Cytokinesis,
        ] {
            world.set_cell_cycle_stage(stage);
            for _ in 0..8 {
                world.step_physics(0.05);
            }
            for org in &world.mobile_organelles {
                let sdf = cell_envelope_sdf_only(org.position_um, &world.morphology, None);
                assert!(
                    sdf <= 0.0,
                    "{ct:?} stage={stage:?} organelle {:?} escaped envelope: sdf={sdf:.3} at {:?}",
                    org.kind,
                    org.position_um
                );
            }
            let mut scene = Scene3DFrame::default();
            assemble_scene_3d(&world, None, &mut scene);
            assert!(
                scene.total_gpu_instances() > 40,
                "{ct:?} stage={stage:?} expected rich 3D scene geometry"
            );
            assert!(
                !scene.callouts.is_empty(),
                "{ct:?} stage={stage:?} expected scientific 2D callout anchors"
            );
            if ct == CellType::SkeletalMyocyte {
                assert!(
                    scene
                        .pickables
                        .iter()
                        .any(|p| p.kind == OrganelleKind::SmoothEr),
                    "SkeletalMyocyte should expose pickable SR/T-tubule triad SmoothEr body"
                );
            }
        }
    }
}

#[test]
fn perinuclear_mtoc_golgi_and_interphase_microtubules_clear_nuclei() {
    use cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM;
    use cyto_hearth::organelles::{
        active_nuclei_spheres, interphase_mtoc_and_golgi, MicrotubuleRole,
    };

    let lineages = [
        CellType::AnimalSomatic,
        CellType::AnimalMeiosis,
        CellType::MammalianNeuron,
        CellType::Osteocyte,
        CellType::IntestinalEnterocyte,
        CellType::AlveolarPneumocyte,
    ];

    let check_world = |world: &IntracellularWorld, label: &str| {
        let nuclei = active_nuclei_spheres(&world.morphology, BASELINE_NUCLEUS_RADIUS_UM);
        let (mtoc, _, golgi) = interphase_mtoc_and_golgi(
            world.params.cell_type,
            &world.morphology,
            BASELINE_NUCLEUS_RADIUS_UM,
        );
        for &(nc, nr) in &nuclei {
            let mtoc_d = mtoc.distance(nc);
            assert!(
                mtoc_d > nr + 0.15,
                "{label}: MTOC ({mtoc:?}) overlaps nucleus ({nc:?}, r={nr:.2}): d={mtoc_d:.2}"
            );
            let golgi_d = golgi.distance(nc);
            assert!(
                golgi_d > nr + 0.15,
                "{label}: Golgi ({golgi:?}) overlaps nucleus ({nc:?}, r={nr:.2}): d={golgi_d:.2}"
            );
        }
        for trk in &world.microtubules {
            if trk.role == MicrotubuleRole::InterphaseRadial {
                for step in 0..=8usize {
                    let t = step as f32 / 8.0;
                    let (pt, _) = trk.sample_point_and_tangent(t);
                    for &(nc, nr) in &nuclei {
                        let d = pt.distance(nc);
                        assert!(
                            d > nr + 0.05,
                            "{label}: Interphase MT #{} at t={t:.2} ({pt:?}) pierced nucleus ({nc:?}, r={nr:.2}): d={d:.2}",
                            trk.id
                        );
                    }
                }
            }
        }
    };

    for ct in lineages {
        let mut world = IntracellularWorld::new_with_type(42, ct);
        world.set_cell_cycle_stage(if ct == CellType::MammalianNeuron {
            CellCycleStage::G0Quiescence
        } else {
            CellCycleStage::G1Growth
        });
        check_world(&world, ct.short_label());
    }

    for sub in ImmuneCellSubtype::ALL {
        let mut world = IntracellularWorld::new_with_type(42, CellType::ImmuneLeukocyte);
        world.set_immune_subtype(sub);
        world.set_cell_cycle_stage(CellCycleStage::G1Growth);
        check_world(&world, sub.full_label());
        if matches!(sub, ImmuneCellSubtype::CytotoxicTCell | ImmuneCellSubtype::NkCell) {
            let (mtoc, _, golgi) = interphase_mtoc_and_golgi(
                CellType::ImmuneLeukocyte,
                &world.morphology,
                BASELINE_NUCLEUS_RADIUS_UM,
            );
            assert!(
                mtoc.x > 4.0 && golgi.x > 3.5,
                "Synapse effector {sub:?} should polarize MTOC & Golgi toward +X synapse: mtoc={mtoc:?}, golgi={golgi:?}"
            );
        }
    }
}

#[test]
fn tissue_ultrastructure_rings_stay_cylindrical_and_meshes_stay_finite() {
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    for (ct, stage) in [
        (CellType::Osteocyte, CellCycleStage::G0Quiescence),
        (CellType::SkeletalMyocyte, CellCycleStage::G0Quiescence),
        (CellType::IntestinalEnterocyte, CellCycleStage::G1Growth),
        (CellType::AlveolarPneumocyte, CellCycleStage::G1Growth),
    ] {
        let mut world = IntracellularWorld::new_with_type(42, ct);
        world.set_cell_cycle_stage(stage);
        for _ in 0..8 {
            world.step_physics(0.05);
        }
        let mut scene = Scene3DFrame::default();
        assemble_scene_3d(&world, None, &mut scene);
        let mut cache = MembraneMeshCache::default();
        cache.update_if_needed(&world);

        // Ensure no stretched thin-washer tori (> 0.60 um radius with thin axial scale) remain in tissue scenes
        for t in &scene.opaque_tori {
            let axial_len = glam::Vec3::from_array([
                t.model_cols[0][0],
                t.model_cols[0][1],
                t.model_cols[0][2],
            ])
            .length();
            let radial_len = glam::Vec3::from_array([
                t.model_cols[1][0],
                t.model_cols[1][1],
                t.model_cols[1][2],
            ])
            .length();
            assert!(
                radial_len <= 0.60 || axial_len >= radial_len * 0.45,
                "{ct:?}: distorted flat-washer torus detected (radial={radial_len:.3}, axial={axial_len:.3})"
            );
        }

        for inst in scene
            .opaque_spheres
            .iter()
            .chain(scene.opaque_capsules.iter())
            .chain(scene.translucent_capsules.iter())
            .chain(scene.translucent_spheres.iter())
        {
            for col in &inst.model_cols {
                for &v in col {
                    assert!(v.is_finite(), "{ct:?}: non-finite GPU instance transform");
                }
            }
        }
        assert!(
            !cache.vertices.is_empty() && !cache.indices.is_empty(),
            "{ct:?}: expected non-empty membrane surface mesh"
        );
    }
}

#[test]
fn plant_plasmolysis_confines_all_organelles_inside_shrunken_protoplast() {
    use cyto_hearth::organelles::{active_plant_vacuoles, vacuole_sdf_and_normal};

    let mut world = IntracellularWorld::new_with_type(42, CellType::PlantParenchyma);
    world.params.turgor_pressure_mpa = 0.08;
    world.set_cell_cycle_stage(CellCycleStage::G1Growth);
    for _ in 0..60 {
        world.step_physics(0.05);
    }
    let m = &world.morphology;
    assert!(
        m.protoplast_turgor_scale < 0.85,
        "Expected plasmolysis protoplast shrinkage (<0.85), got {}",
        m.protoplast_turgor_scale
    );
    let vacuoles = active_plant_vacuoles(m);
    for org in &world.mobile_organelles {
        let env_sdf = cell_envelope_sdf_only(org.position_um, m, None);
        assert!(
            env_sdf < -0.05,
            "Plasmolyzed plant organelle {:?} escaped shrunken protoplast (env_sdf={env_sdf:.3}, pos={:?})",
            org.kind,
            org.position_um
        );
        for &(vc, vr) in &vacuoles {
            let (vac_sdf, _) = vacuole_sdf_and_normal(org.position_um, vc, vr, m);
            assert!(
                vac_sdf > -0.05,
                "Plasmolyzed plant organelle {:?} penetrated vacuole (vac_sdf={vac_sdf:.3})",
                org.kind
            );
        }
    }
}

#[test]
fn osteocyte_lacuna_shell_and_meiosis_tetrad_containment_invariants() {
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    let mut osteo = IntracellularWorld::new_with_type(42, CellType::Osteocyte);
    osteo.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
    for _ in 0..8 {
        osteo.step_physics(0.05);
    }
    let mut cache = MembraneMeshCache::default();
    cache.update_if_needed(&osteo);
    // Double-walled smooth lacunar shell (35*43 + 31*39 = 2714 verts) + plasma membrane (37*45 = 1665 verts) = 4379 verts
    assert!(
        cache.vertices.len() >= 4300 && !cache.indices.is_empty(),
        "Osteocyte should emit smooth double-walled hydroxyapatite lacunar shell in MembraneMeshCache (got {} verts)",
        cache.vertices.len()
    );
    let mut scene = Scene3DFrame::default();
    assemble_scene_3d(&osteo, None, &mut scene);
    assert!(
        scene.pickables.iter().any(|p| p.kind == OrganelleKind::ActomyosinCortex),
        "Osteocyte should expose pickable canalicular dendrites"
    );

    let mut meiosis = IntracellularWorld::new_with_type(42, CellType::AnimalMeiosis);
    meiosis.set_cell_cycle_stage(CellCycleStage::Cytokinesis);
    for _ in 0..24 {
        meiosis.step_physics(0.05);
    }
    for org in &meiosis.mobile_organelles {
        let sdf = cell_envelope_sdf_only(org.position_um, &meiosis.morphology, None);
        assert!(
            sdf < -0.05,
            "Meiosis cytokinesis organelle {:?} escaped 4-lobed tetrad envelope (sdf={sdf:.3}, pos={:?})",
            org.kind,
            org.position_um
        );
    }
}

#[test]
fn rough_er_clears_nuclei_in_plasmolysis_and_lineage_camera_presets_stay_finite() {
    use cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM;
    use cyto_hearth::organelles::active_nuclei_spheres;
    use cyto_hearth::renderer::{assemble_scene_3d, OrbitCamera3D, Scene3DFrame};

    let mut scene = Scene3DFrame::default();
    for (ct, sub, turgor) in [
        (CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, 0.55),
        (CellType::PlantParenchyma, ImmuneCellSubtype::HscStemProgenitor, 0.08),
        (CellType::IntestinalEnterocyte, ImmuneCellSubtype::HscStemProgenitor, 0.75),
        (CellType::ImmuneLeukocyte, ImmuneCellSubtype::Neutrophil, 0.85),
    ] {
        let mut world = IntracellularWorld::new_with_type(42, ct);
        world.params.turgor_pressure_mpa = turgor;
        if ct == CellType::ImmuneLeukocyte {
            world.set_immune_subtype(sub);
        }
        world.set_cell_cycle_stage(CellCycleStage::G1Growth);
        for _ in 0..24 {
            world.step_physics(0.05);
        }
        assemble_scene_3d(&world, None, &mut scene);
        let nuclei = active_nuclei_spheres(&world.morphology, BASELINE_NUCLEUS_RADIUS_UM);
        let er_pick = scene
            .pickables
            .iter()
            .find(|p| p.kind == OrganelleKind::RoughEr)
            .expect("RoughEr pickable missing");
        for &(nc, nr) in &nuclei {
            let d = er_pick.center.distance(nc);
            assert!(
                d >= nr + 0.15,
                "{ct:?}/{sub:?} Rough ER pick center {:?} overlapped nucleus ({nc:?}, r={nr:.2}): d={d:.2}",
                er_pick.center
            );
        }
    }

    for &ct in &CellType::ALL {
        for &sub in &ImmuneCellSubtype::ALL {
            if ct != CellType::ImmuneLeukocyte && sub != ImmuneCellSubtype::HscStemProgenitor {
                continue;
            }
            let mut cam = OrbitCamera3D::default();
            cam.apply_lineage_preset(ct, sub);
            assert!(cam.distance_um.is_finite() && cam.distance_um >= 10.0);
            assert!(cam.target_um.is_finite());
            assert!(!OrbitCamera3D::lineage_focus_label(ct, sub).is_empty());
        }
    }
}

#[test]
fn cnidarian_cnidocyte_trigger_animation_and_confinement() {
    use cyto_hearth::biology_kb::{
        study_card_for, ALL_LINEAGE_COMPARISONS, ALL_QUIZ_QUESTIONS,
    };
    use cyto_hearth::organelles::{cell_envelope_sdf_only, cnidocyte_nematocyst_sdf_and_normal};
    use cyto_hearth::renderer::{assemble_scene_3d, Scene3DFrame};

    assert_eq!(CellType::ALL.len(), 32);
    assert_eq!(ALL_LINEAGE_COMPARISONS.len(), 32);
    assert_eq!(ALL_QUIZ_QUESTIONS.len(), 53);
    assert_eq!(CellType::from_cli_name("cnidocyte"), Some(CellType::CnidarianCnidocyte));

    let card = study_card_for(OrganelleKind::ActomyosinCortex, CellType::CnidarianCnidocyte);
    assert!(!card.structure.is_empty());
    assert!(card.citations.contains("PMC"));

    // Armed baseline vs Triggered Harpoon Eversion progression
    let mut world = IntracellularWorld::new_with_type(42, CellType::CnidarianCnidocyte);
    world.params.turgor_pressure_mpa = 0.45;
    world.step_physics(0.05);
    assert!(world.morphology.cnidocyte_trigger_bend < 0.01);
    assert!(world.morphology.cnidocyte_discharge < 0.01);

    let mut armed_scene = Scene3DFrame::default();
    assemble_scene_3d(&world, None, &mut armed_scene);
    assert!(
        armed_scene
            .callouts
            .iter()
            .any(|c| c.label.contains("Operculum")),
        "Expected Operculum callout while nematocyst is armed"
    );

    for org in &world.mobile_organelles {
        let (cap_sdf, _) = cnidocyte_nematocyst_sdf_and_normal(org.position_um, &world.morphology);
        assert!(
            cap_sdf >= 0.0,
            "Armed cnidocyte organelle {:?} intruded into nematocyst capsule: cap_sdf={cap_sdf:.3}",
            org.kind
        );
    }

    world.trigger_cnidocyte_discharge();
    for _ in 0..24 {
        world.step_physics(0.05);
    }
    for org in &world.mobile_organelles {
        let (cap_sdf, _) = cnidocyte_nematocyst_sdf_and_normal(org.position_um, &world.morphology);
        assert!(
            cap_sdf >= 0.0,
            "Fired cnidocyte organelle {:?} intruded into nematocyst capsule: cap_sdf={cap_sdf:.3}",
            org.kind
        );
    }
    assert!(
        world.morphology.cnidocyte_trigger_bend > 0.95,
        "Expected cnidocil trigger fully deflected after firing"
    );
    assert!(
        world.morphology.cnidocyte_discharge > 0.90,
        "Expected >90% harpoon discharge after trigger progression, got {}",
        world.morphology.cnidocyte_discharge
    );

    let mut fired_scene = Scene3DFrame::default();
    assemble_scene_3d(&world, None, &mut fired_scene);
    assert!(
        fired_scene.total_gpu_instances() > armed_scene.total_gpu_instances(),
        "Expected everting stylets, barbed harpoon, and venom spray to add 3D instances"
    );
    assert!(
        fired_scene
            .callouts
            .iter()
            .any(|c| c.label.contains("Harpoon")),
        "Expected Everting Barbed Venom Harpoon callout when fired"
    );

    // Pharmacological inhibitor (Gd3+ / Mg2+) blocks trigger & eversion
    world.cycle.furrow_inhibitor_active = true;
    world.step_physics(0.05);
    assert_eq!(world.morphology.cnidocyte_discharge, 0.0);
    world.cycle.furrow_inhibitor_active = false;
    world.reset_cnidocyte_capsule();
    assert_eq!(world.morphology.cnidocyte_discharge, 0.0);

    // Confinement & 3D assembly across all stages
    for stage in [
        CellCycleStage::Movement,
        CellCycleStage::G0Quiescence,
        CellCycleStage::G1Growth,
        CellCycleStage::Metaphase,
        CellCycleStage::Cytokinesis,
    ] {
        world.set_cell_cycle_stage(stage);
        for _ in 0..8 {
            world.step_physics(0.05);
        }
        for org in &world.mobile_organelles {
            let sdf = cell_envelope_sdf_only(org.position_um, &world.morphology, None);
            assert!(
                sdf <= 0.0,
                "Cnidocyte stage={stage:?} organelle {:?} escaped envelope: sdf={sdf:.3}",
                org.kind
            );
            let (cap_sdf, _) =
                cnidocyte_nematocyst_sdf_and_normal(org.position_um, &world.morphology);
            assert!(
                cap_sdf >= 0.0,
                "Cnidocyte stage={stage:?} organelle {:?} intruded into nematocyst capsule: cap_sdf={cap_sdf:.3}",
                org.kind
            );
        }
        let mut s = Scene3DFrame::default();
        assemble_scene_3d(&world, None, &mut s);
        assert!(s.total_gpu_instances() > 40);
    }
}

#[test]
fn student_bot_honors_completes_full_curriculum_zero_violations() {
    use cyto_hearth::student_bot::{BotPersona, StudentBotPlayer};

    let report = StudentBotPlayer::run_playthrough(BotPersona::HonorsStudent, 42);
    assert!(
        report.violations.is_empty(),
        "Unexpected invariant violations: {:?}",
        report.violations
    );
    assert_eq!(report.lineages_visited.len(), 32);
    assert_eq!(report.immune_subtypes_visited.len(), 15);
    assert_eq!(report.labs_total, 20);
    assert_eq!(
        report.labs_completed,
        20,
        "Expected all 20 Guided Labs completed; incomplete labs: {:?}",
        report
            .labs
            .iter()
            .filter(|l| !l.completed)
            .collect::<Vec<_>>()
    );
    assert_eq!(report.quiz.correct, 53);
    assert_eq!(report.quiz.attempted, 53);
    assert!(report.total_3d_pick_hits >= 15);
    assert!(report.exports_verified);
}

#[test]
fn student_bot_curious_and_stress_playthroughs_preserve_invariants() {
    use cyto_hearth::student_bot::{BotPersona, StudentBotPlayer};

    for persona in [BotPersona::CuriousExplorer, BotPersona::ChaosFuzzer] {
        let report = StudentBotPlayer::run_playthrough(persona, 1337);
        assert!(
            report.violations.is_empty(),
            "{persona:?} reported invariant violations: {:?}",
            report.violations
        );
        assert!(report.exports_verified);
        let md = report.to_markdown();
        assert!(md.contains("CRV Science Cell Atlas Automated Student Bot Playthrough Report"));
        let json = serde_json::to_string(&report).expect("Serialize report");
        assert!(!json.is_empty());
    }
}

#[test]
fn procedural_shader_patterns_for_cnidocyte_capsule_and_alveolar_lamellar_bodies() {
    let cnido = IntracellularWorld::new_with_type(42, CellType::CnidarianCnidocyte);
    let mut cnido_scene = Scene3DFrame::default();
    assemble_scene_3d(&cnido, None, &mut cnido_scene);
    assert!(
        cnido_scene
            .translucent_spheres
            .iter()
            .any(|s| (s.mat_params[3] - 12.0).abs() < 0.01),
        "Expected CnidarianCnidocyte minicollagen nematocyst capsule to emit pattern_id=12"
    );

    let alv = IntracellularWorld::new_with_type(42, CellType::AlveolarPneumocyte);
    let mut alv_scene = Scene3DFrame::default();
    assemble_scene_3d(&alv, None, &mut alv_scene);
    let lam_translucent = alv_scene
        .translucent_spheres
        .iter()
        .filter(|s| (s.mat_params[3] - 13.0).abs() < 0.01)
        .count();
    let lam_opaque = alv_scene
        .opaque_spheres
        .iter()
        .filter(|s| (s.mat_params[3] - 13.0).abs() < 0.01)
        .count();
    assert!(
        lam_translucent >= 1 && lam_opaque >= 1,
        "Expected AlveolarPneumocyte lamellar bodies to emit pattern_id=13 on shell ({lam_translucent}) and core ({lam_opaque})"
    );
}

#[test]
fn android_manifest_version_matches_cargo_toml() {
    let cargo_toml = include_str!("../Cargo.toml");
    let manifest_xml = include_str!("../android/AndroidManifest.xml");

    let cargo_ver = cargo_toml
        .lines()
        .find_map(|l| {
            let trimmed = l.trim();
            trimmed
                .strip_prefix("version = \"")
                .and_then(|s| s.strip_suffix('"'))
        })
        .expect("version in Cargo.toml");

    let version_name = manifest_xml
        .split("android:versionName=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .expect("android:versionName in AndroidManifest.xml");

    let version_code: u64 = manifest_xml
        .split("android:versionCode=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .and_then(|s| s.parse().ok())
        .expect("android:versionCode in AndroidManifest.xml");

    assert_eq!(cargo_ver, version_name, "Cargo version must match AndroidManifest versionName");
    let parts: Vec<u64> = cargo_ver.split('.').map(|p| p.parse().unwrap()).collect();
    assert_eq!(parts.len(), 3, "Expected semver major.minor.patch");
    let expected_code = parts[0] * 10_000 + parts[1] * 100 + parts[2];
    assert_eq!(version_code, expected_code, "versionCode should follow major*10000 + minor*100 + patch");
}

#[test]
fn about_and_privacy_policy_match_play_store_requirements() {
    use cyto_hearth::about_page::{CONTACT_EMAIL, COPYRIGHT, PRIVACY_POLICY_MD, PRIVACY_URL, THIRD_PARTY};

    let policy_html = include_str!("../store/privacy-policy.html");
    let listing_md = include_str!("../store/LISTING.md");
    let checklist_md = include_str!("../store/PLAY_CONSOLE_CHECKLIST.md");
    let closed_test_md = include_str!("../store/CLOSED_TEST.md");
    let manifest_xml = include_str!("../android/AndroidManifest.xml");

    assert!(COPYRIGHT.contains("CRV Science"));
    assert!(THIRD_PARTY.iter().any(|(name, _, _)| name.contains("wgpu")));
    assert!(THIRD_PARTY.iter().any(|(name, _, _)| name.contains("egui")));
    assert!(!manifest_xml.contains("<uses-permission"), "Play store build declares zero Android permissions");

    for doc in [PRIVACY_POLICY_MD, policy_html] {
        assert!(doc.contains("com.crvscience.cytohearth"));
        assert!(doc.contains(CONTACT_EMAIL));
        assert!(doc.contains(PRIVACY_URL));
    }
    assert!(checklist_md.contains(PRIVACY_URL));
    assert!(closed_test_md.contains(CONTACT_EMAIL));

    // Verify Play Console store listing character limits
    let code_blocks: Vec<&str> = listing_md
        .split("```")
        .enumerate()
        .filter(|(i, _)| i % 2 == 1)
        .map(|(_, block)| block.trim())
        .collect();
    assert!(code_blocks.len() >= 3, "LISTING.md should have name, short description, and full description");
    assert!(code_blocks[0].chars().count() <= 30, "App name '{}' exceeds 30 chars", code_blocks[0]);
    assert!(code_blocks[1].chars().count() <= 80, "Short description '{}' exceeds 80 chars", code_blocks[1]);
    assert!(code_blocks[2].chars().count() <= 4000, "Full description exceeds 4000 chars");
}

#[test]
fn cell_codex_covers_all_32_lineages_and_navigation() {
    use cyto_hearth::codex::{
        entries_in_group, entry_for, step_cell_type, CodexGroup, ALL_CELL_CODEX_ENTRIES,
    };
    use std::collections::HashSet;

    assert_eq!(ALL_CELL_CODEX_ENTRIES.len(), 32);
    let mut seen = HashSet::new();
    for &ct in &CellType::ALL {
        let entry = entry_for(ct);
        assert_eq!(entry.cell_type, ct);
        assert!(!entry.scientific_name.is_empty());
        assert!(!entry.natural_history.is_empty());
        assert!(!entry.biophysics_highlight.is_empty());
        assert!(!entry.key_organelles.is_empty());
        seen.insert(ct.short_label());
    }
    assert_eq!(seen.len(), 32);

    let grouped_total: usize = CodexGroup::ALL
        .iter()
        .map(|g| entries_in_group(*g).len())
        .sum();
    assert_eq!(grouped_total, 32);

    let first = CellType::ALL[0];
    let last = CellType::ALL[CellType::ALL.len() - 1];
    assert_eq!(step_cell_type(last, 1), first);
    assert_eq!(step_cell_type(first, -1), last);
}

#[test]
fn guided_tour_progression_and_completion_checks() {
    use cyto_hearth::guided_tour::{GuidedTourState, GUIDED_TOUR_STEPS};
    use cyto_hearth::organelles::MicroscopyMode;

    let mut world = IntracellularWorld::new_with_type(42, CellType::AnimalSomatic);
    let mut cam = OrbitCamera3D::default();
    let mut tour = GuidedTourState::default();
    assert!(!tour.active);

    tour.start(&world, &cam);
    assert!(tour.active);
    assert_eq!(tour.step_idx, 0);
    assert!(tour.evaluate(&world, &cam, false, false, false));

    // Step 1: OrbitOrZoom
    tour.advance(&world, &cam);
    assert_eq!(tour.step_idx, 1);
    assert!(!tour.evaluate(&world, &cam, false, false, false));
    cam.yaw_rad += 0.45;
    assert!(tour.evaluate(&world, &cam, false, false, false));

    // Step 2: SelectOrganelle
    tour.advance(&world, &cam);
    assert_eq!(tour.step_idx, 2);
    assert!(!tour.evaluate(&world, &cam, false, false, false));
    assert!(tour.evaluate(&world, &cam, true, false, false));

    // Step 3: ChangeViewMode
    tour.advance(&world, &cam);
    assert_eq!(tour.step_idx, 3);
    assert!(!tour.evaluate(&world, &cam, false, false, false));
    world.visibility.microscopy_mode = MicroscopyMode::ConfocalFluorescence;
    assert!(tour.evaluate(&world, &cam, false, false, false));

    // Step 4: OpenCodex
    tour.advance(&world, &cam);
    assert_eq!(tour.step_idx, 4);
    assert!(!tour.evaluate(&world, &cam, false, false, false));
    assert!(tour.evaluate(&world, &cam, false, true, false));

    // Step 5: FireCnidocyte
    tour.advance(&world, &cam);
    assert_eq!(tour.step_idx, 5);
    assert!(!tour.evaluate(&world, &cam, false, false, false));
    world.set_cell_type(CellType::CnidarianCnidocyte);
    world.trigger_cnidocyte_discharge();
    assert!(tour.evaluate(&world, &cam, false, false, false));

    // Step 6: PerturbOrOpenLab
    tour.advance(&world, &cam);
    assert_eq!(tour.step_idx, 6);
    assert!(!tour.evaluate(&world, &cam, false, false, false));
    assert!(tour.evaluate(&world, &cam, false, false, true));

    // Step 7: Final step -> Finish Tour
    tour.advance(&world, &cam);
    assert_eq!(tour.step_idx, GUIDED_TOUR_STEPS.len() - 1);
    tour.back(&world, &cam);
    assert_eq!(tour.step_idx, GUIDED_TOUR_STEPS.len() - 2);
    tour.advance(&world, &cam);
    tour.advance(&world, &cam);
    assert!(!tour.active);
    assert!(tour.completed_ever);
}

#[test]
fn erythrocyte_anucleate_biconcave_and_stationary_post_mitotic_flags() {
    use cyto_hearth::organelles::active_nuclei_spheres;
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    let mut world = IntracellularWorld::new(42);
    assert_eq!(
        world.params.cell_type,
        CellType::AnimalSomatic,
        "Default cell should be AnimalSomatic"
    );

    assert!(CellType::Osteocyte.is_always_stationary());
    assert!(CellType::IntestinalEnterocyte.is_always_stationary());
    assert!(CellType::AlveolarPneumocyte.is_always_stationary());
    assert!(CellType::CnidarianCnidocyte.is_always_stationary());
    assert!(CellType::PlantParenchyma.is_always_stationary());
    assert!(!CellType::AnimalSomatic.is_always_stationary());

    assert!(CellType::Erythrocyte.is_post_mitotic_g0());
    assert!(CellType::MammalianNeuron.is_post_mitotic_g0());
    assert!(CellType::SkeletalMyocyte.is_post_mitotic_g0());
    assert!(CellType::Osteocyte.is_post_mitotic_g0());
    assert!(!CellType::AnimalSomatic.is_post_mitotic_g0());

    world.set_cell_type(CellType::Erythrocyte);
    world.step_physics(0.05);
    assert!(active_nuclei_spheres(&world.morphology, 2.6).is_empty());
    assert!(world.chromosomes.is_empty());
    assert!(world.microtubules.is_empty());
    assert!(
        !world.mobile_organelles.is_empty(),
        "Erythrocyte should contain hemoglobin tetramer cargo bodies"
    );

    let mut cache = MembraneMeshCache::default();
    cache.update_if_needed(&world);
    assert!(!cache.vertices.is_empty() && !cache.indices.is_empty());

    let mut scene = Scene3DFrame::default();
    assemble_scene_3d(&world, None, &mut scene);
    assert!(
        scene.pickables.iter().any(|p| p.kind == OrganelleKind::ActomyosinCortex),
        "Erythrocyte should expose spectrin-ankyrin cortical mesh for picking"
    );
}

#[test]
fn final_cytokinesis_splits_organelles_roughly_fifty_fifty_into_two_daughters() {
    use cyto_hearth::organelles::active_nuclei_spheres;
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    let mut world = IntracellularWorld::new_with_type(42, CellType::AnimalSomatic);
    world.set_cell_cycle_stage(CellCycleStage::FinalCytokinesis);
    for _ in 0..16 {
        world.step_physics(0.05);
    }

    assert!(world.morphology.abscission_complete);
    let nuclei = active_nuclei_spheres(&world.morphology, 2.6);
    assert_eq!(nuclei.len(), 2, "FinalCytokinesis must emit 2 separated nuclei");
    assert!((nuclei[0].0.x - (-world.morphology.daughter_separation_um)).abs() < 0.25);
    assert!((nuclei[1].0.x - world.morphology.daughter_separation_um).abs() < 0.25);

    let left_count = world
        .mobile_organelles
        .iter()
        .filter(|o| o.position_um.x < 0.0)
        .count();
    let right_count = world
        .mobile_organelles
        .iter()
        .filter(|o| o.position_um.x >= 0.0)
        .count();
    let total = left_count + right_count;
    assert!(total >= 20);
    let left_frac = left_count as f32 / total as f32;
    assert!(
        (0.35..=0.65).contains(&left_frac),
        "Expected ~50/50 partitioning in FinalCytokinesis, got left={left_count} right={right_count} ({left_frac:.2})"
    );

    let mut cache = MembraneMeshCache::default();
    cache.update_if_needed(&world);
    assert!(cache.vertices.len() > 1500);
    let mut scene = Scene3DFrame::default();
    assemble_scene_3d(&world, None, &mut scene);
    assert!(scene.opaque_mitos.len() >= 10);
}

#[test]
fn enterocyte_organelles_stay_below_microvilli_and_alveolar_does_not_bunch() {
    use cyto_hearth::organelles::enterocyte_apical_organelle_ceiling_y;

    let mut ent = IntracellularWorld::new_with_type(42, CellType::IntestinalEnterocyte);
    ent.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
    for _ in 0..80 {
        ent.step_physics(0.05);
    }
    let y_ceil = enterocyte_apical_organelle_ceiling_y(&ent.morphology);
    for org in &ent.mobile_organelles {
        assert!(
            org.position_um.y <= y_ceil + org.radius_um * 0.5 + 0.08,
            "Enterocyte organelle {:?} floated into terminal web / villi (y={:.2} > ceil={:.2})",
            org.kind,
            org.position_um.y,
            y_ceil
        );
    }

    let mut alv = IntracellularWorld::new_with_type(42, CellType::AlveolarPneumocyte);
    alv.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
    for _ in 0..80 {
        alv.step_physics(0.05);
    }
    let neg_x = alv
        .mobile_organelles
        .iter()
        .filter(|o| o.position_um.x < 0.0)
        .count();
    let pos_x = alv
        .mobile_organelles
        .iter()
        .filter(|o| o.position_um.x >= 0.0)
        .count();
    let min_side = neg_x.min(pos_x);
    assert!(
        min_side >= 8,
        "Alveolar organelles bunched on one side (neg_x={neg_x}, pos_x={pos_x})"
    );
}

#[test]
fn enclosure_aware_picking_selects_interior_chromatin_across_cells() {
    use cyto_hearth::renderer::{
        assemble_scene_3d, pick_organelle_at_screen_pos, project_point, OrbitCamera3D,
        Scene3DFrame,
    };

    for ct in [
        CellType::AnimalSomatic,
        CellType::Osteocyte,
        CellType::IntestinalEnterocyte,
        CellType::CnidarianCnidocyte,
    ] {
        let mut world = IntracellularWorld::new_with_type(42, ct);
        world.step_physics(0.05);
        let mut scene = Scene3DFrame::default();
        assemble_scene_3d(&world, None, &mut scene);

        let mut cam = OrbitCamera3D::default();
        cam.apply_lineage_preset(ct, world.params.immune_subtype);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(1280.0, 800.0));
        let vp = cam.view_proj_matrix(rect.width() / rect.height());

        let chroms: Vec<_> = scene
            .pickables
            .iter()
            .filter(|p| p.kind == OrganelleKind::ChromatinChromosomes)
            .collect();
        assert!(!chroms.is_empty(), "Expected ChromatinChromosomes pickables");
        let mut hit_interior_chromatin = false;
        let mut hits = Vec::new();
        for chrom in chroms {
            let (screen_pos, _, _) =
                project_point(&vp, rect, chrom.center).expect("Project chrom");
            let picked = pick_organelle_at_screen_pos(screen_pos, rect, &scene, &cam)
                .expect("Expected hit near chromatin center");
            hits.push((chrom.center, picked.kind, picked.position_um));
            assert!(
                !matches!(
                    picked.kind,
                    OrganelleKind::PlasmaMembrane
                        | OrganelleKind::NucleusEnvelope
                        | OrganelleKind::CellWallPlasmodesmata
                ),
                "[{ct:?}] Clicking chromatin was shadowed by outer proxy shell {:?}",
                picked.kind
            );
            if matches!(
                picked.kind,
                OrganelleKind::ChromatinChromosomes | OrganelleKind::Nucleolus
            ) {
                hit_interior_chromatin = true;
            }
        }
        assert!(
            hit_interior_chromatin,
            "[{ct:?}] None of the chromatin fibers picked Chromatin/Nucleolus! hits={hits:?}"
        );
    }
}

#[test]
fn skeletal_myocyte_sarcomere_and_enterocyte_cutaway_ultrastructure() {
    use cyto_hearth::renderer::{assemble_scene_3d, Scene3DFrame};

    // 1. Skeletal Myocyte: verify Myosin-II A-band thick filaments use pattern_id 14 (helical S1 crowns)
    //    and cutaway-aware T-tubule sarcolemmal invaginations are emitted with finite transforms.
    let mut myo = IntracellularWorld::new_with_type(42, CellType::SkeletalMyocyte);
    myo.step_physics(0.05);
    let mut myo_scene = Scene3DFrame::default();
    assemble_scene_3d(&myo, None, &mut myo_scene);

    let myosin_band_count = myo_scene
        .opaque_capsules
        .iter()
        .filter(|inst| (inst.mat_params[3] - 14.0).abs() < 0.01)
        .count();
    assert_eq!(
        myosin_band_count, 48,
        "Expected 4 bays x 3 myofibrils x 4 Myosin-II A-band thick filaments with pattern_id=14"
    );
    let t_tubule_clipped = myo_scene
        .opaque_capsules
        .iter()
        .filter(|inst| inst.mat_params[0] > 2.1 && inst.mat_params[0] < 2.4)
        .count();
    assert!(
        t_tubule_clipped >= 4 * (28 + 6),
        "Expected 4 T-tubule rings + 6 radial sarcolemmal invagination necks each (got {t_tubule_clipped})"
    );

    // 2. Intestinal Enterocyte: verify apical microvilli, F-actin cores, and terminal web are cutaway-clipped
    //    (mat_params[0] in 2.1..2.4) so they terminate flush at the cutaway plane without floating overhang.
    let mut ent = IntracellularWorld::new_with_type(42, CellType::IntestinalEnterocyte);
    ent.step_physics(0.05);
    let mut ent_scene = Scene3DFrame::default();
    assemble_scene_3d(&ent, None, &mut ent_scene);

    let ent_clipped_caps = ent_scene
        .opaque_capsules
        .iter()
        .filter(|inst| inst.mat_params[0] > 2.1 && inst.mat_params[0] < 2.4)
        .count();
    // 49 microvilli + 49 F-actin cores + 10 terminal web bars + 40 tight/adherens junction segments
    assert!(
        ent_clipped_caps >= 49 * 2 + 10 + 40,
        "Expected cutaway-aware enterocyte microvilli, cores, terminal web & junctions (got {ent_clipped_caps})"
    );
}

#[test]
fn all_thirty_lineages_including_prokaryotes_and_triggers_preserve_invariants() {
    use cyto_hearth::biology_kb::{study_card_for, ALL_LINEAGE_COMPARISONS};
    use cyto_hearth::organelles::cell_envelope_sdf_only;
    use cyto_hearth::radial_menu::{RadialCategory, RadialAtlasView};
    use cyto_hearth::renderer::{assemble_scene_3d, Scene3DFrame};
    use std::collections::HashSet;

    assert_eq!(CellType::ALL.len(), 32);
    assert_eq!(ALL_LINEAGE_COMPARISONS.len(), 32);

    // Every lineage must belong to exactly one radial category (8 x 4 = 32).
    let mut radial_seen = HashSet::new();
    for cat in RadialCategory::ALL {
        assert_eq!(cat.lineages().len(), 8);
        for &ct in cat.lineages() {
            assert!(radial_seen.insert(ct), "Duplicate radial entry for {ct:?}");
        }
    }
    assert_eq!(radial_seen.len(), 32);
    assert_eq!(RadialAtlasView::default(), RadialAtlasView::Overview);

    for &ct in &CellType::ALL {
        let mut world = IntracellularWorld::new_with_type(101, ct);
        for _ in 0..5 {
            world.step_physics(0.05);
        }

        assert!(
            world.morphology.half_axis_x_um.is_finite() && world.morphology.radius_yz_um.is_finite(),
            "Invalid morphology for {ct:?}"
        );
        assert!(world.sim_time_s > 0.0);

        for org in &world.mobile_organelles {
            assert!(org.position_um.is_finite(), "Non-finite organelle position in {ct:?}");
            let sd = cell_envelope_sdf_only(org.position_um, &world.morphology, None);
            assert!(
                sd <= 0.02,
                "Organelle {:?} in {ct:?} escaped cell envelope (sdf={sd})",
                org.kind
            );
        }

        if ct.has_interactive_trigger().is_some() {
            world.trigger_lineage_action();
            world.step_physics(0.05);
            assert!(world.morphology.half_axis_x_um.is_finite());
        }

        let mut frame = Scene3DFrame::default();
        assemble_scene_3d(&world, None, &mut frame);
        assert!(
            frame.total_gpu_instances() > 10,
            "Expected non-trivial 3D scene for {ct:?}, got {}",
            frame.total_gpu_instances()
        );

        let card = study_card_for(OrganelleKind::ActomyosinCortex, ct);
        assert!(!card.structure.is_empty());
    }
}

#[test]
fn human_oocyte_reptile_ovum_and_all_six_embryo_cleavage_strategies() {
    use cyto_hearth::embryo::{
        assemble_embryo_scene_3d, CleavageStrategy, EmbryoLabState,
    };
    use cyto_hearth::renderer::Scene3DFrame;

    assert_ne!(CellType::from_cli_name("human-egg"), CellType::from_cli_name("reptile-egg"));
    assert_eq!(CellType::from_cli_name("human-egg"), Some(CellType::HumanOocyte));
    assert_eq!(CellType::from_cli_name("reptile-egg"), Some(CellType::ReptileOvum));

    for ct in [CellType::HumanOocyte, CellType::ReptileOvum] {
        let mut world = IntracellularWorld::new_with_type(77, ct);
        assert!(ct.has_interactive_trigger().is_some());
        world.trigger_lineage_action();
        world.step_physics(0.05);
        assert!(world.cnidocyte_triggered);

        let mut frame = Scene3DFrame::default();
        assemble_scene_3d(&world, None, &mut frame);
        assert!(frame.total_gpu_instances() > 25);
        assert!(!frame.callouts.is_empty());
    }

    let mut frame = Scene3DFrame::default();
    for strat in CleavageStrategy::ALL {
        for div in 0..=16u32 {
            for cutaway in [false, true] {
                let st = EmbryoLabState {
                    open: true,
                    strategy: strat,
                    division_progress: div as f32 + 0.35,
                    cutaway_half: cutaway,
                    show_symmetry_planes: true,
                    show_nuclei_and_spindles: true,
                    ..Default::default()
                };
                assert_eq!(st.current_division(), div);
                assert_eq!(st.exact_cell_count(), 1u32 << div);
                assemble_embryo_scene_3d(&st, &mut frame);
                let total = frame.total_gpu_instances();
                assert!(total > 0 && total <= 2500, "{strat:?} div={div} inst={total}");
                assert!(!frame.callouts.is_empty());
            }
        }
    }
}

#[test]
fn erythrocyte_biconcave_containment_and_capillary_bounds() {
    use cyto_hearth::organelles::{cell_envelope_sdf_only, erythrocyte_half_thickness_at_r};
    use cyto_hearth::renderer::{assemble_scene_3d, Scene3DFrame};

    let r_max = 6.4_f32;
    let h_center = erythrocyte_half_thickness_at_r(0.0, r_max);
    let h_rim = erythrocyte_half_thickness_at_r(0.70 * r_max, r_max);
    let h_edge = erythrocyte_half_thickness_at_r(r_max, r_max);
    assert!(
        h_rim > h_center * 1.4,
        "Biconcave rim ({h_rim}) should be thicker than central dimple ({h_center})"
    );
    assert!(
        h_edge.abs() < 1e-5,
        "Biconcave half-thickness must smoothly reach 0 at equator (got {h_edge})"
    );

    let mut rbc = IntracellularWorld::new_with_type(42, CellType::Erythrocyte);
    for _ in 0..10 {
        rbc.step_physics(0.05);
    }
    for org in &rbc.mobile_organelles {
        let sd = cell_envelope_sdf_only(org.position_um, &rbc.morphology, None);
        assert!(
            sd <= -0.05,
            "Erythrocyte hemoglobin organelle escaped biconcave envelope (pos={:?}, sdf={sd})",
            org.position_um
        );
    }

    // Verify erythrocyte & alveolar pneumocyte environment modes keep companion RBCs inside capillary bounds
    rbc.cycle.set_stage(CellCycleStage::Environment);
    rbc.step_physics(0.05);
    let mut rbc_env_frame = Scene3DFrame::default();
    assemble_scene_3d(&rbc, None, &mut rbc_env_frame);
    for torus in &rbc_env_frame.opaque_tori {
        assert!(
            torus.model_cols[3][0].abs() <= 13.0,
            "Erythrocyte companion RBC escaped systemic capillary lumen at x={}",
            torus.model_cols[3][0]
        );
    }

    let mut alv = IntracellularWorld::new_with_type(42, CellType::AlveolarPneumocyte);
    alv.cycle.set_stage(CellCycleStage::Environment);
    alv.step_physics(0.05);
    let mut alv_env_frame = Scene3DFrame::default();
    assemble_scene_3d(&alv, None, &mut alv_env_frame);
    for torus in &alv_env_frame.opaque_tori {
        assert!(
            torus.model_cols[3][0].abs() <= 15.0,
            "Alveolar capillary RBC escaped pulmonary capillary lumen at x={}",
            torus.model_cols[3][0]
        );
    }
}

#[test]
fn photoreceptor_inner_segment_compartmentalization_and_expanded_ultrastructure() {
    use cyto_hearth::organelles::photoreceptor_inner_segment_ceiling_y;
    use cyto_hearth::renderer::{assemble_scene_3d, Scene3DFrame};

    let ceil = photoreceptor_inner_segment_ceiling_y();
    let mut pr = IntracellularWorld::new_with_type(42, CellType::Photoreceptor);
    for _ in 0..12 {
        pr.step_physics(0.05);
    }
    for org in &pr.mobile_organelles {
        assert!(
            org.position_um.y <= ceil + 1e-3,
            "Photoreceptor organelle {:?} clipped into Outer Segment disc stack (y={}, ceil={})",
            org.kind,
            org.position_um.y,
            ceil
        );
    }
    for mt in &pr.microtubules {
        assert!(
            mt.p3_plus.y <= ceil + 1e-3,
            "Photoreceptor microtubule tip clipped into Outer Segment disc stack (y={}, ceil={})",
            mt.p3_plus.y,
            ceil
        );
    }

    // Verify upgraded ultrastructure scenes assemble cleanly with rich capsule counts
    for (ct, min_capsules) in [
        (CellType::Photoreceptor, 100usize),
        (CellType::Spermatozoon, 150usize),
        (CellType::Bacterium, 200usize),
        (CellType::Cyanobacterium, 140usize),
        (CellType::Dinoflagellate, 160usize),
        (CellType::Cardiomyocyte, 120usize),
    ] {
        let mut w = IntracellularWorld::new_with_type(42, ct);
        w.step_physics(0.05);
        let mut frame = Scene3DFrame::default();
        assemble_scene_3d(&w, None, &mut frame);
        assert!(
            frame.opaque_capsules.len() >= min_capsules,
            "{ct:?} expected >= {min_capsules} opaque capsules, got {}",
            frame.opaque_capsules.len()
        );
    }
}

#[test]
fn guard_cell_ovum_and_diatom_containment_invariants() {
    use cyto_hearth::organelles::{cell_envelope_sdf_only, MicrotubuleRole};

    // 1. PlantGuardCell: acentriolar cortical microtubule hoops strictly inside guard cell envelope
    let mut guard = IntracellularWorld::new_with_type(42, CellType::PlantGuardCell);
    assert!(
        !guard.microtubules.is_empty(),
        "PlantGuardCell should have cortical microtubule tracks"
    );
    for mt in &guard.microtubules {
        assert_eq!(
            mt.role,
            MicrotubuleRole::PlantCorticalHoop,
            "PlantGuardCell must use acentriolar PlantCorticalHoop microtubules"
        );
        for t in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let (pt, _) = mt.sample_point_and_tangent(t);
            let sd = cell_envelope_sdf_only(pt, &guard.morphology, None);
            assert!(
                sd <= -0.10,
                "PlantGuardCell cortical MT escaped envelope at t={t} (pt={pt:?}, sdf={sd})"
            );
        }
    }
    for _ in 0..8 {
        guard.step_physics(0.05);
    }
    for org in &guard.mobile_organelles {
        let sd = cell_envelope_sdf_only(org.position_um, &guard.morphology, None);
        assert!(
            sd <= -0.05,
            "PlantGuardCell organelle {:?} escaped envelope (pos={:?}, sdf={sd})",
            org.kind,
            org.position_um
        );
    }

    // 2. ReptileOvum: microtubules & organelles strictly outside macrolecithal yolk & inside plasma membrane
    let mut ovum = IntracellularWorld::new_with_type(42, CellType::ReptileOvum);
    let yolk_c = glam::Vec3::new(0.0, -0.7, 0.0);
    let yolk_r = 8.4 + 0.65 * ovum.params.turgor_pressure_mpa;
    for mt in &ovum.microtubules {
        for t in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let (pt, _) = mt.sample_point_and_tangent(t);
            let sd = cell_envelope_sdf_only(pt, &ovum.morphology, None);
            assert!(
                sd <= -0.10,
                "ReptileOvum MT escaped plasma membrane at t={t} (pt={pt:?}, sdf={sd})"
            );
            let yd = pt.distance(yolk_c);
            assert!(
                yd >= yolk_r - 0.15,
                "ReptileOvum MT penetrated macrolecithal yolk sphere at t={t} (dist={yd}, yolk_r={yolk_r})"
            );
        }
    }
    for _ in 0..10 {
        ovum.step_physics(0.05);
    }
    for org in &ovum.mobile_organelles {
        let sd = cell_envelope_sdf_only(org.position_um, &ovum.morphology, None);
        assert!(
            sd <= -0.20,
            "ReptileOvum organelle {:?} clipped plasma membrane (pos={:?}, sdf={sd})",
            org.kind,
            org.position_um
        );
    }

    // 3. MarineDiatom: mitochondria and chloroplasts strictly inside silica frustule with full half-extent margin
    let mut diatom = IntracellularWorld::new_with_type(42, CellType::MarineDiatom);
    for step in 0..=10 {
        for org in &diatom.mobile_organelles {
            let sd = cell_envelope_sdf_only(org.position_um, &diatom.morphology, None);
            let min_clear = if matches!(
                org.kind,
                OrganelleKind::Mitochondrion | OrganelleKind::Chloroplast
            ) {
                (org.radius_um * org.aspect_ratio * 0.85).min(1.40)
            } else {
                0.20
            };
            assert!(
                sd <= -min_clear,
                "MarineDiatom step={step} organelle {:?} too close to frustule wall (pos={:?}, sdf={sd}, need <= -{min_clear})",
                org.kind,
                org.position_um
            );
        }
        diatom.step_physics(0.05);
    }
}

#[test]
fn bacterium_spermatozoon_and_human_oocyte_ultrastructure_integrity() {
    use cyto_hearth::organelles::cell_envelope_sdf_and_normal;
    use cyto_hearth::renderer::{assemble_scene_3d, Scene3DFrame};

    // 1. Bacterium: surface-projected flagellar basal bodies sit flush on the intact -X pole + pili render cleanly
    let bact = IntracellularWorld::new_with_type(42, CellType::Bacterium);
    for &(y0, z0) in &[(-0.42_f32, -0.58_f32), (0.05, -0.96), (0.52, -0.56)] {
        let mut p = glam::Vec3::new(-bact.morphology.half_axis_x_um, y0, z0);
        for _ in 0..3 {
            let (d, n) = cell_envelope_sdf_and_normal(p, &bact.morphology);
            p -= n * d;
        }
        let (final_d, _) = cell_envelope_sdf_and_normal(p, &bact.morphology);
        assert!(
            final_d.abs() < 0.05,
            "Bacterium flagellar basal body not flush on envelope (p={p:?}, sdf={final_d})"
        );
        assert!(p.z < 0.0, "Bacterium basal body should lie on intact z<0 hemisphere");
    }
    let mut bact_frame = Scene3DFrame::default();
    assemble_scene_3d(&bact, None, &mut bact_frame);
    assert!(
        bact_frame.opaque_capsules.len() >= 250,
        "Bacterium should render nucleoid, plasmids, dual-ring basal bodies, flagella, and pili (got {})",
        bact_frame.opaque_capsules.len()
    );

    // 2. Spermatozoon: acrosomal crescent rings + principal-piece fibrous sheath ribs render with rich geometry
    let sperm = IntracellularWorld::new_with_type(42, CellType::Spermatozoon);
    let mut sperm_frame = Scene3DFrame::default();
    assemble_scene_3d(&sperm, None, &mut sperm_frame);
    assert!(
        sperm_frame.opaque_capsules.len() >= 320,
        "Spermatozoon should render acrosome rings, mitochondrial helix, and fibrous sheath ribs (got {})",
        sperm_frame.opaque_capsules.len()
    );

    // 3. HumanOocyte: 1st Polar Body sits strictly inside the Zona Pellucida outer radius (zero protrusion)
    let oocyte = IntracellularWorld::new_with_type(42, CellType::HumanOocyte);
    let zp_outer_r = oocyte.morphology.half_axis_x_um + 1.85;
    let pb1_dir = glam::Vec3::new(0.32, 0.94, 0.0).normalize();
    let pb1_center = pb1_dir * (oocyte.morphology.half_axis_x_um + 0.72);
    let pb1_radius = 0.95_f32;
    assert!(
        pb1_center.length() + pb1_radius < zp_outer_r,
        "HumanOocyte 1st Polar Body protruded past Zona Pellucida ({} >= {})",
        pb1_center.length() + pb1_radius,
        zp_outer_r
    );
    let mut oocyte_frame = Scene3DFrame::default();
    assemble_scene_3d(&oocyte, None, &mut oocyte_frame);
    assert!(
        oocyte_frame.opaque_capsules.len() >= 40,
        "HumanOocyte should render MII spindle fibers and paired sister-chromatid dyads (got {})",
        oocyte_frame.opaque_capsules.len()
    );
}

#[test]
fn ovum_blastodisc_ser_cutaway_zp_dinoflagellate_horns_and_movement_wakes() {
    use cyto_hearth::cell_cycle::CellCycleStage;
    use cyto_hearth::organelles::cell_envelope_sdf_only;
    use cyto_hearth::renderer::{
        assemble_scene_3d, MembraneMeshCache, Scene3DFrame, CELL_PBR_WGSL,
    };

    // 1. WGSL shader exposes both pattern_id == 15 (lipovitellin yolk strata) and pattern_id == 16 (ZP1-ZP3 matrix)
    assert!(CELL_PBR_WGSL.contains("pattern_id == 15"));
    assert!(CELL_PBR_WGSL.contains("pattern_id == 16"));

    // 2. ReptileOvum: Smooth ER pickable sits strictly inside apical blastodisc outside macrolecithal yolk;
    //    cutaway concentric yolk shells use pattern_id == 15; flask-shaped Latebra renders in opaque surface mesh.
    let ovum = IntracellularWorld::new_with_type(42, CellType::ReptileOvum);
    let mut ovum_frame = Scene3DFrame::default();
    assemble_scene_3d(&ovum, None, &mut ovum_frame);
    let ser_pick = ovum_frame
        .pickables
        .iter()
        .find(|p| p.kind == OrganelleKind::SmoothEr)
        .expect("ReptileOvum should expose a Smooth ER pickable in the apical blastodisc");
    let yolk_c = glam::Vec3::new(0.0, -0.7, 0.0);
    let yolk_r = 8.4 + 0.65 * ovum.params.turgor_pressure_mpa;
    assert!(
        ser_pick.center.distance(yolk_c) > yolk_r + 0.25 && ser_pick.center.y > 8.0,
        "ReptileOvum Smooth ER must stay in apical blastodisc outside yolk (pos={:?}, yolk_r={yolk_r})",
        ser_pick.center
    );
    assert!(
        cell_envelope_sdf_only(ser_pick.center, &ovum.morphology, None) < -0.5,
        "ReptileOvum Smooth ER must remain well inside the plasma membrane (pos={:?})",
        ser_pick.center
    );
    let yolk_shell_count = ovum_frame
        .translucent_spheres
        .iter()
        .filter(|inst| (inst.mat_params[3] - 15.0).abs() < 0.01 && inst.mat_params[0] < 2.5)
        .count();
    assert_eq!(
        yolk_shell_count, 3,
        "ReptileOvum should emit 3 cutaway-clipped concentric lipovitellin yolk shells"
    );
    let mut ovum_cache = MembraneMeshCache::default();
    ovum_cache.update_if_needed(&ovum);
    assert!(
        ovum_cache.opaque_vertices.len() >= 900,
        "ReptileOvum should build smooth flask-shaped Latebra + Nucleus of Pander opaque surface mesh"
    );
    assert!(ovum_cache
        .opaque_vertices
        .iter()
        .all(|v| v.pos.iter().all(|c| c.is_finite()) && v.normal.iter().all(|c| c.is_finite())));

    // 3. HumanOocyte: Zona Pellucida uses cutaway-clipped pattern_id == 16; docked cortical granules clip with cutaway
    let oocyte = IntracellularWorld::new_with_type(42, CellType::HumanOocyte);
    let mut oocyte_frame = Scene3DFrame::default();
    assemble_scene_3d(&oocyte, None, &mut oocyte_frame);
    let zp_cutaway = oocyte_frame
        .translucent_spheres
        .iter()
        .filter(|inst| (inst.mat_params[3] - 16.0).abs() < 0.01 && inst.mat_params[0] < 1.75)
        .count();
    assert_eq!(
        zp_cutaway, 1,
        "HumanOocyte Zona Pellucida should use cutaway-clipped outer shell with pattern_id == 16"
    );
    let cutaway_granules = oocyte_frame
        .opaque_spheres
        .iter()
        .filter(|inst| inst.mat_params[0] > 2.1 && inst.mat_params[0] < 2.4)
        .count();
    assert!(
        cutaway_granules >= 28,
        "HumanOocyte cortical granules should use is_cutaway_particle clipping (got {cutaway_granules})"
    );

    // 4. Dinoflagellate: smooth apical (+Y) and paired antapical (-Y) thecal horns render cleanly outside envelope
    let dino = IntracellularWorld::new_with_type(42, CellType::Dinoflagellate);
    let mut dino_cache = MembraneMeshCache::default();
    dino_cache.update_if_needed(&dino);
    let max_y = dino_cache
        .vertices
        .iter()
        .map(|v| v.pos[1])
        .fold(f32::NEG_INFINITY, f32::max);
    let min_y = dino_cache
        .vertices
        .iter()
        .map(|v| v.pos[1])
        .fold(f32::INFINITY, f32::min);
    assert!(
        max_y > dino.morphology.radius_yz_um + 2.0,
        "Dinoflagellate apical horn should protrude cleanly above epitheca (max_y={max_y})"
    );
    assert!(
        min_y < -dino.morphology.radius_yz_um - 1.2,
        "Dinoflagellate antapical horns should protrude cleanly below hypotheca (min_y={min_y})"
    );
    assert!(dino_cache
        .vertices
        .iter()
        .all(|v| v.pos.iter().all(|c| c.is_finite()) && v.normal.iter().all(|c| c.is_finite())));

    // 5. Spermatozoon: translucent midpiece membrane sleeve + Movement wake streamlines strictly trailing (+X)
    let mut sperm = IntracellularWorld::new_with_type(42, CellType::Spermatozoon);
    sperm.set_cell_cycle_stage(CellCycleStage::Movement);
    let mut sperm_cache = MembraneMeshCache::default();
    sperm_cache.update_if_needed(&sperm);
    let max_sleeve_x = sperm_cache
        .vertices
        .iter()
        .map(|v| v.pos[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max_sleeve_x > 10.2,
        "Spermatozoon translucent midpiece sleeve should span to Jensen's annulus (max_x={max_sleeve_x})"
    );
    let mut sperm_frame = Scene3DFrame::default();
    assemble_scene_3d(&sperm, None, &mut sperm_frame);
    let wake_count = sperm_frame
        .translucent_capsules
        .iter()
        .filter(|inst| inst.model_cols[3][0] > 9.5)
        .count();
    assert!(
        wake_count >= 12,
        "Spermatozoon Movement mode should emit trailing hydrodynamic wake capsules along flagellum (got {wake_count})"
    );
}

#[test]
fn guard_cell_vacuole_photoreceptor_ellipsoid_sperm_acrosome_and_ovum_blastodisc() {
    use cyto_hearth::organelles::{
        active_plant_vacuoles, photoreceptor_inner_segment_ceiling_y, vacuole_sdf_and_normal,
    };
    use cyto_hearth::renderer::{
        assemble_scene_3d, MembraneMeshCache, Scene3DFrame, CELL_PBR_WGSL,
    };

    // 1. WGSL exposes pattern_id == 17 (Rhodopsin Outer-Segment Disc Bilayer) across Studio, Confocal & Cryo-EM
    assert!(CELL_PBR_WGSL.matches("pattern_id == 17").count() >= 3);

    // 2. PlantGuardCell: turgor-responsive Central Vacuole renders, scales with turgor, and excludes organelles
    let mut guard_lo = IntracellularWorld::new_with_type(42, CellType::PlantGuardCell);
    guard_lo.params.turgor_pressure_mpa = 0.15;
    guard_lo.set_cell_cycle_stage(cyto_hearth::cell_cycle::CellCycleStage::G1Growth);
    let mut guard_hi = IntracellularWorld::new_with_type(42, CellType::PlantGuardCell);
    guard_hi.params.turgor_pressure_mpa = 0.95;
    guard_hi.set_cell_cycle_stage(cyto_hearth::cell_cycle::CellCycleStage::G1Growth);
    let vac_lo = active_plant_vacuoles(&guard_lo.morphology)[0].1;
    let vac_hi = active_plant_vacuoles(&guard_hi.morphology)[0].1;
    assert!(
        vac_hi.y > vac_lo.y * 1.06,
        "PlantGuardCell Central Vacuole should expand with turgor ({:?} vs {:?})",
        vac_hi,
        vac_lo
    );
    for _ in 0..10 {
        guard_hi.step_physics(0.05);
    }
    let (vc, vr) = active_plant_vacuoles(&guard_hi.morphology)[0];
    for org in &guard_hi.mobile_organelles {
        let (v_sdf, _) = vacuole_sdf_and_normal(org.position_um, vc, vr, &guard_hi.morphology);
        assert!(
            v_sdf >= 0.05,
            "PlantGuardCell organelle {:?} penetrated Central Vacuole (pos={:?}, v_sdf={v_sdf})",
            org.kind,
            org.position_um
        );
    }
    let mut guard_frame = Scene3DFrame::default();
    assemble_scene_3d(&guard_hi, None, &mut guard_frame);
    assert!(
        guard_frame
            .pickables
            .iter()
            .any(|p| p.kind == OrganelleKind::CentralVacuole),
        "PlantGuardCell should expose CentralVacuole pickable"
    );
    let guard_ser = guard_frame
        .pickables
        .iter()
        .find(|p| p.kind == OrganelleKind::SmoothEr)
        .expect("PlantGuardCell should expose SmoothEr pickable");
    assert!(
        vacuole_sdf_and_normal(guard_ser.center, vc, vr, &guard_hi.morphology).0 > 0.5,
        "PlantGuardCell SmoothEr should stay strictly above CentralVacuole (pos={:?})",
        guard_ser.center
    );

    // 3. Photoreceptor: dense ellipsoid mitochondrial battery beneath connecting cilium + pattern_id == 17 discs
    let mut pr = IntracellularWorld::new_with_type(42, CellType::Photoreceptor);
    for _ in 0..10 {
        pr.step_physics(0.05);
    }
    let ceil = photoreceptor_inner_segment_ceiling_y();
    let ellipsoid_mitos = pr
        .mobile_organelles
        .iter()
        .filter(|o| {
            o.kind == OrganelleKind::Mitochondrion
                && o.position_um.y >= -1.25
                && o.position_um.y <= ceil + 1e-3
        })
        .count();
    assert!(
        ellipsoid_mitos >= 18,
        "Photoreceptor should pack dense ellipsoid mitochondrial battery beneath connecting cilium (got {ellipsoid_mitos})"
    );
    let mut pr_frame = Scene3DFrame::default();
    assemble_scene_3d(&pr, None, &mut pr_frame);
    let rhodopsin_discs = pr_frame
        .opaque_spheres
        .iter()
        .filter(|inst| (inst.mat_params[3] - 17.0).abs() < 0.01)
        .count();
    assert_eq!(
        rhodopsin_discs, 14,
        "Photoreceptor should render 14 outer-segment discs with pattern_id == 17"
    );

    // 4. Spermatozoon: zero free head mitochondria, no somatic ER/Golgi, posterior-of-acrosome vesicles, sculpted acrosome cap
    assert!(CellType::Spermatozoon.lacks_endomembrane_organelles());
    let mut sperm = IntracellularWorld::new_with_type(42, CellType::Spermatozoon);
    for _ in 0..8 {
        sperm.step_physics(0.05);
    }
    assert_eq!(
        sperm
            .mobile_organelles
            .iter()
            .filter(|o| o.kind == OrganelleKind::Mitochondrion)
            .count(),
        0,
        "Mature Spermatozoon should confine mitochondria to the midpiece helix (zero free head mitochondria)"
    );
    for org in &sperm.mobile_organelles {
        assert!(
            org.position_um.x >= -0.70,
            "Spermatozoon residual organelle {:?} entered anterior acrosomal cap (x={})",
            org.kind,
            org.position_um.x
        );
    }
    let mut sperm_frame = Scene3DFrame::default();
    assemble_scene_3d(&sperm, None, &mut sperm_frame);
    assert!(
        sperm_frame
            .pickables
            .iter()
            .any(|p| p.kind == OrganelleKind::GolgiApparatus),
        "Spermatozoon should expose Acrosomal Cap pickable under GolgiApparatus"
    );
    let mut sperm_cache = MembraneMeshCache::default();
    sperm_cache.update_if_needed(&sperm);
    assert!(
        sperm_cache
            .vertices
            .iter()
            .any(|v| (v.mat_params[0] - 1.6).abs() < 0.01 && v.pos[0] < -2.0),
        "Spermatozoon should build cutaway-clipped crescent Acrosomal Cap surface mesh"
    );

    // 5. ReptileOvum: front cutaway blastodisc microtubules stay strictly in apical cap (unobstructed Latebra cutaway)
    let ovum = IntracellularWorld::new_with_type(42, CellType::ReptileOvum);
    for mt in &ovum.microtubules {
        for t in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let (pt, _) = mt.sample_point_and_tangent(t);
            if pt.z > 1.5 {
                assert!(
                    pt.y >= 4.0,
                    "ReptileOvum front-cutaway MT draped across Latebra/yolk window at t={t} (pt={pt:?})"
                );
            }
        }
    }
}

#[test]
fn photoreceptor_waist_columnar_ser_blastodisc_confinement_and_silica_frustule() {
    use cyto_hearth::organelles::{
        cell_envelope_sdf_only, cnidocyte_nematocyst_sdf_and_normal, photoreceptor_radius_at_y,
    };
    use cyto_hearth::renderer::{
        assemble_scene_3d, MembraneMeshCache, Scene3DFrame, CELL_PBR_WGSL,
    };

    // 1. Photoreceptor waisted rod silhouette: pinched 9+0 connecting-cilium waist < outer segment < inner segment
    let mut pr = IntracellularWorld::new_with_type(42, CellType::Photoreceptor);
    for _ in 0..10 {
        pr.step_physics(0.05);
    }
    let r_waist = photoreceptor_radius_at_y(2.45, &pr.morphology);
    let r_os = photoreceptor_radius_at_y(6.0, &pr.morphology);
    let r_is = photoreceptor_radius_at_y(-1.0, &pr.morphology);
    assert!(
        r_waist < r_os && r_os < r_is,
        "Photoreceptor profile should pinch at connecting cilium ({r_waist}) < outer segment ({r_os}) < inner segment ({r_is})"
    );
    for org in &pr.mobile_organelles {
        let sd = cell_envelope_sdf_only(org.position_um, &pr.morphology, None);
        assert!(
            sd < -0.10,
            "Photoreceptor organelle {:?} escaped waisted rod envelope (pos={:?}, sdf={sd})",
            org.kind,
            org.position_um
        );
    }

    // 2. Columnar Smooth ER stays strictly inside Photoreceptor, Enterocyte, & Cnidocyte envelopes (and outside nematocyst)
    for ct in [
        CellType::Photoreceptor,
        CellType::IntestinalEnterocyte,
        CellType::CnidarianCnidocyte,
    ] {
        let w = IntracellularWorld::new_with_type(42, ct);
        let mut frame = Scene3DFrame::default();
        assemble_scene_3d(&w, None, &mut frame);
        let ser = frame
            .pickables
            .iter()
            .find(|p| p.kind == OrganelleKind::SmoothEr)
            .expect("Columnar cell should expose a Smooth ER pickable");
        let sd = cell_envelope_sdf_only(ser.center, &w.morphology, None);
        assert!(
            sd < -0.8,
            "{ct:?} Smooth ER too close to lateral envelope (pos={:?}, sdf={sd})",
            ser.center
        );
        if ct == CellType::CnidarianCnidocyte {
            let (nsd, _) = cnidocyte_nematocyst_sdf_and_normal(ser.center, &w.morphology);
            assert!(
                nsd > 0.25,
                "Cnidocyte Smooth ER collided with nematocyst capsule (pos={:?}, nsd={nsd})",
                ser.center
            );
        }
    }

    // 3. ReptileOvum: ALL mobile organelles stay strictly inside apical germinal disc (blastodisc) above macrolecithal yolk
    let mut ovum = IntracellularWorld::new_with_type(42, CellType::ReptileOvum);
    ovum.params.turgor_pressure_mpa = 0.78;
    ovum.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
    for _ in 0..12 {
        ovum.step_physics(0.05);
    }
    let yolk_c = glam::Vec3::new(0.0, -0.7, 0.0);
    let yolk_r = 8.4 + 0.65 * ovum.params.turgor_pressure_mpa;
    for org in &ovum.mobile_organelles {
        let r_xz = (org.position_um.x.powi(2) + org.position_um.z.powi(2)).sqrt();
        let yd = org.position_um.distance(yolk_c);
        let sd = cell_envelope_sdf_only(org.position_um, &ovum.morphology, None);
        assert!(
            org.position_um.y >= 6.8 && r_xz <= 5.6 && yd >= yolk_r && sd < -0.10,
            "ReptileOvum organelle {:?} drifted outside apical blastodisc (pos={:?}, r_xz={r_xz}, yd={yd}, yolk_r={yolk_r}, sdf={sd})",
            org.kind,
            org.position_um
        );
    }

    // 4. MarineDiatom opaline biogenic silica shader pattern_id == 18 + Bacterium Gram-negative double-shell envelope
    assert!(
        CELL_PBR_WGSL.contains("pattern_id == 18"),
        "CELL_PBR_WGSL should implement pattern_id == 18 for diatom opaline silica frustule"
    );
    let diatom = IntracellularWorld::new_with_type(42, CellType::MarineDiatom);
    let mut diatom_cache = MembraneMeshCache::default();
    diatom_cache.update_if_needed(&diatom);
    assert!(
        diatom_cache
            .vertices
            .iter()
            .any(|v| (v.mat_params[3] - 18.0).abs() < 0.01),
        "MarineDiatom frustule surface should emit pattern_id == 18"
    );

    let bact = IntracellularWorld::new_with_type(42, CellType::Bacterium);
    let mut bact_cache = MembraneMeshCache::default();
    bact_cache.update_if_needed(&bact);
    // Inner plasma membrane (37*49=1813) + outer peptidoglycan/LPS wall (37*49=1813) = 3626 verts
    assert!(
        bact_cache.vertices.len() >= 3600,
        "Bacterium should emit double-shell inner membrane + Gram-negative peptidoglycan/LPS wall (got {} verts)",
        bact_cache.vertices.len()
    );
}

#[test]
fn reptile_blastodisc_golgi_diatom_cutaway_guard_hoops_and_dino_horns() {
    use cyto_hearth::organelles::cell_envelope_sdf_only;
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    // 1. ReptileOvum: compact blastodisc Golgi + tangential blastodisc mitochondria stay strictly inside vitelline dome
    let mut ovum = IntracellularWorld::new_with_type(42, CellType::ReptileOvum);
    ovum.params.turgor_pressure_mpa = 0.78;
    ovum.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
    for _ in 0..12 {
        ovum.step_physics(0.05);
    }
    let mut ovum_frame = Scene3DFrame::default();
    assemble_scene_3d(&ovum, None, &mut ovum_frame);
    let ovum_golgi = ovum_frame
        .pickables
        .iter()
        .find(|p| p.kind == OrganelleKind::GolgiApparatus)
        .expect("ReptileOvum should expose Blastodisc Golgi pickable");
    let golgi_sdf = cell_envelope_sdf_only(ovum_golgi.center, &ovum.morphology, None);
    assert!(
        golgi_sdf < -1.2 && ovum_golgi.center.y >= 7.8,
        "ReptileOvum Blastodisc Golgi should sit deeply inside apical vitelline dome (pos={:?}, sdf={golgi_sdf})",
        ovum_golgi.center
    );
    let mut ovum_cache = MembraneMeshCache::default();
    ovum_cache.update_if_needed(&ovum);
    for v in ovum_cache.opaque_vertices.iter() {
        // Every opaque blastodisc Golgi/ER/Latebra vertex stays strictly inside the R = 11.0 vitelline dome
        let p = glam::Vec3::from_array(v.pos);
        assert!(
            p.length() < ovum.morphology.half_axis_x_um - 0.15,
            "ReptileOvum opaque ultrastructure vertex escaped vitelline membrane (pos={p:?}, r={})",
            p.length()
        );
    }
    for org in ovum
        .mobile_organelles
        .iter()
        .filter(|o| o.kind == OrganelleKind::Mitochondrion)
    {
        let half_len = org.radius_um * org.aspect_ratio;
        let tip_a = org.position_um + (org.orientation * glam::Vec3::X) * half_len;
        let tip_b = org.position_um - (org.orientation * glam::Vec3::X) * half_len;
        let sdf_a = cell_envelope_sdf_only(tip_a, &ovum.morphology, None);
        let sdf_b = cell_envelope_sdf_only(tip_b, &ovum.morphology, None);
        assert!(
            sdf_a < -0.05 && sdf_b < -0.05,
            "ReptileOvum mitochondrion pole protruded past vitelline dome (pos={:?}, sdf_a={sdf_a}, sdf_b={sdf_b})",
            org.position_um
        );
    }

    // 2. MarineDiatom: cutaway-clipped epitheca silica ribs/pores (mat_params.x == 2.25) + zero mitochondria tips piercing frustule
    let mut diatom = IntracellularWorld::new_with_type(42, CellType::MarineDiatom);
    diatom.params.turgor_pressure_mpa = 0.72;
    diatom.set_cell_cycle_stage(CellCycleStage::G1Growth);
    for _ in 0..10 {
        diatom.step_physics(0.05);
    }
    let mut diatom_frame = Scene3DFrame::default();
    assemble_scene_3d(&diatom, None, &mut diatom_frame);
    let clipped_epitheca_caps = diatom_frame
        .opaque_capsules
        .iter()
        .filter(|inst| (inst.mat_params[0] - 2.25).abs() < 0.01)
        .count();
    assert!(
        clipped_epitheca_caps >= 60,
        "MarineDiatom epitheca silica rim/costae should use cutaway-clipped mat_params.x = 2.25 (got {clipped_epitheca_caps})"
    );
    let clipped_epitheca_pores = diatom_frame
        .opaque_spheres
        .iter()
        .filter(|inst| (inst.mat_params[0] - 2.25).abs() < 0.01)
        .count();
    assert_eq!(
        clipped_epitheca_pores, 36,
        "MarineDiatom 36 epitheca areolae pores should use cutaway-clipped mat_params.x = 2.25"
    );
    for org in diatom
        .mobile_organelles
        .iter()
        .filter(|o| o.kind == OrganelleKind::Mitochondrion)
    {
        let half_len = org.radius_um * org.aspect_ratio;
        let tip_a = org.position_um + (org.orientation * glam::Vec3::X) * half_len;
        let tip_b = org.position_um - (org.orientation * glam::Vec3::X) * half_len;
        let sdf_a = cell_envelope_sdf_only(tip_a, &diatom.morphology, None);
        let sdf_b = cell_envelope_sdf_only(tip_b, &diatom.morphology, None);
        assert!(
            sdf_a < -0.05 && sdf_b < -0.05,
            "MarineDiatom mitochondrion tip pierced silica frustule (pos={:?}, sdf_a={sdf_a}, sdf_b={sdf_b})",
            org.position_um
        );
    }

    // 3. PlantGuardCell: primary guard cell radial cellulose microfibril hoops use cutaway-clipped mat_params.x = 2.25
    let guard = IntracellularWorld::new_with_type(42, CellType::PlantGuardCell);
    let mut guard_frame = Scene3DFrame::default();
    assemble_scene_3d(&guard, None, &mut guard_frame);
    let clipped_hoops = guard_frame
        .opaque_capsules
        .iter()
        .filter(|inst| (inst.mat_params[0] - 2.25).abs() < 0.01)
        .count();
    assert_eq!(
        clipped_hoops,
        7 * 36,
        "PlantGuardCell primary 7x36 radial cellulose microfibril hoops should use cutaway-clipped mat_params.x = 2.25"
    );

    // 4. Dinoflagellate: flush surface-anchored apical & antapical thecal horns stay exterior to the hypotheca/epitheca
    let dino = IntracellularWorld::new_with_type(42, CellType::Dinoflagellate);
    let mut dino_cache = MembraneMeshCache::default();
    dino_cache.update_if_needed(&dino);
    let horn_verts: Vec<glam::Vec3> = dino_cache
        .vertices
        .iter()
        .filter(|v| (v.mat_params[0] - 5.0).abs() < 0.01)
        .map(|v| glam::Vec3::from_array(v.pos))
        .collect();
    assert!(
        horn_verts.len() >= 400,
        "Dinoflagellate should emit swept apical & paired antapical thecal horn vertices"
    );
    let min_horn_sdf = horn_verts
        .iter()
        .map(|&p| cell_envelope_sdf_only(p, &dino.morphology, None))
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_horn_sdf > -0.15,
        "Dinoflagellate thecal horns should anchor flush on the shell without dangling inside (min_sdf={min_horn_sdf})"
    );
}

#[test]
fn smooth_er_clears_compartments_dino_horns_flush_and_ovum_blastodisc_strict() {
    use cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM;
    use cyto_hearth::organelles::{
        active_nuclei_spheres, active_plant_vacuoles, cell_envelope_sdf_only,
        cnidocyte_nematocyst_sdf_and_normal, vacuole_sdf_and_normal,
    };
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    // 1. Compartment-aware Smooth ER routing clears every active nucleus, plant vacuole,
    //    cnidocyte nematocyst, and reptile yolk across representative eukaryotic lineages.
    let ser_col = OrganelleKind::SmoothEr.rgba_f32();
    for ct in [
        CellType::AnimalSomatic,
        CellType::PlantParenchyma,
        CellType::PlantGuardCell,
        CellType::AlveolarPneumocyte,
        CellType::Dinoflagellate,
        CellType::CnidarianCnidocyte,
        CellType::ReptileOvum,
    ] {
        let world = IntracellularWorld::new_with_type(42, ct);
        let mut frame = Scene3DFrame::default();
        assemble_scene_3d(&world, None, &mut frame);
        let nuclei = active_nuclei_spheres(&world.morphology, BASELINE_NUCLEUS_RADIUS_UM);
        let vacuoles = if matches!(ct, CellType::PlantParenchyma | CellType::PlantGuardCell) {
            active_plant_vacuoles(&world.morphology)
        } else {
            Vec::new()
        };

        let ser_caps: Vec<_> = frame
            .opaque_capsules
            .iter()
            .filter(|inst| {
                (inst.mat_params[0] - 4.0).abs() < 0.01
                    && (inst.mat_params[1] - 0.35).abs() < 0.01
                    && (inst.base_color[0] - ser_col[0]).abs() < 0.02
                    && (inst.base_color[1] - ser_col[1]).abs() < 0.02
                    && (inst.base_color[2] - ser_col[2]).abs() < 0.02
            })
            .collect();
        assert!(
            ser_caps.len() >= 15,
            "{ct:?} should emit routed Smooth ER capsule segments (got {})",
            ser_caps.len()
        );
        for inst in &ser_caps {
            let mid = glam::Vec3::new(
                inst.model_cols[3][0],
                inst.model_cols[3][1],
                inst.model_cols[3][2],
            );
            let half_axis = glam::Vec3::new(
                inst.model_cols[0][0],
                inst.model_cols[0][1],
                inst.model_cols[0][2],
            );
            for pt in [mid - half_axis, mid, mid + half_axis] {
                for &(nc, nr) in &nuclei {
                    let dist = pt.distance(nc);
                    assert!(
                        dist >= nr + 0.05,
                        "{ct:?} Smooth ER tubule impaled nuclear envelope (pt={pt:?}, nuc_c={nc:?}, dist={dist:.3}, nr={nr:.3})"
                    );
                }
                for &(vc, vr) in &vacuoles {
                    let (v_sdf, _) = vacuole_sdf_and_normal(pt, vc, vr, &world.morphology);
                    assert!(
                        v_sdf >= 0.0,
                        "{ct:?} Smooth ER tubule pierced plant vacuole tonoplast (pt={pt:?}, v_sdf={v_sdf:.3})"
                    );
                }
                if ct == CellType::CnidarianCnidocyte {
                    let (c_sdf, _) = cnidocyte_nematocyst_sdf_and_normal(pt, &world.morphology);
                    assert!(
                        c_sdf >= 0.0,
                        "Cnidocyte Smooth ER tubule pierced pressurized nematocyst capsule (pt={pt:?}, c_sdf={c_sdf:.3})"
                    );
                }
            }
        }
    }

    // 2. Dinoflagellate swept apical & paired antapical thecal horns have finite unit normals and flush exterior bases
    let dino = IntracellularWorld::new_with_type(42, CellType::Dinoflagellate);
    let mut dino_cache = MembraneMeshCache::default();
    dino_cache.update_if_needed(&dino);
    let mut min_horn_sdf = f32::INFINITY;
    let mut horn_count = 0usize;
    for v in dino_cache
        .vertices
        .iter()
        .filter(|v| (v.mat_params[0] - 5.0).abs() < 0.01)
    {
        horn_count += 1;
        let p = glam::Vec3::from_array(v.pos);
        let n = glam::Vec3::from_array(v.normal);
        assert!(
            p.is_finite() && n.is_finite() && (n.length() - 1.0).abs() < 0.05,
            "Dinoflagellate horn vertex should have finite unit normal (pos={p:?}, n={n:?})"
        );
        min_horn_sdf = min_horn_sdf.min(cell_envelope_sdf_only(p, &dino.morphology, None));
    }
    assert!(horn_count >= 900, "Expected rich swept horn meshes (got {horn_count})");
    assert!(
        min_horn_sdf > -0.10,
        "Dinoflagellate flared horn collars should stay flush/exterior to the thecal shell (min_sdf={min_horn_sdf:.4})"
    );

    // 3. ReptileOvum: every mobile organelle stays strictly inside the apical blastodisc meniscus ellipsoid & outside yolk
    for turgor in [0.40_f32, 0.72_f32] {
        let mut ovum = IntracellularWorld::new_with_type(42, CellType::ReptileOvum);
        ovum.params.turgor_pressure_mpa = turgor;
        ovum.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
        for _ in 0..15 {
            ovum.step_physics(0.05);
        }
        let yolk_c = glam::Vec3::new(0.0, -0.7, 0.0);
        let yolk_r = 8.4 + 0.65 * turgor;
        let disc_c = glam::Vec3::new(0.0, 8.58, 0.0);
        let disc_r = glam::Vec3::new(4.55, 1.15, 4.35);
        for org in &ovum.mobile_organelles {
            let q = (org.position_um - disc_c) / disc_r;
            assert!(
                q.length() <= 1.02,
                "ReptileOvum organelle spilled outside apical blastodisc meniscus (kind={:?}, pos={:?}, q_len={:.3})",
                org.kind,
                org.position_um,
                q.length()
            );
            assert!(
                org.position_um.distance(yolk_c) > yolk_r + 0.05,
                "ReptileOvum organelle entered macrolecithal yolk mass (kind={:?}, pos={:?})",
                org.kind,
                org.position_um
            );
        }
    }
}

#[test]
fn erythrocyte_geodesic_spectrin_sperm_sheath_bacterium_peptidoglycan_and_ovum_latebra() {
    use cyto_hearth::constants::BASELINE_NUCLEUS_RADIUS_UM;
    use cyto_hearth::organelles::{active_nuclei_spheres, cell_envelope_sdf_only};
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame, CELL_PBR_WGSL};

    // 1. WGSL exposes pattern_id == 19 (spermatozoon mitochondrial gyres) and pattern_id == 20 (peptidoglycan/LPS envelope)
    assert!(CELL_PBR_WGSL.contains("pattern_id == 19"));
    assert!(CELL_PBR_WGSL.contains("pattern_id == 20"));

    // 2. Erythrocyte: 3-tier staggered triangulated geodesic spectrin-actin-ankyrin mesh clipped cleanly & strictly inside biconcave envelope
    let rbc = IntracellularWorld::new_with_type(42, CellType::Erythrocyte);
    let mut rbc_frame = Scene3DFrame::default();
    assemble_scene_3d(&rbc, None, &mut rbc_frame);
    let clipped_spectrin_caps: Vec<_> = rbc_frame
        .opaque_capsules
        .iter()
        .filter(|inst| (inst.mat_params[0] - 2.25).abs() < 0.01)
        .collect();
    assert!(
        clipped_spectrin_caps.len() >= 140,
        "Erythrocyte triangulated geodesic spectrin cortex should emit rich cutaway-clipped struts (got {})",
        clipped_spectrin_caps.len()
    );
    for inst in &clipped_spectrin_caps {
        let mid = glam::Vec3::new(inst.model_cols[3][0], inst.model_cols[3][1], inst.model_cols[3][2]);
        let sd = cell_envelope_sdf_only(mid, &rbc.morphology, None);
        assert!(
            sd < -0.04,
            "Erythrocyte spectrin geodesic strut escaped biconcave plasma membrane (mid={mid:?}, sdf={sd})"
        );
    }

    // 3. Spermatozoon: tapered midpiece sheath connects smoothly to Jensen's ring/annulus & mitochondrial helix uses pattern_id == 19
    let sperm = IntracellularWorld::new_with_type(42, CellType::Spermatozoon);
    let mut sperm_frame = Scene3DFrame::default();
    assemble_scene_3d(&sperm, None, &mut sperm_frame);
    let mito_helix_count = sperm_frame
        .opaque_capsules
        .iter()
        .filter(|inst| (inst.mat_params[3] - 19.0).abs() < 0.01)
        .count();
    assert_eq!(
        mito_helix_count, 72,
        "Spermatozoon 72 helical mitochondrial sheath segments should emit pattern_id == 19"
    );
    let mut sperm_cache = MembraneMeshCache::default();
    sperm_cache.update_if_needed(&sperm);
    let annulus_ring_max_r = sperm_cache
        .vertices
        .iter()
        .filter(|v| v.pos[0] > 10.70)
        .map(|v| v.pos[1].hypot(v.pos[2]))
        .fold(0.0_f32, f32::max);
    assert!(
        annulus_ring_max_r > 0.20 && annulus_ring_max_r < 0.48,
        "Spermatozoon midpiece membrane should taper smoothly down to Jensen's ring/annulus (max_r={annulus_ring_max_r})"
    );

    // 4. Bacterium: Gram-negative peptidoglycan/LPS outer shell uses pattern_id == 20 & double-braided nucleoid stays strictly inside inner membrane
    let bact = IntracellularWorld::new_with_type(42, CellType::Bacterium);
    let mut bact_cache = MembraneMeshCache::default();
    bact_cache.update_if_needed(&bact);
    assert!(
        bact_cache.vertices.iter().any(|v| (v.mat_params[3] - 20.0).abs() < 0.01),
        "Bacterium outer peptidoglycan/LPS shell should emit pattern_id == 20"
    );
    let mut bact_frame = Scene3DFrame::default();
    assemble_scene_3d(&bact, None, &mut bact_frame);
    assert!(
        bact_frame.opaque_capsules.len() >= 340,
        "Bacterium should render double-braided supercoiled nucleoid, plasmids, basal bodies, flagella, and pili (got {})",
        bact_frame.opaque_capsules.len()
    );

    // 5. ReptileOvum: germinal vesicle sits strictly inside apical blastodisc dome & opaque Latebra emits pattern_id == 15
    let ovum = IntracellularWorld::new_with_type(42, CellType::ReptileOvum);
    let ovum_nuclei = active_nuclei_spheres(&ovum.morphology, BASELINE_NUCLEUS_RADIUS_UM);
    assert_eq!(ovum_nuclei.len(), 1);
    let (nuc_c, nuc_r) = ovum_nuclei[0];
    assert!(
        nuc_c.y + nuc_r <= 9.73 && nuc_c.y - nuc_r >= 7.40,
        "ReptileOvum germinal vesicle must stay strictly cradled inside the apical blastodisc meniscus (c={nuc_c:?}, r={nuc_r})"
    );
    let mut ovum_cache = MembraneMeshCache::default();
    ovum_cache.update_if_needed(&ovum);
    assert!(
        ovum_cache.opaque_vertices.iter().any(|v| (v.mat_params[3] - 15.0).abs() < 0.01),
        "ReptileOvum White-Yolk Latebra mesh should emit lipovitellin stratification pattern_id == 15"
    );
}

#[test]
fn dino_thecal_armor_photoreceptor_calyceal_and_guard_cell_parity() {
    use cyto_hearth::organelles::cell_envelope_sdf_only;
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame, CELL_PBR_WGSL};

    // 1. WGSL exposes pattern_id == 21 (Dinoflagellate cellulosic thecal armor plates) across PBR, Confocal & Cryo-EM
    assert!(
        CELL_PBR_WGSL.matches("pattern_id == 21").count() >= 3,
        "WGSL should handle pattern_id == 21 in PBR, Confocal, and Cryo-EM modes"
    );

    // 2. Dinoflagellate: main theca & swept apical/antapical horns emit pattern_id == 21 with zero backwards-folded interior caps
    let mut dino = IntracellularWorld::new_with_type(42, CellType::Dinoflagellate);
    dino.set_cell_cycle_stage(CellCycleStage::Movement);
    for _ in 0..15 {
        dino.step_physics(0.05);
    }
    let mut dino_cache = MembraneMeshCache::default();
    dino_cache.update_if_needed(&dino);
    let theca_verts = dino_cache
        .vertices
        .iter()
        .filter(|v| (v.mat_params[3] - 21.0).abs() < 0.01)
        .count();
    assert!(
        theca_verts >= 2400,
        "Dinoflagellate shell + horns should emit rich pattern_id == 21 vertices (got {theca_verts})"
    );
    let min_horn_sdf = dino_cache
        .vertices
        .iter()
        .filter(|v| (v.mat_params[0] - 5.0).abs() < 0.01 && (v.mat_params[3] - 21.0).abs() < 0.01)
        .map(|v| cell_envelope_sdf_only(glam::Vec3::from_array(v.pos), &dino.morphology, None))
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_horn_sdf >= -0.02,
        "Dinoflagellate non-folding swept horns must stay flush/exterior to theca (min_sdf={min_horn_sdf:.4})"
    );
    for org in &dino.mobile_organelles {
        if matches!(org.kind, OrganelleKind::Mitochondrion | OrganelleKind::Chloroplast) {
            let half_ext = org.orientation * glam::Vec3::new(org.radius_um * org.aspect_ratio, 0.0, 0.0);
            let sdf_a = cell_envelope_sdf_only(org.position_um + half_ext, &dino.morphology, None);
            let sdf_b = cell_envelope_sdf_only(org.position_um - half_ext, &dino.morphology, None);
            assert!(
                sdf_a <= 0.05 && sdf_b <= 0.05,
                "Dinoflagellate {:?} tip pierced thecal wall (pos={:?}, sdf_a={sdf_a:.3}, sdf_b={sdf_b:.3})",
                org.kind,
                org.position_um
            );
        }
    }

    // 3. Photoreceptor: cutaway-clipped calyceal processes + zero inner-segment mitochondrial pole protrusion
    let mut pr = IntracellularWorld::new_with_type(42, CellType::Photoreceptor);
    pr.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
    for _ in 0..15 {
        pr.step_physics(0.05);
    }
    let mut pr_frame = Scene3DFrame::default();
    assemble_scene_3d(&pr, None, &mut pr_frame);
    let calyceal_caps = pr_frame
        .opaque_capsules
        .iter()
        .filter(|inst| (inst.mat_params[0] - 2.25).abs() < 0.01)
        .count();
    assert_eq!(
        calyceal_caps, 16,
        "Photoreceptor should emit 8x2 cutaway-clipped calyceal process segments (got {calyceal_caps})"
    );
    for org in &pr.mobile_organelles {
        if org.kind == OrganelleKind::Mitochondrion {
            let half_ext = org.orientation * glam::Vec3::new(org.radius_um * org.aspect_ratio, 0.0, 0.0);
            let sdf_a = cell_envelope_sdf_only(org.position_um + half_ext, &pr.morphology, None);
            let sdf_b = cell_envelope_sdf_only(org.position_um - half_ext, &pr.morphology, None);
            assert!(
                sdf_a <= 0.05 && sdf_b <= 0.05,
                "Photoreceptor mitochondrion tip pierced inner-segment wall (pos={:?}, sdf_a={sdf_a:.3}, sdf_b={sdf_b:.3})",
                org.position_um
            );
        }
    }

    // 4. PlantGuardCell: smooth opposing wall in MembraneMeshCache, NPC-pored opposing nucleus + mitochondria, zero primary organelle clipping
    let mut guard = IntracellularWorld::new_with_type(42, CellType::PlantGuardCell);
    guard.set_cell_cycle_stage(CellCycleStage::Environment);
    for _ in 0..15 {
        guard.step_physics(0.05);
    }
    let mut guard_cache = MembraneMeshCache::default();
    guard_cache.update_if_needed(&guard);
    let opp_wall_verts = guard_cache
        .vertices
        .iter()
        .filter(|v| v.pos[0] > guard.morphology.half_axis_x_um + 1.0)
        .count();
    assert!(
        opp_wall_verts >= 1000,
        "PlantGuardCell Environment mode should emit smooth opposing ellipsoid mesh vertices (got {opp_wall_verts})"
    );
    let mut guard_frame = Scene3DFrame::default();
    assemble_scene_3d(&guard, None, &mut guard_frame);
    assert!(
        guard_frame
            .translucent_spheres
            .iter()
            .any(|s| s.model_cols[3][0] > guard.morphology.half_axis_x_um + 1.0 && (s.mat_params[3] - 3.0).abs() < 0.01),
        "Opposing guard cell nucleus should use NPC-pored pattern_id == 3"
    );
    let opp_mitos = guard_frame
        .opaque_mitos
        .iter()
        .filter(|m_inst| m_inst.model_cols[3][0] > guard.morphology.half_axis_x_um + 1.0)
        .count();
    assert_eq!(opp_mitos, 6, "Opposing guard cell should render 6 anatomical mitochondria");
    for org in &guard.mobile_organelles {
        if matches!(org.kind, OrganelleKind::Mitochondrion | OrganelleKind::Chloroplast) {
            let half_ext = org.orientation * glam::Vec3::new(org.radius_um * org.aspect_ratio, 0.0, 0.0);
            let sdf_a = cell_envelope_sdf_only(org.position_um + half_ext, &guard.morphology, None);
            let sdf_b = cell_envelope_sdf_only(org.position_um - half_ext, &guard.morphology, None);
            assert!(
                sdf_a <= 0.05 && sdf_b <= 0.05,
                "PlantGuardCell {:?} tip pierced guard cell wall (pos={:?}, sdf_a={sdf_a:.3}, sdf_b={sdf_b:.3})",
                org.kind,
                org.position_um
            );
        }
    }
}

#[test]
fn tissue_environment_parity_bacterium_frenet_nucleoid_and_oocyte_mii_cap() {
    use cyto_hearth::organelles::cell_envelope_sdf_only;
    use cyto_hearth::renderer::{assemble_scene_3d, Scene3DFrame};

    // 1. Bacterium: 168-segment Frenet-frame double-braided nucleoid + 4 coupled transcription-translation polysomes
    //    stay strictly inside the inner cytoplasmic membrane
    let bact = IntracellularWorld::new_with_type(42, CellType::Bacterium);
    let mut bact_frame = Scene3DFrame::default();
    assemble_scene_3d(&bact, None, &mut bact_frame);
    let dna_caps: Vec<_> = bact_frame
        .opaque_capsules
        .iter()
        .filter(|inst| {
            inst.base_color[0] > 0.65
                && ((inst.base_color[2] - 0.88).abs() < 0.02
                    || (inst.base_color[2] - 0.84).abs() < 0.02)
        })
        .collect();
    assert_eq!(
        dna_caps.len(),
        336,
        "Bacterium Frenet-frame double-braided nucleoid should emit 2x168 segments (got {})",
        dna_caps.len()
    );
    for inst in &dna_caps {
        let p = glam::Vec3::new(inst.model_cols[3][0], inst.model_cols[3][1], inst.model_cols[3][2]);
        let sd = cell_envelope_sdf_only(p, &bact.morphology, None);
        assert!(
            sd < -0.25,
            "Bacterium nucleoid segment protruded too close to inner membrane (pos={p:?}, sdf={sd:.3})"
        );
    }
    let mrna_caps = bact_frame
        .opaque_capsules
        .iter()
        .filter(|inst| {
            (inst.base_color[0] - 0.96).abs() < 0.02
                && (inst.base_color[1] - 0.84).abs() < 0.02
                && (inst.base_color[2] - 0.42).abs() < 0.02
        })
        .count();
    assert_eq!(
        mrna_caps, 16,
        "Bacterium should emit 4x4 coupled transcription-translation nascent mRNA segments (got {mrna_caps})"
    );

    // 2. HumanOocyte: curved pattern_id=10 MII spindle fibers, pattern_id=6 Giemsa sister-chromatid dyads,
    //    cortical F-actin cap, & Cortical Granule-Free Domain (CGFD) directly above the MII spindle
    let oocyte = IntracellularWorld::new_with_type(42, CellType::HumanOocyte);
    let mut oocyte_frame = Scene3DFrame::default();
    assemble_scene_3d(&oocyte, None, &mut oocyte_frame);
    let mii_center = glam::Vec3::new(2.6, oocyte.morphology.half_axis_x_um - 2.35, 0.45);
    let mii_dyads = oocyte_frame
        .opaque_capsules
        .iter()
        .filter(|inst| {
            (inst.mat_params[3] - 6.0).abs() < 0.01
                && glam::Vec3::new(inst.model_cols[3][0], inst.model_cols[3][1], inst.model_cols[3][2])
                    .distance(mii_center)
                    < 1.5
        })
        .count();
    assert_eq!(
        mii_dyads, 20,
        "HumanOocyte MII metaphase plate should emit 10x2 Giemsa-banded sister-chromatid dyad arms (got {mii_dyads})"
    );
    let cortical_granules: Vec<glam::Vec3> = oocyte_frame
        .opaque_spheres
        .iter()
        .filter(|inst| {
            inst.mat_params[0] > 2.1
                && inst.mat_params[0] < 2.4
                && (inst.base_color[0] - 0.96).abs() < 0.02
                && (inst.base_color[1] - 0.78).abs() < 0.02
        })
        .map(|inst| glam::Vec3::new(inst.model_cols[3][0], inst.model_cols[3][1], inst.model_cols[3][2]))
        .collect();
    assert!(
        cortical_granules.len() >= 28,
        "HumanOocyte should retain >= 28 cutaway-clipped docked cortical granules outside CGFD (got {})",
        cortical_granules.len()
    );
    for p in &cortical_granules {
        assert!(
            p.distance(mii_center) >= 2.80,
            "HumanOocyte cortical granule violated Cortical Granule-Free Domain over MII spindle (pos={p:?}, dist={:.3})",
            p.distance(mii_center)
        );
    }

    // 3. Tissue-Environment Neighbor Ultrastructural Parity (Enterocyte, AlveolarPneumocyte, Neuron)
    let mut ent = IntracellularWorld::new_with_type(42, CellType::IntestinalEnterocyte);
    ent.set_cell_cycle_stage(CellCycleStage::Environment);
    ent.step_physics(0.05);
    let mut ent_frame = Scene3DFrame::default();
    assemble_scene_3d(&ent, None, &mut ent_frame);
    let ent_nb_nucs = ent_frame
        .translucent_spheres
        .iter()
        .filter(|s| s.model_cols[3][0].abs() > ent.morphology.half_axis_x_um + 1.0 && (s.mat_params[3] - 3.0).abs() < 0.01)
        .count();
    assert_eq!(ent_nb_nucs, 2, "Flanking enterocytes should render NPC-pored nuclei (pattern_id = 3)");
    let ent_nb_mitos = ent_frame
        .opaque_mitos
        .iter()
        .filter(|m_inst| m_inst.model_cols[3][0].abs() > ent.morphology.half_axis_x_um + 1.0)
        .count();
    assert_eq!(ent_nb_mitos, 12, "Flanking enterocytes should render 2x6 anatomical mitochondria");

    let mut alv = IntracellularWorld::new_with_type(42, CellType::AlveolarPneumocyte);
    alv.set_cell_cycle_stage(CellCycleStage::Environment);
    alv.step_physics(0.05);
    let mut alv_frame = Scene3DFrame::default();
    assemble_scene_3d(&alv, None, &mut alv_frame);
    let alv_nb_nucs = alv_frame
        .translucent_spheres
        .iter()
        .filter(|s| s.model_cols[3][0].abs() > alv.morphology.half_axis_x_um + 1.0 && (s.mat_params[3] - 3.0).abs() < 0.01)
        .count();
    assert_eq!(alv_nb_nucs, 2, "Flanking Type I & II pneumocytes should render NPC-pored nuclei (pattern_id = 3)");
    let alv_nb_lamellar = alv_frame
        .opaque_spheres
        .iter()
        .filter(|s| s.model_cols[3][0] > alv.morphology.half_axis_x_um + 1.0 && (s.mat_params[3] - 13.0).abs() < 0.01)
        .count();
    assert_eq!(alv_nb_lamellar, 5, "Flanking Type II pneumocyte should render 5 DPPC lamellar bodies (pattern_id = 13)");

    let mut neu = IntracellularWorld::new_with_type(42, CellType::MammalianNeuron);
    neu.set_cell_cycle_stage(CellCycleStage::Environment);
    neu.step_physics(0.05);
    let mut neu_frame = Scene3DFrame::default();
    assemble_scene_3d(&neu, None, &mut neu_frame);
    let glia_nucs = neu_frame
        .translucent_spheres
        .iter()
        .filter(|s| s.model_cols[3][1].abs() > 5.0 && (s.mat_params[3] - 3.0).abs() < 0.01)
        .count();
    assert_eq!(
        glia_nucs, 4,
        "Astrocytes (2), Oligodendrocyte (1), and Microglia (1) should each render translucent NPC-pored nuclei (got {glia_nucs})"
    );
}

#[test]
fn opposing_guard_cell_containment_seamless_horns_calyceal_waist_and_ctl_target_parity() {
    use cyto_hearth::organelles::{
        cell_envelope_sdf_only, guard_cell_x_shift, photoreceptor_radius_at_y,
    };
    use cyto_hearth::palette::ImmuneCellSubtype;
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame, CELL_PBR_WGSL};

    // 1. WGSL applies translucent attachment-seam skirt_fade before returning alpha
    assert!(
        CELL_PBR_WGSL.contains("skirt_fade"),
        "WGSL should include translucent skirt_fade for seamless thecal horn attachment"
    );

    // 2. Dinoflagellate: swept horn base skirts sit strictly exterior (min_horn_sdf >= 0.0) and fade alpha from 0.0
    let mut dino = IntracellularWorld::new_with_type(42, CellType::Dinoflagellate);
    dino.set_cell_cycle_stage(CellCycleStage::Movement);
    dino.step_physics(0.05);
    let mut dino_cache = MembraneMeshCache::default();
    dino_cache.update_if_needed(&dino);
    let horn_verts: Vec<_> = dino_cache
        .vertices
        .iter()
        .filter(|v| (v.mat_params[0] - 5.0).abs() < 0.01 && (v.mat_params[3] - 21.0).abs() < 0.01)
        .collect();
    assert!(!horn_verts.is_empty(), "Dinoflagellate should emit swept horn vertices");
    let min_horn_sdf = horn_verts
        .iter()
        .map(|v| cell_envelope_sdf_only(glam::Vec3::from_array(v.pos), &dino.morphology, None))
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_horn_sdf >= 0.0,
        "Dinoflagellate flushed thecal horn skirts must stay strictly exterior (min_sdf={min_horn_sdf:.4})"
    );
    let zero_alpha_skirt_verts = horn_verts.iter().filter(|v| v.color[3] <= 0.001).count();
    assert!(
        zero_alpha_skirt_verts >= 60,
        "Dinoflagellate apical + 2 antapical horn base rings should fade cleanly from alpha=0 (got {zero_alpha_skirt_verts})"
    );

    // 3. Photoreceptor: every cutaway-clipped calyceal process stays strictly inside photoreceptor_radius_at_y across waist
    let pr = IntracellularWorld::new_with_type(42, CellType::Photoreceptor);
    let mut pr_frame = Scene3DFrame::default();
    assemble_scene_3d(&pr, None, &mut pr_frame);
    let calyceal_caps: Vec<_> = pr_frame
        .opaque_capsules
        .iter()
        .filter(|inst| (inst.mat_params[0] - 2.25).abs() < 0.01)
        .collect();
    assert_eq!(calyceal_caps.len(), 16);
    for inst in &calyceal_caps {
        let p = glam::Vec3::new(inst.model_cols[3][0], inst.model_cols[3][1], inst.model_cols[3][2]);
        let r_xz = (p.x * p.x + p.z * p.z).sqrt();
        let env_r = photoreceptor_radius_at_y(p.y, &pr.morphology);
        assert!(
            r_xz < env_r - 0.08,
            "Photoreceptor calyceal process pierced outer waist membrane at y={:.2} (r_xz={r_xz:.3} >= env_r={env_r:.3})",
            p.y
        );
    }

    // 4. PlantGuardCell: all 6 opposing chloroplasts & 6 opposing mitochondria stay strictly inside the curved kidney opposing wall
    let mut guard = IntracellularWorld::new_with_type(42, CellType::PlantGuardCell);
    guard.set_cell_cycle_stage(CellCycleStage::Environment);
    guard.step_physics(0.05);
    let mut guard_frame = Scene3DFrame::default();
    assemble_scene_3d(&guard, None, &mut guard_frame);
    let pore_gap = 1.2 + 2.6 * guard.params.turgor_pressure_mpa;
    let opp_rx = 6.2_f32;
    let opp_ry = guard.morphology.radius_yz_um * 0.98;
    let opp_rz = 6.8_f32;
    let opp_x = guard.morphology.half_axis_x_um + pore_gap + opp_rx;
    let check_opp_inside = |p: glam::Vec3, label: &str| {
        let opp_shift = -guard_cell_x_shift(p.y, &guard.morphology);
        let lx = p.x - (opp_x + opp_shift);
        let lx_eff = if lx < 0.0 { lx * 1.18 } else { lx };
        let q = ((lx_eff / opp_rx).powi(2) + (p.y / opp_ry).powi(2) + (p.z / opp_rz).powi(2)).sqrt();
        assert!(
            q < 0.86,
            "Opposing PlantGuardCell {label} protruded too close to/outside curved kidney wall (pos={p:?}, q={q:.3})"
        );
    };
    let mut opp_chloro_count = 0usize;
    for inst in &guard_frame.opaque_chloros {
        let p = glam::Vec3::new(inst.model_cols[3][0], inst.model_cols[3][1], inst.model_cols[3][2]);
        if p.x > guard.morphology.half_axis_x_um + 1.0 {
            opp_chloro_count += 1;
            check_opp_inside(p, "chloroplast");
        }
    }
    assert_eq!(opp_chloro_count, 6);
    let mut opp_mito_count = 0usize;
    for inst in &guard_frame.opaque_mitos {
        let p = glam::Vec3::new(inst.model_cols[3][0], inst.model_cols[3][1], inst.model_cols[3][2]);
        if p.x > guard.morphology.half_axis_x_um + 1.0 {
            opp_mito_count += 1;
            check_opp_inside(p, "mitochondrion");
        }
    }
    assert_eq!(opp_mito_count, 6);

    // 5. CTL & NK Immunological Synapse Target Cell ultrastructural parity (NPC-pored nucleus + nucleolus + 4 mitochondria)
    for sub in [ImmuneCellSubtype::CytotoxicTCell, ImmuneCellSubtype::NkCell] {
        let mut imm = IntracellularWorld::new_with_type(42, CellType::ImmuneLeukocyte);
        imm.set_immune_subtype(sub);
        imm.params.turgor_pressure_mpa = 0.85;
        imm.step_physics(0.05);
        let mut frame = Scene3DFrame::default();
        assemble_scene_3d(&imm, None, &mut frame);
        let target_x_min = imm.morphology.half_axis_x_um + 1.5;
        let target_nucs = frame
            .translucent_spheres
            .iter()
            .filter(|s| s.model_cols[3][0] > target_x_min && (s.mat_params[3] - 3.0).abs() < 0.01)
            .count();
        assert_eq!(target_nucs, 1, "{sub:?} target cell should render translucent NPC-pored nuclear envelope");
        let target_nucleoli = frame
            .opaque_spheres
            .iter()
            .filter(|s| s.model_cols[3][0] > target_x_min && (s.mat_params[3] - 7.0).abs() < 0.01)
            .count();
        assert_eq!(target_nucleoli, 1, "{sub:?} target cell should render granular nucleolus");
        let target_mitos = frame
            .opaque_mitos
            .iter()
            .filter(|m_inst| m_inst.model_cols[3][0] > target_x_min)
            .count();
        assert_eq!(target_mitos, 4, "{sub:?} target cell should render 4 cristae-patterned mitochondria");
    }
}

#[test]
fn major_32_lineage_audit_invariants() {
    use cyto_hearth::cell_cycle::CellCycleStage;
    use cyto_hearth::organelles::{active_nuclei_spheres, cell_envelope_sdf_only};
    use cyto_hearth::palette::{CellType, OrganelleKind};
    use cyto_hearth::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    // 1. All 32 lineages render cleanly across G0, Environment, Movement (if motile), and FinalCytokinesis (if cycling)
    for ct in CellType::ALL {
        let mut stages = vec![CellCycleStage::G0Quiescence, CellCycleStage::Environment];
        if !ct.is_always_stationary() {
            stages.push(CellCycleStage::Movement);
        }
        if !ct.is_post_mitotic_g0() {
            stages.push(CellCycleStage::FinalCytokinesis);
        }
        for stage in stages {
            let mut w = IntracellularWorld::new_with_type(42, ct);
            w.set_cell_cycle_stage(stage);
            for _ in 0..4 {
                w.step_physics(0.05);
            }
            let mut cache = MembraneMeshCache::default();
            cache.update_if_needed(&w);
            assert!(
                !cache.vertices.is_empty() && !cache.indices.is_empty(),
                "{ct:?} stage {stage:?} produced empty membrane mesh"
            );
            let mut frame = Scene3DFrame::default();
            assemble_scene_3d(&w, None, &mut frame);
            let total_instances = frame.opaque_spheres.len()
                + frame.translucent_spheres.len()
                + frame.opaque_capsules.len()
                + frame.opaque_mitos.len()
                + frame.opaque_tori.len();
            assert!(
                total_instances >= 4,
                "{ct:?} stage {stage:?} assembled too few instances ({total_instances})"
            );
            if stage == CellCycleStage::Environment {
                assert!(
                    frame.opaque_capsules.len() + frame.opaque_spheres.len() + frame.opaque_tori.len() >= 12,
                    "{ct:?} Environment scene looks empty/sparse ({} total primitives)",
                    total_instances
                );
            }
            for s in frame
                .opaque_spheres
                .iter()
                .chain(frame.translucent_spheres.iter())
            {
                assert!(
                    s.model_cols[3][0].is_finite()
                        && s.model_cols[3][1].is_finite()
                        && s.model_cols[3][2].is_finite(),
                    "{ct:?} {stage:?} emitted non-finite sphere transform"
                );
            }
        }
    }

    // 2. Biological organelle relevance, ploidy, & zero OXPHOS on prokaryotes/anucleates
    assert!(!OrganelleKind::CellWallPlasmodesmata.present_in(CellType::Euglena));
    assert!(!OrganelleKind::CentralVacuole.present_in(CellType::Euglena));
    assert!(!OrganelleKind::RoughEr.present_in(CellType::Spermatozoon));
    assert!(!OrganelleKind::SynapticBoutonsVesicles.present_in(CellType::Spermatozoon));
    assert!(!CellType::Cardiomyocyte.is_always_stationary());

    for ct in [
        CellType::Bacterium,
        CellType::Cyanobacterium,
        CellType::Archaeon,
        CellType::Erythrocyte,
        CellType::Platelet,
    ] {
        let mut w = IntracellularWorld::new_with_type(42, ct);
        for _ in 0..8 {
            w.step_physics(0.05);
        }
        assert!(
            w.atp_production_mm_s < 0.15,
            "{ct:?} should rely on glycolysis without mitochondrial OXPHOS, got atp_production_mm_s={}",
            w.atp_production_mm_s
        );
        assert!(
            active_nuclei_spheres(&w.morphology, 2.6).is_empty() || ct.is_prokaryote(),
            "{ct:?} should not construct eukaryotic nuclear envelopes"
        );
    }

    // 3. All 8 interactive lineage triggers respond cleanly
    let expected_triggered = [
        CellType::CnidarianCnidocyte,
        CellType::Spermatozoon,
        CellType::PancreaticBeta,
        CellType::Platelet,
        CellType::Dinoflagellate,
        CellType::HumanOocyte,
        CellType::ReptileOvum,
        CellType::Adipocyte,
    ];
    for ct in expected_triggered {
        assert!(
            ct.has_interactive_trigger().is_some(),
            "{ct:?} missing interactive trigger label"
        );
        let mut w = IntracellularWorld::new_with_type(42, ct);
        let prev_turgor = w.params.turgor_pressure_mpa;
        w.trigger_lineage_action();
        for _ in 0..8 {
            w.step_physics(0.05);
        }
        if ct == CellType::Adipocyte {
            assert!(
                (w.params.turgor_pressure_mpa - prev_turgor).abs() > 0.2,
                "Adipocyte trigger should toggle White <-> Brown turgor/phenotype"
            );
        } else {
            assert!(
                w.morphology.cnidocyte_discharge > 0.25,
                "{ct:?} trigger failed to activate discharge/pulse wave ({})",
                w.morphology.cnidocyte_discharge
            );
        }
    }

    // 4. SkeletalMyocyte longitudinal MTs restored & Yeast FinalCytokinesis splits daughters
    let myo = IntracellularWorld::new_with_type(42, CellType::SkeletalMyocyte);
    assert!(
        myo.microtubules.len() >= 12,
        "SkeletalMyocyte must retain longitudinal non-centrosomal microtubules (got {})",
        myo.microtubules.len()
    );

    let mut yeast = IntracellularWorld::new_with_type(42, CellType::FungalBuddingYeast);
    yeast.set_cell_cycle_stage(CellCycleStage::FinalCytokinesis);
    for _ in 0..10 {
        yeast.step_physics(0.05);
    }
    assert!(
        yeast.morphology.abscission_complete,
        "FungalBuddingYeast FinalCytokinesis should reach separated daughter state"
    );

    // 5. Adipocyte White-Fat TAG lipid droplet exclusion (center=(1.35,0,0), r=5.65)
    let mut white_fat = IntracellularWorld::new_with_type(42, CellType::Adipocyte);
    white_fat.params.turgor_pressure_mpa = 0.22;
    for _ in 0..30 {
        white_fat.step_physics(0.05);
    }
    let droplet_center = glam::Vec3::new(1.35, 0.0, 0.0);
    for org in &white_fat.mobile_organelles {
        let d = org.position_um.distance(droplet_center);
        assert!(
            d >= 5.20,
            "White-Fat Adipocyte organelle {:?} penetrated unilocular TAG droplet (dist={d:.2})",
            org.kind
        );
        let sd = cell_envelope_sdf_only(org.position_um, &white_fat.morphology, None);
        assert!(sd <= 0.10, "Adipocyte organelle escaped envelope (sdf={sd:.2})");
    }
}

