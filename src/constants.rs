//! Grounded quantitative eukaryotic Animal, Plant, & Fungal (*Saccharomyces cerevisiae*) constants.
//!
//! Sources:
//! - Mammalian cell volume (`4,000 um^3`, BNID 105906) & Hepatocyte Table 12-1 fractions:
//!   <https://bionumbers.hms.harvard.edu/bionumber.aspx?s=n&v=2&id=105906>
//!   <https://bionumbers.hms.harvard.edu/files/Relative%20volumes%20occupied%20by%20the%20major%20compartments%20in%20a%20liver%20cell%20(hepatocyte).pdf>
//! - Plant mesophyll volume fractions (Vacuole `68%`, Chloroplasts `25.4%`, Cytosol `5.4%`, Mito `0.82%`),
//!   turgor (`0.3-1.0 MPa`, BNID 106012), plasmodesmata (`50 nm`, BNID 100593), & Myosin-XI (`7 um/s`, PMC151065):
//!   <https://bionumbers.hms.harvard.edu/search.aspx?trm=organelle>
//!   <https://bionumbers.hms.harvard.edu/bionumber.aspx?id=106012>
//!   <https://pmc.ncbi.nlm.nih.gov/articles/PMC151065/>
//! - Budding Yeast (*Saccharomyces cerevisiae*) diploid/adult cell volume (`67.5 - 86 um^3`, BNID 114948 & 111978),
//!   cell wall thickness (`70 +- 15 nm`, BNID 108266), and organelle volume fractions (Nucleus `6-11%`,
//!   Vacuole(s) `3-14%`, Mitochondria & Lipid Bodies `1-2%`, BNID 110469 & FIB-SEM BNID 113854):
//!   <https://bionumbers.hms.harvard.edu/bionumber.aspx?s=n&v=4&id=111978>
//!   <https://bionumbers.hms.harvard.edu/bionumber.aspx?s=n&v=1&id=108266>
//!   <https://bionumbers.hms.harvard.edu/bionumber.aspx?id=110469&ver=3&trm=MITOCHONDRIA&org=>
//! - Budding Yeast Closed Mitosis, Spindle Pole Bodies (SPBs), Septin Collar, Myo2p Actin Cables & Primary Septum:
//!   <https://pmc.ncbi.nlm.nih.gov/articles/PMC3374305/>, <https://pmc.ncbi.nlm.nih.gov/articles/PMC3512134/>,
//!   <https://pmc.ncbi.nlm.nih.gov/articles/PMC3384416/>, <https://pmc.ncbi.nlm.nih.gov/articles/PMC1594590/>

pub const KB_PN_UM_PER_K: f32 = 1.380_649e-5;

pub const BASELINE_CELL_VOLUME_UM3: f32 = 4000.0;
pub const BASELINE_PLANT_CELL_VOLUME_UM3: f32 = 12_500.0;
/// Untreated proliferating *Saccharomyces cerevisiae* diploid/adult volume (`~72 - 86 um^3`, BNID 111978 / 114948).
pub const BASELINE_YEAST_CELL_VOLUME_UM3: f32 = 72.0;
/// Free-living *Amoeba proteus* trophozoite volume (`9.36e+5 um^3`, BNID 117325; `3.4e+5` mitochondria/cell, BNID 117328).
pub const BASELINE_AMOEBA_CELL_VOLUME_UM3: f32 = 936_000.0;
/// Flowing *Amoeba proteus* endoplasmic Newtonian viscosity (`4.5 mPa*s` = `4.5 cP`, Rogers, Waigh & Lu 2008, PMC2275677).
pub const AMOEBA_ENDOPLASM_VISCOSITY_CP: f32 = 4.50;
/// *Amoeba proteus* Poiseuille endoplasmic fountain streaming peak velocity (`~5.0 um/s`, PMC2275677).
pub const AMOEBA_FOUNTAIN_VMAX_UM_PER_S: f32 = 5.00;
/// Multipolar mammalian neuron soma + proximal neurite volume (`~4,600 um^3` for ~20.6 um soma, PMC4322369).
pub const BASELINE_NEURON_CELL_VOLUME_UM3: f32 = 4_600.0;
/// Synaptic vesicle uniform diameter (`~40-45 nm`, PMC6971973 / PMC11228483).
pub const SYNAPTIC_VESICLE_DIAMETER_NM: f32 = 42.0;
/// Fast anterograde axonal transport speed (`0.1-1.79 um/s`, modeled `1.25 um/s`, PMC1415296).
pub const AXONAL_KINESIN_VMAX_UM_PER_S: f32 = 1.25;
/// Fast retrograde Dynein-Dynactin axonal transport speed (`0.1-2.86 um/s`, modeled `1.45 um/s`, PMC1415296).
pub const AXONAL_DYNEIN_VMAX_UM_PER_S: f32 = 1.45;
/// *Paramecium caudatum* slipper-body volume (`~2.4e5 um^3` for ~220 x 50 um cell, PMC8208649 / PMC8191957).
pub const BASELINE_PARAMECIUM_CELL_VOLUME_UM3: f32 = 240_000.0;
/// Somatic ciliary beat frequency in standard medium (`31.4 +/- 8.3 Hz`, oral groove `35.5 Hz`, PMC3907369).
pub const PARAMECIUM_CILIA_BEAT_HZ: f32 = 31.4;
/// *Paramecium* cytoplasmic cyclosis & Sto4p cytoproct-to-cytopharynx vesicle recycling speed (`~3.6 um/s`, PMC3623435).
pub const PARAMECIUM_CYCLOSIS_VMAX_UM_PER_S: f32 = 3.60;
/// *Toxoplasma gondii* crescent tachyzoite cell volume (`~16 um^3` for ~6 x 2 um zoite, PMC99006).
pub const BASELINE_APICOMPLEXAN_CELL_VOLUME_UM3: f32 = 16.0;
/// Unconventional class-XIV `TgMyoA` glideosome actin-sliding velocity (`5.2 um/s`, 5.3 nm step, PMC125985).
pub const APICOMPLEXAN_MYOA_GLIDE_UM_PER_S: f32 = 5.20;
/// Conoid diameter (`380 nm` = `0.38 um` across 14 spiral tubulin fibers, PMC2173456).
pub const APICOMPLEXAN_CONOID_DIAMETER_UM: f32 = 0.38;

pub const BASELINE_CELL_RADIUS_UM: f32 = 9.85;
pub const BASELINE_NUCLEUS_RADIUS_UM: f32 = 3.80;

/// Yeast Beta-1,3/1,6-glucan + mannoprotein + chitin wall thickness (`70 +- 15 nm`, BNID 108266).
pub const YEAST_CELL_WALL_THICKNESS_NM: f32 = 70.0;

pub const DEFAULT_TEMPERATURE_K: f32 = 310.15;
pub const DEFAULT_CYTOSOL_VISCOSITY_CP: f32 = 2.00;
pub const CP_TO_PN_S_PER_UM2: f32 = 1.0e-3;
pub const DEFAULT_CROWDING_FRACTION: f32 = 0.26;
pub const DEFAULT_ATP_MM: f32 = 3.0;
pub const DEFAULT_TURGOR_PRESSURE_MPA: f32 = 0.65;

pub const MOTOR_ATP_KM_MM: f32 = 0.08;
pub const KINESIN1_VMAX_UM_PER_S: f32 = 0.814;
pub const KINESIN1_STALL_FORCE_PN: f32 = 6.0;
pub const DYNEIN_VMAX_UM_PER_S: f32 = 1.00;
pub const DYNEIN_TEAM_FORCE_PN: f32 = 3.6;
pub const MYOSIN_XI_VMAX_UM_PER_S: f32 = 7.00;
pub const MYOSIN_XI_FORCE_PN: f32 = 0.5;
/// *S. cerevisiae* Class V Myosin (`Myo2p`) barbed-end polarized actin-cable velocity (`~2.5 - 3.2 um/s`).
pub const YEAST_MYO2_VMAX_UM_PER_S: f32 = 2.80;

pub const LYSOSOME_LUMEN_PH: f32 = 4.7;
pub const PLANT_VACUOLE_LUMEN_PH: f32 = 5.5;
pub const YEAST_VACUOLE_LUMEN_PH: f32 = 6.0;
pub const MITOCHONDRIA_MATRIX_PH: f32 = 8.0;
pub const CHLOROPLAST_STROMA_PH: f32 = 8.0;
pub const CYTOSOL_PH: f32 = 7.2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompartmentVolumeFractions {
    pub cytosol_pct: f32,
    pub mitochondria_pct: f32,
    pub rough_er_pct: f32,
    pub smooth_er_plus_golgi_pct: f32,
    pub nucleus_pct: f32,
    pub peroxisomes_pct: f32,
    pub lysosomes_pct: f32,
    pub endosomes_pct: f32,
}

pub const HEPATOCYTE_TABLE_12_1: CompartmentVolumeFractions = CompartmentVolumeFractions {
    cytosol_pct: 54.0,
    mitochondria_pct: 22.0,
    rough_er_pct: 9.0,
    smooth_er_plus_golgi_pct: 6.0,
    nucleus_pct: 6.0,
    peroxisomes_pct: 1.0,
    lysosomes_pct: 1.0,
    endosomes_pct: 1.0,
};

impl CompartmentVolumeFractions {
    pub fn total_pct(&self) -> f32 {
        self.cytosol_pct
            + self.mitochondria_pct
            + self.rough_er_pct
            + self.smooth_er_plus_golgi_pct
            + self.nucleus_pct
            + self.peroxisomes_pct
            + self.lysosomes_pct
            + self.endosomes_pct
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlantMesophyllVolumeFractions {
    pub central_vacuole_pct: f32,
    pub chloroplasts_pct: f32,
    pub cytosol_pct: f32,
    pub mitochondria_pct: f32,
    pub nucleus_er_golgi_perox_pct: f32,
}

pub const PLANT_MESOPHYLL_VOLUMES: PlantMesophyllVolumeFractions = PlantMesophyllVolumeFractions {
    central_vacuole_pct: 68.0,
    chloroplasts_pct: 25.4,
    cytosol_pct: 5.4,
    mitochondria_pct: 0.82,
    nucleus_er_golgi_perox_pct: 0.38,
};

impl PlantMesophyllVolumeFractions {
    pub fn total_pct(&self) -> f32 {
        self.central_vacuole_pct
            + self.chloroplasts_pct
            + self.cytosol_pct
            + self.mitochondria_pct
            + self.nucleus_er_golgi_perox_pct
    }
}

/// *Saccharomyces cerevisiae* organelle volume percentages grounded in Uchida et al. (BNID 110469):
/// Nucleus `6-11%` (`8.5%`), Vacuole(s) `3-14%` (`9.5%`), Mitochondria & Lipid Bodies `1-2%` (`1.8%`),
/// Cytosol + Ribosomes + Cortical/Perinuclear ER + Dispersed Golgi (`80.2%`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuddingYeastVolumeFractions {
    pub cytosol_er_golgi_pct: f32,
    pub fungal_vacuole_pct: f32,
    pub nucleus_pct: f32,
    pub mito_lipid_bodies_pct: f32,
}

pub const BUDDING_YEAST_VOLUMES: BuddingYeastVolumeFractions = BuddingYeastVolumeFractions {
    cytosol_er_golgi_pct: 80.2,
    fungal_vacuole_pct: 9.5,
    nucleus_pct: 8.5,
    mito_lipid_bodies_pct: 1.8,
};

impl BuddingYeastVolumeFractions {
    pub fn total_pct(&self) -> f32 {
        self.cytosol_er_golgi_pct
            + self.fungal_vacuole_pct
            + self.nucleus_pct
            + self.mito_lipid_bodies_pct
    }
}

/// *Amoeba proteus* compartment volume fractions (Endoplasmic sol, Ectoplasmic F-actin gel & hyaline caps,
/// Contractile + Phagocytic food vacuoles, Mitochondria/Crystals/ER/Golgi, and Discoid Honeycomb Nucleus).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmoebaProteusVolumeFractions {
    pub endoplasm_sol_pct: f32,
    pub ectoplasm_gel_hyaline_pct: f32,
    pub food_and_contractile_vacuoles_pct: f32,
    pub mito_crystals_endomembrane_pct: f32,
    pub discoid_nucleus_pct: f32,
}

pub const AMOEBA_PROTEUS_VOLUMES: AmoebaProteusVolumeFractions = AmoebaProteusVolumeFractions {
    endoplasm_sol_pct: 52.0,
    ectoplasm_gel_hyaline_pct: 26.0,
    food_and_contractile_vacuoles_pct: 12.0,
    mito_crystals_endomembrane_pct: 6.5,
    discoid_nucleus_pct: 3.5,
};

impl AmoebaProteusVolumeFractions {
    pub fn total_pct(&self) -> f32 {
        self.endoplasm_sol_pct
            + self.ectoplasm_gel_hyaline_pct
            + self.food_and_contractile_vacuoles_pct
            + self.mito_crystals_endomembrane_pct
            + self.discoid_nucleus_pct
    }
}

/// Multipolar Mammalian Neuron compartment volume percentages across Soma, Dendritic Arbor, Axon, Myelin, & Boutons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MammalianNeuronVolumeFractions {
    pub somatodendritic_axoplasm_pct: f32,
    pub dendritic_arbor_spines_pct: f32,
    pub myelin_ais_axon_pct: f32,
    pub nissl_er_mito_golgi_pct: f32,
    pub nucleus_and_synaptic_pools_pct: f32,
}

pub const MAMMALIAN_NEURON_VOLUMES: MammalianNeuronVolumeFractions = MammalianNeuronVolumeFractions {
    somatodendritic_axoplasm_pct: 42.0,
    dendritic_arbor_spines_pct: 22.0,
    myelin_ais_axon_pct: 16.0,
    nissl_er_mito_golgi_pct: 13.0,
    nucleus_and_synaptic_pools_pct: 7.0,
};

impl MammalianNeuronVolumeFractions {
    pub fn total_pct(&self) -> f32 {
        self.somatodendritic_axoplasm_pct
            + self.dendritic_arbor_spines_pct
            + self.myelin_ais_axon_pct
            + self.nissl_er_mito_golgi_pct
            + self.nucleus_and_synaptic_pools_pct
    }
}

/// Ciliate Alveolate (*Paramecium caudatum*) compartment volume percentages.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CiliateParameciumVolumeFractions {
    pub endoplasm_cyclosis_cytosol_pct: f32,
    pub pellicle_alveoli_cilia_trichocysts_pct: f32,
    pub star_contractile_and_digestive_vacuoles_pct: f32,
    pub macronucleus_and_micronucleus_pct: f32,
    pub mitochondria_er_golgi_crystals_pct: f32,
}

pub const PARAMECIUM_VOLUMES: CiliateParameciumVolumeFractions = CiliateParameciumVolumeFractions {
    endoplasm_cyclosis_cytosol_pct: 53.0,
    pellicle_alveoli_cilia_trichocysts_pct: 17.0,
    star_contractile_and_digestive_vacuoles_pct: 14.0,
    macronucleus_and_micronucleus_pct: 9.0,
    mitochondria_er_golgi_crystals_pct: 7.0,
};

impl CiliateParameciumVolumeFractions {
    pub fn total_pct(&self) -> f32 {
        self.endoplasm_cyclosis_cytosol_pct
            + self.pellicle_alveoli_cilia_trichocysts_pct
            + self.star_contractile_and_digestive_vacuoles_pct
            + self.macronucleus_and_micronucleus_pct
            + self.mitochondria_er_golgi_crystals_pct
    }
}

/// Apicomplexan (*Toxoplasma gondii* tachyzoite) compartment volume percentages.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApicomplexanVolumeFractions {
    pub cytosol_and_glideosome_pct: f32,
    pub nucleus_centrocone_er_golgi_pct: f32,
    pub rhoptries_micronemes_dense_granules_pct: f32,
    pub imc_pellicle_conoid_spmt_pct: f32,
    pub lasso_mitochondrion_and_apicoplast_pct: f32,
}

pub const APICOMPLEXAN_VOLUMES: ApicomplexanVolumeFractions = ApicomplexanVolumeFractions {
    cytosol_and_glideosome_pct: 41.0,
    nucleus_centrocone_er_golgi_pct: 23.0,
    rhoptries_micronemes_dense_granules_pct: 15.0,
    imc_pellicle_conoid_spmt_pct: 11.0,
    lasso_mitochondrion_and_apicoplast_pct: 10.0,
};

impl ApicomplexanVolumeFractions {
    pub fn total_pct(&self) -> f32 {
        self.cytosol_and_glideosome_pct
            + self.nucleus_centrocone_er_golgi_pct
            + self.rhoptries_micronemes_dense_granules_pct
            + self.imc_pellicle_conoid_spmt_pct
            + self.lasso_mitochondrion_and_apicoplast_pct
    }
}

pub fn effective_viscosity_pn_s_um2(base_viscosity_cp: f32, crowding_phi: f32) -> f32 {
    let clamped_phi = crowding_phi.clamp(0.0, 0.65);
    let crowding_multiplier = (clamped_phi / (1.0 - clamped_phi)).exp();
    base_viscosity_cp.max(0.1) * CP_TO_PN_S_PER_UM2 * crowding_multiplier
}

pub fn stokes_einstein_d_um2_per_s(
    temp_k: f32,
    base_viscosity_cp: f32,
    crowding_phi: f32,
    radius_um: f32,
) -> f32 {
    let eta = effective_viscosity_pn_s_um2(base_viscosity_cp, crowding_phi);
    let r = radius_um.max(0.005);
    (KB_PN_UM_PER_K * temp_k.max(250.0)) / (6.0 * std::f32::consts::PI * eta * r)
}

pub fn stokes_einstein_rotational_dr(
    temp_k: f32,
    base_viscosity_cp: f32,
    crowding_phi: f32,
    radius_um: f32,
) -> f32 {
    let eta = effective_viscosity_pn_s_um2(base_viscosity_cp, crowding_phi);
    let r = radius_um.max(0.005);
    (KB_PN_UM_PER_K * temp_k.max(250.0)) / (8.0 * std::f32::consts::PI * eta * r * r * r)
}

pub fn stokes_drag_zeta(base_viscosity_cp: f32, crowding_phi: f32, radius_um: f32) -> f32 {
    let eta = effective_viscosity_pn_s_um2(base_viscosity_cp, crowding_phi);
    6.0 * std::f32::consts::PI * eta * radius_um.max(0.005)
}

/// Biological Q10 (~2.0 per 10 K) thermal scaling factor anchored at `310.15 K` (37 C).
pub fn q10_thermal_factor(temp_k: f32) -> f32 {
    2.0_f32
        .powf((temp_k - DEFAULT_TEMPERATURE_K) / 10.0)
        .clamp(0.25, 2.5)
}

/// Michaelis-Menten ATP saturation fraction `[ATP] / (Km + [ATP])` with `Km = 0.08 mM`.
pub fn michaelis_menten_atp(atp_mm: f32) -> f32 {
    let a = atp_mm.max(0.0);
    a / (MOTOR_ATP_KM_MM + a)
}

/// Coupled physiological motor/gliding velocity (`um/s`) incorporating Michaelis-Menten `[ATP]`,
/// Q10 thermal dependence, cytosolic viscosity, and macromolecular crowding.
pub fn effective_motor_speed_um_s(
    vmax_um_s: f32,
    atp_mm: f32,
    temp_k: f32,
    visc_cp: f32,
    crowding_phi: f32,
) -> f32 {
    let visc_factor = (DEFAULT_CYTOSOL_VISCOSITY_CP / visc_cp.max(0.3))
        .powf(0.35)
        .clamp(0.35, 1.5);
    let crowd_factor = ((1.0 - crowding_phi.clamp(0.0, 0.55)) / (1.0 - DEFAULT_CROWDING_FRACTION))
        .clamp(0.45, 1.25);
    vmax_um_s
        * michaelis_menten_atp(atp_mm)
        * q10_thermal_factor(temp_k)
        * visc_factor
        * crowd_factor
}
