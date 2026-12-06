//! Togglable 10-stage eukaryotic cell cycle state machine across Animal (open mitosis + cleavage furrow),
//! Plant (acentrosomal open mitosis + PPB + cell plate), and Fungal Budding Yeast (asymmetric bud growth,
//! septin neck collar, CLOSED mitosis with intact nuclear envelope & SPBs, and chitin primary septum).

use crate::palette::{CellType, ImmuneCellSubtype};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CellCycleStage {
    Environment,
    Movement,
    G0Quiescence,
    G1Growth,
    SSynthesis,
    G2Preparation,
    Prophase,
    Prometaphase,
    Metaphase,
    Anaphase,
    Telophase,
    Cytokinesis,
    FinalCytokinesis,
}

impl CellCycleStage {
    pub const ALL: [CellCycleStage; 13] = [
        Self::Environment,
        Self::Movement,
        Self::G0Quiescence,
        Self::G1Growth,
        Self::SSynthesis,
        Self::G2Preparation,
        Self::Prophase,
        Self::Prometaphase,
        Self::Metaphase,
        Self::Anaphase,
        Self::Telophase,
        Self::Cytokinesis,
        Self::FinalCytokinesis,
    ];

    pub fn short_code(self) -> &'static str {
        match self {
            Self::Environment => "Env",
            Self::Movement => "Movement",
            Self::G0Quiescence => "G0",
            Self::G1Growth => "G1",
            Self::SSynthesis => "S",
            Self::G2Preparation => "G2",
            Self::Prophase => "Prophase",
            Self::Prometaphase => "Prometa",
            Self::Metaphase => "Metaphase",
            Self::Anaphase => "Anaphase",
            Self::Telophase => "Telophase",
            Self::Cytokinesis => "Cytokinesis",
            Self::FinalCytokinesis => "2 Cells",
        }
    }

    pub fn full_title_for(self, cell_type: CellType) -> &'static str {
        if self == Self::Environment {
            return match cell_type {
                CellType::MammalianNeuron => {
                    "Tissue Environment — Astrocytes (GFAP+), Myelinating Oligodendrocytes & Microglia"
                }
                CellType::IntestinalEnterocyte => {
                    "Tissue Environment — Crypt-Villus Epithelial Sheet (3 Side-by-Side Enterocytes & Luminal Nutrients)"
                }
                CellType::AlveolarPneumocyte => {
                    "Tissue Environment — Alveolar Acinar Cluster (AT1/AT2 Cells, Shared Surfactant & Capillary RBCs)"
                }
                CellType::Osteocyte => {
                    "Tissue Environment — Mineralized Bone Osteon Lacunae & Cx43 Canalicular Syncytium"
                }
                CellType::SkeletalMyocyte => {
                    "Tissue Environment — Bundled Fascicle Myofibers & Endomysial Capillaries"
                }
                CellType::CnidarianCnidocyte => {
                    "Tissue Environment — Cnidarian Tentacle Epithelium, Stinging Battery & Prey Cue"
                }
                CellType::Erythrocyte => {
                    "Tissue Environment — Microvascular Capillary Flow & O2/CO2 Tissue Exchange"
                }
                CellType::ImmuneLeukocyte => {
                    "Tissue Environment — Vascular Endothelium / Target Cell Immunological Niche"
                }
                CellType::PlantParenchyma => {
                    "Tissue Environment — Mesophyll Tissue Honeycomb & Plasmodesmata Bridges"
                }
                CellType::Photoreceptor => {
                    "Tissue Environment — Retinal Pigment Epithelium (RPE), Rod Disc Phagocytosis & Bipolar Synapse"
                }
                CellType::Cardiomyocyte => {
                    "Tissue Environment — Connected Myocardial Syncytium, Intercalated Discs & Ca2+ Wave Propagation"
                }
                CellType::Spermatozoon => {
                    "Tissue Environment — Egg Zona Pellucida Matrix, Cumulus Cells & Capacitation Plume"
                }
                CellType::Hepatocyte => {
                    "Tissue Environment — Hepatic Cord, Green Bile Canaliculus & Kupffer Sinusoid"
                }
                CellType::PancreaticBeta => {
                    "Tissue Environment — Islet of Langerhans (Alpha/Beta Niche & Endocrine Capillary)"
                }
                CellType::InnerEarHairCell => {
                    "Tissue Environment — Organ of Corti, Tectorial Shear Membrane & Spiral Afferent"
                }
                CellType::Adipocyte => {
                    "Tissue Environment — Adipose Lobule Honeycomb & Microvascular Capillaries"
                }
                CellType::Platelet => {
                    "Tissue Environment — Injured Collagen Endothelium, Fibrin Clot Mesh & Trapped RBCs"
                }
                CellType::Bacterium => {
                    "Microbial Environment — Biofilm Matrix, Conjugation Sex Pilus & Sibling Rods"
                }
                CellType::Cyanobacterium => {
                    "Filamentous Environment — Nostoc Trichome Chain & Nitrogen-Fixing Heterocyst"
                }
                CellType::Archaeon => {
                    "Extreme Environment — Hydrothermal Vent Crust, Rising Gas Bubbles & Archaea"
                }
                CellType::PlantGuardCell => {
                    "Epidermal Environment — Paired Stomatal Pore (Turgor-Gated CO2/H2O) & Pavement Cells"
                }
                CellType::MarineDiatom => {
                    "Photic Bloom Environment — Chain-Forming Daughter Frustules & Dissolved Silicic Acid"
                }
                CellType::Dinoflagellate => {
                    "Marine Night Bloom — Bioluminescent Scintillon Plankton Wave & Shear Plume"
                }
                CellType::Euglena => {
                    "Freshwater Phototaxis — Sunlit Pond Light Shaft & Helical Swimming Neighbors"
                }
                CellType::HumanOocyte => {
                    "Oviductal Cumulus Niche — Corona Radiata Halo, Zona Pellucida & Approaching Sperm"
                }
                CellType::ReptileOvum => {
                    "Amniotic Shell Environment — Translucent Albumen, Twisted Chalazae & Leathery Shell Cutaway"
                }
                CellType::AnimalSomatic => {
                    "Connective ECM Environment — Fibroblasts, Collagen Matrix & Integrin Contacts"
                }
                CellType::AnimalMeiosis => {
                    "Gonadal Niche — Sertoli / Granulosa Nurse Cells & Blood-Testis Barrier"
                }
                CellType::FungalBuddingYeast => {
                    "Yeast Colony Environment — Budding Clonal Chains, Pheromone Cues & Shmoo Tip"
                }
                CellType::ProtistAmoebaProteus => {
                    "Freshwater Benthic Niche — Glass Biofilm, Diatom / Ciliate Prey & Pseudopod Extension"
                }
                CellType::CiliateParamecium => {
                    "Freshwater Pond Niche — Bacterial Lawn Prey Plume Absorbed into Oral Groove"
                }
                CellType::ApicomplexanTachyzoite => {
                    "Host Invasion Niche — Moving Junction Ring & Nascent Parasitophorous Vacuole"
                }
            };
        }
        if self == Self::FinalCytokinesis {
            return match cell_type {
                CellType::AnimalMeiosis => {
                    "Final Cytokinesis — Four Separated Haploid 1n Daughter Cells"
                }
                CellType::ApicomplexanTachyzoite => {
                    "Final Abscission — Emergent Twin Crescent 1C Daughters"
                }
                CellType::FungalBuddingYeast => {
                    "Final Separation — Mother & Detached Daughter Bud Across Chitin Scar"
                }
                CellType::PlantParenchyma => {
                    "Cell Plate Maturation — Two Joined Walled Plant Daughter Cells"
                }
                CellType::Bacterium | CellType::Cyanobacterium | CellType::Archaeon => {
                    "Binary Fission Complete — Two Separated Clonal Prokaryotic Daughter Cells"
                }
                CellType::MarineDiatom => {
                    "Frustule Separation — Epitheca & Hypotheca Daughter Silica Valves"
                }
                _ => "Final Cytokinesis (Abscission) — Two Completely Separated Daughter Cells",
            };
        }
        match (self, cell_type) {
            (Self::Movement, CellType::Erythrocyte) => {
                "Capillary Flow — Parachute-Folding Shear Deformation & O2/CO2 Unloading"
            }
            (Self::G0Quiescence, CellType::Erythrocyte) => {
                "G0 Mature RBC — Anucleate Biconcave Disc Packed With Hemoglobin Tetramers"
            }
            (Self::Movement, CellType::ApicomplexanTachyzoite) => {
                "G0 Movement — Helical TgMyoA Gliding (~5.2 um/s) & Conoid Probing"
            }
            (Self::Movement, CellType::CiliateParamecium) => {
                "G0 Movement — Metachronal Ciliary Spiral Swimming (~1 mm/s)"
            }
            (Self::Movement, CellType::MammalianNeuron) => {
                "G0 Movement — Filopodial Growth-Cone Pathfinding & Netrin Steering"
            }
            (Self::Movement, CellType::ProtistAmoebaProteus) => {
                "G0 Movement — Active Polytactic Amoeboid Lobopodial Crawling"
            }
            (Self::Movement, CellType::FungalBuddingYeast) => {
                "G0 Movement — Buffered Brownian Suspension & Chemotropic Pheromone Sensing"
            }
            (Self::Movement, CellType::PlantParenchyma) => {
                "G0 Movement — Sessile Turgor-Anchored Tissue & Light-Guided Cyclosis (Zero Translation)"
            }
            (Self::Movement, CellType::AnimalSomatic) => {
                "G0 Movement — Actin-Treadmilling Lamellipodial & Focal-Adhesion Migration"
            }
            (Self::Movement, CellType::AnimalMeiosis) => {
                "G0 Movement — Haploid Flagellar 9+2 Axonemal Gamete Motility (~65 um/s)"
            }
            (Self::Movement, CellType::ImmuneLeukocyte) => {
                "G0 Movement — Chemotactic Leukocyte Diapedesis, Patrolling & Homing"
            }
            (Self::Movement, CellType::Osteocyte) => {
                "G0 Movement — Lacunar-Canalicular Fluid Shear & Ca2+ Mechanotransduction"
            }
            (Self::Movement, CellType::SkeletalMyocyte) => {
                "G0 Movement — Sliding-Filament Cross-Bridge Contraction & Ca2+ Spark Waves"
            }
            (Self::Movement, CellType::IntestinalEnterocyte) => {
                "G0 Movement — Microvilli Brush-Border Wave, SGLT1 Uptake & Chylomicron Flux"
            }
            (Self::Movement, CellType::AlveolarPneumocyte) => {
                "G0 Movement — Inspiratory Alveolar Stretch, Surfactant Exocytosis & O2/CO2 Diffusion"
            }
            (Self::Movement, CellType::CnidarianCnidocyte) => {
                "G0 Movement — Rhythmic Cnidocil Trigger, 150-Bar Eversion & Venom Spray"
            }
            (Self::G0Quiescence, CellType::ImmuneLeukocyte) => {
                "G0 — Circulating / Tissue-Resident Immune Sentinel (HSC -> Mature Effector)"
            }
            (Self::G1Growth, CellType::ImmuneLeukocyte) => {
                "G1 — Clonal Selection Priming & Cytokine Receptor Biogenesis"
            }
            (Self::SSynthesis, CellType::ImmuneLeukocyte) => {
                "S — Rapid Antigen-Driven Clonal S-Phase DNA Replication (2C -> 4C)"
            }
            (Self::G2Preparation, CellType::ImmuneLeukocyte) => {
                "G2 — Asymmetric Fate-Determinant Partitioning & Granule Amplification"
            }
            (Self::Prophase, CellType::ImmuneLeukocyte) => {
                "M (Prophase) — Clonal Proliferation Chromatin Condensation & Aster Split"
            }
            (Self::Prometaphase, CellType::ImmuneLeukocyte) => {
                "M (Prometaphase) — Leukocyte NEBD & Kinetochore Spindle Capture"
            }
            (Self::Metaphase, CellType::ImmuneLeukocyte) => {
                "M (Metaphase) — Bioriented Clonal Plate & SAC Checkpoint Gate"
            }
            (Self::Anaphase, CellType::ImmuneLeukocyte) => {
                "M (Anaphase) — Equal Sister Chromatid Segregation & Fate Partitioning"
            }
            (Self::Telophase, CellType::ImmuneLeukocyte) => {
                "M (Telophase) — Daughter Immune Nuclear Reassembly & Golgi Re-Coalescence"
            }
            (Self::Cytokinesis, CellType::ImmuneLeukocyte) => {
                "Cytokinesis — Actomyosin Abscission Into Two Expanded Daughter Leukocytes"
            }
            (Self::G0Quiescence, CellType::AnimalMeiosis) => {
                "G0 — Quiescent Primordial Germ Cell / Arrested Pre-Meiotic Gametocyte (2n)"
            }
            (Self::G1Growth, CellType::AnimalMeiosis) => {
                "G1 (Meiotic Entry) — Retinoic-Acid / Stra8 Commitment & Pre-Meiotic Growth"
            }
            (Self::SSynthesis, CellType::AnimalMeiosis) => {
                "Pre-Meiotic S — DNA Replication (2C -> 4C) & Rec8/Rad21L Meiotic Cohesin Loading"
            }
            (Self::G2Preparation, CellType::AnimalMeiosis) => {
                "G2 / Leptotene — Chromatin Telomere Bouquet & Spo11 Programmed DSBs"
            }
            (Self::Prophase, CellType::AnimalMeiosis) => {
                "Prophase I (Zygotene-Pachytene) — Homolog Synapsis (SYCP1/3) & Crossing Over (Chiasmata)"
            }
            (Self::Prometaphase, CellType::AnimalMeiosis) => {
                "Prometaphase I (Diakinesis-NEBD) — Chiasmata Separation Pause & Monopolar Kinetochore Co-Orientation"
            }
            (Self::Metaphase, CellType::AnimalMeiosis) => {
                "Metaphase I — Homologous Bivalent Tetrads Bioriented Along x = 0 Equator"
            }
            (Self::Anaphase, CellType::AnimalMeiosis) => {
                "Anaphase I (Reductional) — Separase Cleaves Arm Rec8 (SGO1 Protects Centromeres) -> 2x(1n, 2C)"
            }
            (Self::Telophase, CellType::AnimalMeiosis) => {
                "Telophase I -> Metaphase II — Perpendicular MII Spindles Align Secondary Dyads"
            }
            (Self::Cytokinesis, CellType::AnimalMeiosis) => {
                "Cytokinesis II — Equational Sister Segregation into 4 Recombinant Haploid Cells (4 x 1n, 1C)"
            }
            (Self::G0Quiescence, CellType::FungalBuddingYeast) => {
                "G0 — Stationary Unbudded Yeast (Thick Glucan Wall & Lipid Stores)"
            }
            (Self::G1Growth, CellType::FungalBuddingYeast) => {
                "G1 (START) — Unbudded Mother Growth & Cdc42 Polarity Patch"
            }
            (Self::SSynthesis, CellType::FungalBuddingYeast) => {
                "S — Bud Emergence, Septin Collar, DNA Replication & SPB Duplication"
            }
            (Self::G2Preparation, CellType::FungalBuddingYeast) => {
                "G2 — Apical-to-Isotropic Bud Expansion & Myo2p Organelle Delivery"
            }
            (Self::Prophase, CellType::FungalBuddingYeast) => {
                "M (Prophase) — Closed-Mitosis SPB Separation Inside Intact Nucleus"
            }
            (Self::Prometaphase, CellType::FungalBuddingYeast) => {
                "M (Prometaphase) — Intranuclear Spindle & Kar9/Dynein Neck Positioning"
            }
            (Self::Metaphase, CellType::FungalBuddingYeast) => {
                "M (Metaphase) — Closed Intranuclear Biorientation at Mother-Bud Neck"
            }
            (Self::Anaphase, CellType::FungalBuddingYeast) => {
                "M (Anaphase) — Dumbbell Intact Nucleus Threading Narrow Septin Neck"
            }
            (Self::Telophase, CellType::FungalBuddingYeast) => {
                "M (Telophase) — Karyokinetic Nuclear Fission & Double Septin Ring"
            }
            (Self::Cytokinesis, CellType::FungalBuddingYeast) => {
                "Cytokinesis — Bud-Neck Actomyosin Contraction & Chitin Primary Septum"
            }
            (Self::G0Quiescence, CellType::PlantParenchyma) => {
                "G0 — Differentiated Mesophyll Photosynthesis & Cyclosis"
            }
            (Self::G1Growth, CellType::PlantParenchyma) => {
                "G1 — Turgor-Driven Wall Expansion & Plastid Biogenesis"
            }
            (Self::SSynthesis, CellType::PlantParenchyma) => {
                "S — Nuclear DNA Replication (2C -> 4C, Acentrosomal)"
            }
            (Self::G2Preparation, CellType::PlantParenchyma) => {
                "G2 — Phragmosome Nuclear Migration & Early Preprophase Band"
            }
            (Self::Prophase, CellType::PlantParenchyma) => {
                "M (Prophase) — Preprophase Band (PPB) & Polar Cap Assembly"
            }
            (Self::Prometaphase, CellType::PlantParenchyma) => {
                "M (Prometaphase) — NEBD, PPB Disassembly & Barrel Spindle Capture"
            }
            (Self::Metaphase, CellType::PlantParenchyma) => {
                "M (Metaphase) — Acentrosomal Barrel Spindle & Equatorial Plate"
            }
            (Self::Anaphase, CellType::PlantParenchyma) => {
                "M (Anaphase A/B) — Sister Chromatid Segregation to Polar Caps"
            }
            (Self::Telophase, CellType::PlantParenchyma) => {
                "M (Telophase) — Twin Daughter Nuclei & Early Phragmoplast"
            }
            (Self::Cytokinesis, CellType::PlantParenchyma) => {
                "Cytokinesis — Phragmoplast & Centrifugal Cell Plate Fusion"
            }
            (Self::G0Quiescence, CellType::ProtistAmoebaProteus) => {
                "G0 — Trophozoite Osmoregulation & Contractile Vacuole Pulsing"
            }
            (Self::G1Growth, CellType::ProtistAmoebaProteus) => {
                "G1 — Polytactic Lobopodial Fountain Crawling & Phagocytosis"
            }
            (Self::SSynthesis, CellType::ProtistAmoebaProteus) => {
                "S — Polyploid Chromatin Synthesis Inside Honeycomb Lamina"
            }
            (Self::G2Preparation, CellType::ProtistAmoebaProteus) => {
                "G2 — Trophozoite Hypertrophy (~2x Mass) & Pre-Division Rounding"
            }
            (Self::Prophase, CellType::ProtistAmoebaProteus) => {
                "M (Prophase) — Lobopod Retraction into Studded Division Sphere"
            }
            (Self::Prometaphase, CellType::ProtistAmoebaProteus) => {
                "M (Prometaphase) — Honeycomb Fibrous Nuclear Lamina Disassembly"
            }
            (Self::Metaphase, CellType::ProtistAmoebaProteus) => {
                "M (Metaphase) — Multipole Acentriolar Spindle in Division Sphere"
            }
            (Self::Anaphase, CellType::ProtistAmoebaProteus) => {
                "M (Anaphase) — Chromatid Plate Separation & Axial Elongation"
            }
            (Self::Telophase, CellType::ProtistAmoebaProteus) => {
                "M (Telophase) — Daughter Discoid Nuclei & Lamina Reconstitution"
            }
            (Self::Cytokinesis, CellType::ProtistAmoebaProteus) => {
                "Cytokinesis — Equatorial Binary Fission & Lobopod Re-Extension"
            }
            (Self::G0Quiescence, CellType::MammalianNeuron) => {
                "G0 — Mature Post-Mitotic Spiking Neuron (AIS, Saltatory Conduction & Synapses)"
            }
            (Self::G1Growth, CellType::MammalianNeuron) => {
                "G1 — Neural Progenitor Growth & Early Polarity Factors"
            }
            (Self::SSynthesis, CellType::MammalianNeuron) => {
                "S — Neuroblast DNA Replication (2C -> 4C) & Centrosome Duplication"
            }
            (Self::G2Preparation, CellType::MammalianNeuron) => {
                "G2 — Interkinetic Nuclear Preparation & Process Retraction"
            }
            (Self::Prophase, CellType::MammalianNeuron) => {
                "M (Prophase) — Neuroblast Chromatin Condensation & Aster Separation"
            }
            (Self::Prometaphase, CellType::MammalianNeuron) => {
                "M (Prometaphase) — Neuroblast NEBD & Spindle Kinetochore Capture"
            }
            (Self::Metaphase, CellType::MammalianNeuron) => {
                "M (Metaphase) — Neurogenic Cleavage Plane Orientation & SAC Gate"
            }
            (Self::Anaphase, CellType::MammalianNeuron) => {
                "M (Anaphase) — Neurogenic Sister Chromatid Segregation"
            }
            (Self::Telophase, CellType::MammalianNeuron) => {
                "M (Telophase) — Newborn Post-Mitotic Neuronal Nuclear Reassembly"
            }
            (Self::Cytokinesis, CellType::MammalianNeuron) => {
                "Cytokinesis -> Stage 2/3 Neurite Sprouting & Axon Specification"
            }
            (Self::G0Quiescence, CellType::CiliateParamecium) => {
                "G0 — Thigmotactic Resting & Bacterivorous Oral Filter-Feeding"
            }
            (Self::G1Growth, CellType::CiliateParamecium) => {
                "G1 — Helical Spiral Swimming (~1 mm/s), Metachronal Waves & DV Cyclosis"
            }
            (Self::SSynthesis, CellType::CiliateParamecium) => {
                "S — Macronuclear Replication (~800n), Micronuclear 2C->4C & Basal-Body Duplication"
            }
            (Self::G2Preparation, CellType::CiliateParamecium) => {
                "G2 — Oral Stomatogenesis Primordium & New Star Contractile Vacuole Assembly"
            }
            (Self::Prophase, CellType::CiliateParamecium) => {
                "Division I — Micronuclear Closed Prophase Swelling & Macronuclear Rounding"
            }
            (Self::Prometaphase, CellType::CiliateParamecium) => {
                "Division II — Micronuclear Intranuclear Spindle & Kinety Longitudinal Extension"
            }
            (Self::Metaphase, CellType::CiliateParamecium) => {
                "Division III — Micronuclear Metaphase Plate & Intramacronuclear MT Bundling"
            }
            (Self::Anaphase, CellType::CiliateParamecium) => {
                "Division IV — Micronuclear Separation Spindle & Macronuclear Amitotic Rod"
            }
            (Self::Telophase, CellType::CiliateParamecium) => {
                "Division V — Macronuclear Amitotic Constriction & Proter/Opisthe Oral Patterning"
            }
            (Self::Cytokinesis, CellType::CiliateParamecium) => {
                "Transverse Binary Fission — Equatorial Perkinetal Furrow (Proter & Opisthe)"
            }
            (Self::G0Quiescence, CellType::ApicomplexanTachyzoite) => {
                "G0 — Bradyzoite / Extracellular Quiescent Zoite (Primed Apical Complex)"
            }
            (Self::G1Growth, CellType::ApicomplexanTachyzoite) => {
                "G1 — Helical MyoA Gliding (~5.2 um/s), Conoid Probing & Trophozoite Growth (1C)"
            }
            (Self::SSynthesis, CellType::ApicomplexanTachyzoite) => {
                "S — Haploid 1C->2C Synthesis, Golgi Lateral Fission & Centrosome Duplication"
            }
            (Self::G2Preparation, CellType::ApicomplexanTachyzoite) => {
                "G2/M — Centrocone Spindle Assembly & TgSFA2/3 Daughter MTOC Tethering"
            }
            (Self::Prophase, CellType::ApicomplexanTachyzoite) => {
                "Endodyogeny I — Twin Internal Daughter Conoids & IMC Dome Caps Nucleate"
            }
            (Self::Prometaphase, CellType::ApicomplexanTachyzoite) => {
                "Endodyogeny II — Closed Centrocone Kinetochore Capture & Apicoplast Elongation"
            }
            (Self::Metaphase, CellType::ApicomplexanTachyzoite) => {
                "Endodyogeny III — Daughter IMC Corset Extension & DrpA Apicoplast Fission"
            }
            (Self::Anaphase, CellType::ApicomplexanTachyzoite) => {
                "Endodyogeny IV — Bilobed Horseshoe Nucleus & De Novo Rhoptry Encapsulation"
            }
            (Self::Telophase, CellType::ApicomplexanTachyzoite) => {
                "Endodyogeny V — MORN1 Basal Complex Tapering & Maternal IMC Disassembly"
            }
            (Self::Cytokinesis, CellType::ApicomplexanTachyzoite) => {
                "Endodyogeny Emergence — Apical-to-Basal Rab11A Cleavage & Residual Body"
            }
            (Self::G0Quiescence, CellType::Osteocyte) => {
                "G0 — Embedded Lacunar Mechanosensor (Canalicular Network & SOST)"
            }
            (Self::G0Quiescence, CellType::SkeletalMyocyte) => {
                "G0 — Post-Mitotic Multinucleate Myofiber (Sarcomeres & T-Tubule Triads)"
            }
            (Self::G0Quiescence, CellType::IntestinalEnterocyte) => {
                "G0 — Columnar Brush-Border Epithelium (Apical Microvilli & Tight Junctions)"
            }
            (Self::G0Quiescence, CellType::AlveolarPneumocyte) => {
                "G0 — Blood-Air Alveolar Barrier (DPPC Lamellar Bodies & Capillary RBCs)"
            }
            (Self::G0Quiescence, CellType::CnidarianCnidocyte) => {
                "G0 — Armed Nematocyte (Pressurized 150-Bar Capsule & Cnidocil Trigger)"
            }
            (Self::G0Quiescence, CellType::Photoreceptor) => {
                "G0 — Retinal Rod Photoreceptor (Rhodopsin Disc Stack, 9+0 Cilium & Ribbon)"
            }
            (Self::Movement, CellType::Photoreceptor) => {
                "G0 — Phototransduction Bleaching, Circadian Disc Shedding & Tonics"
            }
            (Self::G0Quiescence, CellType::Cardiomyocyte) => {
                "G0 — Binucleate Myocardial Cell (Cx43 Intercalated Discs & Sarcomeres)"
            }
            (Self::Movement, CellType::Cardiomyocyte) => {
                "G0 Systole — Pacemaker-Paced Ca2+ Wave & Myocardial Sarcomere Contraction"
            }
            (Self::G0Quiescence, CellType::Spermatozoon) => {
                "G0 — Mature Haploid Spermatozoon (Acrosome Cap, Helical Midpiece & 9+2 Tail)"
            }
            (Self::Movement, CellType::Spermatozoon) => {
                "G0 Swimming — Dynein 9+2 Planar Beat (~65 um/s) & Acrosome Hyperactivation"
            }
            (Self::G0Quiescence, CellType::Hepatocyte) => {
                "G0 — Polyploid Binucleate Hepatocyte (Bile Canaliculus & Detox Smooth ER)"
            }
            (Self::Movement, CellType::Hepatocyte) => {
                "G0 — Polarized Sinusoid-to-Canaliculus Transcytosis & Glycogen Buffering"
            }
            (Self::G0Quiescence, CellType::PancreaticBeta) => {
                "G0 — Endocrine Pancreatic Beta Cell (Zinc-Insulin Crystalline Granules)"
            }
            (Self::Movement, CellType::PancreaticBeta) => {
                "G0 — Glucose-Sensing K_ATP Depolarization & Pulsatile Insulin Exocytosis"
            }
            (Self::G0Quiescence, CellType::InnerEarHairCell) => {
                "G0 — Cochlear Hair Cell (Staircase Stereocilia, Tip Links & Ribbon Synapse)"
            }
            (Self::Movement, CellType::InnerEarHairCell) => {
                "G0 Mechanosensing — Sound-Driven Stereocilia Shear & MET Channel Gating"
            }
            (Self::G0Quiescence, CellType::Adipocyte) => {
                "G0 — Lipid-Buffering Adipocyte (White Unilocular vs Brown UCP1 Multilocular)"
            }
            (Self::Movement, CellType::Adipocyte) => {
                "G0 — UCP1 Mitochondrial Thermogenic Uncoupling & Lipolysis Mobilization"
            }
            (Self::G0Quiescence, CellType::Platelet) => {
                "G0 — Anucleate Discoid Thrombocyte (Marginal Tubulin Ring & alpha/delta Granules)"
            }
            (Self::Movement, CellType::Platelet) => {
                "Hemostasis — Arterial Shear Tethering, OCS Release & Clot Filopodial Spreading"
            }
            (Self::G0Quiescence, CellType::Bacterium) => {
                "G0 — Gram-Negative Rod Bacterium (Supercoiled Nucleoid, Plasmids & 70S Polysomes)"
            }
            (Self::Movement, CellType::Bacterium) => {
                "Chemotaxis — Proton-Motive Flagellar Run (~32 um/s) & Tumble Reorientation"
            }
            (Self::G0Quiescence, CellType::Cyanobacterium) => {
                "G0 — Oxygenic Cyanobacterium (Thylakoids, Carboxysomes & Gas Vesicles)"
            }
            (Self::Movement, CellType::Cyanobacterium) => {
                "Photic Positioning — Gas-Vesicle Buoyancy Adjustment & Mucilage Gliding"
            }
            (Self::G0Quiescence, CellType::Archaeon) => {
                "G0 — Extremophile Archaeon (Hexagonal S-Layer, Ether Lipids & Archaellum)"
            }
            (Self::Movement, CellType::Archaeon) => {
                "Extremophile Taxis — ATP-Driven Rotary Archaellum Propulsion"
            }
            (Self::G0Quiescence, CellType::PlantGuardCell) => {
                "G0 — Kidney-Shaped Guard Cell (Radial Cellulose Hoops & Turgor Vacuole)"
            }
            (Self::Movement, CellType::PlantGuardCell) => {
                "Turgor Gating — K+-Malate Osmotic Swelling Opening the Stomatal CO2 Pore"
            }
            (Self::G0Quiescence, CellType::MarineDiatom) => {
                "G0 — Armored Marine Diatom (Opaline Silica Frustule & Fucoxanthin Plastids)"
            }
            (Self::Movement, CellType::MarineDiatom) => {
                "Photic Drift — Buoyancy Lipid Upwelling & Raphe Actin-Myosin Gliding"
            }
            (Self::G0Quiescence, CellType::Dinoflagellate) => {
                "G0 — Armored Dinoflagellate (Kofoid Theca, Cingulum & Bioluminescent Scintillons)"
            }
            (Self::Movement, CellType::Dinoflagellate) => {
                "Helical Swimming — Orthogonal Cingulum/Sulcus Flagella & Shear Flash (~32 um/s)"
            }
            (Self::G0Quiescence, CellType::Euglena) => {
                "G0 — Phototactic Euglena (Helical Pellicle, Crimson Eyespot & Paramylon Rings)"
            }
            (Self::Movement, CellType::Euglena) => {
                "Phototactic Swimming — Anterior Emergent Tractellum Pull (~42 um/s)"
            }
            (Self::G0Quiescence, CellType::HumanOocyte) => {
                "MII Arrest — Human Oocyte (~120 um, Zona Pellucida, 1st Polar Body & MII Spindle)"
            }
            (Self::Movement, CellType::HumanOocyte) => {
                "Oviductal Drift — Ciliary Fold Transport & Cortical Ca2+ Exocytosis Readiness"
            }
            (Self::G0Quiescence, CellType::ReptileOvum) => {
                "G0 — Macrolecithal Reptile Ovum (Lipovitellin Yolk, Latebra & Apical Blastodisc)"
            }
            (Self::Movement, CellType::ReptileOvum) => {
                "Magnum Rotation — Chalaza Stabilization Around the Apical Discoidal Blastodisc"
            }
            _ => self.full_title(),
        }
    }

    pub fn full_title(self) -> &'static str {
        match self {
            Self::Environment => "Native Tissue / Extracellular Environment View",
            Self::Movement => "G0 Movement — Lineage-Specific Locomotion & Motility State",
            Self::G0Quiescence => "G0 — Quiescent Metabolic Homeostasis",
            Self::G1Growth => "G1 — Interphase Growth & Organelle Biogenesis",
            Self::SSynthesis => "S — DNA Replication (2C -> 4C) & Centrosome Duplication",
            Self::G2Preparation => "G2 — Pre-Mitotic Growth & Cyclin-B/CDK1 Maturation",
            Self::Prophase => "M (Prophase) — Chromatin Condensation & Aster Separation",
            Self::Prometaphase => "M (Prometaphase) — Nuclear Envelope Breakdown & Kinetochore Capture",
            Self::Metaphase => "M (Metaphase) — Equatorial Plate Alignment & SAC Tension Check",
            Self::Anaphase => "M (Anaphase A/B) — Sister Chromatid Segregation & Poleward Elongation",
            Self::Telophase => "M (Telophase) — Twin Nuclear Envelope Reassembly & Decondensation",
            Self::Cytokinesis => "Cytokinesis — Actomyosin Contractile Ring Furrow Ingression",
            Self::FinalCytokinesis => "Final Cytokinesis — Midbody ESCRT-III Abscission into 2 Separated Cells",
        }
    }

    pub fn biological_summary_for(self, cell_type: CellType) -> &'static str {
        if self == Self::Environment {
            return match cell_type {
                CellType::MammalianNeuron => "Direct CNS neuropil niche: GFAP+ stellate Astrocytes wrap synaptic/perivascular cuffs alongside myelinating Oligodendrocyte processes and ramified surveillance Microglia.",
                CellType::IntestinalEnterocyte => "Absorptive villus sheet: neighboring polarized enterocytes share continuous ZO-1 tight-junction seals, swaying microvilli waves, and unidirectional luminal nutrient particles.",
                CellType::AlveolarPneumocyte => "Alveolar cluster: 3 cooperating Type I/II pneumocytes share a continuous DPPC liquid surfactant interface above an active pulmonary capillary streaming biconcave erythrocytes.",
                CellType::Osteocyte => "Osteon bone niche: concentric hydroxyapatite lamellae and adjacent lacunar osteocytes connect canalicular dendrites via Cx43 gap-junction plaques.",
                CellType::SkeletalMyocyte => "Skeletal fascicle context: parallel striated myofibers receive neuromuscular acetylcholine boutons beside an endomysial capillary supplying O2 via erythrocytes.",
                CellType::CnidarianCnidocyte => "Cnidarian battery niche: supporting tentacle ectoderm and basal mesoglea cradle the nematocyte while passing planktonic prey brushes the cnidocil hair trigger.",
                CellType::Erythrocyte => "Microvascular capillary niche: single-file biconcave erythrocytes glide smoothly through an endothelial vessel delivering O2 across the capillary wall.",
                CellType::AnimalSomatic => "Stromal connective niche: collagen/fibronectin ECM fibers anchor neighboring mesenchymal fibroblasts and cadherin junctions.",
                CellType::AnimalMeiosis => "Gonadal seminiferous/follicular niche: nursing Sertoli/granulosa epithelium forms tight-junction compartments around developing germline cells.",
                CellType::ImmuneLeukocyte => "Post-capillary venule / target niche: vascular endothelial walls, selectin rolling tethers, and chemotactic bacterial/stressed cues guide leukocyte homing.",
                CellType::PlantParenchyma => "Leaf mesophyll spongy parenchyma: walled neighboring cells lock together via aligned plasmodesmata channels around CO2-filled intercellular air spaces.",
                CellType::FungalBuddingYeast => "Fermenting colony cluster: budding yeast clones share alpha-factor mating pheromone gradients and polarized shmoo outgrowths.",
                CellType::ProtistAmoebaProteus => "Freshwater benthic detritus: mineral substrate biofilm with benthic diatom/ciliate prey targeted by advancing hyaline lobopodia.",
                CellType::CiliateParamecium => "Freshwater pond suspension: swimming Paramecium sweeps dense bacterial prey plumes into its ventral oral groove cytostome.",
                CellType::ApicomplexanTachyzoite => "Host invasion interface: tachyzoite locks onto host membrane via RON2/AMA1 moving-junction ring to invaginate a nascent parasitophorous vacuole.",
                CellType::Photoreceptor => "Outer retina niche: Retinal Pigment Epithelium (RPE) microvilli phagocytose shed outer-segment rhodopsin discs while basal bipolar dendrites contact the synaptic ribbon.",
                CellType::Cardiomyocyte => "Myocardial syncytium: branched flanking cardiomyocytes couple synchronously via Cx43 gap-junction intercalated discs alongside a coronary capillary.",
                CellType::Spermatozoon => "Cumulus-zona interface: flagellated spermatozoa navigate corona radiata cumulus cells to bind ZP3 glycoproteins on the curved Zona Pellucida.",
                CellType::Hepatocyte => "Hepatic lobule cord: polarized hepatocytes share apical tight-junction bile canaliculi opposite a fenestrated liver sinusoid housing Kupffer macrophages.",
                CellType::PancreaticBeta => "Islet of Langerhans: glucose-sensing beta cell couples with glucagon-secreting alpha / delta neighbors beside a fenestrated endocrine capillary.",
                CellType::InnerEarHairCell => "Organ of Corti: gelatinous Tectorial Membrane shears stereocilia tips above supporting Deiters cups while spiral ganglion afferent fibers synapse basally.",
                CellType::Adipocyte => "Vascularized adipose lobule: tightly packed adipocytes form a polygonal metabolic honeycomb interlaced by microvascular RBC capillaries.",
                CellType::Platelet => "Hemostatic clot site: activated filopodial platelet bridges exposed subendothelial collagen beneath cross-linked fibrin strands trapping biconcave RBCs.",
                CellType::Bacterium => "Multispecies biofilm matrix: extracellular polysaccharide (EPS) scaffolds neighboring bacterial rods linked by an F-pilus conjugation bridge.",
                CellType::Cyanobacterium => "Filamentous Nostoc trichome: oxygenic vegetative cyanobacteria feed fixed carbon into a thick-walled, nitrogenase-protecting terminal heterocyst.",
                CellType::Archaeon => "Deep-sea hydrothermal vent crust: mineral sulfide chimney venting superheated gas bubbles beside halophilic/thermophilic purple archaea.",
                CellType::PlantGuardCell => "Leaf epidermis stoma: symmetric kidney-shaped opposing guard cell frames the central stomatal pore exchanging humid H2O vapor and CO2 gas.",
                CellType::MarineDiatom => "Oceanic photic bloom: chain-forming daughter silica frustules drift among dissolved orthosilicic acid molecules needed for new valve biomineralization.",
                CellType::Dinoflagellate => "Pelagic night bloom: hydrodynamic shear triggers waves of electric-blue scintillon bioluminescence across neighboring armored dinoflagellates.",
                CellType::Euglena => "Sunlit freshwater pond: golden phototactic light shafts guide eyespot-steered Euglena flagellates aggregating at optimal irradiance depth.",
                CellType::HumanOocyte => "Cumulus-oophorus complex: ~120 um oocyte surrounded by hyaluronic-rich Corona Radiata granulosa cells and an approaching fertilizing spermatozoon.",
                CellType::ReptileOvum => "Amniote oviductal shell envelope: concentric translucent albumen protein layers and calcium-infused leathery shell enclose the rotating chalaza-stabilized yolk.",
            };
        }
        if self == Self::FinalCytokinesis {
            return match cell_type {
                CellType::AnimalMeiosis => "Sequential Reductional Meiosis I and Equational Meiosis II cleave the germline precursor into four genetically distinct haploid (1n, 1C) cells.",
                CellType::ApicomplexanTachyzoite => "Twin crescent 1C daughters emerge through the disassembling maternal pellicle, leaving behind the basal residual body.",
                CellType::FungalBuddingYeast => "Chitinase digestion of the chitin primary septum detaches the newborn daughter bud from the chitin bud-scar crater on the mother cell.",
                CellType::PlantParenchyma => "Centrifugal callose-pectin cell plate fuses cleanly into the parental cellulose walls, forming two turgid sister cells linked by primary plasmodesmata.",
                CellType::Bacterium | CellType::Cyanobacterium | CellType::Archaeon => "FtsZ Z-ring constriction and septal peptidoglycan/S-layer synthesis pinch the prokaryote into two clonal daughter cells with partitioned circular chromosomes.",
                CellType::MarineDiatom => "Each daughter diatom inherits one parental silica valve as its larger epitheca and secretes a fresh hypotheca inside the cleavage furrow.",
                _ => "ESCRT-III scission severs the intercellular midbody bridge, yielding two completely separated daughter cells with balanced nuclear genomes, mitochondria, ER, and Golgi stacks.",
            };
        }
        if self == Self::Movement {
            return match cell_type {
                CellType::ApicomplexanTachyzoite => "Substrate-dependent helical gliding (~5.2 um/s): TgMyoA-GAP45 glideosome walks subpellicular actin tracks rearward along MIC2/AMA1 adhesins while the apical conoid probes host membranes.",
                CellType::CiliateParamecium => "~4,000 metachronal 9+2 cilia sweep in dexio-antiplectic waves (~31.4 Hz) propelling ~1 mm/s forward spiral swimming; raising Ca2+ > 0.78 reverses ciliary power stroke.",
                CellType::MammalianNeuron => "While the mature neuronal soma remains anchored in post-mitotic G0, distal axonal growth cones and dendritic filopodia actively sample Netrin/Semaphorin ECM cues.",
                CellType::ProtistAmoebaProteus => "Accelerated Myosin-II uroid contraction drives vigorous ~4.5 um/s Poiseuille fountain endoplasm forward into alternating bifurcating lobopodia over the glass substrate.",
                CellType::FungalBuddingYeast => "Lacking flagella or cilia, non-motile walled yeast exhibits thermal Stokes-Einstein Brownian drift in fluid suspension while sensing alpha-factor pheromone gradients along the cortex.",
                CellType::PlantParenchyma => "Parenchyma is permanently cemented to neighboring cellulose cell walls via pectin middle lamellae and plasmodesmata (zero whole-cell motility; accelerated Myosin-XI cytoplasmic streaming inside).",
                CellType::AnimalSomatic => "Mesenchymal lamellipodial migration (~0.85 um/s): branched Arp2/3 F-actin treadmills push the +X leading edge forward over Integrin focal adhesions and Collagen ECM fibers.",
                CellType::AnimalMeiosis => "Post-meiotic motile flagellate gamete (~65 um/s): mitochondrial midpiece OXPHOS ATP powers outer/inner dynein arms sliding 9+2 axonemal microtubule doublets into sinusoidal planar waves.",
                CellType::ImmuneLeukocyte => "Integrin/chemokine-steered amoeboid motility: Neutrophils squeeze via rapid ~18 um/s diapedesis, CTLs/NKs scan targets (~11.5 um/s), DCs migrate via CCR7 (~6.2 um/s), and Macrophages patrol tissues (~3.5 um/s).",
                CellType::Osteocyte => "Mechanically loaded bone matrix drives interstitial fluid shear (~8-30 dyn/cm^2) through lacunar-canalicular channels, flexing integrin-tethered dendritic processes to fire Piezo1/Cx43 Ca2+ waves.",
                CellType::SkeletalMyocyte => "T-tubule Cav1.1 depolarizes RyR1 sarcoplasmic reticulum Ca2+ release (~10 uM), cycling Myosin-II S1 heads along F-actin thin filaments to pull Z-discs ~18% closer in rhythmic sarcomeric contractions.",
                CellType::IntestinalEnterocyte => "Myosin-1a / plastin bundles oscillate brush-border microvilli inside the unstirred mucus layer while Na+/K+-ATPase drives rapid SGLT1 glucose uptake and chylomicron transcytosis.",
                CellType::AlveolarPneumocyte => "Tidal inspiration rhythmically stretches the 0.5 um blood-air epithelium, prompting Type II lamellar body DPPC surfactant exocytosis and brisk pulmonary capillary RBC O2/CO2 exchange.",
                CellType::CnidarianCnidocyte => "Deflecting the mechanosensory cnidocil (>0.72) opens Ca2+/K+ channels, collapsing 150-bar poly-gamma-glutamate osmotic pressure to blast open the hinged operculum, flare 3 stylet barbs, evert the barbed harpoon in <700 ns, and spray neurotoxin.",
                CellType::Erythrocyte => "Deformable biconcave RBC squeezes into a streamlined parachute silhouette inside ~6-8 um capillaries driven solely by cardiac blood pressure.",
                CellType::Photoreceptor => "Continuous photoreceptor outer-segment disc synthesis pushes aged rhodopsin membranes apically for circadian RPE phagocytosis while ribbons release tonic glutamate.",
                CellType::Cardiomyocyte => "Pacemaker action potentials sweep across connexin-43 gap junctions at intercalated discs, driving synchronous Ca2+-induced Ca2+ release and sarcomeric systole.",
                CellType::Spermatozoon => "Helical OXPHOS mitochondria power outer/inner dynein arms along the 9+2 axoneme at ~65 um/s, transitioning to hyperactivated asymmetric beating on trigger.",
                CellType::Hepatocyte => "Stationary polyploid parenchyma channels biliary salts apically into tight-junction bile canaliculi while sinusoids perfuse glycogen and smooth-ER detoxification domains.",
                CellType::PancreaticBeta => "Post-prandial glucose metabolism closes K_ATP channels to depolarize Cav1.2, triggering synchronous Ca2+ exocytosis of docked crystalline zinc-insulin granules.",
                CellType::InnerEarHairCell => "Acoustic basilar-membrane fluid waves deflect the graded stereocilia staircase toward the tallest kinocilium, gating MET channels via cadherin-23/PCDH15 tip links.",
                CellType::Adipocyte => "Adrenergic stimulation switches multilocular UCP1 brown-fat cristae into rapid uncoupled substrate oxidation, dissipating the H+ gradient directly as body heat.",
                CellType::Platelet => "Vascular collagen engagement triggers anucleate discoid-to-spiny filopodial spreading, circumferential MT coil constriction, and explosive alpha/dense granule release.",
                CellType::Bacterium => "Proton-motive MotAB stators spin the flagellar bundle counterclockwise for straight runs (~32 um/s) and reverse briefly to tumble up attractant gradients.",
                CellType::Cyanobacterium => "Gas vesicles adjust buoyancy across the aquatic photic zone while vegetative cells feed fixed carbon to oxygen-shielded heterocyst nitrogenase chambers.",
                CellType::Archaeon => "ATP-hydrolyzing rotary archaellum propels extremophile navigation through thermal/halophilic gradients beneath a crystalline hexagonal S-layer coat.",
                CellType::PlantGuardCell => "H+-ATPase hyperpolarization drives K+, Cl-, and malate influx; osmotic water uptake swells kidney-shaped guard walls asymmetrically along radial cellulose microfibrils to open the stomatal pore.",
                CellType::MarineDiatom => "Silica frustule valve pores harvest downwelling photic photons while pennate species glide slowly (~1.1 um/s) via raphe actin-myosin mucilage trails.",
                CellType::Dinoflagellate => "Orthogonal transverse cingulum and trailing sulcus flagella spin the armored theca (~32 um/s), flashing blue luciferin-luciferase scintillons under mechanical shear.",
                CellType::Euglena => "Paraflagellar photoreceptor body tracks incident light toward the crimson eyespot stigma, steering emergent flagellar tractella propulsion (~42 um/s) toward optimal illumination.",
                CellType::HumanOocyte => "Non-motile ovulated ~120 um oocyte drifts gently (~0.8 um/s) along oviductal ciliated folds while maintaining cortical tension and ZP3 sperm-binding receptors.",
                CellType::ReptileOvum => "Giant macrolecithal ovum rotates slowly (~0.25 um/s) inside the magnum/oviduct while secretory glands wrap albumen layers and twisted chalazae cords around the apical blastodisc.",
            };
        }
        match cell_type {
            CellType::Erythrocyte => "Terminally mature mammalian Red Blood Cell (~7.8 um): extruded its nucleus & mitochondria as a reticulocyte so ~97% of dry mass holds hemoglobin tetramers braced by a spectrin-ankyrin hexagon cortex.",
            CellType::Bacterium | CellType::Cyanobacterium | CellType::Archaeon => match self {
                Self::G1Growth => "Prokaryotic growth phase (B period): 70S ribosomes synthesize proteins and envelope lipids while origin-of-replication DnaA/Orc1 complexes prime chromosome initiation (Zero nuclear envelope).",
                Self::SSynthesis => "Bidirectional theta replication (C period): replisomes copy the supercoiled circular chromosome and plasmids while ParABS/SegAB actively partitions sister origins toward opposite cell poles.",
                Self::G2Preparation => "Pre-divisional preparation (D period): MinCDE/SepF proteins position the FtsZ tubulin-homolog Z-ring cleanly at midcell clear of the segregated nucleoids.",
                Self::Prophase | Self::Prometaphase | Self::Metaphase => "Z-Ring Assembly (No Mitotic Spindle or NEBD): GTP-dependent FtsZ protofilaments assemble a contractile septal ring at the cell midplane while nucleoids compact cleanly into opposite halves.",
                Self::Anaphase | Self::Telophase => "Segregation & Septal Invagination: FtsK translocase clears trailing terminus DNA as FtsZ constriction and PBP/S-layer synthesis invaginate the division septum.",
                Self::Cytokinesis => "Septal closure pinches inner membrane, peptidoglycan / S-layer wall, and outer envelope into two genetically identical prokaryotic daughters.",
                _ => self.biological_summary(),
            },
            CellType::Dinoflagellate | CellType::Euglena | CellType::MarineDiatom => match self {
                Self::G1Growth => "Photosynthetic G1 interphase: golden/green plastids fix carbon while cytoplasmic growth prepares for organelle and genome duplication.",
                Self::SSynthesis => "S phase duplicates nuclear DNA (and dinokaryon chromosomes or frustule silica precursors) alongside basal-body / spindle pole replication.",
                Self::G2Preparation => "G2 prepares pre-mitotic cytoplasmic streaming and duplicates cytoplasmic basal bodies / MTOCs.",
                Self::Prophase | Self::Prometaphase | Self::Metaphase | Self::Anaphase | Self::Telophase => match cell_type {
                    CellType::Dinoflagellate => "DINOMITOSIS (Closed Extranuclear Spindle): permanently condensed liquid-crystalline dinokaryon chromosomes stay inside an intact nuclear envelope threaded by cytoplasmic microtubule channels!",
                    CellType::Euglena => "CLOSED EUGLENOID MITOSIS: nuclear envelope and large central endosome (nucleolus) remain 100% intact and elongate together along an intranuclear spindle!",
                    _ => "SILICA FRUSTULE MITOSIS: microtubule spindle separates daughter nuclei so each daughter inherits half of the parental epitheca/hypotheca frustule before depositing new silica inside a cleavage vesicle.",
                },
                Self::Cytokinesis => "Cleavage furrow splits the protist into two daughter cells with balanced plastids, flagellar/silica structures, and nuclear genomes.",
                _ => self.biological_summary(),
            },
            CellType::AnimalSomatic => self.biological_summary(),
            CellType::Osteocyte
            | CellType::SkeletalMyocyte
            | CellType::IntestinalEnterocyte
            | CellType::AlveolarPneumocyte
            | CellType::CnidarianCnidocyte
            | CellType::Photoreceptor
            | CellType::Cardiomyocyte
            | CellType::Spermatozoon
            | CellType::Hepatocyte
            | CellType::PancreaticBeta
            | CellType::InnerEarHairCell
            | CellType::Adipocyte
            | CellType::Platelet
            | CellType::PlantGuardCell
            | CellType::HumanOocyte
            | CellType::ReptileOvum => {
                if self == Self::G0Quiescence {
                    return match cell_type {
                        CellType::Osteocyte => "Terminally differentiated mechanosensory osteocyte entombed within a mineralized hydroxyapatite lacuna, radiating dozens of F-actin canalicular dendrites coupled via Cx43 gap junctions.",
                        CellType::SkeletalMyocyte => "Multinucleate striated skeletal muscle fiber with subsarcolemmal flattened myonuclei, periodic A-band/I-band/Z-disc sarcomeres, sarcoplasmic reticulum terminal cisternae, and T-tubule triads.",
                        CellType::IntestinalEnterocyte => "Polarized absorptive columnar enterocyte crowned with dense F-actin apical microvilli (~1 um tall), terminal web, ZO-1 tight junctions, apical Smooth ER lipid re-esterification, and basolateral chylomicrons.",
                        CellType::AlveolarPneumocyte => "Pulmonary alveolar gas-exchange epithelium combining DPPC lamellar bodies, apical microvilli, alveolar liquid surfactant film, and an underlying capillary packed with biconcave hemoglobin-carrying erythrocytes.",
                        CellType::CnidarianCnidocyte => "Armed cnidarian stinging cell housing a ~150-bar minicollagen nematocyst capsule filled with a tightly coiled barbed venom tubule under an apical hinged operculum and mechanosensory cnidocil trigger.",
                        CellType::Photoreceptor => "Retinal rod/cone photoreceptor stacking 14+ photopigment rhodopsin membrane discs atop a 9+0 connecting cilium, dense ATP-generating ellipsoid mitochondria, and basal glutamate synaptic ribbon.",
                        CellType::Cardiomyocyte => "Branched binucleate cardiac myocyte interlocked by Cx43 gap-junction intercalated discs, transverse T-tubules, dense intermyofibrillar mitochondria, and Ca2+-driven contractile sarcomeres.",
                        CellType::Spermatozoon => "Haploid motile spermatozoon uniting an acrosomal enzyme cap, protamine-compacted nucleus, tightly coiled 10-turn mitochondrial midpiece, and 9+2 dynein-driven axonemal flagellum.",
                        CellType::Hepatocyte => "Polyploid binucleate liver hepatocyte enriched in CYP450 smooth ER tubules, peroxisomes, glycogen rosettes, and polarized apical bile canalicular microvilli.",
                        CellType::PancreaticBeta => "Endocrine pancreatic beta cell packed with dense zinc-insulin hexamer granules poised for Ca2+-triggered exocytosis when blood glucose depolarizes K_ATP channels.",
                        CellType::InnerEarHairCell => "Cochlear mechanosensory hair cell crowned with a graded V-staircase of F-actin stereocilia, kinocilium, mechano-gated tip links, and basal RIBEYE synaptic ribbons.",
                        CellType::Adipocyte => "Adipose lipid-buffering cell switching between a single massive unilocular triglyceride droplet (White Fat) and multilocular UCP1 thermogenic mitochondria (Brown Fat).",
                        CellType::Platelet => "Anucleate discoid thrombocyte circled by a marginal tubulin coil and loaded with alpha/dense granules that rapidly polymerize actin filopodia during hemostasis.",
                        CellType::Bacterium => "Prokaryotic rod bacterium lacking a nuclear envelope or ER/mitochondria: circular supercoiled nucleoid DNA, plasmids, 70S ribosomes, peptidoglycan cell wall, and rotary flagellar motor.",
                        CellType::Cyanobacterium => "Oxygenic photosynthetic prokaryote packed with concentric chlorophyll-a/phycobilisome thylakoid lamellae, polyhedral RuBisCO carboxysomes, and gas buoyancy vesicles.",
                        CellType::Archaeon => "Extremophile archaeon encased in a crystalline hexagonal glycoprotein S-layer shell and monolayer tetraether lipids with bacteriorhodopsin proton pumps and a rotary archaellum.",
                        CellType::PlantGuardCell => "Paired plant stomatal guard cell reinforced by radial cellulose microfibrils whose kidney curvature opens the leaf CO2 pore as K+-malate turgor pressure rises.",
                        CellType::MarineDiatom => "Centric/pennate marine diatom encased in interlocking porous opaline silica frustule valves (epitheca & hypotheca) housing golden fucoxanthin chloroplasts.",
                        CellType::Dinoflagellate => "Armored marine dinoflagellate girdled by cellulose thecal plates, equatorial cingulum ribbon flagellum, dinokaryon chromosomes, and shear-triggered blue bioluminescent scintillons.",
                        CellType::Euglena => "Freshwater phototactic flagellate braced by helical proteinaceous pellicle strips, housing a crimson eyespot stigma, emergent whip flagellum, star chloroplasts, and paramylon rings.",
                        CellType::HumanOocyte => "Largest human cell (~120 um): Metaphase-II arrested oocyte encased in a glycoprotein zona pellucida (ZP1-ZP3) with an extruded 1st polar body, sub-cortical granules, and ~100k maternal mitochondria.",
                        CellType::ReptileOvum => "Giant macrolecithal amniote egg dominated by concentric golden lipovitellin yolk platelets and white-yolk latebra core beneath a flattened apical blastodisc holding the germinal vesicle.",
                        _ => self.biological_summary(),
                    };
                }
                self.biological_summary()
            }
            CellType::ImmuneLeukocyte => match self {
                Self::Movement => "Chemotactic leukocyte motility.",
                Self::G0Quiescence => "Resting differentiated leukocyte or hematopoietic stem progenitor from the bifurcating bone-marrow tree (open the Immune Tree menu to switch between all 15 subtypes!).",
                Self::G1Growth => "Cytokine/antigen stimulation activates PI3K-mTOR growth, amplifying secretory Rough ER, phagolysosomes, or lytic granules prior to S-phase clonal expansion.",
                Self::SSynthesis => "Rapid antigen-driven S phase duplicates diploid DNA (2C -> 4C) while specialized subtypes maintain V(D)J-rearranged BCR/TCR loci.",
                Self::G2Preparation => "Mitotic preparation segregates fate determinants asymmetrically and enlarges organelle pools before progenitor or blast division.",
                Self::Prophase => "Nuclear chromatin condenses around the duplicated MTOC pair prior to nuclear envelope breakdown.",
                Self::Prometaphase => "CDK1 triggers NEBD while astral and kinetochore microtubules capture all 23 homologous sister chromatid pairs.",
                Self::Metaphase => "Chromosomes align at x = 0 under Spindle Assembly Checkpoint surveillance.",
                Self::Anaphase => "Separase cleaves cohesin to drive sister chromatid segregation and daughter cell polarization.",
                Self::Telophase => "Twin nuclear envelopes reassemble and Golgi stacks re-coalesce inside both expanding immune daughters.",
                Self::Cytokinesis => "RhoA actomyosin contractile ring abscisses the dividing blast into two immune cells (self-renewal or asymmetric differentiation).",
                Self::Environment | Self::FinalCytokinesis => self.biological_summary(),
            },
            CellType::AnimalMeiosis => match self {
                Self::Movement => "Flagellar 9+2 axonemal gamete motility.",
                Self::G0Quiescence => "Quiescent diploid (2n, 2C) germ progenitor with intact lamina, prominent nucleolus, and primed maternal/paternal homolog territories.",
                Self::G1Growth => "Retinoic acid / Stra8 signaling commits the pre-meiotic germ cell to meiosis; mitochondria and centrosomes prepare for prolonged Prophase I.",
                Self::SSynthesis => "Pre-meiotic S phase replicates DNA (2C -> 4C) while loading meiosis-specific Rec8/Rad21L cohesin along sister chromatids and duplicating centrosomes.",
                Self::G2Preparation => "Chromosomal telomeres cluster on the nuclear lamina (LINC bouquet) as Spo11 induces programmed double-strand breaks to launch homologous recombination.",
                Self::Prophase => "Prophase I (Zygotene–Pachytene): Synaptonemal Complex zippers homologous chromosomes into 4-chromatid bivalent tetrads where DMC1 crossovers form visible X-chiasmata.",
                Self::Prometaphase => "Diakinesis / NEBD: CDK1 dissolves the nuclear envelope; sister kinetochores mono-orient toward the SAME spindle pole so intact homolog bivalents align together.",
                Self::Metaphase => "Metaphase I: Homologous bivalent tetrads biorient randomly along x = 0 (Mendel's Independent Assortment) while tension is held purely by chiasmata + arm cohesin.",
                Self::Anaphase => "Anaphase I (Reductional 2n -> 2 x 1n, 2C): Separase cleaves distal arm Rec8 cohesin while Shugoshin (SGO1/PP2A) shields centromeric Rec8, segregating intact sister dyads!",
                Self::Telophase => "Interkinesis -> Metaphase II: Cytokinesis I pinches two secondary cells as perpendicular Y-axis Meiosis II spindles capture centromeres of the recombinant 2C dyads.",
                Self::Cytokinesis => "Anaphase II / Cytokinesis II: Deprotection of centromeric SGO1 triggers equational sister chromatid cleavage into 4 genetically distinct haploid cells (4 x 1n, 1C).",
                Self::Environment | Self::FinalCytokinesis => self.biological_summary(),
            },
            CellType::PlantParenchyma => match self {
                Self::G0Quiescence => "Turgid polyhedral mesophyll cell (68% central vacuole, 25.4% chloroplasts); Myosin-XI drives steady cortical cytoplasmic streaming (cyclosis) around the tonoplast.",
                Self::G1Growth => "Vacuolar osmotic turgor (0.3-1.0 MPa) drives Lockhart primary cell-wall expansion while chloroplasts and dictyosome Golgi stacks proliferate.",
                Self::SSynthesis => "Nuclear replisomes duplicate genomic DNA (2C -> 4C) without centrioles; transverse cortical microtubules guide cellulose microfibril orientation.",
                Self::G2Preparation => "Transvacuolar strands draw the nucleus from the periphery into the central phragmosome while cortical microtubules begin gathering at the equator.",
                Self::Prophase => "Cortical microtubules and F-actin condense into the equatorial Preprophase Band (PPB) marking the future cell-plate site; gamma-TuRC polar caps form on the nuclear envelope.",
                Self::Prometaphase => "The Preprophase Band disassembles as the nuclear envelope breaks down (NEBD); an acentrosomal barrel-shaped spindle captures chromosome kinetochores.",
                Self::Metaphase => "Sister chromatids biorient along the x = 0 metaphase plate inside the rigid cell wall while vacuoles and chloroplasts partition toward polar cortices.",
                Self::Anaphase => "Cohesin cleavage segregates daughter chromatids toward opposite acentrosomal spindle poles; central midzone microtubules begin organizing the phragmoplast.",
                Self::Telophase => "Twin nuclear envelopes reassemble at opposite poles while antiparallel phragmoplast microtubules deliver Golgi vesicles to initiate the central cell plate.",
                Self::Cytokinesis => "The ring-shaped phragmoplast expands centrifugally outward, fusing callose/pectin Golgi vesicles into a nascent Cell Plate until it joins the parental cell wall.",
                Self::Movement => "Sessile turgor-anchored tissue with accelerated cyclosis.",
                Self::Environment | Self::FinalCytokinesis => self.biological_summary(),
            },
            CellType::ApicomplexanTachyzoite => match self {
                Self::Movement => "Helical TgMyoA-GAP45 gliding & conoid probing.",
                Self::G0Quiescence => "Slow-cycling bradyzoite / extracellular invasive zoite (1C): retracted 14-fiber tubulin conoid ready for Ca2+-triggered protrusion, 10-12 clubbed rhoptries, apical micronemes, 4-membrane apicoplast, and single peripheral lasso mitochondrion (PMC99006, PMC2173456).",
                Self::G1Growth => "Active crescent tachyzoite (~6 x 2 um, ~4 h G1): TgMyoA-MLC1-GAP45/50 glideosome translocates MIC2/AMA1 adhesins rearward along 22 helical subpellicular MTs while single apical Golgi & apicoplast support biosynthesis (PMC125985, PMC3954763).",
                Self::SSynthesis => "Haploid 1C -> 2C DNA synthesis (<=2 h): bipartite centrosome duplicates, the single apical Golgi stack divides laterally into two stacks, and APP1/APP3 tether the elongating 4-membrane apicoplast (PMC1904476, PMC13639030).",
                Self::G2Preparation => "Centrosomes associate with the MORN1 nuclear-envelope centrocone while striated fiber assemblins (TgSFA2/3) sprout to template two internal daughter Apical Polar Rings (PMC8072463).",
                Self::Prophase => "Early endodyogeny: two dome-shaped internal daughter IMC scaffolds, nascent conoids, and 22 daughter subpellicular MTs assemble de novo inside the intact mother cytoplasm (PMC12421850).",
                Self::Prometaphase => "Closed mitosis inside the MORN1 centrocone captures chromosome kinetochores without nuclear envelope breakdown (100% intact NE) while the elongated apicoplast spans beneath both daughter buds.",
                Self::Metaphase => "Daughter IMC scaffolds extend apico-basally around the twin Golgi stacks as DrpA severs the 4-membrane apicoplast into two inherited plastids and nascent rhoptries bud at each daughter apex (PMC13639030).",
                Self::Anaphase => "The intact nucleus bends into a horseshoe/dumbbell and partitions into the two elongating internal daughter IMC corsets alongside branches of the single lasso mitochondrion (PMC99006).",
                Self::Telophase => "MORN1 basal complexes constrict the posterior ends of both internal daughters while the maternal IMC and maternal conoid disassemble into the basal residual zone (PMC8072463).",
                Self::Cytokinesis => "Rab11A-MTIP vesicles deliver plasma membrane from the anterior poles to the posterior residual body, releasing two mature crescent 1C tachyzoites in a rosette (PMC2622761).",
                Self::Environment | Self::FinalCytokinesis => self.biological_summary(),
            },
            CellType::CiliateParamecium => match self {
                Self::Movement => "Metachronal ciliary swimming.",
                Self::G0Quiescence => "Thigmotactic Paramecium resting on organic fibers: somatic cilia quiver gently while 35.5 Hz oral groove cilia sweep bacteria into the cytopharynx and twin star-shaped radial-canal contractile vacuoles expel freshwater influx (PMC8208649, PMC3907369).",
                Self::G1Growth => "Active vegetative swimmer: ~4,000 cilia beat in dexio-antiplectic metachronal waves (~31.4 Hz) while digestive vacuoles circulate along the cytopharynx -> acidosome (pH ~3) -> lysosome -> cytoproct cyclosis loop (PMC8964087, PMC11839807).",
                Self::SSynthesis => "Polyploid somatic Macronucleus (~800n) and diploid germline Micronucleus (2n) replicate DNA concurrently with Centrin2/3-guided cortical basal-body duplication along longitudinal kineties (PMC8964087, PMC11334263).",
                Self::G2Preparation => "Stomatogenesis assembles a posterior anarchic basal-body field for the future opisthe oral apparatus while Dop1p/Vma4p nucleate new anterior/posterior contractile vacuole pores (PMC10729820).",
                Self::Prophase => "Diploid germline Micronucleus detaches from its Macronuclear pocket and swells into closed mitotic prophase while the polyploid Macronucleus condenses slightly near the cell equator (PMC10077201).",
                Self::Prometaphase => "Intranuclear microtubules assemble a closed mitotic spindle inside the intact Micronuclear envelope as cortical alveolar units double along each kinety.",
                Self::Metaphase => "Germline Micronuclear chromosomes align at the intranuclear equator while intramacronuclear microtubule bundles polymerize along the anterior-posterior axis.",
                Self::Anaphase => "The Micronucleus extends a long intranuclear separation spindle into anterior proter and posterior opisthe poles while the Macronucleus stretches amitotically into an elongated axial rod without NEBD (PMC11334263).",
                Self::Telophase => "Daughter Micronuclei reform at both poles, the Macronucleus constricts amitotically at the fission plane, and twin oral grooves + four star CVCs establish proter and opisthe symmetry.",
                Self::Cytokinesis => "Transverse perkinetal fission furrow constricts across the cell equator perpendicular to longitudinal ciliary rows, releasing ciliated anterior proter and posterior opisthe daughters.",
                Self::Environment | Self::FinalCytokinesis => self.biological_summary(),
            },
            CellType::MammalianNeuron => match self {
                Self::Movement => "Growth-cone filopodial probing.",
                Self::G0Quiescence => "Terminally differentiated post-mitotic multipolar neuron: Nissl Rough ER in soma/dendrites (PAEZ-excluded from axon), Ankyrin-G AIS & Nav1.6 Nodes of Ranvier driving saltatory action potentials, bidirectional Kinesin/Dynein axonal transport, and 40 nm VGLUT synaptic vesicle exocytosis.",
                Self::G1Growth => "Dividing ventricular-zone neural progenitor / neuroblast expanding biosynthetic pools ahead of the neurogenic cell cycle (PMC5316641).",
                Self::SSynthesis => "Neuroblast S-phase DNA synthesis (2C -> 4C) and centriole duplication prior to neurogenic mitosis.",
                Self::G2Preparation => "Pre-mitotic neuroblast retracts basal/apical processes and prepares CDK1/Cyclin-B for neurogenic division.",
                Self::Prophase => "Rounded mitotic neuroblast compacts sister chromatids as centrosomal asters migrate to opposite poles.",
                Self::Prometaphase => "Nuclear envelope breakdown (NEBD) allows spindle microtubules to capture neuroblast kinetochores.",
                Self::Metaphase => "Spindle orientation determines symmetric vs. asymmetric neurogenic fate along the metaphase plate.",
                Self::Anaphase => "Daughter chromatids segregate poleward as the neuroblast elongates.",
                Self::Telophase => "Euchromatic neuronal daughter nuclei reform and initiate Tbr1/NCAM1 post-mitotic transcriptional programs (PMC5316641).",
                Self::Cytokinesis => "Newborn neuron completes abscission and extends Dotti-Banker Stage 2/3 growth-cone neurites and a nascent axon toward G0 synaptic maturity.",
                Self::Environment | Self::FinalCytokinesis => self.biological_summary(),
            },
            CellType::ProtistAmoebaProteus => match self {
                Self::Movement => "Lobopodial fountain crawling.",
                Self::G0Quiescence => "Resting freshwater Amoeba proteus (9.36e5 um^3, BNID 117325); ApAQP aquaporin and V-ATPase spongiome tubules drive rhythmic contractile vacuole diastole and systole.",
                Self::G1Growth => "Cortical actomyosin-II uroid contraction drives Newtonian endoplasm (4.5 cP) forward in parabolic Poiseuille fountain flow into blunt lobopodia with anterior hyaline caps while engulfing Chilomonas prey.",
                Self::SSynthesis => "Polyploid chromosomes replicate inside the biconcave discoid nucleus supported by a ~300 nm hexagonal honeycomb fibrous lamina and dozens of peripheral cortical nucleoli (PMC2107511).",
                Self::G2Preparation => "Mitochondrial (~3.4e5/cell, BNID 117328), ribosomal, and bipyramidal triuret crystal populations double as locomotory pseudopodial streaming begins slowing prior to mitosis.",
                Self::Prophase => "Amoeba proteus retracts its long locomotory lobopodia and rounds into a spherical mitotic division sphere studded with short radiating hyaline blebs.",
                Self::Prometaphase => "The inner hexagonal honeycomb fibrous lamina disassembles and fenestrates, allowing acentriolar microtubule bundles to organize across condensed chromosomes.",
                Self::Metaphase => "Chromosomes align along an equatorial plate driven by multipolar acentriolar spindle fibers inside the rounded division sphere.",
                Self::Anaphase => "Daughter chromosome plates segregate toward opposite poles while central spindle bundles elongate the amoeboid division sphere.",
                Self::Telophase => "Nuclear membranes and peripheral nucleoli reform around polar chromatin clusters as the honeycomb fibrous lamina begins reconstituting.",
                Self::Cytokinesis => "Equatorial actomyosin binary fission cleaves the waist while polar leading edges extend fresh locomotory lobopodia with hyaline caps to crawl apart.",
                Self::Environment | Self::FinalCytokinesis => self.biological_summary(),
            },
            CellType::FungalBuddingYeast => match self {
                Self::Movement => "Buffered Brownian suspension.",
                Self::G0Quiescence => "Stationary-phase unbudded mother yeast enclosed by a 70 nm beta-1,3/1,6-glucan & mannoprotein wall with chitin bud scars, intact nucleus with crescent nucleolus, and ergosterol lipid droplets.",
                Self::G1Growth => "Mother cell grows to critical START size (~72 um^3); Cdc42p GTPase breaks cortical symmetry at the nascent bud site adjacent to prior chitin bud scars.",
                Self::SSynthesis => "Septin filaments (Cdc3/10/11/12) assemble the bud-neck hourglass collar as the daughter bud emerges; Myo2p streams Sec4p vesicles along Bni1p actin cables while DNA & the Spindle Pole Body duplicate.",
                Self::G2Preparation => "Cdk1/Clb2 switches bud growth from apical to isotropic ovoid expansion while Vac17/Myo2p transports vacuolar inheritance tubules and cortical mitochondria across the bud neck.",
                Self::Prophase => "CLOSED MITOSIS: The nuclear envelope remains 100% intact as embedded Spindle Pole Bodies (SPBs) separate inside the nuclear membrane to assemble a short intranuclear spindle.",
                Self::Prometaphase => "Cytoplasmic astral microtubules from the daughter-bound SPB thread through the septin neck to the bud cortex via Kar9p and Dyn1p dynein, positioning the intact nucleus against the neck.",
                Self::Metaphase => "All 16 replicated yeast chromosome pairs biorient along the intranuclear spindle spanning the mother side of the bud neck while the Spindle Assembly Checkpoint verifies tension.",
                Self::Anaphase => "Intranuclear spindle elongation stretches the intact nuclear envelope into a dramatic dumbbell hourglass bridge right through the narrow septin bud neck into the daughter bud!",
                Self::Telophase => "Mitotic Exit Network (MEN) triggers karyokinetic fission of the dumbbell nuclear envelope into separate mother and bud nuclei (each with a crescent nucleolus); the septin collar splits into a double ring.",
                Self::Cytokinesis => "The bud-neck actomyosin ring constricts alongside Chs2p chitin synthase to lay down the centripetal Chitin Primary Septum, leaving a new crater bud scar on the mother cell.",
                Self::Environment | Self::FinalCytokinesis => self.biological_summary(),
            },
        }
    }

    pub fn biological_summary(self) -> &'static str {
        match self {
            Self::Environment => "Direct tissue microenvironment displaying cooperative neighbor cells, extracellular scaffolds, and localized physiological signaling.",
            Self::Movement => "G0 locomotion state: branched Arp2/3 lamellipodial & focal-adhesion migration on collagen ECM (somatic) or 9+2 axonemal flagellar motility (meiotic gamete).",
            Self::G0Quiescence => "Cell exits active proliferation into steady metabolic state; intact single nucleus with prominent nucleolus, radial microtubule array from single MTOC, active vesicular traffic.",
            Self::G1Growth => "Rapid biosynthetic expansion (~11 h of 24 h human cycle); cell volume and mitochondrial/ribosomal pools expand ahead of the G1/S Restriction Point.",
            Self::SSynthesis => "Nuclear replisomes duplicate all chromosomes into cohesin-linked sister chromatids (2C -> 4C) while the mother/daughter centriole pair duplicates (~8 h).",
            Self::G2Preparation => "Cell approaches ~2x G1 volume (~4 h); duplicated centrosomes mature pericentriolar gamma-TuRC rings and verify DNA integrity at the G2/M checkpoint.",
            Self::Prophase => "Condensin complexes compact chromatin into discrete X-shaped sister chromatids; nucleolus disperses; duplicated centrosomes migrate toward opposite poles.",
            Self::Prometaphase => "CDK1 phosphorylates nuclear lamins triggering Nuclear Envelope Breakdown (NEBD) into mitotic vesicles; Golgi fragments; dynamic microtubules probe and capture kinetochores.",
            Self::Metaphase => "Bioriented chromosomes oscillate along the x = 0 metaphase plate; the Spindle Assembly Checkpoint (SAC) inhibits APC/C until all kinetochores register balanced tension.",
            Self::Anaphase => "Separase cleaves cohesin; shortening kinetochore fibers pull daughter chromatids poleward (Anaphase A) while antiparallel polar microtubules slide apart elongating the cell (Anaphase B).",
            Self::Telophase => "Nuclear pore complexes and inner/outer nuclear membranes reassemble around both polar chromosome clusters; chromosomes decondense and Golgi ribbons re-coalesce.",
            Self::Cytokinesis => "RhoA activates the equatorial F-actin + Myosin-II contractile ring, pinching the plasma membrane cleavage furrow around the central midbody to partition two daughter cells.",
            Self::FinalCytokinesis => "ESCRT-III scission completes abscission, leaving two separated daughter cells with independent membranes, nuclei, ER, Golgi, and balanced organelles.",
        }
    }

    pub fn inspection_phase_window(self) -> (f32, f32) {
        match self {
            Self::Environment | Self::Movement | Self::G0Quiescence => (0.0, 0.0),
            Self::G1Growth => (0.00, 0.22),
            Self::SSynthesis => (0.22, 0.42),
            Self::G2Preparation => (0.42, 0.56),
            Self::Prophase => (0.56, 0.64),
            Self::Prometaphase => (0.64, 0.72),
            Self::Metaphase => (0.72, 0.80),
            Self::Anaphase => (0.80, 0.87),
            Self::Telophase => (0.87, 0.91),
            Self::Cytokinesis => (0.91, 0.965),
            Self::FinalCytokinesis => (0.965, 1.00),
        }
    }

    pub fn canonical_midpoint_phi(self) -> f32 {
        match self {
            Self::Environment | Self::Movement | Self::G0Quiescence => 0.04,
            other => {
                let (a, b) = other.inspection_phase_window();
                0.5 * (a + b)
            }
        }
    }

    pub fn from_proliferating_phi(phi: f32) -> Self {
        let p = phi.rem_euclid(1.0);
        if p < 0.22 {
            Self::G1Growth
        } else if p < 0.42 {
            Self::SSynthesis
        } else if p < 0.56 {
            Self::G2Preparation
        } else if p < 0.64 {
            Self::Prophase
        } else if p < 0.72 {
            Self::Prometaphase
        } else if p < 0.80 {
            Self::Metaphase
        } else if p < 0.87 {
            Self::Anaphase
        } else if p < 0.91 {
            Self::Telophase
        } else if p < 0.965 {
            Self::Cytokinesis
        } else {
            Self::FinalCytokinesis
        }
    }

    pub fn from_cli_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "env" | "environment" | "tissue" => Some(Self::Environment),
            "movement" | "move" | "motility" | "locomotion" => Some(Self::Movement),
            "g0" | "quiescence" => Some(Self::G0Quiescence),
            "g1" => Some(Self::G1Growth),
            "s" | "synthesis" => Some(Self::SSynthesis),
            "g2" => Some(Self::G2Preparation),
            "prophase" => Some(Self::Prophase),
            "prometaphase" | "prometa" => Some(Self::Prometaphase),
            "metaphase" => Some(Self::Metaphase),
            "anaphase" => Some(Self::Anaphase),
            "telophase" => Some(Self::Telophase),
            "cytokinesis" => Some(Self::Cytokinesis),
            "final" | "final-cytokinesis" | "abscission" | "two-cells" | "2-cells" => {
                Some(Self::FinalCytokinesis)
            }
            _ => None,
        }
    }
}

/// Derived continuous morphological parameters across Animal, Plant, and Fungal Budding Yeast cells.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CycleMorphology {
    pub cell_type: CellType,
    pub stage: CellCycleStage,
    pub phi: f32,
    pub volume_scale: f32,
    pub half_axis_x_um: f32,
    pub radius_yz_um: f32,
    pub furrow_pinch: f32,
    pub protoplast_turgor_scale: f32,
    pub preprophase_band: f32,
    pub cell_plate_radius_frac: f32,
    pub phragmoplast_intensity: f32,
    pub vacuole_bipolar_split: f32,
    // Fungal Budding Yeast specific fields
    /// Daughter bud relative radius (`0.0` unbudded in G0/early G1 -> `0.86` mature daughter bud in M/Cytokinesis).
    pub yeast_bud_growth: f32,
    /// Mother-bud neck X coordinate (`um`, `~ +3.6 um` in model space).
    pub yeast_neck_x_um: f32,
    /// Septin hourglass/double-ring collar assembly (`0.0 ..= 1.0`).
    pub yeast_septin_collar: f32,
    /// Closed-mitosis anaphase dumbbell nuclear elongation across the bud neck (`0.0 ..= 1.0`).
    pub yeast_closed_dumbbell: f32,
    /// Centripetal Chitin Primary Septum closure fraction (`0.0` open neck -> `1.0` closed chitin septum).
    pub yeast_primary_septum: f32,
    // Protist Amoeba proteus specific fields
    pub amoeba_lobopod_extension: f32,
    pub amoeba_division_sphere: f32,
    pub amoeba_honeycomb_lamina: f32,
    pub amoeba_motility_time_s: f32,
    pub neuron_outgrowth: f32,
    pub paramecium_mac_elongation: f32,
    pub paramecium_mic_spindle: f32,
    pub apicomplexan_bud_growth: f32,
    #[serde(default)]
    pub apicomplexan_apicoplast_split: f32,
    #[serde(default)]
    pub immune_subtype: ImmuneCellSubtype,
    #[serde(default)]
    pub motility_active: bool,
    #[serde(default)]
    pub environment_mode: bool,
    #[serde(default)]
    pub abscission_complete: bool,
    #[serde(default)]
    pub daughter_separation_um: f32,
    #[serde(default)]
    pub motility_time_s: f32,
    #[serde(default)]
    pub meiosis_synapsis: f32,
    #[serde(default)]
    pub meiosis_crossover_rate: f32,
    #[serde(default)]
    pub meiosis_ii_progress: f32,
    #[serde(default)]
    pub meiosis_tetrad_split: f32,
    #[serde(default)]
    pub cnidocyte_trigger_bend: f32,
    #[serde(default)]
    pub cnidocyte_discharge: f32,
    pub nuclear_envelope_integrity: f32,
    pub twin_daughter_nuclei: bool,
    pub chromatin_condensation: f32,
    pub dna_c_value: f32,
    pub replication_activity: f32,
    pub centrosome_pole_x_um: f32,
    pub centrosome_duplicated: bool,
    pub chromatid_poleward_offset_um: f32,
    pub metaphase_alignment: f32,
    pub nucleolus_integrity: f32,
    pub golgi_fragmentation: f32,
    pub spindle_intensity: f32,
    pub contractile_ring_tension: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CellCycleMolecularState {
    pub cyclin_d_e: f32,
    pub cyclin_b_cdk1: f32,
    pub apc_c_cdc20: f32,
    pub cohesin_integrity: f32,
    pub securin: f32,
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CellCycleController {
    #[serde(default)]
    pub environment_mode: bool,
    #[serde(default)]
    pub movement_mode: bool,
    pub quiescent_g0: bool,
    pub phi: f32,
    pub auto_advance: bool,
    pub cycle_period_seconds: f32,
    pub enforce_sac_checkpoint: bool,
    pub nocodazole_active: bool,
    pub furrow_inhibitor_active: bool,
    pub kinetochore_satisfaction: f32,
    pub checkpoint_arrested_reason: Option<String>,
}

impl Default for CellCycleController {
    fn default() -> Self {
        Self {
            environment_mode: false,
            movement_mode: false,
            quiescent_g0: false,
            phi: CellCycleStage::G1Growth.canonical_midpoint_phi(),
            auto_advance: false,
            cycle_period_seconds: 180.0,
            enforce_sac_checkpoint: true,
            nocodazole_active: false,
            furrow_inhibitor_active: false,
            kinetochore_satisfaction: 1.0,
            checkpoint_arrested_reason: None,
        }
    }
}

impl CellCycleController {
    pub fn set_stage(&mut self, stage: CellCycleStage) {
        match stage {
            CellCycleStage::Environment => {
                self.environment_mode = true;
                self.movement_mode = false;
                self.quiescent_g0 = true;
                self.phi = 0.04;
            }
            CellCycleStage::Movement => {
                self.environment_mode = false;
                self.movement_mode = true;
                self.quiescent_g0 = true;
                self.phi = 0.04;
            }
            CellCycleStage::G0Quiescence => {
                self.environment_mode = false;
                self.movement_mode = false;
                self.quiescent_g0 = true;
                self.phi = 0.04;
            }
            _ => {
                self.environment_mode = false;
                self.movement_mode = false;
                self.quiescent_g0 = false;
                self.phi = stage.canonical_midpoint_phi();
            }
        }
        self.checkpoint_arrested_reason = None;
    }

    pub fn current_stage(&self) -> CellCycleStage {
        if self.environment_mode {
            CellCycleStage::Environment
        } else if self.movement_mode {
            CellCycleStage::Movement
        } else if self.quiescent_g0 {
            CellCycleStage::G0Quiescence
        } else {
            CellCycleStage::from_proliferating_phi(self.phi)
        }
    }

    pub fn step(&mut self, dt_s: f32, atp_mm: f32) {
        self.kinetochore_satisfaction = if self.nocodazole_active {
            (self.kinetochore_satisfaction - dt_s * 0.8).clamp(0.08, 1.0)
        } else {
            (self.kinetochore_satisfaction + dt_s * 0.6).clamp(0.0, 1.0)
        };

        self.checkpoint_arrested_reason = None;
        if !self.auto_advance || self.quiescent_g0 || self.movement_mode || self.environment_mode {
            return;
        }

        let rate = (1.0 / self.cycle_period_seconds.max(12.0)) * (atp_mm / 3.0).clamp(0.15, 1.4);
        let next_phi = self.phi + dt_s * rate;

        if self.enforce_sac_checkpoint && atp_mm < 0.35 && self.phi < 0.22 && next_phi >= 0.215 {
            self.phi = 0.215;
            self.checkpoint_arrested_reason =
                Some("START / Restriction Point Arrest (ATP < 0.35 mM)".to_string());
            return;
        }

        if self.enforce_sac_checkpoint
            && self.kinetochore_satisfaction < 0.92
            && self.phi < 0.80
            && next_phi >= 0.792
        {
            self.phi = 0.792;
            self.checkpoint_arrested_reason = Some(
                "Spindle Assembly / Orientation Checkpoint Arrest: Unattached Kinetochores"
                    .to_string(),
            );
            return;
        }

        self.phi = next_phi.rem_euclid(1.0);
    }

    pub fn evaluate_molecular_state_at_phi(
        phi: f32,
        quiescent_g0: bool,
        sac_arrested: bool,
    ) -> CellCycleMolecularState {
        if quiescent_g0 {
            return CellCycleMolecularState {
                cyclin_d_e: 0.08,
                cyclin_b_cdk1: 0.04,
                apc_c_cdc20: 0.05,
                cohesin_integrity: 1.0,
                securin: 0.12,
            };
        }
        let p = phi.rem_euclid(1.0);
        let cyclin_d_e =
            (0.10 + 0.86 * smoothstep(0.04, 0.22, p) * (1.0 - smoothstep(0.38, 0.58, p)))
                .clamp(0.0, 1.0);
        let mpf_rise = smoothstep(0.24, 0.72, p);
        let apc_trigger = if sac_arrested {
            0.0
        } else {
            smoothstep(0.78, 0.83, p) * (1.0 - smoothstep(0.93, 0.99, p))
        };
        let apc_c_cdc20 = (0.04 + 0.92 * apc_trigger).clamp(0.0, 1.0);
        let mpf_drop = if sac_arrested {
            0.0
        } else {
            smoothstep(0.79, 0.85, p)
        };
        let cyclin_b_cdk1 = (0.05 + 0.93 * mpf_rise * (1.0 - 0.94 * mpf_drop)).clamp(0.0, 1.0);
        let securin_drop = if sac_arrested {
            0.0
        } else {
            smoothstep(0.78, 0.83, p)
        };
        let securin =
            (0.10 + 0.85 * smoothstep(0.26, 0.68, p) * (1.0 - securin_drop)).clamp(0.0, 1.0);
        let cohesin_integrity = if sac_arrested {
            1.0
        } else {
            (1.0 - 0.92 * smoothstep(0.79, 0.84, p) + 0.85 * smoothstep(0.94, 0.995, p))
                .clamp(0.08, 1.0)
        };
        CellCycleMolecularState {
            cyclin_d_e,
            cyclin_b_cdk1,
            apc_c_cdc20,
            cohesin_integrity,
            securin,
        }
    }

    pub fn evaluate_molecular_state(&self) -> CellCycleMolecularState {
        let reason_sac = self
            .checkpoint_arrested_reason
            .as_deref()
            .map(|s| s.contains("SAC"))
            .unwrap_or(false);
        let sac_arrested = reason_sac
            || (self.enforce_sac_checkpoint
                && self.nocodazole_active
                && !self.quiescent_g0
                && self.phi >= 0.74);
        Self::evaluate_molecular_state_at_phi(self.phi, self.quiescent_g0, sac_arrested)
    }

    pub fn evaluate_morphology(
        &self,
        cell_type: CellType,
        base_radius_um: f32,
        turgor_mpa: f32,
    ) -> CycleMorphology {
        let turgor_clamped = turgor_mpa.clamp(0.0, 1.0);
        let protoplast_turgor_scale = match cell_type {
            CellType::PlantParenchyma => 0.74 + 0.26 * smoothstep(0.0, 0.45, turgor_clamped),
            CellType::FungalBuddingYeast => 0.82 + 0.18 * smoothstep(0.0, 0.40, turgor_clamped),
            CellType::PlantGuardCell => 0.72 + 0.28 * turgor_clamped,
            CellType::Adipocyte => {
                if turgor_clamped < 0.5 {
                    0.80
                } else {
                    1.0
                }
            }
            CellType::AnimalSomatic
            | CellType::AnimalMeiosis
            | CellType::ImmuneLeukocyte
            | CellType::ProtistAmoebaProteus
            | CellType::MammalianNeuron
            | CellType::CiliateParamecium
            | CellType::ApicomplexanTachyzoite
            | CellType::Osteocyte
            | CellType::SkeletalMyocyte
            | CellType::IntestinalEnterocyte
            | CellType::AlveolarPneumocyte
            | CellType::CnidarianCnidocyte
            | CellType::Erythrocyte
            | CellType::Photoreceptor
            | CellType::Cardiomyocyte
            | CellType::Spermatozoon
            | CellType::Hepatocyte
            | CellType::PancreaticBeta
            | CellType::InnerEarHairCell
            | CellType::Platelet
            | CellType::Bacterium
            | CellType::Cyanobacterium
            | CellType::Archaeon
            | CellType::MarineDiatom
            | CellType::Dinoflagellate
            | CellType::Euglena
            | CellType::HumanOocyte
            | CellType::ReptileOvum => 1.0,
        };

        if self.quiescent_g0 || self.movement_mode || self.environment_mode {
            let (hx, ryz) = match cell_type {
                CellType::AnimalSomatic | CellType::ImmuneLeukocyte => {
                    (base_radius_um, base_radius_um)
                }
                CellType::AnimalMeiosis => (base_radius_um * 1.02, base_radius_um * 1.02),
                CellType::PlantParenchyma => (10.8, 8.2),
                CellType::FungalBuddingYeast => (7.6, 6.4),
                CellType::ProtistAmoebaProteus => (11.2, 6.2),
                CellType::MammalianNeuron => (13.4, 4.6),
                CellType::CiliateParamecium => (13.2, 4.25),
                CellType::ApicomplexanTachyzoite => (10.2, 3.35),
                CellType::Osteocyte => (6.4, 4.2),
                CellType::SkeletalMyocyte => (13.5, 5.6),
                CellType::IntestinalEnterocyte => (5.4, 5.2),
                CellType::AlveolarPneumocyte => (8.4, 6.2),
                CellType::CnidarianCnidocyte => (5.8, 5.8),
                CellType::Erythrocyte => (6.4, 6.4),
                CellType::Photoreceptor => (4.6, 10.2),
                CellType::Cardiomyocyte => (11.4, 5.4),
                CellType::Spermatozoon => (6.2, 4.4),
                CellType::Hepatocyte => (9.2, 8.6),
                CellType::PancreaticBeta => (8.8, 8.6),
                CellType::InnerEarHairCell => (6.4, 8.8),
                CellType::Adipocyte => (10.6, 10.2),
                CellType::Platelet => (6.6, 2.8),
                CellType::Bacterium => (9.6, 4.4),
                CellType::Cyanobacterium => (8.4, 5.8),
                CellType::Archaeon => (7.6, 7.4),
                CellType::PlantGuardCell => (7.8, 9.8),
                CellType::MarineDiatom => (9.4, 4.8),
                CellType::Dinoflagellate => (8.4, 9.6),
                CellType::Euglena => (11.2, 4.8),
                CellType::HumanOocyte => (10.6, 10.6),
                CellType::ReptileOvum => (11.0, 11.0),
            };
            let g0_stage = if self.environment_mode {
                CellCycleStage::Environment
            } else if self.movement_mode {
                CellCycleStage::Movement
            } else {
                CellCycleStage::G0Quiescence
            };
            return CycleMorphology {
                cell_type,
                stage: g0_stage,
                phi: 0.0,
                volume_scale: 1.0,
                half_axis_x_um: hx,
                radius_yz_um: ryz,
                furrow_pinch: 0.0,
                protoplast_turgor_scale,
                preprophase_band: 0.0,
                cell_plate_radius_frac: 0.0,
                phragmoplast_intensity: 0.0,
                vacuole_bipolar_split: 0.0,
                yeast_bud_growth: 0.0,
                yeast_neck_x_um: 3.6,
                yeast_septin_collar: 0.0,
                yeast_closed_dumbbell: 0.0,
                yeast_primary_septum: 0.0,
                amoeba_lobopod_extension: if cell_type == CellType::ProtistAmoebaProteus {
                    0.88
                } else {
                    0.0
                },
                amoeba_division_sphere: 0.0,
                amoeba_honeycomb_lamina: if cell_type == CellType::ProtistAmoebaProteus {
                    1.0
                } else {
                    0.0
                },
                amoeba_motility_time_s: 0.0,
                neuron_outgrowth: if cell_type == CellType::MammalianNeuron {
                    1.0
                } else {
                    0.0
                },
                paramecium_mac_elongation: 0.0,
                paramecium_mic_spindle: 0.0,
                apicomplexan_bud_growth: 0.0,
                apicomplexan_apicoplast_split: 0.0,
                motility_active: self.movement_mode,
                environment_mode: self.environment_mode,
                abscission_complete: false,
                daughter_separation_um: 0.0,
                motility_time_s: 0.0,
                meiosis_synapsis: 0.0,
                meiosis_crossover_rate: if cell_type == CellType::AnimalMeiosis {
                    turgor_clamped
                } else {
                    0.0
                },
                meiosis_ii_progress: 0.0,
                meiosis_tetrad_split: 0.0,
                cnidocyte_trigger_bend: 0.0,
                cnidocyte_discharge: 0.0,
                immune_subtype: ImmuneCellSubtype::default(),
                nuclear_envelope_integrity: if cell_type.is_anucleate() || cell_type.is_prokaryote() {
                    0.0
                } else {
                    1.0
                },
                twin_daughter_nuclei: false,
                chromatin_condensation: 0.08,
                dna_c_value: if cell_type.is_anucleate() {
                    0.0
                } else if (cell_type == CellType::AnimalMeiosis && self.movement_mode)
                    || matches!(
                        cell_type,
                        CellType::ApicomplexanTachyzoite
                            | CellType::Spermatozoon
                            | CellType::Bacterium
                            | CellType::Archaeon
                            | CellType::Dinoflagellate
                            | CellType::ReptileOvum
                    )
                {
                    1.0
                } else if matches!(cell_type, CellType::Cardiomyocyte | CellType::Hepatocyte) {
                    4.0
                } else {
                    2.0
                },
                replication_activity: 0.0,
                centrosome_pole_x_um: 4.3,
                centrosome_duplicated: false,
                chromatid_poleward_offset_um: 0.0,
                metaphase_alignment: 0.0,
                nucleolus_integrity: if cell_type.is_anucleate() || cell_type.is_prokaryote() {
                    0.0
                } else {
                    1.0
                },
                golgi_fragmentation: if matches!(
                    cell_type,
                    CellType::AnimalSomatic | CellType::AnimalMeiosis | CellType::ImmuneLeukocyte
                    | CellType::Osteocyte | CellType::SkeletalMyocyte | CellType::IntestinalEnterocyte
                    | CellType::AlveolarPneumocyte | CellType::CnidarianCnidocyte
                    | CellType::Cardiomyocyte | CellType::Hepatocyte | CellType::PancreaticBeta
                    | CellType::MarineDiatom | CellType::Dinoflagellate | CellType::Euglena
                ) && self.nocodazole_active
                {
                    0.85
                } else {
                    0.0
                },
                spindle_intensity: 0.0,
                contractile_ring_tension: 0.0,
            };
        }

        let p = self.phi.rem_euclid(1.0);
        let stage = CellCycleStage::from_proliferating_phi(p);

        // Budding yeast emerges its daughter bud at G1/S START (`p = 0.19`) and expands it through M phase
        let yeast_bud_growth = if cell_type == CellType::FungalBuddingYeast {
            0.86 * smoothstep(0.18, 0.82, p)
        } else {
            0.0
        };
        let yeast_neck_x_um = 3.6;
        let yeast_septin_collar = if cell_type == CellType::FungalBuddingYeast {
            smoothstep(0.16, 0.24, p)
        } else {
            0.0
        };
        let yeast_closed_dumbbell = if cell_type == CellType::FungalBuddingYeast {
            smoothstep(0.79, 0.85, p) * (1.0 - smoothstep(0.88, 0.92, p))
        } else {
            0.0
        };
        let raw_septum = if cell_type == CellType::FungalBuddingYeast {
            smoothstep(0.91, 0.995, p)
        } else {
            0.0
        };
        let yeast_primary_septum = if self.furrow_inhibitor_active {
            raw_septum * 0.15
        } else {
            raw_septum
        };

        let volume_scale = if cell_type == CellType::FungalBuddingYeast {
            1.0 + 0.64 * yeast_bud_growth.powi(3)
        } else {
            1.0 + smoothstep(0.0, 0.56, p)
        };

        let (half_axis_x_um, radius_yz_um, furrow_pinch, contractile_ring_tension) = match cell_type
        {
            CellType::AnimalSomatic | CellType::ImmuneLeukocyte => {
                let isotropic_r = base_radius_um * volume_scale.cbrt();
                let elongation = smoothstep(0.79, 0.97, p);
                let raw_pinch = smoothstep(0.86, 0.995, p) * 0.84;
                let pinch = if self.furrow_inhibitor_active {
                    raw_pinch * 0.12
                } else {
                    raw_pinch
                };
                let ring = if self.furrow_inhibitor_active {
                    smoothstep(0.83, 0.94, p) * 0.15
                } else {
                    smoothstep(0.83, 0.96, p)
                };
                (
                    isotropic_r * (1.0 + 0.44 * elongation),
                    isotropic_r * (1.0 - 0.11 * elongation),
                    pinch,
                    ring,
                )
            }
            CellType::AnimalMeiosis => {
                let isotropic_r = base_radius_um * volume_scale.cbrt();
                let elongation = smoothstep(0.79, 0.94, p);
                let raw_pinch = smoothstep(0.84, 0.93, p) * 0.86;
                let pinch = if self.furrow_inhibitor_active {
                    raw_pinch * 0.14
                } else {
                    raw_pinch
                };
                let ring = if self.furrow_inhibitor_active {
                    smoothstep(0.82, 0.98, p) * 0.15
                } else {
                    smoothstep(0.82, 0.98, p)
                };
                (
                    isotropic_r * (1.0 + 0.42 * elongation),
                    isotropic_r * (1.0 - 0.10 * elongation),
                    pinch,
                    ring,
                )
            }
            CellType::PlantParenchyma => {
                let axial_growth =
                    1.0 + 0.34 * smoothstep(0.0, 0.92, p) * (0.4 + 0.6 * turgor_clamped);
                (10.8 * axial_growth, 8.2, 0.0, 0.0)
            }
            CellType::FungalBuddingYeast => {
                // Mother ovoid radius_x = 7.6, radius_yz = 6.4 centered at x = -3.8; bud emerges past neck x = +3.6
                let ring = if self.furrow_inhibitor_active {
                    smoothstep(0.88, 0.96, p) * 0.15
                } else {
                    smoothstep(0.88, 0.98, p)
                };
                (7.6, 6.4, 0.0, ring)
            }
            CellType::ProtistAmoebaProteus => {
                let div_sphere = smoothstep(0.54, 0.63, p) * (1.0 - smoothstep(0.84, 0.92, p));
                let raw_pinch = smoothstep(0.86, 0.995, p) * 0.82;
                let pinch = if self.furrow_inhibitor_active {
                    raw_pinch * 0.14
                } else {
                    raw_pinch
                };
                let ring = if self.furrow_inhibitor_active {
                    smoothstep(0.84, 0.94, p) * 0.15
                } else {
                    smoothstep(0.84, 0.97, p)
                };
                let hx = 11.4 * (1.0 - 0.36 * div_sphere) + 2.2 * smoothstep(0.85, 0.98, p);
                let ryz = 6.0 * (1.0 + 0.22 * div_sphere);
                (hx, ryz, pinch, ring)
            }
            CellType::MammalianNeuron => {
                let isotropic_r = base_radius_um * 0.76 * volume_scale.cbrt();
                let elongation = smoothstep(0.79, 0.97, p);
                let raw_pinch = smoothstep(0.86, 0.96, p) * 0.78;
                let pinch = if self.furrow_inhibitor_active { raw_pinch * 0.14 } else { raw_pinch };
                let ring = smoothstep(0.83, 0.95, p);
                (isotropic_r * (1.0 + 0.38 * elongation), isotropic_r * (1.0 - 0.10 * elongation), pinch, ring)
            }
            CellType::CiliateParamecium => {
                let elongation = smoothstep(0.70, 0.96, p);
                let raw_pinch = smoothstep(0.85, 0.99, p) * 0.84;
                let pinch = if self.furrow_inhibitor_active { raw_pinch * 0.22 } else { raw_pinch };
                let ring = smoothstep(0.83, 0.96, p);
                (13.2 + 3.4 * elongation, 4.25 * (1.0 - 0.06 * elongation), pinch, ring)
            }
            CellType::ApicomplexanTachyzoite => {
                // Mother tachyzoite rounds/widens in Y-Z during internal twin daughter budding (PMC99006)
                let mat_swell = smoothstep(0.54, 0.88, p);
                let raw_cleft = smoothstep(0.89, 0.995, p) * 0.72;
                let pinch = if self.furrow_inhibitor_active { raw_cleft * 0.25 } else { raw_cleft };
                let ring = smoothstep(0.82, 0.96, p);
                (10.2 * (1.0 - 0.08 * mat_swell), 3.35 * (1.0 + 0.34 * mat_swell), pinch, ring)
            }
            CellType::Osteocyte => {
                let s = 1.0 + 0.28 * (volume_scale.cbrt() - 1.0);
                let elongation = smoothstep(0.79, 0.97, p);
                let raw_pinch = smoothstep(0.86, 0.995, p) * 0.82;
                let pinch = if self.furrow_inhibitor_active { raw_pinch * 0.14 } else { raw_pinch };
                let ring = smoothstep(0.83, 0.96, p);
                (6.4 * s * (1.0 + 0.42 * elongation), 4.2 * s * (1.0 - 0.10 * elongation), pinch, ring)
            }
            CellType::SkeletalMyocyte => {
                let elongation = smoothstep(0.79, 0.97, p);
                let raw_pinch = smoothstep(0.86, 0.995, p) * 0.72;
                let pinch = if self.furrow_inhibitor_active { raw_pinch * 0.15 } else { raw_pinch };
                let ring = smoothstep(0.83, 0.96, p);
                (13.5 + 2.0 * elongation, 5.6 * (1.0 - 0.08 * elongation), pinch, ring)
            }
            CellType::IntestinalEnterocyte => {
                let s = 1.0 + 0.32 * (volume_scale.cbrt() - 1.0);
                let elongation = smoothstep(0.79, 0.97, p);
                let raw_pinch = smoothstep(0.86, 0.995, p) * 0.78;
                let pinch = if self.furrow_inhibitor_active { raw_pinch * 0.14 } else { raw_pinch };
                let ring = smoothstep(0.83, 0.96, p);
                (5.4 * s * (1.0 + 0.42 * elongation), 5.2 * s * (1.0 - 0.08 * elongation), pinch, ring)
            }
            CellType::AlveolarPneumocyte => {
                let s = 1.0 + 0.28 * (volume_scale.cbrt() - 1.0);
                let elongation = smoothstep(0.79, 0.97, p);
                let raw_pinch = smoothstep(0.86, 0.995, p) * 0.80;
                let pinch = if self.furrow_inhibitor_active { raw_pinch * 0.14 } else { raw_pinch };
                let ring = smoothstep(0.83, 0.96, p);
                (8.4 * s * (1.0 + 0.38 * elongation), 6.2 * s * (1.0 - 0.10 * elongation), pinch, ring)
            }
            CellType::CnidarianCnidocyte => {
                let s = 1.0 + 0.28 * (volume_scale.cbrt() - 1.0);
                let elongation = smoothstep(0.79, 0.97, p);
                let raw_pinch = smoothstep(0.86, 0.995, p) * 0.78;
                let pinch = if self.furrow_inhibitor_active { raw_pinch * 0.14 } else { raw_pinch };
                let ring = smoothstep(0.83, 0.96, p);
                (5.8 * s * (1.0 + 0.38 * elongation), 5.8 * s * (1.0 - 0.08 * elongation), pinch, ring)
            }
            CellType::Erythrocyte => (6.4, 6.4, 0.0, 0.0),
            CellType::Platelet => (6.6, 2.8, 0.0, 0.0),
            CellType::Photoreceptor => (4.6, 10.2, 0.0, 0.0),
            CellType::Cardiomyocyte => (11.4, 5.4, 0.0, 0.0),
            CellType::Spermatozoon => (6.2, 4.4, 0.0, 0.0),
            CellType::InnerEarHairCell => (6.4, 8.8, 0.0, 0.0),
            CellType::Adipocyte => (10.6, 10.2, 0.0, 0.0),
            CellType::PlantGuardCell => (7.8, 9.8, 0.0, 0.0),
            CellType::HumanOocyte => (10.6, 10.6, 0.0, 0.0),
            CellType::ReptileOvum => (11.0, 11.0, 0.0, 0.0),
            CellType::Hepatocyte
            | CellType::PancreaticBeta
            | CellType::MarineDiatom
            | CellType::Dinoflagellate => {
                let (bx, by) = match cell_type {
                    CellType::Hepatocyte => (9.2, 8.6),
                    CellType::PancreaticBeta => (8.8, 8.6),
                    CellType::MarineDiatom => (9.4, 4.8),
                    _ => (8.4, 9.6),
                };
                let elongation = smoothstep(0.79, 0.97, p);
                let raw_pinch = smoothstep(0.86, 0.995, p) * 0.78;
                let pinch = if self.furrow_inhibitor_active { raw_pinch * 0.14 } else { raw_pinch };
                let ring = smoothstep(0.83, 0.96, p);
                (bx * (1.0 + 0.36 * elongation), by * (1.0 - 0.08 * elongation), pinch, ring)
            }
            CellType::Bacterium | CellType::Cyanobacterium | CellType::Archaeon | CellType::Euglena => {
                let (bx, by) = match cell_type {
                    CellType::Bacterium => (9.6, 4.4),
                    CellType::Cyanobacterium => (8.4, 5.8),
                    CellType::Archaeon => (7.6, 7.4),
                    _ => (11.2, 4.8),
                };
                let elongation = smoothstep(0.75, 0.97, p);
                let raw_pinch = smoothstep(0.85, 0.995, p) * 0.80;
                let pinch = if self.furrow_inhibitor_active { raw_pinch * 0.14 } else { raw_pinch };
                let ring = smoothstep(0.82, 0.96, p);
                (bx * (1.0 + 0.34 * elongation), by * (1.0 - 0.08 * elongation), pinch, ring)
            }
        };

        let preprophase_band = if cell_type == CellType::PlantParenchyma && !self.nocodazole_active {
            smoothstep(0.46, 0.57, p) * (1.0 - smoothstep(0.63, 0.67, p))
        } else {
            0.0
        };

        let raw_plate = if cell_type == CellType::PlantParenchyma && !self.nocodazole_active {
            smoothstep(0.86, 0.995, p)
        } else {
            0.0
        };
        let cell_plate_radius_frac = if self.furrow_inhibitor_active {
            raw_plate * 0.18
        } else {
            raw_plate
        };
        let phragmoplast_intensity =
            if cell_type == CellType::PlantParenchyma && !self.nocodazole_active {
                smoothstep(0.84, 0.89, p) * (1.0 - 0.35 * smoothstep(0.98, 1.0, p))
            } else {
                0.0
            };
        let vacuole_bipolar_split = if cell_type == CellType::PlantParenchyma {
            smoothstep(0.48, 0.64, p)
        } else {
            0.0
        };

        let abscission_complete = stage == CellCycleStage::FinalCytokinesis
            && !self.furrow_inhibitor_active
            && matches!(
                cell_type,
                CellType::AnimalSomatic
                    | CellType::ImmuneLeukocyte
                    | CellType::PlantParenchyma
                    | CellType::ProtistAmoebaProteus
                    | CellType::IntestinalEnterocyte
                    | CellType::AlveolarPneumocyte
                    | CellType::CiliateParamecium
                    | CellType::FungalBuddingYeast
                    | CellType::Hepatocyte
                    | CellType::PancreaticBeta
                    | CellType::Bacterium
                    | CellType::Cyanobacterium
                    | CellType::Archaeon
                    | CellType::MarineDiatom
                    | CellType::Dinoflagellate
                    | CellType::Euglena
            );
        let daughter_separation_um = if abscission_complete {
            if cell_type == CellType::FungalBuddingYeast {
                5.4
            } else {
                7.4
            }
        } else {
            0.0
        };
        let nuclear_envelope_integrity = if cell_type.is_anucleate() || cell_type.is_prokaryote() {
            0.0
        } else if matches!(
            cell_type,
            CellType::FungalBuddingYeast
                | CellType::CiliateParamecium
                | CellType::ApicomplexanTachyzoite
                | CellType::Euglena
                | CellType::Dinoflagellate
        ) {
            1.0
        } else if abscission_complete {
            1.0
        } else if cell_type == CellType::AnimalMeiosis {
            let nebd_drop = smoothstep(0.63, 0.69, p);
            let ne_reform = smoothstep(0.925, 0.96, p);
            (1.0 - nebd_drop + ne_reform).clamp(0.0, 1.0)
        } else {
            let nebd_drop = smoothstep(0.63, 0.69, p);
            let ne_reform = smoothstep(0.87, 0.93, p);
            (1.0 - nebd_drop + ne_reform).clamp(0.0, 1.0)
        };
        let twin_daughter_nuclei = if cell_type.is_anucleate() || cell_type.is_prokaryote() {
            false
        } else if cell_type == CellType::FungalBuddingYeast {
            p >= 0.885
        } else if cell_type == CellType::AnimalMeiosis {
            p >= 0.925
        } else {
            p >= 0.865
        };

        let condense_up = smoothstep(0.55, 0.66, p);
        let decondense = smoothstep(0.88, 0.97, p);
        let chromatin_condensation = if cell_type == CellType::FungalBuddingYeast {
            (0.15 + 0.55 * condense_up * (1.0 - 0.80 * decondense)).clamp(0.0, 1.0)
        } else if cell_type == CellType::AnimalMeiosis {
            let decondense_m2 = smoothstep(0.935, 0.985, p);
            (0.12 + 0.88 * condense_up * (1.0 - 0.78 * decondense_m2)).clamp(0.0, 1.0)
        } else {
            (0.10 + 0.90 * condense_up * (1.0 - 0.82 * decondense)).clamp(0.0, 1.0)
        };
        let dna_c_value = if cell_type.is_anucleate() {
            0.0
        } else if matches!(
            cell_type,
            CellType::ApicomplexanTachyzoite
                | CellType::Spermatozoon
                | CellType::Bacterium
                | CellType::Archaeon
                | CellType::Dinoflagellate
        ) {
            1.0 + 1.0 * smoothstep(0.22, 0.42, p)
        } else if cell_type == CellType::AnimalMeiosis {
            if p < 0.22 {
                2.0
            } else if p < 0.42 {
                2.0 + 2.0 * smoothstep(0.22, 0.42, p)
            } else if p < 0.83 {
                4.0
            } else if p < 0.90 {
                4.0 - 2.0 * smoothstep(0.83, 0.875, p)
            } else {
                2.0 - 1.0 * smoothstep(0.90, 0.935, p)
            }
        } else {
            2.0 + 2.0 * smoothstep(0.22, 0.42, p)
        };
        let replication_activity = if (0.22..0.42).contains(&p) {
            let s_mid = 1.0 - ((p - 0.32).abs() / 0.10).clamp(0.0, 1.0);
            0.35 + 0.65 * s_mid
        } else {
            0.0
        };

        // SPB duplicates in S phase in Yeast, just like Centrosomes in Animal cells
        let centrosome_duplicated =
            matches!(
                cell_type,
                CellType::AnimalSomatic
                    | CellType::AnimalMeiosis
                    | CellType::ImmuneLeukocyte
                    | CellType::FungalBuddingYeast
                    | CellType::MammalianNeuron
                    | CellType::ApicomplexanTachyzoite
                    | CellType::Osteocyte
                    | CellType::SkeletalMyocyte
                    | CellType::IntestinalEnterocyte
                    | CellType::AlveolarPneumocyte
                    | CellType::CnidarianCnidocyte
                    | CellType::Hepatocyte
                    | CellType::PancreaticBeta
                    | CellType::MarineDiatom
                    | CellType::Dinoflagellate
                    | CellType::Euglena
            ) && p >= 0.25;
        let pole_migration = smoothstep(0.54, 0.68, p);
        let anaphase_pole_push = smoothstep(0.80, 0.94, p) * 2.4;
        let centrosome_pole_x_um = if abscission_complete && daughter_separation_um > 0.5 {
            daughter_separation_um
        } else {
            4.4 + 3.6 * pole_migration + anaphase_pole_push
        };

        let metaphase_alignment = smoothstep(0.67, 0.74, p) * (1.0 - smoothstep(0.80, 0.83, p));
        let chromatid_poleward_offset_um = if p < 0.80 {
            0.0
        } else {
            smoothstep(0.80, 0.91, p) * (centrosome_pole_x_um * 0.72)
        };

        // In closed mitosis of S. cerevisiae, the crescent nucleolus persists throughout mitosis and segregates cleanly!
        let nucleolus_integrity = if cell_type.is_anucleate() || cell_type.is_prokaryote() {
            0.0
        } else if matches!(cell_type, CellType::FungalBuddingYeast | CellType::CiliateParamecium | CellType::ApicomplexanTachyzoite | CellType::Euglena) {
            1.0
        } else if cell_type == CellType::AnimalMeiosis {
            (1.0 - smoothstep(0.56, 0.62, p) + smoothstep(0.935, 0.985, p)).clamp(0.0, 1.0)
        } else {
            (1.0 - smoothstep(0.56, 0.62, p) + smoothstep(0.90, 0.97, p)).clamp(0.0, 1.0)
        };

        let golgi_fragmentation = if matches!(
            cell_type,
            CellType::AnimalSomatic
                | CellType::AnimalMeiosis
                | CellType::ImmuneLeukocyte
                | CellType::Osteocyte
                | CellType::SkeletalMyocyte
                | CellType::IntestinalEnterocyte
                | CellType::AlveolarPneumocyte
                | CellType::CnidarianCnidocyte
                | CellType::Hepatocyte
                | CellType::PancreaticBeta
                | CellType::MarineDiatom
                | CellType::Dinoflagellate
                | CellType::Euglena
        ) {
            let end_p = if cell_type == CellType::AnimalMeiosis {
                smoothstep(0.935, 0.985, p)
            } else {
                smoothstep(0.89, 0.96, p)
            };
            let haze = smoothstep(0.62, 0.69, p) * (1.0 - end_p);
            if self.nocodazole_active {
                haze.max(0.85)
            } else {
                haze
            }
        } else {
            0.0
        };

        let raw_spindle = if cell_type == CellType::AnimalMeiosis {
            smoothstep(0.57, 0.68, p) * (1.0 - smoothstep(0.93, 0.965, p))
        } else {
            smoothstep(0.57, 0.68, p) * (1.0 - smoothstep(0.89, 0.96, p))
        };
        let spindle_intensity = if self.nocodazole_active {
            raw_spindle * 0.08
        } else {
            raw_spindle
        };

        let meiosis_synapsis = if cell_type == CellType::AnimalMeiosis {
            smoothstep(0.55, 0.64, p) * (1.0 - smoothstep(0.78, 0.82, p))
        } else {
            0.0
        };
        let meiosis_crossover_rate = if cell_type == CellType::AnimalMeiosis {
            turgor_clamped
        } else {
            0.0
        };
        let meiosis_ii_progress = if cell_type == CellType::AnimalMeiosis {
            smoothstep(0.855, 0.965, p)
        } else {
            0.0
        };
        let meiosis_tetrad_split = if cell_type == CellType::AnimalMeiosis {
            let raw_split = smoothstep(0.895, 0.955, p);
            if self.furrow_inhibitor_active {
                raw_split * 0.12
            } else {
                raw_split
            }
        } else {
            0.0
        };

        let amoeba_division_sphere = if cell_type == CellType::ProtistAmoebaProteus {
            smoothstep(0.54, 0.63, p) * (1.0 - smoothstep(0.84, 0.92, p))
        } else {
            0.0
        };
        let amoeba_lobopod_extension = if cell_type == CellType::ProtistAmoebaProteus {
            (1.0 - 0.92 * amoeba_division_sphere).clamp(0.08, 1.0)
        } else {
            0.0
        };
        let amoeba_honeycomb_lamina = if cell_type == CellType::ProtistAmoebaProteus {
            (1.0 - smoothstep(0.62, 0.68, p) + 0.78 * smoothstep(0.88, 0.97, p)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let neuron_outgrowth = if cell_type == CellType::MammalianNeuron {
            let early = 0.28 * (1.0 - smoothstep(0.42, 0.56, p));
            let sprout = 0.58 * smoothstep(0.88, 0.995, p);
            early.max(sprout)
        } else {
            0.0
        };

        let paramecium_mac_elongation = if cell_type == CellType::CiliateParamecium {
            smoothstep(0.74, 0.86, p) * (1.0 - smoothstep(0.89, 0.94, p))
        } else {
            0.0
        };
        let paramecium_mic_spindle = if cell_type == CellType::CiliateParamecium && !self.nocodazole_active {
            smoothstep(0.60, 0.83, p) * (1.0 - smoothstep(0.88, 0.93, p))
        } else {
            0.0
        };

        let apicomplexan_bud_growth = if cell_type == CellType::ApicomplexanTachyzoite && !self.nocodazole_active {
            smoothstep(0.54, 0.94, p)
        } else {
            0.0
        };
        let apicomplexan_apicoplast_split = if cell_type == CellType::ApicomplexanTachyzoite {
            smoothstep(0.38, 0.82, p)
        } else {
            0.0
        };

        CycleMorphology {
            cell_type,
            stage,
            phi: p,
            volume_scale,
            half_axis_x_um,
            radius_yz_um,
            furrow_pinch,
            protoplast_turgor_scale,
            preprophase_band,
            cell_plate_radius_frac,
            phragmoplast_intensity,
            vacuole_bipolar_split,
            yeast_bud_growth,
            yeast_neck_x_um,
            yeast_septin_collar,
            yeast_closed_dumbbell,
            yeast_primary_septum,
            amoeba_lobopod_extension,
            amoeba_division_sphere,
            amoeba_honeycomb_lamina,
            amoeba_motility_time_s: 0.0,
            neuron_outgrowth,
            paramecium_mac_elongation,
            paramecium_mic_spindle,
            apicomplexan_bud_growth,
            apicomplexan_apicoplast_split,
            motility_active: false,
            environment_mode: false,
            abscission_complete,
            daughter_separation_um,
            motility_time_s: 0.0,
            meiosis_synapsis,
            meiosis_crossover_rate,
            meiosis_ii_progress,
            meiosis_tetrad_split,
            cnidocyte_trigger_bend: 0.0,
            cnidocyte_discharge: 0.0,
            immune_subtype: ImmuneCellSubtype::default(),
            nuclear_envelope_integrity,
            twin_daughter_nuclei,
            chromatin_condensation,
            dna_c_value,
            replication_activity,
            centrosome_pole_x_um,
            centrosome_duplicated,
            chromatid_poleward_offset_um,
            metaphase_alignment,
            nucleolus_integrity,
            golgi_fragmentation,
            spindle_intensity,
            contractile_ring_tension,
        }
    }
}

impl CycleMorphology {
    pub fn apply_immune_subtype(&mut self, subtype: ImmuneCellSubtype) {
        self.immune_subtype = subtype;
        if self.cell_type == CellType::ImmuneLeukocyte {
            let s = subtype.radius_scale();
            self.half_axis_x_um *= s;
            self.radius_yz_um *= s;
        }
    }
}
