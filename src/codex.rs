//! Interactive 3D Cell Codex: curated natural history, comparative biophysics,
//! microscopy presets, and live Study Cards across all 15 eukaryotic & blood lineages.

use crate::biology_kb::{study_card_for, ALL_LINEAGE_COMPARISONS};
use crate::organelles::{CutawayMode, MicroscopyMode};
use crate::palette::{CellType, ImmuneCellSubtype, OrganelleKind};
use crate::physics::IntracellularWorld;
use egui::{Color32, CornerRadius, Frame, RichText, Stroke};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodexGroup {
    ProtistsAndFungi,
    Plantae,
    CoreAnimalAndImmune,
    SpecializedTissues,
    ProkaryotesAndMarine,
}

impl CodexGroup {
    pub const ALL: [CodexGroup; 5] = [
        Self::CoreAnimalAndImmune,
        Self::SpecializedTissues,
        Self::ProkaryotesAndMarine,
        Self::Plantae,
        Self::ProtistsAndFungi,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ProtistsAndFungi => "Protists & Fungi",
            Self::Plantae => "Plantae",
            Self::CoreAnimalAndImmune => "Animal & Immune Lineages",
            Self::SpecializedTissues => "Human Organs, Blood & Sensory",
            Self::ProkaryotesAndMarine => "Prokaryotes & Marine Plankton",
        }
    }

    pub fn accent_rgb(self) -> [u8; 3] {
        match self {
            Self::ProtistsAndFungi => [245, 158, 11],
            Self::Plantae => [74, 222, 128],
            Self::CoreAnimalAndImmune => [56, 189, 248],
            Self::SpecializedTissues => [244, 114, 182],
            Self::ProkaryotesAndMarine => [167, 139, 250],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CellCodexEntry {
    pub cell_type: CellType,
    pub group: CodexGroup,
    pub scientific_name: &'static str,
    pub kingdom_clade: &'static str,
    pub tagline: &'static str,
    pub natural_history: &'static str,
    pub biophysics_highlight: &'static str,
    pub key_organelles: &'static [OrganelleKind],
    pub key_references: &'static str,
}

pub const ALL_CELL_CODEX_ENTRIES: [CellCodexEntry; 32] = [
    CellCodexEntry {
        cell_type: CellType::ApicomplexanTachyzoite,
        group: CodexGroup::ProtistsAndFungi,
        scientific_name: "Toxoplasma gondii (RH Tachyzoite)",
        kingdom_clade: "SAR > Alveolata > Apicomplexa",
        tagline: "Crescent intracellular parasite driven by an extrusible conoid and helical glideosome",
        natural_history: "Tachyzoites replicate rapidly inside nucleated warm-blooded host cells by endodyogeny — assembling two internal daughter buds inside the mother Inner Membrane Complex before egressing to glide toward neighboring tissue.",
        biophysics_highlight: "The TgMyoA class-XIV glideosome walks along transient TgACT1 filaments tethered beneath 22 helical subpellicular microtubules at ~5.2 um/s while housing a 4-membrane apicoplast derived from secondary red-algal endosymbiosis.",
        key_organelles: &[
            OrganelleKind::ApicalConoidPolarRings,
            OrganelleKind::RhoptriesMicronemesDenseGranules,
            OrganelleKind::InnerMembraneComplexGlideosome,
            OrganelleKind::ApicoplastFourMembranePlastid,
        ],
        key_references: "PMC125985, PMC3954763, PMC7228768",
    },
    CellCodexEntry {
        cell_type: CellType::CiliateParamecium,
        group: CodexGroup::ProtistsAndFungi,
        scientific_name: "Paramecium caudatum",
        kingdom_clade: "SAR > Alveolata > Ciliophora",
        tagline: "High-Reynolds freshwater ciliate with nuclear dimorphism and star contractile vacuoles",
        natural_history: "Paramecium swims through pond biofilms in helical paths propelled by ~4,000 coordinated metachronal cilia, sweeping bacteria into its ciliated oral groove while continuously pumping out osmotic water influx.",
        biophysics_highlight: "Separates soma and germline into an ~800n polyploid macronucleus and a 2n micronucleus; Ca2+ membrane depolarization reverses the ciliary power stroke on obstacle contact while 7 radial canals empty at the pore.",
        key_organelles: &[
            OrganelleKind::CiliaMetachronalKineties,
            OrganelleKind::ContractileVacuoleSpongiome,
            OrganelleKind::PellicleAlveoliTrichocysts,
            OrganelleKind::GermlineMicronucleus,
        ],
        key_references: "PMC3142661, BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::MammalianNeuron,
        group: CodexGroup::CoreAnimalAndImmune,
        scientific_name: "Mammalian Multipolar Neuron",
        kingdom_clade: "Opisthokonta > Metazoa > Chordata",
        tagline: "Excitable polarized circuit hub spanning dendrites, AIS Nav1.6 trigger zone, and myelinated axon",
        natural_history: "Anchored in post-mitotic G0 quiescence, projection neurons integrate thousands of excitatory and inhibitory synaptic inputs across dendritic spines before launching all-or-nothing spikes down saltatory myelin internodes.",
        biophysics_highlight: "The Pre-Axonal Exclusion Zone (PAEZ) filters bulk Nissl Rough ER out of the Axon Initial Segment, where Kinesin-1 (~1.0 um/s) and Dynein shuttle mitochondrial and synaptic vesicle cargo along uniform plus-end-out microtubules.",
        key_organelles: &[
            OrganelleKind::DendritesAndSpines,
            OrganelleKind::AxonInitialSegmentRanvier,
            OrganelleKind::MyelinInternodeSheath,
            OrganelleKind::SynapticBoutonsVesicles,
        ],
        key_references: "PMC1415296, PMC4322369",
    },
    CellCodexEntry {
        cell_type: CellType::ProtistAmoebaProteus,
        group: CodexGroup::ProtistsAndFungi,
        scientific_name: "Amoeba proteus",
        kingdom_clade: "Amoebozoa > Tubulinea",
        tagline: "Giant polymorphic lobopodial predator powered by sol-gel cytoplasmic streaming",
        natural_history: "Crawling across freshwater detritus via ever-shifting hyaline pseudopods, A. proteus engulfs ciliates and algae into digestive phagosomes while harboring birefringent purine/triuret crystals and a contractile vacuole.",
        biophysics_highlight: "Myosin-II squeezes the stiff cortical ectoplasm gel at the posterior uroid, pressurizing fluid endoplasm (~20–35 um/s fountain streaming) forward toward newly polymerizing F-actin pseudopod tips.",
        key_organelles: &[
            OrganelleKind::EctoplasmGelHyalineCap,
            OrganelleKind::ContractileVacuoleSpongiome,
            OrganelleKind::FoodVacuolePhagosome,
            OrganelleKind::TriuretCrystalInclusion,
        ],
        key_references: "PMC2275677, BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::FungalBuddingYeast,
        group: CodexGroup::ProtistsAndFungi,
        scientific_name: "Saccharomyces cerevisiae",
        kingdom_clade: "Opisthokonta > Fungi > Ascomycota",
        tagline: "Asymmetric budding eukaryote dividing by closed mitosis across a septin hourglass collar",
        natural_history: "Baker's yeast polarizes Cdc42 at a cortical landmark to bud a daughter cell, leaving a permanent chitin bud scar on the mother's beta-glucan wall after cytokinesis separates mother and daughter.",
        biophysics_highlight: "Unlike animal cells, yeast keeps its nuclear envelope intact throughout mitosis; spindle pole bodies (SPBs) embedded in the envelope drive intranuclear microtubules while Myo2p walks Bni1p/Bnr1p actin cables into the bud.",
        key_organelles: &[
            OrganelleKind::FungalCellWallBudScars,
            OrganelleKind::SeptinNeckPrimarySeptum,
            OrganelleKind::FungalVacuole,
            OrganelleKind::LipidDropletErgosterol,
        ],
        key_references: "PMC3374305, PMC3512134",
    },
    CellCodexEntry {
        cell_type: CellType::PlantParenchyma,
        group: CodexGroup::Plantae,
        scientific_name: "Leaf Mesophyll Parenchyma",
        kingdom_clade: "Archaeplastida > Viridiplantae > Embryophyta",
        tagline: "Turgor-pressurized solar bioreactor anchored inside a rigid cellulose box and central vacuole",
        natural_history: "Living mesophyll cells press a dense periphery of chlorophyll-packed chloroplasts and cytoplasm against their primary cellulose wall via osmotic tonoplast turgor, exchanging metabolites with neighbors through plasmodesmata.",
        biophysics_highlight: "Normal ~0.65 MPa vacuolar turgor keeps the plasma membrane flush against the cell wall; hyperosmotic drop (< 0.2 MPa) induces visible plasmolysis while leaving Hechtian membrane tethers anchored at wall pores.",
        key_organelles: &[
            OrganelleKind::CellWallPlasmodesmata,
            OrganelleKind::CentralVacuole,
            OrganelleKind::Chloroplast,
            OrganelleKind::PhragmoplastCellPlate,
        ],
        key_references: "BNID 105906, PMC2275677",
    },
    CellCodexEntry {
        cell_type: CellType::AnimalSomatic,
        group: CodexGroup::CoreAnimalAndImmune,
        scientific_name: "Mammalian Somatic Epithelial / Hepatocyte",
        kingdom_clade: "Opisthokonta > Metazoa > Mammalia",
        tagline: "Canonical diploid tissue cell with open mitosis, Mad2/BUBR1 spindle checkpoint & 3D endomembrane network",
        natural_history: "Modeled quantitatively after hepatocyte stereology (Alberts Table 12-1), this baseline somatic cell balances oxidative ATP synthesis across hundreds of cristae mitochondria with secretory Rough ER/Golgi flux and actin-myosin division.",
        biophysics_highlight: "During open mitosis, nuclear envelope breakdown exposes paired kinetochores; even one unattached kinetochore arrests cells in Metaphase via the Spindle Assembly Checkpoint (demonstrable live with Nocodazole).",
        key_organelles: &[
            OrganelleKind::NucleusEnvelope,
            OrganelleKind::GolgiApparatus,
            OrganelleKind::Mitochondrion,
            OrganelleKind::CentrosomeMicrotubules,
        ],
        key_references: "Alberts Table 12-1, BNID 105297",
    },
    CellCodexEntry {
        cell_type: CellType::AnimalMeiosis,
        group: CodexGroup::CoreAnimalAndImmune,
        scientific_name: "Mammalian Meiotic Gametocyte",
        kingdom_clade: "Opisthokonta > Metazoa > Germline",
        tagline: "Two-division reductional circuit forging genetic recombination before producing a 4-cell 1n tetrad",
        natural_history: "To halve chromosome ploidy for sexual reproduction without losing diversity, homologous chromosomes pair along synaptonemal complexes to exchange arms at chiasmata before segregating across Meiosis I and II.",
        biophysics_highlight: "Raising Recombination/Crossover Drive increases chiasma exchange between homologs; Shugoshin (SGO1) protects centromeric Rec8 cohesin through Anaphase I before equational Anaphase II yields four 1n haploid nuclei.",
        key_organelles: &[
            OrganelleKind::ChromatinChromosomes,
            OrganelleKind::CentrosomeMicrotubules,
            OrganelleKind::NucleusEnvelope,
            OrganelleKind::Mitochondrion,
        ],
        key_references: "BNID 105906, Alberts Ch. 20",
    },
    CellCodexEntry {
        cell_type: CellType::ImmuneLeukocyte,
        group: CodexGroup::CoreAnimalAndImmune,
        scientific_name: "Hematopoietic Immune Lineage (15 Subtypes)",
        kingdom_clade: "Opisthokonta > Metazoa > Hematopoietic System",
        tagline: "Multipotent stem-to-effector tree spanning Neutrophils, Macrophages, Dendritic, NK, T & Plasma cells",
        natural_history: "All blood and immune effectors descend from bone-marrow LT-HSC progenitors along bifurcating Myeloid (GMP/Monocyte) and Lymphoid (T/NK vs. B) transcriptional switches, specializing morphology dramatically upon commitment.",
        biophysics_highlight: "From ~18 um/s Neutrophil diapedesis and NETosis to Dendritic veil antigen capture, CTL LFA-1 immunological synapses, and Plasma Cell ER whorls secreting >2,000 IgG/s, open the Immune Tree to watch live lineage morphogenesis.",
        key_organelles: &[
            OrganelleKind::FoodVacuolePhagosome,
            OrganelleKind::RoughEr,
            OrganelleKind::GolgiApparatus,
            OrganelleKind::Lysosome,
        ],
        key_references: "BNID 105906, PMC2275677",
    },
    CellCodexEntry {
        cell_type: CellType::Osteocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Mammalian Bone Osteocyte",
        kingdom_clade: "Opisthokonta > Metazoa > Skeletal Connective Tissue",
        tagline: "Long-lived mechanosensor entombed inside mineralized hydroxyapatite radiating 50+ canalicular processes",
        natural_history: "Differentiating from matrix-depositing osteoblasts, mature osteocytes reside inside microscopic lacunae and form a dense osteon-wide syncytial web through sub-micron bone canaliculi.",
        biophysics_highlight: "Pericellular fluid shear (8–30 dyn/cm^2) during walking or impact deflects Piezo1/integrin tethers along dendritic processes, sparking Ca2+ waves that propagate through Connexin-43 gap plaques to downregulate Sclerostin (SOST).",
        key_organelles: &[
            OrganelleKind::ActomyosinCortex,
            OrganelleKind::SmoothEr,
            OrganelleKind::NucleusEnvelope,
            OrganelleKind::Mitochondrion,
        ],
        key_references: "PMC3462519, PMC5748966",
    },
    CellCodexEntry {
        cell_type: CellType::SkeletalMyocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Mammalian Skeletal Muscle Fiber",
        kingdom_clade: "Opisthokonta > Metazoa > Striated Muscle",
        tagline: "Multinucleate contractile syncytium packed with sarcomeres, Z-discs, and SR-T-tubule triads",
        natural_history: "Formed by fusion of hundreds of myoblasts, each elongated myofiber pushes dozens of subsarcolemmal myonuclei to the plasma membrane edge so paracrystalline myofibrils can fill the entire cell interior.",
        biophysics_highlight: "Sarcolemmal T-tubule depolarization unlocks DHPR-coupled RyR1 Ca2+ release from Sarcoplasmic Reticulum terminal cisternae, triggering ATP-driven Myosin-II power strokes that shorten ~2.2 um sarcomeres by ~18%.",
        key_organelles: &[
            OrganelleKind::ActomyosinCortex,
            OrganelleKind::SmoothEr,
            OrganelleKind::Mitochondrion,
            OrganelleKind::NucleusEnvelope,
        ],
        key_references: "BNID 105906, PMC4285586",
    },
    CellCodexEntry {
        cell_type: CellType::IntestinalEnterocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Small-Intestine Absorptive Enterocyte",
        kingdom_clade: "Opisthokonta > Metazoa > Mucosal Epithelium",
        tagline: "Apical-basal polarized nutrient absorptive column crowned by an F-actin microvilli brush border",
        natural_history: "Migrating upward from Lgr5+ intestinal crypts to villus tips over 3–5 days, enterocytes seal the gut lumen with circumferential ZO-1 tight junctions while transporting sugars, peptides, and chylomicrons basolaterally.",
        biophysics_highlight: "Over 1,000–3,000 apical villin/fimbrin microvilli expand absorptive membrane area >20-fold; absorbed fatty acids are re-esterified in apical Smooth ER into chylomicron lipid droplets exported across the basolateral pole.",
        key_organelles: &[
            OrganelleKind::ActomyosinCortex,
            OrganelleKind::SmoothEr,
            OrganelleKind::LipidDropletErgosterol,
            OrganelleKind::Mitochondrion,
        ],
        key_references: "PMC3947548, BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::AlveolarPneumocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Pulmonary Alveolar Epithelium (AT1 / AT2)",
        kingdom_clade: "Opisthokonta > Metazoa > Respiratory Epithelium",
        tagline: "Sub-micron O2/CO2 gas-exchange barrier stabilized by DPPC surfactant lamellar bodies",
        natural_history: "Cuboidal Type II pneumocytes manufacture and secrete dipalmitoylphosphatidylcholine (DPPC) surfactant across the alveolar air interface alongside ultra-thin Type I squamous plates hugging pulmonary capillary erythrocytes.",
        biophysics_highlight: "Unraveling lamellar bodies into tubular myelin lowers alveolar surface tension from ~70 to ~5 mN/m (preventing atelectasis collapse), while a ~0.3–0.6 um blood-air barrier equilibrates hemoglobin O2 loading in < 0.25 s.",
        key_organelles: &[
            OrganelleKind::LipidDropletErgosterol,
            OrganelleKind::MotorCargoVesicle,
            OrganelleKind::PlasmaMembrane,
            OrganelleKind::Mitochondrion,
        ],
        key_references: "PMC3768104, PMC4916434",
    },
    CellCodexEntry {
        cell_type: CellType::CnidarianCnidocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Hydra / Cnidarian Stinging Cnidocyte",
        kingdom_clade: "Opisthokonta > Metazoa > Cnidaria",
        tagline: "Biological harpoon cannon pressurizing a minicollagen nematocyst to 150 bar for <700 ns discharge",
        natural_history: "Built inside a giant Golgi vesicle during cnidoblast maturation, each single-use nematocyst awaits paired mechanical (cnidocil stereovilli deflection) and chemosensory (prey mucin) cues on cnidarian tentacles.",
        biophysics_highlight: "Disulfide-crosslinked minicollagen walls contain 150 bar poly-gamma-glutamate osmotic pressure; triggering pops the hinged operculum, everting basal stylets and a barbed venom tubule at >5,000,000 g acceleration.",
        key_organelles: &[
            OrganelleKind::PlasmaMembrane,
            OrganelleKind::ActomyosinCortex,
            OrganelleKind::GolgiApparatus,
            OrganelleKind::MotorCargoVesicle,
        ],
        key_references: "PMC2664609, PMC3142661",
    },
    CellCodexEntry {
        cell_type: CellType::Erythrocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Mature Mammalian Erythrocyte (Red Blood Cell)",
        kingdom_clade: "Opisthokonta > Metazoa > Hematopoietic",
        tagline: "Anucleate biconcave hemoglobin carrier engineered for reversible microcapillary folding",
        natural_history: "Derived from orthochromatic erythroblasts after nuclear extrusion and mitophagy, mature erythrocytes circulate ~120 days (~250 miles) squeezing through narrow splenic slits and ~3 um tissue capillaries.",
        biophysics_highlight: "Missing both nucleus and mitochondria maximizes internal volume (~90 fL) for ~270M hemoglobin tetramers while preventing self-consumption of carried O2; a hexagonal spectrin-ankyrin lattice maintains passive discoid resilience.",
        key_organelles: &[
            OrganelleKind::PlasmaMembrane,
            OrganelleKind::ActomyosinCortex,
            OrganelleKind::MotorCargoVesicle,
        ],
        key_references: "PMC4884463, BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::Photoreceptor,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Retinal Rod / Cone Photoreceptor",
        kingdom_clade: "Metazoa > Retina > Outer Nuclear Layer",
        tagline: "Stacked rhodopsin discs converting single photons into graded glutamate modulation",
        natural_history: "Packed at >100 million per human retina, rod outer segments constantly shed aged tip discs phagocytosed daily by overlying RPE cells.",
        biophysics_highlight: "A 9+0 connecting cilium transports ~1,000 opsins/min into outer discs fueled by hyper-dense ellipsoid mitochondria.",
        key_organelles: &[OrganelleKind::LipidDropletErgosterol, OrganelleKind::Mitochondrion, OrganelleKind::SynapticBoutonsVesicles],
        key_references: "BNID 105906, PMC3462519",
    },
    CellCodexEntry {
        cell_type: CellType::Cardiomyocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Cardiac Myocyte (Myocardium)",
        kingdom_clade: "Metazoa > Heart > Ventricular Syncytium",
        tagline: "Branched binucleate heart cell synchronized end-to-end by Cx43 intercalated discs",
        natural_history: "Cardiac myocytes beat autonomously over 3 billion times in a human lifetime, occupying ~30-35% of cytoplasmic volume with OXPHOS mitochondria.",
        biophysics_highlight: "L-type Ca2+ influx across T-tubules unlocks RyR2 calcium sparks while desmosomes and Cx43 gap junctions unify myocardial systole.",
        key_organelles: &[OrganelleKind::ActomyosinCortex, OrganelleKind::Mitochondrion, OrganelleKind::SmoothEr],
        key_references: "BNID 105906, PMC4285586",
    },
    CellCodexEntry {
        cell_type: CellType::Spermatozoon,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Mammalian Spermatozoon",
        kingdom_clade: "Metazoa > Haploid Germline",
        tagline: "Aerodynamic haploid swimmer bearing acrosome enzyme dome, helical midpiece & 9+2 tail",
        natural_history: "After meiosis and spermiogenesis replace histones with protamines, mature spermatozoa traverse reproductive fluids via hyperactivated CatSper flagellar waves.",
        biophysics_highlight: "Outer-dense-fiber 9+2 dynein sliding propelled by 10 helical mitochondrial turns achieves ~65 um/s bursts culminating in ZP3-triggered acrosome exocytosis.",
        key_organelles: &[OrganelleKind::CiliaMetachronalKineties, OrganelleKind::Mitochondrion, OrganelleKind::NucleusEnvelope],
        key_references: "BNID 105906, PMC2275677",
    },
    CellCodexEntry {
        cell_type: CellType::Hepatocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Hepatic Parenchymal Hepatocyte",
        kingdom_clade: "Metazoa > Liver Lobule",
        tagline: "Binucleate polyploid detox hub rich in CYP450 Smooth ER, peroxisomes & bile canaliculi",
        natural_history: "Making up ~80% of liver mass, polarized hepatocytes filter portal venous blood across sinusoids while secreting bile salts into canalicular clefts.",
        biophysics_highlight: "Often binucleate (4n/8n), hepatocytes devote abundant catalase peroxisomes, Smooth ER whorls, and glycogen rosettes to systemic metabolic homeostasis.",
        key_organelles: &[OrganelleKind::SmoothEr, OrganelleKind::Peroxisome, OrganelleKind::Mitochondrion],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::PancreaticBeta,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Pancreatic Islet Beta Cell",
        kingdom_clade: "Metazoa > Pancreas > Islet of Langerhans",
        tagline: "Glucose sensor storing crystalline zinc-insulin granules for biphasic endocrine exocytosis",
        natural_history: "Clustered inside richly vascularized Islets of Langerhans, beta cells continuously meter arterial blood glucose via GLUT2 & glucokinase.",
        biophysics_highlight: "Rising ATP/ADP closes K_ATP channels to depolarize Cav1 channels, triggering ~10,000 dense zinc-insulin hexamer granules toward islet capillaries.",
        key_organelles: &[OrganelleKind::MotorCargoVesicle, OrganelleKind::RoughEr, OrganelleKind::GolgiApparatus],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::InnerEarHairCell,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Cochlear Inner Ear Hair Cell",
        kingdom_clade: "Metazoa > Inner Ear > Organ of Corti",
        tagline: "Angstrom-sensitive acoustic transducer crowned with staircase stereocilia & tip links",
        natural_history: "Non-regenerative auditory hair cells translate sub-nanometer sound vibrations of the basilar membrane into high-frequency graded neural spikes.",
        biophysics_highlight: "Cadherin-23/PCDH15 tip links bridge ascending F-actin stereocilia rows, opening TMC1/2 mechano-channels within microseconds of shear.",
        key_organelles: &[OrganelleKind::ActomyosinCortex, OrganelleKind::SynapticBoutonsVesicles, OrganelleKind::Mitochondrion],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::Adipocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "White & Brown Adipocyte",
        kingdom_clade: "Metazoa > Connective Adipose Tissue",
        tagline: "Switchable energy vault toggling unilocular fat storage vs UCP1 brown thermogenesis",
        natural_history: "Adipose tissue spans white energy-storing depots that flatten the nucleus to the rim and UCP1-packed brown depots that generate heat in infants and hibernators.",
        biophysics_highlight: "Perilipin-coated triglyceride droplets dynamically remodel into multilocular lipid micro-spheres surrounded by UCP1-uncoupled thermogenic mitochondria.",
        key_organelles: &[OrganelleKind::LipidDropletErgosterol, OrganelleKind::Mitochondrion, OrganelleKind::PlasmaMembrane],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::Platelet,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Mammalian Thrombocyte (Platelet)",
        kingdom_clade: "Metazoa > Circulation (Megakaryocyte-Derived)",
        tagline: "Anucleate discoid hemostatic fragment erupting clotting filopodia on vascular breach",
        natural_history: "Shed in thousands from bone-marrow megakaryocyte proplatelets, ~3 um thrombocytes patrol blood vessels ready to plug endothelial tears in seconds.",
        biophysics_highlight: "Supported by a circumferential marginal tubulin ring, collagen/ADP activation flips integrins, fires alpha/dense granules, and shoots out actin filopodia.",
        key_organelles: &[OrganelleKind::ActomyosinCortex, OrganelleKind::MotorCargoVesicle, OrganelleKind::CentrosomeMicrotubules],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::Bacterium,
        group: CodexGroup::ProkaryotesAndMarine,
        scientific_name: "Escherichia coli / Bacillus Rod",
        kingdom_clade: "Bacteria > Proteobacteria / Firmicutes",
        tagline: "Prokaryote lacking a nucleus or ER: circular nucleoid, 70S ribosomes & rotary motor",
        natural_history: "Found across soil and gut microbiomes, rod bacteria replicate every ~20 minutes by symmetric FtsZ binary fission while swimming up nutrient gradients.",
        biophysics_highlight: "Proton-motive MotAB stators spin extracellular flagella at >200 Hz (~25 um/s), alternating smooth CCW runs with CW chemotactic tumbles.",
        key_organelles: &[OrganelleKind::ChromatinChromosomes, OrganelleKind::RibosomePolysome, OrganelleKind::CellWallPlasmodesmata],
        key_references: "BNID 105906, BNID 105297",
    },
    CellCodexEntry {
        cell_type: CellType::Cyanobacterium,
        group: CodexGroup::ProkaryotesAndMarine,
        scientific_name: "Nostoc / Synechococcus",
        kingdom_clade: "Bacteria > Cyanobacteria",
        tagline: "Oxygenic prokaryote carrying concentric thylakoids, RuBisCO carboxysomes & gas vesicles",
        natural_history: "Ancestors of plant chloroplasts (~2.4 Ga Great Oxidation Event), filamentous cyanobacteria still link vegetative cells to N2-fixing heterocysts.",
        biophysics_highlight: "Icosahedral carboxysomes concentrate CO2 around RuBisCO up to 1,000x while protein gas vesicles regulate depth in stratified water columns.",
        key_organelles: &[OrganelleKind::Chloroplast, OrganelleKind::CellWallPlasmodesmata, OrganelleKind::RibosomePolysome],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::Archaeon,
        group: CodexGroup::ProkaryotesAndMarine,
        scientific_name: "Halobacterium / Sulfolobus Extremophile",
        kingdom_clade: "Archaea > Euryarchaeota / TACK",
        tagline: "Extremophile armored in hexagonal S-layer glycoproteins, ether lipids & archaellum",
        natural_history: "Thriving in >85 C volcanic vents and saturated salt pans, archaea pair eukaryotic-like transcription/histones with ether-linked monolayer membranes.",
        biophysics_highlight: "Bacteriorhodopsin pumps protons under sunlight while an ATP-hydrolyzing archaellum rotor drives thermotactic swimming.",
        key_organelles: &[OrganelleKind::CellWallPlasmodesmata, OrganelleKind::ChromatinChromosomes, OrganelleKind::CiliaMetachronalKineties],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::PlantGuardCell,
        group: CodexGroup::Plantae,
        scientific_name: "Epidermal Stomatal Guard Cell Pair",
        kingdom_clade: "Viridiplantae > Leaf Epidermis",
        tagline: "Turgor-driven paired valve regulating leaf CO2 uptake vs transpirational water loss",
        natural_history: "Flanking microscopic stomatal pores across terrestrial leaves, paired guard cells open in sunlight for photosynthesis and seal under drought ABA signaling.",
        biophysics_highlight: "Radial cellulose microfibril hoops prevent lateral expansion, converting K+-malate osmotic water influx into outward bowing that opens the pore.",
        key_organelles: &[OrganelleKind::CentralVacuole, OrganelleKind::Chloroplast, OrganelleKind::CellWallPlasmodesmata],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::MarineDiatom,
        group: CodexGroup::ProkaryotesAndMarine,
        scientific_name: "Centric / Pennate Marine Diatom",
        kingdom_clade: "SAR > Stramenopiles > Bacillariophyta",
        tagline: "Nanopatterned opaline biosilica pillbox frustule powering ~20% of Earth's O2 fixation",
        natural_history: "Drifting across sunlit coastal upwellings, diatoms precipitate silicic acid into ornate two-part glass houses (epitheca over hypotheca) inside silica deposition vesicles.",
        biophysics_highlight: "Golden fucoxanthin chloroplasts capture blue-green ocean wavelengths while periodic frustule pores filter viruses and diffract light.",
        key_organelles: &[OrganelleKind::CellWallPlasmodesmata, OrganelleKind::Chloroplast, OrganelleKind::NucleusEnvelope],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::Dinoflagellate,
        group: CodexGroup::ProkaryotesAndMarine,
        scientific_name: "Pyrocystis / Noctiluca Dinoflagellate",
        kingdom_clade: "SAR > Alveolata > Dinoflagellata",
        tagline: "Armored marine swimmer lighting waves via shear-gated blue luciferin scintillons",
        natural_history: "Combining cellulose thecal armor, permanently condensed liquid-crystalline dinokaryon chromosomes, and bioluminescent flash bodies, dinoflagellates rule surface blooms.",
        biophysics_highlight: "Ocean shear gates voltage-activated H+ channels to acidify scintillon vesicles (~pH 6), triggering ~475 nm luciferase bursts in milliseconds.",
        key_organelles: &[OrganelleKind::MotorCargoVesicle, OrganelleKind::CellWallPlasmodesmata, OrganelleKind::Chloroplast],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::Euglena,
        group: CodexGroup::ProkaryotesAndMarine,
        scientific_name: "Euglena gracilis",
        kingdom_clade: "Excavata > Discoba > Euglenozoa",
        tagline: "Freshwater mixotroph steering via crimson eyespot stigma & helical pellicle metaboly",
        natural_history: "Bridging algal photosynthesis and heterotrophic phagocytosis, Euglena swims helically toward optimal pond irradiance using a photosensitive crystal shaded by carotenoid globules.",
        biophysics_highlight: "Helical proteinaceous pellicle strips slide smoothly past each other along subpellicular microtubules to squeeze through detritus.",
        key_organelles: &[OrganelleKind::Chloroplast, OrganelleKind::CiliaMetachronalKineties, OrganelleKind::PlasmaMembrane],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::HumanOocyte,
        group: CodexGroup::SpecializedTissues,
        scientific_name: "Homo sapiens Ovum (Secondary Oocyte, MII)",
        kingdom_clade: "Metazoa > Mammalia > Germline",
        tagline: "Largest human cell (~120 um): ZP1-ZP3 zona pellucida, polar body & Ca2+ cortical block",
        natural_history: "Ovulated in Metaphase II arrest and cradled by cumulus corona radiata cells, the human oocyte supplies almost all mitochondrial DNA and maternal RNA required for rotational holoblastic embryogenesis.",
        biophysics_highlight: "Sperm fusion triggers oscillatory PLCzeta IP3 Ca2+ waves that exocytose cortical granules, enzymatically hardening the zona pellucida to block polyspermy.",
        key_organelles: &[OrganelleKind::ActomyosinCortex, OrganelleKind::Mitochondrion, OrganelleKind::NucleusEnvelope],
        key_references: "BNID 105906",
    },
    CellCodexEntry {
        cell_type: CellType::ReptileOvum,
        group: CodexGroup::CoreAnimalAndImmune,
        scientific_name: "Squamata / Amniota Macrolecithal Ovum",
        kingdom_clade: "Metazoa > Reptilia > Amniote Ovum",
        tagline: "Macrolecithal amniote egg dominated by lipovitellin yolk & apical cytoplasmic blastodisc",
        natural_history: "Unlike microlecithal mammalian oocytes, reptilian and avian ova load massive nutrient yolk into a single giant cell suspended by twisted albumen chalazae inside a leathery shell.",
        biophysics_highlight: "Dense lipovitellin yolk blocks full cytokinesis, restricting embryonic division to discoidal meroblastic cleavage across the small apical blastodisc above the pale latebra.",
        key_organelles: &[OrganelleKind::LipidDropletErgosterol, OrganelleKind::NucleusEnvelope, OrganelleKind::Mitochondrion],
        key_references: "BNID 105906",
    },
];

pub fn entry_for(ct: CellType) -> &'static CellCodexEntry {
    ALL_CELL_CODEX_ENTRIES
        .iter()
        .find(|e| e.cell_type == ct)
        .unwrap_or(&ALL_CELL_CODEX_ENTRIES[0])
}

pub fn step_cell_type(current: CellType, delta: isize) -> CellType {
    let n = CellType::ALL.len() as isize;
    let pos = CellType::ALL
        .iter()
        .position(|c| *c == current)
        .unwrap_or(0) as isize;
    let next = (pos + delta).rem_euclid(n) as usize;
    CellType::ALL[next]
}

pub fn entries_in_group(group: CodexGroup) -> Vec<&'static CellCodexEntry> {
    ALL_CELL_CODEX_ENTRIES
        .iter()
        .filter(|e| e.group == group)
        .collect()
}

pub struct CellCodexUi {
    pub open: bool,
    pub turntable_spin: bool,
    pub prev_left_panel: bool,
    pub prev_right_panel: bool,
}

impl Default for CellCodexUi {
    fn default() -> Self {
        Self {
            open: false,
            turntable_spin: true,
            prev_left_panel: !cfg!(target_os = "android"),
            prev_right_panel: true,
        }
    }
}

pub enum CodexAction {
    None,
    SelectCell(CellType),
    SelectImmuneSubtype(ImmuneCellSubtype),
    SetMicroscopy(MicroscopyMode),
    SetCutaway(CutawayMode),
    TriggerCnidocyte,
    ResetCnidocyte,
    OpenInWorkbench,
    Close,
}

const COL_BG: Color32 = Color32::from_rgb(12, 18, 30);
const COL_ACCENT: Color32 = Color32::from_rgb(56, 189, 248);
const COL_GOLD: Color32 = Color32::from_rgb(245, 200, 90);
const COL_TEXT: Color32 = Color32::from_rgb(232, 240, 250);
const COL_MUTED: Color32 = Color32::from_rgb(166, 186, 208);

fn codex_frame() -> Frame {
    Frame::NONE
        .fill(COL_BG)
        .stroke(Stroke::new(1.5_f32, Color32::from_rgb(66, 108, 158)))
        .inner_margin(12)
}

pub fn draw_codex_overlay(
    ctx: &egui::Context,
    world: &IntracellularWorld,
    codex: &mut CellCodexUi,
) -> CodexAction {
    let mut action = CodexAction::None;
    let current = world.params.cell_type;
    let entry = entry_for(current);
    let comp_row = ALL_LINEAGE_COMPARISONS.iter().find(|r| r.cell_type == current);
    let screen_w = ctx.screen_rect().width();
    let narrow = screen_w < 920.0;
    let right_w = if narrow {
        (screen_w * 0.44).clamp(250.0, 330.0)
    } else {
        370.0
    };

    if !narrow {
        egui::SidePanel::left("cell_codex_list")
            .resizable(false)
            .exact_width(230.0)
            .frame(codex_frame())
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("CELL CODEX (32)")
                        .size(16.0)
                        .strong()
                        .color(COL_ACCENT),
                );
                ui.small(RichText::new("3D Turntable Specimen Atlas").color(COL_MUTED));
                ui.add_space(6.0);
                egui::ScrollArea::vertical()
                    .id_salt("codex_left_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for group in CodexGroup::ALL {
                            let [gr, gg, gb] = group.accent_rgb();
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(group.label().to_uppercase())
                                    .size(11.0)
                                    .strong()
                                    .color(Color32::from_rgb(gr, gg, gb)),
                            );
                            for item in entries_in_group(group) {
                                let selected = item.cell_type == current;
                                if ui
                                    .selectable_label(selected, item.cell_type.short_label())
                                    .on_hover_text(item.scientific_name)
                                    .clicked()
                                {
                                    action = CodexAction::SelectCell(item.cell_type);
                                }
                            }
                        }
                    });
            });
    }

    egui::SidePanel::right("cell_codex_sheet")
        .resizable(false)
        .exact_width(right_w)
        .frame(codex_frame())
        .show(ctx, |ui| {
            if narrow {
                ui.label(
                    RichText::new("CELL CODEX (30)")
                        .size(15.0)
                        .strong()
                        .color(COL_ACCENT),
                );
                let mut picked = current;
                egui::ComboBox::from_id_salt("codex_mobile_picker")
                    .width(ui.available_width() - 4.0)
                    .selected_text(format!(
                        "{} — {}",
                        entry.cell_type.short_label(),
                        entry.group.label()
                    ))
                    .show_ui(ui, |ui| {
                        for item in &ALL_CELL_CODEX_ENTRIES {
                            ui.selectable_value(
                                &mut picked,
                                item.cell_type,
                                format!("{} ({})", item.cell_type.short_label(), item.group.label()),
                            );
                        }
                    });
                if picked != current {
                    action = CodexAction::SelectCell(picked);
                }
                ui.add_space(4.0);
            }

            egui::TopBottomPanel::bottom("cell_codex_actions")
                .frame(Frame::NONE.inner_margin(egui::Margin::symmetric(0, 6)))
                .show_inside(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button("◀ Prev").clicked() {
                            action = CodexAction::SelectCell(step_cell_type(current, -1));
                        }
                        if ui.button("Next ▶").clicked() {
                            action = CodexAction::SelectCell(step_cell_type(current, 1));
                        }
                        ui.toggle_value(&mut codex.turntable_spin, "Turntable");
                    });
                    ui.add_space(4.0);
                    let open_btn = egui::Button::new(
                        RichText::new("Open in Lab Workbench")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(20, 108, 158))
                    .min_size(egui::vec2(ui.available_width(), 34.0));
                    if ui.add(open_btn).clicked() {
                        action = CodexAction::OpenInWorkbench;
                    }
                    ui.add_space(4.0);
                    if ui
                        .add(
                            egui::Button::new("Close Codex")
                                .min_size(egui::vec2(ui.available_width(), 28.0)),
                        )
                        .clicked()
                    {
                        action = CodexAction::Close;
                    }
                });

            egui::ScrollArea::vertical()
                .id_salt("codex_fact_sheet_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let [gr, gg, gb] = entry.group.accent_rgb();
                    ui.label(
                        RichText::new(entry.cell_type.label())
                            .size(17.0)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.label(RichText::new(entry.scientific_name).italics().color(COL_GOLD));
                    ui.small(
                        RichText::new(entry.kingdom_clade).color(Color32::from_rgb(gr, gg, gb)),
                    );
                    ui.add_space(4.0);
                    ui.add(
                        egui::Label::new(RichText::new(entry.tagline).strong().color(COL_ACCENT))
                            .wrap(),
                    );
                    ui.add_space(6.0);

                    ui.horizontal_wrapped(|ui| {
                        for mode in MicroscopyMode::ALL {
                            if ui
                                .selectable_label(
                                    world.visibility.microscopy_mode == mode,
                                    mode.label(),
                                )
                                .clicked()
                            {
                                action = CodexAction::SetMicroscopy(mode);
                            }
                        }
                        ui.separator();
                        for (cut, lbl) in [
                            (CutawayMode::EquatorialWedge, "Wedge"),
                            (CutawayMode::IntactCell, "Intact"),
                            (CutawayMode::CoronalHalf, "Coronal"),
                        ] {
                            if ui
                                .selectable_label(world.visibility.cutaway_mode == cut, lbl)
                                .clicked()
                            {
                                action = CodexAction::SetCutaway(cut);
                            }
                        }
                    });

                    if current == CellType::CnidarianCnidocyte {
                        ui.add_space(4.0);
                        let fired = world.cnidocyte_triggered
                            || world.morphology.cnidocyte_discharge > 0.25;
                        let lbl = if fired {
                            "Re-arm Nematocyst Capsule (150 bar)"
                        } else {
                            "Fire 150-Bar Harpoon Trigger"
                        };
                        if ui.button(RichText::new(lbl).strong()).clicked() {
                            action = if fired {
                                CodexAction::ResetCnidocyte
                            } else {
                                CodexAction::TriggerCnidocyte
                            };
                        }
                    } else if current == CellType::ImmuneLeukocyte {
                        ui.add_space(4.0);
                        ui.small(RichText::new("Hematopoietic Subtype:").color(COL_MUTED));
                        ui.horizontal_wrapped(|ui| {
                            for sub in [
                                ImmuneCellSubtype::HscStemProgenitor,
                                ImmuneCellSubtype::Neutrophil,
                                ImmuneCellSubtype::Macrophage,
                                ImmuneCellSubtype::DendriticCell,
                                ImmuneCellSubtype::CytotoxicTCell,
                                ImmuneCellSubtype::PlasmaCell,
                            ] {
                                if ui
                                    .selectable_label(
                                        world.params.immune_subtype == sub,
                                        sub.short_label(),
                                    )
                                    .clicked()
                                {
                                    action = CodexAction::SelectImmuneSubtype(sub);
                                }
                            }
                        });
                    }

                    ui.add_space(8.0);
                    section(ui, "NATURAL HISTORY");
                    ui.add(
                        egui::Label::new(
                            RichText::new(entry.natural_history).size(12.5).color(COL_TEXT),
                        )
                        .wrap(),
                    );

                    ui.add_space(8.0);
                    Frame::group(ui.style())
                        .fill(Color32::from_rgba_premultiplied(16, 36, 54, 180))
                        .corner_radius(CornerRadius::same(6))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("BIOPHYSICAL MECHANISM")
                                    .size(11.5)
                                    .strong()
                                    .color(COL_ACCENT),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(entry.biophysics_highlight)
                                        .size(12.0)
                                        .color(COL_TEXT),
                                )
                                .wrap(),
                            );
                        });

                    ui.add_space(8.0);
                    section(ui, "QUICK METRICS");
                    egui::Grid::new("codex_metrics_grid")
                        .num_columns(2)
                        .spacing([10.0, 3.0])
                        .show(ui, |ui| {
                            metric_row(
                                ui,
                                "Size & Volume",
                                &format!(
                                    "L = {:.0} um | V = {:.0} um^3",
                                    current.characteristic_length_um(),
                                    current.baseline_volume_um3()
                                ),
                            );
                            metric_row(ui, "Ploidy", current.ploidy_label());
                            if let Some(row) = comp_row {
                                metric_row(ui, "Division", row.mitosis_mode);
                                metric_row(ui, "Envelope", row.envelope_wall);
                                metric_row(ui, "Motors", row.primary_motors);
                                metric_row(ui, "Lab Probe", row.drug_probe);
                            }
                        });

                    ui.add_space(8.0);
                    section(ui, "SIGNATURE ORGANELLE STUDY CARDS");
                    for &kind in entry.key_organelles {
                        let card = study_card_for(kind, current);
                        let [r, g, b, _] = kind.rgba_u8();
                        egui::CollapsingHeader::new(
                            RichText::new(kind.label_for(current))
                                .size(12.5)
                                .color(Color32::from_rgb(r.max(110), g.max(110), b.max(110))),
                        )
                        .id_salt(("codex_org", current as usize, kind as usize))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(card.function).size(11.8).color(COL_TEXT),
                                )
                                .wrap(),
                            );
                            ui.small(
                                RichText::new(format!("Markers: {}", card.molecular_markers))
                                    .color(COL_MUTED),
                            );
                            ui.small(
                                RichText::new(format!(
                                    "BioNumbers: {} ({})",
                                    card.bionumbers, card.citations
                                ))
                                .color(COL_GOLD),
                            );
                        });
                    }

                    ui.add_space(6.0);
                    ui.small(
                        RichText::new(format!("References: {}", entry.key_references))
                            .color(COL_MUTED),
                    );
                });
        });

    action
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.label(RichText::new(title).size(12.0).strong().color(COL_ACCENT));
    ui.add_space(2.0);
}

fn metric_row(ui: &mut egui::Ui, label: &str, val: &str) {
    ui.label(RichText::new(label).size(11.5).strong().color(COL_MUTED));
    ui.add(egui::Label::new(RichText::new(val).size(11.5).color(COL_TEXT)).wrap());
    ui.end_row();
}
