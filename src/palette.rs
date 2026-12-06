//! 9-Lineage Eukaryotic Cell Type (`CellType`), 15-node bifurcating Hematopoietic Immune Differentiation Tree,
//! and unique semantic color palette across all 39 compartments.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ImmuneCellSubtype {
    #[default]
    HscStemProgenitor,
    CommonMyeloidProgenitor,
    CommonLymphoidProgenitor,
    GranulocyteProgenitor,
    MonocyteProgenitor,
    ProTCellNkProgenitor,
    ProBCellProgenitor,
    Neutrophil,
    MastCell,
    Macrophage,
    DendriticCell,
    CytotoxicTCell,
    NkCell,
    MemoryBCell,
    PlasmaCell,
}

impl ImmuneCellSubtype {
    pub const ALL: [ImmuneCellSubtype; 15] = [
        Self::HscStemProgenitor,
        Self::CommonMyeloidProgenitor,
        Self::CommonLymphoidProgenitor,
        Self::GranulocyteProgenitor,
        Self::MonocyteProgenitor,
        Self::ProTCellNkProgenitor,
        Self::ProBCellProgenitor,
        Self::Neutrophil,
        Self::MastCell,
        Self::Macrophage,
        Self::DendriticCell,
        Self::CytotoxicTCell,
        Self::NkCell,
        Self::MemoryBCell,
        Self::PlasmaCell,
    ];

    pub fn parent(self) -> Option<Self> {
        match self {
            Self::HscStemProgenitor => None,
            Self::CommonMyeloidProgenitor | Self::CommonLymphoidProgenitor => {
                Some(Self::HscStemProgenitor)
            }
            Self::GranulocyteProgenitor | Self::MonocyteProgenitor => {
                Some(Self::CommonMyeloidProgenitor)
            }
            Self::ProTCellNkProgenitor | Self::ProBCellProgenitor => {
                Some(Self::CommonLymphoidProgenitor)
            }
            Self::Neutrophil | Self::MastCell => Some(Self::GranulocyteProgenitor),
            Self::Macrophage | Self::DendriticCell => Some(Self::MonocyteProgenitor),
            Self::CytotoxicTCell | Self::NkCell => Some(Self::ProTCellNkProgenitor),
            Self::MemoryBCell | Self::PlasmaCell => Some(Self::ProBCellProgenitor),
        }
    }

    pub fn children(self) -> &'static [Self] {
        match self {
            Self::HscStemProgenitor => &[
                Self::CommonMyeloidProgenitor,
                Self::CommonLymphoidProgenitor,
            ],
            Self::CommonMyeloidProgenitor => {
                &[Self::GranulocyteProgenitor, Self::MonocyteProgenitor]
            }
            Self::CommonLymphoidProgenitor => {
                &[Self::ProTCellNkProgenitor, Self::ProBCellProgenitor]
            }
            Self::GranulocyteProgenitor => &[Self::Neutrophil, Self::MastCell],
            Self::MonocyteProgenitor => &[Self::Macrophage, Self::DendriticCell],
            Self::ProTCellNkProgenitor => &[Self::CytotoxicTCell, Self::NkCell],
            Self::ProBCellProgenitor => &[Self::MemoryBCell, Self::PlasmaCell],
            Self::Neutrophil
            | Self::MastCell
            | Self::Macrophage
            | Self::DendriticCell
            | Self::CytotoxicTCell
            | Self::NkCell
            | Self::MemoryBCell
            | Self::PlasmaCell => &[],
        }
    }

    pub fn tier(self) -> u8 {
        match self {
            Self::HscStemProgenitor => 0,
            Self::CommonMyeloidProgenitor | Self::CommonLymphoidProgenitor => 1,
            Self::GranulocyteProgenitor
            | Self::MonocyteProgenitor
            | Self::ProTCellNkProgenitor
            | Self::ProBCellProgenitor => 2,
            _ => 3,
        }
    }

    pub fn tree_x_norm(self) -> f32 {
        match self {
            Self::HscStemProgenitor => 0.50,
            Self::CommonMyeloidProgenitor => 0.25,
            Self::CommonLymphoidProgenitor => 0.75,
            Self::GranulocyteProgenitor => 0.125,
            Self::MonocyteProgenitor => 0.375,
            Self::ProTCellNkProgenitor => 0.625,
            Self::ProBCellProgenitor => 0.875,
            Self::Neutrophil => 0.5 / 8.0,
            Self::MastCell => 1.5 / 8.0,
            Self::Macrophage => 2.5 / 8.0,
            Self::DendriticCell => 3.5 / 8.0,
            Self::CytotoxicTCell => 4.5 / 8.0,
            Self::NkCell => 5.5 / 8.0,
            Self::MemoryBCell => 6.5 / 8.0,
            Self::PlasmaCell => 7.5 / 8.0,
        }
    }

    pub fn branch_cue(self) -> &'static str {
        match self {
            Self::HscStemProgenitor => "SCF / TPO",
            Self::CommonMyeloidProgenitor => "PU.1 / IL-3",
            Self::CommonLymphoidProgenitor => "Ikaros / IL-7",
            Self::GranulocyteProgenitor => "G-CSF / C/EBPa",
            Self::MonocyteProgenitor => "M-CSF / PU.1",
            Self::ProTCellNkProgenitor => "Notch1 / IL-7",
            Self::ProBCellProgenitor => "PAX5 / EBF1",
            Self::Neutrophil => "G-CSF",
            Self::MastCell => "IL-3 / SCF",
            Self::Macrophage => "M-CSF / IFN-g",
            Self::DendriticCell => "GM-CSF / Flt3L",
            Self::CytotoxicTCell => "Thymus CD8",
            Self::NkCell => "IL-15 / ID2",
            Self::MemoryBCell => "GC Antigen",
            Self::PlasmaCell => "Blimp-1 / XBP1",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::HscStemProgenitor => "HSC Stem",
            Self::CommonMyeloidProgenitor => "CMP Myeloid",
            Self::CommonLymphoidProgenitor => "CLP Lymphoid",
            Self::GranulocyteProgenitor => "GMP Myeloblast",
            Self::MonocyteProgenitor => "Monocyte",
            Self::ProTCellNkProgenitor => "T/NK Progenitor",
            Self::ProBCellProgenitor => "Naive B Cell",
            Self::Neutrophil => "Neutrophil",
            Self::MastCell => "Mast / Basophil",
            Self::Macrophage => "Macrophage",
            Self::DendriticCell => "Dendritic Cell",
            Self::CytotoxicTCell => "CD8+ T Cell",
            Self::NkCell => "NK Cell",
            Self::MemoryBCell => "Memory B Cell",
            Self::PlasmaCell => "Plasma Cell",
        }
    }

    pub fn full_label(self) -> &'static str {
        match self {
            Self::HscStemProgenitor => "Hematopoietic Stem Cell (LT-HSC Progenitor)",
            Self::CommonMyeloidProgenitor => "Common Myeloid Progenitor (CMP)",
            Self::CommonLymphoidProgenitor => "Common Lymphoid Progenitor (CLP)",
            Self::GranulocyteProgenitor => "Granulocyte-Macrophage Progenitor (GMP / Myeloblast)",
            Self::MonocyteProgenitor => "Classical circulating Monocyte (CD14+)",
            Self::ProTCellNkProgenitor => "Bipotent T / Innate-Lymphoid NK Progenitor",
            Self::ProBCellProgenitor => "Mature Follicular Naive B Lymphocyte (IgM+/IgD+)",
            Self::Neutrophil => "Segmented Polymorphonuclear Neutrophil (PMN)",
            Self::MastCell => "Tissue Mast Cell / Basophil Granulocyte",
            Self::Macrophage => "Tissue-Resident M1/M2 Phagocytic Macrophage",
            Self::DendriticCell => "Conventional Classical Dendritic Cell (cDC)",
            Self::CytotoxicTCell => "Effector Cytotoxic CD8+ T Lymphocyte (CTL)",
            Self::NkCell => "Natural Killer Innate Lymphocyte (CD56+)",
            Self::MemoryBCell => "Class-Switched Affinity-Matured Memory B Cell",
            Self::PlasmaCell => "Terminally Differentiated Antibody-Secreting Plasma Cell",
        }
    }

    pub fn cd_markers(self) -> &'static str {
        match self {
            Self::HscStemProgenitor => "CD34+, c-Kit (CD117)+, Sca-1+, Lin-",
            Self::CommonMyeloidProgenitor => "CD34+, CD38+, IL-3Ra+, FcgRII/IIIlo",
            Self::CommonLymphoidProgenitor => "CD34+, CD10+, IL-7Ra (CD127)+, Flt3+",
            Self::GranulocyteProgenitor => "CD34+, CD38+, FcgRII/IIIhi, MPO+, CD33+",
            Self::MonocyteProgenitor => "CD14hi, CD16-, CCR2+, CSF1R (CD115)+",
            Self::ProTCellNkProgenitor => "CD7+, CD1a-, CD127+, CD122 (IL-2Rb)+",
            Self::ProBCellProgenitor => "CD19+, CD20+, Surface IgM+/IgD+ BCR, MHC-II+",
            Self::Neutrophil => "CD15+, CD16b+, CD66b+, CXCR1/2+, MPO+",
            Self::MastCell => "FceRIhi+ (IgE-bound), c-Kit (CD117)+, Tryptase+",
            Self::Macrophage => "CD68+, F4/80+, CD163+, TLR4+, MHC-II+",
            Self::DendriticCell => "CD11chi, MHC-IIhi, CD80/CD86+, CCR7+, XCR1+",
            Self::CytotoxicTCell => "CD3+, CD8a/b+, Clonotypic ab-TCR+, LFA-1+",
            Self::NkCell => "CD56+, CD16+, NKG2D+, KIR+, CD3-",
            Self::MemoryBCell => "CD19+, CD20+, CD27+, Class-Switched IgG+ BCR",
            Self::PlasmaCell => "CD138 (Syndecan-1)+, CD38hi, CD20-, Secreted IgG",
        }
    }

    pub fn transcription_factors(self) -> &'static str {
        match self {
            Self::HscStemProgenitor => "RUNX1, GATA2, TAL1/SCL; niche SCF, TPO, CXCL12",
            Self::CommonMyeloidProgenitor => "PU.1 (moderate), GATA1/2 antagonism; IL-3, GM-CSF",
            Self::CommonLymphoidProgenitor => "IKZF1 (Ikaros), E2A, FOXO1; IL-7, Flt3L",
            Self::GranulocyteProgenitor => "C/EBPa, PU.1 (high), GFI1; G-CSF, GM-CSF",
            Self::MonocyteProgenitor => "IRF8, KLF4, PU.1, MafB; M-CSF (CSF-1)",
            Self::ProTCellNkProgenitor => "TCF1, GATA3, BCL11B vs ID2; Thymic Notch1 (DLL4), IL-7",
            Self::ProBCellProgenitor => "EBF1, PAX5, TCF3 (E2A); IL-7, BAFF",
            Self::Neutrophil => "C/EBPe, GFI1, PU.1; CXCL8 (IL-8), G-CSF, TNFa",
            Self::MastCell => "MITF, GATA1, GATA2; SCF, IL-3, IL-9",
            Self::Macrophage => "PU.1, C/EBPb, IRF5/STAT1 (M1) or STAT6 (M2); IFN-g, LPS",
            Self::DendriticCell => "BATF3, IRF8, ZBTB46, IRF4; Flt3L, GM-CSF, CCL19/21",
            Self::CytotoxicTCell => "T-bet, Eomes, Runx3; IL-2, IL-12, pMHC-I",
            Self::NkCell => "ID2, NFIL3 (E4BP4), Eomes, T-bet; IL-15, IL-12",
            Self::MemoryBCell => "PAX5, BCL6->BACH2, HHEX; Tfh CD40L + IL-21",
            Self::PlasmaCell => "PRDM1 (Blimp-1), XBP1s (UPR), IRF4; IL-6, APRIL",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::HscStemProgenitor => "Quiescent/self-renewing bone-marrow multipotent stem progenitor with high N:C ratio and CD34/c-Kit homing sensors before committing at the Myeloid vs. Lymphoid fork.",
            Self::CommonMyeloidProgenitor => "Bipotent myeloid ancestor generating granulocytes, mast cells, monocytes, macrophages, and conventional dendritic cells.",
            Self::CommonLymphoidProgenitor => "Bipotent lymphoid ancestor committed by Ikaros & IL-7R signaling before bifurcating into T/NK and B lineages.",
            Self::GranulocyteProgenitor => "Dividing myeloblast accumulating MPO primary azurophilic granules ahead of terminal granulocytic polarization.",
            Self::MonocyteProgenitor => "Circulating bean/horseshoe-nucleus phagocyte patrolling blood vessels before extravasating into macrophages or dendritic cells.",
            Self::ProTCellNkProgenitor => "Pre-thymic/innate lymphoid ancestor whose fate forks by Notch1 signaling into adaptive TCR+ CD8 T cells vs. germline-encoded NK cells.",
            Self::ProBCellProgenitor => "VDJ-rearranged mature naive B cell displaying clonotypic Y-shaped IgM/IgD B-Cell Receptors ready to bind native antigen.",
            Self::Neutrophil => "Rapid first-responder (18 um/s diapedesis) with 4-lobed PMN nucleus, bactericidal MPO granules, and chromatin-web NETosis under high Inflammatory Cue.",
            Self::MastCell => "Sentinel granulocyte packed with ~48 heparin/histamine metachromatic granules triggered via FcεRI-IgE crosslinking.",
            Self::Macrophage => "Large ruffled professional phagocyte extending +X actin phagocytic cups to engulf opsonized microbes and present antigens on MHC-II.",
            Self::DendriticCell => "Stellate sentinel extending 14 veil-like dendrites (~4x surface area) to capture antigen and migrate via CCR7 to T-cell zones.",
            Self::CytotoxicTCell => "Serial killer lymphocyte forming an LFA-1 immunological synapse to fire polarized perforin & granzyme lytic granules at virus-infected targets.",
            Self::NkCell => "Innate cytotoxic lymphocyte inspecting missing-self MHC-I and stressed ligands via KIR/NKG2D to release perforin/granzyme granules.",
            Self::MemoryBCell => "Long-lived affinity-matured sentinel displaying class-switched IgG BCRs for rapid secondary germinal-center differentiation into Plasma Cells.",
            Self::PlasmaCell => "Terminal antibody factory featuring an eccentric clock-face heterochromatin nucleus, concentric IgG Rough ER whorls, large Golgi Hof, and >2,000 IgG/s secretion.",
        }
    }

    pub fn ancestry_path(self) -> Vec<Self> {
        let mut chain = vec![self];
        let mut cur = self;
        while let Some(p) = cur.parent() {
            chain.push(p);
            cur = p;
        }
        chain.reverse();
        chain
    }

    pub fn accent_rgb(self) -> [u8; 3] {
        match self {
            Self::HscStemProgenitor => [251, 191, 36],
            Self::CommonMyeloidProgenitor => [249, 115, 22],
            Self::CommonLymphoidProgenitor => [56, 189, 248],
            Self::GranulocyteProgenitor | Self::Neutrophil | Self::MastCell => [244, 63, 94],
            Self::MonocyteProgenitor | Self::Macrophage | Self::DendriticCell => [16, 185, 129],
            Self::ProTCellNkProgenitor | Self::CytotoxicTCell | Self::NkCell => [59, 130, 246],
            Self::ProBCellProgenitor | Self::MemoryBCell | Self::PlasmaCell => [168, 85, 247],
        }
    }

    pub fn radius_scale(self) -> f32 {
        match self {
            Self::HscStemProgenitor => 0.92,
            Self::CommonMyeloidProgenitor => 0.96,
            Self::CommonLymphoidProgenitor => 0.88,
            Self::GranulocyteProgenitor => 0.94,
            Self::MonocyteProgenitor => 1.00,
            Self::ProTCellNkProgenitor => 0.88,
            Self::ProBCellProgenitor => 0.88,
            Self::Neutrophil => 0.95,
            Self::MastCell => 0.98,
            Self::Macrophage => 1.10,
            Self::DendriticCell => 1.08,
            Self::CytotoxicTCell => 0.88,
            Self::NkCell => 0.92,
            Self::MemoryBCell => 0.90,
            Self::PlasmaCell => 1.04,
        }
    }

    pub fn from_cli_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hsc" | "stem" => Some(Self::HscStemProgenitor),
            "cmp" => Some(Self::CommonMyeloidProgenitor),
            "clp" => Some(Self::CommonLymphoidProgenitor),
            "gmp" | "myeloblast" => Some(Self::GranulocyteProgenitor),
            "monocyte" => Some(Self::MonocyteProgenitor),
            "tnk" | "t-nk" | "pro-t" => Some(Self::ProTCellNkProgenitor),
            "bcell" | "naive-b" | "pro-b" => Some(Self::ProBCellProgenitor),
            "neutrophil" | "pmn" => Some(Self::Neutrophil),
            "mast" | "basophil" => Some(Self::MastCell),
            "macrophage" | "mac" => Some(Self::Macrophage),
            "dendritic" | "dc" | "cdc" => Some(Self::DendriticCell),
            "tcell" | "cd8" | "ctl" => Some(Self::CytotoxicTCell),
            "nk" | "nkcell" => Some(Self::NkCell),
            "memory-b" | "memb" => Some(Self::MemoryBCell),
            "plasma" | "plasmacell" => Some(Self::PlasmaCell),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CellType {
    /// Mammalian somatic cell (deformable bilayer, centrosomes, open mitosis, actomyosin cleavage furrow).
    AnimalSomatic,
    /// Mammalian germ-line gametocyte undergoing reductional Meiosis I (bivalent tetrads, synaptonemal complex,
    /// crossing over/chiasmata) & equational Meiosis II (perpendicular MII spindles -> 4 haploid 1n daughter cells).
    AnimalMeiosis,
    /// Hematopoietic Immune Lineage (`HSC` -> bifurcating Myeloid & Lymphoid effectors: Neutrophil, Macrophage,
    /// Dendritic Cell, Mast Cell, CD8+ T Cell, NK Cell, Memory B Cell, & Antibody-Secreting Plasma Cell).
    ImmuneLeukocyte,
    /// Vascular plant mesophyll cell (cellulose wall, plasmodesmata, 68% vacuole, chloroplasts, PPB, cell plate).
    PlantParenchyma,
    /// Fungal budding yeast *Saccharomyces cerevisiae* (glucan/chitin wall, bud scars, septin neck, closed mitosis, Myo2p cables).
    FungalBuddingYeast,
    /// Lobose amoebozoan protist *Amoeba proteus* (flat substrate crawler, dynamic sweeping lobopodia, fountain streaming, CVC).
    ProtistAmoebaProteus,
    /// Multipolar mammalian neuron (branched dendrites & spines, Nissl Rough ER excluded at PAEZ, AIS & Nodes of Ranvier
    /// saltatory action potentials, myelinated axon, fast bidirectional Kinesin/Dynein axonal transport, & presynaptic boutons).
    MammalianNeuron,
    /// Ciliate alveolate *Paramecium caudatum* (~4,000 metachronal cilia, polygonal alveolar pellicle + docked spindle trichocysts,
    /// ventral oral groove / cytopharynx / cytoproct digestive cyclosis, twin star-shaped radial-canal contractile vacuoles,
    /// ~800n amitotic Macronucleus + 2n mitotic Micronucleus, and transverse binary fission).
    CiliateParamecium,
    /// Apicomplexan parasitic alveolate *Toxoplasma gondii* tachyzoite (crescent zoite, extrusible 14-fiber tubulin conoid,
    /// 22 helical subpellicular MTs, sutured Inner Membrane Complex + MyoA glideosome, clubbed rhoptries + micronemes + dense granules,
    /// four-membrane apicoplast + single lasso mitochondrion, centrocone closed mitosis, and internal twin daughter endodyogeny).
    ApicomplexanTachyzoite,
    /// Mammalian osteocyte embedded in mineralized bone lacuna with osteocytic canalicular dendrites and SOST/FGF23 mechanotransduction.
    Osteocyte,
    /// Striated skeletal muscle syncytium (myofiber) with multinucleate peripheral nuclei, actin-myosin sarcomeres, Z-discs, and SR-T-tubule triads.
    SkeletalMyocyte,
    /// Polarized columnar small-intestinal absorptive enterocyte with dense F-actin apical brush-border microvilli, terminal web, tight junctions, and chylomicron transcytosis.
    IntestinalEnterocyte,
    /// Pulmonary alveolar Type I/II pneumocyte epithelium featuring DPPC lamellar bodies, apical microvilli, alveolar surfactant film, and thin blood-air barrier gas exchange with RBCs.
    AlveolarPneumocyte,
    /// Cnidarian stinging cnidocyte (nematocyte) housing a 150-bar pressurized minicollagen nematocyst capsule,
    /// hinged apical operculum, coiled barbed venom harpoon tubule, stereovilli collar, and mechanosensory cnidocil hair trigger.
    CnidarianCnidocyte,
    /// Anucleate mammalian biconcave erythrocyte (Red Blood Cell) packed with hemoglobin tetramers and a hexagonal spectrin-ankyrin membrane skeleton.
    Erythrocyte,
    /// Retinal photoreceptor (rod/cone) with outer-segment stacked rhodopsin discs, 9+0 connecting cilium, dense ellipsoid mitochondria pack, and synaptic ribbon.
    Photoreceptor,
    /// Branched striated cardiomyocyte with intercalated discs, T-tubules, sarcomeres, and Ca2+ pulse waves.
    Cardiomyocyte,
    /// Mammalian spermatozoon (haploid flagellar gamete) with acrosome cap, helical mitochondrial midpiece sheath, and 9+2 flagellum.
    Spermatozoon,
    /// Polyploid binucleated liver hepatocyte packed with smooth ER, peroxisomes, glycogen rosettes, and bile canaliculus junctions.
    Hepatocyte,
    /// Endocrine pancreatic beta cell housing crystalline zinc-insulin secretory granules with glucose-triggered exocytosis.
    PancreaticBeta,
    /// Cochlear inner ear hair cell with staircase actin stereocilia, kinocilium, tip links, and basal ribbon synapses.
    InnerEarHairCell,
    /// Adipocyte toggling between white unilocular lipid storage and brown multilocular UCP1 thermogenic mitochondria.
    Adipocyte,
    /// Anucleate discoid thrombocyte (platelet) with marginal microtubule ring, alpha/dense granules, and filopodial activation.
    Platelet,
    /// Prokaryotic rod bacterium (E. coli / Bacillus) with circular nucleoid DNA, 70S ribosomes, plasmids, peptidoglycan wall, and rotary flagellar motor.
    Bacterium,
    /// Photosynthetic cyanobacterium with concentric thylakoid rings, polyhedral carboxysomes, gas vesicles, and nitrogen-fixing heterocyst niche.
    Cyanobacterium,
    /// Extremophile archaeon with hexagonal S-layer glycoprotein lattice, monolayer ether membrane, bacteriorhodopsin, and archaellum.
    Archaeon,
    /// Plant stomatal guard cell pair with turgor-regulated opening/closing pore and radial cellulose microfibrils.
    PlantGuardCell,
    /// Marine diatom enclosed in a geometric epitheca/hypotheca biosilica frustule with golden fucoxanthin plastids.
    MarineDiatom,
    /// Bioluminescent marine dinoflagellate with thecal armor plates, cingulum belt flagella, and blue scintillon flashes.
    Dinoflagellate,
    /// Phototactic Euglena gracilis with helical pellicle strips, crimson eyespot stigma, emergent flagellum, and paramylon rings.
    Euglena,
    /// Human / mammalian Metaphase-II arrested oocyte (~120 um): glycoprotein ZP1-ZP3 zona pellucida, 1st polar body, docked cortical granules, ~100k mtDNA mitochondria, and Corona Radiata cumulus layer.
    HumanOocyte,
    /// Reptilian macrolecithal ovum: giant golden-amber lipovitellin yolk mass with latebra core, eccentric apical cytoplasmic blastodisc with germinal vesicle, chalazae, and leathery shell/albumen envelope.
    ReptileOvum,
}

impl CellType {
    pub const ALL: [CellType; 32] = [
        Self::AnimalSomatic,
        Self::AnimalMeiosis,
        Self::ImmuneLeukocyte,
        Self::PlantParenchyma,
        Self::FungalBuddingYeast,
        Self::ProtistAmoebaProteus,
        Self::CiliateParamecium,
        Self::ApicomplexanTachyzoite,
        Self::MammalianNeuron,
        Self::Osteocyte,
        Self::SkeletalMyocyte,
        Self::IntestinalEnterocyte,
        Self::AlveolarPneumocyte,
        Self::CnidarianCnidocyte,
        Self::Erythrocyte,
        Self::Photoreceptor,
        Self::Cardiomyocyte,
        Self::Spermatozoon,
        Self::Hepatocyte,
        Self::PancreaticBeta,
        Self::InnerEarHairCell,
        Self::Adipocyte,
        Self::Platelet,
        Self::Bacterium,
        Self::Cyanobacterium,
        Self::Archaeon,
        Self::PlantGuardCell,
        Self::MarineDiatom,
        Self::Dinoflagellate,
        Self::Euglena,
        Self::HumanOocyte,
        Self::ReptileOvum,
    ];

    /// Whether mature cells of this lineage lack a nucleus altogether.
    pub fn is_anucleate(self) -> bool {
        matches!(self, Self::Erythrocyte | Self::Platelet)
    }

    /// Whether this lineage is a prokaryote (bacteria / archaea — no nuclear envelope or ER/Golgi/mitochondria).
    pub fn is_prokaryote(self) -> bool {
        matches!(self, Self::Bacterium | Self::Cyanobacterium | Self::Archaeon)
    }

    /// Whether this lineage lacks classic membrane-bound somatic ER/Golgi stacks
    /// (anucleate RBCs/platelets, prokaryotes, and mature spermatozoa whose Golgi forms the acrosomal cap).
    pub fn lacks_endomembrane_organelles(self) -> bool {
        self.is_anucleate() || self.is_prokaryote() || matches!(self, Self::Spermatozoon)
    }

    /// Label for an on-screen interactive action trigger button (or hotkey `T`).
    pub fn has_interactive_trigger(self) -> Option<&'static str> {
        match self {
            Self::CnidarianCnidocyte => Some("Fire Harpoon (T)"),
            Self::Spermatozoon => Some("Trigger Acrosome (T)"),
            Self::PancreaticBeta => Some("Glucose Spike (T)"),
            Self::Platelet => Some("Activate Clot (T)"),
            Self::Dinoflagellate => Some("Flash Bioluminescence (T)"),
            Self::Adipocyte => Some("White / Brown Fat (T)"),
            Self::HumanOocyte => Some("Fertilize: Cortical Ca2+ Wave! (T)"),
            Self::ReptileOvum => Some("Fertilize: Blastodisc Cleavage! (T)"),
            _ => None,
        }
    }

    /// Whether this cell is anchored in tissue/walls and never exhibits free whole-cell locomotion.
    pub fn is_always_stationary(self) -> bool {
        matches!(
            self,
            Self::PlantParenchyma
                | Self::FungalBuddingYeast
                | Self::Osteocyte
                | Self::IntestinalEnterocyte
                | Self::AlveolarPneumocyte
                | Self::CnidarianCnidocyte
                | Self::Photoreceptor
                | Self::Hepatocyte
                | Self::PancreaticBeta
                | Self::InnerEarHairCell
                | Self::Adipocyte
                | Self::PlantGuardCell
                | Self::HumanOocyte
                | Self::ReptileOvum
        )
    }

    /// Whether mature cells of this lineage are post-mitotic G0 or anucleate and cannot divide.
    pub fn is_post_mitotic_g0(self) -> bool {
        matches!(
            self,
            Self::MammalianNeuron
                | Self::Osteocyte
                | Self::SkeletalMyocyte
                | Self::CnidarianCnidocyte
                | Self::Erythrocyte
                | Self::Photoreceptor
                | Self::Cardiomyocyte
                | Self::Spermatozoon
                | Self::InnerEarHairCell
                | Self::Adipocyte
                | Self::Platelet
                | Self::PlantGuardCell
                | Self::HumanOocyte
                | Self::ReptileOvum
        )
    }

    /// Whether this lineage belongs on a specialized/tissue/sensory/microbe group outside core eukaryotic mitosis.
    pub fn is_tissue_cell(self) -> bool {
        matches!(
            self,
            Self::MammalianNeuron
                | Self::Osteocyte
                | Self::SkeletalMyocyte
                | Self::IntestinalEnterocyte
                | Self::AlveolarPneumocyte
                | Self::CnidarianCnidocyte
                | Self::Erythrocyte
                | Self::Photoreceptor
                | Self::Cardiomyocyte
                | Self::Spermatozoon
                | Self::Hepatocyte
                | Self::PancreaticBeta
                | Self::InnerEarHairCell
                | Self::Adipocyte
                | Self::Platelet
                | Self::PlantGuardCell
                | Self::HumanOocyte
                | Self::ReptileOvum
        )
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::ApicomplexanTachyzoite => "T. gondii",
            Self::CiliateParamecium => "Paramecium",
            Self::MammalianNeuron => "Neuron",
            Self::ProtistAmoebaProteus => "Amoeba",
            Self::FungalBuddingYeast => "Yeast",
            Self::PlantParenchyma => "Plant",
            Self::AnimalSomatic => "Animal",
            Self::AnimalMeiosis => "Animal Meiosis",
            Self::ImmuneLeukocyte => "Immune",
            Self::Osteocyte => "Osteocyte",
            Self::SkeletalMyocyte => "Muscle",
            Self::IntestinalEnterocyte => "Intestine",
            Self::AlveolarPneumocyte => "Alveolae",
            Self::CnidarianCnidocyte => "Cnidocyte",
            Self::Erythrocyte => "Red Blood Cell",
            Self::Photoreceptor => "Photoreceptor",
            Self::Cardiomyocyte => "Heart Muscle",
            Self::Spermatozoon => "Sperm Cell",
            Self::Hepatocyte => "Liver Cell",
            Self::PancreaticBeta => "Beta Cell",
            Self::InnerEarHairCell => "Ear Hair Cell",
            Self::Adipocyte => "Adipocyte",
            Self::Platelet => "Platelet",
            Self::Bacterium => "Bacterium",
            Self::Cyanobacterium => "Cyanobacteria",
            Self::Archaeon => "Archaeon",
            Self::PlantGuardCell => "Guard Cell",
            Self::MarineDiatom => "Diatom",
            Self::Dinoflagellate => "Dinoflagellate",
            Self::Euglena => "Euglena",
            Self::HumanOocyte => "Human Egg",
            Self::ReptileOvum => "Reptile Egg",
        }
    }

    /// Physical cell length (`um`) used for Reynolds number (`Re = rho * v * L / eta`) and scale-bar telemetry.
    pub fn characteristic_length_um(self) -> f32 {
        match self {
            Self::Archaeon => 1.8,
            Self::Bacterium => 2.4,
            Self::Platelet => 3.0,
            Self::Cyanobacterium => 4.5,
            Self::FungalBuddingYeast => 5.2,
            Self::ApicomplexanTachyzoite => 6.0,
            Self::Erythrocyte => 7.8,
            Self::PancreaticBeta => 12.0,
            Self::ImmuneLeukocyte => 14.0,
            Self::InnerEarHairCell => 16.0,
            Self::AlveolarPneumocyte => 18.0,
            Self::CnidarianCnidocyte => 18.0,
            Self::AnimalSomatic => 20.0,
            Self::AnimalMeiosis => 22.0,
            Self::MammalianNeuron => 22.0,
            Self::Osteocyte => 24.0,
            Self::Hepatocyte => 25.0,
            Self::IntestinalEnterocyte => 26.0,
            Self::PlantGuardCell => 28.0,
            Self::PlantParenchyma => 30.0,
            Self::Photoreceptor => 36.0,
            Self::MarineDiatom => 42.0,
            Self::Dinoflagellate => 48.0,
            Self::Euglena => 52.0,
            Self::Spermatozoon => 55.0,
            Self::Adipocyte => 85.0,
            Self::SkeletalMyocyte => 95.0,
            Self::Cardiomyocyte => 110.0,
            Self::HumanOocyte => 120.0,
            Self::CiliateParamecium => 220.0,
            Self::ProtistAmoebaProteus => 350.0,
            Self::ReptileOvum => 18_000.0,
        }
    }

    pub fn baseline_volume_um3(self) -> f32 {
        match self {
            Self::Archaeon => 2.2,
            Self::Bacterium => 1.5,
            Self::Platelet => 9.0,
            Self::Cyanobacterium => 28.0,
            Self::ApicomplexanTachyzoite => 16.0,
            Self::Spermatozoon => 22.0,
            Self::CiliateParamecium => 240_000.0,
            Self::MammalianNeuron => 4_600.0,
            Self::ProtistAmoebaProteus => 936_000.0,
            Self::FungalBuddingYeast => 72.0,
            Self::PlantParenchyma => 12_500.0,
            Self::AnimalSomatic => 4_000.0,
            Self::AnimalMeiosis => 4_500.0,
            Self::ImmuneLeukocyte => 1_200.0,
            Self::Osteocyte => 1_450.0,
            Self::SkeletalMyocyte => 42_000.0,
            Self::Cardiomyocyte => 28_000.0,
            Self::IntestinalEnterocyte => 1_850.0,
            Self::AlveolarPneumocyte => 1_650.0,
            Self::CnidarianCnidocyte => 2_200.0,
            Self::Erythrocyte => 90.0,
            Self::Photoreceptor => 480.0,
            Self::Hepatocyte => 5_200.0,
            Self::PancreaticBeta => 1_150.0,
            Self::InnerEarHairCell => 1_350.0,
            Self::Adipocyte => 320_000.0,
            Self::PlantGuardCell => 3_600.0,
            Self::MarineDiatom => 14_000.0,
            Self::Dinoflagellate => 22_000.0,
            Self::Euglena => 4_200.0,
            Self::HumanOocyte => 904_778.0,
            Self::ReptileOvum => 3.05e12,
        }
    }

    /// Approximate physical micrometers per 1.0 model coordinate unit for scale bars.
    pub fn model_unit_to_real_um(self) -> f32 {
        match self {
            Self::Archaeon => 0.14,
            Self::Bacterium => 0.16,
            Self::Platelet => 0.22,
            Self::Cyanobacterium => 0.28,
            Self::ApicomplexanTachyzoite => 0.30,
            Self::FungalBuddingYeast => 0.34,
            Self::Erythrocyte => 0.62,
            Self::PancreaticBeta => 0.68,
            Self::ImmuneLeukocyte => 0.72,
            Self::InnerEarHairCell => 0.85,
            Self::AlveolarPneumocyte => 0.90,
            Self::CnidarianCnidocyte => 0.95,
            Self::AnimalSomatic => 1.02,
            Self::AnimalMeiosis => 1.05,
            Self::IntestinalEnterocyte => 1.10,
            Self::Osteocyte => 1.15,
            Self::Hepatocyte => 1.25,
            Self::PlantGuardCell => 1.35,
            Self::PlantParenchyma => 1.39,
            Self::Photoreceptor => 1.85,
            Self::MammalianNeuron => 2.25,
            Self::MarineDiatom => 2.40,
            Self::Dinoflagellate => 2.55,
            Self::Euglena => 2.75,
            Self::Spermatozoon => 2.90,
            Self::SkeletalMyocyte => 3.60,
            Self::Adipocyte => 4.20,
            Self::Cardiomyocyte => 4.80,
            Self::HumanOocyte => 5.60,
            Self::CiliateParamecium => 8.33,
            Self::ProtistAmoebaProteus => 15.5,
            Self::ReptileOvum => 820.0,
        }
    }

    pub fn ploidy_label(self) -> &'static str {
        match self {
            Self::ApicomplexanTachyzoite => "Haploid 1C -> 2C",
            Self::CiliateParamecium => "MAC ~800n / MIC 2n",
            Self::MammalianNeuron => "Diploid 2C (Post-Mitotic G0)",
            Self::ProtistAmoebaProteus => "Polyploid (~500+ chr)",
            Self::FungalBuddingYeast => "Diploid 2C -> 4C (16 chr pairs)",
            Self::PlantParenchyma => "Diploid 2C -> 4C",
            Self::AnimalSomatic => "Diploid 2C -> 4C (23 chr pairs)",
            Self::AnimalMeiosis => "Diploid 2n -> 4 Haploid 1n (2C->4C->2C->1C)",
            Self::ImmuneLeukocyte => "Diploid 2n (2C -> 4C; B/T V(D)J Recombination)",
            Self::Osteocyte => "Diploid 2C (Terminally Differentiated G0)",
            Self::SkeletalMyocyte => "Multinucleate Syncytium (Many 2C G0 Nuclei)",
            Self::IntestinalEnterocyte => "Diploid 2C -> 4C (Crypt-to-Villus Turnover)",
            Self::AlveolarPneumocyte => "Diploid 2C -> 4C (Type II Progenitor)",
            Self::CnidarianCnidocyte => "Diploid 2C (Terminally Differentiated G0)",
            Self::Erythrocyte => "Anucleate (0C Mature RBC — Enucleated)",
            Self::Photoreceptor => "Diploid 2C (Post-Mitotic G0 Sensory)",
            Self::Cardiomyocyte => "Binucleate 2x2C / Tetraploid (Post-Mitotic G0)",
            Self::Spermatozoon => "Haploid 1n (Protamine-Compacted Sperm Head)",
            Self::Hepatocyte => "Binucleate / Polyploid 4n-8n Regenerative",
            Self::PancreaticBeta => "Diploid 2C -> 4C (Endocrine Proliferative)",
            Self::InnerEarHairCell => "Diploid 2C (Post-Mitotic G0 Mechanosensory)",
            Self::Adipocyte => "Diploid 2C (Eccentric / Central Nucleus)",
            Self::Platelet => "Anucleate 0C (Megakaryocyte Cytoplasm Fragment)",
            Self::Bacterium => "Haploid Circular Chromosome (1C -> 2C OriC Fission)",
            Self::Cyanobacterium => "Polyploid Circular Nucleoids (3-12 Copies)",
            Self::Archaeon => "Haploid / Oligoploid Circular Archaeal Genome",
            Self::PlantGuardCell => "Diploid 2C (Terminally Differentiated Stomatal)",
            Self::MarineDiatom => "Diploid 2n (Silica Frustule Mitosis)",
            Self::Dinoflagellate => "Haploid Dinokaryon (Liquid-Crystalline Chr.)",
            Self::Euglena => "Diploid / Polyploid Closed Mitosis",
            Self::HumanOocyte => "1n Haploid (MII Arrested, 2C, Polar Body)",
            Self::ReptileOvum => "1n Germinal Vesicle / Cleaving Blastodisc",
        }
    }

    /// Lineage-specific label, unit, and tooltip for the secondary biophysical parameter (`0.0..=1.0`).
    pub fn secondary_slider_spec(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::PlantParenchyma => (
                "Turgor Pressure",
                "MPa",
                "Vacuolar osmotic turgor (0.3–1.0 MPa). Drop below 0.2 MPa to observe plasmolysis.",
            ),
            Self::FungalBuddingYeast => (
                "Turgor Pressure",
                "MPa",
                "Fungal intracellular osmotic turgor supporting bud wall expansion.",
            ),
            Self::ProtistAmoebaProteus => (
                "Hypotonic Drive",
                "osm",
                "Freshwater osmotic influx driving contractile vacuole pulsation frequency.",
            ),
            Self::MammalianNeuron => (
                "AP Excitability",
                "drive",
                "Saltatory action potential firing rate along AIS and Nodes of Ranvier (blocked by TTX).",
            ),
            Self::CiliateParamecium => (
                "Ca2+ Stimulus",
                "norm",
                "Mechanical/ionic Ca2+ stimulus (>0.78 triggers ciliary avoiding reversal).",
            ),
            Self::ApicomplexanTachyzoite => (
                "Ca2+ Conoid Signal",
                "norm",
                "Intracellular Ca2+ signal triggering 14-fiber spiral tubulin conoid extrusion.",
            ),
            Self::AnimalSomatic => (
                "Cortical Tension",
                "norm",
                "Actomyosin cortical contractility modulating cell rounding and furrow drive.",
            ),
            Self::AnimalMeiosis => (
                "Crossover Rate",
                "norm",
                "Homologous recombination chiasma frequency in Prophase I (Spo11/DMC1 crossovers per bivalent tetrad).",
            ),
            Self::ImmuneLeukocyte => (
                "Inflammatory Cue",
                "norm",
                "PAMPs / Chemokine / Cytokine activation drive (CXCL8, LPS, IgE, IFN-gamma) controlling chemotaxis, NETosis, degranulation & antibody secretion.",
            ),
            Self::Osteocyte => (
                "Fluid Shear Load",
                "norm",
                "Lacunar-canalicular mechanical loading strain regulating Piezo1/Cx43 Ca2+ waves & sclerostin down-regulation.",
            ),
            Self::SkeletalMyocyte => (
                "Tetanic Drive",
                "norm",
                "Motor end-plate acetylcholine / T-tubule Ca2+ release drive controlling sarcomeric cross-bridge contraction.",
            ),
            Self::IntestinalEnterocyte => (
                "Luminal Nutrient",
                "norm",
                "Apical glucose/lipid luminal load driving SGLT1 absorption, chylomicron assembly, and transcytosis.",
            ),
            Self::AlveolarPneumocyte => (
                "Tidal Ventilation",
                "norm",
                "Inspiratory alveolar stretch & PO2 gradient driving lamellar surfactant secretion and Hb-O2 loading.",
            ),
            Self::CnidarianCnidocyte => (
                "Cnidocil Trigger",
                "norm",
                "Mechano/chemosensory prey deflection (>0.72 fires 150-bar nematocyst harpoon eversion; or press Fire Trigger / T).",
            ),
            Self::Erythrocyte => (
                "O2 Saturation / Shear",
                "pO2",
                "Hemoglobin oxygenation (venous maroon -> arterial scarlet) & capillary tank-treading shear flow drive.",
            ),
            Self::Photoreceptor => (
                "Light Photon Flux",
                "hv",
                "Phototransduction illumination bleaching rhodopsin discs & hyperpolarizing synaptic glutamate release.",
            ),
            Self::Cardiomyocyte => (
                "Pacemaker Rhythm",
                "bpm",
                "SA-node excitation drive controlling L-type Ca2+ sparks, T-tubule excitation-contraction & heartbeat rate.",
            ),
            Self::Spermatozoon => (
                "Capacitation / Beat",
                "norm",
                "CatSper Ca2+ hyperactivation driving asymmetrical 9+2 flagellar beat & acrosome priming (Trigger T).",
            ),
            Self::Hepatocyte => (
                "Xenobiotic / Bile",
                "norm",
                "CYP450 smooth ER detoxification load & canalicular bile salt / peroxisomal oxidation flux.",
            ),
            Self::PancreaticBeta => (
                "Extracellular Glucose",
                "mM",
                "Blood glucose load closing K_ATP channels -> Ca2+ influx -> zinc-insulin granule exocytosis.",
            ),
            Self::InnerEarHairCell => (
                "Sound Deflection",
                "dB",
                "Acoustic basilar-membrane shear deflecting stereocilia tip links & opening MET transduction channels.",
            ),
            Self::Adipocyte => (
                "Thermogenic UCP1",
                "mode",
                "Switch below 0.5 for White Unilocular Fat droplet; raise >= 0.5 for Brown Multilocular Thermogenic Fat.",
            ),
            Self::Platelet => (
                "ADP / Thrombin",
                "norm",
                "Vascular collagen/thrombin activation (>0.62 erupts spiky clotting filopodia & alpha-granule release).",
            ),
            Self::Bacterium => (
                "Chemotactic Drive",
                "norm",
                "Nutrient attractant gradient switching rotary flagellar motor between CCW smooth runs and CW tumbles.",
            ),
            Self::Cyanobacterium => (
                "Irradiance / CO2",
                "norm",
                "Photosynthetic light harvest driving thylakoid O2 evolution, carboxysome RuBisCO fixation & buoyancy.",
            ),
            Self::Archaeon => (
                "Thermal / Salt Stress",
                "ext",
                "Extreme salinity/temperature driving bacteriorhodopsin proton pumping & thermostable S-layer archaellum spin.",
            ),
            Self::PlantGuardCell => (
                "Turgor Pressure",
                "MPa",
                "K+/malate osmotic uptake swells guard cells radially, opening the central stomatal pore in Environment view.",
            ),
            Self::MarineDiatom => (
                "Silicic Acid / Light",
                "norm",
                "Biogenic silica frustule deposition & golden fucoxanthin photosynthesis intensity.",
            ),
            Self::Dinoflagellate => (
                "Shear / Biolum.",
                "norm",
                "Fluid shear stress gating H+ voltage channels onto luciferin scintillons for electric-blue bioluminescence.",
            ),
            Self::Euglena => (
                "Phototaxis Beam",
                "lux",
                "Blue-light intensity detected by the paraflagellar crystal & crimson eyespot steering anterior flagellum beating.",
            ),
            Self::HumanOocyte => (
                "Zona / Cortical Priming",
                "norm",
                "ZP1-ZP3 zona pellucida density and docked cortical granule readiness (Fertilize trigger fires slow block Ca2+ wave).",
            ),
            Self::ReptileOvum => (
                "Yolk Platelet Reserve",
                "norm",
                "Macrolecithal lipovitellin yolk packing density beneath the metabolically active apical cytoplasmic blastodisc.",
            ),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AnimalSomatic => "Animal Cell — Mitosis (Mammalian Somatic)",
            Self::AnimalMeiosis => "Animal Cell — Meiosis (Mammalian Gametogenesis, 2n -> 4x1n)",
            Self::ImmuneLeukocyte => "Immune Cell — Hematopoietic Lineage (HSC -> Myeloid & Lymphoid)",
            Self::PlantParenchyma => "Plant Cell (Mesophyll Parenchyma)",
            Self::FungalBuddingYeast => "Fungal Cell (Budding Yeast — S. cerevisiae)",
            Self::ProtistAmoebaProteus => "Protist (Amoeba proteus — Lobose Amoebozoan)",
            Self::MammalianNeuron => "Mammalian Multipolar Neuron (Spiking G0 & Neurogenesis)",
            Self::CiliateParamecium => "Ciliate Protist (Paramecium caudatum — Alveolate)",
            Self::ApicomplexanTachyzoite => "Apicomplexan Cell (Toxoplasma gondii Tachyzoite)",
            Self::Osteocyte => "Bone Osteocyte (Lacunar-Canalicular Mechanosensor)",
            Self::SkeletalMyocyte => "Skeletal Muscle Myocyte (Striated Sarcomere Syncytium)",
            Self::IntestinalEnterocyte => "Intestinal Enterocyte (Brush-Border Villi Absorptive Cell)",
            Self::AlveolarPneumocyte => "Alveolar Pneumocyte (Pulmonary Surfactant & Gas Exchange)",
            Self::CnidarianCnidocyte => "Cnidarian Cnidocyte (Nematocyst Stinging Cell & Harpoon Trigger)",
            Self::Erythrocyte => "Mammalian Erythrocyte (Anucleate Red Blood Cell)",
            Self::Photoreceptor => "Retinal Photoreceptor (Rod / Cone Disc Stack & Cilium)",
            Self::Cardiomyocyte => "Cardiac Muscle Cell (Cardiomyocyte Syncytium)",
            Self::Spermatozoon => "Mammalian Spermatozoon (Acrosome, Midpiece & 9+2 Flagellum)",
            Self::Hepatocyte => "Liver Hepatocyte (Polyploid Detox & Bile Parenchyma)",
            Self::PancreaticBeta => "Pancreatic Beta Cell (Zinc-Insulin Endocrine Cell)",
            Self::InnerEarHairCell => "Inner Ear Hair Cell (Cochlear Stereocilia & Tip Links)",
            Self::Adipocyte => "Adipocyte (White Unilocular & Brown Thermogenic Fat)",
            Self::Platelet => "Platelet (Anucleate Thrombocyte & Clotting Activation)",
            Self::Bacterium => "Prokaryotic Bacterium (E. coli — Nucleoid & Rotary Flagellum)",
            Self::Cyanobacterium => "Cyanobacterium (Nostoc / Synechococcus — Thylakoids & Carboxysomes)",
            Self::Archaeon => "Extremophile Archaeon (S-Layer, Ether Lipids & Archaellum)",
            Self::PlantGuardCell => "Plant Stomatal Guard Cell (Turgor-Gated Pore)",
            Self::MarineDiatom => "Marine Diatom (Geometric Biosilica Frustule)",
            Self::Dinoflagellate => "Bioluminescent Dinoflagellate (Thecal Plates & Scintillons)",
            Self::Euglena => "Euglena gracilis (Eyespot Phototaxis & Pellicle)",
            Self::HumanOocyte => "Human Oocyte (Egg Cell — Zona Pellucida, Polar Body & MII Spindle)",
            Self::ReptileOvum => "Reptile Ovum (Macrolecithal Egg — Giant Yolk, Latebra & Blastodisc)",
        }
    }

    pub fn from_cli_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "animal" | "mammalian" | "somatic" => Some(Self::AnimalSomatic),
            "animal-meiosis" | "meiosis" | "gamete" | "germ" | "meiotic" | "spermatocyte" => {
                Some(Self::AnimalMeiosis)
            }
            "immune" | "leukocyte" | "hsc" | "neutrophil" | "macrophage" | "dendritic" | "tcell" | "bcell" | "plasma" | "nk" | "mast" | "monocyte" => {
                Some(Self::ImmuneLeukocyte)
            }
            "osteocyte" | "bone" => Some(Self::Osteocyte),
            "muscle" | "myocyte" | "skeletal-muscle" | "skeletal-myocyte" | "sarcomere" => {
                Some(Self::SkeletalMyocyte)
            }
            "intestine" | "enterocyte" | "villi" | "microvilli" | "gut" => {
                Some(Self::IntestinalEnterocyte)
            }
            "alveolae" | "alveolus" | "alveolar" | "pneumocyte" | "lung" => {
                Some(Self::AlveolarPneumocyte)
            }
            "cnidocyte" | "nematocyte" | "cnidarian" | "hydra" | "jellyfish" | "stinging" => {
                Some(Self::CnidarianCnidocyte)
            }
            "rbc" | "erythrocyte" | "red-blood-cell" | "red_blood_cell" | "redbloodcell" => {
                Some(Self::Erythrocyte)
            }
            "photoreceptor" | "rod" | "cone" | "retina" | "eye" => Some(Self::Photoreceptor),
            "cardiomyocyte" | "cardiac" | "heart" | "heart-muscle" => Some(Self::Cardiomyocyte),
            "sperm" | "spermatozoon" | "spermatozoa" => Some(Self::Spermatozoon),
            "hepatocyte" | "liver" => Some(Self::Hepatocyte),
            "beta" | "beta-cell" | "pancreatic-beta" | "insulin" | "islet" => Some(Self::PancreaticBeta),
            "hair-cell" | "haircell" | "cochlea" | "stereocilia" | "ear" => Some(Self::InnerEarHairCell),
            "adipocyte" | "fat" | "brown-fat" | "white-fat" => Some(Self::Adipocyte),
            "platelet" | "thrombocyte" | "clot" => Some(Self::Platelet),
            "bacterium" | "bacteria" | "ecoli" | "e-coli" | "bacillus" | "prokaryote" => Some(Self::Bacterium),
            "cyanobacterium" | "cyanobacteria" | "nostoc" | "synechococcus" | "blue-green" => Some(Self::Cyanobacterium),
            "archaeon" | "archaea" | "halobacterium" | "extremophile" => Some(Self::Archaeon),
            "guard" | "guard-cell" | "stomata" | "stoma" => Some(Self::PlantGuardCell),
            "diatom" | "marine-diatom" | "frustule" => Some(Self::MarineDiatom),
            "dinoflagellate" | "pyrocystis" | "bioluminescent" => Some(Self::Dinoflagellate),
            "euglena" | "euglenoid" | "stigma" => Some(Self::Euglena),
            "human-oocyte" | "human_oocyte" | "oocyte" | "human-egg" | "human_egg" | "egg" | "ovum" => Some(Self::HumanOocyte),
            "reptile-ovum" | "reptile_ovum" | "reptile-egg" | "reptile_egg" | "reptile" | "amniote-egg" => Some(Self::ReptileOvum),
            "plant" | "mesophyll" | "parenchyma" => Some(Self::PlantParenchyma),
            "fungal" | "fungi" | "yeast" | "budding-yeast" | "cerevisiae" => {
                Some(Self::FungalBuddingYeast)
            }
            "amoeba" | "amoeba-proteus" | "proteus" | "protist" | "amoebozoa" => {
                Some(Self::ProtistAmoebaProteus)
            }
            "neuron" | "neural" | "pyramidal" | "nerve" => Some(Self::MammalianNeuron),
            "paramecium" | "paramecium-caudatum" | "caudatum" | "tetraurelia" | "ciliate" => {
                Some(Self::CiliateParamecium)
            }
            "apicomplexan" | "apicomplexa" | "toxoplasma" | "tachyzoite" | "plasmodium" | "merozoite" | "zoite" => {
                Some(Self::ApicomplexanTachyzoite)
            }
            _ => None,
        }
    }
}

/// All 39 distinct organelle and structural families across all 7 eukaryotic lineages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OrganelleKind {
    PlasmaMembrane,
    ActomyosinCortex,
    NucleusEnvelope,
    Nucleolus,
    ChromatinChromosomes,
    RoughEr,
    SmoothEr,
    GolgiApparatus,
    Mitochondrion,
    CentrosomeMicrotubules,
    Lysosome,
    Peroxisome,
    Endosome,
    MotorCargoVesicle,
    RibosomePolysome,
    // Plant-specific
    CellWallPlasmodesmata,
    CentralVacuole,
    Chloroplast,
    PhragmoplastCellPlate,
    // Fungal (Budding Yeast) specific
    FungalCellWallBudScars,
    SeptinNeckPrimarySeptum,
    FungalVacuole,
    LipidDropletErgosterol,
    // Shared Protist / Ciliate osmoregulatory & phagocytic compartments
    ContractileVacuoleSpongiome,
    FoodVacuolePhagosome,
    EctoplasmGelHyalineCap,
    TriuretCrystalInclusion,
    // Mammalian Neuron specific
    DendritesAndSpines,
    AxonInitialSegmentRanvier,
    MyelinInternodeSheath,
    SynapticBoutonsVesicles,
    // Ciliate (Paramecium caudatum) specific
    CiliaMetachronalKineties,
    PellicleAlveoliTrichocysts,
    OralGrooveCytopharynxCytoproct,
    GermlineMicronucleus,
    // Apicomplexan (Toxoplasma gondii tachyzoite) specific
    ApicalConoidPolarRings,
    RhoptriesMicronemesDenseGranules,
    InnerMembraneComplexGlideosome,
    ApicoplastFourMembranePlastid,
}

impl OrganelleKind {
    pub const ALL: [OrganelleKind; 39] = [
        OrganelleKind::PlasmaMembrane,
        OrganelleKind::ActomyosinCortex,
        OrganelleKind::NucleusEnvelope,
        OrganelleKind::Nucleolus,
        OrganelleKind::ChromatinChromosomes,
        OrganelleKind::RoughEr,
        OrganelleKind::SmoothEr,
        OrganelleKind::GolgiApparatus,
        OrganelleKind::Mitochondrion,
        OrganelleKind::CentrosomeMicrotubules,
        OrganelleKind::Lysosome,
        OrganelleKind::Peroxisome,
        OrganelleKind::Endosome,
        OrganelleKind::MotorCargoVesicle,
        OrganelleKind::RibosomePolysome,
        OrganelleKind::CellWallPlasmodesmata,
        OrganelleKind::CentralVacuole,
        OrganelleKind::Chloroplast,
        OrganelleKind::PhragmoplastCellPlate,
        OrganelleKind::FungalCellWallBudScars,
        OrganelleKind::SeptinNeckPrimarySeptum,
        OrganelleKind::FungalVacuole,
        OrganelleKind::LipidDropletErgosterol,
        OrganelleKind::ContractileVacuoleSpongiome,
        OrganelleKind::FoodVacuolePhagosome,
        OrganelleKind::EctoplasmGelHyalineCap,
        OrganelleKind::TriuretCrystalInclusion,
        OrganelleKind::DendritesAndSpines,
        OrganelleKind::AxonInitialSegmentRanvier,
        OrganelleKind::MyelinInternodeSheath,
        OrganelleKind::SynapticBoutonsVesicles,
        OrganelleKind::CiliaMetachronalKineties,
        OrganelleKind::PellicleAlveoliTrichocysts,
        OrganelleKind::OralGrooveCytopharynxCytoproct,
        OrganelleKind::GermlineMicronucleus,
        OrganelleKind::ApicalConoidPolarRings,
        OrganelleKind::RhoptriesMicronemesDenseGranules,
        OrganelleKind::InnerMembraneComplexGlideosome,
        OrganelleKind::ApicoplastFourMembranePlastid,
    ];

    pub fn present_in(self, cell_type: CellType) -> bool {
        match cell_type {
            CellType::AnimalSomatic
            | CellType::AnimalMeiosis
            | CellType::Osteocyte
            | CellType::CnidarianCnidocyte => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Lysosome
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
            ),
            CellType::SkeletalMyocyte => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Lysosome
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
            ),
            CellType::IntestinalEnterocyte | CellType::AlveolarPneumocyte => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Lysosome
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
                    | Self::LipidDropletErgosterol
            ),
            CellType::ImmuneLeukocyte => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Lysosome
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
                    | Self::FoodVacuolePhagosome
            ),
            CellType::PlantParenchyma => {
                (matches!(
                    self,
                    Self::PlasmaMembrane
                        | Self::ActomyosinCortex
                        | Self::NucleusEnvelope
                        | Self::Nucleolus
                        | Self::ChromatinChromosomes
                        | Self::RoughEr
                        | Self::SmoothEr
                        | Self::GolgiApparatus
                        | Self::Mitochondrion
                        | Self::CentrosomeMicrotubules
                        | Self::Peroxisome
                        | Self::Endosome
                        | Self::MotorCargoVesicle
                        | Self::RibosomePolysome
                )) || matches!(
                    self,
                    Self::CellWallPlasmodesmata
                        | Self::CentralVacuole
                        | Self::Chloroplast
                        | Self::PhragmoplastCellPlate
                )
            }
            CellType::FungalBuddingYeast => {
                (matches!(
                    self,
                    Self::PlasmaMembrane
                        | Self::ActomyosinCortex
                        | Self::NucleusEnvelope
                        | Self::Nucleolus
                        | Self::ChromatinChromosomes
                        | Self::RoughEr
                        | Self::SmoothEr
                        | Self::GolgiApparatus
                        | Self::Mitochondrion
                        | Self::CentrosomeMicrotubules
                        | Self::Peroxisome
                        | Self::Endosome
                        | Self::MotorCargoVesicle
                        | Self::RibosomePolysome
                )) || matches!(
                    self,
                    Self::FungalCellWallBudScars
                        | Self::SeptinNeckPrimarySeptum
                        | Self::FungalVacuole
                        | Self::LipidDropletErgosterol
                )
            }
            CellType::ProtistAmoebaProteus => {
                (matches!(
                    self,
                    Self::PlasmaMembrane
                        | Self::ActomyosinCortex
                        | Self::NucleusEnvelope
                        | Self::Nucleolus
                        | Self::ChromatinChromosomes
                        | Self::RoughEr
                        | Self::SmoothEr
                        | Self::GolgiApparatus
                        | Self::Mitochondrion
                        | Self::CentrosomeMicrotubules
                        | Self::Lysosome
                        | Self::Peroxisome
                        | Self::Endosome
                        | Self::MotorCargoVesicle
                        | Self::RibosomePolysome
                )) || matches!(
                    self,
                    Self::ContractileVacuoleSpongiome
                        | Self::FoodVacuolePhagosome
                        | Self::EctoplasmGelHyalineCap
                        | Self::TriuretCrystalInclusion
                )
            }
            CellType::MammalianNeuron => {
                (matches!(
                    self,
                    Self::PlasmaMembrane
                        | Self::ActomyosinCortex
                        | Self::NucleusEnvelope
                        | Self::Nucleolus
                        | Self::ChromatinChromosomes
                        | Self::RoughEr
                        | Self::SmoothEr
                        | Self::GolgiApparatus
                        | Self::Mitochondrion
                        | Self::CentrosomeMicrotubules
                        | Self::Lysosome
                        | Self::Peroxisome
                        | Self::Endosome
                        | Self::MotorCargoVesicle
                        | Self::RibosomePolysome
                )) || matches!(
                    self,
                    Self::DendritesAndSpines
                        | Self::AxonInitialSegmentRanvier
                        | Self::MyelinInternodeSheath
                        | Self::SynapticBoutonsVesicles
                )
            }
            CellType::CiliateParamecium => {
                (matches!(
                    self,
                    Self::PlasmaMembrane
                        | Self::ActomyosinCortex
                        | Self::NucleusEnvelope
                        | Self::Nucleolus
                        | Self::ChromatinChromosomes
                        | Self::RoughEr
                        | Self::SmoothEr
                        | Self::GolgiApparatus
                        | Self::Mitochondrion
                        | Self::CentrosomeMicrotubules
                        | Self::Lysosome
                        | Self::Peroxisome
                        | Self::Endosome
                        | Self::MotorCargoVesicle
                        | Self::RibosomePolysome
                )) || matches!(
                    self,
                    Self::ContractileVacuoleSpongiome
                        | Self::FoodVacuolePhagosome
                        | Self::TriuretCrystalInclusion
                        | Self::CiliaMetachronalKineties
                        | Self::PellicleAlveoliTrichocysts
                        | Self::OralGrooveCytopharynxCytoproct
                        | Self::GermlineMicronucleus
                )
            }
            CellType::ApicomplexanTachyzoite => {
                (matches!(
                    self,
                    Self::PlasmaMembrane
                        | Self::ActomyosinCortex
                        | Self::NucleusEnvelope
                        | Self::Nucleolus
                        | Self::ChromatinChromosomes
                        | Self::RoughEr
                        | Self::SmoothEr
                        | Self::GolgiApparatus
                        | Self::Mitochondrion
                        | Self::CentrosomeMicrotubules
                        | Self::Lysosome
                        | Self::Peroxisome
                        | Self::Endosome
                        | Self::MotorCargoVesicle
                        | Self::RibosomePolysome
                )) || matches!(
                    self,
                    Self::ApicalConoidPolarRings
                        | Self::RhoptriesMicronemesDenseGranules
                        | Self::InnerMembraneComplexGlideosome
                        | Self::ApicoplastFourMembranePlastid
                )
            }
            CellType::Erythrocyte => matches!(
                self,
                Self::PlasmaMembrane | Self::ActomyosinCortex | Self::MotorCargoVesicle
            ),
            CellType::Platelet => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::CentrosomeMicrotubules
                    | Self::Mitochondrion
                    | Self::MotorCargoVesicle
            ),
            CellType::Bacterium | CellType::Archaeon => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::CellWallPlasmodesmata
                    | Self::ChromatinChromosomes
                    | Self::RibosomePolysome
                    | Self::CiliaMetachronalKineties
            ),
            CellType::Cyanobacterium => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::CellWallPlasmodesmata
                    | Self::ChromatinChromosomes
                    | Self::RibosomePolysome
                    | Self::Chloroplast
            ),
            CellType::PlantGuardCell => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
                    | Self::CellWallPlasmodesmata
                    | Self::CentralVacuole
                    | Self::Chloroplast
            ),
            CellType::MarineDiatom => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Lysosome
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
                    | Self::Chloroplast
                    | Self::CentralVacuole
                    | Self::CellWallPlasmodesmata
                    | Self::LipidDropletErgosterol
            ),
            CellType::Dinoflagellate => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Lysosome
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
                    | Self::Chloroplast
                    | Self::CellWallPlasmodesmata
                    | Self::LipidDropletErgosterol
                    | Self::CiliaMetachronalKineties
            ),
            CellType::Euglena => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Lysosome
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
                    | Self::Chloroplast
                    | Self::PellicleAlveoliTrichocysts
                    | Self::ContractileVacuoleSpongiome
                    | Self::LipidDropletErgosterol
                    | Self::CiliaMetachronalKineties
            ),
            CellType::Spermatozoon => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::NucleusEnvelope
                    | Self::ChromatinChromosomes
                    | Self::Mitochondrion
                    | Self::GolgiApparatus
                    | Self::CentrosomeMicrotubules
                    | Self::CiliaMetachronalKineties
                    | Self::ActomyosinCortex
            ),
            CellType::Photoreceptor | CellType::InnerEarHairCell => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Lysosome
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
                    | Self::LipidDropletErgosterol
                    | Self::SynapticBoutonsVesicles
                    | Self::CiliaMetachronalKineties
            ),
            CellType::Cardiomyocyte
            | CellType::Hepatocyte
            | CellType::PancreaticBeta
            | CellType::Adipocyte
            | CellType::HumanOocyte
            | CellType::ReptileOvum => matches!(
                self,
                Self::PlasmaMembrane
                    | Self::ActomyosinCortex
                    | Self::NucleusEnvelope
                    | Self::Nucleolus
                    | Self::ChromatinChromosomes
                    | Self::RoughEr
                    | Self::SmoothEr
                    | Self::GolgiApparatus
                    | Self::Mitochondrion
                    | Self::CentrosomeMicrotubules
                    | Self::Lysosome
                    | Self::Peroxisome
                    | Self::Endosome
                    | Self::MotorCargoVesicle
                    | Self::RibosomePolysome
                    | Self::LipidDropletErgosterol
            ),
        }
    }

    pub fn label_for(self, cell_type: CellType) -> &'static str {
        match (self, cell_type) {
            (Self::PlasmaMembrane, CellType::ApicomplexanTachyzoite) => {
                "SAG1 GPI-Anchored Zoite Plasmalemma"
            }
            (Self::ActomyosinCortex, CellType::ApicomplexanTachyzoite) => {
                "TgMyoA-TgACT1 Glideosome & MORN1 Basal Ring"
            }
            (Self::NucleusEnvelope, CellType::ApicomplexanTachyzoite) => {
                "Haploid Nucleus (1C) & MORN1 Centrocone"
            }
            (Self::RoughEr, CellType::ApicomplexanTachyzoite) => {
                "Apical Nuclear-Face ER Exit Site & Perinuclear ER"
            }
            (Self::GolgiApparatus, CellType::ApicomplexanTachyzoite) => {
                "Single Polarized Apical Golgi Stack"
            }
            (Self::Mitochondrion, CellType::ApicomplexanTachyzoite) => {
                "Single Peripheral Tubular Lasso Mitochondrion"
            }
            (Self::CentrosomeMicrotubules, CellType::ApicomplexanTachyzoite) => {
                "22 Helical Subpellicular MTs & Centrocone Spindle"
            }
            (Self::Lysosome, CellType::ApicomplexanTachyzoite) => {
                "Acidocalcisomes (Ca2+ / Polyphosphate Stores)"
            }
            (Self::Endosome, CellType::ApicomplexanTachyzoite) => {
                "Plant-Like Vacuolar Compartment (PLV / VAC)"
            }
            (Self::MotorCargoVesicle, CellType::ApicomplexanTachyzoite) => {
                "Rab11A / TgSFA Secretory & IMC Delivery Vesicles"
            }
            (Self::PlasmaMembrane, CellType::CiliateParamecium) => {
                "Isopotential Somatic Plasmalemma (-28 mV)"
            }
            (Self::ActomyosinCortex, CellType::CiliateParamecium) => {
                "Infraciliature Epiplasm & Transverse Fission Ring"
            }
            (Self::NucleusEnvelope, CellType::CiliateParamecium) => {
                "Polyploid Somatic Macronucleus (~800n, Amitotic)"
            }
            (Self::Nucleolus, CellType::CiliateParamecium) => {
                "Multiple Macronuclear rDNA Nucleolar Bodies"
            }
            (Self::CentrosomeMicrotubules, CellType::CiliateParamecium) => {
                "Postoral Ribbons, Cortical & Intranuclear MTs"
            }
            (Self::Lysosome, CellType::CiliateParamecium) => {
                "Acidosomes & AcPase Digestive Lysosomes (pH ~3)"
            }
            (Self::Endosome, CellType::CiliateParamecium) => {
                "Parasomal Sacs & Sto4p Recycling Discoidal Vesicles"
            }
            (Self::MotorCargoVesicle, CellType::CiliateParamecium) => {
                "Cytoproct -> Cytopharynx Membrane Recycling Cargo"
            }
            (Self::ContractileVacuoleSpongiome, CellType::CiliateParamecium) => {
                "Twin Star Contractile Vacuoles & 7 Radial Canals"
            }
            (Self::FoodVacuolePhagosome, CellType::CiliateParamecium) => {
                "Cyclosis Digestive Vacuoles (DV-I -> DV-IV)"
            }
            (Self::TriuretCrystalInclusion, CellType::CiliateParamecium) => {
                "Posterior Birefringent Guanine/Purine Crystals"
            }
            (Self::PlasmaMembrane, CellType::MammalianNeuron) => {
                "Soma, Axolemma & Excitable Membrane (-70 mV)"
            }
            (Self::ActomyosinCortex, CellType::MammalianNeuron) => {
                "190 nm Periodic Axonal Actin-Spectrin Rings"
            }
            (Self::NucleusEnvelope, CellType::MammalianNeuron) => {
                "Euchromatic Neuronal Soma Nucleus"
            }
            (Self::Nucleolus, CellType::MammalianNeuron) => {
                "Prominent Owl's-Eye Central Nucleolus"
            }
            (Self::RoughEr, CellType::MammalianNeuron) => {
                "Nissl Bodies (Soma Rough ER, PAEZ-Excluded)"
            }
            (Self::SmoothEr, CellType::MammalianNeuron) => {
                "Axoplasmic & Somatodendritic Smooth Ca2+ ER"
            }
            (Self::GolgiApparatus, CellType::MammalianNeuron) => {
                "Soma Golgi Ribbon & Dendritic Golgi Outposts"
            }
            (Self::CentrosomeMicrotubules, CellType::MammalianNeuron) => {
                "Tau-Stabilized Axonal & Dendritic Neurotubules"
            }
            (Self::MotorCargoVesicle, CellType::MammalianNeuron) => {
                "Fast Axonal Transport (Kinesin-1 / Dynein)"
            }
            (Self::RibosomePolysome, CellType::MammalianNeuron) => {
                "Nissl Rosette & Spine Local-Translation Polysomes"
            }
            (Self::PlasmaMembrane, CellType::FungalBuddingYeast) => {
                "Ergosterol Plasma Membrane & Eisosomes"
            }
            (Self::PlasmaMembrane, CellType::ProtistAmoebaProteus) => {
                "Plasmalemma & Filamentous Glycocalyx Coat"
            }
            (Self::ActomyosinCortex, CellType::PlantParenchyma) => {
                "Cortical F-Actin Cyclosis & Preprophase Band"
            }
            (Self::ActomyosinCortex, CellType::FungalBuddingYeast) => {
                "Formin Actin Cables, Arp2/3 Patches & Neck Ring"
            }
            (Self::ActomyosinCortex, CellType::ProtistAmoebaProteus) => {
                "Uroid Myosin-II Contraction & Binary Fission Ring"
            }
            (Self::NucleusEnvelope, CellType::FungalBuddingYeast) => {
                "Closed-Mitosis Nuclear Envelope & NPCs"
            }
            (Self::NucleusEnvelope, CellType::ProtistAmoebaProteus) => {
                "Discoid Nucleus & Honeycomb Fibrous Lamina"
            }
            (Self::Nucleolus, CellType::FungalBuddingYeast) => {
                "Crescent Cap Nucleolus (rDNA Repeats)"
            }
            (Self::Nucleolus, CellType::ProtistAmoebaProteus) => {
                "Peripheral Cortical Sub-Lamina Nucleoli"
            }
            (Self::Mitochondrion, CellType::ProtistAmoebaProteus) => {
                "Tubular-Cristae Mitochondria (3.4e5 / cell)"
            }
            (Self::CentrosomeMicrotubules, CellType::PlantParenchyma) => {
                "Cortical Microtubules & Acentrosomal Spindle"
            }
            (Self::CentrosomeMicrotubules, CellType::FungalBuddingYeast) => {
                "Spindle Pole Bodies (SPBs) & Intranuclear/Astral MTs"
            }
            (Self::CentrosomeMicrotubules, CellType::ProtistAmoebaProteus) => {
                "Particulate MTOCs & Multipole Acentriolar Spindle"
            }
            (Self::GolgiApparatus, CellType::PlantParenchyma) => {
                "Dispersed Golgi Dictyosomes (Pectin Synthesis)"
            }
            (Self::GolgiApparatus, CellType::FungalBuddingYeast) => {
                "Unstacked Cisternal Yeast Golgi Puncta"
            }
            (Self::GolgiApparatus, CellType::ProtistAmoebaProteus) => {
                "Multiple Dictyosome-Like Golgi Stacks"
            }
            (Self::Lysosome, CellType::ProtistAmoebaProteus) => {
                "Digestive Phagolysosomal Hydrolase Vesicles"
            }
            (Self::MotorCargoVesicle, CellType::PlantParenchyma) => {
                "Myosin-XI Cyclosis & Phragmoplast Vesicles"
            }
            (Self::MotorCargoVesicle, CellType::FungalBuddingYeast) => {
                "Myo2p Polarized Sec4 Vesicles -> Bud Polarisome"
            }
            (Self::MotorCargoVesicle, CellType::ProtistAmoebaProteus) => {
                "Pinocytic & Fountain-Stream Endoplasmic Vesicles"
            }
            (Self::PlasmaMembrane, CellType::AnimalMeiosis) => {
                "Meiotic Gametocyte Plasmalemma (2n Tetrad -> 4 Haploid)"
            }
            (Self::ActomyosinCortex, CellType::AnimalMeiosis) => {
                "Meiosis I & Perpendicular Meiosis II Cleavage Rings"
            }
            (Self::NucleusEnvelope, CellType::AnimalMeiosis) => {
                "Germline Nucleus (Diploid 2n -> 4 Haploid 1n Nuclei)"
            }
            (Self::ChromatinChromosomes, CellType::AnimalMeiosis) => {
                "Homologous Bivalent Tetrads, Synaptonemal Complex & Chiasmata"
            }
            (Self::CentrosomeMicrotubules, CellType::AnimalMeiosis) => {
                "Meiosis I Spindle -> Perpendicular Meiosis II Twin Spindles"
            }
            (Self::Mitochondrion, CellType::AnimalMeiosis) => {
                "Maternal Mitochondria & Sperm Midpiece Nebenkern Sheath"
            }
            (Self::PlasmaMembrane, CellType::ImmuneLeukocyte) => {
                "Leukocyte Plasmalemma (Receptors, Veils & Synapse Pores)"
            }
            (Self::ActomyosinCortex, CellType::ImmuneLeukocyte) => {
                "Chemotactic F-Actin Cortex, Phagocytic Cup & Synapse Ring"
            }
            (Self::NucleusEnvelope, CellType::ImmuneLeukocyte) => {
                "Lineage-Polarized Leukocyte Nucleus (PMN / Monocyte / Clock-Face)"
            }
            (Self::ChromatinChromosomes, CellType::ImmuneLeukocyte) => {
                "V(D)J-Recombined / NETosis-Primed Chromatin & Chromatids"
            }
            (Self::RoughEr, CellType::ImmuneLeukocyte) => {
                "Secretory Rough ER Cisternae (IgG / Cytokine Biogenesis)"
            }
            (Self::GolgiApparatus, CellType::ImmuneLeukocyte) => {
                "Polarized Golgi Hof & Secretory Granule Maturation"
            }
            (Self::Lysosome, CellType::ImmuneLeukocyte) => {
                "MPO / Histamine / Perforin-Granzyme Effector Granules"
            }
            (Self::FoodVacuolePhagosome, CellType::ImmuneLeukocyte) => {
                "Opsonized Phagolysosomes & Microbial Digest Vacuoles"
            }
            (Self::MotorCargoVesicle, CellType::ImmuneLeukocyte) => {
                "Polarized Cytokine / IgG Secretory & Lytic Vesicles"
            }
            (Self::CentrosomeMicrotubules, CellType::ImmuneLeukocyte) => {
                "MTOC Centrosome (Immunological Synapse Polarizer & Spindle)"
            }
            (Self::PlasmaMembrane, CellType::Osteocyte) => {
                "Osteocyte Plasmalemma & Canalicular Dendritic Sheath"
            }
            (Self::ActomyosinCortex, CellType::Osteocyte) => {
                "Osteocytic Canalicular F-Actin Dendrites & Gap Junctions"
            }
            (Self::SmoothEr, CellType::Osteocyte) => {
                "Osteocytic Smooth ER Ca2+ Store (SOST / FGF23 Regulation)"
            }
            (Self::MotorCargoVesicle, CellType::Osteocyte) => {
                "Sclerostin / FGF23 Mechano-Secretory Vesicles"
            }
            (Self::PlasmaMembrane, CellType::SkeletalMyocyte) => {
                "Sarcolemma & Transverse T-Tubule Invaginations"
            }
            (Self::ActomyosinCortex, CellType::SkeletalMyocyte) => {
                "Sarcomeric Myofibrils (Actin Thin, Myosin Thick & Z-Discs)"
            }
            (Self::NucleusEnvelope, CellType::SkeletalMyocyte) => {
                "Multinucleate Subsarcolemmal Myonuclei"
            }
            (Self::SmoothEr, CellType::SkeletalMyocyte) => {
                "Sarcoplasmic Reticulum (Terminal Cisternae / Triad Ca2+ Store)"
            }
            (Self::Mitochondrion, CellType::SkeletalMyocyte) => {
                "Intermyofibrillar & Subsarcolemmal ATP Mitochondria"
            }
            (Self::PlasmaMembrane, CellType::IntestinalEnterocyte) => {
                "Enterocyte Brush-Border Apical & Basolateral Plasmalemma"
            }
            (Self::ActomyosinCortex, CellType::IntestinalEnterocyte) => {
                "Microvilli F-Actin Core, Terminal Web & Tight Junction Belt"
            }
            (Self::SmoothEr, CellType::IntestinalEnterocyte) => {
                "Apical Smooth ER (Triglyceride Re-esterification)"
            }
            (Self::LipidDropletErgosterol, CellType::IntestinalEnterocyte) => {
                "Nascent Chylomicrons & Absorbed Lipid Droplets"
            }
            (Self::Mitochondrion, CellType::IntestinalEnterocyte) => {
                "Apical & Basal ATP Mitochondria (Na+/K+-ATPase Fuel)"
            }
            (Self::PlasmaMembrane, CellType::AlveolarPneumocyte) => {
                "Alveolar Type I/II Blood-Air Epithelium & Surfactant Film"
            }
            (Self::ActomyosinCortex, CellType::AlveolarPneumocyte) => {
                "Alveolar Apical Microvilli, Tight Junctions & Elastin Matrix"
            }
            (Self::LipidDropletErgosterol, CellType::AlveolarPneumocyte) => {
                "Lamellar Bodies (DPPC Surfactant Phospholipid Stores)"
            }
            (Self::MotorCargoVesicle, CellType::AlveolarPneumocyte) => {
                "Tubular Myelin Exocytosis & O2/CO2 Exchange Flux"
            }
            (Self::PlasmaMembrane, CellType::CnidarianCnidocyte) => {
                "Cnidocyte Plasmalemma, Cnidocil & Stereovilli Collar"
            }
            (Self::ActomyosinCortex, CellType::CnidarianCnidocyte) => {
                "Minicollagen Nematocyst Wall, Stylets & Harpoon Tubule"
            }
            (Self::GolgiApparatus, CellType::CnidarianCnidocyte) => {
                "Cnidocyst-Biogenesis Golgi Apparatus"
            }
            (Self::MotorCargoVesicle, CellType::CnidarianCnidocyte) => {
                "Neurotoxin / Actinoporin Venom & Ca2+ Trigger Sparks"
            }
            (Self::PlasmaMembrane, CellType::Erythrocyte) => {
                "Biconcave Band-3 / Glycophorin-A Plasmalemma"
            }
            (Self::ActomyosinCortex, CellType::Erythrocyte) => {
                "Spectrin-Ankyrin-Actin Hexagonal Submembrane Mesh"
            }
            (Self::MotorCargoVesicle, CellType::Erythrocyte) => {
                "Hemoglobin Tetramers (HbA) & O2/CO2 Gas Flux"
            }
            (Self::LipidDropletErgosterol, CellType::Photoreceptor) => {
                "Stacked Rhodopsin Outer-Segment Membranous Discs"
            }
            (Self::CiliaMetachronalKineties, CellType::Photoreceptor) => {
                "9+0 Connecting Cilium & Basal Body Axoneme"
            }
            (Self::Mitochondrion, CellType::Photoreceptor) => {
                "Ellipsoid Mitochondria Pack (Phototransduction ATP)"
            }
            (Self::PlasmaMembrane, CellType::Photoreceptor) => {
                "Rod Outer/Inner Segment & Spherule Plasmalemma"
            }
            (Self::SynapticBoutonsVesicles, CellType::Photoreceptor | CellType::InnerEarHairCell) => {
                "RIBEYE Basal Synaptic Ribbon & Glutamate Vesicles"
            }
            (Self::ActomyosinCortex, CellType::Cardiomyocyte) => {
                "Sarcomeric Myofibrils & Desmosomal Intercalated Discs"
            }
            (Self::SmoothEr, CellType::Cardiomyocyte) => {
                "Sarcoplasmic Reticulum & T-Tubule Ca2+ Dyads"
            }
            (Self::Mitochondrion, CellType::Cardiomyocyte) => {
                "Subsarcolemmal & Intermyofibrillar Heart Mitochondria (~35% Vol)"
            }
            (Self::LipidDropletErgosterol, CellType::Cardiomyocyte | CellType::Hepatocyte | CellType::PancreaticBeta | CellType::SkeletalMyocyte | CellType::Osteocyte | CellType::InnerEarHairCell) => {
                "Triacylglycerol (TAG) Energy Lipid Droplets"
            }
            (Self::CiliaMetachronalKineties, CellType::Spermatozoon) => {
                "9+2 Axonemal Propulsive Flagellum & Fibrous Sheath"
            }
            (Self::GolgiApparatus, CellType::Spermatozoon) => {
                "Acrosomal Cap (Modified Hydrolytic Golgi Vesicle)"
            }
            (Self::Mitochondrion, CellType::Spermatozoon) => {
                "Helical Midpiece Mitochondrial Sheath (Gyres)"
            }
            (Self::CiliaMetachronalKineties, CellType::InnerEarHairCell) => {
                "9+2 Kinocilium Axoneme (Polarity Guide)"
            }
            (Self::ActomyosinCortex, CellType::InnerEarHairCell) => {
                "Staircase F-Actin Stereocilia, Cuticular Plate & Tip Links"
            }
            (Self::ActomyosinCortex, CellType::Platelet) => {
                "GPIIb/IIIa Activation Cortex & Clotting Filopodia"
            }
            (Self::CentrosomeMicrotubules, CellType::Platelet) => {
                "Marginal Coiled Microtubule Ring (Discoid Maintenance)"
            }
            (Self::MotorCargoVesicle, CellType::Platelet) => {
                "Open Canalicular System & Alpha / Dense (delta) Granules"
            }
            (Self::SmoothEr, CellType::Hepatocyte) => {
                "Detoxifying CYP450 Smooth ER & Glucose-6-Phosphatase"
            }
            (Self::ActomyosinCortex, CellType::Hepatocyte) => {
                "Bile Canaliculus Microvilli, ZO-1 Belts & Glycogen Rosettes"
            }
            (Self::Peroxisome, CellType::Hepatocyte) => {
                "Urate-Oxidase Crystalline-Core Peroxisomes (H2O2)"
            }
            (Self::CentralVacuole, CellType::PlantGuardCell) => {
                "Turgor-Gated Guard-Cell Vacuole (Pore Opening Drive)"
            }
            (Self::CellWallPlasmodesmata, CellType::PlantGuardCell) => {
                "Radial Cellulose Microfibril Wall & Ventral Stomatal Lip"
            }
            (Self::PlasmaMembrane, CellType::PancreaticBeta) => {
                "K_ATP / Cav1.2 Glucose-Sensing Beta-Cell Plasmalemma"
            }
            (Self::Endosome, CellType::PancreaticBeta) => {
                "Docked Secretory Granules & Endocytic Recycling"
            }
            (Self::MotorCargoVesicle, CellType::PancreaticBeta) => {
                "Dense-Core Zinc-Insulin Hexamer Secretory Granules"
            }
            (Self::CiliaMetachronalKineties, CellType::Dinoflagellate | CellType::Euglena) => {
                "9+2 Emergent Flagella & Paraflagellar Motor Complex"
            }
            (Self::CiliaMetachronalKineties, CellType::Bacterium) => {
                "Rotary Flagellar Motor (MS/C & L/P Stator Rings)"
            }
            (Self::CiliaMetachronalKineties, CellType::Archaeon) => {
                "ATP-Driven Rotary Archaellum (Type IV Pilus Homolog)"
            }
            (Self::LipidDropletErgosterol, CellType::Adipocyte) => {
                "Perilipin-Coated Unilocular / Multilocular TAG Droplets"
            }
            (Self::Mitochondrion, CellType::Adipocyte) => {
                "UCP1 Thermogenic Mitochondria (Uncoupled Heat Production)"
            }
            (Self::ChromatinChromosomes, CellType::Bacterium | CellType::Cyanobacterium) => {
                "Supercoiled Circular Nucleoid DNA & Plasmids (No Nucleus)"
            }
            (Self::ChromatinChromosomes, CellType::Archaeon) => {
                "Histone-Bound Circular Archaeal Chromosome (No Nucleus)"
            }
            (Self::RibosomePolysome, CellType::Bacterium | CellType::Cyanobacterium | CellType::Archaeon) => {
                "70S Prokaryotic Ribosomes (30S + 50S)"
            }
            (Self::PlasmaMembrane, CellType::Bacterium) => {
                "Cytoplasmic Phospholipid Bilayer (PMF / ATP Synthase)"
            }
            (Self::PlasmaMembrane, CellType::Archaeon) => {
                "Branched Ether Tetraether Lipid Monolayer & Bacteriorhodopsin"
            }
            (Self::CellWallPlasmodesmata, CellType::Bacterium) => {
                "Peptidoglycan Murein Sacculus & Outer LPS Envelope"
            }
            (Self::CellWallPlasmodesmata, CellType::Cyanobacterium) => {
                "Gram-Negative Peptidoglycan Wall & Mucilaginous Sheath"
            }
            (Self::CellWallPlasmodesmata, CellType::Archaeon) => {
                "Hexagonal Crystalline S-Layer Glycoprotein Shell"
            }
            (Self::Chloroplast, CellType::Cyanobacterium) => {
                "Concentric Photosynthetic Thylakoids, Phycobilisomes & Carboxysomes"
            }
            (Self::CellWallPlasmodesmata, CellType::MarineDiatom) => {
                "Opaline Silica Frustule (Epitheca, Hypotheca & Areolae)"
            }
            (Self::Chloroplast, CellType::MarineDiatom) => {
                "Golden-Brown Fucoxanthin / Chlorophyll-a/c Plastids"
            }
            (Self::LipidDropletErgosterol, CellType::MarineDiatom) => {
                "Chrysolaminarin Vacuoles & Buoyancy Lipid Droplets"
            }
            (Self::CellWallPlasmodesmata, CellType::Dinoflagellate) => {
                "Kofoid Cellulosic Thecal Armor Plates & Cingulum Groove"
            }
            (Self::ChromatinChromosomes, CellType::Dinoflagellate) => {
                "Condensed Liquid-Crystalline Dinokaryon Chromosomes"
            }
            (Self::Chloroplast, CellType::Dinoflagellate) => {
                "Peridinin Golden-Brown Triple-Envelope Plastids"
            }
            (Self::LipidDropletErgosterol, CellType::Dinoflagellate) => {
                "Lipid & Bioluminescent Scintillon Storage Bodies"
            }
            (Self::PellicleAlveoliTrichocysts, CellType::Euglena) => {
                "Helical Proteinaceous Pellicle Strips & Subpellicular MTs"
            }
            (Self::ContractileVacuoleSpongiome, CellType::Euglena) => {
                "Anterior Reservoir Contractile Vacuole (Osmoregulation)"
            }
            (Self::LipidDropletErgosterol, CellType::Euglena) => {
                "Paramylon (Beta-1,3-Glucan) Ring Granules"
            }
            (Self::MotorCargoVesicle, CellType::Dinoflagellate) => {
                "Electric-Blue Luciferin Bioluminescent Scintillons"
            }
            (Self::ActomyosinCortex, CellType::HumanOocyte) => {
                "Docked Cortical Granules & ZP1-ZP3 Perivitelline Cortex"
            }
            (Self::LipidDropletErgosterol, CellType::HumanOocyte) => {
                "Zona Pellucida Glycoprotein Coat & Nutrient Yolk Vesicles"
            }
            (Self::Mitochondrion, CellType::HumanOocyte) => {
                "Maternal Mitochondrial Cloud (~100,000+ mtDNA Copies)"
            }
            (Self::LipidDropletErgosterol, CellType::ReptileOvum) => {
                "Macrolecithal Lipovitellin Yolk Mass & White Latebra Core"
            }
            (Self::PlasmaMembrane, CellType::ReptileOvum) => {
                "Vitelline Envelope & Apical Cytoplasmic Blastodisc"
            }
            _ => self.label(),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::PlasmaMembrane => "Plasma Membrane (Phospholipid Bilayer)",
            Self::ActomyosinCortex => "Actomyosin Cortex & Contractile Ring",
            Self::NucleusEnvelope => "Nuclear Envelope & Pore Complexes (NPCs)",
            Self::Nucleolus => "Nucleolus (rRNA Fibrillar Core)",
            Self::ChromatinChromosomes => "Chromatin / Sister Chromatids & Kinetochores",
            Self::RoughEr => "Rough Endoplasmic Reticulum (Sec61 Sheets)",
            Self::SmoothEr => "Smooth / Cortical ER (pmaER & tubER)",
            Self::GolgiApparatus => "Golgi Apparatus (Cis-Medial-Trans Ribbon)",
            Self::Mitochondrion => "Mitochondria (OXPHOS Cristae Network)",
            Self::CentrosomeMicrotubules => "Centrosomes (MTOC) & Microtubule Spindle",
            Self::Lysosome => "Lysosomes (Acidic pH 4.7 Hydrolase Lumens)",
            Self::Peroxisome => "Peroxisomes (Catalase Beta-Oxidation)",
            Self::Endosome => "Endosomes (Sorting & Multivesicular Bodies)",
            Self::MotorCargoVesicle => "Kinesin-1 / Dynein Motor Transport Vesicles",
            Self::RibosomePolysome => "80S Ribosomes & Cytosolic Polysomes",
            Self::CellWallPlasmodesmata => "Primary Cellulose Cell Wall & Plasmodesmata",
            Self::CentralVacuole => "Central Lytic Vacuole & Tonoplast (68% Vol)",
            Self::Chloroplast => "Chloroplasts & Stacked Thylakoid Grana (25.4%)",
            Self::PhragmoplastCellPlate => "Phragmoplast & Centrifugal Cell Plate",
            Self::FungalCellWallBudScars => "Beta-Glucan/Mannan Wall & Chitin Bud Scars",
            Self::SeptinNeckPrimarySeptum => "Septin Hourglass Collar & Chitin Primary Septum",
            Self::FungalVacuole => "Fungal Lytic/Polyphosphate Vacuole (3-14% Vol)",
            Self::LipidDropletErgosterol => "Ergosterol & Triacylglycerol Lipid Droplets",
            Self::ContractileVacuoleSpongiome => "Contractile Vacuole & Spongiome (Osmoregulation)",
            Self::FoodVacuolePhagosome => "Holozoic Food Vacuoles (Engulfed Prey Phagosomes)",
            Self::EctoplasmGelHyalineCap => "Ectoplasm F-Actin Gel, Uroid & Hyaline Caps",
            Self::TriuretCrystalInclusion => "Bipyramidal Triuret / Guanine Crystals",
            Self::DendritesAndSpines => "Branched Dendritic Arbor & Postsynaptic Spines",
            Self::AxonInitialSegmentRanvier => "Axon Initial Segment (AIS) & Nodes of Ranvier",
            Self::MyelinInternodeSheath => "Multilamellar Myelin Internode Sheaths",
            Self::SynapticBoutonsVesicles => "Presynaptic Boutons & 40 nm Synaptic Vesicles",
            Self::CiliaMetachronalKineties => "Metachronal Cilia (~4,000) & Basal-Body Kineties",
            Self::PellicleAlveoliTrichocysts => "Alveolate Pellicle & Docked Spindle Trichocysts",
            Self::OralGrooveCytopharynxCytoproct => "Oral Groove, Buccal Cytopharynx & Cytoproct",
            Self::GermlineMicronucleus => "Diploid Germline Micronucleus (2n, Closed Mitosis)",
            Self::ApicalConoidPolarRings => "Extrusible 14-Fiber Conoid & Apical Polar Ring",
            Self::RhoptriesMicronemesDenseGranules => "Clubbed Rhoptries, Micronemes & Dense Granules",
            Self::InnerMembraneComplexGlideosome => "Inner Membrane Complex (IMC) & Endodyogeny Buds",
            Self::ApicoplastFourMembranePlastid => "Apicoplast (4-Membrane Non-Photosynthetic Plastid)",
        }
    }

    pub fn color_rationale(self) -> &'static str {
        match self {
            Self::PlasmaMembrane => "Translucent Sky-Cerulean (#5FA8C9) marks the semipermeable lipid bilayer / SAG1 plasmalemma.",
            Self::ActomyosinCortex => "Muted Crimson-Rose (#C8526B) highlights cortical rings, TgMyoA-TgACT1 glideosome, and MORN1 basal rings.",
            Self::NucleusEnvelope => "Slate Periwinkle (#6D76B8) distinguishes the porous double-membrane nucleus and MORN1 centrocone.",
            Self::Nucleolus => "Dusty Plum-Orchid (#9E7BB5) marks granular fibrillar rRNA synthesis.",
            Self::ChromatinChromosomes => "Rich Violet-Rose (#B96DA8) with Warm Ochre kinetochores (#D6B25E) provides chromosomal contrast.",
            Self::RoughEr => "Deep Sea-Teal (#2E7D82) marks Sec61 cisternae, Nissl bodies & apical ER exit sites.",
            Self::SmoothEr => "Soft Sage-Aqua (#529E96) marks tubular smooth Ca2+ & cortical ER.",
            Self::GolgiApparatus => "Burnished Ochre-Gold (#C9923F) marks curved cis-medial-trans Golgi cisternae.",
            Self::Mitochondrion => "Terracotta-Rust (#B85D3B) marks respiratory cristae & tubular lasso mitochondria.",
            Self::CentrosomeMicrotubules => "Botanical Sage-Mint (#5E9E75) marks 22 subpellicular MTs, MTOCs & spindle fibers.",
            Self::Lysosome => "Burgundy-Coral (#B5494D) marks acidic lysosomes, acidosomes & apicomplexan acidocalcisomes.",
            Self::Peroxisome => "Eucalyptus-Teal (#3B8C74) marks oxidative catalase microbodies.",
            Self::Endosome => "Muted Lavender-Slate (#8B6DA8) marks sorting endosomes & the apicomplexan PLV/VAC.",
            Self::MotorCargoVesicle => "Soft Amber-Buff (#D4A24C) & Steel Blue mark active motor transport vesicles.",
            Self::RibosomePolysome => "Warm Straw-Buff (#D9C97E) marks cytosolic 80S polysome rosettes.",
            Self::CellWallPlasmodesmata => "Cellulose Moss-Olive (#6F8F48) marks plant beta-1,4-glucan walls & plasmodesmata.",
            Self::CentralVacuole => "Clear Aqueous-Blue (#4D8FB3) marks the turgor-maintaining central vacuole.",
            Self::Chloroplast => "Deep Botanical Chlorophyll (#367D4B) marks photosynthetic plastids & thylakoid grana.",
            Self::PhragmoplastCellPlate => "Callose Chartreuse (#8AA84D) marks the expanding plant cell plate.",
            Self::FungalCellWallBudScars => "Glucan Warm-Taupe (#A37649) marks the 70 nm yeast wall & chitin crater scars.",
            Self::SeptinNeckPrimarySeptum => "Dusty Rose-Mauve (#B85B83) marks the Cdc3/10/11/12 septin collar & primary septum.",
            Self::FungalVacuole => "Cool Lagoon-Teal (#3E8E9E) marks the acidic yeast vacuole.",
            Self::LipidDropletErgosterol => "Creamy Sand-Gold (#D1A773) marks neutral ergosterol-ester & TAG lipid droplets.",
            Self::ContractileVacuoleSpongiome => "Clear Mist-Aqua (#79B8C9) marks Amoeba & Paramecium star contractile vacuoles.",
            Self::FoodVacuolePhagosome => "Umber-Amber (#AD5E36) marks holozoic phagosomes & cyclosis digestive vacuoles.",
            Self::EctoplasmGelHyalineCap => "Sheer Rose-Quartz (#C48B96) distinguishes stiff ectoplasm gel & hyaline caps.",
            Self::TriuretCrystalInclusion => "Pearlescent Quartz-Gray (#CBD4DF) marks birefringent triuret & posterior guanine crystals.",
            Self::DendritesAndSpines => "Cool Slate-Indigo (#7582B8) highlights tapering branched dendrites & mushroom spines.",
            Self::AxonInitialSegmentRanvier => "Copper-Amber (#C97A42) marks Nav1.6/Ankyrin-G AIS collars & Nodes of Ranvier.",
            Self::MyelinInternodeSheath => "Glistening Pearl-Ice (#A4C8DB) marks multilamellar insulating myelin internodes.",
            Self::SynapticBoutonsVesicles => "Soft Celadon-Green (#5BA37A) marks presynaptic boutons & ~40 nm synaptic vesicles.",
            Self::CiliaMetachronalKineties => "Fine Seafoam-Jade (#58A68C) highlights ~4,000 metachronal 9+2 cilia.",
            Self::PellicleAlveoliTrichocysts => "Muted Dusty-Rose (#B86B92) marks alveolar pellicle & docked spindle trichocysts.",
            Self::OralGrooveCytopharynxCytoproct => "Warm Mustard-Ochre (#C29B40) marks the ventral oral groove, cytopharynx & cytoproct.",
            Self::GermlineMicronucleus => "Muted Iris-Violet (#8A78B8) distinguishes the 2n diploid micronucleus.",
            Self::ApicalConoidPolarRings => "Teal-Cyan (#3D9EB3) marks the 14-fiber spiral tubulin conoid & Apical Polar Ring.",
            Self::RhoptriesMicronemesDenseGranules => "Dusty Carmine-Rose (#BD5E70) highlights clubbed rhoptries, micronemes & dense granules.",
            Self::InnerMembraneComplexGlideosome => "Muted Mulberry-Orchid (#9A4C9E) marks sutured IMC plates & internal daughter buds.",
            Self::ApicoplastFourMembranePlastid => "Olive-Pistachio (#8FA858) distinguishes the 4-membrane apicoplast.",
        }
    }

    pub fn rgba_u8(self) -> [u8; 4] {
        match self {
            Self::PlasmaMembrane => [0x5F, 0xA8, 0xC9, 0x34],
            Self::ActomyosinCortex => [0xC8, 0x52, 0x6B, 0xD8],
            Self::NucleusEnvelope => [0x6D, 0x76, 0xB8, 0x90],
            Self::Nucleolus => [0x9E, 0x7B, 0xB5, 0xEE],
            Self::ChromatinChromosomes => [0xB9, 0x6D, 0xA8, 0xFF],
            Self::RoughEr => [0x2E, 0x7D, 0x82, 0xEE],
            Self::SmoothEr => [0x52, 0x9E, 0x96, 0xE6],
            Self::GolgiApparatus => [0xC9, 0x92, 0x3F, 0xF4],
            Self::Mitochondrion => [0xB8, 0x5D, 0x3B, 0xF8],
            Self::CentrosomeMicrotubules => [0x5E, 0x9E, 0x75, 0xDC],
            Self::Lysosome => [0xB5, 0x49, 0x4D, 0xF0],
            Self::Peroxisome => [0x3B, 0x8C, 0x74, 0xF0],
            Self::Endosome => [0x8B, 0x6D, 0xA8, 0xEB],
            Self::MotorCargoVesicle => [0xD4, 0xA2, 0x4C, 0xFF],
            Self::RibosomePolysome => [0xD9, 0xC9, 0x7E, 0xFF],
            Self::CellWallPlasmodesmata => [0x6F, 0x8F, 0x48, 0x58],
            Self::CentralVacuole => [0x4D, 0x8F, 0xB3, 0x32],
            Self::Chloroplast => [0x36, 0x7D, 0x4B, 0xFA],
            Self::PhragmoplastCellPlate => [0x8A, 0xA8, 0x4D, 0xD8],
            Self::FungalCellWallBudScars => [0xA3, 0x76, 0x49, 0x54],
            Self::SeptinNeckPrimarySeptum => [0xB8, 0x5B, 0x83, 0xF0],
            Self::FungalVacuole => [0x3E, 0x8E, 0x9E, 0x52],
            Self::LipidDropletErgosterol => [0xD1, 0xA7, 0x73, 0xFA],
            Self::ContractileVacuoleSpongiome => [0x79, 0xB8, 0xC9, 0x68],
            Self::FoodVacuolePhagosome => [0xAD, 0x5E, 0x36, 0x58],
            Self::EctoplasmGelHyalineCap => [0xC4, 0x8B, 0x96, 0x2E],
            Self::TriuretCrystalInclusion => [0xCB, 0xD4, 0xDF, 0xFA],
            Self::DendritesAndSpines => [0x75, 0x82, 0xB8, 0xEC],
            Self::AxonInitialSegmentRanvier => [0xC9, 0x7A, 0x42, 0xF2],
            Self::MyelinInternodeSheath => [0xA4, 0xC8, 0xDB, 0x62],
            Self::SynapticBoutonsVesicles => [0x5B, 0xA3, 0x7A, 0xF4],
            Self::CiliaMetachronalKineties => [0x58, 0xA6, 0x8C, 0xEC],
            Self::PellicleAlveoliTrichocysts => [0xB8, 0x6B, 0x92, 0xC8],
            Self::OralGrooveCytopharynxCytoproct => [0xC2, 0x9B, 0x40, 0xDC],
            Self::GermlineMicronucleus => [0x8A, 0x78, 0xB8, 0xF2],
            Self::ApicalConoidPolarRings => [0x3D, 0x9E, 0xB3, 0xF6],
            Self::RhoptriesMicronemesDenseGranules => [0xBD, 0x5E, 0x70, 0xF0],
            Self::InnerMembraneComplexGlideosome => [0x9A, 0x4C, 0x9E, 0x68],
            Self::ApicoplastFourMembranePlastid => [0x8F, 0xA8, 0x58, 0xF4],
        }
    }

    pub fn rgba_f32(self) -> [f32; 4] {
        let [r, g, b, a] = self.rgba_u8();
        [
            r as f32 / 255.0,
            g as f32 / 255.0,
            b as f32 / 255.0,
            a as f32 / 255.0,
        ]
    }

    pub fn hex_rgb(self) -> &'static str {
        match self {
            Self::PlasmaMembrane => "#5FA8C9",
            Self::ActomyosinCortex => "#C8526B",
            Self::NucleusEnvelope => "#6D76B8",
            Self::Nucleolus => "#9E7BB5",
            Self::ChromatinChromosomes => "#B96DA8",
            Self::RoughEr => "#2E7D82",
            Self::SmoothEr => "#529E96",
            Self::GolgiApparatus => "#C9923F",
            Self::Mitochondrion => "#B85D3B",
            Self::CentrosomeMicrotubules => "#5E9E75",
            Self::Lysosome => "#B5494D",
            Self::Peroxisome => "#3B8C74",
            Self::Endosome => "#8B6DA8",
            Self::MotorCargoVesicle => "#D4A24C",
            Self::RibosomePolysome => "#D9C97E",
            Self::CellWallPlasmodesmata => "#6F8F48",
            Self::CentralVacuole => "#4D8FB3",
            Self::Chloroplast => "#367D4B",
            Self::PhragmoplastCellPlate => "#8AA84D",
            Self::FungalCellWallBudScars => "#A37649",
            Self::SeptinNeckPrimarySeptum => "#B85B83",
            Self::FungalVacuole => "#3E8E9E",
            Self::LipidDropletErgosterol => "#D1A773",
            Self::ContractileVacuoleSpongiome => "#79B8C9",
            Self::FoodVacuolePhagosome => "#AD5E36",
            Self::EctoplasmGelHyalineCap => "#C48B96",
            Self::TriuretCrystalInclusion => "#CBD4DF",
            Self::DendritesAndSpines => "#7582B8",
            Self::AxonInitialSegmentRanvier => "#C97A42",
            Self::MyelinInternodeSheath => "#A4C8DB",
            Self::SynapticBoutonsVesicles => "#5BA37A",
            Self::CiliaMetachronalKineties => "#58A68C",
            Self::PellicleAlveoliTrichocysts => "#B86B92",
            Self::OralGrooveCytopharynxCytoproct => "#C29B40",
            Self::GermlineMicronucleus => "#8A78B8",
            Self::ApicalConoidPolarRings => "#3D9EB3",
            Self::RhoptriesMicronemesDenseGranules => "#BD5E70",
            Self::InnerMembraneComplexGlideosome => "#9A4C9E",
            Self::ApicoplastFourMembranePlastid => "#8FA858",
        }
    }
}
