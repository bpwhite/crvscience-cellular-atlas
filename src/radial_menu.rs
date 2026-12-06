use crate::palette::{CellType, ImmuneCellSubtype};
use egui::{Align2, Color32, CornerRadius, FontId, Id, Order, Pos2, Rect, RichText, Sense, Stroke, Vec2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellRadialAction {
    None,
    Close,
    SelectCell(CellType),
    OpenImmuneTree,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolsRadialAction {
    None,
    Close,
    OpenCodex,
    OpenTour,
    OpenLabs,
    OpenQuiz,
    OpenCompare,
    ToggleStainCut,
    ToggleInspector,
    OpenAbout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadialCategory {
    CoreAndProtists,
    HumanOrgans,
    BloodAndSensory,
    MicrobesAndPlant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RadialAtlasView {
    #[default]
    Overview,
    Category(RadialCategory),
}

impl RadialCategory {
    pub const ALL: [RadialCategory; 4] = [
        Self::CoreAndProtists,
        Self::HumanOrgans,
        Self::BloodAndSensory,
        Self::MicrobesAndPlant,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::CoreAndProtists => "Core & Protists",
            Self::HumanOrgans => "Human Organs",
            Self::BloodAndSensory => "Blood & Sensory",
            Self::MicrobesAndPlant => "Microbes & Plant",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Self::CoreAndProtists => "Eukaryotes & Protists",
            Self::HumanOrgans => "Tissue & Metabolic",
            Self::BloodAndSensory => "Immune, Blood & Neural",
            Self::MicrobesAndPlant => "Prokaryotes, Flora & Algae",
        }
    }

    pub fn accent(self) -> Color32 {
        match self {
            Self::CoreAndProtists => Color32::from_rgb(138, 214, 255),
            Self::HumanOrgans => Color32::from_rgb(255, 194, 108),
            Self::BloodAndSensory => Color32::from_rgb(255, 128, 152),
            Self::MicrobesAndPlant => Color32::from_rgb(120, 240, 158),
        }
    }

    pub fn lineages(self) -> &'static [CellType] {
        match self {
            Self::CoreAndProtists => &[
                CellType::AnimalSomatic,
                CellType::AnimalMeiosis,
                CellType::ReptileOvum,
                CellType::FungalBuddingYeast,
                CellType::ProtistAmoebaProteus,
                CellType::CiliateParamecium,
                CellType::CnidarianCnidocyte,
                CellType::ApicomplexanTachyzoite,
            ],
            Self::HumanOrgans => &[
                CellType::Hepatocyte,
                CellType::PancreaticBeta,
                CellType::Cardiomyocyte,
                CellType::SkeletalMyocyte,
                CellType::IntestinalEnterocyte,
                CellType::AlveolarPneumocyte,
                CellType::Osteocyte,
                CellType::Adipocyte,
            ],
            Self::BloodAndSensory => &[
                CellType::ImmuneLeukocyte,
                CellType::Erythrocyte,
                CellType::Platelet,
                CellType::MammalianNeuron,
                CellType::Photoreceptor,
                CellType::InnerEarHairCell,
                CellType::Spermatozoon,
                CellType::HumanOocyte,
            ],
            Self::MicrobesAndPlant => &[
                CellType::Bacterium,
                CellType::Cyanobacterium,
                CellType::Archaeon,
                CellType::PlantParenchyma,
                CellType::PlantGuardCell,
                CellType::MarineDiatom,
                CellType::Dinoflagellate,
                CellType::Euglena,
            ],
        }
    }

    pub fn contains(self, ct: CellType) -> bool {
        self.lineages().contains(&ct)
    }
}

pub const OVERVIEW_QUICK_LINEAGES: [CellType; 8] = [
    CellType::AnimalSomatic,
    CellType::MammalianNeuron,
    CellType::ImmuneLeukocyte,
    CellType::PlantParenchyma,
    CellType::Erythrocyte,
    CellType::Bacterium,
    CellType::Photoreceptor,
    CellType::Spermatozoon,
];

fn cell_accent_color(ct: CellType) -> Color32 {
    match ct {
        CellType::AnimalSomatic => Color32::from_rgb(245, 132, 154),
        CellType::AnimalMeiosis => Color32::from_rgb(220, 148, 255),
        CellType::MammalianNeuron => Color32::from_rgb(104, 218, 248),
        CellType::ImmuneLeukocyte => Color32::from_rgb(108, 236, 188),
        CellType::PlantParenchyma => Color32::from_rgb(122, 228, 128),
        CellType::FungalBuddingYeast => Color32::from_rgb(245, 198, 118),
        CellType::ProtistAmoebaProteus => Color32::from_rgb(134, 202, 255),
        CellType::CiliateParamecium => Color32::from_rgb(106, 238, 224),
        CellType::Erythrocyte => Color32::from_rgb(246, 92, 102),
        CellType::Osteocyte => Color32::from_rgb(84, 224, 232),
        CellType::SkeletalMyocyte => Color32::from_rgb(248, 112, 116),
        CellType::IntestinalEnterocyte => Color32::from_rgb(252, 190, 104),
        CellType::AlveolarPneumocyte => Color32::from_rgb(124, 208, 255),
        CellType::CnidarianCnidocyte => Color32::from_rgb(98, 242, 224),
        CellType::ApicomplexanTachyzoite => Color32::from_rgb(198, 166, 255),
        CellType::Photoreceptor => Color32::from_rgb(184, 144, 255),
        CellType::Cardiomyocyte => Color32::from_rgb(252, 114, 136),
        CellType::Spermatozoon => Color32::from_rgb(132, 226, 255),
        CellType::Hepatocyte => Color32::from_rgb(224, 154, 102),
        CellType::PancreaticBeta => Color32::from_rgb(248, 206, 104),
        CellType::InnerEarHairCell => Color32::from_rgb(112, 236, 196),
        CellType::Adipocyte => Color32::from_rgb(252, 218, 112),
        CellType::Platelet => Color32::from_rgb(182, 168, 248),
        CellType::Bacterium => Color32::from_rgb(126, 234, 120),
        CellType::Cyanobacterium => Color32::from_rgb(72, 228, 192),
        CellType::Archaeon => Color32::from_rgb(252, 148, 92),
        CellType::PlantGuardCell => Color32::from_rgb(142, 236, 118),
        CellType::MarineDiatom => Color32::from_rgb(148, 228, 242),
        CellType::Dinoflagellate => Color32::from_rgb(104, 196, 255),
        CellType::Euglena => Color32::from_rgb(136, 238, 128),
        CellType::HumanOocyte => Color32::from_rgb(255, 166, 206),
        CellType::ReptileOvum => Color32::from_rgb(252, 204, 84),
    }
}

/// Draws a procedural silhouette icon representing the specific cell lineage inside a circular badge.
pub fn paint_cell_icon(painter: &egui::Painter, center: Pos2, r: f32, ct: CellType, accent: Color32) {
    let fill_soft = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 74);
    let edge = Stroke::new(2.0_f32, accent);
    let inner_col = Color32::from_rgb(154, 164, 238);

    match ct {
        CellType::AnimalSomatic => {
            painter.circle_filled(center, r * 0.76, fill_soft);
            painter.circle_stroke(center, r * 0.76, edge);
            painter.circle_filled(center + Vec2::new(-r * 0.10, 0.0), r * 0.28, inner_col);
            painter.circle_filled(center + Vec2::new(r * 0.30, -r * 0.16), r * 0.11, Color32::from_rgb(245, 114, 92));
        }
        CellType::AnimalMeiosis => {
            painter.circle_filled(center + Vec2::new(-r * 0.25, 0.0), r * 0.46, fill_soft);
            painter.circle_stroke(center + Vec2::new(-r * 0.25, 0.0), r * 0.46, edge);
            painter.circle_filled(center + Vec2::new(r * 0.25, 0.0), r * 0.46, fill_soft);
            painter.circle_stroke(center + Vec2::new(r * 0.25, 0.0), r * 0.46, edge);
            painter.line_segment(
                [center + Vec2::new(-r * 0.12, -r * 0.18), center + Vec2::new(r * 0.12, r * 0.18)],
                Stroke::new(2.0_f32, Color32::from_rgb(248, 224, 132)),
            );
            painter.line_segment(
                [center + Vec2::new(-r * 0.12, r * 0.18), center + Vec2::new(r * 0.12, -r * 0.18)],
                Stroke::new(2.0_f32, Color32::from_rgb(132, 228, 248)),
            );
        }
        CellType::MammalianNeuron => {
            let soma = center + Vec2::new(-r * 0.15, 0.0);
            painter.circle_filled(soma, r * 0.34, fill_soft);
            painter.circle_stroke(soma, r * 0.34, edge);
            painter.line_segment([soma + Vec2::new(r * 0.34, 0.0), center + Vec2::new(r * 0.86, 0.0)], edge);
            painter.circle_filled(center + Vec2::new(r * 0.86, 0.0), r * 0.11, accent);
            for (dx, dy) in [(-0.72_f32, -0.58), (-0.82, 0.0), (-0.68, 0.62), (-0.18, -0.74)] {
                painter.line_segment([soma, center + Vec2::new(dx * r, dy * r)], Stroke::new(1.7_f32, accent));
            }
            painter.circle_filled(soma, r * 0.14, inner_col);
        }
        CellType::ImmuneLeukocyte => {
            let root = center + Vec2::new(0.0, -r * 0.64);
            let mid_a = center + Vec2::new(-r * 0.40, -r * 0.08);
            let mid_b = center + Vec2::new(r * 0.40, -r * 0.08);
            let leaf1 = center + Vec2::new(-r * 0.64, r * 0.56);
            let leaf2 = center + Vec2::new(-r * 0.16, r * 0.56);
            let leaf3 = center + Vec2::new(r * 0.16, r * 0.56);
            let leaf4 = center + Vec2::new(r * 0.64, r * 0.56);
            for (a, b) in [
                (root, mid_a),
                (root, mid_b),
                (mid_a, leaf1),
                (mid_a, leaf2),
                (mid_b, leaf3),
                (mid_b, leaf4),
            ] {
                painter.line_segment([a, b], Stroke::new(1.8_f32, accent));
            }
            for node in [root, mid_a, mid_b, leaf1, leaf2, leaf3, leaf4] {
                painter.circle_filled(node, r * 0.13, accent);
            }
        }
        CellType::PlantParenchyma => {
            let box_r = Rect::from_center_size(center, Vec2::splat(r * 1.36));
            painter.rect_filled(box_r, CornerRadius::same(5), fill_soft);
            painter.rect_stroke(box_r, CornerRadius::same(5), Stroke::new(2.2_f32, accent), egui::StrokeKind::Inside);
            painter.circle_filled(center + Vec2::new(r * 0.12, 0.0), r * 0.34, Color32::from_rgba_unmultiplied(110, 200, 248, 140));
            for (dx, dy) in [(-0.34_f32, -0.34), (-0.34, 0.34), (0.34, -0.34)] {
                painter.circle_filled(center + Vec2::new(dx * r, dy * r), r * 0.12, Color32::from_rgb(84, 212, 92));
            }
        }
        CellType::FungalBuddingYeast => {
            let mother = center + Vec2::new(-r * 0.18, 0.08 * r);
            let bud = center + Vec2::new(r * 0.38, -r * 0.22);
            painter.circle_filled(mother, r * 0.52, fill_soft);
            painter.circle_stroke(mother, r * 0.52, edge);
            painter.circle_filled(bud, r * 0.30, fill_soft);
            painter.circle_stroke(bud, r * 0.30, edge);
            painter.circle_filled(mother, r * 0.18, inner_col);
        }
        CellType::ProtistAmoebaProteus => {
            let mut pts = Vec::with_capacity(18);
            for i in 0..18 {
                let a = (i as f32 / 18.0) * std::f32::consts::TAU;
                let lobe = 1.0 + 0.34 * (a * 3.0).sin() + 0.18 * (a * 5.0 + 0.7).cos();
                let rad = r * 0.60 * lobe;
                pts.push(center + Vec2::new(a.cos() * rad, a.sin() * rad));
            }
            painter.add(egui::Shape::closed_line(pts, edge));
            painter.circle_filled(center + Vec2::new(-r * 0.12, r * 0.08), r * 0.20, inner_col);
            painter.circle_stroke(center + Vec2::new(r * 0.22, -r * 0.18), r * 0.18, Stroke::new(1.5_f32, Color32::from_rgb(132, 224, 248)));
        }
        CellType::CiliateParamecium => {
            let mut pts = Vec::with_capacity(20);
            for i in 0..20 {
                let a = (i as f32 / 20.0) * std::f32::consts::TAU;
                pts.push(center + Vec2::new(a.cos() * r * 0.76, a.sin() * r * 0.42));
            }
            painter.add(egui::Shape::closed_line(pts, edge));
            for i in 0..12 {
                let a = (i as f32 / 12.0) * std::f32::consts::TAU;
                let p0 = center + Vec2::new(a.cos() * r * 0.78, a.sin() * r * 0.44);
                let p1 = p0 + Vec2::new(a.cos(), a.sin()) * (r * 0.18);
                painter.line_segment([p0, p1], Stroke::new(1.3_f32, accent));
            }
            painter.circle_filled(center, r * 0.20, inner_col);
        }
        CellType::Erythrocyte => {
            painter.circle_filled(center, r * 0.76, Color32::from_rgba_unmultiplied(238, 68, 82, 165));
            painter.circle_stroke(center, r * 0.76, Stroke::new(2.2_f32, accent));
            painter.circle_filled(center, r * 0.34, Color32::from_rgb(122, 28, 36));
            painter.circle_stroke(center, r * 0.34, Stroke::new(1.3_f32, Color32::from_rgb(248, 168, 174)));
        }
        CellType::Osteocyte => {
            painter.circle_stroke(center, r * 0.84, Stroke::new(1.5_f32, Color32::from_rgb(228, 212, 172)));
            painter.circle_filled(center, r * 0.34, fill_soft);
            painter.circle_stroke(center, r * 0.34, edge);
            for i in 0..8 {
                let a = (i as f32 / 8.0) * std::f32::consts::TAU + 0.2;
                let p0 = center + Vec2::new(a.cos(), a.sin()) * (r * 0.34);
                let p1 = center + Vec2::new(a.cos(), a.sin()) * (r * 0.88);
                painter.line_segment([p0, p1], Stroke::new(1.7_f32, accent));
            }
        }
        CellType::SkeletalMyocyte => {
            let tube = Rect::from_center_size(center, Vec2::new(r * 1.56, r * 0.82));
            painter.rect_filled(tube, CornerRadius::same(8), fill_soft);
            painter.rect_stroke(tube, CornerRadius::same(8), edge, egui::StrokeKind::Inside);
            for dx in [-0.46_f32, -0.15, 0.15, 0.46] {
                let x = center.x + dx * r;
                painter.line_segment(
                    [Pos2::new(x, center.y - r * 0.36), Pos2::new(x, center.y + r * 0.36)],
                    Stroke::new(2.0_f32, Color32::from_rgb(252, 206, 92)),
                );
            }
        }
        CellType::IntestinalEnterocyte => {
            let body = Rect::from_center_size(center + Vec2::new(0.0, r * 0.16), Vec2::new(r * 0.92, r * 1.04));
            painter.rect_filled(body, CornerRadius::same(4), fill_soft);
            painter.rect_stroke(body, CornerRadius::same(4), edge, egui::StrokeKind::Inside);
            for vx in [-0.30_f32, -0.10, 0.10, 0.30] {
                let x = center.x + vx * r;
                painter.line_segment(
                    [Pos2::new(x, center.y - r * 0.36), Pos2::new(x, center.y - r * 0.82)],
                    Stroke::new(2.2_f32, accent),
                );
            }
            painter.circle_filled(center + Vec2::new(0.0, r * 0.34), r * 0.19, inner_col);
        }
        CellType::AlveolarPneumocyte => {
            for (dx, dy, rad) in [(-0.28_f32, -0.14, 0.40), (0.28, -0.12, 0.38), (0.0, 0.24, 0.36)] {
                let p = center + Vec2::new(dx * r, dy * r);
                painter.circle_filled(p, r * rad, fill_soft);
                painter.circle_stroke(p, r * rad, edge);
            }
            painter.line_segment(
                [center + Vec2::new(-r * 0.72, r * 0.66), center + Vec2::new(r * 0.72, r * 0.66)],
                Stroke::new(3.0_f32, Color32::from_rgb(232, 72, 88)),
            );
        }
        CellType::CnidarianCnidocyte => {
            let cap = center + Vec2::new(0.0, r * 0.14);
            painter.circle_filled(cap, r * 0.54, fill_soft);
            painter.circle_stroke(cap, r * 0.54, edge);
            painter.line_segment([cap, center + Vec2::new(0.0, -r * 0.86)], Stroke::new(2.1_f32, Color32::from_rgb(252, 106, 162)));
            painter.line_segment([center + Vec2::new(r * 0.34, -r * 0.32), center + Vec2::new(r * 0.58, -r * 0.82)], Stroke::new(1.8_f32, accent));
        }
        CellType::ApicomplexanTachyzoite => {
            let mut pts = Vec::with_capacity(18);
            for i in 0..18 {
                let a = (i as f32 / 18.0) * std::f32::consts::TAU;
                let x = a.cos() * r * 0.72;
                let y = a.sin() * r * 0.34 - 0.18 * r * a.cos().powi(2);
                pts.push(center + Vec2::new(x, y));
            }
            painter.add(egui::Shape::closed_line(pts, edge));
            painter.circle_filled(center + Vec2::new(r * 0.64, -r * 0.16), r * 0.12, Color32::from_rgb(252, 204, 86));
            painter.circle_filled(center + Vec2::new(-r * 0.10, -r * 0.05), r * 0.18, inner_col);
        }
        CellType::Photoreceptor => {
            let outer_seg = Rect::from_center_size(center + Vec2::new(0.0, -r * 0.34), Vec2::new(r * 0.52, r * 0.82));
            painter.rect_filled(outer_seg, CornerRadius::same(4), fill_soft);
            painter.rect_stroke(outer_seg, CornerRadius::same(4), edge, egui::StrokeKind::Inside);
            for dy in [-0.58_f32, -0.40, -0.22, -0.04] {
                let y = center.y + dy * r;
                painter.line_segment(
                    [Pos2::new(center.x - r * 0.18, y), Pos2::new(center.x + r * 0.18, y)],
                    Stroke::new(1.6_f32, Color32::from_rgb(230, 186, 255)),
                );
            }
            painter.line_segment(
                [center + Vec2::new(0.0, r * 0.08), center + Vec2::new(0.0, r * 0.26)],
                Stroke::new(2.2_f32, Color32::from_rgb(144, 232, 255)),
            );
            let soma = center + Vec2::new(0.0, r * 0.52);
            painter.circle_filled(soma, r * 0.28, fill_soft);
            painter.circle_stroke(soma, r * 0.28, edge);
            painter.circle_filled(soma, r * 0.12, inner_col);
        }
        CellType::Cardiomyocyte => {
            let arm_a = Rect::from_center_size(center + Vec2::new(-r * 0.16, 0.0), Vec2::new(r * 1.16, r * 0.64));
            painter.rect_filled(arm_a, CornerRadius::same(6), fill_soft);
            painter.rect_stroke(arm_a, CornerRadius::same(6), edge, egui::StrokeKind::Inside);
            let branch = Rect::from_center_size(center + Vec2::new(r * 0.42, -r * 0.30), Vec2::new(r * 0.56, r * 0.36));
            painter.rect_filled(branch, CornerRadius::same(4), fill_soft);
            painter.rect_stroke(branch, CornerRadius::same(4), edge, egui::StrokeKind::Inside);
            painter.line_segment(
                [center + Vec2::new(-r * 0.22, -r * 0.28), center + Vec2::new(-r * 0.22, r * 0.28)],
                Stroke::new(2.2_f32, Color32::from_rgb(255, 224, 118)),
            );
            painter.circle_filled(center + Vec2::new(-r * 0.02, r * 0.04), r * 0.16, inner_col);
        }
        CellType::Spermatozoon => {
            let head = center + Vec2::new(-r * 0.38, 0.0);
            painter.circle_filled(head, r * 0.32, fill_soft);
            painter.circle_stroke(head, r * 0.32, edge);
            painter.circle_filled(head + Vec2::new(-r * 0.14, 0.0), r * 0.11, Color32::from_rgb(255, 214, 108));
            let mut tail = Vec::with_capacity(14);
            for i in 0..14 {
                let t = i as f32 / 13.0;
                let x = head.x + r * 0.30 + t * r * 1.05;
                let y = center.y + (t * 8.0).sin() * r * 0.18;
                tail.push(Pos2::new(x, y));
            }
            painter.add(egui::Shape::line(tail, Stroke::new(2.1_f32, accent)));
        }
        CellType::Hepatocyte => {
            let mut hex = Vec::with_capacity(6);
            for i in 0..6 {
                let a = (i as f32 / 6.0) * std::f32::consts::TAU + 0.25;
                hex.push(center + Vec2::new(a.cos() * r * 0.78, a.sin() * r * 0.72));
            }
            painter.add(egui::Shape::convex_polygon(hex.clone(), fill_soft, edge));
            painter.circle_filled(center + Vec2::new(-r * 0.20, 0.0), r * 0.18, inner_col);
            painter.circle_filled(center + Vec2::new(r * 0.20, 0.0), r * 0.18, inner_col);
        }
        CellType::PancreaticBeta => {
            painter.circle_filled(center, r * 0.72, fill_soft);
            painter.circle_stroke(center, r * 0.72, edge);
            painter.circle_filled(center + Vec2::new(-r * 0.16, r * 0.06), r * 0.22, inner_col);
            for (dx, dy) in [(0.24_f32, -0.24), (0.34, 0.12), (0.04, 0.34), (0.18, -0.02)] {
                painter.circle_filled(
                    center + Vec2::new(dx * r, dy * r),
                    r * 0.10,
                    Color32::from_rgb(255, 224, 118),
                );
            }
        }
        CellType::InnerEarHairCell => {
            let soma = Rect::from_center_size(center + Vec2::new(0.0, r * 0.26), Vec2::new(r * 0.88, r * 0.84));
            painter.rect_filled(soma, CornerRadius::same(7), fill_soft);
            painter.rect_stroke(soma, CornerRadius::same(7), edge, egui::StrokeKind::Inside);
            for (idx, dx) in [-0.28_f32, -0.10, 0.08, 0.26].iter().enumerate() {
                let h = 0.24 + idx as f32 * 0.16;
                let x = center.x + *dx * r;
                painter.line_segment(
                    [Pos2::new(x, center.y - r * 0.16), Pos2::new(x + r * 0.04, center.y - r * (0.16 + h))],
                    Stroke::new(2.2_f32, accent),
                );
            }
            painter.circle_filled(center + Vec2::new(0.0, r * 0.34), r * 0.17, inner_col);
        }
        CellType::Adipocyte => {
            painter.circle_filled(center, r * 0.78, fill_soft);
            painter.circle_stroke(center, r * 0.78, edge);
            painter.circle_filled(center, r * 0.56, Color32::from_rgba_unmultiplied(255, 226, 118, 175));
            painter.circle_filled(center + Vec2::new(-r * 0.56, -r * 0.22), r * 0.14, inner_col);
        }
        CellType::Platelet => {
            let disc = Rect::from_center_size(center, Vec2::new(r * 1.24, r * 0.72));
            painter.rect_filled(disc, CornerRadius::same(14), fill_soft);
            painter.rect_stroke(disc, CornerRadius::same(14), edge, egui::StrokeKind::Inside);
            for a_i in 0..6 {
                let a = (a_i as f32 / 6.0) * std::f32::consts::TAU;
                painter.line_segment(
                    [center + Vec2::new(a.cos() * r * 0.45, a.sin() * r * 0.28), center + Vec2::new(a.cos() * r * 0.84, a.sin() * r * 0.62)],
                    Stroke::new(1.6_f32, accent),
                );
            }
            painter.circle_filled(center, r * 0.11, Color32::from_rgb(245, 198, 255));
        }
        CellType::Bacterium => {
            let rod = Rect::from_center_size(center + Vec2::new(-r * 0.12, 0.0), Vec2::new(r * 1.18, r * 0.64));
            painter.rect_filled(rod, CornerRadius::same(14), fill_soft);
            painter.rect_stroke(rod, CornerRadius::same(14), edge, egui::StrokeKind::Inside);
            painter.circle_stroke(center + Vec2::new(-r * 0.12, 0.0), r * 0.18, Stroke::new(1.6_f32, Color32::from_rgb(180, 245, 255)));
            painter.line_segment(
                [center + Vec2::new(r * 0.46, 0.0), center + Vec2::new(r * 0.90, -r * 0.18)],
                Stroke::new(1.8_f32, accent),
            );
            painter.line_segment(
                [center + Vec2::new(r * 0.46, r * 0.12), center + Vec2::new(r * 0.88, r * 0.24)],
                Stroke::new(1.8_f32, accent),
            );
        }
        CellType::Cyanobacterium => {
            painter.circle_filled(center, r * 0.74, fill_soft);
            painter.circle_stroke(center, r * 0.74, edge);
            painter.circle_stroke(center, r * 0.52, Stroke::new(1.6_f32, Color32::from_rgb(82, 242, 188)));
            painter.circle_stroke(center, r * 0.30, Stroke::new(1.5_f32, Color32::from_rgb(82, 242, 188)));
            painter.circle_filled(center + Vec2::new(r * 0.14, -r * 0.10), r * 0.12, Color32::from_rgb(245, 224, 132));
        }
        CellType::Archaeon => {
            let mut hex = Vec::with_capacity(6);
            for i in 0..6 {
                let a = (i as f32 / 6.0) * std::f32::consts::TAU;
                hex.push(center + Vec2::new(a.cos() * r * 0.74, a.sin() * r * 0.74));
            }
            painter.add(egui::Shape::convex_polygon(hex, fill_soft, edge));
            painter.circle_stroke(center, r * 0.38, Stroke::new(1.6_f32, Color32::from_rgb(255, 198, 128)));
            painter.line_segment(
                [center + Vec2::new(r * 0.70, 0.0), center + Vec2::new(r * 0.96, -r * 0.24)],
                Stroke::new(1.8_f32, accent),
            );
        }
        CellType::PlantGuardCell => {
            let left = center + Vec2::new(-r * 0.30, 0.0);
            let right = center + Vec2::new(r * 0.30, 0.0);
            painter.circle_filled(left, r * 0.42, fill_soft);
            painter.circle_stroke(left, r * 0.42, edge);
            painter.circle_filled(right, r * 0.42, fill_soft);
            painter.circle_stroke(right, r * 0.42, edge);
            painter.rect_filled(
                Rect::from_center_size(center, Vec2::new(r * 0.24, r * 0.56)),
                CornerRadius::same(6),
                Color32::from_rgb(10, 16, 28),
            );
        }
        CellType::MarineDiatom => {
            let top = Rect::from_center_size(center + Vec2::new(0.0, -r * 0.12), Vec2::new(r * 1.48, r * 0.58));
            let bot = Rect::from_center_size(center + Vec2::new(0.0, r * 0.16), Vec2::new(r * 1.32, r * 0.54));
            painter.rect_filled(bot, CornerRadius::same(6), fill_soft);
            painter.rect_stroke(bot, CornerRadius::same(6), edge, egui::StrokeKind::Inside);
            painter.rect_filled(top, CornerRadius::same(6), fill_soft);
            painter.rect_stroke(top, CornerRadius::same(6), Stroke::new(2.2_f32, Color32::from_rgb(178, 242, 255)), egui::StrokeKind::Inside);
            painter.circle_filled(center + Vec2::new(-r * 0.28, 0.0), r * 0.13, Color32::from_rgb(232, 182, 86));
            painter.circle_filled(center + Vec2::new(r * 0.28, 0.0), r * 0.13, Color32::from_rgb(232, 182, 86));
        }
        CellType::Dinoflagellate => {
            painter.circle_filled(center, r * 0.68, fill_soft);
            painter.circle_stroke(center, r * 0.68, edge);
            painter.line_segment(
                [center + Vec2::new(-r * 0.66, 0.0), center + Vec2::new(r * 0.66, 0.0)],
                Stroke::new(2.4_f32, Color32::from_rgb(138, 232, 255)),
            );
            painter.line_segment(
                [center + Vec2::new(0.0, r * 0.68), center + Vec2::new(r * 0.26, r * 0.96)],
                Stroke::new(1.8_f32, Color32::from_rgb(138, 232, 255)),
            );
            painter.circle_filled(center + Vec2::new(0.0, -r * 0.24), r * 0.16, inner_col);
        }
        CellType::Euglena => {
            let mut pts = Vec::with_capacity(20);
            for i in 0..20 {
                let a = (i as f32 / 20.0) * std::f32::consts::TAU;
                pts.push(center + Vec2::new(a.cos() * r * 0.78, a.sin() * r * 0.34));
            }
            painter.add(egui::Shape::closed_line(pts, edge));
            painter.circle_filled(center + Vec2::new(r * 0.42, -r * 0.06), r * 0.11, Color32::from_rgb(245, 76, 86));
            painter.circle_filled(center + Vec2::new(-r * 0.08, 0.02 * r), r * 0.15, inner_col);
            painter.line_segment(
                [center + Vec2::new(r * 0.78, 0.0), center + Vec2::new(r * 0.98, -r * 0.22)],
                Stroke::new(1.8_f32, accent),
            );
        }
        CellType::HumanOocyte => {
            painter.circle_stroke(center, r * 0.84, Stroke::new(1.6_f32, Color32::from_rgb(252, 224, 162)));
            painter.circle_filled(center, r * 0.64, fill_soft);
            painter.circle_stroke(center, r * 0.64, edge);
            painter.circle_filled(center + Vec2::new(0.0, -r * 0.22), r * 0.20, inner_col);
            painter.circle_filled(center + Vec2::new(r * 0.36, -r * 0.56), r * 0.14, Color32::from_rgb(255, 198, 224));
        }
        CellType::ReptileOvum => {
            painter.circle_stroke(center, r * 0.82, Stroke::new(1.8_f32, Color32::from_rgb(236, 228, 204)));
            painter.circle_filled(center + Vec2::new(0.0, r * 0.08), r * 0.58, Color32::from_rgba_unmultiplied(248, 186, 44, 185));
            painter.circle_filled(center + Vec2::new(0.0, r * 0.08), r * 0.20, Color32::from_rgb(255, 246, 200));
            painter.rect_filled(
                Rect::from_center_size(center + Vec2::new(0.0, -r * 0.52), Vec2::new(r * 0.52, r * 0.20)),
                CornerRadius::same(4),
                Color32::from_rgb(245, 242, 228),
            );
        }
    }
}

/// Draws the primary 30-lineage two-level Cell Atlas Radial Menu:
/// - `Overview`: Inner ring = 4 Biome/System Category Hubs (`Core & Protists`, `Human Organs`,
///   `Blood & Sensory`, `Microbes & Plant`); Outer ring = 8 Flagship Quick-Launch Cells.
/// - `Category(cat)`: Focused outer ring showing all 7–8 lineages in that category + Center Back Hub.
pub fn draw_cell_atlas_radial(
    ctx: &egui::Context,
    current_ct: CellType,
    current_immune: ImmuneCellSubtype,
    view: &mut RadialAtlasView,
) -> CellRadialAction {
    let mut action = CellRadialAction::None;
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        return CellRadialAction::Close;
    }

    let screen = ctx.screen_rect();
    let center = screen.center();
    let min_dim = screen.width().min(screen.height()).max(420.0);
    let r_inner = (min_dim * 0.220).clamp(112.0, 172.0);
    let r_outer = (min_dim * 0.405).clamp(206.0, 326.0);
    let hub_r = (min_dim * 0.095).clamp(52.0, 80.0);

    egui::Area::new(Id::new("cell_atlas_radial_overlay"))
        .fixed_pos(screen.min)
        .order(Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            let (bg_resp, painter) = ui.allocate_painter(screen.size(), Sense::click());
            // High-contrast near-opaque slate-navy scrim so menu text and icons never vanish into bright 3D scenes
            painter.rect_filled(screen, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(6, 10, 18, 242));

            let mut render_cell_node = |ct: CellType, pos: Pos2, nr: f32, idx_tag: &str| {
                let rect = Rect::from_center_size(pos, Vec2::splat(nr * 2.08));
                let resp = ui.interact(rect, Id::new(("cell_radial_node", ct as u8, idx_tag)), Sense::click());
                let active = ct == current_ct;
                let hovered = resp.hovered();
                let accent = cell_accent_color(ct);

                let bg_fill = if active {
                    Color32::from_rgb(26, 78, 128)
                } else if hovered {
                    Color32::from_rgb(38, 62, 100)
                } else {
                    Color32::from_rgb(22, 34, 56)
                };
                let ring_stroke = if active {
                    Stroke::new(3.0_f32, Color32::from_rgb(132, 232, 255))
                } else if hovered {
                    Stroke::new(2.6_f32, accent)
                } else {
                    Stroke::new(2.2_f32, accent)
                };

                painter.circle_filled(pos, nr, bg_fill);
                painter.circle_stroke(pos, nr, ring_stroke);
                paint_cell_icon(&painter, pos + Vec2::new(0.0, -nr * 0.14), nr * 0.56, ct, accent);

                let short = if ct == CellType::ImmuneLeukocyte && active {
                    current_immune.short_label()
                } else {
                    ct.short_label()
                };
                let lbl_pos = pos + Vec2::new(0.0, nr * 0.74);
                let pill_w = (short.len() as f32 * 7.1 + 16.0).max(nr * 1.72);
                let pill_rect = Rect::from_center_size(lbl_pos, Vec2::new(pill_w, 20.0));
                painter.rect_filled(pill_rect, CornerRadius::same(10), Color32::from_rgb(10, 16, 28));
                painter.rect_stroke(pill_rect, CornerRadius::same(10), Stroke::new(1.6_f32, accent), egui::StrokeKind::Inside);
                painter.text(
                    lbl_pos,
                    Align2::CENTER_CENTER,
                    short,
                    FontId::proportional(11.5),
                    Color32::WHITE,
                );

                if resp.clicked() {
                    action = if ct == CellType::ImmuneLeukocyte {
                        CellRadialAction::OpenImmuneTree
                    } else {
                        CellRadialAction::SelectCell(ct)
                    };
                }
                resp.on_hover_ui(|ui| {
                    ui.label(RichText::new(ct.label()).strong().color(accent));
                    ui.label(format!("~{:.1} um | Ploidy: {}", ct.characteristic_length_um(), ct.ploidy_label()));
                    if ct == CellType::ImmuneLeukocyte {
                        ui.label("Tap to open the 15-node Hematopoietic Immune Tree");
                    } else if ct.is_always_stationary() {
                        ui.label("Stationary lineage (G0 + Environment view)");
                    }
                });
            };

            let active_view = *view;
            match active_view {
                RadialAtlasView::Overview => {
                    let node_r_cat = (min_dim * 0.068).clamp(40.0, 56.0);
                    let node_r_quick = (min_dim * 0.056).clamp(32.0, 46.0);

                    painter.circle_stroke(center, r_inner, Stroke::new(1.8_f32, Color32::from_rgba_unmultiplied(120, 178, 245, 110)));
                    painter.circle_stroke(center, r_outer, Stroke::new(1.8_f32, Color32::from_rgba_unmultiplied(242, 188, 118, 105)));

                    painter.text(
                        Pos2::new(center.x, (screen.top() + 26.0).max(center.y - r_outer - node_r_quick - 42.0)),
                        Align2::CENTER_CENTER,
                        "CELL ATLAS RADIAL (32 LINEAGES) — Categories & Quick-Launch",
                        FontId::proportional(17.0),
                        Color32::WHITE,
                    );
                    painter.text(
                        center + Vec2::new(0.0, -r_inner - node_r_cat - 10.0),
                        Align2::CENTER_CENTER,
                        "4 SYSTEM CATEGORIES (TAP TO EXPAND)",
                        FontId::proportional(11.5),
                        Color32::from_rgb(172, 214, 255),
                    );
                    painter.text(
                        center + Vec2::new(0.0, -r_outer - node_r_quick - 14.0),
                        Align2::CENTER_CENTER,
                        "8 FLAGSHIP QUICK-LAUNCH CELLS",
                        FontId::proportional(11.5),
                        Color32::from_rgb(255, 206, 140),
                    );

                    for (i, &cat) in RadialCategory::ALL.iter().enumerate() {
                        let ang = -std::f32::consts::FRAC_PI_4 + (i as f32 / 4.0) * std::f32::consts::TAU;
                        let pos = center + Vec2::new(ang.cos(), ang.sin()) * r_inner;
                        let rect = Rect::from_center_size(pos, Vec2::splat(node_r_cat * 2.08));
                        let resp = ui.interact(rect, Id::new(("radial_cat_hub", i)), Sense::click());
                        let contains_cur = cat.contains(current_ct);
                        let hovered = resp.hovered();
                        let accent = cat.accent();

                        painter.circle_filled(
                            pos,
                            node_r_cat,
                            if contains_cur {
                                Color32::from_rgb(30, 74, 116)
                            } else if hovered {
                                Color32::from_rgb(38, 62, 100)
                            } else {
                                Color32::from_rgb(26, 40, 68)
                            },
                        );
                        painter.circle_stroke(pos, node_r_cat, Stroke::new(2.8_f32, accent));

                        painter.text(
                            pos + Vec2::new(0.0, -10.0),
                            Align2::CENTER_CENTER,
                            cat.title(),
                            FontId::proportional(12.5),
                            Color32::WHITE,
                        );
                        let count_txt = format!("{} cells >", cat.lineages().len());
                        let pill = Rect::from_center_size(pos + Vec2::new(0.0, 14.0), Vec2::new(68.0, 18.0));
                        painter.rect_filled(pill, CornerRadius::same(9), Color32::from_rgb(10, 16, 28));
                        painter.rect_stroke(pill, CornerRadius::same(9), Stroke::new(1.4_f32, accent), egui::StrokeKind::Inside);
                        painter.text(
                            pos + Vec2::new(0.0, 14.0),
                            Align2::CENTER_CENTER,
                            count_txt,
                            FontId::proportional(10.5),
                            Color32::WHITE,
                        );

                        if resp.clicked() {
                            *view = RadialAtlasView::Category(cat);
                        }
                        resp.on_hover_text(format!("{} — {} (click to browse all {})", cat.title(), cat.subtitle(), cat.lineages().len()));
                    }

                    for (i, &ct) in OVERVIEW_QUICK_LINEAGES.iter().enumerate() {
                        let ang = -std::f32::consts::FRAC_PI_2 + (i as f32 / OVERVIEW_QUICK_LINEAGES.len() as f32) * std::f32::consts::TAU;
                        let pos = center + Vec2::new(ang.cos(), ang.sin()) * r_outer;
                        render_cell_node(ct, pos, node_r_quick, "ov_quick");
                    }

                    let hub_rect = Rect::from_center_size(center, Vec2::splat(hub_r * 2.0));
                    let hub_resp = ui.interact(hub_rect, Id::new("cell_radial_hub_close"), Sense::click());
                    painter.circle_filled(center, hub_r, Color32::from_rgb(22, 34, 56));
                    painter.circle_stroke(
                        center,
                        hub_r,
                        Stroke::new(2.6_f32, if hub_resp.hovered() { Color32::WHITE } else { Color32::from_rgb(132, 218, 255) }),
                    );
                    painter.text(
                        center + Vec2::new(0.0, -10.0),
                        Align2::CENTER_CENTER,
                        current_ct.short_label(),
                        FontId::proportional(13.5),
                        Color32::WHITE,
                    );
                    painter.text(
                        center + Vec2::new(0.0, 11.0),
                        Align2::CENTER_CENTER,
                        "Tap / Esc Close",
                        FontId::proportional(11.0),
                        Color32::from_rgb(206, 224, 248),
                    );
                    if hub_resp.clicked() || (action == CellRadialAction::None && bg_resp.clicked()) {
                        action = CellRadialAction::Close;
                    }
                }
                RadialAtlasView::Category(cat) => {
                    let cat_center = center + Vec2::new(0.0, 24.0);
                    let ring_r = (min_dim * 0.285).clamp(152.0, 228.0);
                    let node_r = (min_dim * 0.064).clamp(38.0, 52.0);
                    let accent = cat.accent();

                    painter.circle_stroke(cat_center, ring_r, Stroke::new(2.0_f32, accent));

                    let title_y = (screen.top() + 34.0).max(cat_center.y - ring_r - node_r - 58.0);
                    painter.text(
                        Pos2::new(center.x, title_y),
                        Align2::CENTER_CENTER,
                        format!("{} — {} LINEAGES", cat.title().to_uppercase(), cat.lineages().len()),
                        FontId::proportional(17.5),
                        Color32::WHITE,
                    );

                    // Top Category Switcher bar for instant hopping between the 4 categories
                    let mut x_cursor = center.x - 248.0;
                    let pill_y = title_y + 20.0;
                    for &other_cat in RadialCategory::ALL.iter() {
                        let pill_rect = Rect::from_min_size(Pos2::new(x_cursor, pill_y), Vec2::new(118.0, 26.0));
                        let p_resp = ui.interact(pill_rect, Id::new(("cat_switch_pill", other_cat as u8)), Sense::click());
                        let is_this = other_cat == cat;
                        painter.rect_filled(
                            pill_rect,
                            CornerRadius::same(13),
                            if is_this {
                                Color32::from_rgb(30, 78, 128)
                            } else if p_resp.hovered() {
                                Color32::from_rgb(38, 62, 100)
                            } else {
                                Color32::from_rgb(20, 32, 54)
                            },
                        );
                        painter.rect_stroke(
                            pill_rect,
                            CornerRadius::same(13),
                            Stroke::new(if is_this { 2.4_f32 } else { 1.6_f32 }, other_cat.accent()),
                            egui::StrokeKind::Inside,
                        );
                        painter.text(
                            pill_rect.center(),
                            Align2::CENTER_CENTER,
                            other_cat.title(),
                            FontId::proportional(11.5),
                            Color32::WHITE,
                        );
                        if p_resp.clicked() {
                            *view = RadialAtlasView::Category(other_cat);
                        }
                        x_cursor += 126.0;
                    }

                    let cells = cat.lineages();
                    for (i, &ct) in cells.iter().enumerate() {
                        let ang = -std::f32::consts::FRAC_PI_2 + (i as f32 / cells.len() as f32) * std::f32::consts::TAU;
                        let pos = cat_center + Vec2::new(ang.cos(), ang.sin()) * ring_r;
                        painter.line_segment(
                            [cat_center + Vec2::new(ang.cos(), ang.sin()) * hub_r, pos - Vec2::new(ang.cos(), ang.sin()) * node_r],
                            Stroke::new(1.8_f32, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 145)),
                        );
                        render_cell_node(ct, pos, node_r, "cat");
                    }

                    let hub_rect = Rect::from_center_size(cat_center, Vec2::splat(hub_r * 2.0));
                    let hub_resp = ui.interact(hub_rect, Id::new("cell_radial_back_overview"), Sense::click());
                    painter.circle_filled(
                        cat_center,
                        hub_r,
                        if hub_resp.hovered() {
                            Color32::from_rgb(38, 62, 100)
                        } else {
                            Color32::from_rgb(24, 38, 62)
                        },
                    );
                    painter.circle_stroke(cat_center, hub_r, Stroke::new(2.8_f32, accent));
                    painter.text(
                        cat_center + Vec2::new(0.0, -9.0),
                        Align2::CENTER_CENTER,
                        "<- All 32",
                        FontId::proportional(13.5),
                        Color32::WHITE,
                    );
                    painter.text(
                        cat_center + Vec2::new(0.0, 11.0),
                        Align2::CENTER_CENTER,
                        "Categories",
                        FontId::proportional(11.0),
                        Color32::from_rgb(206, 224, 248),
                    );
                    if hub_resp.clicked() {
                        *view = RadialAtlasView::Overview;
                    } else if action == CellRadialAction::None && bg_resp.clicked() {
                        action = CellRadialAction::Close;
                    }
                }
            }
        });

    action
}

#[allow(clippy::too_many_arguments)]
pub fn draw_tools_radial(
    ctx: &egui::Context,
    codex_open: bool,
    tour_open: bool,
    labs_open: bool,
    quiz_open: bool,
    compare_open: bool,
    cutaway_on: bool,
    inspector_open: bool,
    about_open: bool,
) -> ToolsRadialAction {
    let mut action = ToolsRadialAction::None;
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        return ToolsRadialAction::Close;
    }

    let screen = ctx.screen_rect();
    let center = screen.center();
    let min_dim = screen.width().min(screen.height()).max(400.0);
    let r_ring = (min_dim * 0.260).clamp(136.0, 212.0);
    let node_r = (min_dim * 0.072).clamp(40.0, 56.0);
    let hub_r = (min_dim * 0.088).clamp(48.0, 72.0);

    let items: [(&str, &str, ToolsRadialAction, bool, Color32); 8] = [
        ("Codex", "32-Lineage Field Guide", ToolsRadialAction::OpenCodex, codex_open, Color32::from_rgb(108, 214, 255)),
        ("Tour", "Guided Walkthrough", ToolsRadialAction::OpenTour, tour_open, Color32::from_rgb(112, 236, 182)),
        ("Labs", "20 Guided Biology Labs", ToolsRadialAction::OpenLabs, labs_open, Color32::from_rgb(252, 200, 98)),
        ("Quiz", "53-Question Exam", ToolsRadialAction::OpenQuiz, quiz_open, Color32::from_rgb(214, 156, 255)),
        ("Compare", "32-Lineage Matrix", ToolsRadialAction::OpenCompare, compare_open, Color32::from_rgb(246, 140, 172)),
        ("Stain/Cut", "Cutaway & Stains", ToolsRadialAction::ToggleStainCut, cutaway_on, Color32::from_rgb(144, 240, 228)),
        ("Panels", "Side Inspector", ToolsRadialAction::ToggleInspector, inspector_open, Color32::from_rgb(156, 192, 255)),
        ("About", "Atlas v1.7 & Save", ToolsRadialAction::OpenAbout, about_open, Color32::from_rgb(230, 218, 186)),
    ];

    egui::Area::new(Id::new("tools_radial_overlay"))
        .fixed_pos(screen.min)
        .order(Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            let (bg_resp, painter) = ui.allocate_painter(screen.size(), Sense::click());
            painter.rect_filled(screen, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(6, 10, 18, 242));
            painter.circle_stroke(center, r_ring, Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(150, 198, 255, 115)));

            painter.text(
                Pos2::new(center.x, (screen.top() + 30.0).max(center.y - r_ring - node_r - 32.0)),
                Align2::CENTER_CENTER,
                "SECONDARY TOOLS RADIAL",
                FontId::proportional(17.0),
                Color32::WHITE,
            );

            for (i, &(label, desc, act, active, col)) in items.iter().enumerate() {
                let ang = -std::f32::consts::FRAC_PI_2 + (i as f32 / items.len() as f32) * std::f32::consts::TAU;
                let pos = center + Vec2::new(ang.cos(), ang.sin()) * r_ring;
                let rect = Rect::from_center_size(pos, Vec2::splat(node_r * 2.0));
                let resp = ui.interact(rect, Id::new(("tools_radial_item", i)), Sense::click());
                let hovered = resp.hovered();

                painter.line_segment(
                    [center + Vec2::new(ang.cos(), ang.sin()) * hub_r, pos - Vec2::new(ang.cos(), ang.sin()) * node_r],
                    Stroke::new(1.8_f32, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 120)),
                );
                painter.circle_filled(
                    pos,
                    node_r,
                    if active {
                        Color32::from_rgb(28, 76, 124)
                    } else if hovered {
                        Color32::from_rgb(38, 62, 100)
                    } else {
                        Color32::from_rgb(24, 38, 62)
                    },
                );
                painter.circle_stroke(
                    pos,
                    node_r,
                    Stroke::new(if active || hovered { 3.0_f32 } else { 2.4_f32 }, col),
                );
                painter.text(pos + Vec2::new(0.0, -7.0), Align2::CENTER_CENTER, label, FontId::proportional(14.5), Color32::WHITE);
                if active {
                    let badge = Rect::from_center_size(pos + Vec2::new(0.0, 14.0), Vec2::new(40.0, 16.0));
                    painter.rect_filled(badge, CornerRadius::same(8), Color32::from_rgb(10, 16, 28));
                    painter.rect_stroke(badge, CornerRadius::same(8), Stroke::new(1.2_f32, col), egui::StrokeKind::Inside);
                    painter.text(pos + Vec2::new(0.0, 14.0), Align2::CENTER_CENTER, "ON", FontId::proportional(10.0), Color32::WHITE);
                } else {
                    painter.text(pos + Vec2::new(0.0, 14.0), Align2::CENTER_CENTER, desc, FontId::proportional(9.0), Color32::from_rgb(214, 228, 246));
                }

                if resp.clicked() {
                    action = act;
                }
                resp.on_hover_text(desc);
            }

            let hub_rect = Rect::from_center_size(center, Vec2::splat(hub_r * 2.0));
            let hub_resp = ui.interact(hub_rect, Id::new("tools_radial_close"), Sense::click());
            painter.circle_filled(
                center,
                hub_r,
                if hub_resp.hovered() {
                    Color32::from_rgb(38, 62, 100)
                } else {
                    Color32::from_rgb(24, 38, 62)
                },
            );
            painter.circle_stroke(center, hub_r, Stroke::new(2.6_f32, Color32::from_rgb(156, 206, 255)));
            painter.text(center, Align2::CENTER_CENTER, "Close", FontId::proportional(14.0), Color32::WHITE);

            if hub_resp.clicked() || (action == ToolsRadialAction::None && bg_resp.clicked()) {
                action = ToolsRadialAction::Close;
            }
        });

    action
}
