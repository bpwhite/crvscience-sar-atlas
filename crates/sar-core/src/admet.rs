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

//! Quantitative ADMET, Aqueous Solubility (`ESOL`), `BOILED-Egg` GI/BBB Permeation,
//! Preclinical Toxicology Rules (`Pfizer 3/75`, `GSK 4/400`, `Golden Triangle`), `hERG`,
//! and Cytochrome P450 (`CYP`) Soft-Spot Profiling:
//! - Delaney (2004) `ESOL`, *J. Chem. Inf. Comput. Sci.* 44(3), 1000-1005 (`https://pubmed.ncbi.nlm.nih.gov/15154768/`)
//! - Daina & Zoete (2016) `BOILED-Egg`, *ChemMedChem* 11(11), 1117-1121 (`https://pubmed.ncbi.nlm.nih.gov/27218427/`)
//! - Pfizer `3/75`, GSK `4/400` & Golden Triangle safety thresholds (`https://pmc.ncbi.nlm.nih.gov/articles/PMC8622797/`,
//!   `https://www.kohulanr.com/ChemAudit/docs/user-guide/scoring/admet`)

use crate::mol::{Element, Molecule};
use crate::physchem::PhyschemProfile;
use crate::smarts::{compile_smarts, match_smarts};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Delaney (2004) `ESOL` aqueous solubility category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolubilityClass {
    HighlySoluble,
    Soluble,
    ModeratelySoluble,
    PoorlySoluble,
}

impl SolubilityClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::HighlySoluble => "Highly Soluble (>= -2)",
            Self::Soluble => "Soluble (-4..-2)",
            Self::ModeratelySoluble => "Moderate (-6..-4)",
            Self::PoorlySoluble => "Poorly Soluble (< -6)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::HighlySoluble => "High",
            Self::Soluble => "Soluble",
            Self::ModeratelySoluble => "Moderate",
            Self::PoorlySoluble => "Poor",
        }
    }
}

/// Daina & Zoete (2016) `BOILED-Egg` passive gastrointestinal (`HIA`) and brain (`BBB`) region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoiledEggRegion {
    /// Yellow yolk: predicted passive blood-brain barrier (`BBB`) & gastrointestinal (`HIA`) permeant.
    YolkBbb,
    /// Egg white: predicted high passive gastrointestinal absorption (`HIA`, `Fa >= 0.30`), non-BBB.
    WhiteHia,
    /// Outside gray zone: low passive GI absorption and limited BBB access.
    OutsideLow,
}

impl BoiledEggRegion {
    pub fn label(self) -> &'static str {
        match self {
            Self::YolkBbb => "Yolk (BBB + HIA)",
            Self::WhiteHia => "White (HIA Passive)",
            Self::OutsideLow => "Outside (Low GI)",
        }
    }
}

/// Estimated `hERG` potassium channel inhibition cardiotoxicity risk tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HergRisk {
    Low,
    Moderate,
    High,
}

impl HergRisk {
    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Moderate => "Moderate",
            Self::High => "High",
        }
    }
}

/// Complete quantitative ADMET and preclinical safety scorecard for a single molecule.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdmetProfile {
    /// Aromatic heavy atom proportion `AP = aromatic_heavy / heavy_atoms` used in Delaney `ESOL`.
    pub aromatic_proportion: f64,
    /// Delaney (2004) `ESOL` `log10(S)` in `mol/L`.
    pub esol_logs: f64,
    /// Estimated aqueous solubility in `ug/mL` (`10^LogS * MW * 1000`).
    pub esol_ug_ml: f64,
    pub solubility_class: SolubilityClass,
    /// Daina & Zoete (2016) `BOILED-Egg` permeation region (`YolkBbb`, `WhiteHia`, or `OutsideLow`).
    pub boiled_egg: BoiledEggRegion,
    /// Predicted P-glycoprotein active efflux transporter substrate (`PGP+` blue dot vs `PGP-` red dot).
    pub pgp_substrate: bool,
    /// Pfizer `3/75` safety rule (`true` = PASS; `false` = elevated in vivo toxicity risk when `cLogP > 3 && TPSA < 75`).
    pub pfizer_3_75_pass: bool,
    /// GSK `4/400` ADMET rule (`true` = PASS when `MW <= 400 && cLogP <= 4`).
    pub gsk_4_400_pass: bool,
    /// Johnson `Golden Triangle` permeability/clearance window (`200 <= MW <= 450 && -0.5 <= cLogD7.4 <= 5.0`).
    pub golden_triangle: bool,
    /// Estimated `hERG` K+ channel inhibition risk based on basic amine `pKa` + lipophilicity.
    pub herg_risk: HergRisk,
    /// Count of hepatic `CYP450` metabolically labile sites (`O-alkyl`, `N-Me`, benzylic `CH2`, thioether, unsubstituted `para-aryl`).
    pub cyp_soft_spots: usize,
    /// Atom indices of `CYP450` metabolic soft spots for optional 2D inspection.
    pub cyp_soft_spot_atoms: Vec<usize>,
}

/// Tests whether `(tpsa, wlogp)` lies inside the Daina & Zoete (2016) `BOILED-Egg` White (`HIA`) ellipse.
pub fn in_boiled_egg_white(tpsa: f64, wlogp: f64) -> bool {
    point_in_tilted_ellipse(tpsa, wlogp, 71.05, 2.29, 71.05, 4.40, -10.0_f64.to_radians())
}

/// Tests whether `(tpsa, wlogp)` lies inside the Daina & Zoete (2016) `BOILED-Egg` Yolk (`BBB`) ellipse.
pub fn in_boiled_egg_yolk(tpsa: f64, wlogp: f64) -> bool {
    point_in_tilted_ellipse(tpsa, wlogp, 38.12, 3.07, 41.00, 2.70, -6.0_f64.to_radians())
}

fn point_in_tilted_ellipse(
    x: f64,
    y: f64,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    theta_rad: f64,
) -> bool {
    let dx = x - cx;
    let dy = y - cy;
    let (s, c) = theta_rad.sin_cos();
    let ux = dx * c + dy * s;
    let uy = -dx * s + dy * c;
    (ux / rx).powi(2) + (uy / ry).powi(2) <= 1.0
}

/// Evaluates Delaney `ESOL` solubility, `BOILED-Egg` GI/BBB permeation, `P-gp` efflux,
/// `Pfizer 3/75`, `GSK 4/400`, `Golden Triangle`, `hERG` risk, and `CYP450` soft spots.
pub fn evaluate_admet(mol: &Molecule, prof: &PhyschemProfile) -> AdmetProfile {
    let heavy = prof.heavy_atoms.max(1) as f64;
    let arom_heavy = mol
        .atoms
        .iter()
        .filter(|a| a.elem != Element::H && a.aromatic)
        .count() as f64;
    let ap = (arom_heavy / heavy).clamp(0.0, 1.0);

    // Delaney (2004) ESOL equation:
    // LogS = 0.16 - 0.63 * cLogP - 0.0062 * MW + 0.066 * RB - 0.74 * AP
    let esol_logs = 0.16 - 0.63 * prof.clogp - 0.0062 * prof.mw
        + 0.066 * (prof.rotatable_bonds as f64)
        - 0.74 * ap;
    let esol_ug_ml = (10f64.powf(esol_logs.clamp(-12.0, 2.0)) * prof.mw * 1000.0).max(1e-4);

    let solubility_class = if esol_logs >= -2.0 {
        SolubilityClass::HighlySoluble
    } else if esol_logs >= -4.0 {
        SolubilityClass::Soluble
    } else if esol_logs >= -6.0 {
        SolubilityClass::ModeratelySoluble
    } else {
        SolubilityClass::PoorlySoluble
    };

    let boiled_egg = if in_boiled_egg_yolk(prof.tpsa, prof.clogp) {
        BoiledEggRegion::YolkBbb
    } else if in_boiled_egg_white(prof.tpsa, prof.clogp) {
        BoiledEggRegion::WhiteHia
    } else {
        BoiledEggRegion::OutsideLow
    };

    // P-glycoprotein efflux substrate heuristic (MW >= 400 with polar HBA rich or cationic basic center)
    let pgp_substrate = prof.mw >= 400.0
        && (prof.hba >= 6 || prof.est_basic_pka >= 8.0 || prof.tpsa >= 78.0);

    // Preclinical safety rules
    let pfizer_3_75_pass = !(prof.clogp > 3.0 && prof.tpsa < 75.0);
    let gsk_4_400_pass = prof.mw <= 400.0 && prof.clogp <= 4.0;
    let golden_triangle =
        (200.0..=450.0).contains(&prof.mw) && (-0.5..=5.0).contains(&prof.clogd_74);

    // hERG K+ channel liability (protonated basic nitrogen + aromatic lipophilicity)
    let herg_risk = if prof.est_basic_pka >= 8.0 && prof.clogp >= 4.0 && prof.aromatic_rings >= 2 {
        HergRisk::High
    } else if (prof.est_basic_pka >= 7.5 && prof.clogp >= 3.2)
        || (prof.clogp >= 4.8 && prof.tpsa < 65.0)
    {
        HergRisk::Moderate
    } else {
        HergRisk::Low
    };

    // CYP450 metabolic soft-spot SMARTS scan
    let soft_spot_patterns = [
        "[#6;a]-[#8]-[CH3,CH2]",        // Aryl O-dealkylation (methoxy/ethoxy)
        "[#7;X3]-[CH3]",                // N-demethylation
        "[CH2;!R;$(*c1ccccc1)]",        // Benzylic CH2 hydroxylation
        "[#16;X2]",                     // Thioether S-oxidation
    ];
    let mut soft_atoms = BTreeSet::new();
    let mut soft_sites = 0usize;
    for pat in soft_spot_patterns {
        if let Ok(q) = compile_smarts(pat) {
            let r = match_smarts(mol, &q);
            if r.matched {
                soft_sites += r.match_count;
                for a in r.union_atoms {
                    soft_atoms.insert(a);
                }
            }
        }
    }

    AdmetProfile {
        aromatic_proportion: ap,
        esol_logs,
        esol_ug_ml,
        solubility_class,
        boiled_egg,
        pgp_substrate,
        pfizer_3_75_pass,
        gsk_4_400_pass,
        golden_triangle,
        herg_risk,
        cyp_soft_spots: soft_sites,
        cyp_soft_spot_atoms: soft_atoms.into_iter().collect(),
    }
}

/// Butler & Dressman (2010) Developability Classification System (`DCS`) oral absorption class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DcsClass {
    /// High FaSSIF solubility (`Do_500 <= 1`) & high human jejunal permeability (`P_eff >= 1.0e-4 cm/s`).
    ClassI,
    /// Dissolution-rate limited (`Do_500 > 1`, `dose_mg <= SLAD`, high `P_eff`): particle-size reduction / micronization.
    ClassIIa,
    /// Solubility-limited (`dose_mg > SLAD`, high `P_eff`): enabling formulation (ASD / lipid / salt).
    ClassIIb,
    /// Permeability-limited (`Do_500 <= 1`, low `P_eff < 1.0e-4 cm/s`): permeation enhancer or prodrug.
    ClassIII,
    /// Dual solubility- and permeability-limited (`Do_500 > 1`, low `P_eff`): high oral attrition risk.
    ClassIV,
}

impl DcsClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::ClassI => "DCS I (High Sol / High Perm)",
            Self::ClassIIa => "DCS IIa (Dissolution-Rate Limited)",
            Self::ClassIIb => "DCS IIb (Solubility-Limited)",
            Self::ClassIII => "DCS III (Permeability-Limited)",
            Self::ClassIV => "DCS IV (Dual Sol + Perm Limited)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::ClassI => "DCS I",
            Self::ClassIIa => "DCS IIa",
            Self::ClassIIb => "DCS IIb",
            Self::ClassIII => "DCS III",
            Self::ClassIV => "DCS IV",
        }
    }

    pub fn formulation_strategy(self) -> &'static str {
        match self {
            Self::ClassI => "Standard immediate-release (IR) tablet; low biopharmaceutics risk",
            Self::ClassIIa => "Particle-size reduction / jet-milling / wet-granulation to accelerate dissolution",
            Self::ClassIIb => "Amorphous solid dispersion (ASD), lipid-based LBF, or salt/co-crystal enabling",
            Self::ClassIII => "Bioreversible prodrug, permeation enhancer, or TPSA/HBD reduction",
            Self::ClassIV => "Redesign scaffold (lower MW/TPSA & improve solubility) or non-oral route",
        }
    }

    pub fn rgb(self) -> [u8; 3] {
        match self {
            Self::ClassI => [52, 211, 153],
            Self::ClassIIa => [56, 189, 248],
            Self::ClassIIb => [251, 191, 36],
            Self::ClassIII => [167, 139, 250],
            Self::ClassIV => [248, 113, 113],
        }
    }
}

/// Chen et al. (2013) FDA `DILI` hepatotoxicity risk tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiliRiskTier {
    Low,
    Moderate,
    High,
}

impl DiliRiskTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Moderate => "Moderate",
            Self::High => "High",
        }
    }

    pub fn rgb(self) -> [u8; 3] {
        match self {
            Self::Low => [52, 211, 153],
            Self::Moderate => [251, 191, 36],
            Self::High => [248, 113, 113],
        }
    }
}

/// Butler & Dressman (2010) `DCS` oral developability & preclinical organ-safety audit
/// (`FDA DILI Rule-of-Two`, `Ploemen CAD` phospholipidosis, `Pedersen BSEP` cholestasis,
/// `hERG`, and `Pfizer 3/75` / `GSK 4/400` rules).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DcsAndSafetyAudit {
    pub name: String,
    pub target: String,
    pub smiles: String,
    pub dose_mg: f64,
    pub esol_ug_ml: f64,
    /// Biorelevant FaSSIF (pH 6.5, 3 mM taurocholate / 0.75 mM lecithin) solubility (`ug/mL`).
    pub fassif_solubility_ug_ml: f64,
    /// Predicted human jejunal effective permeability `P_eff` (`10^-4 cm/s`).
    pub peff_1e4_cm_s: f64,
    /// Dimensionless intestinal absorption number `An = 2 * P_eff * t_res / R_si`.
    pub absorption_number_an: f64,
    /// Butler & Dressman 500 mL Dose/Solubility ratio `Do_500 = Dose / (500 mL * S_fassif)`.
    pub dose_number_do500: f64,
    /// Solubility-Limited Absorbable Dose (`SLAD = S_fassif * 500 mL * M_p`) in `mg`.
    pub slad_mg: f64,
    pub dcs_class: DcsClass,
    pub formulation_strategy: String,
    /// Chen et al. (2013) FDA DILI "Rule-of-Two": `Daily Dose >= 100 mg && cLogP >= 3.0`.
    pub dili_rule_of_two_risk: bool,
    /// Reactive-metabolite / hepatotoxicity structural alert motifs detected via SMARTS.
    pub dili_structural_alerts: Vec<String>,
    pub dili_risk: DiliRiskTier,
    /// Ploemen et al. (2004) Cationic Amphiphilic Drug (`CAD`) phospholipidosis liability.
    pub phospholipidosis_cad_risk: bool,
    /// Pedersen et al. (2013) BSEP bile-salt export pump inhibition / cholestasis risk.
    pub bsep_cholestasis_risk: bool,
    pub herg_risk: HergRisk,
    pub pfizer_3_75_pass: bool,
    pub gsk_4_400_pass: bool,
    /// Composite developability & organ-safety score (`0..=100`, higher = safer / more developable).
    pub composite_safety_score: f64,
}

/// Evaluates Butler & Dressman (2010) `DCS` oral biopharmaceutics class (`SLAD`, `Do_500`, `P_eff`)
/// and preclinical organ-safety liabilities (`DILI` Rule-of-Two + reactive alerts, `Ploemen CAD`
/// phospholipidosis, and `Pedersen BSEP` cholestasis) at a specified daily oral dose (`dose_mg`).
pub fn evaluate_dcs_and_safety(
    mol: &Molecule,
    prof: &PhyschemProfile,
    admet: &AdmetProfile,
    dose_mg: f64,
) -> DcsAndSafetyAudit {
    let dose = dose_mg.clamp(0.1, 2000.0);

    // Biorelevant FaSSIF bile-salt micellar enhancement over neat aqueous ESOL solubility:
    // Lipophilic compounds (cLogP > 1.5) partition into 3 mM NaTC/lecithin micelles (Ottaviani 2010).
    let micellar_boost = if prof.clogp > 1.5 {
        10f64.powf((0.42 * (prof.clogp - 1.5)).clamp(0.0, 1.85))
    } else {
        1.0
    };
    let ionization_boost =
        if prof.est_basic_pka >= 7.0 || (prof.clogp - prof.clogd_74).abs() >= 0.8 {
            1.65
        } else {
            1.0
        };
    let fassif_solubility_ug_ml =
        (admet.esol_ug_ml * micellar_boost * ionization_boost).clamp(0.05, 500_000.0);

    // Human jejunal effective permeability P_eff (10^-4 cm/s) calibrated to Winiwarter (1998) / Sun (2004):
    // Caffeine (TPSA ~62, HBD 0) -> P_eff ~2.3e-4 cm/s (DCS I); high-TPSA polar (>110 A^2, HBD>=3) -> <1.0 (DCS III/IV).
    let log10_peff = 0.95
        - 0.0095 * prof.tpsa
        - 0.14 * (prof.hbd as f64)
        + 0.16 * prof.clogd_74.clamp(-2.0, 4.5)
        - 0.0012 * (prof.mw - 300.0).max(0.0)
        - if admet.pgp_substrate { 0.22 } else { 0.0 };
    let peff_1e4_cm_s = 10f64.powf(log10_peff.clamp(-2.0, 1.25));

    // Intestinal absorption number An = 2 * P_eff * t_res / R_si
    // with t_res = 3.32 h = 11952 s, R_si = 1.75 cm, P_eff in cm/s = peff_1e4 * 1e-4.
    let absorption_number_an = (2.0 * (peff_1e4_cm_s * 1e-4) * 11_952.0) / 1.75;

    // Butler & Dressman 500 mL reference GI volume:
    // S_fassif in mg/mL = fassif_solubility_ug_ml / 1000.0
    let s_fassif_mg_ml = fassif_solubility_ug_ml / 1000.0;
    let dose_number_do500 = dose / (500.0 * s_fassif_mg_ml).max(1e-6);

    // Permeability multiplier M_p = An (bounded [1.0, 12.0] for high-perm sink dissolution)
    let mp = absorption_number_an.clamp(0.5, 12.0);
    let slad_mg = (s_fassif_mg_ml * 500.0 * mp).clamp(0.01, 50_000.0);

    let high_perm = peff_1e4_cm_s >= 1.0;
    let dcs_class = if dose_number_do500 <= 1.0 {
        if high_perm {
            DcsClass::ClassI
        } else {
            DcsClass::ClassIII
        }
    } else if high_perm {
        if dose <= slad_mg {
            DcsClass::ClassIIa
        } else {
            DcsClass::ClassIIb
        }
    } else {
        DcsClass::ClassIV
    };

    // Chen et al. (2013) FDA DILI Rule-of-Two: Daily Dose >= 100 mg & cLogP >= 3.0
    let dili_rule_of_two_risk = dose >= 100.0 && prof.clogp >= 3.0;

    // Reactive-metabolite / hepatotoxicity structural alerts
    let dili_patterns: [(&str, &str); 6] = [
        ("Aniline / Aromatic Amine", "[#6;a]-[NH2]"),
        ("Nitroaromatic", "[#6;a]-[N+](=O)[O-]"),
        ("Furan Ring", "c1ccoc1"),
        ("Thiophene Ring", "c1ccsc1"),
        ("Hydrazide / Hydrazine", "[#7]-[#7]"),
        ("Michael Acceptor Enone", "[#6]=[#6]-[#6]=O"),
    ];
    let mut dili_structural_alerts = Vec::new();
    for (label, pat) in dili_patterns {
        if let Ok(q) = compile_smarts(pat) {
            if match_smarts(mol, &q).matched {
                dili_structural_alerts.push(label.to_string());
            }
        }
    }

    let dili_risk = if (dili_rule_of_two_risk && !dili_structural_alerts.is_empty())
        || dili_structural_alerts.len() >= 2
        || (dose >= 250.0 && prof.clogp >= 4.0)
    {
        DiliRiskTier::High
    } else if dili_rule_of_two_risk || !dili_structural_alerts.is_empty() {
        DiliRiskTier::Moderate
    } else {
        DiliRiskTier::Low
    };

    // Ploemen et al. (2004) Cationic Amphiphilic Drug (CAD) phospholipidosis rule
    let cad_metric = prof.clogp * prof.clogp + prof.est_basic_pka * prof.est_basic_pka;
    let phospholipidosis_cad_risk =
        prof.clogp >= 2.0 && prof.est_basic_pka >= 7.4 && cad_metric >= 90.0;

    // Pedersen et al. (2013) BSEP bile-salt export pump inhibition risk
    let bsep_cholestasis_risk = prof.mw >= 400.0 && prof.clogp >= 3.0;

    // Composite Developability & Preclinical Safety Score (0..=100)
    let mut score: f64 = 100.0;
    score -= match dcs_class {
        DcsClass::ClassI => 0.0,
        DcsClass::ClassIIa => 10.0,
        DcsClass::ClassIIb => 22.0,
        DcsClass::ClassIII => 18.0,
        DcsClass::ClassIV => 34.0,
    };
    score -= match dili_risk {
        DiliRiskTier::Low => 0.0,
        DiliRiskTier::Moderate => 12.0,
        DiliRiskTier::High => 26.0,
    };
    if phospholipidosis_cad_risk {
        score -= 10.0;
    }
    if bsep_cholestasis_risk {
        score -= 8.0;
    }
    score -= match admet.herg_risk {
        HergRisk::Low => 0.0,
        HergRisk::Moderate => 8.0,
        HergRisk::High => 18.0,
    };
    if !admet.pfizer_3_75_pass {
        score -= 8.0;
    }
    if !admet.gsk_4_400_pass {
        score -= 4.0;
    }

    DcsAndSafetyAudit {
        name: mol.name.clone(),
        target: mol.target.clone(),
        smiles: mol.smiles.clone(),
        dose_mg: dose,
        esol_ug_ml: admet.esol_ug_ml,
        fassif_solubility_ug_ml,
        peff_1e4_cm_s,
        absorption_number_an,
        dose_number_do500,
        slad_mg,
        dcs_class,
        formulation_strategy: dcs_class.formulation_strategy().to_string(),
        dili_rule_of_two_risk,
        dili_structural_alerts,
        dili_risk,
        phospholipidosis_cad_risk,
        bsep_cholestasis_risk,
        herg_risk: admet.herg_risk,
        pfizer_3_75_pass: admet.pfizer_3_75_pass,
        gsk_4_400_pass: admet.gsk_4_400_pass,
        composite_safety_score: score.clamp(0.0, 100.0),
    }
}

/// Evaluates Butler & Dressman `DCS` developability and preclinical organ-safety across a dataset,
/// sorted from highest composite safety/developability score to lowest.
pub fn summarize_dataset_dcs_safety(
    mols: &[Molecule],
    profiles: &[PhyschemProfile],
    admet: &[AdmetProfile],
    dose_mg: f64,
) -> Vec<DcsAndSafetyAudit> {
    let n = mols.len().min(profiles.len()).min(admet.len());
    let mut rows: Vec<DcsAndSafetyAudit> = (0..n)
        .map(|i| evaluate_dcs_and_safety(&mols[i], &profiles[i], &admet[i], dose_mg))
        .collect();
    rows.sort_by(|a, b| {
        b.composite_safety_score
            .total_cmp(&a.composite_safety_score)
            .then_with(|| a.name.cmp(&b.name))
    });
    rows
}

/// Exports `DcsAndSafetyAudit` rows as a RFC-4180 CSV table.
pub fn export_dcs_safety_csv(rows: &[DcsAndSafetyAudit]) -> String {
    let mut out = String::from(
        "name,target,dose_mg,esol_ug_ml,fassif_ug_ml,peff_1e4_cm_s,absorption_number_an,dose_number_do500,slad_mg,dcs_class,dili_rule_of_two,dili_alerts,dili_risk,cad_phospholipidosis,bsep_risk,herg_risk,pfizer_3_75_pass,gsk_4_400_pass,composite_safety_score,formulation_strategy\n",
    );
    for r in rows {
        let alerts = if r.dili_structural_alerts.is_empty() {
            "None".to_string()
        } else {
            r.dili_structural_alerts.join("; ")
        };
        out.push_str(&format!(
            "\"{}\",\"{}\",{:.1},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{},{},\"{}\",{},{},{},{},{},{},{:.1},\"{}\"\n",
            r.name.replace('"', "\"\""),
            r.target.replace('"', "\"\""),
            r.dose_mg,
            r.esol_ug_ml,
            r.fassif_solubility_ug_ml,
            r.peff_1e4_cm_s,
            r.absorption_number_an,
            r.dose_number_do500,
            r.slad_mg,
            r.dcs_class.short_label(),
            r.dili_rule_of_two_risk,
            alerts.replace('"', "\"\""),
            r.dili_risk.label(),
            r.phospholipidosis_cad_risk,
            r.bsep_cholestasis_risk,
            r.herg_risk.label(),
            r.pfizer_3_75_pass,
            r.gsk_4_400_pass,
            r.composite_safety_score,
            r.formulation_strategy.replace('"', "\"\""),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::load_benchmark_26;
    use crate::mol_io::parse_smiles;
    use crate::physchem::evaluate_physchem;

    #[test]
    fn dcs_classifies_soluble_vs_lipophilic_and_dili_dose_threshold() {
        // Caffeine: small, soluble, permeable -> DCS I at 100 mg, Low DILI
        let caf = parse_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C").expect("parse caffeine");
        let caf_p = evaluate_physchem(&caf, 0);
        let caf_a = evaluate_admet(&caf, &caf_p);
        let caf_dcs = evaluate_dcs_and_safety(&caf, &caf_p, &caf_a, 100.0);
        assert_eq!(caf_dcs.dcs_class, DcsClass::ClassI);
        assert!(!caf_dcs.dili_rule_of_two_risk);
        assert_eq!(caf_dcs.dili_risk, DiliRiskTier::Low);
        assert!(caf_dcs.composite_safety_score >= 80.0);

        // Lipophilic aniline derivative: triggers DILI Rule-of-Two at 150 mg + Aniline alert -> High DILI
        let lipo = parse_smiles("Nc1ccc(cc1)c2ccc(cc2)CCCCCC").expect("parse lipophilic aniline");
        let lipo_p = evaluate_physchem(&lipo, 0);
        let lipo_a = evaluate_admet(&lipo, &lipo_p);
        let lipo_low = evaluate_dcs_and_safety(&lipo, &lipo_p, &lipo_a, 25.0);
        let lipo_high = evaluate_dcs_and_safety(&lipo, &lipo_p, &lipo_a, 150.0);
        assert!(!lipo_low.dili_rule_of_two_risk);
        assert!(lipo_high.dili_rule_of_two_risk);
        assert_eq!(lipo_high.dili_risk, DiliRiskTier::High);
        assert!(!lipo_high.dili_structural_alerts.is_empty());
        assert!(lipo_high.dose_number_do500 > lipo_low.dose_number_do500);
        assert!(lipo_high.composite_safety_score < caf_dcs.composite_safety_score);
    }

    #[test]
    fn dataset_dcs_safety_summary_and_csv_export_on_benchmark26() {
        let mols = load_benchmark_26();
        let profiles: Vec<_> = mols.iter().map(|m| evaluate_physchem(m, 0)).collect();
        let admet: Vec<_> = mols
            .iter()
            .zip(profiles.iter())
            .map(|(m, p)| evaluate_admet(m, p))
            .collect();
        let rows = summarize_dataset_dcs_safety(&mols, &profiles, &admet, 100.0);
        assert_eq!(rows.len(), mols.len());
        // Sorted descending by composite_safety_score
        for w in rows.windows(2) {
            assert!(w[0].composite_safety_score >= w[1].composite_safety_score);
        }
        let csv = export_dcs_safety_csv(&rows);
        assert!(csv.starts_with("name,target,dose_mg,esol_ug_ml,fassif_ug_ml"));
        assert_eq!(csv.lines().count(), rows.len() + 1);
    }
}
