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

//! Hussain & Rea (2010) (`https://pubmed.ncbi.nlm.nih.gov/20121245/`) Matched Molecular Pair (`MMP`)
//! R-group fragmentation & SAR transform engine:
//! 1. Single-cut acyclic heavy-bond fragmentation (`Core[*] + *[R]`, `|R| <= 12` heavy atoms).
//! 2. Implicit hydrogen `*[H]` ring/amine substituent sites (e.g. `Amoxapine *[H] >> Loxapine *[CH3]`).
//! 3. Symmetric twin-cut identical substituent exchanges (e.g. `PD-153035 2x*[OCH3] >> Compound 56 2x*[OCH2CH3]`).
//! 4. Generic cyclic skeleton core bioisosteres (e.g. `Rofecoxib >> Celecoxib >> Valdecoxib` & `Loxapine >> Clozapine`).

use crate::mol::{Element, Molecule};
use crate::physchem::PhyschemProfile;
use crate::scaffold::{murcko_signatures, wl_subgraph_hash};
use crate::DatasetAnalysis;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MmpKind {
    SingleCutRGroup,
    SymmetricTwinCut,
    CoreBioisostere,
}

impl MmpKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::SingleCutRGroup => "1-Cut R-Group",
            Self::SymmetricTwinCut => "Symmetric 2-Cut",
            Self::CoreBioisostere => "Core Bioisostere",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MatchedMolecularPair {
    pub mol_from: usize,
    pub mol_to: usize,
    pub target: String,
    pub kind: MmpKind,
    pub transform: String,
    pub core_label: String,
    pub delta_pact: f64,
    pub delta_clogp: f64,
    pub delta_tpsa: f64,
    pub delta_lle: f64,
}

#[derive(Clone, Debug)]
struct CutRecord {
    mol_idx: usize,
    core_formula: String,
    rgroup_label: String,
    kind: MmpKind,
}

/// Discovers intra-target Matched Molecular Pairs (`MMPs`) and core bioisosteres across `mols`.
pub fn discover_mmps(mols: &[Molecule], profiles: &[PhyschemProfile]) -> Vec<MatchedMolecularPair> {
    if mols.len() < 2 {
        return Vec::new();
    }

    // Limit MMP combinatorics cleanly if a synthetic 50,000-compound benchmark is loaded
    let active_len = mols.len().min(600);
    let mut cuts_by_core: BTreeMap<(String, u64), Vec<CutRecord>> = BTreeMap::new();

    for mi in 0..active_len {
        let mol = &mols[mi];
        let n = mol.atoms.len();
        if n < 3 {
            continue;
        }

        // 1. Single-cut acyclic bonds splitting molecule into Core (>= 55% heavy atoms) + R-group (<= 12 heavy atoms)
        let mut single_cuts_for_mol: Vec<(usize, Vec<bool>, String)> = Vec::new();

        for (bi, b) in mol.bonds.iter().enumerate() {
            if b.in_ring || b.aromatic || b.kekule_order != 1 {
                continue;
            }
            let comp_a = component_without_bond(mol, b.a, bi);
            let count_a = comp_a.iter().filter(|&&x| x).count();
            if count_a == 0 || count_a == n {
                continue; // Bridge check failed (still connected)
            }
            let count_b = n - count_a;

            // Test both directions if valid, though normally the larger side is Core
            for &(core_anchor, r_root, is_a_core) in &[(b.a, b.b, true), (b.b, b.a, false)] {
                let (core_cnt, r_cnt) = if is_a_core {
                    (count_a, count_b)
                } else {
                    (count_b, count_a)
                };
                if r_cnt > 12 || core_cnt < 6 || core_cnt < r_cnt {
                    continue;
                }
                let mut core_mask = vec![false; n];
                let mut r_mask = vec![false; n];
                for u in 0..n {
                    let in_a = comp_a[u];
                    if in_a == is_a_core {
                        core_mask[u] = true;
                    } else {
                        r_mask[u] = true;
                    }
                }
                let chash = rooted_core_hash(mol, &core_mask, &[core_anchor]);
                let cform = mask_formula(mol, &core_mask);
                let rlabel = format_rgroup_label(mol, &r_mask, r_root);

                cuts_by_core
                    .entry((mol.target.clone(), chash))
                    .or_default()
                    .push(CutRecord {
                        mol_idx: mi,
                        core_formula: cform,
                        rgroup_label: rlabel.clone(),
                        kind: MmpKind::SingleCutRGroup,
                    });
                single_cuts_for_mol.push((core_anchor, r_mask, rlabel));
            }
        }

        // 2. Implicit `*[H]` substituent sites on ring C-H or basic/secondary N-H atoms
        let full_mask = vec![true; n];
        let full_form = mask_formula(mol, &full_mask);
        for u in 0..n {
            if mol.atoms[u].total_h() > 0 && (mol.atoms[u].in_ring || mol.atoms[u].elem == Element::N) {
                let chash = rooted_core_hash(mol, &full_mask, &[u]);
                cuts_by_core
                    .entry((mol.target.clone(), chash))
                    .or_default()
                    .push(CutRecord {
                        mol_idx: mi,
                        core_formula: full_form.clone(),
                        rgroup_label: "*[H]".to_string(),
                        kind: MmpKind::SingleCutRGroup,
                    });
            }
        }

        // 3. Symmetric twin-cut identical R-groups (e.g. 6,7-dimethoxy vs 6,7-diethoxy quinazolines!)
        for p in 0..single_cuts_for_mol.len() {
            for q in (p + 1)..single_cuts_for_mol.len() {
                let (anc1, ref rmask1, ref rlab1) = single_cuts_for_mol[p];
                let (anc2, ref rmask2, ref rlab2) = single_cuts_for_mol[q];
                if anc1 == anc2 || rlab1 != rlab2 {
                    continue;
                }
                if (0..n).any(|u| rmask1[u] && rmask2[u]) {
                    continue;
                }
                let mut twin_core = vec![true; n];
                for u in 0..n {
                    if rmask1[u] || rmask2[u] {
                        twin_core[u] = false;
                    }
                }
                if twin_core.iter().filter(|&&x| x).count() < 6 {
                    continue;
                }
                let chash = rooted_core_hash(mol, &twin_core, &[anc1, anc2]);
                let cform = mask_formula(mol, &twin_core);
                cuts_by_core
                    .entry((mol.target.clone(), chash))
                    .or_default()
                    .push(CutRecord {
                        mol_idx: mi,
                        core_formula: cform,
                        rgroup_label: format!("2x {}", rlab1),
                        kind: MmpKind::SymmetricTwinCut,
                    });
            }
        }
    }

    let mut pairs_map: BTreeMap<(usize, usize), MatchedMolecularPair> = BTreeMap::new();

    for ((target, _), group) in &cuts_by_core {
        for i in 0..group.len() {
            for j in (i + 1)..group.len() {
                let a = &group[i];
                let b = &group[j];
                if a.mol_idx == b.mol_idx || a.rgroup_label == b.rgroup_label {
                    continue;
                }
                // Orient pair from lower potency -> higher potency so `delta_pact >= 0` shows potency-boosting transforms cleanly
                let (from_rec, to_rec) = if mols[a.mol_idx].pact <= mols[b.mol_idx].pact {
                    (a, b)
                } else {
                    (b, a)
                };
                let key = (from_rec.mol_idx, to_rec.mol_idx);
                let dp = mols[to_rec.mol_idx].pact - mols[from_rec.mol_idx].pact;
                let dlogp = profiles[to_rec.mol_idx].clogp - profiles[from_rec.mol_idx].clogp;
                let dtpsa = profiles[to_rec.mol_idx].tpsa - profiles[from_rec.mol_idx].tpsa;
                let dlle = profiles[to_rec.mol_idx].lle - profiles[from_rec.mol_idx].lle;

                let candidate = MatchedMolecularPair {
                    mol_from: from_rec.mol_idx,
                    mol_to: to_rec.mol_idx,
                    target: target.clone(),
                    kind: if a.kind == MmpKind::SymmetricTwinCut || b.kind == MmpKind::SymmetricTwinCut {
                        MmpKind::SymmetricTwinCut
                    } else {
                        MmpKind::SingleCutRGroup
                    },
                    transform: format!("{} >> {}", from_rec.rgroup_label, to_rec.rgroup_label),
                    core_label: format!("Core [{}]", from_rec.core_formula),
                    delta_pact: dp,
                    delta_clogp: dlogp,
                    delta_tpsa: dtpsa,
                    delta_lle: dlle,
                };

                let replace = match pairs_map.get(&key) {
                    None => true,
                    Some(existing) => {
                        // Prefer larger conserved core (smaller R-group label)
                        candidate.transform.len() < existing.transform.len()
                    }
                };
                if replace {
                    pairs_map.insert(key, candidate);
                }
            }
        }
    }

    // 4. Generic Cyclic Skeleton Bioisosteres (same target, identical carbon-normalized cyclic skeleton, different hetero-core!)
    let mut skel_groups: BTreeMap<(String, String), Vec<(usize, String, String)>> = BTreeMap::new();
    for mi in 0..active_len {
        let (fw_key, skel_key, fw_label, _) = murcko_signatures(&mols[mi]);
        if skel_key != "ACYCLIC" {
            skel_groups
                .entry((mols[mi].target.clone(), skel_key))
                .or_default()
                .push((mi, fw_key, fw_label));
        }
    }

    for ((target, _), members) in skel_groups {
        for i in 0..members.len() {
            for j in (i + 1)..members.len() {
                let (m1, ref fw1, ref lab1) = members[i];
                let (m2, ref fw2, ref lab2) = members[j];
                if fw1 == fw2 {
                    continue;
                }
                let (from_i, to_i, from_lab, to_lab) = if mols[m1].pact <= mols[m2].pact {
                    (m1, m2, lab1, lab2)
                } else {
                    (m2, m1, lab2, lab1)
                };
                let key = (from_i, to_i);
                pairs_map.entry(key).or_insert_with(|| MatchedMolecularPair {
                    mol_from: from_i,
                    mol_to: to_i,
                    target: target.clone(),
                    kind: MmpKind::CoreBioisostere,
                    transform: format!("{} >> {}", short_core_tag(from_lab), short_core_tag(to_lab)),
                    core_label: "Isosteric Cyclic Skeleton".to_string(),
                    delta_pact: mols[to_i].pact - mols[from_i].pact,
                    delta_clogp: profiles[to_i].clogp - profiles[from_i].clogp,
                    delta_tpsa: profiles[to_i].tpsa - profiles[from_i].tpsa,
                    delta_lle: profiles[to_i].lle - profiles[from_i].lle,
                });
            }
        }
    }

    let mut out: Vec<MatchedMolecularPair> = pairs_map.into_values().collect();
    out.sort_by(|a, b| {
        b.delta_pact
            .abs()
            .partial_cmp(&a.delta_pact.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

fn short_core_tag(label: &str) -> String {
    label
        .split_whitespace()
        .last()
        .map(|f| format!("Core[{}]", f))
        .unwrap_or_else(|| label.to_string())
}

fn component_without_bond(mol: &Molecule, start: usize, skip_bi: usize) -> Vec<bool> {
    let mut vis = vec![false; mol.atoms.len()];
    let mut q = VecDeque::new();
    vis[start] = true;
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        for &(v, bi) in &mol.adj[u] {
            if bi != skip_bi && !vis[v] {
                vis[v] = true;
                q.push_back(v);
            }
        }
    }
    vis
}

/// Canonical Weisfeiler-Lehman hash of `core_mask` distinguishing the attachment anchor atom(s).
fn rooted_core_hash(mol: &Molecule, mask: &[bool], anchors: &[usize]) -> u64 {
    let base = wl_subgraph_hash(mol, mask, false);
    // Refine with 4-hop WL centered on attachment points so ortho/meta/para regioisomers never collide!
    let n = mol.atoms.len();
    let mut colors = vec![0u64; n];
    for u in 0..n {
        if !mask[u] {
            continue;
        }
        let is_anc = anchors.contains(&u) as u64;
        let deg = mol.adj[u].iter().filter(|&&(v, _)| mask[v]).count() as u64;
        colors[u] = (mol.atoms[u].elem.atomic_number() as u64)
            ^ (deg << 8)
            ^ ((mol.atoms[u].aromatic as u64) << 16)
            ^ (is_anc * 0x517cc1b727220a95);
    }
    for _ in 0..5 {
        let mut next = colors.clone();
        for u in 0..n {
            if !mask[u] {
                continue;
            }
            let mut nbrs: Vec<u64> = mol.adj[u]
                .iter()
                .filter(|&&(v, _)| mask[v])
                .map(|&(v, bi)| colors[v].wrapping_mul(mol.bonds[bi].kekule_order as u64 + 3))
                .collect();
            nbrs.sort_unstable();
            let mut h = colors[u].wrapping_mul(0xbf58476d1ce4e5b9);
            for nc in nbrs {
                h = (h ^ nc).wrapping_mul(0x94d049bb133111eb);
            }
            next[u] = h ^ (h >> 29);
        }
        colors = next;
    }
    let mut anc_sigs: Vec<u64> = anchors.iter().map(|&a| colors[a]).collect();
    anc_sigs.sort_unstable();
    let mut out = base;
    for s in anc_sigs {
        out = (out ^ s).wrapping_mul(0x9e3779b97f4a7c15);
    }
    out ^ (out >> 31)
}

fn mask_formula(mol: &Molecule, mask: &[bool]) -> String {
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (u, &on) in mask.iter().enumerate() {
        if on && mol.atoms[u].elem != Element::H {
            *counts.entry(mol.atoms[u].elem.symbol()).or_insert(0) += 1;
        }
    }
    let mut s = String::new();
    if let Some(&c) = counts.get("C") {
        s.push('C');
        if c > 1 {
            s.push_str(&c.to_string());
        }
        counts.remove("C");
    }
    for (sym, cnt) in counts {
        s.push_str(sym);
        if cnt > 1 {
            s.push_str(&cnt.to_string());
        }
    }
    s
}

/// Formats readable medicinal-chemistry R-group shorthand (`*[Cl]`, `*[Br]`, `*[CF3]`, `*[OCH3]`, `*[OCH2CH3]`, `*[C#CH]`).
fn format_rgroup_label(mol: &Molecule, mask: &[bool], root: usize) -> String {
    let heavy_cnt = mask.iter().filter(|&&x| x).count();
    let r_elem = mol.atoms[root].elem;
    let r_h = mol.atoms[root].total_h();

    if heavy_cnt == 1 {
        let sym = r_elem.symbol();
        return match (r_elem, r_h) {
            (Element::C, 3) => "*[CH3]".to_string(),
            (Element::N, 2) => "*[NH2]".to_string(),
            (Element::O, 1) => "*[OH]".to_string(),
            (Element::S, 1) => "*[SH]".to_string(),
            _ => format!("*[{}]", sym),
        };
    }

    if heavy_cnt == 2 {
        let other = (0..mol.atoms.len())
            .find(|&u| mask[u] && u != root)
            .unwrap_or(root);
        let bi = mol.bond_between(root, other);
        let bsym = match bi.map(|b| mol.bonds[b].kekule_order).unwrap_or(1) {
            3 => "#",
            2 => "=",
            _ => "",
        };
        return format!(
            "*[{}{}{}]",
            atom_with_h(mol, root),
            bsym,
            atom_with_h(mol, other)
        );
    }

    if heavy_cnt == 3 {
        // Common 3-heavy groups: OCH2CH3, CF3 (4 heavy), C(=O)O, S(=O)2CH3, etc.
        let root_nbrs: Vec<usize> = mol.adj[root]
            .iter()
            .map(|&(v, _)| v)
            .filter(|&v| mask[v])
            .collect();
        if root_nbrs.len() == 1 {
            let mid = root_nbrs[0];
            if let Some(leaf) = (0..mol.atoms.len()).find(|&u| mask[u] && u != root && u != mid) {
                return format!(
                    "*[{}{}{}]",
                    atom_with_h(mol, root),
                    atom_with_h(mol, mid),
                    atom_with_h(mol, leaf)
                );
            }
        }
    }

    if heavy_cnt == 4 && r_elem == Element::C {
        let f_cnt = mol.adj[root]
            .iter()
            .filter(|&&(v, _)| mask[v] && mol.atoms[v].elem == Element::F)
            .count();
        if f_cnt == 3 {
            return "*[CF3]".to_string();
        }
    }

    let canon = wl_subgraph_hash(mol, mask, false) & 0xffff;
    format!("*[{}#{:04x}]", mask_formula(mol, mask), canon)
}

fn atom_with_h(mol: &Molecule, u: usize) -> String {
    let sym = mol.atoms[u].elem.symbol();
    let h = mol.atoms[u].total_h();
    if h == 0 {
        sym.to_string()
    } else if h == 1 {
        format!("{}H", sym)
    } else {
        format!("{}H{}", sym, h)
    }
}

/// Aggregated statistics for a recurring Hussain-Rea MMP or bioisosteric core transform.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MmpTransformSummary {
    pub kind: MmpKind,
    pub transform: String,
    pub pair_count: usize,
    pub target_count: usize,
    pub targets: Vec<String>,
    pub mean_delta_pact: f64,
    pub std_delta_pact: f64,
    pub min_delta_pact: f64,
    pub max_delta_pact: f64,
    pub mean_delta_clogp: f64,
    pub mean_delta_tpsa: f64,
    pub mean_delta_lle: f64,
    pub mean_delta_qed: f64,
    pub mean_delta_esol: f64,
    pub mean_delta_sa: f64,
    pub potency_gain_rate_pct: f64,
    pub lle_gain_rate_pct: f64,
    pub example_pairs: Vec<String>,
}

/// Aggregate individual MMP pairs into recurring medicinal-chemistry transform rules
/// with mean/range `ΔpAct`, `ΔcLogP`, `ΔTPSA`, `ΔLLE`, `ΔQED`, `ΔESOL`, and `ΔSA` statistics.
pub fn aggregate_mmp_transforms(ds: &DatasetAnalysis) -> Vec<MmpTransformSummary> {
    if ds.mmps.is_empty() {
        return Vec::new();
    }
    let mut grouped: BTreeMap<(u8, String), Vec<&MatchedMolecularPair>> = BTreeMap::new();
    for mmp in &ds.mmps {
        let k_ord = match mmp.kind {
            MmpKind::SingleCutRGroup => 0,
            MmpKind::SymmetricTwinCut => 1,
            MmpKind::CoreBioisostere => 2,
        };
        grouped
            .entry((k_ord, mmp.transform.clone()))
            .or_default()
            .push(mmp);
    }

    let mut out = Vec::with_capacity(grouped.len());
    for ((_, transform), pairs) in grouped {
        let kind = pairs[0].kind;
        let n = pairs.len() as f64;
        let mut target_set = BTreeSet::new();
        let mut dp_vals = Vec::with_capacity(pairs.len());
        let mut sum_dp = 0.0;
        let mut sum_dlogp = 0.0;
        let mut sum_dtpsa = 0.0;
        let mut sum_dlle = 0.0;
        let mut sum_dqed = 0.0;
        let mut sum_desol = 0.0;
        let mut sum_dsa = 0.0;
        let mut min_dp = f64::INFINITY;
        let mut max_dp = f64::NEG_INFINITY;
        let mut pact_gain_cnt = 0usize;
        let mut lle_gain_cnt = 0usize;

        for p in &pairs {
            target_set.insert(p.target.clone());
            dp_vals.push(p.delta_pact);
            sum_dp += p.delta_pact;
            sum_dlogp += p.delta_clogp;
            sum_dtpsa += p.delta_tpsa;
            sum_dlle += p.delta_lle;
            if p.delta_pact < min_dp {
                min_dp = p.delta_pact;
            }
            if p.delta_pact > max_dp {
                max_dp = p.delta_pact;
            }
            if p.delta_pact > 0.15 {
                pact_gain_cnt += 1;
            }
            if p.delta_lle > 0.15 {
                lle_gain_cnt += 1;
            }
            if let (Some(pf), Some(pt)) = (ds.profiles.get(p.mol_from), ds.profiles.get(p.mol_to)) {
                sum_dqed += pt.qed_mean - pf.qed_mean;
            }
            if let (Some(af), Some(at)) = (ds.admet.get(p.mol_from), ds.admet.get(p.mol_to)) {
                sum_desol += at.esol_logs - af.esol_logs;
            }
            if let (Some(sf), Some(st)) = (
                ds.synth_access.get(p.mol_from),
                ds.synth_access.get(p.mol_to),
            ) {
                sum_dsa += st.sa_score - sf.sa_score;
            }
        }

        let mean_dp = sum_dp / n;
        let var_dp = dp_vals
            .iter()
            .map(|&v| (v - mean_dp).powi(2))
            .sum::<f64>()
            / n;
        let mut examples: Vec<String> = Vec::new();
        for p in pairs.iter().take(3) {
            let from_name = ds
                .mols
                .get(p.mol_from)
                .map(|m| m.name.as_str())
                .unwrap_or("?");
            let to_name = ds
                .mols
                .get(p.mol_to)
                .map(|m| m.name.as_str())
                .unwrap_or("?");
            examples.push(format!("{from_name} -> {to_name} ({:+.2})", p.delta_pact));
        }

        out.push(MmpTransformSummary {
            kind,
            transform,
            pair_count: pairs.len(),
            target_count: target_set.len(),
            targets: target_set.into_iter().collect(),
            mean_delta_pact: mean_dp,
            std_delta_pact: var_dp.sqrt(),
            min_delta_pact: if min_dp.is_finite() { min_dp } else { 0.0 },
            max_delta_pact: if max_dp.is_finite() { max_dp } else { 0.0 },
            mean_delta_clogp: sum_dlogp / n,
            mean_delta_tpsa: sum_dtpsa / n,
            mean_delta_lle: sum_dlle / n,
            mean_delta_qed: sum_dqed / n,
            mean_delta_esol: sum_desol / n,
            mean_delta_sa: sum_dsa / n,
            potency_gain_rate_pct: (pact_gain_cnt as f64 / n) * 100.0,
            lle_gain_rate_pct: (lle_gain_cnt as f64 / n) * 100.0,
            example_pairs: examples,
        });
    }

    out.sort_by(|a, b| {
        b.pair_count
            .cmp(&a.pair_count)
            .then_with(|| {
                b.mean_delta_pact
                    .abs()
                    .partial_cmp(&a.mean_delta_pact.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.transform.cmp(&b.transform))
    });
    out
}

fn csv_escape(raw: &str) -> String {
    if raw.contains(',') || raw.contains('"') || raw.contains('\n') || raw.contains('\r') {
        format!("\"{}\"", raw.replace('"', "\"\""))
    } else {
        raw.to_string()
    }
}

fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Export all discovered individual Matched Molecular Pairs to RFC 4180 CSV.
pub fn export_mmps_csv(ds: &DatasetAnalysis) -> String {
    let mut out = String::from(
        "from_id,from_name,to_id,to_name,target,mode,transform,core_label,delta_pact,delta_clogp,delta_tpsa,delta_lle,delta_qed,delta_esol,delta_sa\n",
    );
    for p in &ds.mmps {
        let (fid, fname) = ds
            .mols
            .get(p.mol_from)
            .map(|m| (m.id.as_str(), m.name.as_str()))
            .unwrap_or(("", ""));
        let (tid, tname) = ds
            .mols
            .get(p.mol_to)
            .map(|m| (m.id.as_str(), m.name.as_str()))
            .unwrap_or(("", ""));
        let dqed = match (ds.profiles.get(p.mol_from), ds.profiles.get(p.mol_to)) {
            (Some(pf), Some(pt)) => pt.qed_mean - pf.qed_mean,
            _ => 0.0,
        };
        let desol = match (ds.admet.get(p.mol_from), ds.admet.get(p.mol_to)) {
            (Some(af), Some(at)) => at.esol_logs - af.esol_logs,
            _ => 0.0,
        };
        let dsa = match (ds.synth_access.get(p.mol_from), ds.synth_access.get(p.mol_to)) {
            (Some(sf), Some(st)) => st.sa_score - sf.sa_score,
            _ => 0.0,
        };
        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{},{},{:+.3},{:+.3},{:+.2},{:+.3},{:+.4},{:+.3},{:+.3}",
            csv_escape(fid),
            csv_escape(fname),
            csv_escape(tid),
            csv_escape(tname),
            csv_escape(&p.target),
            csv_escape(p.kind.label()),
            csv_escape(&p.transform),
            csv_escape(&p.core_label),
            p.delta_pact,
            p.delta_clogp,
            p.delta_tpsa,
            p.delta_lle,
            dqed,
            desol,
            dsa,
        );
    }
    out
}

/// Export aggregated MMP Transform Rules to RFC 4180 CSV.
pub fn export_mmp_transforms_csv(summaries: &[MmpTransformSummary]) -> String {
    let mut out = String::from(
        "mode,transform,pair_count,target_count,targets,mean_delta_pact,std_delta_pact,min_delta_pact,max_delta_pact,mean_delta_clogp,mean_delta_tpsa,mean_delta_lle,mean_delta_qed,mean_delta_esol,mean_delta_sa,potency_gain_rate_pct,lle_gain_rate_pct,examples\n",
    );
    for s in summaries {
        let targets_joined = s.targets.join(";");
        let examples_joined = s.example_pairs.join(" | ");
        let _ = writeln!(
            out,
            "{},{},{},{},{},{:+.3},{:.3},{:+.3},{:+.3},{:+.3},{:+.2},{:+.3},{:+.4},{:+.3},{:+.3},{:.1},{:.1},{}",
            csv_escape(s.kind.label()),
            csv_escape(&s.transform),
            s.pair_count,
            s.target_count,
            csv_escape(&targets_joined),
            s.mean_delta_pact,
            s.std_delta_pact,
            s.min_delta_pact,
            s.max_delta_pact,
            s.mean_delta_clogp,
            s.mean_delta_tpsa,
            s.mean_delta_lle,
            s.mean_delta_qed,
            s.mean_delta_esol,
            s.mean_delta_sa,
            s.potency_gain_rate_pct,
            s.lle_gain_rate_pct,
            csv_escape(&examples_joined),
        );
    }
    out
}

/// Export both individual MMPs and aggregated Transform Rule statistics to RFC 8259 JSON.
pub fn export_mmp_transforms_json(
    ds: &DatasetAnalysis,
    summaries: &[MmpTransformSummary],
) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"total_compounds\": {},", ds.mols.len());
    let _ = writeln!(out, "  \"total_mmps\": {},", ds.mmps.len());
    let _ = writeln!(out, "  \"unique_transforms\": {},", summaries.len());
    out.push_str("  \"transform_rules\": [\n");
    for (idx, s) in summaries.iter().enumerate() {
        let comma = if idx + 1 < summaries.len() { "," } else { "" };
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"mode\": \"{}\",", json_escape(s.kind.label()));
        let _ = writeln!(
            out,
            "      \"transform\": \"{}\",",
            json_escape(&s.transform)
        );
        let _ = writeln!(out, "      \"pair_count\": {},", s.pair_count);
        let _ = writeln!(out, "      \"target_count\": {},", s.target_count);
        let _ = writeln!(out, "      \"mean_delta_pact\": {:.4},", s.mean_delta_pact);
        let _ = writeln!(out, "      \"std_delta_pact\": {:.4},", s.std_delta_pact);
        let _ = writeln!(out, "      \"min_delta_pact\": {:.4},", s.min_delta_pact);
        let _ = writeln!(out, "      \"max_delta_pact\": {:.4},", s.max_delta_pact);
        let _ = writeln!(out, "      \"mean_delta_clogp\": {:.4},", s.mean_delta_clogp);
        let _ = writeln!(out, "      \"mean_delta_tpsa\": {:.3},", s.mean_delta_tpsa);
        let _ = writeln!(out, "      \"mean_delta_lle\": {:.4},", s.mean_delta_lle);
        let _ = writeln!(out, "      \"mean_delta_qed\": {:.4},", s.mean_delta_qed);
        let _ = writeln!(out, "      \"mean_delta_esol\": {:.4},", s.mean_delta_esol);
        let _ = writeln!(out, "      \"mean_delta_sa\": {:.4},", s.mean_delta_sa);
        let _ = writeln!(
            out,
            "      \"potency_gain_rate_pct\": {:.2},",
            s.potency_gain_rate_pct
        );
        let _ = writeln!(
            out,
            "      \"lle_gain_rate_pct\": {:.2}",
            s.lle_gain_rate_pct
        );
        let _ = writeln!(out, "    }}{comma}");
    }
    out.push_str("  ]\n}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_benchmark_26, parse_smiles};

    #[test]
    fn test_mmp_transform_aggregation_and_exports() {
        let mols = load_benchmark_26();
        let ds = DatasetAnalysis::from_molecules(mols, 0.30, 6.0);
        assert!(!ds.mmps.is_empty());

        let summaries = aggregate_mmp_transforms(&ds);
        assert!(!summaries.is_empty());
        let total_pairs: usize = summaries.iter().map(|s| s.pair_count).sum();
        assert_eq!(total_pairs, ds.mmps.len());

        let pairs_csv = export_mmps_csv(&ds);
        assert_eq!(pairs_csv.lines().count(), ds.mmps.len() + 1);

        let rules_csv = export_mmp_transforms_csv(&summaries);
        assert_eq!(rules_csv.lines().count(), summaries.len() + 1);

        let rules_json = export_mmp_transforms_json(&ds, &summaries);
        assert!(rules_json.contains("\"unique_transforms\""));
        assert!(rules_json.contains("\"transform_rules\""));
    }

    #[test]
    fn test_mmp_transform_aggregation_recurring_h_to_methyl_rule() {
        let mut a1 = parse_smiles("c1ccccc1N").expect("valid");
        a1.id = "A1".to_string();
        a1.name = "Aniline-1".to_string();
        a1.target = "T1".to_string();
        a1.pact = 6.0;

        let mut a2 = parse_smiles("Cc1ccccc1N").expect("valid");
        a2.id = "A2".to_string();
        a2.name = "Toluidine-1".to_string();
        a2.target = "T1".to_string();
        a2.pact = 7.2;

        let mut b1 = parse_smiles("Nc1ccc(O)cc1").expect("valid");
        b1.id = "B1".to_string();
        b1.name = "Aminophenol-1".to_string();
        b1.target = "T2".to_string();
        b1.pact = 5.5;

        let mut b2 = parse_smiles("Cc1cc(O)ccc1N").expect("valid");
        b2.id = "B2".to_string();
        b2.name = "Methylaminophenol-1".to_string();
        b2.target = "T2".to_string();
        b2.pact = 6.5;

        let ds = DatasetAnalysis::from_molecules(vec![a1, a2, b1, b2], 0.30, 6.0);
        let summaries = aggregate_mmp_transforms(&ds);
        let h_to_ch3 = summaries
            .iter()
            .find(|s| s.transform == "*[H] >> *[CH3]")
            .expect("expected *[H] >> *[CH3] rule across 2 targets");
        assert_eq!(h_to_ch3.pair_count, 2);
        assert_eq!(h_to_ch3.target_count, 2);
        assert!((h_to_ch3.mean_delta_pact - 1.1).abs() < 1e-6);
        assert!((h_to_ch3.potency_gain_rate_pct - 100.0).abs() < 1e-6);
    }
}
