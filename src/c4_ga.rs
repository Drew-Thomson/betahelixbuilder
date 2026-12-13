//! Multi-niche Memetic Genetic Algorithm + MAP-Elites targeting parallel `C4` tetramers.
//!
//! Directly evolves sequences across three repetitiveness tiers (`strict_4x`, `period_2`,
//! `free_axial`) and five aromatic placement families (`periph_right`, `periph_left`, `dual_rim`,
//! `center_only`, `core_and_rim`) using 2-tier 3D `dASPR` + `BUDEFF` fitness with rotational
//! anti-inversion bounds (`aligned_phi_deg ± max_phi_dev_deg`), followed by full 8-state DE
//! validation (`C2, D1, C3, D2, C4, C5, C6, D3`) with `C4` as the sole target state.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use nalgebra::{Point3, distance};
use rand::Rng;
use rand::SeedableRng;
use rand::seq::IndexedRandom;
use rand_chacha::ChaCha8Rng;
use rayon::ThreadPoolBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::abcdef::r_min_safe_for_sym;
use crate::bundle::{build_bundle, bundle_target_sequences};
use crate::checkpoint::{CheckpointStore, ShardSpec};
use crate::design::{PairSurrogateModel, residue_formal_charge};
use crate::diversity::{DiversityConfig, select_diverse_top_n, sequence_identity};
use crate::energy::{EnergyOptions, ForceField, ScoredStructure, compute_buried_sasa, evaluate_bundle};
use crate::input::{
    BundleSpec, CCap, CanonicalResidue, Chirality, HelixParams, HelixPlacementParams, NCap,
    Orientation, Symmetry, TwistMode,
};
use crate::oligomer::{
    OligomerError, OligomerState, POLAR_EXTERIOR, RepeatSchedule, estimated_major_radius_for_sym,
    format_capped_sequence, indices_to_sequence, measure_min_ca_distance, net_charge_of, res_idx,
    score_monomer_right_left_3d,
};
use crate::optimization::{
    ConvergenceStats, DeConfig, OptHelixSpec, OptObjective, OptimizeSpec, ParamValue,
    optimize_bundle,
};
use crate::probe::{AnchorParity, ProbeConfig, probe_pair_interactions};
use crate::sidechain::{DasprConfig, pack_bundle_to_structure, resolve_daspr_available};
use crate::triad::{
    StabilityScoreMode, TriadLayout, default_triad_states, measure_triad_orientation,
    sequence_sc_heavy_atoms, wrap_angle_180_deg,
};

const ALIPHATIC_POOL: [CanonicalResidue; 3] = [
    CanonicalResidue::Val,
    CanonicalResidue::Leu,
    CanonicalResidue::Ile,
];
const AROMATIC_POOL: [CanonicalResidue; 3] = [
    CanonicalResidue::Phe,
    CanonicalResidue::Tyr,
    CanonicalResidue::Trp,
];
const TRP_TYR_POOL: [CanonicalResidue; 2] = [CanonicalResidue::Trp, CanonicalResidue::Tyr];
const COMPACT_POOL: [CanonicalResidue; 3] = [
    CanonicalResidue::Ala,
    CanonicalResidue::Ser,
    CanonicalResidue::Thr,
];
const UNCHARGED_EXT_POOL: [CanonicalResidue; 6] = [
    CanonicalResidue::Gln,
    CanonicalResidue::Asn,
    CanonicalResidue::Ser,
    CanonicalResidue::Thr,
    CanonicalResidue::His,
    CanonicalResidue::Ala,
];
const POS_POOL: [CanonicalResidue; 2] = [CanonicalResidue::Lys, CanonicalResidue::Arg];
const NEG_POOL: [CanonicalResidue; 2] = [CanonicalResidue::Asp, CanonicalResidue::Glu];

/// Returns `true` when `aa` is an aromatic hydrophobic residue (`F`, `Y`, or `W`).
pub fn is_aromatic(aa: CanonicalResidue) -> bool {
    matches!(
        aa,
        CanonicalResidue::Phe | CanonicalResidue::Tyr | CanonicalResidue::Trp
    )
}

/// Returns `true` when `aa` is `Trp` or `Tyr` (near-UV / UV reporter aromatics).
pub fn is_trp_or_tyr(aa: CanonicalResidue) -> bool {
    matches!(aa, CanonicalResidue::Trp | CanonicalResidue::Tyr)
}

/// Returns `true` when `aa` is a hydrophobic core residue (`V, L, I, F, Y, W`).
pub fn is_hydrophobic_core(aa: CanonicalResidue) -> bool {
    matches!(
        aa,
        CanonicalResidue::Val
            | CanonicalResidue::Leu
            | CanonicalResidue::Ile
            | CanonicalResidue::Phe
            | CanonicalResidue::Tyr
            | CanonicalResidue::Trp
    )
}

/// Repetitiveness tier controlling how the 4 repeat-unit triads are coupled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum C4RepeatTier {
    /// All 4 repeat units carry the identical triad (`4x` repeat).
    Strict4x,
    /// Alternating `ABAB` repeat (`unit[2] = unit[0]`, `unit[3] = unit[1]`).
    Period2,
    /// All 4 repeat units evolve independently (axial tapers and mixed core/rim motifs).
    FreeAxial,
}

impl C4RepeatTier {
    /// Short CSV/subclass label (`strict_4x`, `period_2`, `free_axial`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Strict4x => "strict_4x",
            Self::Period2 => "period_2",
            Self::FreeAxial => "free_axial",
        }
    }

    /// Parses a tier from a CLI token.
    pub fn parse(raw: &str) -> Result<Self, OligomerError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict_4x" | "strict-4x" | "4x" => Ok(Self::Strict4x),
            "period_2" | "period-2" | "2x" | "abab" => Ok(Self::Period2),
            "free_axial" | "free-axial" | "free" => Ok(Self::FreeAxial),
            other => Err(OligomerError::InvalidConfig(format!(
                "unknown C4 GA repeat tier '{other}' (expected strict_4x, period_2, or free_axial)"
            ))),
        }
    }

    fn active_units(self) -> &'static [usize] {
        match self {
            Self::Strict4x => &[0],
            Self::Period2 => &[0, 1],
            Self::FreeAxial => &[0, 1, 2, 3],
        }
    }

    fn unit_weight(self) -> usize {
        match self {
            Self::Strict4x => 4,
            Self::Period2 => 2,
            Self::FreeAxial => 1,
        }
    }
}

/// Behavioral placement family describing where aromatic residues sit across the triad slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum C4PatternFamily {
    /// Aromatics confined to `outer_right` (`+57.1°` interface periphery).
    PeriphRight,
    /// Aromatics confined to `outer_left` (`-57.1°` interface periphery).
    PeriphLeft,
    /// Aromatics placed on both `outer_left` and `outer_right` rims (none at `center`).
    DualRim,
    /// Aromatics confined to `center` (`0°` core axis).
    CenterOnly,
    /// Hybrid placement with aromatics at both `center` and at least one outer rim.
    CoreAndRim,
}

impl C4PatternFamily {
    /// Short CSV/subclass label.
    pub fn label(self) -> &'static str {
        match self {
            Self::PeriphRight => "periph_right",
            Self::PeriphLeft => "periph_left",
            Self::DualRim => "dual_rim",
            Self::CenterOnly => "center_only",
            Self::CoreAndRim => "core_and_rim",
        }
    }

    /// Parses a placement family from a CLI token.
    pub fn parse(raw: &str) -> Result<Self, OligomerError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "periph_right" | "periph-right" => Ok(Self::PeriphRight),
            "periph_left" | "periph-left" => Ok(Self::PeriphLeft),
            "dual_rim" | "dual-rim" => Ok(Self::DualRim),
            "center_only" | "center-only" => Ok(Self::CenterOnly),
            "core_and_rim" | "core-and-rim" => Ok(Self::CoreAndRim),
            other => Err(OligomerError::InvalidConfig(format!(
                "unknown C4 GA pattern family '{other}' (expected periph_right, periph_left, dual_rim, center_only, or core_and_rim)"
            ))),
        }
    }

    /// Permitted triad slots (`0 = outer_left, 1 = center, 2 = outer_right`) carrying aromatics.
    fn permitted_arom_slots(self) -> &'static [usize] {
        match self {
            Self::PeriphRight => &[2],
            Self::PeriphLeft => &[0],
            Self::DualRim => &[0, 2],
            Self::CenterOnly => &[1],
            Self::CoreAndRim => &[0, 1, 2],
        }
    }

    /// All five placement families for balanced seeding and archive iteration.
    pub fn all() -> [Self; 5] {
        [
            Self::PeriphRight,
            Self::PeriphLeft,
            Self::DualRim,
            Self::CenterOnly,
            Self::CoreAndRim,
        ]
    }
}

/// Returns `true` when `(tier, family)` can fit within `max_aromatics` per chain
/// (and `1..=2` `Trp` in `center_only` when `center_require_trp` is active).
fn family_feasible_for_tier(
    tier: C4RepeatTier,
    family: C4PatternFamily,
    max_aromatics: usize,
    center_require_trp: bool,
) -> bool {
    if center_require_trp && family == C4PatternFamily::CenterOnly && tier == C4RepeatTier::Strict4x
    {
        return false;
    }
    let min_needed = match family {
        C4PatternFamily::DualRim | C4PatternFamily::CoreAndRim => 2 * tier.unit_weight(),
        C4PatternFamily::PeriphRight | C4PatternFamily::PeriphLeft | C4PatternFamily::CenterOnly => {
            tier.unit_weight()
        }
    };
    min_needed <= max_aromatics
}

/// Filters `allowed` pattern families to those realizable under `(tier, max_aromatics)`.
fn feasible_families_for_tier(
    tier: C4RepeatTier,
    allowed: &[C4PatternFamily],
    max_aromatics: usize,
    center_require_trp: bool,
) -> Vec<C4PatternFamily> {
    allowed
        .iter()
        .copied()
        .filter(|&fam| family_feasible_for_tier(tier, fam, max_aromatics, center_require_trp))
        .collect()
}

/// Inter-chain aromatic–aromatic ($\pi\text{–}\pi$) ring-contact summary across a 3D bundle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct C4AromContactMetrics {
    /// Distinct inter-chain aromatic residue pairs with min ring heavy-atom distance in `2.6..=4.5 Å`
    /// and ring-centroid distance `<= 6.5 Å`.
    pub interchain_arom_pairs_45: usize,
    /// Mean inter-chain aromatic contact partners per chain (`2 * pairs_45 / num_chains`).
    pub pairs_per_chain: f64,
    /// Minimum inter-chain aromatic ring heavy-atom distance (Å), or `999.0` if none exist.
    pub min_interchain_arom_dist_a: f64,
}

impl Default for C4AromContactMetrics {
    fn default() -> Self {
        Self {
            interchain_arom_pairs_45: 0,
            pairs_per_chain: 0.0,
            min_interchain_arom_dist_a: default_missing_dist(),
        }
    }
}

fn default_missing_dist() -> f64 {
    999.0
}

fn is_aromatic_ring_atom(res_name: &str, atom_name: &str) -> bool {
    let res = res_name.trim().to_ascii_uppercase();
    let atom = atom_name.trim().to_ascii_uppercase();
    match res.as_str() {
        "TRP" | "DTR" => matches!(
            atom.as_str(),
            "CG" | "CD1" | "CD2" | "NE1" | "CE2" | "CE3" | "CZ2" | "CZ3" | "CH2"
        ),
        "TYR" | "DTY" | "PHE" | "DPN" => {
            matches!(atom.as_str(), "CG" | "CD1" | "CD2" | "CE1" | "CE2" | "CZ")
        }
        _ => false,
    }
}

/// Measures direct inter-chain aromatic–aromatic ring contacts (`min_atom <= 4.5 Å`, `centroid <= 6.5 Å`).
pub fn measure_interchain_aromatic_contacts(structure: &ScoredStructure) -> C4AromContactMetrics {
    let mut per_chain_rings: Vec<Vec<(Vec<Point3<f64>>, Point3<f64>)>> =
        Vec::with_capacity(structure.chains.len());
    for chain in &structure.chains {
        let mut rings = Vec::new();
        for res in &chain.residues {
            let pts: Vec<Point3<f64>> = res
                .atoms
                .iter()
                .filter(|a| is_aromatic_ring_atom(&res.res_name, &a.atom_name))
                .map(|a| a.pos)
                .collect();
            if pts.len() >= 3 {
                let n = pts.len() as f64;
                let cx = pts.iter().map(|p| p.x).sum::<f64>() / n;
                let cy = pts.iter().map(|p| p.y).sum::<f64>() / n;
                let cz = pts.iter().map(|p| p.z).sum::<f64>() / n;
                rings.push((pts, Point3::new(cx, cy, cz)));
            }
        }
        per_chain_rings.push(rings);
    }

    let mut pairs_45 = 0usize;
    let mut min_dist = f64::INFINITY;
    for ci in 0..per_chain_rings.len() {
        for cj in (ci + 1)..per_chain_rings.len() {
            for (pts_a, ctr_a) in &per_chain_rings[ci] {
                for (pts_b, ctr_b) in &per_chain_rings[cj] {
                    let ctr_d = distance(ctr_a, ctr_b);
                    let mut pair_min = f64::INFINITY;
                    for pa in pts_a {
                        for pb in pts_b {
                            let d = distance(pa, pb);
                            if d < pair_min {
                                pair_min = d;
                            }
                        }
                    }
                    if pair_min < min_dist {
                        min_dist = pair_min;
                    }
                    if (2.6..=4.5).contains(&pair_min) && ctr_d <= 6.5 {
                        pairs_45 += 1;
                    }
                }
            }
        }
    }

    let pairs_per_chain = if structure.chains.is_empty() {
        0.0
    } else {
        (2.0 * pairs_45 as f64) / (structure.chains.len() as f64)
    };
    C4AromContactMetrics {
        interchain_arom_pairs_45: pairs_45,
        pairs_per_chain,
        min_interchain_arom_dist_a: if min_dist.is_finite() {
            min_dist
        } else {
            default_missing_dist()
        },
    }
}

/// Aromatic chemistry composition class across a candidate's triad.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum C4AromChem {
    /// Only `Trp` aromatics present.
    TrpOnly,
    /// Only `Tyr` / `Phe` aromatics present (no `Trp`).
    TyrPheOnly,
    /// Mix of `Trp` with `Tyr` and/or `Phe`.
    MixedArom,
}

impl C4AromChem {
    /// Short CSV/subclass label.
    pub fn label(self) -> &'static str {
        match self {
            Self::TrpOnly => "trp_only",
            Self::TyrPheOnly => "tyr_phe",
            Self::MixedArom => "mixed_arom",
        }
    }

    /// All three chemistry classes for balanced seeding.
    pub fn all() -> [Self; 3] {
        [Self::TrpOnly, Self::TyrPheOnly, Self::MixedArom]
    }
}

/// Classifies the aromatic placement family and chemistry class from per-unit triads.
pub fn classify_triad_pattern(triads: &[[CanonicalResidue; 3]; 4]) -> (C4PatternFamily, C4AromChem) {
    let mut has_left = false;
    let mut has_center = false;
    let mut has_right = false;
    let mut has_w = false;
    let mut has_yf = false;

    for unit in triads {
        if is_aromatic(unit[0]) {
            has_left = true;
        }
        if is_aromatic(unit[1]) {
            has_center = true;
        }
        if is_aromatic(unit[2]) {
            has_right = true;
        }
        for &aa in unit {
            if aa == CanonicalResidue::Trp {
                has_w = true;
            } else if matches!(aa, CanonicalResidue::Tyr | CanonicalResidue::Phe) {
                has_yf = true;
            }
        }
    }

    let family = if has_center && (has_left || has_right) {
        C4PatternFamily::CoreAndRim
    } else if has_center {
        C4PatternFamily::CenterOnly
    } else if has_left && has_right {
        C4PatternFamily::DualRim
    } else if has_left {
        C4PatternFamily::PeriphLeft
    } else {
        C4PatternFamily::PeriphRight
    };

    let chem = match (has_w, has_yf) {
        (true, false) => C4AromChem::TrpOnly,
        (false, true) => C4AromChem::TyrPheOnly,
        _ => C4AromChem::MixedArom,
    };
    (family, chem)
}

/// Configuration for the MAP-Elites memetic GA targeting parallel `C4` tetramers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct C4GaConfig {
    pub schedule: RepeatSchedule,
    pub n_cap: NCap,
    pub c_cap: CCap,
    /// Optional fixed N-terminal residues appended before the evolved repeat core (must have even length).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub n_cap_prefix: Vec<CanonicalResidue>,
    /// Optional fixed C-terminal residues appended after the evolved repeat core.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub c_cap_suffix: Vec<CanonicalResidue>,
    pub target_params: HelixParams,
    pub excluded_residues: Vec<CanonicalResidue>,
    pub repeat_tiers: Vec<C4RepeatTier>,
    pub allowed_pattern_families: Vec<C4PatternFamily>,
    pub arom_contact_weight: f64,
    pub min_interchain_arom_pairs: usize,
    pub ile_core_bias: f64,
    pub center_require_trp: bool,
    pub min_aromatics: usize,
    pub max_aromatics: usize,
    pub min_trp_tyr: usize,
    pub min_trp: usize,
    pub min_monomer_hand_gap: f64,
    pub max_phi_dev_deg: f64,
    pub lock_competitor_phi: bool,
    pub min_buried_hydro_ratio: f64,
    pub min_buried_hydro_sasa: f64,
    pub score_mode: StabilityScoreMode,
    pub interface_weight: f64,
    pub pack_weight: f64,
    pub sasa_weight: f64,
    pub selectivity_weight: f64,
    pub ga_selectivity_weight: f64,
    pub ga_pop_size: usize,
    pub ga_generations: usize,
    pub elites_per_niche: usize,
    pub top_de: usize,
    pub states: Vec<OligomerState>,
    pub de_pop_size: usize,
    pub de_generations: usize,
    pub early_stop_patience: Option<usize>,
    pub max_seq_identity: f64,
    pub tail_drop_tol_per_chain: f64,
    pub last_drop_tol_per_chain: f64,
    pub checkpoint_dir: Option<PathBuf>,
    pub resume: bool,
    pub shard: Option<ShardSpec>,
    pub seed: u64,
    pub threads: Option<usize>,
}

impl Default for C4GaConfig {
    fn default() -> Self {
        Self {
            schedule: RepeatSchedule::Repeat6x4,
            n_cap: NCap::Acetyl,
            c_cap: CCap::Amide,
            n_cap_prefix: Vec::new(),
            c_cap_suffix: Vec::new(),
            target_params: HelixParams::beta_6_3(),
            excluded_residues: Vec::new(),
            repeat_tiers: vec![
                C4RepeatTier::Strict4x,
                C4RepeatTier::Period2,
                C4RepeatTier::FreeAxial,
            ],
            allowed_pattern_families: C4PatternFamily::all().to_vec(),
            arom_contact_weight: 0.0,
            min_interchain_arom_pairs: 0,
            ile_core_bias: 0.0,
            center_require_trp: false,
            min_aromatics: 1,
            max_aromatics: 4,
            min_trp_tyr: 1,
            min_trp: 0,
            min_monomer_hand_gap: 5.0,
            max_phi_dev_deg: 30.0,
            lock_competitor_phi: true,
            min_buried_hydro_ratio: 0.60,
            min_buried_hydro_sasa: 0.0,
            score_mode: StabilityScoreMode::Extensive,
            interface_weight: 0.5,
            pack_weight: 1.0,
            sasa_weight: 0.15,
            selectivity_weight: 0.35,
            ga_selectivity_weight: 1.2,
            ga_pop_size: 80,
            ga_generations: 40,
            elites_per_niche: 6,
            top_de: 60,
            states: default_triad_states(),
            de_pop_size: 24,
            de_generations: 20,
            early_stop_patience: Some(6),
            max_seq_identity: 0.85,
            tail_drop_tol_per_chain: 0.25,
            last_drop_tol_per_chain: 0.05,
            checkpoint_dir: None,
            resume: false,
            shard: None,
            seed: 42,
            threads: None,
        }
    }
}

struct C4GaPools {
    aliphatic: Vec<CanonicalResidue>,
    aromatic: Vec<CanonicalResidue>,
    trp_tyr: Vec<CanonicalResidue>,
    trp_only: Vec<CanonicalResidue>,
    compact: Vec<CanonicalResidue>,
    triad_all: Vec<CanonicalResidue>,
    uncharged_ext: Vec<CanonicalResidue>,
    pos_choices: Vec<CanonicalResidue>,
    neg_choices: Vec<CanonicalResidue>,
    ext_spacer: Vec<CanonicalResidue>,
}

impl C4GaPools {
    fn for_config(config: &C4GaConfig) -> Self {
        let excluded: HashSet<CanonicalResidue> = config.excluded_residues.iter().copied().collect();
        let filter = |items: &[CanonicalResidue]| -> Vec<CanonicalResidue> {
            items
                .iter()
                .copied()
                .filter(|aa| !excluded.contains(aa))
                .collect()
        };
        let aliphatic = filter(&ALIPHATIC_POOL);
        let aromatic = filter(&AROMATIC_POOL);
        let trp_tyr = filter(&TRP_TYR_POOL);
        let trp_only = filter(&[CanonicalResidue::Trp]);
        let compact = filter(&COMPACT_POOL);
        let mut triad_all = Vec::with_capacity(aliphatic.len() + aromatic.len() + compact.len());
        triad_all.extend_from_slice(&aliphatic);
        triad_all.extend_from_slice(&aromatic);
        triad_all.extend_from_slice(&compact);
        Self {
            aliphatic,
            aromatic,
            trp_tyr,
            trp_only,
            compact,
            triad_all,
            uncharged_ext: filter(&UNCHARGED_EXT_POOL),
            pos_choices: filter(&POS_POOL),
            neg_choices: filter(&NEG_POOL),
            ext_spacer: filter(&POLAR_EXTERIOR),
        }
    }
}

fn pick_core_aliphatic(
    pools: &C4GaPools,
    config: &C4GaConfig,
    rng: &mut ChaCha8Rng,
) -> CanonicalResidue {
    if config.ile_core_bias > 0.0
        && pools.aliphatic.contains(&CanonicalResidue::Ile)
        && rng.random_bool(config.ile_core_bias)
    {
        CanonicalResidue::Ile
    } else {
        *pools.aliphatic.choose(rng).unwrap()
    }
}

/// Returns recommended appended end-cap sequences and pre-relaxed Tier-2 terminal dihedrals
/// `(n_cap_prefix, c_cap_suffix, n_term_dihedrals, c_term_dihedrals)` for `schedule`.
///
/// - `Repeat6x4` (`24` core): `Ac-PG-[core]-Np-NH2`
/// - `Repeat6766` (`25` core): `Ac-PG-[core]-nG-NH2`
pub fn recommended_endcaps_for_schedule(
    schedule: RepeatSchedule,
) -> (
    Vec<CanonicalResidue>,
    Vec<CanonicalResidue>,
    Vec<(f64, f64)>,
    Vec<(f64, f64)>,
) {
    match schedule {
        RepeatSchedule::Repeat6x4 => (
            vec![CanonicalResidue::Pro, CanonicalResidue::Gly],
            vec![CanonicalResidue::Asn, CanonicalResidue::Pro],
            vec![(-55.0, 109.0), (145.0, -114.0)],
            vec![(-89.5, 109.5), (59.3, -95.9)],
        ),
        RepeatSchedule::Repeat6766 => (
            vec![CanonicalResidue::Pro, CanonicalResidue::Gly],
            vec![CanonicalResidue::Asn, CanonicalResidue::Gly],
            vec![(-55.0, 109.0), (145.0, -114.0)],
            vec![(127.8, -98.1), (146.3, -86.2)],
        ),
        RepeatSchedule::Free => (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
    }
}

fn wrap_indices_with_caps(core_indices: &[usize], config: &C4GaConfig) -> Vec<usize> {
    let mut full = Vec::with_capacity(
        config.n_cap_prefix.len() + core_indices.len() + config.c_cap_suffix.len(),
    );
    full.extend(config.n_cap_prefix.iter().map(|&aa| res_idx(aa)));
    full.extend_from_slice(core_indices);
    full.extend(config.c_cap_suffix.iter().map(|&aa| res_idx(aa)));
    full
}

/// Validates a [`C4GaConfig`] before running search or packing.
pub fn validate_c4_ga_config(config: &C4GaConfig) -> Result<(), OligomerError> {
    if config.schedule == RepeatSchedule::Free {
        return Err(OligomerError::InvalidConfig(
            "C4GaConfig requires Repeat6x4 or Repeat6766".to_string(),
        ));
    }
    if !config.n_cap_prefix.len().is_multiple_of(2) {
        return Err(OligomerError::InvalidConfig(format!(
            "n_cap_prefix length must be even to preserve L-parity at core index 0, got {}",
            config.n_cap_prefix.len()
        )));
    }
    let len = config.schedule.total_length().expect("non-free schedule")
        + config.n_cap_prefix.len()
        + config.c_cap_suffix.len();
    config
        .target_params
        .validate(len)
        .map_err(|e| OligomerError::InvalidConfig(e.to_string()))?;
    if config.repeat_tiers.is_empty()
        || config.allowed_pattern_families.is_empty()
        || config.states.is_empty()
    {
        return Err(OligomerError::InvalidConfig(
            "repeat_tiers, allowed_pattern_families, and states must be non-empty".to_string(),
        ));
    }
    if !config.arom_contact_weight.is_finite() || config.arom_contact_weight < 0.0 {
        return Err(OligomerError::InvalidConfig(format!(
            "arom_contact_weight must be finite and >= 0, got {}",
            config.arom_contact_weight
        )));
    }
    if !config.ile_core_bias.is_finite() || !(0.0..=1.0).contains(&config.ile_core_bias) {
        return Err(OligomerError::InvalidConfig(format!(
            "ile_core_bias must be in [0, 1], got {}",
            config.ile_core_bias
        )));
    }
    if !config.states.iter().any(|s| s.symmetry == Symmetry::Cn(4)) {
        return Err(OligomerError::InvalidConfig(
            "states must include C4 for parallel tetramer targeting".to_string(),
        ));
    }
    if config.min_aromatics > config.max_aromatics || config.max_aromatics == 0 {
        return Err(OligomerError::InvalidConfig(format!(
            "require 0 <= min_aromatics <= max_aromatics and max_aromatics >= 1 (got {}..={})",
            config.min_aromatics, config.max_aromatics
        )));
    }
    if config.min_trp_tyr > config.max_aromatics || config.min_trp > config.max_aromatics {
        return Err(OligomerError::InvalidConfig(
            "min_trp_tyr and min_trp cannot exceed max_aromatics".to_string(),
        ));
    }
    if config.repeat_tiers.contains(&C4RepeatTier::Strict4x)
        && config.min_aromatics > 0
        && config.max_aromatics < 4
    {
        return Err(OligomerError::InvalidConfig(
            "Strict4x tier places aromatics in 4x copies, so max_aromatics >= 4 is required"
                .to_string(),
        ));
    }
    for &tier in &config.repeat_tiers {
        if feasible_families_for_tier(
            tier,
            &config.allowed_pattern_families,
            config.max_aromatics,
            config.center_require_trp,
        )
        .is_empty()
        {
            return Err(OligomerError::InvalidConfig(format!(
                "no allowed_pattern_families can fit within max_aromatics={} (center_require_trp={}) under repeat tier '{}'",
                config.max_aromatics,
                config.center_require_trp,
                tier.label()
            )));
        }
    }
    if !config.max_phi_dev_deg.is_finite()
        || config.max_phi_dev_deg <= 0.0
        || config.max_phi_dev_deg > 180.0
    {
        return Err(OligomerError::InvalidConfig(format!(
            "max_phi_dev_deg must be in (0, 180], got {}",
            config.max_phi_dev_deg
        )));
    }
    if !config.min_buried_hydro_ratio.is_finite()
        || !(0.0..=1.0).contains(&config.min_buried_hydro_ratio)
    {
        return Err(OligomerError::InvalidConfig(format!(
            "min_buried_hydro_ratio must be in [0, 1], got {}",
            config.min_buried_hydro_ratio
        )));
    }
    if config.ga_pop_size < 8 || config.ga_generations == 0 || config.top_de == 0 {
        return Err(OligomerError::InvalidConfig(
            "ga_pop_size >= 8, ga_generations >= 1, and top_de >= 1 required".to_string(),
        ));
    }
    if config.de_pop_size < 4 || config.de_generations == 0 {
        return Err(OligomerError::InvalidConfig(
            "de_pop_size >= 4 and de_generations >= 1 required".to_string(),
        ));
    }
    if !(config.max_seq_identity > 0.0 && config.max_seq_identity <= 1.0) {
        return Err(OligomerError::InvalidConfig(format!(
            "max_seq_identity must be in (0, 1], got {}",
            config.max_seq_identity
        )));
    }
    let pools = C4GaPools::for_config(config);
    if pools.aliphatic.is_empty()
        || pools.aromatic.is_empty()
        || pools.compact.is_empty()
        || pools.uncharged_ext.is_empty()
        || pools.pos_choices.is_empty()
        || pools.neg_choices.is_empty()
        || pools.ext_spacer.is_empty()
    {
        return Err(OligomerError::InvalidConfig(
            "excluded_residues leaves one or more required C4 GA residue pools empty".to_string(),
        ));
    }
    if config.min_trp_tyr > 0 && pools.trp_tyr.is_empty() {
        return Err(OligomerError::InvalidConfig(
            "min_trp_tyr > 0 requires Trp or Tyr not excluded".to_string(),
        ));
    }
    if config.min_trp > 0 && pools.trp_only.is_empty() {
        return Err(OligomerError::InvalidConfig(
            "min_trp > 0 requires Trp not excluded".to_string(),
        ));
    }
    if config.center_require_trp
        && config
            .allowed_pattern_families
            .contains(&C4PatternFamily::CenterOnly)
        && pools.trp_only.is_empty()
    {
        return Err(OligomerError::InvalidConfig(
            "center_require_trp requires Trp not excluded".to_string(),
        ));
    }
    if let Some(shard) = config.shard {
        ShardSpec::new(shard.index, shard.total).map_err(OligomerError::InvalidConfig)?;
    }
    Ok(())
}

/// Memetic chromosome encoding interfacial triads, exterior flanking charges, and `C4` geometry.
#[derive(Debug, Clone)]
struct C4GaChromosome {
    tier: C4RepeatTier,
    triads: [[CanonicalResidue; 3]; 4],
    left_flank: [CanonicalResidue; 4],
    right_flank: [CanonicalResidue; 4],
    back_ext: [CanonicalResidue; 4],
    spacer: CanonicalResidue,
    r_c4: f64,
    pitch_c4: f64,
    dphi_c4: f64,
}

impl C4GaChromosome {
    fn apply_tier_projection(&mut self) {
        match self.tier {
            C4RepeatTier::Strict4x => {
                for u in 1..4 {
                    self.triads[u] = self.triads[0];
                }
            }
            C4RepeatTier::Period2 => {
                self.triads[2] = self.triads[0];
                self.triads[3] = self.triads[1];
            }
            C4RepeatTier::FreeAxial => {}
        }
    }

    fn count_aromatics(&self) -> (usize, usize, usize) {
        let mut arom = 0usize;
        let mut wy = 0usize;
        let mut trp = 0usize;
        for unit in &self.triads {
            for &aa in unit {
                if is_aromatic(aa) {
                    arom += 1;
                }
                if is_trp_or_tyr(aa) {
                    wy += 1;
                }
                if aa == CanonicalResidue::Trp {
                    trp += 1;
                }
            }
        }
        (arom, wy, trp)
    }

    fn motif_code(&self) -> String {
        let unit_str = |u: usize| -> String {
            format!(
                "{}{}{}",
                self.triads[u][0].case_char(Chirality::L),
                self.triads[u][1].case_char(Chirality::L),
                self.triads[u][2].case_char(Chirality::L),
            )
        };
        match self.tier {
            C4RepeatTier::Strict4x => unit_str(0),
            C4RepeatTier::Period2 => format!("{}-{}", unit_str(0), unit_str(1)),
            C4RepeatTier::FreeAxial => {
                format!("{}-{}-{}-{}", unit_str(0), unit_str(1), unit_str(2), unit_str(3))
            }
        }
    }

    fn assemble(&self, layout: &TriadLayout) -> Vec<usize> {
        let mut idx = vec![0usize; layout.length];
        for t in 0..4 {
            idx[layout.left_flank_indices[t]] = res_idx(self.left_flank[t]);
            idx[layout.outer_left_indices[t]] = res_idx(self.triads[t][0]);
            idx[layout.center_indices[t]] = res_idx(self.triads[t][1]);
            idx[layout.outer_right_indices[t]] = res_idx(self.triads[t][2]);
            idx[layout.right_flank_indices[t]] = res_idx(self.right_flank[t]);
            idx[layout.back_ext_indices[t]] = res_idx(self.back_ext[t]);
        }
        for &sp in &layout.spacer_indices {
            idx[sp] = res_idx(self.spacer);
        }
        idx
    }

    fn clamp_geometry(&mut self, config: &C4GaConfig) {
        let r0 = estimated_major_radius_for_sym(Symmetry::Cn(4), &config.target_params);
        let r_min = r_min_safe_for_sym(Symmetry::Cn(4), &config.target_params) + 0.3;
        self.r_c4 = self.r_c4.clamp(r_min, (r0 + 3.5).max(r_min + 1.0));
        if self.pitch_c4 < 0.0 {
            self.pitch_c4 = self.pitch_c4.clamp(-450.0, -140.0);
        } else {
            self.pitch_c4 = self.pitch_c4.clamp(180.0, 1200.0);
        }
        self.dphi_c4 = self
            .dphi_c4
            .clamp(-config.max_phi_dev_deg, config.max_phi_dev_deg);
    }

    fn clear_disallowed_slots(
        &mut self,
        family: C4PatternFamily,
        pools: &C4GaPools,
        config: &C4GaConfig,
        rng: &mut ChaCha8Rng,
    ) {
        let permitted = family.permitted_arom_slots();
        for &u in self.tier.active_units() {
            if !permitted.contains(&0) && is_aromatic(self.triads[u][0]) {
                self.triads[u][0] = *pools.compact.choose(rng).unwrap();
            }
            if !permitted.contains(&1) && is_aromatic(self.triads[u][1]) {
                self.triads[u][1] = pick_core_aliphatic(pools, config, rng);
            }
            if !permitted.contains(&2) && is_aromatic(self.triads[u][2]) {
                self.triads[u][2] = *pools.compact.choose(rng).unwrap();
            }
        }
        self.apply_tier_projection();
    }

    fn count_active_slot_aromatics(&self) -> [usize; 3] {
        let mut counts = [0usize; 3];
        for &u in self.tier.active_units() {
            for s in 0..3 {
                if is_aromatic(self.triads[u][s]) {
                    counts[s] += 1;
                }
            }
        }
        counts
    }

    fn trim_excess_aromatics(
        &mut self,
        target_fam: C4PatternFamily,
        max_arom: usize,
        pools: &C4GaPools,
        config: &C4GaConfig,
        rng: &mut ChaCha8Rng,
    ) {
        let active = self.tier.active_units();
        loop {
            let (n_arom, _, _) = self.count_aromatics();
            if n_arom <= max_arom {
                break;
            }
            let slot_cnt = self.count_active_slot_aromatics();
            let mut safe_coords = Vec::new();
            let mut all_coords = Vec::new();
            for &u in active {
                for s in 0..3 {
                    if !is_aromatic(self.triads[u][s]) {
                        continue;
                    }
                    all_coords.push((u, s));
                    let keeps_family = match target_fam {
                        C4PatternFamily::DualRim => {
                            (s == 0 && slot_cnt[0] > 1) || (s == 2 && slot_cnt[2] > 1)
                        }
                        C4PatternFamily::CenterOnly => s == 1 && slot_cnt[1] > 1,
                        C4PatternFamily::PeriphLeft => s == 0 && slot_cnt[0] > 1,
                        C4PatternFamily::PeriphRight => s == 2 && slot_cnt[2] > 1,
                        C4PatternFamily::CoreAndRim => {
                            if s == 1 {
                                slot_cnt[1] > 1
                            } else {
                                slot_cnt[0] + slot_cnt[2] > 1
                            }
                        }
                    };
                    if keeps_family {
                        safe_coords.push((u, s));
                    }
                }
            }
            let pick = safe_coords.choose(rng).or_else(|| all_coords.choose(rng));
            if let Some(&(u, s)) = pick {
                self.triads[u][s] = if s == 1 {
                    pick_core_aliphatic(pools, config, rng)
                } else {
                    *pools.compact.choose(rng).unwrap()
                };
                self.apply_tier_projection();
            } else {
                break;
            }
        }
    }

    fn repair(&mut self, pools: &C4GaPools, config: &C4GaConfig, rng: &mut ChaCha8Rng) {
        self.clamp_geometry(config);
        self.apply_tier_projection();

        let feasible = {
            let f = feasible_families_for_tier(
                self.tier,
                &config.allowed_pattern_families,
                config.max_aromatics,
                config.center_require_trp,
            );
            if f.is_empty() {
                feasible_families_for_tier(
                    self.tier,
                    &C4PatternFamily::all(),
                    config.max_aromatics,
                    config.center_require_trp,
                )
            } else {
                f
            }
        };
        let has_any_arom = self.triads.iter().flatten().any(|&a| is_aromatic(a));
        let (cur_fam, _) = classify_triad_pattern(&self.triads);
        let target_fam = if has_any_arom && feasible.contains(&cur_fam) {
            cur_fam
        } else if cur_fam == C4PatternFamily::CoreAndRim
            && feasible.contains(&C4PatternFamily::DualRim)
        {
            C4PatternFamily::DualRim
        } else if feasible.contains(&cur_fam) {
            cur_fam
        } else {
            *feasible.choose(rng).unwrap()
        };

        let active = self.tier.active_units();
        let unit_w = self.tier.unit_weight();

        // 1. Clear slots outside `target_fam` and eliminate consecutive aromatic pairs.
        self.clear_disallowed_slots(target_fam, pools, config, rng);
        for &u in active {
            if is_aromatic(self.triads[u][1]) {
                if is_aromatic(self.triads[u][0]) {
                    self.triads[u][0] = *pools.aliphatic.choose(rng).unwrap();
                }
                if is_aromatic(self.triads[u][2]) {
                    self.triads[u][2] = *pools.aliphatic.choose(rng).unwrap();
                }
            }
        }
        self.apply_tier_projection();

        // 2. Enforce aromatic ceiling (`max_aromatics`) while preserving `target_fam`.
        self.trim_excess_aromatics(target_fam, config.max_aromatics, pools, config, rng);

        // 2b. Ensure `target_fam` structural slots are populated when aromatics are present/required.
        if config.max_aromatics > 0 {
            let pick_need_arom = |chrom: &Self, r: &mut ChaCha8Rng| -> CanonicalResidue {
                let (_, n_wy, n_trp) = chrom.count_aromatics();
                if n_trp < config.min_trp && !pools.trp_only.is_empty() {
                    CanonicalResidue::Trp
                } else if n_wy < config.min_trp_tyr && !pools.trp_tyr.is_empty() {
                    *pools.trp_tyr.choose(r).unwrap()
                } else {
                    *pools.aromatic.choose(r).unwrap()
                }
            };
            for _ in 0..4 {
                let slot_cnt = self.count_active_slot_aromatics();
                let missing_slot = match target_fam {
                    C4PatternFamily::PeriphRight if slot_cnt[2] == 0 => Some(2usize),
                    C4PatternFamily::PeriphLeft if slot_cnt[0] == 0 => Some(0usize),
                    C4PatternFamily::CenterOnly if slot_cnt[1] == 0 => Some(1usize),
                    C4PatternFamily::DualRim if slot_cnt[0] == 0 => Some(0usize),
                    C4PatternFamily::DualRim if slot_cnt[2] == 0 => Some(2usize),
                    C4PatternFamily::CoreAndRim if slot_cnt[1] == 0 => Some(1usize),
                    C4PatternFamily::CoreAndRim if slot_cnt[0] + slot_cnt[2] == 0 => {
                        Some(*[0usize, 2usize].choose(rng).unwrap())
                    }
                    _ => None,
                };
                let Some(req_s) = missing_slot else {
                    break;
                };
                let (cur_arom, _, _) = self.count_aromatics();
                if cur_arom + unit_w > config.max_aromatics {
                    self.trim_excess_aromatics(
                        target_fam,
                        config.max_aromatics.saturating_sub(unit_w),
                        pools,
                        config,
                        rng,
                    );
                }
                let aa = pick_need_arom(self, rng);
                let mut placed = false;
                for &u in active {
                    if is_aromatic(self.triads[u][req_s]) {
                        continue;
                    }
                    let conflict = match req_s {
                        0 => is_aromatic(self.triads[u][1]),
                        1 => is_aromatic(self.triads[u][0]) || is_aromatic(self.triads[u][2]),
                        _ => is_aromatic(self.triads[u][1]),
                    };
                    if !conflict {
                        self.triads[u][req_s] = aa;
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    let u = *active.choose(rng).unwrap();
                    if req_s == 1 {
                        self.triads[u][0] = *pools.compact.choose(rng).unwrap();
                        self.triads[u][2] = *pools.compact.choose(rng).unwrap();
                    } else {
                        self.triads[u][1] = pick_core_aliphatic(pools, config, rng);
                    }
                    self.triads[u][req_s] = aa;
                }
                self.apply_tier_projection();
            }
        }
        self.trim_excess_aromatics(target_fam, config.max_aromatics, pools, config, rng);

        // 3. Enforce aromatic floor (`min_aromatics`) strictly within `target_fam` permitted slots.
        let permitted = target_fam.permitted_arom_slots();
        for _ in 0..16 {
            let (n_arom, n_wy, n_trp) = self.count_aromatics();
            if n_arom >= config.min_aromatics {
                break;
            }
            if n_arom + unit_w > config.max_aromatics {
                break;
            }
            let need_trp = n_trp < config.min_trp;
            let need_wy = n_wy < config.min_trp_tyr;
            let pick_aa = if need_trp && !pools.trp_only.is_empty() {
                CanonicalResidue::Trp
            } else if need_wy && !pools.trp_tyr.is_empty() {
                *pools.trp_tyr.choose(rng).unwrap()
            } else {
                *pools.aromatic.choose(rng).unwrap()
            };

            let mut safe_slots = Vec::new();
            for &u in active {
                for &s in permitted {
                    if is_aromatic(self.triads[u][s]) {
                        continue;
                    }
                    let adj_conflict = match s {
                        0 => is_aromatic(self.triads[u][1]),
                        1 => is_aromatic(self.triads[u][0]) || is_aromatic(self.triads[u][2]),
                        _ => is_aromatic(self.triads[u][1]),
                    };
                    if !adj_conflict {
                        safe_slots.push((u, s));
                    }
                }
            }
            if let Some(&(u, s)) = safe_slots.choose(rng) {
                self.triads[u][s] = pick_aa;
            } else {
                let u = *active.choose(rng).unwrap();
                let s = *permitted.choose(rng).unwrap();
                if s == 1 {
                    self.triads[u][0] = *pools.compact.choose(rng).unwrap();
                    self.triads[u][2] = *pools.compact.choose(rng).unwrap();
                } else {
                    self.triads[u][1] = pick_core_aliphatic(pools, config, rng);
                }
                self.triads[u][s] = pick_aa;
            }
            self.apply_tier_projection();
        }

        // 4. Upgrade Phe -> Trp/Tyr (or Trp) when min_trp_tyr / min_trp is unmet.
        for _ in 0..8 {
            let (n_arom, n_wy, n_trp) = self.count_aromatics();
            if n_wy >= config.min_trp_tyr && n_trp >= config.min_trp {
                break;
            }
            let target_aa = if n_trp < config.min_trp && !pools.trp_only.is_empty() {
                CanonicalResidue::Trp
            } else if !pools.trp_tyr.is_empty() {
                *pools.trp_tyr.choose(rng).unwrap()
            } else {
                break;
            };
            let mut upgradeable = Vec::new();
            for &u in active {
                for &s in permitted {
                    let aa = self.triads[u][s];
                    if aa == CanonicalResidue::Phe
                        || (n_trp < config.min_trp && aa == CanonicalResidue::Tyr)
                    {
                        upgradeable.push((u, s));
                    }
                }
            }
            if let Some(&(u, s)) = upgradeable.choose(rng) {
                self.triads[u][s] = target_aa;
                self.apply_tier_projection();
            } else if n_arom + unit_w <= config.max_aromatics {
                let mut addable = Vec::new();
                for &u in active {
                    for &s in permitted {
                        if is_aromatic(self.triads[u][s]) {
                            continue;
                        }
                        let adj_conflict = match s {
                            0 => is_aromatic(self.triads[u][1]),
                            1 => {
                                is_aromatic(self.triads[u][0]) || is_aromatic(self.triads[u][2])
                            }
                            _ => is_aromatic(self.triads[u][1]),
                        };
                        if !adj_conflict {
                            addable.push((u, s));
                        }
                    }
                }
                if let Some(&(u, s)) = addable.choose(rng) {
                    self.triads[u][s] = target_aa;
                    self.apply_tier_projection();
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        // 4b. When center_require_trp is active on CenterOnly, enforce 1..=2 Trp at center.
        if config.center_require_trp
            && target_fam == C4PatternFamily::CenterOnly
            && !pools.trp_only.is_empty()
        {
            let non_trp_arom: Vec<CanonicalResidue> = pools
                .aromatic
                .iter()
                .copied()
                .filter(|&a| a != CanonicalResidue::Trp)
                .collect();
            let (_, _, n_trp_init) = self.count_aromatics();
            if n_trp_init == 0 {
                let center_aroms: Vec<usize> = active
                    .iter()
                    .copied()
                    .filter(|&u| is_aromatic(self.triads[u][1]))
                    .collect();
                if let Some(&u) = center_aroms.choose(rng) {
                    self.triads[u][1] = CanonicalResidue::Trp;
                } else {
                    let (cur_arom, _, _) = self.count_aromatics();
                    if cur_arom + unit_w > config.max_aromatics {
                        self.trim_excess_aromatics(
                            target_fam,
                            config.max_aromatics.saturating_sub(unit_w),
                            pools,
                            config,
                            rng,
                        );
                    }
                    let u = *active.choose(rng).unwrap();
                    self.triads[u][0] = *pools.compact.choose(rng).unwrap();
                    self.triads[u][2] = *pools.compact.choose(rng).unwrap();
                    self.triads[u][1] = CanonicalResidue::Trp;
                }
                self.apply_tier_projection();
            }
            for _ in 0..4 {
                let (cur_arom, _, n_trp) = self.count_aromatics();
                if n_trp <= 2 {
                    break;
                }
                let trp_units: Vec<usize> = active
                    .iter()
                    .copied()
                    .filter(|&u| self.triads[u][1] == CanonicalResidue::Trp)
                    .collect();
                let Some(&u) = trp_units.choose(rng) else {
                    break;
                };
                let must_keep_arom = cur_arom.saturating_sub(unit_w) < config.min_aromatics;
                self.triads[u][1] = if !non_trp_arom.is_empty()
                    && (must_keep_arom || rng.random_bool(0.5))
                {
                    *non_trp_arom.choose(rng).unwrap()
                } else {
                    pick_core_aliphatic(pools, config, rng)
                };
                self.apply_tier_projection();
            }
        }

        // 5. Ensure every repeat unit retains at least one hydrophobic core residue.
        for &u in active {
            if !self.triads[u].iter().any(|&aa| is_hydrophobic_core(aa)) {
                self.triads[u][1] = pick_core_aliphatic(pools, config, rng);
            }
        }
        self.apply_tier_projection();

        // 6. Enforce exterior charge count (>= 2) and net charge in [-2, +4].
        let count_charges = |c: &Self| -> (i32, usize) {
            let mut q = 0i32;
            let mut n_chg = 0usize;
            for t in 0..4 {
                for aa in [c.left_flank[t], c.right_flank[t], c.back_ext[t]] {
                    let fq = residue_formal_charge(aa);
                    q += fq;
                    if fq != 0 {
                        n_chg += 1;
                    }
                }
            }
            q += (config.schedule.spacer_indices().len() as i32) * residue_formal_charge(c.spacer);
            (q, n_chg)
        };

        let (_, mut n_chg) = count_charges(self);
        if n_chg < 2 {
            self.left_flank[1] = *pools.pos_choices.choose(rng).unwrap();
            self.right_flank[1] = *pools.neg_choices.choose(rng).unwrap();
        }
        for _ in 0..24 {
            let (q, cnt) = count_charges(self);
            n_chg = cnt;
            if (-2..=4).contains(&q) && n_chg >= 2 {
                break;
            }
            if q > 4 {
                let mut pos_sites = Vec::new();
                for t in 0..4 {
                    if residue_formal_charge(self.left_flank[t]) > 0 {
                        pos_sites.push((0usize, t));
                    }
                    if residue_formal_charge(self.right_flank[t]) > 0 {
                        pos_sites.push((1usize, t));
                    }
                    if residue_formal_charge(self.back_ext[t]) > 0 {
                        pos_sites.push((2usize, t));
                    }
                }
                if let Some(&(slot, t)) = pos_sites.choose(rng) {
                    let rep = if n_chg > 2 {
                        *pools.uncharged_ext.choose(rng).unwrap()
                    } else {
                        *pools.neg_choices.choose(rng).unwrap()
                    };
                    match slot {
                        0 => self.left_flank[t] = rep,
                        1 => self.right_flank[t] = rep,
                        _ => self.back_ext[t] = rep,
                    }
                } else {
                    self.right_flank[rng.random_range(0..4)] = *pools.neg_choices.choose(rng).unwrap();
                }
            } else if q < -2 {
                let mut neg_sites = Vec::new();
                for t in 0..4 {
                    if residue_formal_charge(self.left_flank[t]) < 0 {
                        neg_sites.push((0usize, t));
                    }
                    if residue_formal_charge(self.right_flank[t]) < 0 {
                        neg_sites.push((1usize, t));
                    }
                    if residue_formal_charge(self.back_ext[t]) < 0 {
                        neg_sites.push((2usize, t));
                    }
                }
                if let Some(&(slot, t)) = neg_sites.choose(rng) {
                    let rep = if n_chg > 2 {
                        *pools.uncharged_ext.choose(rng).unwrap()
                    } else {
                        *pools.pos_choices.choose(rng).unwrap()
                    };
                    match slot {
                        0 => self.left_flank[t] = rep,
                        1 => self.right_flank[t] = rep,
                        _ => self.back_ext[t] = rep,
                    }
                } else {
                    self.left_flank[rng.random_range(0..4)] = *pools.pos_choices.choose(rng).unwrap();
                }
            } else {
                self.left_flank[0] = *pools.pos_choices.choose(rng).unwrap();
                self.right_flank[0] = *pools.neg_choices.choose(rng).unwrap();
            }
        }
    }

    fn random_seeded(
        tier: C4RepeatTier,
        family: C4PatternFamily,
        chem: C4AromChem,
        pools: &C4GaPools,
        config: &C4GaConfig,
        rng: &mut ChaCha8Rng,
    ) -> Self {
        let pick_arom = |r: &mut ChaCha8Rng| -> CanonicalResidue {
            match chem {
                C4AromChem::TrpOnly if !pools.trp_only.is_empty() => CanonicalResidue::Trp,
                C4AromChem::TyrPheOnly => {
                    let yf: Vec<_> = pools
                        .aromatic
                        .iter()
                        .copied()
                        .filter(|&a| a != CanonicalResidue::Trp)
                        .collect();
                    *yf.choose(r)
                        .unwrap_or_else(|| pools.aromatic.choose(r).unwrap())
                }
                _ => *pools.aromatic.choose(r).unwrap(),
            }
        };

        let effective_family = if family_feasible_for_tier(
            tier,
            family,
            config.max_aromatics,
            config.center_require_trp,
        ) {
            family
        } else {
            let feas = feasible_families_for_tier(
                tier,
                &config.allowed_pattern_families,
                config.max_aromatics,
                config.center_require_trp,
            );
            *feas.choose(rng).unwrap_or(&C4PatternFamily::DualRim)
        };

        let same_turn_dual = rng.random_bool(0.5);
        let staggered_u = rng.random_range(0..3);
        let swap_rims = rng.random_bool(0.5);
        let two_same_turns = config.max_aromatics >= 4 && rng.random_bool(0.5);
        let mut active_mask = [false; 4];
        let mut partner_mask = [false; 4];
        let pick_non_trp_arom = |r: &mut ChaCha8Rng| -> CanonicalResidue {
            let yf: Vec<_> = pools
                .aromatic
                .iter()
                .copied()
                .filter(|&a| a != CanonicalResidue::Trp)
                .collect();
            *yf.choose(r)
                .unwrap_or_else(|| pools.aromatic.choose(r).unwrap())
        };
        let pick_buttress = |c: CanonicalResidue, r: &mut ChaCha8Rng| -> CanonicalResidue {
            if r.random_bool(0.35) {
                let il: Vec<_> = pools
                    .aliphatic
                    .iter()
                    .copied()
                    .filter(|&a| matches!(a, CanonicalResidue::Ile | CanonicalResidue::Leu))
                    .collect();
                *il.choose(r).unwrap_or(&c)
            } else {
                c
            }
        };

        match effective_family {
            C4PatternFamily::DualRim if tier == C4RepeatTier::FreeAxial => {
                if same_turn_dual {
                    let u0 = rng.random_range(0..4);
                    active_mask[u0] = true;
                    if two_same_turns {
                        let u1 = if !active_mask[(u0 + 2) % 4] && rng.random_bool(0.6) {
                            (u0 + 2) % 4
                        } else {
                            let mut alt = rng.random_range(0..4);
                            while alt == u0 {
                                alt = rng.random_range(0..4);
                            }
                            alt
                        };
                        active_mask[u1] = true;
                    }
                }
            }
            C4PatternFamily::CenterOnly if tier == C4RepeatTier::FreeAxial => {
                if config.center_require_trp {
                    let n_trp_u = if config.max_aromatics >= 2 && rng.random_bool(0.5) {
                        2
                    } else {
                        1
                    };
                    for _ in 0..12 {
                        let idx = rng.random_range(0..4);
                        active_mask[idx] = true;
                        if active_mask.iter().filter(|&&b| b).count() >= n_trp_u {
                            break;
                        }
                    }
                    let rem_max = config.max_aromatics.saturating_sub(n_trp_u).min(2);
                    if !matches!(chem, C4AromChem::TrpOnly) && rem_max > 0 {
                        let n_yf = rng.random_range(1..=rem_max);
                        for _ in 0..12 {
                            let idx = rng.random_range(0..4);
                            if !active_mask[idx] {
                                partner_mask[idx] = true;
                            }
                            if partner_mask.iter().filter(|&&b| b).count() >= n_yf {
                                break;
                            }
                        }
                    }
                } else {
                    let max_u = config.max_aromatics.clamp(1, 4);
                    let min_u = config.min_aromatics.clamp(1, max_u);
                    let n_u = rng.random_range(min_u..=max_u);
                    for _ in 0..12 {
                        let idx = rng.random_range(0..4);
                        active_mask[idx] = true;
                        if active_mask.iter().filter(|&&b| b).count() >= n_u {
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
        let period2_both_center =
            tier == C4RepeatTier::Period2 && config.max_aromatics >= 4 && rng.random_bool(0.5);
        let single_buttress_u = rng.random_range(0..4);

        let mut triads = [[CanonicalResidue::Ala; 3]; 4];
        for u in 0..4 {
            let alip = pick_core_aliphatic(pools, config, rng);
            let c1 = *pools.compact.choose(rng).unwrap();
            let c2 = *pools.compact.choose(rng).unwrap();
            let ar1 = pick_arom(rng);
            let ar2 = pick_arom(rng);
            triads[u] = match effective_family {
                C4PatternFamily::PeriphRight => [c1, alip, ar1],
                C4PatternFamily::PeriphLeft => [ar1, alip, c2],
                C4PatternFamily::DualRim => match tier {
                    C4RepeatTier::Period2 => {
                        if same_turn_dual {
                            if u % 2 == 0 {
                                [ar1, alip, ar2]
                            } else {
                                [c1, alip, c2]
                            }
                        } else if (u % 2 == 0) ^ swap_rims {
                            [ar1, alip, pick_buttress(c2, rng)]
                        } else {
                            [pick_buttress(c1, rng), alip, ar2]
                        }
                    }
                    _ => {
                        if same_turn_dual {
                            if active_mask[u] {
                                [ar1, alip, ar2]
                            } else {
                                [c1, alip, c2]
                            }
                        } else if u == staggered_u {
                            if swap_rims {
                                [pick_buttress(c1, rng), alip, ar2]
                            } else {
                                [ar1, alip, pick_buttress(c2, rng)]
                            }
                        } else if u == staggered_u + 1 {
                            if swap_rims {
                                [ar1, alip, pick_buttress(c2, rng)]
                            } else {
                                [pick_buttress(c1, rng), alip, ar2]
                            }
                        } else {
                            [pick_buttress(c1, rng), alip, c2]
                        }
                    }
                },
                C4PatternFamily::CenterOnly => {
                    if config.center_require_trp {
                        let rim_r = if u == single_buttress_u {
                            pick_buttress(c2, rng)
                        } else {
                            c2
                        };
                        match tier {
                            C4RepeatTier::Period2 => {
                                if u % 2 == 0 {
                                    [c1, CanonicalResidue::Trp, rim_r]
                                } else {
                                    let p = if matches!(chem, C4AromChem::MixedArom)
                                        && config.max_aromatics >= 4
                                        && rng.random_bool(0.65)
                                    {
                                        pick_non_trp_arom(rng)
                                    } else {
                                        alip
                                    };
                                    [c1, p, c2]
                                }
                            }
                            _ => {
                                let center_aa = if active_mask[u] {
                                    CanonicalResidue::Trp
                                } else if partner_mask[u] {
                                    pick_non_trp_arom(rng)
                                } else {
                                    alip
                                };
                                [c1, center_aa, rim_r]
                            }
                        }
                    } else {
                        match tier {
                            C4RepeatTier::Strict4x => [c1, ar1, c2],
                            C4RepeatTier::Period2 => {
                                if period2_both_center || u % 2 == 0 {
                                    [c1, ar1, c2]
                                } else {
                                    [c1, alip, c2]
                                }
                            }
                            C4RepeatTier::FreeAxial => {
                                if active_mask[u] {
                                    [c1, ar1, c2]
                                } else {
                                    [c1, alip, c2]
                                }
                            }
                        }
                    }
                }
                C4PatternFamily::CoreAndRim => {
                    if u % 2 == 0 {
                        [c1, ar1, c2]
                    } else {
                        [c1, alip, ar2]
                    }
                }
            };
        }

        let parallel_bias = rng.random_bool(0.65);
        let mut left_flank = [CanonicalResidue::Gln; 4];
        let mut right_flank = [CanonicalResidue::Gln; 4];
        let mut back_ext = [CanonicalResidue::Gln; 4];
        let base_l = *pools.uncharged_ext.choose(rng).unwrap();
        let base_r = *pools.uncharged_ext.choose(rng).unwrap();
        let base_b = *pools.uncharged_ext.choose(rng).unwrap();
        for t in 0..4 {
            left_flank[t] = if rng.random_bool(0.55) {
                if parallel_bias || rng.random_bool(0.5) {
                    *pools.pos_choices.choose(rng).unwrap()
                } else {
                    *pools.neg_choices.choose(rng).unwrap()
                }
            } else {
                base_l
            };
            right_flank[t] = if rng.random_bool(0.55) {
                if parallel_bias || rng.random_bool(0.5) {
                    *pools.neg_choices.choose(rng).unwrap()
                } else {
                    *pools.pos_choices.choose(rng).unwrap()
                }
            } else {
                base_r
            };
            back_ext[t] = base_b;
        }

        let r0 = estimated_major_radius_for_sym(Symmetry::Cn(4), &config.target_params);
        let pitch_choices = [-240.0, -160.0, 480.0, 820.0];
        let mut chrom = Self {
            tier,
            triads,
            left_flank,
            right_flank,
            back_ext,
            spacer: *pools.ext_spacer.choose(rng).unwrap(),
            r_c4: r0 + rng.random_range(-0.8..1.8),
            pitch_c4: *pitch_choices.choose(rng).unwrap(),
            dphi_c4: rng.random_range(-config.max_phi_dev_deg..config.max_phi_dev_deg),
        };
        chrom.repair(pools, config, rng);
        chrom
    }

    fn crossover(
        a: &Self,
        b: &Self,
        pools: &C4GaPools,
        config: &C4GaConfig,
        rng: &mut ChaCha8Rng,
    ) -> Self {
        let mut child = a.clone();
        let mode = rng.random_range(0..3);
        match mode {
            0 => {
                // Module swap: inherit interfacial triads from A and exterior flanks from B.
                child.left_flank = b.left_flank;
                child.right_flank = b.right_flank;
                child.back_ext = b.back_ext;
                child.spacer = b.spacer;
            }
            1 => {
                // 1-point unit crossover across the 4 repeat units.
                let cut = rng.random_range(1..4);
                for u in cut..4 {
                    child.triads[u] = b.triads[u];
                    child.left_flank[u] = b.left_flank[u];
                    child.right_flank[u] = b.right_flank[u];
                    child.back_ext[u] = b.back_ext[u];
                }
            }
            _ => {
                // Uniform per-unit exterior crossover.
                for u in 0..4 {
                    if rng.random_bool(0.5) {
                        child.left_flank[u] = b.left_flank[u];
                    }
                    if rng.random_bool(0.5) {
                        child.right_flank[u] = b.right_flank[u];
                    }
                    if rng.random_bool(0.5) {
                        child.back_ext[u] = b.back_ext[u];
                    }
                }
                if rng.random_bool(0.5) {
                    child.spacer = b.spacer;
                }
            }
        }
        let alpha = rng.random_range(0.2..0.8);
        child.r_c4 = alpha * a.r_c4 + (1.0 - alpha) * b.r_c4;
        if (a.pitch_c4 >= 0.0) == (b.pitch_c4 >= 0.0) {
            child.pitch_c4 = alpha * a.pitch_c4 + (1.0 - alpha) * b.pitch_c4;
        } else if rng.random_bool(0.5) {
            child.pitch_c4 = b.pitch_c4;
        }
        child.dphi_c4 = alpha * a.dphi_c4 + (1.0 - alpha) * b.dphi_c4;
        child.repair(pools, config, rng);
        child
    }

    fn mutate(&mut self, pools: &C4GaPools, config: &C4GaConfig, rng: &mut ChaCha8Rng) {
        let active = self.tier.active_units();
        let allow_dual_rim = config
            .allowed_pattern_families
            .contains(&C4PatternFamily::DualRim);
        let n_ops = if rng.random_bool(0.35) { 2 } else { 1 };
        for _ in 0..n_ops {
            let op = if allow_dual_rim {
                rng.random_range(0..7)
            } else {
                rng.random_range(0..6)
            };
            match op {
                0 => {
                    // Single interfacial slot mutation (biased toward Ile at aliphatic center).
                    let u = *active.choose(rng).unwrap();
                    let s = rng.random_range(0..3);
                    let mut aa = *pools.triad_all.choose(rng).unwrap();
                    if s == 1 && !is_aromatic(aa) && !pools.compact.contains(&aa) {
                        aa = pick_core_aliphatic(pools, config, rng);
                    }
                    self.triads[u][s] = aa;
                }
                1 => {
                    // Aromatic slide across outer_left <-> center <-> outer_right within a unit.
                    let mut arom_units = Vec::new();
                    for &u in active {
                        if let Some(pos) = self.triads[u].iter().position(|&a| is_aromatic(a)) {
                            arom_units.push((u, pos));
                        }
                    }
                    if let Some(&(u, pos)) = arom_units.choose(rng) {
                        let dst = match pos {
                            0 => *[1usize, 2usize].choose(rng).unwrap(),
                            1 => *[0usize, 2usize].choose(rng).unwrap(),
                            _ => *[0usize, 1usize].choose(rng).unwrap(),
                        };
                        self.triads[u].swap(pos, dst);
                    } else {
                        let u = *active.choose(rng).unwrap();
                        let s = rng.random_range(0..3);
                        self.triads[u][s] = *pools.aromatic.choose(rng).unwrap();
                    }
                }
                2 => {
                    // Aromatic chemistry swap (W <-> Y <-> F).
                    let mut arom_coords = Vec::new();
                    for &u in active {
                        for s in 0..3 {
                            if is_aromatic(self.triads[u][s]) {
                                arom_coords.push((u, s));
                            }
                        }
                    }
                    if let Some(&(u, s)) = arom_coords.choose(rng) {
                        self.triads[u][s] = *pools.aromatic.choose(rng).unwrap();
                    }
                }
                3 => {
                    // Unit copy/swap (for Period2/FreeAxial) or tier jump (10% chance).
                    if config.repeat_tiers.len() > 1 && rng.random_bool(0.10) {
                        self.tier = *config.repeat_tiers.choose(rng).unwrap();
                    } else if active.len() >= 2 {
                        let u1 = *active.choose(rng).unwrap();
                        let u2 = *active.choose(rng).unwrap();
                        if rng.random_bool(0.5) {
                            self.triads.swap(u1, u2);
                        } else {
                            self.triads[u2] = self.triads[u1];
                        }
                    }
                }
                4 => {
                    // Exterior flank/back charge or polar flip.
                    let t = rng.random_range(0..4);
                    match rng.random_range(0..3) {
                        0 => {
                            self.left_flank[t] = if rng.random_bool(0.55) {
                                if rng.random_bool(0.75) {
                                    *pools.pos_choices.choose(rng).unwrap()
                                } else {
                                    *pools.neg_choices.choose(rng).unwrap()
                                }
                            } else {
                                *pools.uncharged_ext.choose(rng).unwrap()
                            };
                        }
                        1 => {
                            self.right_flank[t] = if rng.random_bool(0.55) {
                                if rng.random_bool(0.75) {
                                    *pools.neg_choices.choose(rng).unwrap()
                                } else {
                                    *pools.pos_choices.choose(rng).unwrap()
                                }
                            } else {
                                *pools.uncharged_ext.choose(rng).unwrap()
                            };
                        }
                        _ => {
                            self.back_ext[t] = *pools.uncharged_ext.choose(rng).unwrap();
                            self.spacer = *pools.ext_spacer.choose(rng).unwrap();
                        }
                    }
                }
                5 => {
                    // Continuous C4 geometry step.
                    self.r_c4 += rng.random_range(-0.6..0.6);
                    if rng.random_bool(0.25) {
                        self.pitch_c4 = if rng.random_bool(0.5) {
                            rng.random_range(-380.0..-120.0)
                        } else {
                            rng.random_range(220.0..950.0)
                        };
                    } else {
                        self.pitch_c4 += rng.random_range(-120.0..120.0);
                    }
                    self.dphi_c4 += rng.random_range(-10.0..10.0);
                }
                _ => {
                    // Targeted dual-rim pairing mutation (same-turn or adjacent-turn opposite rim).
                    let mut rim_units = Vec::new();
                    for &u in active {
                        if is_aromatic(self.triads[u][0]) {
                            rim_units.push((u, 0usize));
                        }
                        if is_aromatic(self.triads[u][2]) {
                            rim_units.push((u, 2usize));
                        }
                    }
                    if let Some(&(u, s)) = rim_units.choose(rng) {
                        let opp_s = if s == 0 { 2 } else { 0 };
                        let partner_u = if active.len() >= 2 && rng.random_bool(0.45) {
                            let idx = active.iter().position(|&x| x == u).unwrap_or(0);
                            active[(idx + 1) % active.len()]
                        } else {
                            u
                        };
                        if is_aromatic(self.triads[partner_u][1]) {
                            self.triads[partner_u][1] = *pools.aliphatic.choose(rng).unwrap();
                        }
                        self.triads[partner_u][opp_s] = *pools.aromatic.choose(rng).unwrap();
                    } else {
                        let u = *active.choose(rng).unwrap();
                        self.triads[u][0] = *pools.aromatic.choose(rng).unwrap();
                        if is_aromatic(self.triads[u][1]) {
                            self.triads[u][1] = *pools.aliphatic.choose(rng).unwrap();
                        }
                        self.triads[u][2] = *pools.aromatic.choose(rng).unwrap();
                    }
                }
            }
        }
        self.repair(pools, config, rng);
    }
}

/// One MAP-Elites archive entry produced during the `C4` genetic algorithm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct C4GaArchiveEntry {
    pub sequence_with_caps: String,
    pub sequence_core: String,
    pub schedule: RepeatSchedule,
    pub repeat_tier: C4RepeatTier,
    pub pattern_family: C4PatternFamily,
    pub arom_chem: C4AromChem,
    pub motif: String,
    pub trp_count: usize,
    pub arom_count: usize,
    pub net_charge: i32,
    pub aligned_phi_deg: f64,
    pub best_r_c4: f64,
    pub best_pitch_c4: f64,
    pub best_dphi_c4: f64,
    pub e_3d_right: f64,
    pub e_3d_left_decoy: f64,
    pub hand_gap: f64,
    pub ga_de_assoc_c4: f64,
    pub ga_e_inter_c4: f64,
    pub ga_hydro_sasa_c4: f64,
    pub ga_hydro_ratio_c4: f64,
    pub ga_center_inward_proj_a: f64,
    #[serde(default)]
    pub interchain_arom_pairs: usize,
    #[serde(default)]
    pub interchain_arom_pairs_per_chain: f64,
    #[serde(default = "default_missing_dist")]
    pub min_interchain_arom_dist_a: f64,
    pub ga_best_comp_state: String,
    pub ga_sel_gap: f64,
    pub ga_fitness: f64,
    pub promoted_to_de: bool,
    #[serde(skip)]
    indices: Vec<usize>,
}

/// Full Stage-3B DE evaluation for one `(candidate, state)` pair in the `C4` GA workflow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct C4GaOligomerEval {
    pub candidate_id: usize,
    pub sequence_with_caps: String,
    pub schedule: RepeatSchedule,
    pub repeat_tier: C4RepeatTier,
    pub pattern_family: C4PatternFamily,
    pub arom_chem: C4AromChem,
    pub motif: String,
    pub trp_count: usize,
    pub arom_count: usize,
    pub state_label: String,
    pub num_chains: usize,
    pub is_parallel: bool,
    pub is_target_state: bool,
    pub coarse_best_radius: f64,
    pub coarse_best_pitch: f64,
    pub opt_radius: f64,
    pub opt_pitch: f64,
    pub opt_phi_c_alpha_deg: f64,
    pub opt_z_offset: f64,
    pub min_interchain_ca_dist: f64,
    pub buried_total_sasa_per_chain: f64,
    pub buried_sc_hydro_sasa_per_chain: f64,
    pub buried_sc_hydro_fraction: f64,
    pub e_bundle_internal: f64,
    pub e_per_chain: f64,
    pub de_assoc_per_chain: f64,
    pub e_inter_per_chain: f64,
    pub sc_heavy_atoms_per_chain: f64,
    pub de_assoc_per_sc_atom: f64,
    pub e_inter_per_sc_atom: f64,
    pub still_minimizing: bool,
    pub tail_drop_per_chain: f64,
    pub last_gen_drop_per_chain: f64,
    pub final_pop_std_per_chain: f64,
    pub boundary_hits: usize,
    pub e_3d_hand_gap: f64,
    pub abs_phi_dev_deg: f64,
    pub buried_hydro_to_total_ratio: f64,
    pub center_inward_proj_a: f64,
    pub back_inward_proj_a: f64,
    #[serde(default)]
    pub interchain_arom_pairs: usize,
    #[serde(default)]
    pub interchain_arom_pairs_per_chain: f64,
    #[serde(default = "default_missing_dist")]
    pub min_interchain_arom_dist_a: f64,
    #[serde(skip)]
    pub best_pdb: String,
}

/// JSONL checkpoint record persisted per `(candidate, state)` Stage-3B DE evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct C4GaDeCheckpointRecord {
    pub sequence_with_caps: String,
    pub state_label: String,
    pub eval: C4GaOligomerEval,
    pub best_pdb: String,
}

/// Complete report returned by [`design_c4_ga`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct C4GaReport {
    pub schedule: RepeatSchedule,
    pub archive_entries: Vec<C4GaArchiveEntry>,
    pub de_evaluations: Vec<C4GaOligomerEval>,
}

impl C4GaReport {
    /// Exports MAP-Elites archive summary (`water_c4_ga_{sched}_archive.csv`).
    pub fn archive_csv(&self) -> String {
        let mut out = String::from(
            "sequence_with_caps,sequence_core,schedule,repeat_tier,pattern_family,arom_chem,motif,trp_count,arom_count,net_charge,aligned_phi_deg,best_r_c4,best_pitch_c4,best_dphi_c4,e_3d_right,e_3d_left_decoy,hand_gap,ga_de_assoc_c4,ga_e_inter_c4,ga_hydro_sasa_c4,ga_hydro_ratio_c4,ga_center_inward_proj_a,ga_best_comp_state,ga_sel_gap,ga_fitness,promoted_to_de,interchain_arom_pairs,interchain_arom_pairs_per_chain,min_interchain_arom_dist_a\n",
        );
        for a in &self.archive_entries {
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.1},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{:.4},{:.3},{},{:.4},{:.4},{},{},{:.3},{:.2}\n",
                a.sequence_with_caps,
                a.sequence_core,
                a.schedule.label(),
                a.repeat_tier.label(),
                a.pattern_family.label(),
                a.arom_chem.label(),
                a.motif,
                a.trp_count,
                a.arom_count,
                a.net_charge,
                a.aligned_phi_deg,
                a.best_r_c4,
                a.best_pitch_c4,
                a.best_dphi_c4,
                a.e_3d_right,
                a.e_3d_left_decoy,
                a.hand_gap,
                a.ga_de_assoc_c4,
                a.ga_e_inter_c4,
                a.ga_hydro_sasa_c4,
                a.ga_hydro_ratio_c4,
                a.ga_center_inward_proj_a,
                a.ga_best_comp_state,
                a.ga_sel_gap,
                a.ga_fitness,
                a.promoted_to_de,
                a.interchain_arom_pairs,
                a.interchain_arom_pairs_per_chain,
                a.min_interchain_arom_dist_a,
            ));
        }
        out
    }

    /// Exports full Stage-3B DE evaluations (`water_c4_ga_{sched}_screen.csv`).
    pub fn screen_csv(&self) -> String {
        let mut out = String::from(
            "candidate_id,sequence_with_caps,schedule,repeat_tier,pattern_family,arom_chem,motif,trp_count,arom_count,state,num_chains,is_parallel,is_target_state,coarse_best_radius,coarse_best_pitch,opt_radius,opt_pitch,opt_phi_c_alpha_deg,opt_z_offset,min_interchain_ca_dist,buried_total_sasa_per_chain,buried_sc_hydro_sasa_per_chain,buried_sc_hydro_fraction,e_bundle_internal,e_per_chain,de_assoc_per_chain,e_inter_per_chain,sc_heavy_atoms_per_chain,de_assoc_per_sc_atom,e_inter_per_sc_atom,still_minimizing,tail_drop_per_chain,last_gen_drop_per_chain,final_pop_std_per_chain,boundary_hits,abs_phi_dev_deg,buried_hydro_to_total_ratio,center_inward_proj_a,back_inward_proj_a,interchain_arom_pairs,interchain_arom_pairs_per_chain,min_interchain_arom_dist_a\n",
        );
        for e in &self.de_evaluations {
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{:.4},{:.2},{:.4},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.4},{:.6},{:.6},{:.6},{:.6},{:.2},{:.6},{:.6},{},{:.6},{:.6},{:.6},{},{:.2},{:.4},{:.3},{:.3},{},{:.3},{:.2}\n",
                e.candidate_id,
                e.sequence_with_caps,
                e.schedule.label(),
                e.repeat_tier.label(),
                e.pattern_family.label(),
                e.arom_chem.label(),
                e.motif,
                e.trp_count,
                e.arom_count,
                e.state_label,
                e.num_chains,
                e.is_parallel,
                e.is_target_state,
                e.coarse_best_radius,
                e.coarse_best_pitch,
                e.opt_radius,
                e.opt_pitch,
                e.opt_phi_c_alpha_deg,
                e.opt_z_offset,
                e.min_interchain_ca_dist,
                e.buried_total_sasa_per_chain,
                e.buried_sc_hydro_sasa_per_chain,
                e.buried_sc_hydro_fraction,
                e.e_bundle_internal,
                e.e_per_chain,
                e.de_assoc_per_chain,
                e.e_inter_per_chain,
                e.sc_heavy_atoms_per_chain,
                e.de_assoc_per_sc_atom,
                e.e_inter_per_sc_atom,
                e.still_minimizing,
                e.tail_drop_per_chain,
                e.last_gen_drop_per_chain,
                e.final_pop_std_per_chain,
                e.boundary_hits,
                e.abs_phi_dev_deg,
                e.buried_hydro_to_total_ratio,
                e.center_inward_proj_a,
                e.back_inward_proj_a,
                e.interchain_arom_pairs,
                e.interchain_arom_pairs_per_chain,
                e.min_interchain_arom_dist_a,
            ));
        }
        out
    }
}

/// Evaluates one packed bundle geometry, returning `(e_per_chain, e_inter_per_chain, structure, min_ca)`.
#[allow(clippy::too_many_arguments)]
fn eval_bundle_pose_per_chain<F: ForceField + ?Sized>(
    seq_with_caps: &str,
    sym: Symmetry,
    radius: f64,
    pitch: f64,
    phi_deg: f64,
    z_offset: f64,
    target_params: &HelixParams,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Option<(f64, f64, ScoredStructure, f64)> {
    let spec = BundleSpec {
        symmetry: sym,
        keep_gly: true,
        pack: true,
        helices: vec![HelixPlacementParams {
            sequence: seq_with_caps.to_string(),
            bundle_radius: radius,
            pitch: Some(pitch),
            phi_c_alpha_deg: phi_deg,
            azimuth_deg: None,
            z_offset,
            orientation: Orientation::Parallel,
            twist_mode: TwistMode::UncoupledLabFrame,
            minor_params: target_params.clone(),
            chain_id: None,
        }],
    };
    let bundle = build_bundle(&spec).ok()?;
    let min_ca = bundle.min_interchain_ca_distance().unwrap_or(f64::INFINITY);
    if min_ca < 3.5 {
        return None;
    }
    let seqs = bundle_target_sequences(&spec).ok()?;
    let st = pack_bundle_to_structure(&bundle, &seqs, daspr_cfg).ok()?;
    let rep = evaluate_bundle(&st, ff, energy_opts);
    let m = st.chains.len() as f64;
    Some((
        rep.internal.total / m,
        rep.interaction.total / m,
        st,
        min_ca,
    ))
}

#[allow(clippy::too_many_arguments)]
fn compute_c4_ga_fitness(
    de_c4: f64,
    e_inter_c4: f64,
    hydro_sasa_per_chain: f64,
    hydro_ratio: f64,
    ga_sel_gap: f64,
    hand_gap: f64,
    center_inward_proj_a: f64,
    arom_contacts: &C4AromContactMetrics,
    config: &C4GaConfig,
) -> f64 {
    let hand_pen = 10.0 * (config.min_monomer_hand_gap - hand_gap).max(0.0);
    let ratio_pen = 150.0 * (config.min_buried_hydro_ratio - hydro_ratio).max(0.0);
    let orient_pen = if center_inward_proj_a <= 0.0 {
        200.0
    } else {
        0.0
    };
    let unbound_pen = if de_c4 >= 0.0 {
        250.0 + 2.0 * de_c4
    } else {
        0.0
    };
    let sel_term = if de_c4 >= 0.0 {
        2.5 * (-ga_sel_gap).max(0.0)
    } else if ga_sel_gap >= 0.0 {
        -config.ga_selectivity_weight * ga_sel_gap.min(20.0)
    } else {
        2.5 * (-ga_sel_gap)
    };
    let arom_bonus = if de_c4 < 0.0 {
        config.arom_contact_weight * arom_contacts.pairs_per_chain.min(2.5)
    } else {
        0.0
    };
    let arom_pen = if config.min_interchain_arom_pairs > 0
        && arom_contacts.interchain_arom_pairs_45 < config.min_interchain_arom_pairs
    {
        30.0 * (config.min_interchain_arom_pairs - arom_contacts.interchain_arom_pairs_45) as f64
    } else {
        0.0
    };
    let arom_clash_pen = if arom_contacts.min_interchain_arom_dist_a < 2.6 {
        80.0 * (2.6 - arom_contacts.min_interchain_arom_dist_a)
    } else {
        0.0
    };

    de_c4 + config.interface_weight * e_inter_c4
        - config.sasa_weight * hydro_sasa_per_chain
        + sel_term
        - arom_bonus
        + arom_pen
        + arom_clash_pen
        + unbound_pen
        + hand_pen
        + ratio_pen
        + orient_pen
}

#[allow(clippy::too_many_arguments)]
fn evaluate_ga_candidate<F: ForceField + ?Sized>(
    chrom: &C4GaChromosome,
    core_layout: &TriadLayout,
    full_layout: &TriadLayout,
    aligned_phi: f64,
    decoy_params: &HelixParams,
    surrogate: &PairSurrogateModel,
    config: &C4GaConfig,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Option<(C4GaChromosome, C4GaArchiveEntry)> {
    let core_indices = chrom.assemble(core_layout);
    let (surr_tgt, surr_dec) =
        surrogate.evaluate_indices(&core_indices, config.target_params.handedness);
    if surr_dec - surr_tgt < -2.0 {
        return None;
    }

    let full_indices = wrap_indices_with_caps(&core_indices, config);
    let seq = indices_to_sequence(&full_indices, config.n_cap, config.c_cap);
    let seq_with_caps = format_capped_sequence(&seq);
    let seq_core =
        indices_to_sequence(&core_indices, NCap::None, CCap::Hydroxyl).to_daspr_string();
    let (e_r, e_l) = score_monomer_right_left_3d(
        &seq,
        &config.target_params,
        decoy_params,
        ff,
        energy_opts,
        daspr_cfg,
    )
    .ok()?;
    let hand_gap = e_l - e_r;

    // Local 3-point C4 radius refinement around evolved geometry.
    let r_min_c4 = r_min_safe_for_sym(Symmetry::Cn(4), &config.target_params) + 0.3;
    let phi_c4 = aligned_phi + chrom.dphi_c4;
    let mut best_c4: Option<(f64, f64, f64, ScoredStructure)> = None;
    for dr in [-0.35_f64, 0.0, 0.35] {
        let r_try = (chrom.r_c4 + dr).max(r_min_c4);
        if let Some((e_ch, e_int_ch, st, _)) = eval_bundle_pose_per_chain(
            &seq_with_caps,
            Symmetry::Cn(4),
            r_try,
            chrom.pitch_c4,
            phi_c4,
            0.0,
            &config.target_params,
            ff,
            energy_opts,
            daspr_cfg,
        ) && best_c4.as_ref().is_none_or(|b| e_ch < b.1)
        {
            best_c4 = Some((r_try, e_ch, e_int_ch, st));
        }
    }
    let (best_r_c4, e_c4_ch, e_inter_c4, st_c4) = best_c4?;
    let de_c4 = e_c4_ch - e_r;

    let sasa = compute_buried_sasa(&st_c4, ff, 1.4, 42);
    let orient = measure_triad_orientation(&st_c4, full_layout);
    let arom_contacts = measure_interchain_aromatic_contacts(&st_c4);
    let hydro_ratio = if sasa.buried_total_per_chain > 1e-9 {
        (sasa.buried_sc_hydro_per_chain / sasa.buried_total_per_chain).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Tier-A quick competitor screen (independent competitor pitches, decoupled from chrom.pitch_c4).
    let r0_c5 = estimated_major_radius_for_sym(Symmetry::Cn(5), &config.target_params);
    let r_min_c5 = r_min_safe_for_sym(Symmetry::Cn(5), &config.target_params) + 0.3;
    let r0_c6 = estimated_major_radius_for_sym(Symmetry::Cn(6), &config.target_params);
    let r_min_c6 = r_min_safe_for_sym(Symmetry::Cn(6), &config.target_params) + 0.3;
    let r_min_d2 = r_min_safe_for_sym(Symmetry::Dn(2), &config.target_params) + 0.3;

    let mut best_comp_de = f64::INFINITY;
    let mut best_comp_state = String::from("none");
    let update_best_comp =
        |best_de: &mut f64, best_st: &mut String, label: &str, e_ch: f64| {
            let de = e_ch - e_r;
            if de < *best_de {
                *best_de = de;
                *best_st = label.to_string();
            }
        };

    for p_try in [-220.0_f64, 600.0] {
        if let Some((e_ch, _, _, _)) = eval_bundle_pose_per_chain(
            &seq_with_caps,
            Symmetry::Cn(6),
            (r0_c6 + 1.0).max(r_min_c6),
            p_try,
            aligned_phi,
            0.0,
            &config.target_params,
            ff,
            energy_opts,
            daspr_cfg,
        ) {
            update_best_comp(&mut best_comp_de, &mut best_comp_state, "C6", e_ch);
        }
        if let Some((e_ch, _, _, _)) = eval_bundle_pose_per_chain(
            &seq_with_caps,
            Symmetry::Dn(2),
            (best_r_c4 + 0.3).max(r_min_d2),
            p_try,
            aligned_phi,
            0.0,
            &config.target_params,
            ff,
            energy_opts,
            daspr_cfg,
        ) {
            update_best_comp(&mut best_comp_de, &mut best_comp_state, "D2", e_ch);
        }
    }
    if let Some((e_ch, _, _, _)) = eval_bundle_pose_per_chain(
        &seq_with_caps,
        Symmetry::Cn(5),
        (r0_c5 + 0.8).max(r_min_c5),
        -220.0,
        aligned_phi,
        0.0,
        &config.target_params,
        ff,
        energy_opts,
        daspr_cfg,
    ) {
        update_best_comp(&mut best_comp_de, &mut best_comp_state, "C5", e_ch);
    }

    let quick_gap = if best_comp_de.is_finite() {
        best_comp_de - de_c4
    } else {
        0.0
    };

    // Tier-B multi-state competitor envelope for bound C4 candidates not already crushed by Tier-A.
    if de_c4 < 0.0 && quick_gap >= -25.0 {
        let r_min_c3 = r_min_safe_for_sym(Symmetry::Cn(3), &config.target_params) + 0.3;
        for r_try in [(best_r_c4 - 1.0).max(r_min_c3), best_r_c4.max(r_min_c3)] {
            if let Some((e_ch, _, _, _)) = eval_bundle_pose_per_chain(
                &seq_with_caps,
                Symmetry::Cn(3),
                r_try,
                -220.0,
                aligned_phi,
                0.0,
                &config.target_params,
                ff,
                energy_opts,
                daspr_cfg,
            ) {
                update_best_comp(&mut best_comp_de, &mut best_comp_state, "C3", e_ch);
            }
        }
        for r_try in [(best_r_c4 - 0.3).max(r_min_d2), (best_r_c4 + 0.6).max(r_min_d2)] {
            if let Some((e_ch, _, _, _)) = eval_bundle_pose_per_chain(
                &seq_with_caps,
                Symmetry::Dn(2),
                r_try,
                -220.0,
                aligned_phi,
                1.5,
                &config.target_params,
                ff,
                energy_opts,
                daspr_cfg,
            ) {
                update_best_comp(&mut best_comp_de, &mut best_comp_state, "D2", e_ch);
            }
        }
        for r_try in [
            r0_c5.max(r_min_c5),
            (r0_c5 + 1.4).max(r_min_c5),
            (r0_c5 + 2.6).max(r_min_c5),
        ] {
            for p_try in [-220.0_f64, 600.0] {
                if let Some((e_ch, _, _, _)) = eval_bundle_pose_per_chain(
                    &seq_with_caps,
                    Symmetry::Cn(5),
                    r_try,
                    p_try,
                    aligned_phi,
                    0.0,
                    &config.target_params,
                    ff,
                    energy_opts,
                    daspr_cfg,
                ) {
                    update_best_comp(&mut best_comp_de, &mut best_comp_state, "C5", e_ch);
                }
            }
        }
        for r_try in [
            r0_c6.max(r_min_c6),
            (r0_c6 + 1.4).max(r_min_c6),
            (r0_c6 + 2.6).max(r_min_c6),
        ] {
            for p_try in [-220.0_f64, 600.0] {
                if let Some((e_ch, _, _, _)) = eval_bundle_pose_per_chain(
                    &seq_with_caps,
                    Symmetry::Cn(6),
                    r_try,
                    p_try,
                    aligned_phi,
                    0.0,
                    &config.target_params,
                    ff,
                    energy_opts,
                    daspr_cfg,
                ) {
                    update_best_comp(&mut best_comp_de, &mut best_comp_state, "C6", e_ch);
                }
            }
        }
        let r0_d3 = estimated_major_radius_for_sym(Symmetry::Dn(3), &config.target_params);
        let r_min_d3 = r_min_safe_for_sym(Symmetry::Dn(3), &config.target_params) + 0.3;
        for r_try in [(r0_d3 + 0.5).max(r_min_d3), (r0_d3 + 1.8).max(r_min_d3)] {
            if let Some((e_ch, _, _, _)) = eval_bundle_pose_per_chain(
                &seq_with_caps,
                Symmetry::Dn(3),
                r_try,
                -220.0,
                aligned_phi,
                1.5,
                &config.target_params,
                ff,
                energy_opts,
                daspr_cfg,
            ) {
                update_best_comp(&mut best_comp_de, &mut best_comp_state, "D3", e_ch);
            }
        }
        if let Some((e_ch, _, _, _)) = eval_bundle_pose_per_chain(
            &seq_with_caps,
            Symmetry::Dn(3),
            (r0_d3 + 1.0).max(r_min_d3),
            600.0,
            aligned_phi,
            0.0,
            &config.target_params,
            ff,
            energy_opts,
            daspr_cfg,
        ) {
            update_best_comp(&mut best_comp_de, &mut best_comp_state, "D3", e_ch);
        }
    }

    let ga_sel_gap = if best_comp_de.is_finite() {
        best_comp_de - de_c4
    } else {
        0.0
    };
    let ga_fitness = compute_c4_ga_fitness(
        de_c4,
        e_inter_c4,
        sasa.buried_sc_hydro_per_chain,
        hydro_ratio,
        ga_sel_gap,
        hand_gap,
        orient.center_inward_proj_a,
        &arom_contacts,
        config,
    );

    if !ga_fitness.is_finite() {
        return None;
    }

    let mut updated_chrom = chrom.clone();
    updated_chrom.r_c4 = best_r_c4;

    let (pattern_family, arom_chem) = classify_triad_pattern(&chrom.triads);
    let (arom_count, _, trp_count) = chrom.count_aromatics();
    let entry = C4GaArchiveEntry {
        sequence_with_caps: seq_with_caps,
        sequence_core: seq_core,
        schedule: config.schedule,
        repeat_tier: chrom.tier,
        pattern_family,
        arom_chem,
        motif: chrom.motif_code(),
        trp_count,
        arom_count,
        net_charge: net_charge_of(&full_indices),
        aligned_phi_deg: aligned_phi,
        best_r_c4,
        best_pitch_c4: chrom.pitch_c4,
        best_dphi_c4: chrom.dphi_c4,
        e_3d_right: e_r,
        e_3d_left_decoy: e_l,
        hand_gap,
        ga_de_assoc_c4: de_c4,
        ga_e_inter_c4: e_inter_c4,
        ga_hydro_sasa_c4: sasa.buried_sc_hydro_per_chain,
        ga_hydro_ratio_c4: hydro_ratio,
        ga_center_inward_proj_a: orient.center_inward_proj_a,
        interchain_arom_pairs: arom_contacts.interchain_arom_pairs_45,
        interchain_arom_pairs_per_chain: arom_contacts.pairs_per_chain,
        min_interchain_arom_dist_a: arom_contacts.min_interchain_arom_dist_a,
        ga_best_comp_state: best_comp_state,
        ga_sel_gap,
        ga_fitness,
        promoted_to_de: false,
        indices: full_indices,
    };
    Some((updated_chrom, entry))
}

type NicheKey = (C4RepeatTier, C4PatternFamily, C4AromChem);

fn insert_map_elites(
    archive: &mut HashMap<NicheKey, Vec<(C4GaChromosome, C4GaArchiveEntry)>>,
    chrom: C4GaChromosome,
    entry: C4GaArchiveEntry,
    elites_per_niche: usize,
    max_seq_identity: f64,
) {
    let key = (entry.repeat_tier, entry.pattern_family, entry.arom_chem);
    let cell = archive.entry(key).or_default();
    if let Some(pos) = cell
        .iter()
        .position(|(_, e)| e.sequence_with_caps == entry.sequence_with_caps)
    {
        if entry.ga_fitness < cell[pos].1.ga_fitness {
            cell[pos] = (chrom, entry);
            cell.sort_by(|a, b| a.1.ga_fitness.total_cmp(&b.1.ga_fitness));
        }
        return;
    }

    let similar_idx = cell
        .iter()
        .position(|(_, e)| sequence_identity(&e.sequence_core, &entry.sequence_core) > max_seq_identity);
    if let Some(idx) = similar_idx {
        if entry.ga_fitness < cell[idx].1.ga_fitness {
            cell[idx] = (chrom, entry);
            cell.sort_by(|a, b| a.1.ga_fitness.total_cmp(&b.1.ga_fitness));
        }
        return;
    }

    cell.push((chrom, entry));
    cell.sort_by(|a, b| a.1.ga_fitness.total_cmp(&b.1.ga_fitness));
    if cell.len() > elites_per_niche {
        cell.truncate(elites_per_niche);
    }
}

fn c4_ga_coarse_grid(
    state: &OligomerState,
    aligned_phi: f64,
    params: &HelixParams,
    max_phi_dev_deg: f64,
    lock_phi: bool,
) -> Vec<(f64, f64, f64)> {
    let r0 = estimated_major_radius_for_sym(state.symmetry, params);
    let r_min_safe = r_min_safe_for_sym(state.symmetry, params);
    let radii = [
        (r0 - 1.5).max(r_min_safe + 0.1),
        r0.max(r_min_safe + 0.4),
        (r0 + 1.5).max(r_min_safe + 0.8),
        (r0 + 3.0).max(r_min_safe + 1.2),
    ];
    let pitches = [-140.0, -320.0, 900.0, 260.0];
    let step = (max_phi_dev_deg * 0.67).min(20.0);
    let phis: Vec<f64> = if lock_phi {
        if state.num_chains() <= 4 {
            vec![aligned_phi - step, aligned_phi, aligned_phi + step]
        } else {
            vec![aligned_phi]
        }
    } else if state.num_chains() == 2 {
        vec![aligned_phi - 45.0, aligned_phi, aligned_phi + 45.0]
    } else if state.num_chains() <= 4 {
        vec![aligned_phi - step, aligned_phi, aligned_phi + step]
    } else {
        vec![aligned_phi]
    };

    let mut grid = Vec::with_capacity(radii.len() * pitches.len() * phis.len());
    for &r in &radii {
        for &p in &pitches {
            for &ph in &phis {
                grid.push((r, p, ph));
            }
        }
    }
    grid
}

fn run_c4_ga_inner<F: ForceField + ?Sized>(
    config: &C4GaConfig,
    surrogate: &PairSurrogateModel,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<C4GaReport, OligomerError> {
    let core_layout = TriadLayout::build(config.schedule)?;
    if !config.n_cap_prefix.len().is_multiple_of(2) {
        return Err(OligomerError::InvalidConfig(format!(
            "n_cap_prefix length must be even to preserve L-parity at core index 0, got {}",
            config.n_cap_prefix.len()
        )));
    }
    let full_layout = core_layout.shifted(config.n_cap_prefix.len(), config.c_cap_suffix.len());
    let pools = C4GaPools::for_config(config);
    let decoy_params = config.target_params.mirror_enantiomer();
    let aligned_phi = full_layout.aligned_phi_c_alpha_deg(&config.target_params);
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

    // 1. Seed initial population stratified across repeat tiers, feasible pattern families, and chemistries.
    let mut population_chroms: Vec<C4GaChromosome> = Vec::with_capacity(config.ga_pop_size);
    let chems = C4AromChem::all();
    let center_trp_chems = [C4AromChem::TrpOnly, C4AromChem::MixedArom];
    for idx in 0..config.ga_pop_size {
        let tier = config.repeat_tiers[idx % config.repeat_tiers.len()];
        let tier_fams = feasible_families_for_tier(
            tier,
            &config.allowed_pattern_families,
            config.max_aromatics,
            config.center_require_trp,
        );
        let fam = tier_fams[(idx / config.repeat_tiers.len()) % tier_fams.len()];
        let chem = if config.center_require_trp && fam == C4PatternFamily::CenterOnly {
            center_trp_chems
                [(idx / (config.repeat_tiers.len() * tier_fams.len())) % center_trp_chems.len()]
        } else {
            chems[(idx / (config.repeat_tiers.len() * tier_fams.len())) % chems.len()]
        };
        population_chroms.push(C4GaChromosome::random_seeded(
            tier, fam, chem, &pools, config, &mut rng,
        ));
    }

    let mut archive: HashMap<NicheKey, Vec<(C4GaChromosome, C4GaArchiveEntry)>> = HashMap::new();
    let mut eval_cache: HashMap<String, (C4GaChromosome, C4GaArchiveEntry)> = HashMap::new();

    let eval_batch = |batch: Vec<C4GaChromosome>,
                      cache: &mut HashMap<String, (C4GaChromosome, C4GaArchiveEntry)>|
     -> Vec<(C4GaChromosome, C4GaArchiveEntry)> {
        let mut out = Vec::with_capacity(batch.len());
        let mut to_eval = Vec::new();
        for c in batch {
            let idx = c.assemble(&core_layout);
            let seq_key =
                indices_to_sequence(&idx, NCap::None, CCap::Hydroxyl).to_daspr_string();
            if let Some(hit) = cache.get(&seq_key) {
                out.push(hit.clone());
            } else {
                to_eval.push((seq_key, c));
            }
        }
        let newly: Vec<Option<(String, C4GaChromosome, C4GaArchiveEntry)>> = to_eval
            .into_par_iter()
            .map(|(key, c)| {
                evaluate_ga_candidate(
                    &c,
                    &core_layout,
                    &full_layout,
                    aligned_phi,
                    &decoy_params,
                    surrogate,
                    config,
                    ff,
                    energy_opts,
                    daspr_cfg,
                )
                .map(|(uc, ent)| (key, uc, ent))
            })
            .collect();
        for (key, uc, ent) in newly.into_iter().flatten() {
            cache.insert(key, (uc.clone(), ent.clone()));
            out.push((uc, ent));
        }
        out
    };

    let mut pop_eval = eval_batch(population_chroms, &mut eval_cache);
    for (c, e) in &pop_eval {
        insert_map_elites(
            &mut archive,
            c.clone(),
            e.clone(),
            config.elites_per_niche,
            config.max_seq_identity,
        );
    }

    // 2. Memetic GA + MAP-Elites evolution loop.
    for _gen in 0..config.ga_generations {
        if pop_eval.is_empty() {
            break;
        }
        let mut archive_pool: Vec<(C4GaChromosome, C4GaArchiveEntry)> =
            archive.values().flatten().cloned().collect();
        archive_pool.sort_by(|a, b| a.1.ga_fitness.total_cmp(&b.1.ga_fitness));

        let pick_parent = |r: &mut ChaCha8Rng,
                           pop: &[(C4GaChromosome, C4GaArchiveEntry)],
                           arch: &[(C4GaChromosome, C4GaArchiveEntry)]|
         -> C4GaChromosome {
            if !arch.is_empty() && r.random_bool(0.5) {
                arch.choose(r).unwrap().0.clone()
            } else {
                let mut best_i = r.random_range(0..pop.len());
                for _ in 0..2 {
                    let cand = r.random_range(0..pop.len());
                    if pop[cand].1.ga_fitness < pop[best_i].1.ga_fitness {
                        best_i = cand;
                    }
                }
                pop[best_i].0.clone()
            }
        };

        let mut offspring = Vec::with_capacity(config.ga_pop_size);
        let mut seen_offspring: HashSet<Vec<usize>> = HashSet::new();
        for _ in 0..config.ga_pop_size {
            let mut produced = None;
            for _attempt in 0..6 {
                let mut child = if rng.random_bool(0.70) {
                    let pa = pick_parent(&mut rng, &pop_eval, &archive_pool);
                    let pb = pick_parent(&mut rng, &pop_eval, &archive_pool);
                    C4GaChromosome::crossover(&pa, &pb, &pools, config, &mut rng)
                } else {
                    pick_parent(&mut rng, &pop_eval, &archive_pool)
                };
                if rng.random_bool(0.85) {
                    child.mutate(&pools, config, &mut rng);
                }
                let idx = child.assemble(&core_layout);
                let (st, sd) =
                    surrogate.evaluate_indices(&idx, config.target_params.handedness);
                if sd - st >= -1.0 && seen_offspring.insert(idx) {
                    produced = Some(child);
                    break;
                }
            }
            if let Some(c) = produced {
                offspring.push(c);
            } else {
                let tier = *config.repeat_tiers.choose(&mut rng).unwrap();
                let tier_fams = feasible_families_for_tier(
                    tier,
                    &config.allowed_pattern_families,
                    config.max_aromatics,
                    config.center_require_trp,
                );
                let fam = *tier_fams.choose(&mut rng).unwrap();
                let chem = if config.center_require_trp && fam == C4PatternFamily::CenterOnly {
                    *center_trp_chems.choose(&mut rng).unwrap()
                } else {
                    *chems.choose(&mut rng).unwrap()
                };
                offspring.push(C4GaChromosome::random_seeded(
                    tier, fam, chem, &pools, config, &mut rng,
                ));
            }
        }

        let off_eval = eval_batch(offspring, &mut eval_cache);
        for (c, e) in &off_eval {
            insert_map_elites(
                &mut archive,
                c.clone(),
                e.clone(),
                config.elites_per_niche,
                config.max_seq_identity,
            );
        }

        pop_eval.extend(off_eval);
        pop_eval.sort_by(|a, b| a.1.ga_fitness.total_cmp(&b.1.ga_fitness));
        let mut next_seen = HashSet::new();
        pop_eval.retain(|(_, e)| next_seen.insert(e.sequence_with_caps.clone()));
        pop_eval.truncate(config.ga_pop_size);
    }

    // 3. Collect archive + population pool, select diverse top_de for full 8-state DE validation.
    let mut all_entries_map: HashMap<String, C4GaArchiveEntry> = HashMap::new();
    for (_, e) in archive.values().flatten() {
        all_entries_map
            .entry(e.sequence_with_caps.clone())
            .and_modify(|cur| {
                if e.ga_fitness < cur.ga_fitness {
                    *cur = e.clone();
                }
            })
            .or_insert_with(|| e.clone());
    }
    for (_, e) in &pop_eval {
        all_entries_map
            .entry(e.sequence_with_caps.clone())
            .and_modify(|cur| {
                if e.ga_fitness < cur.ga_fitness {
                    *cur = e.clone();
                }
            })
            .or_insert_with(|| e.clone());
    }
    let mut all_entries: Vec<C4GaArchiveEntry> = all_entries_map.into_values().collect();
    all_entries.sort_by(|a, b| {
        a.ga_fitness
            .total_cmp(&b.ga_fitness)
            .then_with(|| a.sequence_with_caps.cmp(&b.sequence_with_caps))
    });

    if all_entries.is_empty() {
        return Err(OligomerError::Evaluation(
            "C4 GA produced zero valid 3D-evaluated candidates".to_string(),
        ));
    }

    let n_strata = all_entries
        .iter()
        .map(|e| {
            format!(
                "{}:{}:{}",
                e.repeat_tier.label(),
                e.pattern_family.label(),
                e.arom_chem.label()
            )
        })
        .collect::<HashSet<_>>()
        .len()
        .max(1);

    let div_cfg = DiversityConfig {
        max_seq_identity: config.max_seq_identity,
        require_distinct_interface: true,
        min_per_stratum: (config.top_de / n_strata).max(1),
    };
    let promo_items: Vec<(usize, String, String, String)> = all_entries
        .iter()
        .enumerate()
        .map(|(idx, e)| {
            (
                idx,
                e.sequence_core.clone(),
                format!("{}:{}", e.repeat_tier.label(), e.motif),
                format!(
                    "{}:{}:{}",
                    e.repeat_tier.label(),
                    e.pattern_family.label(),
                    e.arom_chem.label()
                ),
            )
        })
        .collect();
    let mut promoted_idx: Vec<usize> = select_diverse_top_n(
        promo_items,
        config.top_de,
        &div_cfg,
        |item| item.1.as_str(),
        |item| item.2.clone(),
        |item| item.3.clone(),
    )
    .into_iter()
    .map(|(idx, _, _, _)| idx)
    .collect();

    if promoted_idx.len() < config.top_de {
        for idx in 0..all_entries.len() {
            if promoted_idx.len() >= config.top_de {
                break;
            }
            if !promoted_idx.contains(&idx)
                && promoted_idx.iter().all(|&pi| {
                    sequence_identity(&all_entries[idx].sequence_core, &all_entries[pi].sequence_core)
                        <= config.max_seq_identity + 1e-12
                })
            {
                promoted_idx.push(idx);
            }
        }
    }
    for &idx in &promoted_idx {
        all_entries[idx].promoted_to_de = true;
    }

    let mut seeds: Vec<(usize, C4GaArchiveEntry)> = promoted_idx
        .iter()
        .enumerate()
        .map(|(rank_i, &entry_idx)| (rank_i + 1, all_entries[entry_idx].clone()))
        .collect();

    if let Some(shard) = config.shard {
        seeds.retain(|(cand_id, _)| shard.contains(*cand_id));
        if seeds.is_empty() {
            return Ok(C4GaReport {
                schedule: config.schedule,
                archive_entries: all_entries,
                de_evaluations: Vec::new(),
            });
        }
    }

    // 4. Coarse seed grid for non-C4 states (C4 uses the GA-evolved geometry directly).
    let mut coarse_jobs = Vec::new();
    for (cand_id, entry) in &seeds {
        for (si, state) in config.states.iter().enumerate() {
            if state.symmetry == Symmetry::Cn(4) {
                continue;
            }
            let apply_phi_lock = config.lock_competitor_phi;
            let grid = c4_ga_coarse_grid(
                state,
                aligned_phi,
                &config.target_params,
                config.max_phi_dev_deg,
                apply_phi_lock,
            );
            for (r, p, ph) in grid {
                coarse_jobs.push((*cand_id, si, entry, state, r, p, ph));
            }
        }
    }

    type CoarseHit = ((usize, usize), Option<(f64, f64, f64, f64)>);
    let coarse_raw: Vec<CoarseHit> = coarse_jobs
        .into_par_iter()
        .map(|(cand_id, si, entry, state, r, p, ph)| {
            let res = eval_bundle_pose_per_chain(
                &entry.sequence_with_caps,
                state.symmetry,
                r,
                p,
                ph,
                0.0,
                &config.target_params,
                ff,
                energy_opts,
                daspr_cfg,
            )
            .map(|(e_ch, _, _, _)| (r, p, ph, e_ch));
            ((cand_id, si), res)
        })
        .collect();

    let mut best_coarse: HashMap<(usize, usize), (f64, f64, f64, f64)> = HashMap::new();
    for (k, res) in coarse_raw {
        if let Some((r, p, ph, e)) = res {
            best_coarse
                .entry(k)
                .and_modify(|cur| {
                    if e < cur.3 {
                        *cur = (r, p, ph, e);
                    }
                })
                .or_insert((r, p, ph, e));
        }
    }

    // 5. Full resumable 8-state DE validation.
    let store = match &config.checkpoint_dir {
        Some(dir) => Some(
            CheckpointStore::open(dir)
                .map_err(|e| OligomerError::Evaluation(format!("checkpoint open failed: {e}")))?,
        ),
        None => None,
    };
    let sched_tag = config.schedule.label();
    let shard_tag = config
        .shard
        .map_or_else(|| "all".to_string(), |s| s.file_tag());
    let ckpt_prefix = format!("stage3b_c4_ga_{sched_tag}");
    let ckpt_file = format!("{ckpt_prefix}_{shard_tag}.jsonl");

    let mut cached_de: HashMap<(String, String), C4GaOligomerEval> = HashMap::new();
    if config.resume
        && let Some(st) = &store
    {
        let seq_to_id: HashMap<&str, usize> = seeds
            .iter()
            .map(|(cid, e)| (e.sequence_with_caps.as_str(), *cid))
            .collect();
        let records: Vec<C4GaDeCheckpointRecord> = if config.shard.is_some() {
            st.read_jsonl(&ckpt_file)
                .map_err(|e| OligomerError::Evaluation(e.to_string()))?
        } else {
            st.read_jsonl_prefix(&ckpt_prefix)
                .map_err(|e| OligomerError::Evaluation(e.to_string()))?
        };
        for mut rec in records {
            if let Some(&cid) = seq_to_id.get(rec.sequence_with_caps.as_str()) {
                rec.eval.candidate_id = cid;
                rec.eval.best_pdb = rec.best_pdb;
                cached_de.insert((rec.sequence_with_caps, rec.state_label), rec.eval);
            }
        }
    }

    let mut de_jobs = Vec::with_capacity(seeds.len() * config.states.len());
    for (cand_id, entry) in &seeds {
        for (si, state) in config.states.iter().enumerate() {
            if !cached_de.contains_key(&(entry.sequence_with_caps.clone(), state.label.clone())) {
                de_jobs.push((*cand_id, si, entry, state));
            }
        }
    }

    let new_de: Vec<Option<C4GaOligomerEval>> = de_jobs
        .into_par_iter()
        .map(|(cand_id, si, entry, state)| {
            let is_c4 = state.symmetry == Symmetry::Cn(4);
            let (coarse_r, coarse_p, coarse_phi, _) = if is_c4 {
                (
                    entry.best_r_c4,
                    entry.best_pitch_c4,
                    aligned_phi + entry.best_dphi_c4,
                    0.0,
                )
            } else {
                best_coarse.get(&(cand_id, si)).copied().unwrap_or_else(|| {
                    (
                        estimated_major_radius_for_sym(state.symmetry, &config.target_params),
                        -140.0,
                        aligned_phi,
                        f64::INFINITY,
                    )
                })
            };
            let r_min_safe = r_min_safe_for_sym(state.symmetry, &config.target_params);
            let coarse_r_safe = coarse_r.max(r_min_safe + 0.3);
            let r_half = (coarse_r_safe - r_min_safe).clamp(0.4, 2.0);
            let pitch_half = if coarse_p.abs() > 450.0 { 450.0 } else { 150.0 };
            let apply_phi_lock = is_c4 || config.lock_competitor_phi;
            let (phi_center, phi_half) = if apply_phi_lock {
                (aligned_phi, config.max_phi_dev_deg)
            } else if state.num_chains() == 2 {
                (coarse_phi, 180.0)
            } else {
                (coarse_phi, 45.0)
            };
            let z_param = match state.symmetry {
                Symmetry::Dn(_) => ParamValue::dynamic(0.0, 3.0),
                _ => ParamValue::fixed(0.0),
            };

            let opt_spec = OptimizeSpec {
                symmetry: state.symmetry,
                objective: OptObjective::Internal,
                keep_gly: true,
                de: DeConfig {
                    pop_size: config.de_pop_size,
                    generations: config.de_generations,
                    cxpb: 0.7,
                    diff_weight: 0.5,
                    neighbours: None,
                    seed: config.seed ^ ((cand_id as u64 * 179) + si as u64),
                    threads: None,
                    store_history: false,
                    early_stop_patience: config.early_stop_patience,
                    ..DeConfig::default()
                },
                helices: vec![OptHelixSpec {
                    sequence: entry.sequence_with_caps.clone(),
                    bundle_radius: ParamValue::dynamic(coarse_r_safe, r_half),
                    pitch: Some(ParamValue::dynamic(coarse_p, pitch_half)),
                    phi_c_alpha_deg: ParamValue::dynamic(phi_center, phi_half),
                    azimuth_deg: None,
                    z_offset: z_param,
                    residues_per_turn: None,
                    orientation: Orientation::Parallel,
                    twist_mode: TwistMode::UncoupledLabFrame,
                    minor_params: config.target_params.clone(),
                    chain_id: None,
                }],
                ..OptimizeSpec::default()
            };

            let opt_res = match optimize_bundle(&opt_spec, ff, energy_opts, daspr_cfg) {
                Ok(res) => res,
                Err(err) => {
                    eprintln!(
                        "warning: skipping C4 GA cand #{cand_id:02} state {} DE ({err})",
                        state.label
                    );
                    return None;
                }
            };
            let m_chains = state.num_chains();
            let conv: ConvergenceStats = opt_res.convergence_diagnostics(
                m_chains,
                3,
                config.tail_drop_tol_per_chain,
                config.last_drop_tol_per_chain,
            );
            let st = ScoredStructure::from_pdb_str(&opt_res.best_pdb).ok()?;
            let sasa = compute_buried_sasa(&st, ff, 1.4, 92);
            let orient = measure_triad_orientation(&st, &full_layout);
            let arom_contacts = measure_interchain_aromatic_contacts(&st);
            let h0 = &opt_res.best_spec.helices[0];
            let abs_phi_dev_deg = wrap_angle_180_deg(h0.phi_c_alpha_deg - aligned_phi).abs();
            let buried_hydro_to_total_ratio = if sasa.buried_total_per_chain > 1e-9 {
                (sasa.buried_sc_hydro_per_chain / sasa.buried_total_per_chain).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let e_int = opt_res.best_energy.internal.total;
            let e_per_chain = e_int / (m_chains as f64);
            let de_assoc_per_chain = e_per_chain - entry.e_3d_right;
            let e_inter_per_chain = opt_res.best_energy.interaction.total / (m_chains as f64);
            let n_sc = sequence_sc_heavy_atoms(&entry.indices);
            let inv_sc = if n_sc > 0.0 { 1.0 / n_sc } else { 0.0 };

            let ev = C4GaOligomerEval {
                candidate_id: cand_id,
                sequence_with_caps: entry.sequence_with_caps.clone(),
                schedule: config.schedule,
                repeat_tier: entry.repeat_tier,
                pattern_family: entry.pattern_family,
                arom_chem: entry.arom_chem,
                motif: entry.motif.clone(),
                trp_count: entry.trp_count,
                arom_count: entry.arom_count,
                state_label: state.label.clone(),
                num_chains: m_chains,
                is_parallel: state.is_parallel(),
                is_target_state: is_c4,
                coarse_best_radius: coarse_r,
                coarse_best_pitch: coarse_p,
                opt_radius: h0.bundle_radius,
                opt_pitch: h0.pitch.unwrap_or(0.0),
                opt_phi_c_alpha_deg: h0.phi_c_alpha_deg,
                opt_z_offset: h0.z_offset,
                min_interchain_ca_dist: measure_min_ca_distance(&opt_res.best_spec),
                buried_total_sasa_per_chain: sasa.buried_total_per_chain,
                buried_sc_hydro_sasa_per_chain: sasa.buried_sc_hydro_per_chain,
                buried_sc_hydro_fraction: sasa.buried_sc_hydro_fraction,
                e_bundle_internal: e_int,
                e_per_chain,
                de_assoc_per_chain,
                e_inter_per_chain,
                sc_heavy_atoms_per_chain: n_sc,
                de_assoc_per_sc_atom: de_assoc_per_chain * inv_sc,
                e_inter_per_sc_atom: e_inter_per_chain * inv_sc,
                still_minimizing: conv.still_minimizing,
                tail_drop_per_chain: conv.tail_drop_per_chain,
                last_gen_drop_per_chain: conv.last_gen_drop_per_chain,
                final_pop_std_per_chain: conv.final_pop_std_per_chain,
                boundary_hits: conv.boundary_hits,
                e_3d_hand_gap: entry.hand_gap,
                abs_phi_dev_deg,
                buried_hydro_to_total_ratio,
                center_inward_proj_a: orient.center_inward_proj_a,
                back_inward_proj_a: orient.back_inward_proj_a,
                interchain_arom_pairs: arom_contacts.interchain_arom_pairs_45,
                interchain_arom_pairs_per_chain: arom_contacts.pairs_per_chain,
                min_interchain_arom_dist_a: arom_contacts.min_interchain_arom_dist_a,
                best_pdb: opt_res.best_pdb,
            };
            if let Some(ckpt) = &store {
                let rec = C4GaDeCheckpointRecord {
                    sequence_with_caps: ev.sequence_with_caps.clone(),
                    state_label: ev.state_label.clone(),
                    eval: ev.clone(),
                    best_pdb: ev.best_pdb.clone(),
                };
                let _ = ckpt.append_jsonl(&ckpt_file, &rec);
            }
            Some(ev)
        })
        .collect();

    let mut de_evaluations: Vec<C4GaOligomerEval> = cached_de.into_values().collect();
    de_evaluations.extend(new_de.into_iter().flatten());
    de_evaluations.sort_by(|a, b| {
        a.candidate_id
            .cmp(&b.candidate_id)
            .then_with(|| a.state_label.cmp(&b.state_label))
    });

    Ok(C4GaReport {
        schedule: config.schedule,
        archive_entries: all_entries,
        de_evaluations,
    })
}

/// Runs the MAP-Elites memetic GA + full 8-state DE validation targeting parallel `C4` tetramers.
pub fn design_c4_ga<F: ForceField + ?Sized>(
    config: &C4GaConfig,
    surrogate: Option<&PairSurrogateModel>,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<C4GaReport, OligomerError> {
    validate_c4_ga_config(config)?;
    resolve_daspr_available(daspr_cfg)?;

    let owned_surrogate;
    let model = match surrogate {
        Some(s) => s,
        None => {
            let probe_cfg = ProbeConfig {
                minor_params: config.target_params.clone(),
                anchor: AnchorParity::Both,
                threads: config.threads,
                ..ProbeConfig::default()
            };
            let report = probe_pair_interactions(&probe_cfg, ff, energy_opts, daspr_cfg)
                .map_err(|e| OligomerError::Design(crate::design::DesignError::Probe(e)))?;
            owned_surrogate =
                PairSurrogateModel::from_probe_report(&report, config.target_params.handedness)?;
            &owned_surrogate
        }
    };

    if let Some(threads) = config.threads {
        if threads == 0 {
            return Err(OligomerError::InvalidConfig(
                "threads must be >= 1".to_string(),
            ));
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| OligomerError::Evaluation(e.to_string()))?;
        pool.install(|| run_c4_ga_inner(config, model, ff, energy_opts, daspr_cfg))
    } else {
        run_c4_ga_inner(config, model, ff, energy_opts, daspr_cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::CHEM_GROUP_ORDER;
    use crate::triad::synthesis_friendly_exclusions;

    fn ga_test_config(schedule: RepeatSchedule) -> C4GaConfig {
        let mut excl = synthesis_friendly_exclusions();
        excl.push(CanonicalResidue::Asp);
        C4GaConfig {
            schedule,
            excluded_residues: excl,
            ..C4GaConfig::default()
        }
    }

    fn assert_invariants(
        c: &C4GaChromosome,
        layout: &TriadLayout,
        cfg: &C4GaConfig,
        forbidden: &[CanonicalResidue],
    ) {
        assert!((-cfg.max_phi_dev_deg..=cfg.max_phi_dev_deg).contains(&c.dphi_c4));
        match c.tier {
            C4RepeatTier::Strict4x => {
                for u in 1..4 {
                    assert_eq!(c.triads[u], c.triads[0]);
                }
            }
            C4RepeatTier::Period2 => {
                assert_eq!(c.triads[2], c.triads[0]);
                assert_eq!(c.triads[3], c.triads[1]);
            }
            C4RepeatTier::FreeAxial => {}
        }
        let (arom, wy, trp) = c.count_aromatics();
        assert!((cfg.min_aromatics..=cfg.max_aromatics).contains(&arom), "arom={arom}");
        assert!(wy >= cfg.min_trp_tyr, "wy={wy}");
        assert!(trp >= cfg.min_trp, "trp={trp}");

        for unit in &c.triads {
            assert!(!(is_aromatic(unit[0]) && is_aromatic(unit[1])));
            assert!(!(is_aromatic(unit[1]) && is_aromatic(unit[2])));
            assert!(unit.iter().any(|&a| is_hydrophobic_core(a)));
        }

        let idx = c.assemble(layout);
        let net_q = net_charge_of(&idx);
        assert!((-2..=4).contains(&net_q), "net_q={net_q}");
        for &ix in &idx {
            let aa = CHEM_GROUP_ORDER[ix];
            assert!(!forbidden.contains(&aa), "forbidden {aa:?} leaked");
        }
        let (fam, _) = classify_triad_pattern(&c.triads);
        assert!(
            cfg.allowed_pattern_families.contains(&fam),
            "disallowed pattern family {fam:?} leaked for tier {:?}",
            c.tier
        );
    }

    #[test]
    fn repair_enforces_spps_exclusions_aromatics_trp_tyr_no_adjacent_and_charge() {
        let forbidden = [
            CanonicalResidue::Asp,
            CanonicalResidue::His,
            CanonicalResidue::Arg,
            CanonicalResidue::Thr,
            CanonicalResidue::Cys,
            CanonicalResidue::Met,
            CanonicalResidue::Pro,
        ];
        for schedule in [RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766] {
            let layout = TriadLayout::build(schedule).unwrap();
            let cfg = ga_test_config(schedule);
            validate_c4_ga_config(&cfg).unwrap();
            let pools = C4GaPools::for_config(&cfg);
            let mut rng = ChaCha8Rng::seed_from_u64(42);
            let families = C4PatternFamily::all();
            let chems = C4AromChem::all();
            for i in 0..200 {
                let tier = cfg.repeat_tiers[i % cfg.repeat_tiers.len()];
                let fam = families[i % families.len()];
                let chem = chems[i % chems.len()];
                let mut chrom = C4GaChromosome::random_seeded(tier, fam, chem, &pools, &cfg, &mut rng);
                // Corrupt aromaticity and charge, then repair.
                chrom.triads[0] = [
                    CanonicalResidue::Trp,
                    CanonicalResidue::Trp,
                    CanonicalResidue::Trp,
                ];
                chrom.dphi_c4 = 120.0;
                chrom.left_flank = [CanonicalResidue::Lys; 4];
                chrom.right_flank = [CanonicalResidue::Lys; 4];
                chrom.repair(&pools, &cfg, &mut rng);
                assert_invariants(&chrom, &layout, &cfg, &forbidden);
            }
        }
    }

    #[test]
    fn crossover_and_mutation_preserve_invariants_and_phi_bounds() {
        let forbidden = [
            CanonicalResidue::Asp,
            CanonicalResidue::His,
            CanonicalResidue::Arg,
            CanonicalResidue::Thr,
        ];
        let layout = TriadLayout::build(RepeatSchedule::Repeat6x4).unwrap();
        let cfg = ga_test_config(RepeatSchedule::Repeat6x4);
        let pools = C4GaPools::for_config(&cfg);
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let families = C4PatternFamily::all();
        let chems = C4AromChem::all();

        for i in 0..100 {
            let pa = C4GaChromosome::random_seeded(
                cfg.repeat_tiers[i % 3],
                families[i % 5],
                chems[i % 3],
                &pools,
                &cfg,
                &mut rng,
            );
            let pb = C4GaChromosome::random_seeded(
                cfg.repeat_tiers[(i + 1) % 3],
                families[(i + 2) % 5],
                chems[(i + 1) % 3],
                &pools,
                &cfg,
                &mut rng,
            );
            let mut child = C4GaChromosome::crossover(&pa, &pb, &pools, &cfg, &mut rng);
            child.mutate(&pools, &cfg, &mut rng);
            assert_invariants(&child, &layout, &cfg, &forbidden);
        }
    }

    #[test]
    fn pattern_family_and_arom_chem_classification() {
        let a = CanonicalResidue::Ala;
        let v = CanonicalResidue::Val;
        let w = CanonicalResidue::Trp;
        let y = CanonicalResidue::Tyr;
        let f = CanonicalResidue::Phe;

        assert_eq!(
            classify_triad_pattern(&[[a, v, w]; 4]),
            (C4PatternFamily::PeriphRight, C4AromChem::TrpOnly)
        );
        assert_eq!(
            classify_triad_pattern(&[[y, v, a]; 4]),
            (C4PatternFamily::PeriphLeft, C4AromChem::TyrPheOnly)
        );
        assert_eq!(
            classify_triad_pattern(&[[w, v, a], [a, v, y], [w, v, a], [a, v, y]]),
            (C4PatternFamily::DualRim, C4AromChem::MixedArom)
        );
        assert_eq!(
            classify_triad_pattern(&[[a, w, a], [a, v, a], [a, f, a], [a, v, a]]),
            (C4PatternFamily::CenterOnly, C4AromChem::MixedArom)
        );
        assert_eq!(
            classify_triad_pattern(&[[a, y, a], [a, v, w], [a, v, a], [a, v, a]]),
            (C4PatternFamily::CoreAndRim, C4AromChem::MixedArom)
        );
    }

    #[test]
    fn map_elites_archive_retains_diverse_niches_under_identity_cap() {
        let cfg = ga_test_config(RepeatSchedule::Repeat6x4);
        let pools = C4GaPools::for_config(&cfg);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mut archive: HashMap<NicheKey, Vec<(C4GaChromosome, C4GaArchiveEntry)>> = HashMap::new();

        for (idx, &fam) in C4PatternFamily::all().iter().enumerate() {
            for copy in 0..5 {
                let c = C4GaChromosome::random_seeded(
                    C4RepeatTier::FreeAxial,
                    fam,
                    C4AromChem::TrpOnly,
                    &pools,
                    &cfg,
                    &mut rng,
                );
                let core = format!("TESTSEQ{:02}{:02}AAAAAAAAAAAA", idx, copy);
                let ent = C4GaArchiveEntry {
                    sequence_with_caps: format!("Ac-{core}-NH2"),
                    sequence_core: core,
                    schedule: RepeatSchedule::Repeat6x4,
                    repeat_tier: C4RepeatTier::FreeAxial,
                    pattern_family: fam,
                    arom_chem: C4AromChem::TrpOnly,
                    motif: c.motif_code(),
                    trp_count: 1,
                    arom_count: 1,
                    net_charge: 0,
                    aligned_phi_deg: 0.0,
                    best_r_c4: 9.5,
                    best_pitch_c4: -220.0,
                    best_dphi_c4: 0.0,
                    e_3d_right: -10.0,
                    e_3d_left_decoy: 0.0,
                    hand_gap: 10.0,
                    ga_de_assoc_c4: -80.0 - (copy as f64),
                    ga_e_inter_c4: -70.0,
                    ga_hydro_sasa_c4: 550.0,
                    ga_hydro_ratio_c4: 0.80,
                    ga_center_inward_proj_a: 5.0,
                    interchain_arom_pairs: 4,
                    interchain_arom_pairs_per_chain: 2.0,
                    min_interchain_arom_dist_a: 3.6,
                    ga_best_comp_state: "C6".to_string(),
                    ga_sel_gap: 5.0,
                    ga_fitness: -200.0 - (copy as f64),
                    promoted_to_de: false,
                    indices: vec![],
                };
                insert_map_elites(&mut archive, c, ent, 2, 0.85);
            }
        }
        assert_eq!(archive.len(), 5);
        for cell in archive.values() {
            assert!(cell.len() <= 2);
        }
    }

    #[test]
    fn measure_interchain_aromatic_contacts_detects_close_ring_pairs() {
        use crate::energy::{ScoredAtom, ScoredChain, ScoredResidue};

        let make_tyr = |seq_id: i32, dx: f64, dy: f64, dz: f64| -> ScoredResidue {
            let coords = [
                ("CG", [dx, dy, dz]),
                ("CD1", [dx + 1.2, dy, dz]),
                ("CD2", [dx - 1.2, dy, dz]),
                ("CE1", [dx + 1.2, dy + 1.2, dz]),
                ("CE2", [dx - 1.2, dy + 1.2, dz]),
                ("CZ", [dx, dy + 2.4, dz]),
            ];
            let atoms = coords
                .into_iter()
                .map(|(name, xyz)| ScoredAtom {
                    atom_name: name.to_string(),
                    element: "C".to_string(),
                    pos: Point3::new(xyz[0], xyz[1], xyz[2]),
                })
                .collect();
            ScoredResidue {
                seq_id,
                res_name: "TYR".to_string(),
                atoms,
                reference_pos: Point3::new(dx, dy, dz),
            }
        };

        // Chain A has TYR 3 at x=0 and TYR 15 at x=14; Chain B has TYR 3 at x=0, z=3.8 (stacking)
        // and TYR 15 at x=14, z=12.0 (far).
        let st = ScoredStructure {
            chains: vec![
                ScoredChain {
                    chain_id: 'A',
                    residues: vec![make_tyr(3, 0.0, 0.0, 0.0), make_tyr(15, 14.0, 0.0, 0.0)],
                },
                ScoredChain {
                    chain_id: 'B',
                    residues: vec![make_tyr(3, 0.0, 0.0, 3.8), make_tyr(15, 14.0, 0.0, 12.0)],
                },
            ],
        };

        let metrics = measure_interchain_aromatic_contacts(&st);
        assert_eq!(metrics.interchain_arom_pairs_45, 1);
        assert!((metrics.pairs_per_chain - 1.0).abs() < 1e-9);
        assert!((metrics.min_interchain_arom_dist_a - 3.8).abs() < 1e-6);
    }

    #[test]
    fn repair_enforces_allowed_pattern_families_dual_rim_and_center_only() {
        let forbidden = [
            CanonicalResidue::Asp,
            CanonicalResidue::His,
            CanonicalResidue::Arg,
            CanonicalResidue::Thr,
            CanonicalResidue::Cys,
            CanonicalResidue::Met,
            CanonicalResidue::Pro,
        ];
        for schedule in [RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766] {
            let layout = TriadLayout::build(schedule).unwrap();
            let mut cfg = ga_test_config(schedule);
            cfg.allowed_pattern_families =
                vec![C4PatternFamily::DualRim, C4PatternFamily::CenterOnly];
            validate_c4_ga_config(&cfg).unwrap();
            let pools = C4GaPools::for_config(&cfg);
            let mut rng = ChaCha8Rng::seed_from_u64(1337);
            let all_fams = C4PatternFamily::all();
            let chems = C4AromChem::all();

            for i in 0..150 {
                let tier = cfg.repeat_tiers[i % cfg.repeat_tiers.len()];
                let fam = all_fams[i % all_fams.len()];
                let chem = chems[i % chems.len()];
                let mut chrom =
                    C4GaChromosome::random_seeded(tier, fam, chem, &pools, &cfg, &mut rng);
                // Force CoreAndRim or single-rim into triads before repair to ensure strict repair.
                chrom.triads[0] = [CanonicalResidue::Ala, CanonicalResidue::Trp, CanonicalResidue::Tyr];
                chrom.triads[1] = [CanonicalResidue::Trp, CanonicalResidue::Val, CanonicalResidue::Ala];
                chrom.repair(&pools, &cfg, &mut rng);
                assert_invariants(&chrom, &layout, &cfg, &forbidden);

                let pb = C4GaChromosome::random_seeded(
                    cfg.repeat_tiers[(i + 1) % cfg.repeat_tiers.len()],
                    all_fams[(i + 2) % all_fams.len()],
                    chems[(i + 1) % chems.len()],
                    &pools,
                    &cfg,
                    &mut rng,
                );
                let mut child = C4GaChromosome::crossover(&chrom, &pb, &pools, &cfg, &mut rng);
                child.mutate(&pools, &cfg, &mut rng);
                assert_invariants(&child, &layout, &cfg, &forbidden);
            }
        }
    }

    #[test]
    fn validate_rejects_infeasible_tier_family_combo() {
        let mut cfg = ga_test_config(RepeatSchedule::Repeat6x4);
        cfg.repeat_tiers = vec![C4RepeatTier::Strict4x];
        cfg.allowed_pattern_families = vec![C4PatternFamily::DualRim];
        cfg.max_aromatics = 4;
        assert!(validate_c4_ga_config(&cfg).is_err());
    }

    #[test]
    fn measure_interchain_aromatic_contacts_excludes_clashing_pairs_below_2_6_a() {
        use crate::energy::{ScoredAtom, ScoredChain, ScoredResidue};

        let make_tyr = |seq_id: i32, dx: f64, dy: f64, dz: f64| -> ScoredResidue {
            let coords = [
                ("CG", [dx, dy, dz]),
                ("CD1", [dx + 1.2, dy, dz]),
                ("CD2", [dx - 1.2, dy, dz]),
                ("CE1", [dx + 1.2, dy + 1.2, dz]),
                ("CE2", [dx - 1.2, dy + 1.2, dz]),
                ("CZ", [dx, dy + 2.4, dz]),
            ];
            let atoms = coords
                .into_iter()
                .map(|(name, xyz)| ScoredAtom {
                    atom_name: name.to_string(),
                    element: "C".to_string(),
                    pos: Point3::new(xyz[0], xyz[1], xyz[2]),
                })
                .collect();
            ScoredResidue {
                seq_id,
                res_name: "TYR".to_string(),
                atoms,
                reference_pos: Point3::new(dx, dy, dz),
            }
        };

        // Clashing 1.9 Å pair on residue 3; valid 3.8 Å pair on residue 15.
        let st_clash_only = ScoredStructure {
            chains: vec![
                ScoredChain {
                    chain_id: 'A',
                    residues: vec![make_tyr(3, 0.0, 0.0, 0.0)],
                },
                ScoredChain {
                    chain_id: 'B',
                    residues: vec![make_tyr(3, 0.0, 0.0, 1.9)],
                },
            ],
        };
        let m_clash = measure_interchain_aromatic_contacts(&st_clash_only);
        assert_eq!(m_clash.interchain_arom_pairs_45, 0);
        assert!((m_clash.min_interchain_arom_dist_a - 1.9).abs() < 1e-6);

        let st_valid_and_clash = ScoredStructure {
            chains: vec![
                ScoredChain {
                    chain_id: 'A',
                    residues: vec![make_tyr(3, 0.0, 0.0, 0.0), make_tyr(15, 14.0, 0.0, 0.0)],
                },
                ScoredChain {
                    chain_id: 'B',
                    residues: vec![make_tyr(3, 0.0, 0.0, 1.9), make_tyr(15, 14.0, 0.0, 3.8)],
                },
            ],
        };
        let m_mix = measure_interchain_aromatic_contacts(&st_valid_and_clash);
        assert_eq!(m_mix.interchain_arom_pairs_45, 1);
        assert!((m_mix.min_interchain_arom_dist_a - 1.9).abs() < 1e-6);
    }

    #[test]
    fn c4_ga_fitness_rejects_unbound_clash_reward_hacking() {
        let mut cfg = ga_test_config(RepeatSchedule::Repeat6x4);
        cfg.arom_contact_weight = 5.0;
        cfg.min_interchain_arom_pairs = 1;

        let clean_contacts = C4AromContactMetrics {
            interchain_arom_pairs_45: 4,
            pairs_per_chain: 2.0,
            min_interchain_arom_dist_a: 3.6,
        };
        let clash_contacts = C4AromContactMetrics {
            interchain_arom_pairs_45: 0,
            pairs_per_chain: 0.0,
            min_interchain_arom_dist_a: 1.9,
        };

        let fit_bound_clean = compute_c4_ga_fitness(
            -65.0,
            -75.0,
            520.0,
            0.78,
            6.0,
            15.0,
            4.0,
            &clean_contacts,
            &cfg,
        );
        let fit_unbound_decoy = compute_c4_ga_fitness(
            25.0,
            -10.0,
            520.0,
            0.78,
            800.0,
            15.0,
            4.0,
            &clean_contacts,
            &cfg,
        );
        let fit_bound_clash = compute_c4_ga_fitness(
            -65.0,
            -75.0,
            520.0,
            0.78,
            6.0,
            15.0,
            4.0,
            &clash_contacts,
            &cfg,
        );

        assert!(
            fit_bound_clean < fit_unbound_decoy,
            "bound={fit_bound_clean} should beat unbound decoy={fit_unbound_decoy}"
        );
        assert!(
            fit_bound_clean < fit_bound_clash,
            "clean={fit_bound_clean} should beat clashing={fit_bound_clash}"
        );
    }

    #[test]
    fn center_require_trp_enforces_one_to_two_trp_in_center_only_and_rejects_strict_4x() {
        let mut bad_cfg = ga_test_config(RepeatSchedule::Repeat6x4);
        bad_cfg.repeat_tiers = vec![C4RepeatTier::Strict4x];
        bad_cfg.allowed_pattern_families = vec![C4PatternFamily::CenterOnly];
        bad_cfg.center_require_trp = true;
        assert!(validate_c4_ga_config(&bad_cfg).is_err());

        let forbidden = [
            CanonicalResidue::Asp,
            CanonicalResidue::His,
            CanonicalResidue::Arg,
            CanonicalResidue::Thr,
            CanonicalResidue::Cys,
            CanonicalResidue::Met,
            CanonicalResidue::Pro,
        ];
        for schedule in [RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766] {
            let layout = TriadLayout::build(schedule).unwrap();
            let mut cfg = ga_test_config(schedule);
            cfg.repeat_tiers = vec![C4RepeatTier::Period2, C4RepeatTier::FreeAxial];
            cfg.allowed_pattern_families =
                vec![C4PatternFamily::DualRim, C4PatternFamily::CenterOnly];
            cfg.center_require_trp = true;
            cfg.ile_core_bias = 0.75;
            validate_c4_ga_config(&cfg).unwrap();
            let pools = C4GaPools::for_config(&cfg);
            let mut rng = ChaCha8Rng::seed_from_u64(2026);
            let fams = [C4PatternFamily::DualRim, C4PatternFamily::CenterOnly];
            let chems = C4AromChem::all();

            let mut saw_dual_tyr_phe = false;
            for i in 0..120 {
                let tier = cfg.repeat_tiers[i % cfg.repeat_tiers.len()];
                let fam = fams[i % fams.len()];
                let chem = if fam == C4PatternFamily::CenterOnly {
                    *[C4AromChem::TrpOnly, C4AromChem::MixedArom]
                        .choose(&mut rng)
                        .unwrap()
                } else {
                    chems[i % chems.len()]
                };
                let chrom =
                    C4GaChromosome::random_seeded(tier, fam, chem, &pools, &cfg, &mut rng);
                assert_invariants(&chrom, &layout, &cfg, &forbidden);
                let (c_fam, c_chem) = classify_triad_pattern(&chrom.triads);
                let (_, _, trp_cnt) = chrom.count_aromatics();
                if c_fam == C4PatternFamily::CenterOnly {
                    assert!(
                        (1..=2).contains(&trp_cnt),
                        "CenterOnly trp_cnt={trp_cnt} outside 1..=2"
                    );
                } else if c_fam == C4PatternFamily::DualRim && c_chem == C4AromChem::TyrPheOnly {
                    saw_dual_tyr_phe = true;
                }

                let pb = C4GaChromosome::random_seeded(
                    cfg.repeat_tiers[(i + 1) % cfg.repeat_tiers.len()],
                    fams[(i + 1) % fams.len()],
                    C4AromChem::MixedArom,
                    &pools,
                    &cfg,
                    &mut rng,
                );
                let mut child = C4GaChromosome::crossover(&chrom, &pb, &pools, &cfg, &mut rng);
                child.mutate(&pools, &cfg, &mut rng);
                assert_invariants(&child, &layout, &cfg, &forbidden);
                let (ch_fam, _) = classify_triad_pattern(&child.triads);
                let (_, _, ch_trp) = child.count_aromatics();
                if ch_fam == C4PatternFamily::CenterOnly {
                    assert!(
                        (1..=2).contains(&ch_trp),
                        "mutated CenterOnly trp_cnt={ch_trp} outside 1..=2"
                    );
                }
            }
            assert!(
                saw_dual_tyr_phe,
                "DualRim should continue exploring Tyr/Phe-only motifs"
            );
        }
    }

    #[test]
    fn ile_core_bias_enriches_ile_at_center_slots() {
        let count_center_ile = |bias: f64| -> (usize, usize) {
            let mut cfg = ga_test_config(RepeatSchedule::Repeat6x4);
            cfg.repeat_tiers = vec![C4RepeatTier::Period2, C4RepeatTier::FreeAxial];
            cfg.allowed_pattern_families = vec![C4PatternFamily::DualRim];
            cfg.ile_core_bias = bias;
            let pools = C4GaPools::for_config(&cfg);
            let mut rng = ChaCha8Rng::seed_from_u64(77);
            let chems = C4AromChem::all();
            let mut n_ile = 0usize;
            let mut n_tot = 0usize;
            for i in 0..100 {
                let tier = cfg.repeat_tiers[i % cfg.repeat_tiers.len()];
                let c = C4GaChromosome::random_seeded(
                    tier,
                    C4PatternFamily::DualRim,
                    chems[i % chems.len()],
                    &pools,
                    &cfg,
                    &mut rng,
                );
                for u in 0..4 {
                    n_tot += 1;
                    if c.triads[u][1] == CanonicalResidue::Ile {
                        n_ile += 1;
                    }
                }
            }
            (n_ile, n_tot)
        };
        let (ile_hi, tot_hi) = count_center_ile(0.80);
        let (ile_lo, tot_lo) = count_center_ile(0.0);
        let frac_hi = ile_hi as f64 / tot_hi as f64;
        let frac_lo = ile_lo as f64 / tot_lo as f64;
        assert!(
            frac_hi > 0.65 && frac_hi > frac_lo + 0.25,
            "frac_hi={frac_hi:.3} vs frac_lo={frac_lo:.3}"
        );
    }

    #[test]
    fn recommended_endcaps_wrap_core_with_valid_ld_parity_and_clash_free_geometry() {
        use crate::geometry::build_beta_helix;

        for (schedule, exp_len, exp_prefix, exp_suffix) in [
            (RepeatSchedule::Repeat6x4, 28usize, "Ac-PG", "Np-NH2"),
            (RepeatSchedule::Repeat6766, 29usize, "Ac-PG", "nG-NH2"),
        ] {
            let core_layout = TriadLayout::build(schedule).unwrap();
            let (n_pre, c_suf, n_dh, c_dh) = recommended_endcaps_for_schedule(schedule);
            let mut params = HelixParams::beta_6_3();
            params.n_term_dihedrals = n_dh;
            params.c_term_dihedrals = c_dh;
            let cfg = C4GaConfig {
                schedule,
                n_cap_prefix: n_pre,
                c_cap_suffix: c_suf,
                target_params: params,
                ..ga_test_config(schedule)
            };
            validate_c4_ga_config(&cfg).unwrap();

            let pools = C4GaPools::for_config(&cfg);
            let mut rng = ChaCha8Rng::seed_from_u64(42);
            let chrom = C4GaChromosome::random_seeded(
                C4RepeatTier::Period2,
                C4PatternFamily::DualRim,
                C4AromChem::MixedArom,
                &pools,
                &cfg,
                &mut rng,
            );
            let core_idx = chrom.assemble(&core_layout);
            let full_idx = wrap_indices_with_caps(&core_idx, &cfg);
            assert_eq!(full_idx.len(), exp_len);

            let full_seq = indices_to_sequence(&full_idx, cfg.n_cap, cfg.c_cap);
            full_seq.validate_alternating().unwrap();
            let capped_str = format_capped_sequence(&full_seq);
            assert!(capped_str.starts_with(exp_prefix), "{capped_str}");
            assert!(capped_str.ends_with(exp_suffix), "{capped_str}");

            let decoy = cfg.target_params.mirror_enantiomer();
            assert!(decoy.n_term_dihedrals.is_empty());
            assert!(decoy.c_term_dihedrals.is_empty());

            let bb_seq = full_seq.as_poly_ala(true);
            let chain = build_beta_helix(&bb_seq, &cfg.target_params, 'A').unwrap();
            assert_eq!(chain.residues.len(), exp_len);
            for i in 0..chain.residues.len() {
                for j in (i + 2)..chain.residues.len() {
                    let ca_d = (chain.residues[i].ca - chain.residues[j].ca).norm();
                    assert!(
                        ca_d > 3.2,
                        "intra-chain CA clash between {i} and {j}: {ca_d:.2} A"
                    );
                }
            }
        }
    }
}
