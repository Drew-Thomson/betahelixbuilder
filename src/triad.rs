//! Repetitive 3-residue hydrophobic triad water-soluble trimer/tetramer (`C3`, `C4`, `D2`) workflow.
//!
//! Contracts the oligomerization interface to three adjacent residues per repeat unit
//! `(outer_left, center, outer_right)` across 4-unit `6×4` (`24` res) or `6,7,6,6` (`25` res)
//! schedules:
//! - Interfacial hydrophobic triads are locked identically across all 4 repeat units.
//! - Outermost triad slots are restricted to small residues (`A/S/T/V`, favoring `A/S/T`).
//! - Center triad slots explore aliphatic (`V/L/I`) and aromatic (`F/Y/W`) cores.
//! - Flanking/exterior polar residues use a repeating uncharged base with per-unit `K/R/D/E`
//!   charge variation to tune solubility and trimer/tetramer vs dimer/higher-oligomer selectivity.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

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
use crate::energy::{
    EnergyOptions, ForceField, ScoredStructure, compute_buried_sasa, evaluate_bundle,
};
use crate::hexamer::{circular_mean_azimuth_rad, format_sector_codes};
use crate::input::{
    BundleSpec, CCap, CanonicalResidue, Chirality, HelixParams, HelixPlacementParams, NCap,
    Orientation, Sequence, Symmetry, TwistMode,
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
#[cfg(test)]
use crate::probe::CHEM_GROUP_ORDER;
use crate::probe::{AnchorParity, ProbeConfig, probe_pair_interactions};
use crate::sidechain::{DasprConfig, pack_bundle_to_structure, resolve_daspr_available};

const SMALL_OUTER: [CanonicalResidue; 4] = [
    CanonicalResidue::Ala,
    CanonicalResidue::Ser,
    CanonicalResidue::Thr,
    CanonicalResidue::Val,
];

const CENTER_ALIPHATIC: [CanonicalResidue; 3] = [
    CanonicalResidue::Val,
    CanonicalResidue::Leu,
    CanonicalResidue::Ile,
];

const CENTER_AROMATIC: [CanonicalResidue; 3] = [
    CanonicalResidue::Phe,
    CanonicalResidue::Tyr,
    CanonicalResidue::Trp,
];

/// Trp-locked center pool for the dedicated tryptophan center class.
const CENTER_TRP: [CanonicalResidue; 1] = [CanonicalResidue::Trp];

const UNCHARGED_EXT: [CanonicalResidue; 6] = [
    CanonicalResidue::Gln,
    CanonicalResidue::Asn,
    CanonicalResidue::Ser,
    CanonicalResidue::Thr,
    CanonicalResidue::His,
    CanonicalResidue::Ala,
];

const NEG_CHARGED: [CanonicalResidue; 2] = [CanonicalResidue::Asp, CanonicalResidue::Glu];

/// Chemistry class at the center or peripheral rim of the 3-residue hydrophobic triad.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriadCenterClass {
    /// Bulky aliphatic center (`V/L/I`) with compact outer residues (`A/S/T/V`).
    Aliphatic,
    /// Aromatic center (`F/Y/W`) with compact outer residues (`A/S/T/V`).
    Aromatic,
    /// Tryptophan-locked center (`W`), for maximal interface burial and a near-UV CD reporter.
    Trp,
    /// Aliphatic center (`V/L/I`) with peripheral aromatic (`F/Y/W`) on `outer_right` (`+57.1°`).
    PeriphAromatic,
    /// Aliphatic center (`V/L/I`) with peripheral `Trp` on `outer_right` (`+57.1°`) at `trp_unit_loads`.
    PeriphTrp,
    /// Aliphatic center (`V/L/I`) with staggered `Trp` on `outer_left` `[0,2]` and `outer_right` `[1,3]`.
    PeriphTrpDual,
}

impl TriadCenterClass {
    /// Short CSV/subclass label (`aliphatic`, `aromatic`, `trp`, `periph_aromatic`, `periph_trp`, `periph_trp_dual`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Aliphatic => "aliphatic",
            Self::Aromatic => "aromatic",
            Self::Trp => "trp",
            Self::PeriphAromatic => "periph_aromatic",
            Self::PeriphTrp => "periph_trp",
            Self::PeriphTrpDual => "periph_trp_dual",
        }
    }

    /// Returns `true` when this class locks the center slot to tryptophan.
    pub fn is_trp(self) -> bool {
        matches!(self, Self::Trp)
    }

    /// Returns `true` when this class fans out over `trp_unit_loads` (`1, 2, 4`).
    pub fn uses_trp_loads(self) -> bool {
        matches!(self, Self::Trp | Self::PeriphTrp)
    }

    /// Returns `true` when aromatics are placed on the peripheral outer slots (`±57.1°`) around an aliphatic center.
    pub fn is_peripheral(self) -> bool {
        matches!(self, Self::PeriphAromatic | Self::PeriphTrp | Self::PeriphTrpDual)
    }

    fn allowed_center_residues(self) -> &'static [CanonicalResidue] {
        match self {
            Self::Aliphatic | Self::PeriphAromatic | Self::PeriphTrp | Self::PeriphTrpDual => {
                &CENTER_ALIPHATIC
            }
            Self::Aromatic => &CENTER_AROMATIC,
            Self::Trp => &CENTER_TRP,
        }
    }
}

/// Flanking charge grammar across the 4 repeat units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriadFlankMode {
    /// Left flanks allow `+` (`K/R`), right flanks allow `-` (`D/E`), favoring parallel `C3`/`C4`.
    ParallelBias,
    /// Both flanks allow `+`/`-` per unit, supporting both antiparallel `D2` and parallel `C3`/`C4`.
    MixedFlank,
}

impl TriadFlankMode {
    /// Short CSV/subclass label (`parallel_bias` or `mixed_flank`).
    pub fn label(self) -> &'static str {
        match self {
            Self::ParallelBias => "parallel_bias",
            Self::MixedFlank => "mixed_flank",
        }
    }
}

/// Residue role layout across 4 repeat units for a contracted 3-residue hydrophobic triad.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriadLayout {
    pub length: usize,
    pub schedule: RepeatSchedule,
    /// `start + 1` per repeat unit (outermost core position 1).
    pub outer_left_indices: Vec<usize>,
    /// `start + 2` per repeat unit (center core position).
    pub center_indices: Vec<usize>,
    /// `start + 3` per repeat unit (outermost core position 2).
    pub outer_right_indices: Vec<usize>,
    /// `start + 0` per repeat unit (left flanking exterior).
    pub left_flank_indices: Vec<usize>,
    /// `start + 4` per repeat unit (right flanking exterior).
    pub right_flank_indices: Vec<usize>,
    /// `start + 5` per repeat unit (opposite-face exterior).
    pub back_ext_indices: Vec<usize>,
    /// Inter-unit exterior spacer indices (`[12]` for `Repeat6766`).
    pub spacer_indices: Vec<usize>,
}

impl TriadLayout {
    /// Builds the 4-unit triad role layout for `Repeat6x4` (`24` res) or `Repeat6766` (`25` res).
    pub fn build(schedule: RepeatSchedule) -> Result<Self, OligomerError> {
        let Some(starts) = schedule.unit_starts() else {
            return Err(OligomerError::InvalidConfig(
                "TriadLayout requires Repeat6x4 or Repeat6766 schedule (got Free)".to_string(),
            ));
        };
        let length = schedule
            .total_length()
            .expect("scheduled repeat has fixed total length");

        let mut outer_left_indices = Vec::with_capacity(starts.len());
        let mut center_indices = Vec::with_capacity(starts.len());
        let mut outer_right_indices = Vec::with_capacity(starts.len());
        let mut left_flank_indices = Vec::with_capacity(starts.len());
        let mut right_flank_indices = Vec::with_capacity(starts.len());
        let mut back_ext_indices = Vec::with_capacity(starts.len());

        for &s in starts {
            left_flank_indices.push(s);
            outer_left_indices.push(s + 1);
            center_indices.push(s + 2);
            outer_right_indices.push(s + 3);
            right_flank_indices.push(s + 4);
            back_ext_indices.push(s + 5);
        }

        Ok(Self {
            length,
            schedule,
            outer_left_indices,
            center_indices,
            outer_right_indices,
            left_flank_indices,
            right_flank_indices,
            back_ext_indices,
            spacer_indices: schedule.spacer_indices().to_vec(),
        })
    }

    /// Returns all 12 core hydrophobic triad indices across the 4 repeat units.
    pub fn triad_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.center_indices.len() * 3);
        for t in 0..self.center_indices.len() {
            out.push(self.outer_left_indices[t]);
            out.push(self.center_indices[t]);
            out.push(self.outer_right_indices[t]);
        }
        out
    }

    /// `phi_c_alpha_deg` pointing the circular mean of the triad center axis along `radial_in` (`0°`).
    pub fn aligned_phi_c_alpha_deg(&self, params: &HelixParams) -> f64 {
        -circular_mean_azimuth_rad(&self.center_indices, params).to_degrees()
    }

    /// Returns a copy shifted by `n_prefix_len` N-terminal appended residues and `c_suffix_len`
    /// C-terminal appended residues so triad slots track core indices in capped sequences.
    pub fn shifted(&self, n_prefix_len: usize, c_suffix_len: usize) -> Self {
        let shift = |xs: &[usize]| -> Vec<usize> { xs.iter().map(|&i| i + n_prefix_len).collect() };
        Self {
            length: self.length + n_prefix_len + c_suffix_len,
            schedule: self.schedule,
            outer_left_indices: shift(&self.outer_left_indices),
            center_indices: shift(&self.center_indices),
            outer_right_indices: shift(&self.outer_right_indices),
            left_flank_indices: shift(&self.left_flank_indices),
            right_flank_indices: shift(&self.right_flank_indices),
            back_ext_indices: shift(&self.back_ext_indices),
            spacer_indices: shift(&self.spacer_indices),
        }
    }
}

/// Default oligomer panel competing trimers/tetramers (`C3`, `D2`, `C4`) against dimers (`C2`, `D1`)
/// and larger assemblies (`C5`, `C6`, `D3`).
pub fn default_triad_states() -> Vec<OligomerState> {
    ["C2", "D1", "C3", "D2", "C4", "C5", "C6", "D3"]
        .into_iter()
        .map(|s| OligomerState::parse(s).expect("valid built-in triad state"))
        .collect()
}

/// Returns `true` when `sym` is a trimer/tetramer target (`C3`, `C4`, or `D2`).
pub fn is_target_sym(sym: Symmetry) -> bool {
    matches!(sym, Symmetry::Cn(3) | Symmetry::Cn(4) | Symmetry::Dn(2))
}

/// Returns `true` when `state` is a trimer/tetramer target (`C3`, `C4`, or `D2`).
pub fn is_trimer_tetramer_target(state: &OligomerState) -> bool {
    is_target_sym(state.symmetry)
}

/// Default trimer/tetramer target state set (`C3`, `D2`, `C4`).
pub fn default_trimer_tetramer_targets() -> Vec<OligomerState> {
    ["C3", "D2", "C4"]
        .into_iter()
        .map(|s| OligomerState::parse(s).expect("valid built-in target state"))
        .collect()
}

/// Default dimer/trimer/tetramer target state set (`C2`, `D1`, `C3`, `D2`, `C4`).
pub fn default_dimer_trimer_tetramer_targets() -> Vec<OligomerState> {
    ["C2", "D1", "C3", "D2", "C4"]
        .into_iter()
        .map(|s| OligomerState::parse(s).expect("valid built-in target state"))
        .collect()
}

/// Returns `true` when `state` is a dimer/trimer/tetramer target (`C2`, `D1`, `C3`, `D2`, or `C4`).
pub fn is_dimer_trimer_tetramer_target(state: &OligomerState) -> bool {
    matches!(
        state.symmetry,
        Symmetry::Cn(2) | Symmetry::Dn(1) | Symmetry::Cn(3) | Symmetry::Dn(2) | Symmetry::Cn(4)
    )
}

/// Returns the hard-excluded residues for synthesis-friendly SPPS campaigns (`R`, `H`, `T`).
pub fn synthesis_friendly_exclusions() -> Vec<CanonicalResidue> {
    vec![
        CanonicalResidue::Arg,
        CanonicalResidue::His,
        CanonicalResidue::Thr,
    ]
}

/// Maps a tryptophan load (`1..=4`) onto a fixed sub-period pattern of repeat units.
///
/// The pattern is deterministic rather than searched, so the peptide stays as repetitive as the
/// load allows: load `4` has period `1`, load `2` has period `2`, and load `1` places the single
/// `Trp` in an interior unit to avoid terminal fraying.
///
/// Returns `None` for a load outside `1..=4`.
pub fn trp_unit_pattern(load: usize) -> Option<[bool; 4]> {
    match load {
        1 => Some([false, true, false, false]),
        2 => Some([true, false, true, false]),
        3 => Some([true, true, false, true]),
        4 => Some([true, true, true, true]),
        _ => None,
    }
}

/// Default tryptophan loads scanned for the [`TriadCenterClass::Trp`] class.
pub fn default_trp_unit_loads() -> Vec<usize> {
    vec![1, 2, 4]
}


/// Scoring mode for ranking triad oligomer candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StabilityScoreMode {
    /// Extensive per-chain objective rewarding raw interaction energy and buried hydrophobic SASA (Å²/chain).
    #[default]
    Extensive,
    /// Size-normalised per-side-chain-heavy-atom packing-quality objective.
    PerAtom,
}

impl StabilityScoreMode {
    /// Short CSV/manifest label (`extensive` or `per_atom`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Extensive => "extensive",
            Self::PerAtom => "per_atom",
        }
    }
}

fn default_sasa_weight() -> f64 {
    0.15
}

/// Weights for [`triad_stability_score`] and [`triad_extensive_stability_score`].
///
/// Defaults were calibrated against observed `water_trimer_tetramer` and `water_dtt_noD`
/// distributions so each term contributes a comparable share of the total spread.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StabilityWeights {
    /// Weight on inter-chain energy (`e_inter_per_chain` or `e_inter_per_sc_atom`, default `0.5`).
    pub interface: f64,
    /// Weight on the dimensionless buried side-chain hydrophobic fraction in `per_atom` mode (default `1.0`).
    pub pack: f64,
    /// Weight on buried side-chain hydrophobic SASA (Å²/chain) in `extensive` mode (default `0.15`).
    #[serde(default = "default_sasa_weight")]
    pub sasa: f64,
    /// Weight on the target-vs-competitor selectivity gap (default `0.35`).
    pub selectivity: f64,
}

impl Default for StabilityWeights {
    fn default() -> Self {
        Self {
            interface: 0.5,
            pack: 1.0,
            sasa: 0.15,
            selectivity: 0.35,
        }
    }
}

/// Size-normalised composite stability objective; **lower is better**.
///
/// ```text
/// stability = dE_assoc/atom
///           + w_iface * E_inter/atom
///           - w_pack  * buried_sc_hydro_fraction
///           - w_sel   * selectivity_gap/atom
/// ```
///
/// Dividing both energy terms by the per-chain side-chain heavy-atom count converts them from
/// extensive quantities into packing *quality*, which is what distinguishes a genuinely
/// complementary interface from a merely large one. `selectivity_gap` is a difference between
/// states of the same sequence, so it is normalised by the same divisor to keep units consistent.
///
/// Returns `f64::INFINITY` when `sc_heavy_atoms_per_chain` is non-positive, so that a
/// degenerate (all-glycine or unpacked) candidate sorts last rather than producing a NaN.
pub fn triad_stability_score(
    de_assoc_per_chain: f64,
    e_inter_per_chain: f64,
    buried_sc_hydro_fraction: f64,
    selectivity_gap: f64,
    sc_heavy_atoms_per_chain: f64,
    w: &StabilityWeights,
) -> f64 {
    if !sc_heavy_atoms_per_chain.is_finite() || sc_heavy_atoms_per_chain <= 0.0 {
        return f64::INFINITY;
    }
    let inv = 1.0 / sc_heavy_atoms_per_chain;
    let score = de_assoc_per_chain * inv + w.interface * e_inter_per_chain * inv
        - w.pack * buried_sc_hydro_fraction
        - w.selectivity * selectivity_gap * inv;
    if score.is_finite() { score } else { f64::INFINITY }
}

/// Extensive per-chain composite stability objective; **lower is better**.
///
/// ```text
/// stability = dE_assoc_per_chain
///           + w_iface * E_inter_per_chain
///           - w_sasa  * buried_sc_hydro_sasa_per_chain
///           - w_sel   * selectivity_gap
/// ```
///
/// Rewards absolute interaction strength and buried hydrophobic surface area (Å²/chain) without
/// dividing by total side-chain heavy atoms. Returns `f64::INFINITY` on non-finite inputs.
pub fn triad_extensive_stability_score(
    de_assoc_per_chain: f64,
    e_inter_per_chain: f64,
    buried_sc_hydro_sasa_per_chain: f64,
    selectivity_gap: f64,
    w: &StabilityWeights,
) -> f64 {
    let score = de_assoc_per_chain + w.interface * e_inter_per_chain
        - w.sasa * buried_sc_hydro_sasa_per_chain
        - w.selectivity * selectivity_gap;
    if score.is_finite() { score } else { f64::INFINITY }
}

/// Dispatches triad stability scoring for `mode` (`Extensive` or `PerAtom`).
#[allow(clippy::too_many_arguments)]
pub fn triad_score_for_mode(
    mode: StabilityScoreMode,
    de_assoc_per_chain: f64,
    e_inter_per_chain: f64,
    buried_sc_hydro_sasa_per_chain: f64,
    buried_sc_hydro_fraction: f64,
    selectivity_gap: f64,
    sc_heavy_atoms_per_chain: f64,
    w: &StabilityWeights,
) -> f64 {
    match mode {
        StabilityScoreMode::Extensive => triad_extensive_stability_score(
            de_assoc_per_chain,
            e_inter_per_chain,
            buried_sc_hydro_sasa_per_chain,
            selectivity_gap,
            w,
        ),
        StabilityScoreMode::PerAtom => triad_stability_score(
            de_assoc_per_chain,
            e_inter_per_chain,
            buried_sc_hydro_fraction,
            selectivity_gap,
            sc_heavy_atoms_per_chain,
            w,
        ),
    }
}

/// Sums side-chain heavy atoms over a residue-index vector (indices into `CHEM_GROUP_ORDER`).
///
/// This sequence-derived count is the normaliser used for *ranking*, because it is available at
/// every stage and does not vary with packing success. The structurally observed count is still
/// reported per evaluation as a cross-check.
pub fn sequence_sc_heavy_atoms(indices: &[usize]) -> f64 {
    indices
        .iter()
        .filter_map(|&i| crate::probe::CHEM_GROUP_ORDER.get(i))
        .map(|r| r.sidechain_heavy_atom_count() as f64)
        .sum()
}

/// Counts tryptophan residues in a capped or uncapped one-letter sequence (L and D alike).
pub fn count_trp(sequence: &str) -> usize {
    sequence
        .trim_start_matches("Ac-")
        .trim_end_matches("-NH2")
        .chars()
        .filter(|c| c.eq_ignore_ascii_case(&'w'))
        .count()
}

/// Wraps an angle difference in degrees into `[-180, 180)`.
pub fn wrap_angle_180_deg(deg: f64) -> f64 {
    (deg + 180.0).rem_euclid(360.0) - 180.0
}

/// 3D Cartesian orientation metrics checking whether the hydrophobic triad faces the bundle core.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct TriadOrientationMetrics {
    /// Mean inward projection (Å) of `center` side-chain centroids (`> 0` = core-facing, `< 0` = inverted).
    pub center_inward_proj_a: f64,
    /// Mean inward projection (Å) of `back_ext` side-chain centroids (`< 0` = solvent-facing, `> 0` = inverted).
    pub back_inward_proj_a: f64,
}

/// Measures whether the triad `center` (`0°`) faces the bundle core and `back_ext` (`171.4°`) faces solvent.
pub fn measure_triad_orientation(
    structure: &ScoredStructure,
    layout: &TriadLayout,
) -> TriadOrientationMetrics {
    let is_core_res = |seq_id: i32, res_name: &str| -> bool {
        seq_id >= 1 && res_name != "ACE" && res_name != "NH2"
    };

    let mut bx = 0.0_f64;
    let mut by = 0.0_f64;
    let mut n_bundle_ca = 0usize;
    for ch in &structure.chains {
        for r in &ch.residues {
            if !is_core_res(r.seq_id, &r.res_name) {
                continue;
            }
            if let Some(ca) = r.atoms.iter().find(|a| a.atom_name == "CA") {
                bx += ca.pos.x;
                by += ca.pos.y;
                n_bundle_ca += 1;
            }
        }
    }
    if n_bundle_ca == 0 {
        return TriadOrientationMetrics::default();
    }
    bx /= n_bundle_ca as f64;
    by /= n_bundle_ca as f64;

    let mean_slot_proj = |indices: &[usize],
                          res_map: &HashMap<i32, &crate::energy::ScoredResidue>,
                          cx: f64,
                          cy: f64,
                          ux: f64,
                          uy: f64|
     -> (f64, usize) {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for &idx in indices {
            let sid = (idx as i32) + 1;
            let Some(res) = res_map.get(&sid) else {
                continue;
            };
            let sc_atoms: Vec<_> = res
                .atoms
                .iter()
                .filter(|a| !matches!(a.atom_name.as_str(), "N" | "CA" | "C" | "O"))
                .collect();
            let (mx, my) = if !sc_atoms.is_empty() {
                let n = sc_atoms.len() as f64;
                (
                    sc_atoms.iter().map(|a| a.pos.x).sum::<f64>() / n,
                    sc_atoms.iter().map(|a| a.pos.y).sum::<f64>() / n,
                )
            } else if !res.atoms.is_empty() {
                let n = res.atoms.len() as f64;
                (
                    res.atoms.iter().map(|a| a.pos.x).sum::<f64>() / n,
                    res.atoms.iter().map(|a| a.pos.y).sum::<f64>() / n,
                )
            } else {
                continue;
            };
            sum += (mx - cx) * ux + (my - cy) * uy;
            cnt += 1;
        }
        (sum, cnt)
    };

    let mut ctr_sum = 0.0_f64;
    let mut ctr_cnt = 0usize;
    let mut back_sum = 0.0_f64;
    let mut back_cnt = 0usize;

    for ch in &structure.chains {
        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;
        let mut n_ca = 0usize;
        let mut res_map = HashMap::new();
        for r in &ch.residues {
            if !is_core_res(r.seq_id, &r.res_name) {
                continue;
            }
            res_map.insert(r.seq_id, r);
            if let Some(ca) = r.atoms.iter().find(|a| a.atom_name == "CA") {
                cx += ca.pos.x;
                cy += ca.pos.y;
                n_ca += 1;
            }
        }
        if n_ca == 0 {
            continue;
        }
        cx /= n_ca as f64;
        cy /= n_ca as f64;
        let vx = bx - cx;
        let vy = by - cy;
        let vn = (vx * vx + vy * vy).sqrt();
        if vn < 1e-6 {
            continue;
        }
        let ux = vx / vn;
        let uy = vy / vn;

        let (cs, cc) = mean_slot_proj(&layout.center_indices, &res_map, cx, cy, ux, uy);
        let (bs, bc) = mean_slot_proj(&layout.back_ext_indices, &res_map, cx, cy, ux, uy);
        ctr_sum += cs;
        ctr_cnt += cc;
        back_sum += bs;
        back_cnt += bc;
    }

    TriadOrientationMetrics {
        center_inward_proj_a: if ctr_cnt > 0 {
            ctr_sum / (ctr_cnt as f64)
        } else {
            0.0
        },
        back_inward_proj_a: if back_cnt > 0 {
            back_sum / (back_cnt as f64)
        } else {
            0.0
        },
    }
}

/// Stratification key for a center class at a given load (`trp:w2`, `periph_trp:w2`, `aliphatic`, ...).
///
/// Loads are only distinguished for the classes that fan out over `trp_unit_loads` (`Trp` and
/// `PeriphTrp`); fixed-pattern classes stay unqualified so existing labels remain stable.
pub fn triad_subclass_key(center_class: TriadCenterClass, center_load: usize) -> String {
    if center_class.uses_trp_loads() {
        format!("{}:w{}", center_class.label(), center_load)
    } else {
        center_class.label().to_string()
    }
}

/// Stratification key combining [`triad_subclass_key`] with the locked interface motif.
pub fn triad_class_key(
    center_class: TriadCenterClass,
    center_load: usize,
    motif: &str,
) -> String {
    format!("{}:{}", triad_subclass_key(center_class, center_load), motif)
}

/// Configuration for the repetitive 3-residue triad trimer/tetramer design workflow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TriadWorkflowConfig {
    /// Repeat schedule (`Repeat6x4` = 24 res or `Repeat6766` = 25 res).
    pub schedule: RepeatSchedule,
    pub n_cap: NCap,
    pub c_cap: CCap,
    pub target_params: HelixParams,
    pub center_classes: Vec<TriadCenterClass>,
    pub flank_modes: Vec<TriadFlankMode>,
    pub exclude_arg: bool,
    /// Additional residues hard-excluded from all generated triad, flank, exterior, and spacer pools.
    pub excluded_residues: Vec<CanonicalResidue>,
    /// Target oligomer states favored over non-target competitors in `config.states`.
    pub target_states: Vec<OligomerState>,
    /// Tryptophan loads (`1..=4` repeat units) scanned for [`TriadCenterClass::Trp`].
    pub trp_unit_loads: Vec<usize>,
    /// Ranking score mode (`extensive` default vs `per_atom`).
    pub score_mode: StabilityScoreMode,
    /// Weight on inter-chain energy in `stability_score`.
    pub interface_weight: f64,
    /// Weight on the dimensionless buried side-chain hydrophobic fraction in `per_atom` mode.
    pub pack_weight: f64,
    /// Weight on buried side-chain hydrophobic SASA (Å²/chain) in `extensive` mode.
    pub sasa_weight: f64,
    /// Weight on the target-vs-competitor selectivity gap in `stability_score`.
    pub selectivity_weight: f64,
    /// Weight on coarse target-vs-competitor selectivity gap in Stage 3A DE promotion.
    pub coarse_selectivity_weight: f64,
    /// Stage-1 SA preference bonus per `A/S/T` outer residue (`0.0` for `V`).
    pub small_outer_bonus: f64,
    /// Maximum allowed DE azimuthal deviation (deg) from `aligned_phi_deg` (`0°` core-inward).
    pub max_phi_dev_deg: f64,
    /// Apply `max_phi_dev_deg` to non-target competitor states as well as target states.
    pub lock_competitor_phi: bool,
    /// Minimum `buried_sc_hydro_sasa / buried_total_sasa` ratio required for a core-in topology.
    pub min_buried_hydro_ratio: f64,
    /// Optional minimum absolute buried side-chain hydrophobic SASA (Å²/chain) gate.
    pub min_buried_hydro_sasa: f64,
    pub monomer_specificity_weight: f64,
    pub flank_charge_weight: f64,
    pub min_monomer_hand_gap: f64,
    pub sa_restarts_per_class: usize,
    pub sa_steps: usize,
    pub coarse_pool_size: usize,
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

impl Default for TriadWorkflowConfig {
    fn default() -> Self {
        Self {
            schedule: RepeatSchedule::Repeat6x4,
            n_cap: NCap::Acetyl,
            c_cap: CCap::Amide,
            target_params: HelixParams::beta_6_3(),
            center_classes: vec![
                TriadCenterClass::Aliphatic,
                TriadCenterClass::Aromatic,
                TriadCenterClass::Trp,
            ],
            flank_modes: vec![TriadFlankMode::ParallelBias, TriadFlankMode::MixedFlank],
            exclude_arg: false,
            excluded_residues: Vec::new(),
            target_states: default_trimer_tetramer_targets(),
            trp_unit_loads: default_trp_unit_loads(),
            score_mode: StabilityScoreMode::Extensive,
            interface_weight: 0.5,
            pack_weight: 1.0,
            sasa_weight: 0.15,
            selectivity_weight: 0.35,
            coarse_selectivity_weight: 1.0,
            small_outer_bonus: 0.0,
            max_phi_dev_deg: 30.0,
            lock_competitor_phi: true,
            min_buried_hydro_ratio: 0.60,
            min_buried_hydro_sasa: 0.0,
            monomer_specificity_weight: 0.45,
            flank_charge_weight: 1.2,
            min_monomer_hand_gap: 5.0,
            sa_restarts_per_class: 24,
            sa_steps: 4000,
            coarse_pool_size: 100,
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

impl TriadWorkflowConfig {
    /// Returns the union of `excluded_residues` and `{Arg}` when `exclude_arg` is set.
    pub fn effective_excluded_set(&self) -> HashSet<CanonicalResidue> {
        let mut excluded: HashSet<CanonicalResidue> =
            self.excluded_residues.iter().copied().collect();
        if self.exclude_arg {
            excluded.insert(CanonicalResidue::Arg);
        }
        excluded
    }

    /// Returns `true` if `state` matches any configured target symmetry in `target_states`.
    pub fn is_target_state(&self, state: &OligomerState) -> bool {
        self.target_states
            .iter()
            .any(|t| t.symmetry == state.symmetry)
    }
}

/// Monomer gating & multi-state summary for one repetitive triad design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriadMonomerCandidate {
    pub candidate_id: usize,
    pub sequence_with_caps: String,
    pub sequence_core: String,
    pub schedule: RepeatSchedule,
    pub center_class: TriadCenterClass,
    pub flank_mode: TriadFlankMode,
    /// Number of repeat units carrying `Trp` at the center slot (`0` for non-`Trp` classes).
    #[serde(default)]
    pub trp_load: usize,
    /// Total tryptophan count per chain (the near-UV CD reporter load).
    #[serde(default)]
    pub trp_count: usize,
    /// Locked 3-residue core motif per repeat unit (`{outer_left}{center}{outer_right}`, e.g. `ALS`).
    pub triad_motif: String,
    pub left_flank_codes: String,
    pub right_flank_codes: String,
    pub net_charge: i32,
    pub aligned_phi_deg: f64,
    pub surr_target_de: f64,
    pub surr_hand_gap: f64,
    pub e_3d_right: f64,
    pub e_3d_left_decoy: f64,
    pub e_3d_hand_gap: f64,
    pub passed_hand_gate: bool,
    pub promoted_to_de: bool,
    pub coarse_target_de_assoc: f64,
    pub coarse_selectivity_gap: f64,
    pub best_target_state: String,
    pub target_assoc_per_chain: f64,
    pub best_competitor_state: String,
    pub competitor_assoc_per_chain: f64,
    pub selectivity_gap: f64,
    pub runner_up_state: String,
    pub runner_up_assoc_per_chain: f64,
    pub state_selectivity_gap: f64,
}

/// Full Stage-3B DE evaluation for one `(candidate, state)` pair in the triad workflow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriadOligomerEval {
    pub candidate_id: usize,
    pub sequence_with_caps: String,
    pub schedule: RepeatSchedule,
    pub center_class: TriadCenterClass,
    pub flank_mode: TriadFlankMode,
    /// Number of repeat units carrying `Trp` at the center slot (`0` for non-`Trp` classes).
    #[serde(default)]
    pub trp_load: usize,
    /// Total tryptophan count per chain (the near-UV CD reporter load).
    #[serde(default)]
    pub trp_count: usize,
    pub triad_motif: String,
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
    /// Mean side-chain heavy atoms per chain, the size normaliser for the energy terms.
    #[serde(default)]
    pub sc_heavy_atoms_per_chain: f64,
    /// `de_assoc_per_chain / sc_heavy_atoms_per_chain` (kcal/mol per side-chain heavy atom).
    #[serde(default)]
    pub de_assoc_per_sc_atom: f64,
    /// `e_inter_per_chain / sc_heavy_atoms_per_chain` (kcal/mol per side-chain heavy atom).
    #[serde(default)]
    pub e_inter_per_sc_atom: f64,
    pub still_minimizing: bool,
    pub tail_drop_per_chain: f64,
    pub last_gen_drop_per_chain: f64,
    pub final_pop_std_per_chain: f64,
    pub boundary_hits: usize,
    #[serde(default)]
    pub e_3d_hand_gap: f64,
    /// Absolute azimuthal deviation `|opt_phi - aligned_phi|` wrapped to `[0, 180]` deg.
    #[serde(default)]
    pub abs_phi_dev_deg: f64,
    /// Ratio `buried_sc_hydro_sasa_per_chain / buried_total_sasa_per_chain` (`0..=1`).
    #[serde(default)]
    pub buried_hydro_to_total_ratio: f64,
    /// Mean inward projection (Å) of `center` side-chain centroids (`> 0` = core-facing).
    #[serde(default)]
    pub center_inward_proj_a: f64,
    /// Mean inward projection (Å) of `back_ext` side-chain centroids (`< 0` = solvent-facing).
    #[serde(default)]
    pub back_inward_proj_a: f64,
    #[serde(skip)]
    pub best_pdb: String,
}

/// JSONL checkpoint record persisted per `(candidate, state)` Stage-3B DE evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriadDeCheckpointRecord {
    pub sequence_with_caps: String,
    pub state_label: String,
    pub eval: TriadOligomerEval,
    pub best_pdb: String,
}

/// Complete report returned by [`design_repeat_triad_oligomers`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriadWorkflowReport {
    pub schedule: RepeatSchedule,
    pub monomers: Vec<TriadMonomerCandidate>,
    pub de_evaluations: Vec<TriadOligomerEval>,
}

impl TriadWorkflowReport {
    /// Formats a summary of repetitive triad monomer and Stage-3B trimer/tetramer DE hits.
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "=== Repetitive Triad Trimer/Tetramer Workflow [{}] ({} coarse candidates, {} DE runs) ===\n",
            self.schedule.label(),
            self.monomers.len(),
            self.de_evaluations.len(),
        ));
        for m in self.monomers.iter().filter(|m| m.promoted_to_de) {
            let gate = if m.passed_hand_gate { "PASS" } else { "LOW_GAP" };
            out.push_str(&format!(
                "\n[Cand #{:02}] {} ({}, {}, triad={}, net={:+})\n  flanks L=[{}] R=[{}] | E_R={:.3} E_L={:.3} gap={:+.3} [{}]\n  Best Target ({}) dE={:+.3}/ch | Best Competitor ({}) dE={:+.3}/ch | sel={:+.3} | state_sel={:+.3} (vs {})\n",
                m.candidate_id,
                m.sequence_with_caps,
                m.center_class.label(),
                m.flank_mode.label(),
                m.triad_motif,
                m.net_charge,
                m.left_flank_codes,
                m.right_flank_codes,
                m.e_3d_right,
                m.e_3d_left_decoy,
                m.e_3d_hand_gap,
                gate,
                m.best_target_state,
                m.target_assoc_per_chain,
                m.best_competitor_state,
                m.competitor_assoc_per_chain,
                m.selectivity_gap,
                m.state_selectivity_gap,
                m.runner_up_state,
            ));
        }
        out
    }

    /// Exports monomer screening table (`water_triad_{sched}_monomers.csv`).
    pub fn monomer_csv(&self) -> String {
        let mut out = String::from(
            "candidate_id,sequence_with_caps,sequence_core,schedule,center_class,flank_mode,trp_load,trp_count,triad_motif,left_flank_codes,right_flank_codes,net_charge,aligned_phi_deg,surr_target_dE,surr_hand_gap,e_3d_right,e_3d_left_decoy,e_3d_hand_gap,passed_hand_gate,promoted_to_de,coarse_target_de_assoc,coarse_selectivity_gap,best_target_state,target_assoc_per_chain,best_competitor_state,competitor_assoc_per_chain,selectivity_gap,runner_up_state,runner_up_assoc_per_chain,state_selectivity_gap\n",
        );
        for m in &self.monomers {
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.4},{:.4},{:.6},{:.6},{:.6},{},{},{:.6},{:.6},{},{:.6},{},{:.6},{:.6},{},{:.6},{:.6}\n",
                m.candidate_id,
                m.sequence_with_caps,
                m.sequence_core,
                m.schedule.label(),
                m.center_class.label(),
                m.flank_mode.label(),
                m.trp_load,
                m.trp_count,
                m.triad_motif,
                m.left_flank_codes,
                m.right_flank_codes,
                m.net_charge,
                m.aligned_phi_deg,
                m.surr_target_de,
                m.surr_hand_gap,
                m.e_3d_right,
                m.e_3d_left_decoy,
                m.e_3d_hand_gap,
                m.passed_hand_gate,
                m.promoted_to_de,
                m.coarse_target_de_assoc,
                m.coarse_selectivity_gap,
                m.best_target_state,
                m.target_assoc_per_chain,
                m.best_competitor_state,
                m.competitor_assoc_per_chain,
                m.selectivity_gap,
                m.runner_up_state,
                m.runner_up_assoc_per_chain,
                m.state_selectivity_gap,
            ));
        }
        out
    }

    /// Exports full Stage-3B DE evaluations (`water_triad_{sched}_screen.csv`).
    pub fn oligomer_csv(&self) -> String {
        let mut out = String::from(
            "candidate_id,sequence_with_caps,schedule,center_class,flank_mode,trp_load,trp_count,triad_motif,state,num_chains,is_parallel,is_target_state,coarse_best_radius,coarse_best_pitch,opt_radius,opt_pitch,opt_phi_c_alpha_deg,opt_z_offset,min_interchain_ca_dist,buried_total_sasa_per_chain,buried_sc_hydro_sasa_per_chain,buried_sc_hydro_fraction,e_bundle_internal,e_per_chain,de_assoc_per_chain,e_inter_per_chain,sc_heavy_atoms_per_chain,de_assoc_per_sc_atom,e_inter_per_sc_atom,still_minimizing,tail_drop_per_chain,last_gen_drop_per_chain,final_pop_std_per_chain,boundary_hits,abs_phi_dev_deg,buried_hydro_to_total_ratio,center_inward_proj_a,back_inward_proj_a\n",
        );
        for e in &self.de_evaluations {
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{:.4},{:.2},{:.4},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.4},{:.6},{:.6},{:.6},{:.6},{:.2},{:.6},{:.6},{},{:.6},{:.6},{:.6},{},{:.2},{:.4},{:.3},{:.3}\n",
                e.candidate_id,
                e.sequence_with_caps,
                e.schedule.label(),
                e.center_class.label(),
                e.flank_mode.label(),
                e.trp_load,
                e.trp_count,
                e.triad_motif,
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
            ));
        }
        out
    }
}

struct TriadResiduePools {
    small_outer: Vec<CanonicalResidue>,
    center_aliphatic: Vec<CanonicalResidue>,
    center_aromatic: Vec<CanonicalResidue>,
    center_trp: Vec<CanonicalResidue>,
    uncharged_ext: Vec<CanonicalResidue>,
    pos_choices: Vec<CanonicalResidue>,
    neg_choices: Vec<CanonicalResidue>,
    ext_spacer_choices: Vec<CanonicalResidue>,
}

impl TriadResiduePools {
    fn for_config(config: &TriadWorkflowConfig) -> Self {
        let excluded = config.effective_excluded_set();
        let filter_slice = |items: &[CanonicalResidue]| -> Vec<CanonicalResidue> {
            items
                .iter()
                .copied()
                .filter(|aa| !excluded.contains(aa))
                .collect()
        };
        Self {
            small_outer: filter_slice(&SMALL_OUTER),
            center_aliphatic: filter_slice(TriadCenterClass::Aliphatic.allowed_center_residues()),
            center_aromatic: filter_slice(TriadCenterClass::Aromatic.allowed_center_residues()),
            center_trp: filter_slice(TriadCenterClass::Trp.allowed_center_residues()),
            uncharged_ext: filter_slice(&UNCHARGED_EXT),
            pos_choices: filter_slice(&[CanonicalResidue::Lys, CanonicalResidue::Arg]),
            neg_choices: filter_slice(&NEG_CHARGED),
            ext_spacer_choices: filter_slice(&POLAR_EXTERIOR),
        }
    }

    fn center_choices(&self, class: TriadCenterClass) -> &[CanonicalResidue] {
        match class {
            TriadCenterClass::Aliphatic
            | TriadCenterClass::PeriphAromatic
            | TriadCenterClass::PeriphTrp
            | TriadCenterClass::PeriphTrpDual => &self.center_aliphatic,
            TriadCenterClass::Aromatic => &self.center_aromatic,
            TriadCenterClass::Trp => &self.center_trp,
        }
    }
}

fn validate_config(config: &TriadWorkflowConfig) -> Result<(), OligomerError> {
    if config.schedule == RepeatSchedule::Free {
        return Err(OligomerError::InvalidConfig(
            "TriadWorkflowConfig requires Repeat6x4 or Repeat6766".to_string(),
        ));
    }
    let len = config.schedule.total_length().expect("non-free length");
    config
        .target_params
        .validate(len)
        .map_err(|e| OligomerError::InvalidConfig(e.to_string()))?;
    if config.center_classes.is_empty()
        || config.flank_modes.is_empty()
        || config.states.is_empty()
        || config.target_states.is_empty()
    {
        return Err(OligomerError::InvalidConfig(
            "center_classes, flank_modes, states, and target_states must be non-empty".to_string(),
        ));
    }
    for t in &config.target_states {
        if !config.states.iter().any(|s| s.symmetry == t.symmetry) {
            return Err(OligomerError::InvalidConfig(format!(
                "target state '{}' is not present in states panel",
                t.label
            )));
        }
    }
    let pools = TriadResiduePools::for_config(config);
    if pools.small_outer.is_empty()
        || pools.uncharged_ext.is_empty()
        || pools.pos_choices.is_empty()
        || pools.neg_choices.is_empty()
        || pools.ext_spacer_choices.is_empty()
    {
        return Err(OligomerError::InvalidConfig(
            "excluded_residues leaves one or more required triad/flank/exterior residue pools empty"
                .to_string(),
        ));
    }
    if config.center_classes.iter().any(|c| c.uses_trp_loads()) {
        if config.trp_unit_loads.is_empty() {
            return Err(OligomerError::InvalidConfig(
                "trp_unit_loads must be non-empty when 'trp' or 'periph_trp' is enabled"
                    .to_string(),
            ));
        }
        for &load in &config.trp_unit_loads {
            if trp_unit_pattern(load).is_none() {
                return Err(OligomerError::InvalidConfig(format!(
                    "trp load must be in 1..=4, got {load}"
                )));
            }
        }
        // A partial load needs a filler residue for the non-Trp units; without the aliphatic
        // pool those jobs would silently produce nothing.
        if config.center_classes.contains(&TriadCenterClass::Trp)
            && config.trp_unit_loads.iter().any(|&l| l < 4)
            && pools.center_aliphatic.is_empty()
        {
            return Err(OligomerError::InvalidConfig(
                "partial trp loads require a non-empty aliphatic center pool for the filler \
                 residue; relax excluded_residues or use trp load 4 only"
                    .to_string(),
            ));
        }
    }
    for &cc in &config.center_classes {
        if pools.center_choices(cc).is_empty() {
            return Err(OligomerError::InvalidConfig(format!(
                "excluded_residues leaves center class '{}' pool empty",
                cc.label()
            )));
        }
        if matches!(cc, TriadCenterClass::PeriphAromatic) && pools.center_aromatic.is_empty() {
            return Err(OligomerError::InvalidConfig(format!(
                "excluded_residues leaves center class '{}' aromatic outer pool empty",
                cc.label()
            )));
        }
        if matches!(
            cc,
            TriadCenterClass::PeriphTrp | TriadCenterClass::PeriphTrpDual
        ) && pools.center_trp.is_empty()
        {
            return Err(OligomerError::InvalidConfig(format!(
                "excluded_residues leaves center class '{}' tryptophan outer pool empty",
                cc.label()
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
    if config.coarse_pool_size == 0
        || config.top_de == 0
        || config.de_pop_size < 4
        || config.de_generations == 0
    {
        return Err(OligomerError::InvalidConfig(
            "coarse_pool_size >= 1, top_de >= 1, de_pop_size >= 4, de_generations >= 1 required"
                .to_string(),
        ));
    }
    if !(config.max_seq_identity > 0.0 && config.max_seq_identity <= 1.0) {
        return Err(OligomerError::InvalidConfig(format!(
            "max_seq_identity must be in (0, 1], got {}",
            config.max_seq_identity
        )));
    }
    if let Some(shard) = config.shard {
        ShardSpec::new(shard.index, shard.total).map_err(OligomerError::InvalidConfig)?;
    }
    Ok(())
}

#[derive(Clone)]
struct TriadChromosome {
    outer_left: CanonicalResidue,
    outer_left_alt: CanonicalResidue,
    outer_left_units: [bool; 4],
    center: CanonicalResidue,
    /// Center residue used in repeat units *not* selected by `trp_units`; shared by all of them,
    /// so the non-`Trp` units stay identical to one another and the peptide stays repetitive.
    center_alt: CanonicalResidue,
    /// Repeat units that carry `center`; the rest carry `center_alt`. All-`true` for the
    /// `aliphatic`/`aromatic` classes, which keep the original fully-repeating behaviour.
    center_units: [bool; 4],
    outer_right: CanonicalResidue,
    outer_right_alt: CanonicalResidue,
    outer_right_units: [bool; 4],
    base_left: CanonicalResidue,
    base_right: CanonicalResidue,
    base_back: CanonicalResidue,
    left_overrides: [Option<CanonicalResidue>; 4],
    right_overrides: [Option<CanonicalResidue>; 4],
    back_overrides: [Option<CanonicalResidue>; 4],
    spacer: CanonicalResidue,
}

impl TriadChromosome {
    fn motif_code(&self, center_class: TriadCenterClass) -> String {
        match center_class {
            TriadCenterClass::PeriphTrpDual => format!(
                "W{}W/{}{}",
                self.center.case_char(Chirality::L),
                self.outer_left_alt.case_char(Chirality::L),
                self.outer_right_alt.case_char(Chirality::L)
            ),
            TriadCenterClass::PeriphTrp => {
                let base = format!(
                    "{}{}{}",
                    self.outer_left.case_char(Chirality::L),
                    self.center.case_char(Chirality::L),
                    self.outer_right.case_char(Chirality::L)
                );
                if self.outer_right_units.iter().all(|&u| u) {
                    base
                } else {
                    format!("{}/{}", base, self.outer_right_alt.case_char(Chirality::L))
                }
            }
            _ => {
                let base = format!(
                    "{}{}{}",
                    self.outer_left.case_char(Chirality::L),
                    self.center.case_char(Chirality::L),
                    self.outer_right.case_char(Chirality::L)
                );
                if self.center_units.iter().all(|&u| u) {
                    base
                } else {
                    // Partial loads carry a second distinct interface motif; surface the filler center so
                    // diversity clustering and `iface_key` do not collapse different loads together.
                    format!("{}/{}", base, self.center_alt.case_char(Chirality::L))
                }
            }
        }
    }

    /// Number of repeat units carrying the (`Trp` or peripheral `Trp`) load.
    fn center_load(&self, center_class: TriadCenterClass) -> usize {
        match center_class {
            TriadCenterClass::PeriphTrp => self.outer_right_units.iter().filter(|&&u| u).count(),
            TriadCenterClass::PeriphTrpDual => 4,
            _ => self.center_units.iter().filter(|&&u| u).count(),
        }
    }

    fn small_outer_score(&self, bonus: f64) -> f64 {
        let mut score = 0.0;
        if self.outer_left != CanonicalResidue::Val {
            score += bonus;
        }
        if self.outer_right != CanonicalResidue::Val {
            score += bonus;
        }
        score
    }

    fn assemble(&self, layout: &TriadLayout) -> Vec<usize> {
        let mut idx = vec![0usize; layout.length];
        for t in 0..4 {
            idx[layout.left_flank_indices[t]] =
                res_idx(self.left_overrides[t].unwrap_or(self.base_left));
            idx[layout.outer_left_indices[t]] = res_idx(if self.outer_left_units[t] {
                self.outer_left
            } else {
                self.outer_left_alt
            });
            idx[layout.center_indices[t]] = res_idx(if self.center_units[t] {
                self.center
            } else {
                self.center_alt
            });
            idx[layout.outer_right_indices[t]] = res_idx(if self.outer_right_units[t] {
                self.outer_right
            } else {
                self.outer_right_alt
            });
            idx[layout.right_flank_indices[t]] =
                res_idx(self.right_overrides[t].unwrap_or(self.base_right));
            idx[layout.back_ext_indices[t]] =
                res_idx(self.back_overrides[t].unwrap_or(self.base_back));
        }
        for &sp in &layout.spacer_indices {
            idx[sp] = res_idx(self.spacer);
        }
        idx
    }

    fn flank_bonus(&self, flank_mode: TriadFlankMode) -> f64 {
        let mut pos_l = 0usize;
        let mut neg_r = 0usize;
        let mut pos_any = 0usize;
        let mut neg_any = 0usize;
        let mut comp_pairs = 0usize;

        for t in 0..4 {
            let ql = self.left_overrides[t].map_or(0, residue_formal_charge);
            let qr = self.right_overrides[t].map_or(0, residue_formal_charge);
            if ql > 0 {
                pos_l += 1;
                pos_any += 1;
            } else if ql < 0 {
                neg_any += 1;
            }
            if qr < 0 {
                neg_r += 1;
                neg_any += 1;
            } else if qr > 0 {
                pos_any += 1;
            }
            if ql * qr < 0 {
                comp_pairs += 1;
            }
        }
        match flank_mode {
            TriadFlankMode::ParallelBias => {
                (comp_pairs as f64) + 0.3 * ((pos_l.min(neg_r)) as f64)
            }
            TriadFlankMode::MixedFlank => {
                let both_signs = if pos_any > 0 && neg_any > 0 { 1.0 } else { 0.0 };
                0.5 * ((pos_any + neg_any).min(4) as f64) + both_signs
            }
        }
    }
}

struct TriadStage1Hit {
    indices: Vec<usize>,
    motif: String,
    /// Number of repeat units carrying the class center residue (`4` unless a partial load).
    center_load: usize,
    small_outer_score: f64,
    surr_tgt: f64,
    surr_gap: f64,
    obj_score: f64,
}

fn choose_balanced_charged(
    pos_choices: &[CanonicalResidue],
    neg_choices: &[CanonicalResidue],
    rng: &mut ChaCha8Rng,
) -> CanonicalResidue {
    if rng.random_bool(0.5) {
        *pos_choices.choose(rng).unwrap()
    } else {
        *neg_choices.choose(rng).unwrap()
    }
}

fn generate_stage1_triad_class(
    layout: &TriadLayout,
    center_class: TriadCenterClass,
    flank_mode: TriadFlankMode,
    center_load: usize,
    surrogate: &PairSurrogateModel,
    config: &TriadWorkflowConfig,
    rng: &mut ChaCha8Rng,
) -> Vec<TriadStage1Hit> {
    let pools = TriadResiduePools::for_config(config);
    let center_choices = pools.center_choices(center_class);
    if center_choices.is_empty() {
        return Vec::new();
    }
    let Some(load_units) = trp_unit_pattern(center_load) else {
        return Vec::new();
    };
    let (center_units, partial_center_load) = if center_class.is_trp() {
        let partial = !load_units.iter().all(|&u| u);
        if partial && pools.center_aliphatic.is_empty() {
            return Vec::new();
        }
        (load_units, partial)
    } else {
        ([true; 4], false)
    };

    let (outer_left, outer_left_alt, outer_left_units, center, center_alt, outer_right, outer_right_alt, outer_right_units) =
        match center_class {
            TriadCenterClass::PeriphAromatic => {
                if pools.center_aromatic.is_empty() {
                    return Vec::new();
                }
                let ol = *pools.small_outer.choose(rng).unwrap();
                let c = *center_choices.choose(rng).unwrap();
                let or = *pools.center_aromatic.choose(rng).unwrap();
                (ol, ol, [true; 4], c, c, or, or, [true; 4])
            }
            TriadCenterClass::PeriphTrp => {
                if pools.center_trp.is_empty() {
                    return Vec::new();
                }
                let ol = *pools.small_outer.choose(rng).unwrap();
                let c = *center_choices.choose(rng).unwrap();
                let or_alt = *pools.small_outer.choose(rng).unwrap();
                (
                    ol,
                    ol,
                    [true; 4],
                    c,
                    c,
                    CanonicalResidue::Trp,
                    or_alt,
                    load_units,
                )
            }
            TriadCenterClass::PeriphTrpDual => {
                if pools.center_trp.is_empty() {
                    return Vec::new();
                }
                let ol_alt = *pools.small_outer.choose(rng).unwrap();
                let c = *center_choices.choose(rng).unwrap();
                let or_alt = *pools.small_outer.choose(rng).unwrap();
                (
                    CanonicalResidue::Trp,
                    ol_alt,
                    [true, false, true, false],
                    c,
                    c,
                    CanonicalResidue::Trp,
                    or_alt,
                    [false, true, false, true],
                )
            }
            _ => {
                let ol = *pools.small_outer.choose(rng).unwrap();
                let c = *center_choices.choose(rng).unwrap();
                let c_alt = if partial_center_load {
                    *pools.center_aliphatic.choose(rng).unwrap()
                } else {
                    *center_choices.choose(rng).unwrap()
                };
                let or = *pools.small_outer.choose(rng).unwrap();
                (ol, ol, [true; 4], c, c_alt, or, or, [true; 4])
            }
        };

    let mut chrom = TriadChromosome {
        outer_left,
        outer_left_alt,
        outer_left_units,
        center,
        center_alt,
        center_units,
        outer_right,
        outer_right_alt,
        outer_right_units,
        base_left: *pools.uncharged_ext.choose(rng).unwrap(),
        base_right: *pools.uncharged_ext.choose(rng).unwrap(),
        base_back: *pools.uncharged_ext.choose(rng).unwrap(),
        left_overrides: [None; 4],
        right_overrides: [None; 4],
        back_overrides: [None; 4],
        spacer: *pools.uncharged_ext.choose(rng).unwrap(),
    };

    for t in 0..4 {
        if rng.random_bool(0.5) {
            chrom.left_overrides[t] = Some(match flank_mode {
                TriadFlankMode::ParallelBias => *pools.pos_choices.choose(rng).unwrap(),
                TriadFlankMode::MixedFlank => {
                    choose_balanced_charged(&pools.pos_choices, &pools.neg_choices, rng)
                }
            });
        }
        if rng.random_bool(0.5) {
            chrom.right_overrides[t] = Some(match flank_mode {
                TriadFlankMode::ParallelBias => *pools.neg_choices.choose(rng).unwrap(),
                TriadFlankMode::MixedFlank => {
                    choose_balanced_charged(&pools.pos_choices, &pools.neg_choices, rng)
                }
            });
        }
    }

    let eval_chrom = |c: &TriadChromosome| -> Option<TriadStage1Hit> {
        let idx = c.assemble(layout);
        let net_q = net_charge_of(&idx);
        if !(-2..=4).contains(&net_q) {
            return None;
        }
        let (st, sd) = surrogate.evaluate_indices(&idx, config.target_params.handedness);
        let surr_gap = sd - st;
        let outer_bonus = c.small_outer_score(config.small_outer_bonus);
        let flank_b = c.flank_bonus(flank_mode);
        let obj_score = st
            - config.monomer_specificity_weight * surr_gap
            - outer_bonus
            - config.flank_charge_weight * flank_b;
        Some(TriadStage1Hit {
            indices: idx,
            motif: c.motif_code(center_class),
            center_load: c.center_load(center_class),
            small_outer_score: outer_bonus,
            surr_tgt: st,
            surr_gap,
            obj_score,
        })
    };

    for _ in 0..120 {
        if eval_chrom(&chrom).is_some() {
            break;
        }
        for t in 0..4 {
            chrom.left_overrides[t] = None;
            chrom.right_overrides[t] = None;
            chrom.back_overrides[t] = None;
        }
        chrom.left_overrides[1] = Some(*pools.pos_choices.choose(rng).unwrap());
        chrom.right_overrides[1] = Some(*pools.neg_choices.choose(rng).unwrap());
        chrom.spacer = *pools.uncharged_ext.choose(rng).unwrap();
    }

    let Some(mut cur) = eval_chrom(&chrom) else {
        return Vec::new();
    };
    let mut archive = vec![TriadStage1Hit {
        indices: cur.indices.clone(),
        motif: cur.motif.clone(),
        center_load: cur.center_load,
        small_outer_score: cur.small_outer_score,
        surr_tgt: cur.surr_tgt,
        surr_gap: cur.surr_gap,
        obj_score: cur.obj_score,
    }];

    let t_start = 4.0_f64;
    let t_end = 0.05_f64;
    let denom = (config.sa_steps.max(2) - 1) as f64;

    for step in 0..config.sa_steps {
        let temp = t_start * (t_end / t_start).powf(step as f64 / denom);
        let mut next = chrom.clone();
        let mv: f64 = rng.random();

        if mv < 0.20 {
            match center_class {
                TriadCenterClass::PeriphAromatic => {
                    if rng.random_bool(0.5) {
                        let v = *pools.small_outer.choose(rng).unwrap();
                        next.outer_left = v;
                        next.outer_left_alt = v;
                    } else {
                        let v = *pools.center_aromatic.choose(rng).unwrap();
                        next.outer_right = v;
                        next.outer_right_alt = v;
                    }
                }
                TriadCenterClass::PeriphTrp => {
                    if !next.outer_right_units.iter().all(|&u| u) && rng.random_bool(0.5) {
                        next.outer_right_alt = *pools.small_outer.choose(rng).unwrap();
                    } else {
                        let v = *pools.small_outer.choose(rng).unwrap();
                        next.outer_left = v;
                        next.outer_left_alt = v;
                    }
                }
                TriadCenterClass::PeriphTrpDual => {
                    if rng.random_bool(0.5) {
                        next.outer_left_alt = *pools.small_outer.choose(rng).unwrap();
                    } else {
                        next.outer_right_alt = *pools.small_outer.choose(rng).unwrap();
                    }
                }
                _ => {
                    if rng.random_bool(0.5) {
                        let v = *pools.small_outer.choose(rng).unwrap();
                        next.outer_left = v;
                        next.outer_left_alt = v;
                    } else {
                        let v = *pools.small_outer.choose(rng).unwrap();
                        next.outer_right = v;
                        next.outer_right_alt = v;
                    }
                }
            }
        } else if mv < 0.35 {
            if center_class.is_peripheral() {
                let c = *center_choices.choose(rng).unwrap();
                next.center = c;
                next.center_alt = c;
            } else if partial_center_load && rng.random_bool(0.5) {
                next.center_alt = *pools.center_aliphatic.choose(rng).unwrap();
            } else {
                next.center = *center_choices.choose(rng).unwrap();
            }
        } else if mv < 0.55 {
            match rng.random_range(0..3) {
                0 => next.base_left = *pools.uncharged_ext.choose(rng).unwrap(),
                1 => next.base_right = *pools.uncharged_ext.choose(rng).unwrap(),
                _ => next.base_back = *pools.uncharged_ext.choose(rng).unwrap(),
            }
        } else if mv < 0.95 || layout.spacer_indices.is_empty() {
            let t = rng.random_range(0..4);
            match rng.random_range(0..3) {
                0 => {
                    next.left_overrides[t] = if rng.random_bool(0.45) {
                        None
                    } else {
                        Some(match flank_mode {
                            TriadFlankMode::ParallelBias => *pools.pos_choices.choose(rng).unwrap(),
                            TriadFlankMode::MixedFlank => choose_balanced_charged(
                                &pools.pos_choices,
                                &pools.neg_choices,
                                rng,
                            ),
                        })
                    };
                }
                1 => {
                    next.right_overrides[t] = if rng.random_bool(0.45) {
                        None
                    } else {
                        Some(match flank_mode {
                            TriadFlankMode::ParallelBias => *pools.neg_choices.choose(rng).unwrap(),
                            TriadFlankMode::MixedFlank => choose_balanced_charged(
                                &pools.pos_choices,
                                &pools.neg_choices,
                                rng,
                            ),
                        })
                    };
                }
                _ => {
                    next.back_overrides[t] = if rng.random_bool(0.6) {
                        None
                    } else {
                        Some(choose_balanced_charged(
                            &pools.pos_choices,
                            &pools.neg_choices,
                            rng,
                        ))
                    };
                }
            }
        } else {
            next.spacer = *pools.ext_spacer_choices.choose(rng).unwrap();
        }

        let Some(next_hit) = eval_chrom(&next) else {
            continue;
        };
        let delta = next_hit.obj_score - cur.obj_score;
        if delta <= 0.0 || rng.random::<f64>() < (-delta / temp).exp() {
            chrom = next;
            archive.push(TriadStage1Hit {
                indices: next_hit.indices.clone(),
                motif: next_hit.motif.clone(),
                center_load: next_hit.center_load,
                small_outer_score: next_hit.small_outer_score,
                surr_tgt: next_hit.surr_tgt,
                surr_gap: next_hit.surr_gap,
                obj_score: next_hit.obj_score,
            });
            cur = next_hit;
        }
    }

    archive
}

struct TriadSeed {
    center_class: TriadCenterClass,
    flank_mode: TriadFlankMode,
    center_load: usize,
    trp_count: usize,
    /// Sequence-derived side-chain heavy atoms per chain; the ranking size normaliser.
    sc_heavy_atoms: f64,
    triad_motif: String,
    small_outer_score: f64,
    seq: Sequence,
    seq_with_caps: String,
    left_flank_codes: String,
    right_flank_codes: String,
    net_q: i32,
    aligned_phi_deg: f64,
    surr_tgt: f64,
    surr_gap: f64,
    e_r: f64,
    e_l: f64,
    hand_gap: f64,
}

fn coarse_grid_for_triad_state(
    state: &OligomerState,
    phi_center: f64,
    params: &HelixParams,
    max_phi_dev_deg: f64,
    lock_phi: bool,
) -> (Vec<(f64, f64, f64)>, f64) {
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
            vec![phi_center - step, phi_center, phi_center + step]
        } else {
            vec![phi_center]
        }
    } else if state.num_chains() == 2 {
        vec![phi_center - 45.0, phi_center, phi_center + 45.0]
    } else if state.num_chains() <= 4 {
        vec![phi_center - step, phi_center, phi_center + step]
    } else {
        vec![phi_center]
    };

    let mut grid = Vec::with_capacity(radii.len() * pitches.len() * phis.len());
    for &r in &radii {
        for &p in &pitches {
            for &ph in &phis {
                grid.push((r, p, ph));
            }
        }
    }
    (grid, r_min_safe)
}

fn summarize_triad_coarse_state_scores(
    config: &TriadWorkflowConfig,
    best_coarse: &HashMap<(usize, usize), (f64, f64, f64, f64)>,
    cand_idx: usize,
    seed_e_r: f64,
) -> (f64, f64) {
    let mut tgt_best = f64::INFINITY;
    let mut comp_best = f64::INFINITY;
    for (si, st) in config.states.iter().enumerate() {
        let de = best_coarse.get(&(cand_idx, si)).map_or(f64::INFINITY, |v| {
            v.3 / (st.num_chains() as f64) - seed_e_r
        });
        if config.is_target_state(st) {
            if de < tgt_best {
                tgt_best = de;
            }
        } else if de < comp_best {
            comp_best = de;
        }
    }
    let gap = if tgt_best.is_finite() && comp_best.is_finite() {
        comp_best - tgt_best
    } else {
        0.0
    };
    (tgt_best, gap)
}

fn select_diverse_triad_tiered<T, FS, FM, FF, FT>(
    ranked: Vec<T>,
    target_n: usize,
    max_seq_identity: f64,
    min_per_stratum: usize,
    seq_fn: FS,
    motif_key_fn: FM,
    flank_motif_key_fn: FF,
    stratum_fn: FT,
) -> Vec<T>
where
    FS: Fn(&T) -> &str,
    FM: Fn(&T) -> String,
    FF: Fn(&T) -> String,
    FT: Fn(&T) -> String,
{
    if target_n == 0 || ranked.is_empty() {
        return Vec::new();
    }
    let n = ranked.len();
    let seqs: Vec<String> = ranked.iter().map(|item| seq_fn(item).to_string()).collect();
    let motifs: Vec<String> = ranked.iter().map(&motif_key_fn).collect();
    let flank_motifs: Vec<String> = ranked.iter().map(&flank_motif_key_fn).collect();
    let strata: Vec<String> = ranked.iter().map(&stratum_fn).collect();

    // Tier 1: distinct center_class:motif via stratified diversity
    let tier1_cfg = DiversityConfig {
        max_seq_identity,
        require_distinct_interface: true,
        min_per_stratum,
    };
    let tier1_items: Vec<(usize, String)> = (0..n).map(|i| (i, seqs[i].clone())).collect();
    let tier1_idx: Vec<usize> = select_diverse_top_n(
        tier1_items,
        target_n,
        &tier1_cfg,
        |item| item.1.as_str(),
        |item| motifs[item.0].clone(),
        |item| strata[item.0].clone(),
    )
    .into_iter()
    .map(|(i, _)| i)
    .collect();

    let mut used = vec![false; n];
    let mut selected_indices = Vec::with_capacity(target_n.min(n));
    let mut accepted_seqs = Vec::with_capacity(target_n.min(n));
    let mut seen_flank_motifs: HashSet<String> = HashSet::new();

    for idx in tier1_idx {
        used[idx] = true;
        selected_indices.push(idx);
        accepted_seqs.push(seqs[idx].clone());
        seen_flank_motifs.insert(flank_motifs[idx].clone());
    }

    let mut fill_tier = |keys: Option<&[String]>, seen: &mut HashSet<String>| {
        if selected_indices.len() >= target_n {
            return;
        }
        let mut stratum_order: Vec<String> = Vec::new();
        let mut by_stratum: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, st) in strata.iter().enumerate() {
            if !by_stratum.contains_key(st) {
                stratum_order.push(st.clone());
            }
            by_stratum.entry(st.clone()).or_default().push(idx);
        }
        let mut cursors: HashMap<String, usize> = HashMap::new();
        let mut accepted_per_stratum: HashMap<String, usize> = HashMap::new();
        for &idx in &selected_indices {
            *accepted_per_stratum.entry(strata[idx].clone()).or_insert(0) += 1;
        }

        let try_accept = |idx: usize,
                          accepted_seqs: &mut Vec<String>,
                          seen: &mut HashSet<String>,
                          selected_indices: &mut Vec<usize>,
                          used: &mut [bool]|
         -> bool {
            if used[idx] {
                return false;
            }
            if let Some(k) = keys
                && seen.contains(&k[idx])
            {
                return false;
            }
            if !accepted_seqs
                .iter()
                .all(|s| sequence_identity(&seqs[idx], s) <= max_seq_identity + 1e-12)
            {
                return false;
            }
            used[idx] = true;
            selected_indices.push(idx);
            accepted_seqs.push(seqs[idx].clone());
            if let Some(k) = keys {
                seen.insert(k[idx].clone());
            }
            true
        };

        for round in 0..min_per_stratum {
            let mut progressed = false;
            for st in &stratum_order {
                if selected_indices.len() >= target_n {
                    break;
                }
                if accepted_per_stratum.get(st).copied().unwrap_or(0) > round {
                    continue;
                }
                let list = &by_stratum[st];
                let cur = cursors.entry(st.clone()).or_insert(0);
                while *cur < list.len() {
                    let idx = list[*cur];
                    *cur += 1;
                    if try_accept(
                        idx,
                        &mut accepted_seqs,
                        seen,
                        &mut selected_indices,
                        &mut used,
                    ) {
                        *accepted_per_stratum.entry(st.clone()).or_insert(0) += 1;
                        progressed = true;
                        break;
                    }
                }
            }
            if !progressed || selected_indices.len() >= target_n {
                break;
            }
        }

        for idx in 0..n {
            if selected_indices.len() >= target_n {
                break;
            }
            let _ = try_accept(
                idx,
                &mut accepted_seqs,
                seen,
                &mut selected_indices,
                &mut used,
            );
        }
    };

    // Tier 2: distinct (center_class, flank_mode, motif)
    fill_tier(Some(&flank_motifs), &mut seen_flank_motifs);
    // Tier 3: relax distinct interface, keeping sequence identity threshold
    let mut empty_seen = HashSet::new();
    fill_tier(None, &mut empty_seen);

    let mut opt_items: Vec<Option<T>> = ranked.into_iter().map(Some).collect();
    selected_indices
        .into_iter()
        .filter_map(|idx| opt_items[idx].take())
        .collect()
}

fn run_triad_workflow_inner<F: ForceField + ?Sized>(
    config: &TriadWorkflowConfig,
    surrogate: &PairSurrogateModel,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<TriadWorkflowReport, OligomerError> {
    let layout = TriadLayout::build(config.schedule)?;
    // A Stage-1 job is (center class, flank mode, center load). `Trp` and `PeriphTrp` fan out
    // over `trp_unit_loads`; the remaining classes stay at a single fixed repeat pattern.
    let mut class_jobs = Vec::new();
    for &cc in &config.center_classes {
        let loads: Vec<usize> = if cc.uses_trp_loads() {
            config.trp_unit_loads.clone()
        } else {
            vec![4]
        };
        for &fm in &config.flank_modes {
            for &load in &loads {
                class_jobs.push((cc, fm, load));
            }
        }
    }

    struct RawTriadHit {
        center_class: TriadCenterClass,
        flank_mode: TriadFlankMode,
        center_load: usize,
        motif: String,
        small_outer_score: f64,
        indices: Vec<usize>,
        seq_core: String,
        surr_tgt: f64,
        surr_gap: f64,
        obj_score: f64,
    }

    let mut raw_hits = Vec::new();
    for (c_idx, &(cc, fm, load)) in class_jobs.iter().enumerate() {
        let class_samples: Vec<TriadStage1Hit> = (0..config.sa_restarts_per_class)
            .into_par_iter()
            .flat_map(|r_idx| {
                let seed = config.seed
                    ^ ((c_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ ((r_idx as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                generate_stage1_triad_class(&layout, cc, fm, load, surrogate, config, &mut rng)
            })
            .collect();

        for h in class_samples {
            let seq_core =
                indices_to_sequence(&h.indices, config.n_cap, config.c_cap).to_daspr_string();
            raw_hits.push(RawTriadHit {
                center_class: cc,
                flank_mode: fm,
                center_load: h.center_load,
                motif: h.motif,
                small_outer_score: h.small_outer_score,
                indices: h.indices,
                seq_core,
                surr_tgt: h.surr_tgt,
                surr_gap: h.surr_gap,
                obj_score: h.obj_score,
            });
        }
    }

    raw_hits.sort_by(|a, b| {
        a.obj_score
            .total_cmp(&b.obj_score)
            .then_with(|| a.seq_core.cmp(&b.seq_core))
    });
    let mut seen_idx = HashSet::new();
    let deduped: Vec<RawTriadHit> = raw_hits
        .into_iter()
        .filter(|h| seen_idx.insert(h.indices.clone()))
        .collect();

    let stage2_target = (config.coarse_pool_size * 2).max(16);
    let mut stage2_pool = select_diverse_triad_tiered(
        deduped,
        stage2_target,
        (config.max_seq_identity + 0.05).min(0.92),
        (stage2_target / class_jobs.len().max(1)).max(1),
        |h| h.seq_core.as_str(),
        |h| triad_class_key(h.center_class, h.center_load, &h.motif),
        |h| {
            format!(
                "{}:{}",
                triad_class_key(h.center_class, h.center_load, &h.motif),
                h.flank_mode.label()
            )
        },
        |h| {
            format!(
                "{}:{}",
                triad_subclass_key(h.center_class, h.center_load),
                h.flank_mode.label()
            )
        },
    );
    if stage2_pool.is_empty() {
        return Err(OligomerError::Evaluation(
            "Stage 1 produced zero valid repetitive triad candidates".to_string(),
        ));
    }

    // Stage 2: Parallel 3D right/left monomer gating
    let decoy_params = config.target_params.mirror_enantiomer();
    let aligned_phi = layout.aligned_phi_c_alpha_deg(&config.target_params);
    let mut seeds: Vec<TriadSeed> = stage2_pool
        .drain(..)
        .collect::<Vec<_>>()
        .into_par_iter()
        .filter_map(|h| {
            let seq = indices_to_sequence(&h.indices, config.n_cap, config.c_cap);
            let (e_r, e_l) = score_monomer_right_left_3d(
                &seq,
                &config.target_params,
                &decoy_params,
                ff,
                energy_opts,
                daspr_cfg,
            )
            .ok()?;
            Some(TriadSeed {
                left_flank_codes: format_sector_codes(&layout.left_flank_indices, &h.indices),
                right_flank_codes: format_sector_codes(&layout.right_flank_indices, &h.indices),
                net_q: net_charge_of(&h.indices),
                aligned_phi_deg: aligned_phi,
                center_class: h.center_class,
                flank_mode: h.flank_mode,
                center_load: h.center_load,
                trp_count: count_trp(&h.seq_core),
                sc_heavy_atoms: sequence_sc_heavy_atoms(&h.indices),
                triad_motif: h.motif,
                small_outer_score: h.small_outer_score,
                seq_with_caps: format_capped_sequence(&seq),
                seq,
                surr_tgt: h.surr_tgt,
                surr_gap: h.surr_gap,
                e_r,
                e_l,
                hand_gap: e_l - e_r,
            })
        })
        .collect();

    if seeds.is_empty() {
        return Err(OligomerError::Evaluation(
            "failed to evaluate any repetitive triad monomers in 3D".to_string(),
        ));
    }

    seeds.sort_by(|a, b| {
        let ga = a.hand_gap >= config.min_monomer_hand_gap;
        let gb = b.hand_gap >= config.min_monomer_hand_gap;
        gb.cmp(&ga)
            .then_with(|| {
                let sa = a.e_r
                    - config.monomer_specificity_weight * a.hand_gap
                    - a.small_outer_score;
                let sb = b.e_r
                    - config.monomer_specificity_weight * b.hand_gap
                    - b.small_outer_score;
                sa.total_cmp(&sb)
            })
            .then_with(|| a.seq_with_caps.cmp(&b.seq_with_caps))
    });

    seeds = select_diverse_triad_tiered(
        seeds,
        config.coarse_pool_size,
        config.max_seq_identity,
        (config.coarse_pool_size / class_jobs.len().max(1)).max(1),
        |s| s.seq_with_caps.as_str(),
        |s| triad_class_key(s.center_class, s.center_load, &s.triad_motif),
        |s| {
            format!(
                "{}:{}",
                triad_class_key(s.center_class, s.center_load, &s.triad_motif),
                s.flank_mode.label()
            )
        },
        |s| {
            format!(
                "{}:{}",
                triad_subclass_key(s.center_class, s.center_load),
                s.flank_mode.label()
            )
        },
    );

    if let Some(shard) = config.shard {
        seeds = seeds
            .into_iter()
            .enumerate()
            .filter(|(idx, _)| shard.contains(*idx + 1))
            .map(|(_, s)| s)
            .collect();
        if seeds.is_empty() {
            return Ok(TriadWorkflowReport {
                schedule: config.schedule,
                monomers: Vec::new(),
                de_evaluations: Vec::new(),
            });
        }
    }

    // Stage 3A: Flat-parallel coarse (radius, pitch, phi) multi-state grid
    let mut coarse_jobs = Vec::new();
    for (ci, seed) in seeds.iter().enumerate() {
        for (si, state) in config.states.iter().enumerate() {
            let apply_phi_lock = config.is_target_state(state) || config.lock_competitor_phi;
            let (grid, _) = coarse_grid_for_triad_state(
                state,
                seed.aligned_phi_deg,
                &config.target_params,
                config.max_phi_dev_deg,
                apply_phi_lock,
            );
            for (r, p, ph) in grid {
                coarse_jobs.push((ci, si, seed, state, r, p, ph));
            }
        }
    }

    type CoarsePoint = ((usize, usize), Option<(f64, f64, f64, f64)>);
    let coarse_raw: Vec<CoarsePoint> = coarse_jobs
        .into_par_iter()
        .map(|(ci, si, seed, state, r, p, ph)| {
            let eval = || -> Option<(f64, f64, f64, f64)> {
                let spec = BundleSpec {
                    symmetry: state.symmetry,
                    keep_gly: true,
                    pack: true,
                    helices: vec![HelixPlacementParams {
                        sequence: seed.seq_with_caps.clone(),
                        bundle_radius: r,
                        pitch: Some(p),
                        phi_c_alpha_deg: ph,
                        azimuth_deg: None,
                        z_offset: 0.0,
                        orientation: Orientation::Parallel,
                        twist_mode: TwistMode::UncoupledLabFrame,
                        minor_params: config.target_params.clone(),
                        chain_id: None,
                    }],
                };
                let bundle = build_bundle(&spec).ok()?;
                if bundle.min_interchain_ca_distance().is_some_and(|d| d < 3.5) {
                    return None;
                }
                let seqs = bundle_target_sequences(&spec).ok()?;
                let st = pack_bundle_to_structure(&bundle, &seqs, daspr_cfg).ok()?;
                let rep = evaluate_bundle(&st, ff, energy_opts);
                Some((r, p, ph, rep.internal.total))
            };
            ((ci, si), eval())
        })
        .collect();

    let mut best_coarse: HashMap<(usize, usize), (f64, f64, f64, f64)> = HashMap::new();
    for (key, res) in coarse_raw {
        if let Some((r, p, ph, e)) = res {
            best_coarse
                .entry(key)
                .and_modify(|cur| {
                    if e < cur.3 {
                        *cur = (r, p, ph, e);
                    }
                })
                .or_insert((r, p, ph, e));
        }
    }

    let mut coarse_target_assoc = vec![f64::INFINITY; seeds.len()];
    let mut coarse_sel_gap = vec![0.0_f64; seeds.len()];
    for (ci, seed) in seeds.iter().enumerate() {
        let (tgt, gap) =
            summarize_triad_coarse_state_scores(config, &best_coarse, ci, seed.e_r);
        coarse_target_assoc[ci] = tgt;
        coarse_sel_gap[ci] = gap;
    }

    // Coarse promotion respects `config.score_mode`: extensive mode ranks by raw
    // `coarse_target_assoc - coarse_selectivity_weight * coarse_sel_gap` without dividing
    // by side-chain atom count, while `PerAtom` preserves the size-normalised criterion.
    let coarse_score = |i: usize| -> f64 {
        let raw = match config.score_mode {
            StabilityScoreMode::Extensive => {
                coarse_target_assoc[i] - config.coarse_selectivity_weight * coarse_sel_gap[i]
            }
            StabilityScoreMode::PerAtom => {
                let n = seeds[i].sc_heavy_atoms;
                if !n.is_finite() || n <= 0.0 {
                    return f64::INFINITY;
                }
                (coarse_target_assoc[i] - config.selectivity_weight * coarse_sel_gap[i]) / n
            }
        };
        if raw.is_finite() { raw } else { f64::INFINITY }
    };
    let mut ranked: Vec<usize> = (0..seeds.len()).collect();
    ranked.sort_by(|&a, &b| {
        coarse_score(a)
            .total_cmp(&coarse_score(b))
            .then_with(|| a.cmp(&b))
    });

    let promo_div = DiversityConfig {
        max_seq_identity: config.max_seq_identity,
        require_distinct_interface: true,
        min_per_stratum: (config.top_de / class_jobs.len().max(1)).max(1),
    };
    let promo_items: Vec<(usize, String, String, String)> = ranked
        .iter()
        .map(|&ci| {
            let s = &seeds[ci];
            (
                ci,
                s.seq_with_caps.clone(),
                triad_class_key(s.center_class, s.center_load, &s.triad_motif),
                format!(
                    "{}:{}",
                    triad_subclass_key(s.center_class, s.center_load),
                    s.flank_mode.label()
                ),
            )
        })
        .collect();
    let mut promoted: Vec<usize> = select_diverse_top_n(
        promo_items,
        config.top_de,
        &promo_div,
        |item| item.1.as_str(),
        |item| item.2.clone(),
        |item| item.3.clone(),
    )
    .into_iter()
    .map(|(ci, _, _, _)| ci)
    .collect();
    if promoted.len() < config.top_de {
        for &ci in &ranked {
            if promoted.len() >= config.top_de {
                break;
            }
            if !promoted.contains(&ci) {
                promoted.push(ci);
            }
        }
    }
    let promoted_set: HashSet<usize> = promoted.iter().copied().collect();

    // Stage 3B: Resumable full DE refinement across [C2, D1, C3, D2, C4, C5, C6, D3]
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
    let ckpt_prefix = format!("stage3b_triad_{sched_tag}");
    let ckpt_file = format!("{ckpt_prefix}_{shard_tag}.jsonl");

    let mut cached_de: HashMap<(String, String), (usize, TriadOligomerEval)> = HashMap::new();
    if config.resume
        && let Some(st) = &store
    {
        let seq_to_ci: HashMap<&str, usize> = promoted
            .iter()
            .map(|&ci| (seeds[ci].seq_with_caps.as_str(), ci))
            .collect();
        let records: Vec<TriadDeCheckpointRecord> = if config.shard.is_some() {
            st.read_jsonl(&ckpt_file)
                .map_err(|e| OligomerError::Evaluation(e.to_string()))?
        } else {
            st.read_jsonl_prefix(&ckpt_prefix)
                .map_err(|e| OligomerError::Evaluation(e.to_string()))?
        };
        for mut rec in records {
            if let Some(&ci) = seq_to_ci.get(rec.sequence_with_caps.as_str()) {
                rec.eval.candidate_id = ci + 1;
                rec.eval.is_target_state = config.states.iter().find(|s| s.label == rec.eval.state_label).is_some_and(|s| config.is_target_state(s));
                if rec.eval.e_3d_hand_gap == 0.0 {
                    rec.eval.e_3d_hand_gap = seeds[ci].hand_gap;
                }
                rec.eval.best_pdb = rec.best_pdb;
                cached_de.insert((rec.sequence_with_caps, rec.state_label), (ci, rec.eval));
            }
        }
    }

    let mut de_jobs = Vec::with_capacity(promoted.len() * config.states.len());
    for &ci in &promoted {
        let seed = &seeds[ci];
        for (si, state) in config.states.iter().enumerate() {
            if !cached_de.contains_key(&(seed.seq_with_caps.clone(), state.label.clone())) {
                de_jobs.push((ci, si, seed, state));
            }
        }
    }

    let new_de: Vec<Option<(usize, TriadOligomerEval)>> = de_jobs
        .into_par_iter()
        .map(|(ci, si, seed, state)| {
            let cand_id = ci + 1;
            let (coarse_r, coarse_p, coarse_phi, _) =
                best_coarse.get(&(ci, si)).copied().unwrap_or_else(|| {
                    (
                        estimated_major_radius_for_sym(state.symmetry, &config.target_params),
                        -140.0,
                        seed.aligned_phi_deg,
                        f64::INFINITY,
                    )
                });
            let r_min_safe = r_min_safe_for_sym(state.symmetry, &config.target_params);
            let coarse_r_safe = coarse_r.max(r_min_safe + 0.3);
            let r_half = (coarse_r_safe - r_min_safe).clamp(0.4, 2.0);
            let pitch_half = if coarse_p.abs() > 450.0 { 450.0 } else { 150.0 };
            let apply_phi_lock = config.is_target_state(state) || config.lock_competitor_phi;
            let (phi_center, phi_half) = if apply_phi_lock {
                (seed.aligned_phi_deg, config.max_phi_dev_deg)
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
                    sequence: seed.seq_with_caps.clone(),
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
                        "warning: skipping triad cand #{cand_id:02} state {} DE ({err})",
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
            let orient = measure_triad_orientation(&st, &layout);
            let h0 = &opt_res.best_spec.helices[0];
            let abs_phi_dev_deg = wrap_angle_180_deg(h0.phi_c_alpha_deg - seed.aligned_phi_deg).abs();
            let buried_hydro_to_total_ratio = if sasa.buried_total_per_chain > 1e-9 {
                (sasa.buried_sc_hydro_per_chain / sasa.buried_total_per_chain).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let e_int = opt_res.best_energy.internal.total;
            let e_per_chain = e_int / (m_chains as f64);
            let de_assoc_per_chain = e_per_chain - seed.e_r;
            let e_inter_per_chain = opt_res.best_energy.interaction.total / (m_chains as f64);
            // Size normaliser: a packed Trp interface must win on complementarity, not atom count.
            let n_sc = sasa.sc_heavy_atoms_per_chain;
            let inv_sc = if n_sc > 0.0 { 1.0 / n_sc } else { 0.0 };

            let ev = TriadOligomerEval {
                candidate_id: cand_id,
                sequence_with_caps: seed.seq_with_caps.clone(),
                schedule: config.schedule,
                center_class: seed.center_class,
                flank_mode: seed.flank_mode,
                trp_load: seed.center_load,
                trp_count: seed.trp_count,
                triad_motif: seed.triad_motif.clone(),
                state_label: state.label.clone(),
                num_chains: m_chains,
                is_parallel: state.is_parallel(),
                is_target_state: config.is_target_state(state),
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
                e_3d_hand_gap: seed.hand_gap,
                abs_phi_dev_deg,
                buried_hydro_to_total_ratio,
                center_inward_proj_a: orient.center_inward_proj_a,
                back_inward_proj_a: orient.back_inward_proj_a,
                best_pdb: opt_res.best_pdb,
            };
            if let Some(ckpt) = &store {
                let rec = TriadDeCheckpointRecord {
                    sequence_with_caps: ev.sequence_with_caps.clone(),
                    state_label: ev.state_label.clone(),
                    eval: ev.clone(),
                    best_pdb: ev.best_pdb.clone(),
                };
                let _ = ckpt.append_jsonl(&ckpt_file, &rec);
            }
            Some((ci, ev))
        })
        .collect();

    let mut de_evals_out = Vec::with_capacity(promoted.len() * config.states.len());
    let mut de_by_cand: HashMap<usize, Vec<TriadOligomerEval>> = HashMap::new();
    for (_, (ci, ev)) in cached_de {
        de_evals_out.push(ev.clone());
        de_by_cand.entry(ci).or_default().push(ev);
    }
    for (ci, ev) in new_de.into_iter().flatten() {
        de_evals_out.push(ev.clone());
        de_by_cand.entry(ci).or_default().push(ev);
    }

    let mut monomers_out = Vec::with_capacity(seeds.len());
    for (ci, seed) in seeds.iter().enumerate() {
        let (best_tgt_st, tgt_de, best_comp_st, comp_de, sel_gap, runner_st, runner_de, state_gap) =
            if let Some(evals) = de_by_cand.get(&ci) {
                let tgt = evals
                    .iter()
                    .filter(|e| e.is_target_state)
                    .min_by(|a, b| a.de_assoc_per_chain.total_cmp(&b.de_assoc_per_chain));
                let comp = evals
                    .iter()
                    .filter(|e| !e.is_target_state)
                    .min_by(|a, b| a.de_assoc_per_chain.total_cmp(&b.de_assoc_per_chain));
                let t_label = tgt.map_or_else(|| "none".to_string(), |e| e.state_label.clone());
                let runner = evals
                    .iter()
                    .filter(|e| e.state_label != t_label)
                    .min_by(|a, b| a.de_assoc_per_chain.total_cmp(&b.de_assoc_per_chain));
                let t_de = tgt.map_or(f64::NAN, |e| e.de_assoc_per_chain);
                let c_de = comp.map_or(f64::NAN, |e| e.de_assoc_per_chain);
                let r_de = runner.map_or(f64::NAN, |e| e.de_assoc_per_chain);
                let gap = if t_de.is_finite() && c_de.is_finite() {
                    c_de - t_de
                } else {
                    0.0
                };
                let s_gap = if t_de.is_finite() && r_de.is_finite() {
                    r_de - t_de
                } else {
                    0.0
                };
                (
                    t_label,
                    t_de,
                    comp.map_or_else(|| "none".to_string(), |e| e.state_label.clone()),
                    c_de,
                    gap,
                    runner.map_or_else(|| "none".to_string(), |e| e.state_label.clone()),
                    r_de,
                    s_gap,
                )
            } else {
                (
                    "coarse_only".to_string(),
                    coarse_target_assoc[ci],
                    "coarse_only".to_string(),
                    f64::NAN,
                    coarse_sel_gap[ci],
                    "coarse_only".to_string(),
                    f64::NAN,
                    f64::NAN,
                )
            };

        monomers_out.push(TriadMonomerCandidate {
            candidate_id: ci + 1,
            sequence_with_caps: seed.seq_with_caps.clone(),
            sequence_core: seed.seq.to_daspr_string(),
            schedule: config.schedule,
            center_class: seed.center_class,
            flank_mode: seed.flank_mode,
            trp_load: seed.center_load,
            trp_count: seed.trp_count,
            triad_motif: seed.triad_motif.clone(),
            left_flank_codes: seed.left_flank_codes.clone(),
            right_flank_codes: seed.right_flank_codes.clone(),
            net_charge: seed.net_q,
            aligned_phi_deg: seed.aligned_phi_deg,
            surr_target_de: seed.surr_tgt,
            surr_hand_gap: seed.surr_gap,
            e_3d_right: seed.e_r,
            e_3d_left_decoy: seed.e_l,
            e_3d_hand_gap: seed.hand_gap,
            passed_hand_gate: seed.hand_gap >= config.min_monomer_hand_gap,
            promoted_to_de: promoted_set.contains(&ci),
            coarse_target_de_assoc: coarse_target_assoc[ci],
            coarse_selectivity_gap: coarse_sel_gap[ci],
            best_target_state: best_tgt_st,
            target_assoc_per_chain: tgt_de,
            best_competitor_state: best_comp_st,
            competitor_assoc_per_chain: comp_de,
            selectivity_gap: sel_gap,
            runner_up_state: runner_st,
            runner_up_assoc_per_chain: runner_de,
            state_selectivity_gap: state_gap,
        });
    }

    Ok(TriadWorkflowReport {
        schedule: config.schedule,
        monomers: monomers_out,
        de_evaluations: de_evals_out,
    })
}

/// Runs the repetitive 3-residue hydrophobic triad trimer/tetramer (`C3`, `C4`, `D2`) workflow.
pub fn design_repeat_triad_oligomers<F: ForceField + ?Sized>(
    config: &TriadWorkflowConfig,
    surrogate: Option<&PairSurrogateModel>,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<TriadWorkflowReport, OligomerError> {
    validate_config(config)?;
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
        pool.install(|| run_triad_workflow_inner(config, model, ff, energy_opts, daspr_cfg))
    } else {
        run_triad_workflow_inner(config, model, ff, energy_opts, daspr_cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triad_layout_6x4_and_6766_positions_and_symmetric_stagger() {
        let l6x4 = TriadLayout::build(RepeatSchedule::Repeat6x4).unwrap();
        assert_eq!(l6x4.length, 24);
        assert_eq!(l6x4.outer_left_indices, vec![1, 7, 13, 19]);
        assert_eq!(l6x4.center_indices, vec![2, 8, 14, 20]);
        assert_eq!(l6x4.outer_right_indices, vec![3, 9, 15, 21]);
        assert!(l6x4.spacer_indices.is_empty());

        let l6766 = TriadLayout::build(RepeatSchedule::Repeat6766).unwrap();
        assert_eq!(l6766.length, 25);
        assert_eq!(l6766.outer_left_indices, vec![1, 7, 14, 20]);
        assert_eq!(l6766.center_indices, vec![2, 8, 15, 21]);
        assert_eq!(l6766.outer_right_indices, vec![3, 9, 16, 22]);
        assert_eq!(l6766.spacer_indices, vec![12]);
        // N and C termini remain strictly exterior
        assert!(l6766.left_flank_indices.contains(&0));
        assert!(l6766.back_ext_indices.contains(&24));

        let params = HelixParams::beta_6_3();
        let mean = circular_mean_azimuth_rad(&l6766.center_indices, &params);
        let dtheta =
            params.handedness.sign() * 2.0 * std::f64::consts::PI / params.residues_per_turn;
        let max_dev_deg = l6766
            .center_indices
            .iter()
            .map(|&idx| {
                let ang = (idx as f64) * dtheta + params.phase_offset_rad;
                let diff = (ang - mean).sin().atan2((ang - mean).cos()).abs();
                diff.to_degrees()
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_dev_deg <= 24.0,
            "6,7,6,6 stagger should stay symmetrically centered within 24 deg, got {max_dev_deg:.2}"
        );
    }

    #[test]
    fn stage1_triad_locks_hydrophobic_triad_prefers_small_outer_and_allows_unit_charges() {
        let model = crate::design::tests::synthetic_surrogate();
        for schedule in [RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766] {
            let layout = TriadLayout::build(schedule).unwrap();
            let cfg = TriadWorkflowConfig {
                schedule,
                sa_steps: 300,
                ..TriadWorkflowConfig::default()
            };
            for cc in [TriadCenterClass::Aliphatic, TriadCenterClass::Aromatic] {
                for fm in [TriadFlankMode::ParallelBias, TriadFlankMode::MixedFlank] {
                    let mut rng = ChaCha8Rng::seed_from_u64(42);
                    let hits = generate_stage1_triad_class(&layout, cc, fm, 4, &model, &cfg, &mut rng);
                    assert!(!hits.is_empty(), "expected hits for {schedule:?}/{cc:?}/{fm:?}");
                    let last = hits.last().unwrap();
                    let net_q = net_charge_of(&last.indices);
                    assert!((-2..=4).contains(&net_q), "bad net_q={net_q}");

                    let ol0 = CHEM_GROUP_ORDER[last.indices[layout.outer_left_indices[0]]];
                    let c0 = CHEM_GROUP_ORDER[last.indices[layout.center_indices[0]]];
                    let or0 = CHEM_GROUP_ORDER[last.indices[layout.outer_right_indices[0]]];
                    assert!(SMALL_OUTER.contains(&ol0), "outer_left={ol0:?}");
                    assert!(SMALL_OUTER.contains(&or0), "outer_right={or0:?}");
                    assert!(
                        cc.allowed_center_residues().contains(&c0),
                        "center={c0:?} mismatches {cc:?}"
                    );
                    for t in 1..4 {
                        assert_eq!(
                            CHEM_GROUP_ORDER[last.indices[layout.outer_left_indices[t]]], ol0
                        );
                        assert_eq!(CHEM_GROUP_ORDER[last.indices[layout.center_indices[t]]], c0);
                        assert_eq!(
                            CHEM_GROUP_ORDER[last.indices[layout.outer_right_indices[t]]], or0
                        );
                    }

                    // Verify uncharged exterior positions in each slot share one common base residue
                    for ext_group in [
                        &layout.left_flank_indices,
                        &layout.right_flank_indices,
                        &layout.back_ext_indices,
                    ] {
                        let uncharged: HashSet<CanonicalResidue> = ext_group
                            .iter()
                            .map(|&i| CHEM_GROUP_ORDER[last.indices[i]])
                            .filter(|&aa| residue_formal_charge(aa) == 0)
                            .collect();
                        assert!(
                            uncharged.len() <= 1,
                            "uncharged exterior base should repeat across units, got {uncharged:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn triad_target_and_selectivity_classifies_c3_c4_d2_against_dimers_and_higher() {
        let states = default_triad_states();
        let targets: Vec<&str> = states
            .iter()
            .filter(|s| is_trimer_tetramer_target(s))
            .map(|s| s.label.as_str())
            .collect();
        let comps: Vec<&str> = states
            .iter()
            .filter(|s| !is_trimer_tetramer_target(s))
            .map(|s| s.label.as_str())
            .collect();
        assert_eq!(targets, vec!["C3", "D2", "C4"]);
        assert_eq!(comps, vec!["C2", "D1", "C5", "C6", "D3"]);

        let mut best_coarse = HashMap::new();
        for (si, st) in states.iter().enumerate() {
            let per_chain = match st.label.as_str() {
                "D2" => -12.0,
                "C4" => -9.0,
                "C2" => -7.0,
                _ => -4.0,
            };
            let total = (per_chain + (-100.0)) * (st.num_chains() as f64);
            best_coarse.insert((0, si), (10.0, -140.0, 0.0, total));
        }
        let cfg = TriadWorkflowConfig::default();
        let (tgt, gap) = summarize_triad_coarse_state_scores(&cfg, &best_coarse, 0, -100.0);
        assert!((tgt - (-12.0)).abs() < 1e-6);
        assert!((gap - 5.0).abs() < 1e-6);
    }

    #[test]
    fn synthesis_friendly_exclusions_forbid_r_h_t_in_6x4_and_6766() {
        let model = crate::design::tests::synthetic_surrogate();
        let forbidden = [
            CanonicalResidue::Arg,
            CanonicalResidue::His,
            CanonicalResidue::Thr,
        ];
        for schedule in [RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766] {
            let layout = TriadLayout::build(schedule).unwrap();
            let cfg = TriadWorkflowConfig {
                schedule,
                excluded_residues: synthesis_friendly_exclusions(),
                sa_steps: 400,
                ..TriadWorkflowConfig::default()
            };
            validate_config(&cfg).unwrap();
            for cc in [TriadCenterClass::Aliphatic, TriadCenterClass::Aromatic] {
                for fm in [TriadFlankMode::ParallelBias, TriadFlankMode::MixedFlank] {
                    let mut rng = ChaCha8Rng::seed_from_u64(42);
                    let hits = generate_stage1_triad_class(&layout, cc, fm, 4, &model, &cfg, &mut rng);
                    assert!(!hits.is_empty());
                    for hit in &hits {
                        for &ix in &hit.indices {
                            let aa = CHEM_GROUP_ORDER[ix];
                            assert!(
                                !forbidden.contains(&aa),
                                "forbidden residue {aa:?} appeared in {schedule:?}/{cc:?}/{fm:?}"
                            );
                            if residue_formal_charge(aa) > 0 {
                                assert_eq!(aa, CanonicalResidue::Lys);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn validate_config_rejects_empty_pools_and_invalid_targets() {
        let no_pos = TriadWorkflowConfig {
            excluded_residues: vec![CanonicalResidue::Lys, CanonicalResidue::Arg],
            ..TriadWorkflowConfig::default()
        };
        assert!(validate_config(&no_pos).is_err());

        let no_neg = TriadWorkflowConfig {
            excluded_residues: vec![CanonicalResidue::Asp, CanonicalResidue::Glu],
            ..TriadWorkflowConfig::default()
        };
        assert!(validate_config(&no_neg).is_err());

        let no_outer = TriadWorkflowConfig {
            excluded_residues: vec![
                CanonicalResidue::Ala,
                CanonicalResidue::Ser,
                CanonicalResidue::Thr,
                CanonicalResidue::Val,
            ],
            ..TriadWorkflowConfig::default()
        };
        assert!(validate_config(&no_outer).is_err());

        let empty_targets = TriadWorkflowConfig {
            target_states: Vec::new(),
            ..TriadWorkflowConfig::default()
        };
        assert!(validate_config(&empty_targets).is_err());

        let missing_target = TriadWorkflowConfig {
            target_states: vec![OligomerState::parse("C7").unwrap()],
            ..TriadWorkflowConfig::default()
        };
        assert!(validate_config(&missing_target).is_err());
    }

    #[test]
    fn dimer_trimer_tetramer_targets_classify_c2_d1_c3_d2_c4_against_higher_oligomers() {
        let cfg = TriadWorkflowConfig {
            target_states: default_dimer_trimer_tetramer_targets(),
            ..TriadWorkflowConfig::default()
        };
        let targets: Vec<&str> = cfg
            .states
            .iter()
            .filter(|s| cfg.is_target_state(s))
            .map(|s| s.label.as_str())
            .collect();
        let comps: Vec<&str> = cfg
            .states
            .iter()
            .filter(|s| !cfg.is_target_state(s))
            .map(|s| s.label.as_str())
            .collect();
        assert_eq!(targets, vec!["C2", "D1", "C3", "D2", "C4"]);
        assert_eq!(comps, vec!["C5", "C6", "D3"]);

        let mut best_coarse = HashMap::new();
        for (si, st) in cfg.states.iter().enumerate() {
            let per_chain = match st.label.as_str() {
                "C2" => -11.0,
                "D2" => -9.5,
                "C5" => -6.0,
                _ => -4.0,
            };
            let total = (per_chain - 100.0) * (st.num_chains() as f64);
            best_coarse.insert((0, si), (10.0, -140.0, 0.0, total));
        }
        let (tgt, gap) = summarize_triad_coarse_state_scores(&cfg, &best_coarse, 0, -100.0);
        assert!((tgt - (-11.0)).abs() < 1e-6);
        assert!((gap - 5.0).abs() < 1e-6);
    }

    #[test]
    fn tiered_diversity_fills_beyond_54_unique_motifs() {
        #[derive(Clone)]
        struct Item {
            seq: String,
            motif: String,
            flank_motif: String,
            stratum: String,
        }
        let mut items = Vec::new();
        let alphabet: Vec<char> = "ACDEFGIKLMNPQSVWY".chars().collect();
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        for idx in 0..120 {
            let motif_id = idx % 54;
            let flank_id = (idx / 54) % 2;
            let mut seq = String::new();
            for pos in 0..24 {
                let c = *alphabet.choose(&mut rng).unwrap();
                seq.push(if pos % 2 == 0 { c } else { c.to_ascii_lowercase() });
            }
            items.push(Item {
                seq,
                motif: format!("m{motif_id}"),
                flank_motif: format!("m{motif_id}:f{flank_id}"),
                stratum: format!("s{}", idx % 4),
            });
        }
        let selected = select_diverse_triad_tiered(
            items,
            80,
            0.85,
            20,
            |i| i.seq.as_str(),
            |i| i.motif.clone(),
            |i| i.flank_motif.clone(),
            |i| i.stratum.clone(),
        );
        assert_eq!(selected.len(), 80);
        let unique_motifs: HashSet<String> = selected.iter().map(|i| i.motif.clone()).collect();
        assert_eq!(unique_motifs.len(), 54);
    }
}

#[cfg(test)]
mod trp_tests {
    use super::*;
    use crate::probe::CHEM_GROUP_ORDER;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn trp_cfg(schedule: RepeatSchedule) -> TriadWorkflowConfig {
        TriadWorkflowConfig {
            schedule,
            sa_steps: 300,
            ..TriadWorkflowConfig::default()
        }
    }

    #[test]
    fn trp_loads_place_exactly_n_tryptophans_at_the_expected_repeat_units() {
        let model = crate::design::tests::synthetic_surrogate();
        for schedule in [RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766] {
            let layout = TriadLayout::build(schedule).unwrap();
            let cfg = trp_cfg(schedule);
            for load in [1usize, 2, 3, 4] {
                let pattern = trp_unit_pattern(load).unwrap();
                for fm in [TriadFlankMode::ParallelBias, TriadFlankMode::MixedFlank] {
                    let mut rng = ChaCha8Rng::seed_from_u64(7);
                    let hits = generate_stage1_triad_class(
                        &layout,
                        TriadCenterClass::Trp,
                        fm,
                        load,
                        &model,
                        &cfg,
                        &mut rng,
                    );
                    assert!(
                        !hits.is_empty(),
                        "expected hits for {schedule:?}/trp/load{load}/{fm:?}"
                    );
                    for h in &hits {
                        assert_eq!(h.center_load, load, "recorded load should match the job");
                        let mut n_trp = 0usize;
                        for (u, &ci) in layout.center_indices.iter().enumerate() {
                            let res = CHEM_GROUP_ORDER[h.indices[ci]];
                            if pattern[u] {
                                assert_eq!(
                                    res,
                                    CanonicalResidue::Trp,
                                    "unit {u} should carry Trp at load {load}"
                                );
                            } else {
                                assert_ne!(
                                    res,
                                    CanonicalResidue::Trp,
                                    "unit {u} should not carry Trp at load {load}"
                                );
                            }
                            if res == CanonicalResidue::Trp {
                                n_trp += 1;
                            }
                        }
                        assert_eq!(n_trp, load, "total Trp count must equal the load");

                        // Repetition: every non-Trp center unit shares one filler residue.
                        let fillers: HashSet<CanonicalResidue> = layout
                            .center_indices
                            .iter()
                            .enumerate()
                            .filter(|(u, _)| !pattern[*u])
                            .map(|(_, &ci)| CHEM_GROUP_ORDER[h.indices[ci]])
                            .collect();
                        assert!(
                            fillers.len() <= 1,
                            "non-Trp center units must stay identical, got {fillers:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn full_load_trp_class_matches_the_fully_repetitive_center_behavior() {
        let model = crate::design::tests::synthetic_surrogate();
        let layout = TriadLayout::build(RepeatSchedule::Repeat6x4).unwrap();
        let cfg = trp_cfg(RepeatSchedule::Repeat6x4);
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let hits = generate_stage1_triad_class(
            &layout,
            TriadCenterClass::Trp,
            TriadFlankMode::ParallelBias,
            4,
            &model,
            &cfg,
            &mut rng,
        );
        assert!(!hits.is_empty());
        for h in &hits {
            // A full load leaves the motif code unqualified, exactly as the legacy classes.
            assert!(
                !h.motif.contains('/'),
                "full-load motif should carry no filler suffix, got {}",
                h.motif
            );
            assert_eq!(count_trp(&h.motif), 1, "motif center should be W");
        }
    }

    #[test]
    fn partial_trp_load_motif_distinguishes_the_filler_center() {
        let model = crate::design::tests::synthetic_surrogate();
        let layout = TriadLayout::build(RepeatSchedule::Repeat6x4).unwrap();
        let cfg = trp_cfg(RepeatSchedule::Repeat6x4);
        let mut rng = ChaCha8Rng::seed_from_u64(13);
        let hits = generate_stage1_triad_class(
            &layout,
            TriadCenterClass::Trp,
            TriadFlankMode::MixedFlank,
            2,
            &model,
            &cfg,
            &mut rng,
        );
        assert!(!hits.is_empty());
        assert!(
            hits.iter().all(|h| h.motif.contains('/')),
            "partial loads must expose the filler center so diversity keys stay distinct"
        );
        assert_ne!(
            triad_subclass_key(TriadCenterClass::Trp, 1),
            triad_subclass_key(TriadCenterClass::Trp, 2),
            "loads must stratify separately"
        );
        assert_eq!(
            triad_subclass_key(TriadCenterClass::Aromatic, 4),
            "aromatic",
            "control classes keep their original labels"
        );
    }

    #[test]
    fn excluding_tryptophan_with_the_trp_class_is_rejected() {
        let cfg = TriadWorkflowConfig {
            center_classes: vec![TriadCenterClass::Trp],
            excluded_residues: vec![CanonicalResidue::Trp],
            ..TriadWorkflowConfig::default()
        };
        let err = validate_config(&cfg).expect_err("excluding W must not silently empty the pool");
        assert!(
            format!("{err}").contains("center class 'trp'"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn out_of_range_trp_load_is_rejected() {
        let cfg = TriadWorkflowConfig {
            trp_unit_loads: vec![0],
            ..TriadWorkflowConfig::default()
        };
        let err = validate_config(&cfg).expect_err("load 0 must be rejected");
        assert!(format!("{err}").contains("1..=4"), "unexpected error: {err}");
    }

    #[test]
    fn stability_score_prefers_the_better_packed_interface_over_the_bigger_one() {
        let w = StabilityWeights::default();
        // A Trp-rich chain with ~40% more side-chain atoms and a proportionally larger raw
        // association energy, but a *worse* buried hydrophobic fraction: it is bigger, not better.
        let bulky = triad_stability_score(-84.0, -70.0, 0.28, 12.0, 140.0, &w);
        // A compact chain: less raw energy, but tighter packing per atom.
        let compact = triad_stability_score(-62.0, -52.0, 0.45, 12.0, 100.0, &w);
        assert!(
            compact < bulky,
            "normalisation should rank the better-packed chain first (compact={compact:.4}, bulky={bulky:.4})"
        );
        // On the raw per-chain numbers the bulky chain would have won outright (-84 vs -62);
        // only the per-atom divisor and the packing fraction reverse the order.
    }

    #[test]
    fn stability_score_is_finite_and_ordered_for_degenerate_inputs() {
        let w = StabilityWeights::default();
        assert_eq!(
            triad_stability_score(-10.0, -5.0, 0.3, 1.0, 0.0, &w),
            f64::INFINITY,
            "a zero-atom chain must sort last rather than produce NaN"
        );
        assert_eq!(
            triad_stability_score(-10.0, -5.0, 0.3, 1.0, f64::NAN, &w),
            f64::INFINITY
        );
        let a = triad_stability_score(-50.0, -40.0, 0.40, 10.0, 100.0, &w);
        let b = triad_stability_score(-50.0, -40.0, 0.20, 10.0, 100.0, &w);
        assert!(a < b, "more buried hydrophobic fraction must score better");
    }

    #[test]
    fn sequence_side_chain_atom_counts_match_hand_counts() {
        let idx_of = |r: CanonicalResidue| CHEM_GROUP_ORDER.iter().position(|&c| c == r).unwrap();
        // Gly 0 + Ala 1 + Trp 10 + Lys 5 = 16
        let seq = vec![
            idx_of(CanonicalResidue::Gly),
            idx_of(CanonicalResidue::Ala),
            idx_of(CanonicalResidue::Trp),
            idx_of(CanonicalResidue::Lys),
        ];
        assert_eq!(sequence_sc_heavy_atoms(&seq), 16.0);
        assert_eq!(CanonicalResidue::Trp.sidechain_heavy_atom_count(), 10);
        assert_eq!(CanonicalResidue::Gly.sidechain_heavy_atom_count(), 0);
        assert_eq!(CanonicalResidue::Ala.sidechain_heavy_atom_count(), 1);
    }

    #[test]
    fn count_trp_handles_caps_and_both_chiralities() {
        assert_eq!(count_trp("Ac-AWaWsK-NH2"), 2);
        assert_eq!(count_trp("AAAA"), 0);
        // The 'c' of the Ac- cap must not be mistaken for a residue.
        assert_eq!(count_trp("Ac-AAAA-NH2"), 0);
    }

    #[test]
    fn extensive_stability_score_rewards_high_hydrophobic_sasa_and_handles_non_finite() {
        let w = StabilityWeights::default();
        // High-SASA VWV vs low-SASA SWS from observed water_dtt_noD D2 hits
        let vwv = triad_extensive_stability_score(-81.5, -64.5, 595.0, 7.3, &w);
        let sws = triad_extensive_stability_score(-100.1, -77.6, 377.0, 12.3, &w);
        assert!(
            vwv < sws,
            "extensive score should reward high buried hydrophobic SASA (vwv={vwv:.2}, sws={sws:.2})"
        );

        // High-SASA trp:w1 VWV/I vs compact AIS
        let trp_w1 = triad_extensive_stability_score(-95.0, -85.6, 603.5, 6.3, &w);
        let ais = triad_extensive_stability_score(-67.8, -81.3, 515.0, 4.7, &w);
        assert!(
            trp_w1 < ais,
            "extensive score should rank trp:w1 VWV/I ahead of compact AIS (trp_w1={trp_w1:.2}, ais={ais:.2})"
        );

        assert_eq!(
            triad_extensive_stability_score(f64::NAN, -50.0, 500.0, 5.0, &w),
            f64::INFINITY
        );
        assert_eq!(
            triad_extensive_stability_score(-50.0, f64::INFINITY, 500.0, 5.0, &w),
            f64::INFINITY
        );

        let via_ext = triad_score_for_mode(
            StabilityScoreMode::Extensive,
            -95.0,
            -85.6,
            603.5,
            0.503,
            6.3,
            106.0,
            &w,
        );
        assert!((via_ext - trp_w1).abs() < 1e-12);
        let via_atom = triad_score_for_mode(
            StabilityScoreMode::PerAtom,
            -95.0,
            -85.6,
            603.5,
            0.503,
            6.3,
            106.0,
            &w,
        );
        let expected_atom = triad_stability_score(-95.0, -85.6, 0.503, 6.3, 106.0, &w);
        assert!((via_atom - expected_atom).abs() < 1e-12);
    }

    #[test]
    fn coarse_grid_samples_three_phi_angles_for_trimer_and_tetramer() {
        let params = HelixParams::beta_6_3();
        for sym in ["C2", "D1", "C3", "D2", "C4"] {
            let st = OligomerState::parse(sym).unwrap();
            let (grid, _) = coarse_grid_for_triad_state(&st, 12.0, &params, 30.0, true);
            assert_eq!(grid.len(), 48, "{sym} should sample 4 radii x 4 pitches x 3 phi");
            for &(_, _, ph) in &grid {
                assert!(
                    (ph - 12.0).abs() <= 30.0,
                    "{sym} coarse phi {ph} exceeded max_phi_dev_deg=30"
                );
            }
        }
        let c6 = OligomerState::parse("C6").unwrap();
        let (grid_c6, _) = coarse_grid_for_triad_state(&c6, 12.0, &params, 30.0, true);
        assert_eq!(grid_c6.len(), 16, "C6 should sample 4 radii x 4 pitches x 1 phi");
    }

    #[test]
    fn periph_trp_places_aliphatic_center_and_exact_trp_load_on_outer_right() {
        let model = crate::design::tests::synthetic_surrogate();
        for schedule in [RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766] {
            let layout = TriadLayout::build(schedule).unwrap();
            let cfg = trp_cfg(schedule);
            for load in [1usize, 2, 4] {
                let pattern = trp_unit_pattern(load).unwrap();
                for fm in [TriadFlankMode::ParallelBias, TriadFlankMode::MixedFlank] {
                    let mut rng = ChaCha8Rng::seed_from_u64(19);
                    let hits = generate_stage1_triad_class(
                        &layout,
                        TriadCenterClass::PeriphTrp,
                        fm,
                        load,
                        &model,
                        &cfg,
                        &mut rng,
                    );
                    assert!(!hits.is_empty());
                    for h in &hits {
                        assert_eq!(h.center_load, load);
                        let mut n_trp = 0usize;
                        for u in 0..4 {
                            let ol = CHEM_GROUP_ORDER[h.indices[layout.outer_left_indices[u]]];
                            let c = CHEM_GROUP_ORDER[h.indices[layout.center_indices[u]]];
                            let or = CHEM_GROUP_ORDER[h.indices[layout.outer_right_indices[u]]];
                            assert!(SMALL_OUTER.contains(&ol), "outer_left={ol:?}");
                            assert!(CENTER_ALIPHATIC.contains(&c), "center={c:?}");
                            if pattern[u] {
                                assert_eq!(or, CanonicalResidue::Trp);
                                n_trp += 1;
                            } else {
                                assert!(SMALL_OUTER.contains(&or), "non-Trp outer_right={or:?}");
                            }
                        }
                        assert_eq!(n_trp, load);
                    }
                }
            }
        }
    }

    #[test]
    fn periph_trp_dual_places_staggered_four_trps_across_both_rims() {
        let model = crate::design::tests::synthetic_surrogate();
        for schedule in [RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766] {
            let layout = TriadLayout::build(schedule).unwrap();
            let cfg = trp_cfg(schedule);
            let mut rng = ChaCha8Rng::seed_from_u64(23);
            let hits = generate_stage1_triad_class(
                &layout,
                TriadCenterClass::PeriphTrpDual,
                TriadFlankMode::MixedFlank,
                4,
                &model,
                &cfg,
                &mut rng,
            );
            assert!(!hits.is_empty());
            for h in &hits {
                let mut total_w = 0usize;
                for u in 0..4 {
                    let ol = CHEM_GROUP_ORDER[h.indices[layout.outer_left_indices[u]]];
                    let c = CHEM_GROUP_ORDER[h.indices[layout.center_indices[u]]];
                    let or = CHEM_GROUP_ORDER[h.indices[layout.outer_right_indices[u]]];
                    assert!(CENTER_ALIPHATIC.contains(&c));
                    if u % 2 == 0 {
                        assert_eq!(ol, CanonicalResidue::Trp);
                        assert!(SMALL_OUTER.contains(&or));
                        total_w += 1;
                    } else {
                        assert!(SMALL_OUTER.contains(&ol));
                        assert_eq!(or, CanonicalResidue::Trp);
                        total_w += 1;
                    }
                }
                assert_eq!(total_w, 4);
                assert!(h.motif.starts_with('W'));
            }
        }
    }

    #[test]
    fn periph_aromatic_places_fyw_on_outer_right_with_aliphatic_center() {
        let model = crate::design::tests::synthetic_surrogate();
        let layout = TriadLayout::build(RepeatSchedule::Repeat6x4).unwrap();
        let cfg = trp_cfg(RepeatSchedule::Repeat6x4);
        let mut rng = ChaCha8Rng::seed_from_u64(29);
        let hits = generate_stage1_triad_class(
            &layout,
            TriadCenterClass::PeriphAromatic,
            TriadFlankMode::ParallelBias,
            4,
            &model,
            &cfg,
            &mut rng,
        );
        assert!(!hits.is_empty());
        for h in &hits {
            for u in 0..4 {
                let ol = CHEM_GROUP_ORDER[h.indices[layout.outer_left_indices[u]]];
                let c = CHEM_GROUP_ORDER[h.indices[layout.center_indices[u]]];
                let or = CHEM_GROUP_ORDER[h.indices[layout.outer_right_indices[u]]];
                assert!(SMALL_OUTER.contains(&ol));
                assert!(CENTER_ALIPHATIC.contains(&c));
                assert!(CENTER_AROMATIC.contains(&or));
            }
        }
    }

    #[test]
    fn measure_triad_orientation_distinguishes_core_in_from_inverted_bundle() {
        let layout = TriadLayout::build(RepeatSchedule::Repeat6x4).unwrap();
        let params = HelixParams::beta_6_3();
        let aligned_phi = layout.aligned_phi_c_alpha_deg(&params);
        let seq = "Ac-NaVaNnNaVaNnNaVaNnNaVaNn-NH2";

        let build_at_phi = |phi: f64| -> ScoredStructure {
            let spec = BundleSpec {
                symmetry: Symmetry::Cn(4),
                keep_gly: true,
                pack: false,
                helices: vec![HelixPlacementParams {
                    sequence: seq.to_string(),
                    bundle_radius: 9.5,
                    pitch: Some(-220.0),
                    phi_c_alpha_deg: phi,
                    azimuth_deg: None,
                    z_offset: 0.0,
                    orientation: Orientation::Parallel,
                    twist_mode: TwistMode::UncoupledLabFrame,
                    minor_params: params.clone(),
                    chain_id: None,
                }],
            };
            let b = build_bundle(&spec).unwrap();
            ScoredStructure::from_bundle(&b)
        };

        let core_in = measure_triad_orientation(&build_at_phi(aligned_phi), &layout);
        assert!(
            core_in.center_inward_proj_a > 1.0 && core_in.back_inward_proj_a < -1.0,
            "aligned bundle must have center inward > 0 and back inward < 0, got {core_in:?}"
        );

        let inverted = measure_triad_orientation(&build_at_phi(aligned_phi + 180.0), &layout);
        assert!(
            inverted.center_inward_proj_a < -1.0 && inverted.back_inward_proj_a > 1.0,
            "180-deg inverted bundle must have center inward < 0 and back inward > 0, got {inverted:?}"
        );
    }

    #[test]
    fn shifted_layout_tracks_appended_endcaps_in_c4_bundle() {
        let core_layout = TriadLayout::build(RepeatSchedule::Repeat6x4).unwrap();
        let full_layout = core_layout.shifted(2, 2);
        assert_eq!(full_layout.length, 28);
        assert_eq!(full_layout.center_indices, vec![4, 10, 16, 22]);

        let mut params = HelixParams::beta_6_3();
        params.n_term_dihedrals = vec![(-55.0, 109.0), (145.0, -114.0)];
        params.c_term_dihedrals = vec![(-89.5, 109.5), (59.3, -95.9)];
        let aligned_phi = full_layout.aligned_phi_c_alpha_deg(&params);
        let seq = "Ac-PGNaVaNnNaVaNnNaVaNnNaVaNnNp-NH2";

        let spec = BundleSpec {
            symmetry: Symmetry::Cn(4),
            keep_gly: true,
            pack: false,
            helices: vec![HelixPlacementParams {
                sequence: seq.to_string(),
                bundle_radius: 9.5,
                pitch: Some(-220.0),
                phi_c_alpha_deg: aligned_phi,
                azimuth_deg: None,
                z_offset: 0.0,
                orientation: Orientation::Parallel,
                twist_mode: TwistMode::UncoupledLabFrame,
                minor_params: params,
                chain_id: None,
            }],
        };
        let b = build_bundle(&spec).unwrap();
        let st = ScoredStructure::from_bundle(&b);
        let orient = measure_triad_orientation(&st, &full_layout);
        assert!(
            orient.center_inward_proj_a > 2.0 && orient.back_inward_proj_a < -2.0,
            "shifted aligned bundle must orient core center inward and back outward, got {orient:?}"
        );
    }
}
