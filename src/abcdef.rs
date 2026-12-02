//! Six-residue `abcdef` two-interface hexamer design, `Ser`-masked `AB/AA/BB` heterodimer
//! screening, and Shrake-Rupley buried hydrophobic SASA evaluation.
//!
//! Organizes each 6-residue repeat on `beta_6_3` as `(a, b, c, d, e, f)`:
//! - `a, d`: aliphatic core residues (`I/L/V`) anchoring Interfaces A and B
//! - `b, c`: aromatic (`W/Y/F`) or uncharged polar (`Q/N/S/T/H`) bridge residues (zero formal charges)
//! - `e, f`: polar solvent-facing exterior residues (`Q/N/S/T/H/K/R/D/E/A`)
//!
//! Interface A (`f-a-b-c`) and Interface B (`b-c-d-e`) are isolated without bundle-spin artifacts
//! via `Ser/D-Ser` dummy masking (`H_A` masks `d, e`; `H_B` masks `f, a`), then screened across
//! parallel `AB_het`, `AA_hom`, and `BB_hom` dimers alongside buried side-chain hydrophobic SASA
//! before promoting winners to full unmasked multi-state DE validation (`C2..C7, D2, D3`).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use rand::Rng;
use rand::SeedableRng;
use rand::seq::IndexedRandom;
use rand_chacha::ChaCha8Rng;
use rayon::ThreadPoolBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bundle::{build_bundle, bundle_target_sequences};
use crate::checkpoint::{CheckpointStore, ShardSpec};
use crate::design::{PairSurrogateModel, residue_formal_charge};
use crate::diversity::{DiversityConfig, select_diverse_top_n};
use crate::energy::{
    EnergyOptions, ForceField, SasaReport, ScoredStructure, compute_buried_sasa, evaluate_bundle,
    internal_energy,
};
use crate::hexamer::{
    ALIPHATIC_SEAM, AROMATIC_CORE, HexOligomerTarget, POLAR_NEUTRAL, circular_mean_azimuth_rad,
    format_sector_codes, measure_pore_diameter_angstrom,
};
use crate::input::{
    BundleSpec, CCap, CanonicalResidue, HelixParams, HelixPlacementParams, NCap, Orientation,
    Sequence, Symmetry, TwistMode,
};
use crate::oligomer::{
    OligomerError, POLAR_EXTERIOR, estimated_major_radius_for_sym, format_capped_sequence,
    indices_to_sequence, measure_min_ca_distance, net_charge_of, res_idx,
    score_monomer_right_left_3d,
};
use crate::optimization::{
    ConvergenceStats, DeConfig, OptHelixSpec, OptObjective, OptimizeSpec, ParamDescriptor,
    ParamValue, differential_evolution, optimize_bundle,
};
use crate::pdb::scored_structure_to_pdb_string;
use crate::probe::{AnchorParity, CHEM_GROUP_ORDER, ProbeConfig, probe_pair_interactions};
use crate::sidechain::{
    DasprConfig, pack_bundle_to_structure, pack_chain_to_structure, resolve_daspr_available,
};

const SMALL_AD_RES: [CanonicalResidue; 3] = [
    CanonicalResidue::Ala,
    CanonicalResidue::Ser,
    CanonicalResidue::Thr,
];

fn bc_polar_residues() -> [CanonicalResidue; 5] {
    [
        POLAR_NEUTRAL[0],
        POLAR_NEUTRAL[1],
        POLAR_NEUTRAL[2],
        POLAR_NEUTRAL[3],
        CanonicalResidue::His,
    ]
}

fn bc_allowed_residues() -> [CanonicalResidue; 8] {
    [
        AROMATIC_CORE[0],
        AROMATIC_CORE[1],
        AROMATIC_CORE[2],
        POLAR_NEUTRAL[0],
        POLAR_NEUTRAL[1],
        POLAR_NEUTRAL[2],
        POLAR_NEUTRAL[3],
        CanonicalResidue::His,
    ]
}

/// Six-residue `(a, b, c, d, e, f)` position classification across `[0..length)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbcdefLayout {
    pub length: usize,
    pub a_indices: Vec<usize>,
    pub b_indices: Vec<usize>,
    pub c_indices: Vec<usize>,
    pub d_indices: Vec<usize>,
    pub e_indices: Vec<usize>,
    pub f_indices: Vec<usize>,
}

impl AbcdefLayout {
    /// Builds `a, b, c, d, e, f` register indices (`pos % 6 == 0..=5`) for `length >= 24`.
    pub fn build(length: usize) -> Result<Self, OligomerError> {
        if length < 24 {
            return Err(OligomerError::InvalidConfig(format!(
                "abcdef register requires length >= 24 (4 turns), got {length}"
            )));
        }
        let mut a_indices = Vec::new();
        let mut b_indices = Vec::new();
        let mut c_indices = Vec::new();
        let mut d_indices = Vec::new();
        let mut e_indices = Vec::new();
        let mut f_indices = Vec::new();

        for i in 0..length {
            match i % 6 {
                0 => a_indices.push(i),
                1 => b_indices.push(i),
                2 => c_indices.push(i),
                3 => d_indices.push(i),
                4 => e_indices.push(i),
                _ => f_indices.push(i),
            }
        }
        Ok(Self {
            length,
            a_indices,
            b_indices,
            c_indices,
            d_indices,
            e_indices,
            f_indices,
        })
    }

    /// `phi_c_alpha_deg` pointing Interface A `(a, b)` center along `radial_in` (`0 deg`).
    pub fn phi_face_a_inward_deg(&self, params: &HelixParams) -> f64 {
        let mut ab = self.a_indices.clone();
        ab.extend_from_slice(&self.b_indices);
        -circular_mean_azimuth_rad(&ab, params).to_degrees()
    }

    /// `phi_c_alpha_deg` pointing Interface B `(c, d)` center along `radial_in` (`0 deg`).
    pub fn phi_face_b_inward_deg(&self, params: &HelixParams) -> f64 {
        let mut cd = self.c_indices.clone();
        cd.extend_from_slice(&self.d_indices);
        -circular_mean_azimuth_rad(&cd, params).to_degrees()
    }

    /// `phi_c_alpha_deg` pointing the `(b, c)` bisector along `radial_in` (`0 deg`),
    /// placing `(a, b)` at ~-58 deg and `(c, d)` at ~+58 deg for `C6`.
    pub fn phi_c6_bisector_inward_deg(&self, params: &HelixParams) -> f64 {
        let mut bc = self.b_indices.clone();
        bc.extend_from_slice(&self.c_indices);
        -circular_mean_azimuth_rad(&bc, params).to_degrees()
    }

    /// Masks unused `d, e` (`3, 4 mod 6`) slots with `Ser`/`D-Ser`, exposing `f-a-b-c` (`H_A`).
    pub fn mask_for_interface_a(&self, res_indices: &[usize]) -> Vec<usize> {
        let ser_ix = res_idx(CanonicalResidue::Ser);
        let mut out = res_indices.to_vec();
        for &idx in self.d_indices.iter().chain(self.e_indices.iter()) {
            out[idx] = ser_ix;
        }
        out
    }

    /// Masks unused `f, a` (`5, 0 mod 6`) slots with `Ser`/`D-Ser`, exposing `b-c-d-e` (`H_B`).
    pub fn mask_for_interface_b(&self, res_indices: &[usize]) -> Vec<usize> {
        let ser_ix = res_idx(CanonicalResidue::Ser);
        let mut out = res_indices.to_vec();
        for &idx in self.f_indices.iter().chain(self.a_indices.iter()) {
            out[idx] = ser_ix;
        }
        out
    }
}

/// Register role specialization in `abcdef` candidate generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbcdefRoleMode {
    /// Small `(A/S/T)` at `a, d`; one of `(b, c)` aliphatic (`I/L/V`), the other capped aromatics (`<= max_aromatics`) + polar.
    SmallAdSplitBc,
    /// Legacy aliphatic `(I/L/V)` at `a, d`; uncharged `(W/Y/F/Q/N/S/T/H)` at `b, c` with capped aromatics.
    AliphaticAdClassic,
    /// Sweep both `SmallAdSplitBc` and `AliphaticAdClassic` subclasses in one unified campaign pool.
    Both,
}

impl AbcdefRoleMode {
    /// Parses `small-ad` / `aliphatic-ad` / `both`.
    pub fn parse(raw: &str) -> Result<Self, OligomerError> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "small-ad" | "small" | "ast" => Ok(Self::SmallAdSplitBc),
            "aliphatic-ad" | "classic" | "ilv" => Ok(Self::AliphaticAdClassic),
            "both" | "all" => Ok(Self::Both),
            other => Err(OligomerError::InvalidConfig(format!(
                "unknown abcdef role mode '{other}' (expected small-ad, aliphatic-ad, or both)"
            ))),
        }
    }

    /// Short CSV identifier.
    pub fn label(self) -> &'static str {
        match self {
            Self::SmallAdSplitBc => "small_ad_split_bc",
            Self::AliphaticAdClassic => "aliphatic_ad_classic",
            Self::Both => "both",
        }
    }
}

/// Configuration for the `abcdef` register, `Ser`-masked dimer funnel, and `> tetramer` validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AbcdefWorkflowConfig {
    /// Peptide length (`28..=30`, default `30` = 5 exact `abcdef` repeats).
    pub length: usize,
    pub n_cap: NCap,
    pub c_cap: CCap,
    pub target_params: HelixParams,
    /// Sidechain specialization mode for `(a, b, c, d)` (`SmallAdSplitBc` default).
    pub role_mode: AbcdefRoleMode,
    /// Minimum total aromatic (`W/Y/F`) residues in `(b, c)` (default `1`).
    pub min_aromatics: usize,
    /// Maximum total aromatic (`W/Y/F`) residues allowed across the sequence (default `2`).
    pub max_aromatics: usize,
    /// Minimum parallel oligomer chain count defining high-oligomer targets (`5` = strictly `> tetramer`).
    pub min_target_chains: usize,
    /// Maximum parallel oligomer chain count defining high-oligomer targets (`7` = `C5..=C7`).
    pub max_target_chains: usize,
    /// Exclude Arginine (`R`/`r`) on solvent-exposed `e, f` positions.
    pub exclude_arg: bool,
    /// Weight on monomer chiral gap during Stage 1/2 ranking.
    pub monomer_specificity_weight: f64,
    /// Stage-1 restarts across the `abcdef` sequence family.
    pub sa_restarts: usize,
    pub sa_steps: usize,
    /// Minimum 3D monomer handedness gap `E_left - E_right`.
    pub min_monomer_hand_gap: f64,
    /// Candidates carried from Stage 2 into Stage 3A `Ser`-masked `AB/AA/BB` dimer DE.
    pub dimer_pool_size: usize,
    /// Minimum buried side-chain hydrophobic SASA (Å^2/chain) preferred in `AB_het` dimers.
    pub min_ab_hydro_sasa: f64,
    /// Maximum inter-chain Cα contact distance (Å) considered closely packed (default `10.0`).
    pub max_contact_ca_dist: f64,
    /// Stage 3A score weight on `AB` vs `AA/BB` energy selectivity (`w_sel * gap`).
    pub dimer_selectivity_weight: f64,
    /// Stage 3A score bonus weight per Å^2/chain of buried hydrophobic SASA in `AB_het`.
    pub sasa_weight: f64,
    /// Dimer DE population size and generation count (`H_A/H_B` are 60 residues total).
    pub dimer_de_pop: usize,
    pub dimer_de_gens: usize,
    /// Winners promoted from Stage 3A dimer triage into Stage 3B unmasked full-state DE.
    pub top_de: usize,
    /// Oligomer states validated unmasked in Stage 3B (default `[c2, c3, c4, c5, c6, c7, c8, d2, d3]`).
    pub states: Vec<HexOligomerTarget>,
    /// Stage 3B unmasked bundle DE population size and generation count.
    pub de_pop_size: usize,
    pub de_generations: usize,
    /// Optional DE early-stopping patience (generations without > 0.05 improvement).
    pub early_stop_patience: Option<usize>,
    /// Maximum stereochemical sequence identity during diversity selection (default `0.85`).
    pub max_seq_identity: f64,
    pub tail_drop_tol_per_chain: f64,
    pub last_drop_tol_per_chain: f64,
    pub seed: u64,
    pub threads: Option<usize>,
    /// Optional checkpoint directory for resumable JSONL execution.
    pub checkpoint_dir: Option<PathBuf>,
    /// Resume from existing JSONL checkpoints in `checkpoint_dir`.
    pub resume: bool,
    /// Optional shard filter for distributed execution.
    pub shard: Option<ShardSpec>,
}

impl Default for AbcdefWorkflowConfig {
    fn default() -> Self {
        let states = ["c2", "c3", "c4", "c5", "c6", "c7", "c8", "d2", "d3"]
            .into_iter()
            .map(|s| HexOligomerTarget::parse(s).expect("valid built-in symmetry"))
            .collect();
        Self {
            length: 30,
            n_cap: NCap::Acetyl,
            c_cap: CCap::Amide,
            target_params: HelixParams::beta_6_3(),
            role_mode: AbcdefRoleMode::SmallAdSplitBc,
            min_aromatics: 1,
            max_aromatics: 2,
            min_target_chains: 5,
            max_target_chains: 7,
            exclude_arg: false,
            monomer_specificity_weight: 0.45,
            sa_restarts: 24,
            sa_steps: 2500,
            min_monomer_hand_gap: 5.0,
            dimer_pool_size: 20,
            min_ab_hydro_sasa: 60.0,
            max_contact_ca_dist: 10.0,
            dimer_selectivity_weight: 0.5,
            sasa_weight: 0.15,
            dimer_de_pop: 12,
            dimer_de_gens: 8,
            top_de: 6,
            states,
            de_pop_size: 16,
            de_generations: 12,
            early_stop_patience: None,
            max_seq_identity: 0.85,
            tail_drop_tol_per_chain: 0.25,
            last_drop_tol_per_chain: 0.05,
            seed: 42,
            threads: None,
            checkpoint_dir: None,
            resume: false,
            shard: None,
        }
    }
}

/// Evaluated Stage-3A `Ser`-masked dimer (`AB_het`, `AA_hom`, or `BB_hom`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbcdefDimerEval {
    pub candidate_id: usize,
    /// `AB_het`, `AA_hom`, or `BB_hom`.
    pub dimer_kind: String,
    pub opt_radius: f64,
    pub opt_pitch: f64,
    pub opt_phi_a_deg: f64,
    pub opt_phi_b_deg: f64,
    pub opt_z_offset: f64,
    pub min_interchain_ca_dist: f64,
    pub e_bundle_internal: f64,
    pub e_per_chain: f64,
    pub de_assoc_per_chain: f64,
    pub e_inter_per_chain: f64,
    pub buried_total_sasa_per_chain: f64,
    pub buried_sc_hydro_sasa_per_chain: f64,
    pub buried_sc_hydro_fraction: f64,
    pub still_minimizing: bool,
    pub tail_drop_per_chain: f64,
    #[serde(skip)]
    pub best_pdb: String,
}

/// Monomer, masked dimer triage, and unmasked high-oligomer (`> tetramer`) summary for one design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbcdefMonomerCandidate {
    pub candidate_id: usize,
    pub sequence_with_caps: String,
    pub sequence_a_masked: String,
    pub sequence_b_masked: String,
    pub role_mode: String,
    pub a_core: String,
    pub b_core: String,
    pub c_core: String,
    pub d_core: String,
    pub e_polar: String,
    pub f_polar: String,
    pub aromatic_count: usize,
    pub net_charge: i32,
    pub e_3d_right: f64,
    pub e_3d_left_decoy: f64,
    pub e_3d_hand_gap: f64,
    pub e_mono_a_masked: f64,
    pub e_mono_b_masked: f64,
    pub passed_hand_gate: bool,
    pub ab_het_de_assoc: f64,
    pub aa_hom_de_assoc: f64,
    pub bb_hom_de_assoc: f64,
    pub ab_vs_aa_bb_gap: f64,
    pub ab_buried_hydro_sasa: f64,
    pub aa_buried_hydro_sasa: f64,
    pub bb_buried_hydro_sasa: f64,
    pub ab_hydro_sasa_advantage: f64,
    pub passed_ab_sasa_gate: bool,
    pub promoted_to_de: bool,
    pub best_oligomer_state: String,
    pub best_assoc_per_chain: f64,
    pub best_high_oligomer_state: String,
    pub target_assoc_per_chain: f64,
    pub target_vs_competitors_gap: f64,
    pub target_buried_hydro_sasa: f64,
    pub target_pore_diameter_a: f64,
    pub target_min_ca_dist: f64,
}

/// Full unmasked Stage-3B DE evaluation for one promoted `(candidate, symmetry)` pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbcdefOligomerEval {
    pub candidate_id: usize,
    pub sequence_with_caps: String,
    pub state_label: String,
    pub num_chains: usize,
    pub is_parallel: bool,
    pub coarse_best_radius: f64,
    pub coarse_best_pitch: f64,
    pub opt_radius: f64,
    pub opt_pitch: f64,
    pub opt_phi_c_alpha_deg: f64,
    pub opt_z_offset: f64,
    pub min_interchain_ca_dist: f64,
    pub min_pore_diameter_a: f64,
    pub buried_total_sasa_per_chain: f64,
    pub buried_sc_hydro_sasa_per_chain: f64,
    pub buried_sc_hydro_fraction: f64,
    pub e_bundle_internal: f64,
    pub e_per_chain: f64,
    pub de_assoc_per_chain: f64,
    pub e_inter_per_chain: f64,
    pub still_minimizing: bool,
    pub tail_drop_per_chain: f64,
    pub last_gen_drop_per_chain: f64,
    pub final_pop_std_per_chain: f64,
    pub boundary_hits: usize,
    #[serde(skip)]
    pub best_pdb: String,
}

/// Report emitted by [`design_abcdef_hexamers`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbcdefWorkflowReport {
    pub target_state_label: String,
    pub monomers: Vec<AbcdefMonomerCandidate>,
    pub dimer_evaluations: Vec<AbcdefDimerEval>,
    pub de_evaluations: Vec<AbcdefOligomerEval>,
}

impl AbcdefWorkflowReport {
    /// Human-readable summary of Stage-3A `Ser`-masked dimers and Stage-3B `C6` validation.
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "=== abcdef Register {} Workflow ({} monomers, {} masked dimer DE runs, {} full bundle DE runs) ===\n",
            self.target_state_label,
            self.monomers.len(),
            self.dimer_evaluations.len(),
            self.de_evaluations.len(),
        ));
        for m in self.monomers.iter().filter(|m| m.promoted_to_de) {
            let gate = if m.passed_hand_gate { "PASS" } else { "LOW_GAP" };
            let sasa_gate = if m.passed_ab_sasa_gate { "SASA_OK" } else { "LOW_SASA" };
            out.push_str(&format!(
                "\n[Cand #{:02}] {} ({}, arom={}, net={:+}, {})\n  a=[{}] b=[{}] c=[{}] d=[{}] e=[{}] f=[{}]\n  Monomer 3D: E_R={:.3} E_L={:.3} gap={:+.3} [{}]\n  Ser-Masked Dimers: AB={:+.3}/ch (hydroSASA={:.1} Å²) | AA={:+.3}/ch ({:.1}) | BB={:+.3}/ch ({:.1}) | AB_gap={:+.3}\n  Best High Parallel ({}): {} dE={:+.3}/ch | hydroSASA={:.1} Å²/ch | minCA={:.2} Å | pore={:.2} Å | best_all={} ({:+.3}, high_vs_low={:+.3})\n",
                m.candidate_id,
                m.sequence_with_caps,
                m.role_mode,
                m.aromatic_count,
                m.net_charge,
                sasa_gate,
                m.a_core,
                m.b_core,
                m.c_core,
                m.d_core,
                m.e_polar,
                m.f_polar,
                m.e_3d_right,
                m.e_3d_left_decoy,
                m.e_3d_hand_gap,
                gate,
                m.ab_het_de_assoc,
                m.ab_buried_hydro_sasa,
                m.aa_hom_de_assoc,
                m.aa_buried_hydro_sasa,
                m.bb_hom_de_assoc,
                m.bb_buried_hydro_sasa,
                m.ab_vs_aa_bb_gap,
                self.target_state_label,
                m.best_high_oligomer_state,
                m.target_assoc_per_chain,
                m.target_buried_hydro_sasa,
                m.target_min_ca_dist,
                m.target_pore_diameter_a,
                m.best_oligomer_state,
                m.best_assoc_per_chain,
                m.target_vs_competitors_gap,
            ));
            for ev in self
                .de_evaluations
                .iter()
                .filter(|e| e.candidate_id == m.candidate_id)
            {
                let mut flags = Vec::new();
                if ev.still_minimizing {
                    flags.push("STILL_MINIMIZING");
                }
                if ev.boundary_hits > 0 {
                    flags.push("BOUNDARY");
                }
                let flag_str = if flags.is_empty() {
                    String::from("CONVERGED")
                } else {
                    flags.join("|")
                };
                out.push_str(&format!(
                    "    {:>3} (M={}): dE={:+8.3}/ch E_inter={:+8.3}/ch | hydroSASA={:5.1} Å² ({:4.0}%) | r={:5.2} P={:+7.1} phi={:+6.1} | minCA={:4.2} pore={:5.2} | [{}]\n",
                    ev.state_label,
                    ev.num_chains,
                    ev.de_assoc_per_chain,
                    ev.e_inter_per_chain,
                    ev.buried_sc_hydro_sasa_per_chain,
                    ev.buried_sc_hydro_fraction * 100.0,
                    ev.opt_radius,
                    ev.opt_pitch,
                    ev.opt_phi_c_alpha_deg,
                    ev.min_interchain_ca_dist,
                    ev.min_pore_diameter_a,
                    flag_str,
                ));
            }
        }
        out
    }

    /// Exports monomer register summary (`monomer_screen.csv`).
    pub fn monomer_csv(&self) -> String {
        let mut out = String::from(
            "candidate_id,sequence_with_caps,sequence_a_masked,sequence_b_masked,role_mode,a_core,b_core,c_core,d_core,e_polar,f_polar,aromatic_count,net_charge,e_3d_right,e_3d_left_decoy,e_3d_hand_gap,e_mono_a_masked,e_mono_b_masked,passed_hand_gate,ab_het_de_assoc,aa_hom_de_assoc,bb_hom_de_assoc,ab_vs_aa_bb_gap,ab_buried_hydro_sasa,aa_buried_hydro_sasa,bb_buried_hydro_sasa,ab_hydro_sasa_advantage,passed_ab_sasa_gate,promoted_to_de,best_oligomer_state,best_assoc_per_chain,best_high_oligomer_state,target_assoc_per_chain,target_vs_competitors_gap,target_buried_hydro_sasa,target_pore_diameter_a,target_min_ca_dist\n",
        );
        for m in &self.monomers {
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{},{:.6},{:.6},{:.6},{:.6},{:.3},{:.3},{:.3},{:.3},{},{},{},{:.6},{},{:.6},{:.6},{:.3},{:.3},{:.3}\n",
                m.candidate_id,
                m.sequence_with_caps,
                m.sequence_a_masked,
                m.sequence_b_masked,
                m.role_mode,
                m.a_core,
                m.b_core,
                m.c_core,
                m.d_core,
                m.e_polar,
                m.f_polar,
                m.aromatic_count,
                m.net_charge,
                m.e_3d_right,
                m.e_3d_left_decoy,
                m.e_3d_hand_gap,
                m.e_mono_a_masked,
                m.e_mono_b_masked,
                m.passed_hand_gate,
                m.ab_het_de_assoc,
                m.aa_hom_de_assoc,
                m.bb_hom_de_assoc,
                m.ab_vs_aa_bb_gap,
                m.ab_buried_hydro_sasa,
                m.aa_buried_hydro_sasa,
                m.bb_buried_hydro_sasa,
                m.ab_hydro_sasa_advantage,
                m.passed_ab_sasa_gate,
                m.promoted_to_de,
                m.best_oligomer_state,
                m.best_assoc_per_chain,
                m.best_high_oligomer_state,
                m.target_assoc_per_chain,
                m.target_vs_competitors_gap,
                m.target_buried_hydro_sasa,
                m.target_pore_diameter_a,
                m.target_min_ca_dist,
            ));
        }
        out
    }

    /// Exports Stage-3A `Ser`-masked dimer evaluations (`dimer_screen.csv`).
    pub fn dimer_csv(&self) -> String {
        let mut out = String::from(
            "candidate_id,dimer_kind,opt_radius,opt_pitch,opt_phi_a_deg,opt_phi_b_deg,opt_z_offset,min_interchain_ca_dist,e_bundle_internal,e_per_chain,de_assoc_per_chain,e_inter_per_chain,buried_total_sasa_per_chain,buried_sc_hydro_sasa_per_chain,buried_sc_hydro_fraction,still_minimizing,tail_drop_per_chain\n",
        );
        for d in &self.dimer_evaluations {
            out.push_str(&format!(
                "{},{},{:.4},{:.2},{:.2},{:.2},{:.3},{:.3},{:.6},{:.6},{:.6},{:.6},{:.3},{:.3},{:.4},{},{:.6}\n",
                d.candidate_id,
                d.dimer_kind,
                d.opt_radius,
                d.opt_pitch,
                d.opt_phi_a_deg,
                d.opt_phi_b_deg,
                d.opt_z_offset,
                d.min_interchain_ca_dist,
                d.e_bundle_internal,
                d.e_per_chain,
                d.de_assoc_per_chain,
                d.e_inter_per_chain,
                d.buried_total_sasa_per_chain,
                d.buried_sc_hydro_sasa_per_chain,
                d.buried_sc_hydro_fraction,
                d.still_minimizing,
                d.tail_drop_per_chain,
            ));
        }
        out
    }

    /// Exports unmasked Stage-3B DE evaluations with buried hydrophobic SASA (`hexamer_screen.csv`).
    pub fn hexamer_csv(&self) -> String {
        let mut out = String::from(
            "candidate_id,sequence_with_caps,state,num_chains,is_parallel,coarse_best_radius,coarse_best_pitch,opt_radius,opt_pitch,opt_phi_c_alpha_deg,opt_z_offset,min_interchain_ca_dist,min_pore_diameter_a,buried_total_sasa_per_chain,buried_sc_hydro_sasa_per_chain,buried_sc_hydro_fraction,e_bundle_internal,e_per_chain,de_assoc_per_chain,e_inter_per_chain,still_minimizing,tail_drop_per_chain,last_gen_drop_per_chain,final_pop_std_per_chain,boundary_hits\n",
        );
        for e in &self.de_evaluations {
            out.push_str(&format!(
                "{},{},{},{},{},{:.4},{:.2},{:.4},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.6},{:.6},{:.6},{:.6},{},{:.6},{:.6},{:.6},{}\n",
                e.candidate_id,
                e.sequence_with_caps,
                e.state_label,
                e.num_chains,
                e.is_parallel,
                e.coarse_best_radius,
                e.coarse_best_pitch,
                e.opt_radius,
                e.opt_pitch,
                e.opt_phi_c_alpha_deg,
                e.opt_z_offset,
                e.min_interchain_ca_dist,
                e.min_pore_diameter_a,
                e.buried_total_sasa_per_chain,
                e.buried_sc_hydro_sasa_per_chain,
                e.buried_sc_hydro_fraction,
                e.e_bundle_internal,
                e.e_per_chain,
                e.de_assoc_per_chain,
                e.e_inter_per_chain,
                e.still_minimizing,
                e.tail_drop_per_chain,
                e.last_gen_drop_per_chain,
                e.final_pop_std_per_chain,
                e.boundary_hits,
            ));
        }
        out
    }
}

fn validate_config(config: &AbcdefWorkflowConfig) -> Result<(), OligomerError> {
    if !(24..=36).contains(&config.length) {
        return Err(OligomerError::InvalidConfig(format!(
            "abcdef length must be in 24..=36 (recommended 30), got {}",
            config.length
        )));
    }
    if config.min_target_chains < 3 || config.max_target_chains < config.min_target_chains {
        return Err(OligomerError::InvalidConfig(format!(
            "invalid target chain band {}..={}",
            config.min_target_chains, config.max_target_chains
        )));
    }
    if config.min_aromatics > config.max_aromatics {
        return Err(OligomerError::InvalidConfig(format!(
            "min_aromatics ({}) > max_aromatics ({})",
            config.min_aromatics, config.max_aromatics
        )));
    }
    config
        .target_params
        .validate(config.length)
        .map_err(|e| OligomerError::InvalidConfig(e.to_string()))?;
    if config.states.is_empty()
        || config.dimer_pool_size == 0
        || config.top_de == 0
        || config.dimer_de_pop < 4
        || config.dimer_de_gens == 0
        || config.de_pop_size < 4
        || config.de_generations == 0
    {
        return Err(OligomerError::InvalidConfig(
            "states non-empty and pool/DE sizes >= minimum required".to_string(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BcSplitOrient {
    AromBAliphC,
    AliphBAromC,
}

fn count_aromatics(indices: &[usize]) -> usize {
    indices
        .iter()
        .filter(|&&ix| AROMATIC_CORE.contains(&CHEM_GROUP_ORDER[ix]))
        .count()
}

/// Evaluates an `abcdef` candidate vector against the active register role rules and aromatic cap.
fn validate_abcdef_indices_with_role(
    layout: &AbcdefLayout,
    res_indices: &[usize],
    config: &AbcdefWorkflowConfig,
    role_mode: AbcdefRoleMode,
    split_orient: BcSplitOrient,
) -> bool {
    let n_arom = count_aromatics(res_indices);
    if n_arom < config.min_aromatics || n_arom > config.max_aromatics {
        return false;
    }

    let bc_all = bc_allowed_residues();
    let check_all = |slice: &[usize], pool: &[CanonicalResidue]| -> bool {
        slice
            .iter()
            .all(|&i| pool.contains(&CHEM_GROUP_ORDER[res_indices[i]]))
    };

    match role_mode {
        AbcdefRoleMode::SmallAdSplitBc | AbcdefRoleMode::Both => {
            if !check_all(&layout.a_indices, &SMALL_AD_RES)
                || !check_all(&layout.d_indices, &SMALL_AD_RES)
            {
                return false;
            }
            match split_orient {
                BcSplitOrient::AromBAliphC => {
                    if !check_all(&layout.b_indices, &bc_all)
                        || !check_all(&layout.c_indices, &ALIPHATIC_SEAM)
                    {
                        return false;
                    }
                    // Keep aromatics isolated strictly in `b`
                    if count_aromatics(
                        &layout
                            .c_indices
                            .iter()
                            .map(|&i| res_indices[i])
                            .collect::<Vec<_>>(),
                    ) > 0
                    {
                        return false;
                    }
                }
                BcSplitOrient::AliphBAromC => {
                    if !check_all(&layout.b_indices, &ALIPHATIC_SEAM)
                        || !check_all(&layout.c_indices, &bc_all)
                    {
                        return false;
                    }
                }
            }
        }
        AbcdefRoleMode::AliphaticAdClassic => {
            if !check_all(&layout.a_indices, &ALIPHATIC_SEAM)
                || !check_all(&layout.d_indices, &ALIPHATIC_SEAM)
                || !check_all(&layout.b_indices, &bc_all)
                || !check_all(&layout.c_indices, &bc_all)
            {
                return false;
            }
        }
    }

    if !check_all(&layout.e_indices, &POLAR_EXTERIOR)
        || !check_all(&layout.f_indices, &POLAR_EXTERIOR)
    {
        return false;
    }

    let net_q = net_charge_of(res_indices);
    (-2..=4).contains(&net_q)
}

#[cfg(test)]
fn validate_abcdef_indices(
    layout: &AbcdefLayout,
    res_indices: &[usize],
    config: &AbcdefWorkflowConfig,
    split_orient: BcSplitOrient,
) -> bool {
    validate_abcdef_indices_with_role(layout, res_indices, config, config.role_mode, split_orient)
}

/// Scores chemical steric/aromatic asymmetry between `A (f-a-b-c)` and `B (b-c-d-e)` so `AB`
/// favors heterotypic complementarity rather than symmetric `AA`/`BB` self-docking.
fn ab_asymmetry_bonus(layout: &AbcdefLayout, res_indices: &[usize]) -> f64 {
    let mut diff_ad = 0.0;
    for (&ia, &id) in layout.a_indices.iter().zip(layout.d_indices.iter()) {
        if CHEM_GROUP_ORDER[res_indices[ia]] != CHEM_GROUP_ORDER[res_indices[id]] {
            diff_ad += 1.0;
        }
    }
    let mut diff_bc = 0.0;
    for (&ib, &ic) in layout.b_indices.iter().zip(layout.c_indices.iter()) {
        if CHEM_GROUP_ORDER[res_indices[ib]] != CHEM_GROUP_ORDER[res_indices[ic]] {
            diff_bc += 0.8;
        }
    }
    let mut e_f_contrast = 0.0;
    for (&ie, &if_) in layout.e_indices.iter().zip(layout.f_indices.iter()) {
        let qe = residue_formal_charge(CHEM_GROUP_ORDER[res_indices[ie]]);
        let qf = residue_formal_charge(CHEM_GROUP_ORDER[res_indices[if_]]);
        if qe * qf < 0 {
            e_f_contrast += 1.0;
        }
    }
    diff_ad + diff_bc + 0.5 * e_f_contrast
}

fn generate_stage1_abcdef_with_role(
    layout: &AbcdefLayout,
    surrogate: &PairSurrogateModel,
    config: &AbcdefWorkflowConfig,
    role_mode: AbcdefRoleMode,
    split_orient: BcSplitOrient,
    rng: &mut ChaCha8Rng,
) -> Vec<(Vec<usize>, f64, f64, f64)> {
    let bc_polar = bc_polar_residues();
    let mut bc_mixed = bc_polar.to_vec();
    bc_mixed.extend_from_slice(&AROMATIC_CORE);
    let ef_pool: Vec<CanonicalResidue> = POLAR_EXTERIOR
        .iter()
        .copied()
        .filter(|&a| !config.exclude_arg || a != CanonicalResidue::Arg)
        .collect();

    let (a_choices, d_choices): (&[CanonicalResidue], &[CanonicalResidue]) = match role_mode {
        AbcdefRoleMode::SmallAdSplitBc | AbcdefRoleMode::Both => (&SMALL_AD_RES, &SMALL_AD_RES),
        AbcdefRoleMode::AliphaticAdClassic => (&ALIPHATIC_SEAM, &ALIPHATIC_SEAM),
    };
    let (b_choices, c_choices): (Vec<CanonicalResidue>, Vec<CanonicalResidue>) =
        match (role_mode, split_orient) {
            (AbcdefRoleMode::SmallAdSplitBc | AbcdefRoleMode::Both, BcSplitOrient::AromBAliphC) => {
                (bc_mixed.clone(), ALIPHATIC_SEAM.to_vec())
            }
            (AbcdefRoleMode::SmallAdSplitBc | AbcdefRoleMode::Both, BcSplitOrient::AliphBAromC) => {
                (ALIPHATIC_SEAM.to_vec(), bc_mixed.clone())
            }
            (AbcdefRoleMode::AliphaticAdClassic, _) => (bc_mixed.clone(), bc_mixed.clone()),
        };

    // Initialize valid sequence satisfying aromatic cap [min_aromatics..=max_aromatics]
    let mut pos_aa = vec![CanonicalResidue::Gln; layout.length];
    let frame_a = [*a_choices.choose(rng).unwrap(), *a_choices.choose(rng).unwrap()];
    let frame_d = [*d_choices.choose(rng).unwrap(), *d_choices.choose(rng).unwrap()];
    let frame_e = [*ef_pool.choose(rng).unwrap(), *ef_pool.choose(rng).unwrap()];
    let frame_f = [*ef_pool.choose(rng).unwrap(), *ef_pool.choose(rng).unwrap()];

    for (i, aa) in pos_aa.iter_mut().enumerate() {
        let turn_par = (i / 6) % 2;
        *aa = match i % 6 {
            0 => frame_a[turn_par],
            1 => {
                if role_mode != AbcdefRoleMode::AliphaticAdClassic
                    && split_orient == BcSplitOrient::AromBAliphC
                {
                    *bc_polar.choose(rng).unwrap()
                } else {
                    *b_choices.choose(rng).unwrap()
                }
            }
            2 => {
                if role_mode != AbcdefRoleMode::AliphaticAdClassic
                    && split_orient == BcSplitOrient::AliphBAromC
                {
                    *bc_polar.choose(rng).unwrap()
                } else {
                    *c_choices.choose(rng).unwrap()
                }
            }
            3 => frame_d[turn_par],
            4 => frame_e[turn_par],
            _ => frame_f[turn_par],
        };
    }

    // Seed `min_aromatics..=max_aromatics` aromatics into the designated aromatic sector
    let arom_slots: Vec<usize> = match (role_mode, split_orient) {
        (AbcdefRoleMode::SmallAdSplitBc | AbcdefRoleMode::Both, BcSplitOrient::AromBAliphC) => {
            layout.b_indices.clone()
        }
        (AbcdefRoleMode::SmallAdSplitBc | AbcdefRoleMode::Both, BcSplitOrient::AliphBAromC) => {
            layout.c_indices.clone()
        }
        (AbcdefRoleMode::AliphaticAdClassic, _) => layout
            .b_indices
            .iter()
            .chain(layout.c_indices.iter())
            .copied()
            .collect(),
    };
    let mut cur_arom = pos_aa
        .iter()
        .filter(|aa| AROMATIC_CORE.contains(aa))
        .count();
    while cur_arom < config.min_aromatics {
        let &pos = arom_slots.choose(rng).unwrap();
        if !AROMATIC_CORE.contains(&pos_aa[pos]) {
            pos_aa[pos] = *AROMATIC_CORE.choose(rng).unwrap();
            cur_arom += 1;
        }
    }
    while cur_arom > config.max_aromatics {
        let &pos = arom_slots.choose(rng).unwrap();
        if AROMATIC_CORE.contains(&pos_aa[pos]) {
            pos_aa[pos] = *bc_polar.choose(rng).unwrap();
            cur_arom -= 1;
        }
    }

    let eval_aa = |aas: &[CanonicalResidue]| -> Option<(Vec<usize>, f64, f64, f64)> {
        let idx: Vec<usize> = aas.iter().map(|&aa| res_idx(aa)).collect();
        if !validate_abcdef_indices_with_role(layout, &idx, config, role_mode, split_orient) {
            return None;
        }
        let (st, sd) = surrogate.evaluate_indices(&idx, config.target_params.handedness);
        let asym = ab_asymmetry_bonus(layout, &idx);
        Some((idx, st, sd - st, asym))
    };

    for _ in 0..80 {
        if eval_aa(&pos_aa).is_some() {
            break;
        }
        for (i, slot) in pos_aa.iter_mut().enumerate().take(layout.length) {
            if matches!(i % 6, 4 | 5) {
                *slot = *ef_pool.choose(rng).unwrap();
            }
        }
    }

    let Some(mut cur) = eval_aa(&pos_aa) else {
        return Vec::new();
    };
    let score_fn = |item: &(Vec<usize>, f64, f64, f64)| -> f64 {
        item.1 - config.monomer_specificity_weight * item.2 - 1.5 * item.3
    };
    let mut cur_score = score_fn(&cur);
    let mut archive = vec![cur.clone()];

    let t_start = 4.0_f64;
    let t_end = 0.05_f64;
    let denom = (config.sa_steps.max(2) - 1) as f64;

    for step in 0..config.sa_steps {
        let temp = t_start * (t_end / t_start).powf(step as f64 / denom);
        let mut next_aa = pos_aa.clone();

        // 55% synchronized repeat move on non-aromatic roles; 45% single-site mutation (preserves tight aromatic caps)
        if rng.random_bool(0.55) {
            let slot = rng.random_range(0..6);
            let par = rng.random_range(0..2);
            let new_res = match slot {
                0 => *a_choices.choose(rng).unwrap(),
                1 => *b_choices.choose(rng).unwrap(),
                2 => *c_choices.choose(rng).unwrap(),
                3 => *d_choices.choose(rng).unwrap(),
                _ => *ef_pool.choose(rng).unwrap(),
            };
            for (i, res) in next_aa.iter_mut().enumerate() {
                if i % 6 == slot && (i / 6) % 2 == par {
                    *res = new_res;
                }
            }
        } else {
            let i = rng.random_range(0..layout.length);
            next_aa[i] = match i % 6 {
                0 => *a_choices.choose(rng).unwrap(),
                1 => *b_choices.choose(rng).unwrap(),
                2 => *c_choices.choose(rng).unwrap(),
                3 => *d_choices.choose(rng).unwrap(),
                _ => *ef_pool.choose(rng).unwrap(),
            };
        }

        let Some(next) = eval_aa(&next_aa) else {
            continue;
        };
        let next_score = score_fn(&next);
        let delta = next_score - cur_score;
        if delta <= 0.0 || rng.random::<f64>() < (-delta / temp).exp() {
            pos_aa = next_aa;
            cur = next;
            cur_score = next_score;
            archive.push(cur.clone());
        }
    }
    archive
}

#[cfg(test)]
fn generate_stage1_abcdef(
    layout: &AbcdefLayout,
    surrogate: &PairSurrogateModel,
    config: &AbcdefWorkflowConfig,
    split_orient: BcSplitOrient,
    rng: &mut ChaCha8Rng,
) -> Vec<(Vec<usize>, f64, f64, f64)> {
    generate_stage1_abcdef_with_role(layout, surrogate, config, config.role_mode, split_orient, rng)
}

fn score_single_chain_3d<F: ForceField + ?Sized>(
    seq: &Sequence,
    params: &HelixParams,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<f64, OligomerError> {
    let bb = seq.as_poly_ala(true);
    let chain = crate::geometry::build_beta_helix(&bb, params, 'A')
        .map_err(|e| OligomerError::Evaluation(e.to_string()))?;
    let st = pack_chain_to_structure(&chain, seq, daspr_cfg)?;
    Ok(internal_energy(&st, ff, energy_opts).total)
}

struct AbcdefSeed {
    layout: AbcdefLayout,
    role_mode_label: String,
    split_orient: BcSplitOrient,
    seq_with_caps: String,
    seq_a_str: String,
    seq_b_str: String,
    a_core: String,
    b_core: String,
    c_core: String,
    d_core: String,
    e_polar: String,
    f_polar: String,
    aromatic_count: usize,
    net_q: i32,
    e_r: f64,
    e_l: f64,
    hand_gap: f64,
    e_mono_a: f64,
    e_mono_b: f64,
}

pub(crate) fn r_min_safe_for_sym(symmetry: Symmetry, params: &HelixParams) -> f64 {
    let r_min_minor = 0.5 * (params.radius_l + params.radius_d);
    let m = match symmetry {
        Symmetry::Cn(n) => n,
        Symmetry::Dn(n) => 2 * n,
        Symmetry::None => 2,
    };
    if m <= 2 {
        r_min_minor + 2.1
    } else {
        (r_min_minor + 2.0) / (std::f64::consts::PI / (m as f64)).sin()
    }
}

fn run_ab_heterodimer_de<F: ForceField + ?Sized>(
    seed: &AbcdefSeed,
    cand_id: usize,
    config: &AbcdefWorkflowConfig,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<AbcdefDimerEval, OligomerError> {
    let r0 = estimated_major_radius_for_sym(Symmetry::Cn(2), &config.target_params);
    let r_min_safe = r_min_safe_for_sym(Symmetry::Cn(2), &config.target_params);
    let phi_a0 = seed.layout.phi_face_a_inward_deg(&config.target_params);
    let phi_b0 = seed.layout.phi_face_b_inward_deg(&config.target_params);

    let make_ab_spec = |r: f64, p: f64, phi_a: f64, phi_b: f64, z_b: f64| BundleSpec {
        symmetry: Symmetry::None,
        keep_gly: true,
        pack: true,
        helices: vec![
            HelixPlacementParams {
                sequence: seed.seq_a_str.clone(),
                bundle_radius: r,
                pitch: Some(p),
                phi_c_alpha_deg: phi_a,
                azimuth_deg: Some(0.0),
                z_offset: 0.0,
                orientation: Orientation::Parallel,
                twist_mode: TwistMode::UncoupledLabFrame,
                minor_params: config.target_params.clone(),
                chain_id: Some('A'),
            },
            HelixPlacementParams {
                sequence: seed.seq_b_str.clone(),
                bundle_radius: r,
                pitch: Some(p),
                phi_c_alpha_deg: phi_b,
                azimuth_deg: Some(180.0),
                z_offset: z_b,
                orientation: Orientation::Parallel,
                twist_mode: TwistMode::UncoupledLabFrame,
                minor_params: config.target_params.clone(),
                chain_id: Some('B'),
            },
        ],
    };

    // Fast coarse 2D grid over close-packed symmetric antipodal (r, pitch)
    let radii = [
        r_min_safe + 0.1,
        (r0 - 0.1).max(r_min_safe + 0.4),
        (r0 + 0.6).max(r_min_safe + 0.8),
        (r0 + 1.4).max(r_min_safe + 1.4),
    ];
    let pitches = [-140.0, -320.0, 900.0, 260.0];
    let mut best_coarse = (r0.max(r_min_safe + 0.6), -140.0, f64::INFINITY);
    for &r in &radii {
        for &p in &pitches {
            let spec = make_ab_spec(r, p, phi_a0, phi_b0, 0.0);
            if let Ok(bundle) = build_bundle(&spec) {
                if bundle.min_interchain_ca_distance().is_some_and(|d| d < 3.8) {
                    continue;
                }
                if let Ok(seqs) = bundle_target_sequences(&spec)
                    && let Ok(st) = pack_bundle_to_structure(&bundle, &seqs, daspr_cfg)
                {
                    let e = evaluate_bundle(&st, ff, energy_opts).internal.total;
                    if e < best_coarse.2 {
                        best_coarse = (r, p, e);
                    }
                }
            }
        }
    }

    let r_half = (best_coarse.0 - r_min_safe).clamp(0.2, 1.4);
    let pitch_half = if best_coarse.1.abs() > 450.0 { 450.0 } else { 150.0 };
    let descriptors = vec![
        ParamDescriptor {
            label: "bundle_radius".to_string(),
            mean: best_coarse.0,
            half_range: r_half,
        },
        ParamDescriptor {
            label: "pitch".to_string(),
            mean: best_coarse.1,
            half_range: pitch_half,
        },
        ParamDescriptor {
            label: "phi_a_deg".to_string(),
            mean: phi_a0,
            half_range: 35.0,
        },
        ParamDescriptor {
            label: "phi_b_deg".to_string(),
            mean: phi_b0,
            half_range: 35.0,
        },
        ParamDescriptor {
            label: "z_offset_b".to_string(),
            mean: 0.0,
            half_range: 2.0,
        },
    ];
    let de_cfg = DeConfig {
        pop_size: config.dimer_de_pop,
        generations: config.dimer_de_gens,
        cxpb: 0.7,
        diff_weight: 0.5,
        neighbours: None,
        seed: config.seed ^ (cand_id as u64 * 193),
        threads: None,
        store_history: false,
        early_stop_patience: config.early_stop_patience,
        ..DeConfig::default()
    };

    let decode_vals = |norm: &[f64]| -> (f64, f64, f64, f64, f64) {
        (
            descriptors[0].mean + norm[0] * descriptors[0].half_range,
            descriptors[1].mean + norm[1] * descriptors[1].half_range,
            descriptors[2].mean + norm[2] * descriptors[2].half_range,
            descriptors[3].mean + norm[3] * descriptors[3].half_range,
            descriptors[4].mean + norm[4] * descriptors[4].half_range,
        )
    };

    let de_res = differential_evolution(descriptors.len(), &descriptors, &de_cfg, |norm| {
        let (r, p, pha, phb, zb) = decode_vals(norm);
        let spec = make_ab_spec(r, p, pha, phb, zb);
        let Ok(bundle) = build_bundle(&spec) else {
            return 1.0e9;
        };
        if bundle.min_interchain_ca_distance().is_some_and(|d| d < 3.8) {
            return 1.0e9;
        }
        let Ok(seqs) = bundle_target_sequences(&spec) else {
            return 1.0e9;
        };
        let Ok(st) = pack_bundle_to_structure(&bundle, &seqs, daspr_cfg) else {
            return 1.0e9;
        };
        evaluate_bundle(&st, ff, energy_opts).internal.total
    })
    .map_err(|e| OligomerError::Evaluation(e.to_string()))?;

    if !de_res.best_energy.is_finite() || de_res.best_energy >= 1.0e8 {
        return Err(OligomerError::Evaluation(format!(
            "no clash-free AB heterodimer pose found for candidate #{cand_id}"
        )));
    }

    let (opt_r, opt_p, opt_pha, opt_phb, opt_zb) = decode_vals(&de_res.best_norm);
    let best_spec = make_ab_spec(opt_r, opt_p, opt_pha, opt_phb, opt_zb);
    let bundle = build_bundle(&best_spec).map_err(|e| OligomerError::Evaluation(e.to_string()))?;
    let seqs =
        bundle_target_sequences(&best_spec).map_err(|e| OligomerError::Evaluation(e.to_string()))?;
    let st = pack_bundle_to_structure(&bundle, &seqs, daspr_cfg)
        .map_err(|e| OligomerError::Evaluation(e.to_string()))?;
    let packed = scored_structure_to_pdb_string(&st);
    let rep = evaluate_bundle(&st, ff, energy_opts);
    let sasa: SasaReport = compute_buried_sasa(&st, ff, 1.4, 92);

    let log = &de_res.logbook;
    let tail_drop_per_chain = if log.len() >= 2 {
        let w = log.len().min(3);
        (log[log.len() - w].min - log[log.len() - 1].min).max(0.0) / 2.0
    } else {
        0.0
    };
    let still_min = tail_drop_per_chain > config.tail_drop_tol_per_chain;

    let min_ca = measure_min_ca_distance(&best_spec);
    let mono_ref = 0.5 * (seed.e_mono_a + seed.e_mono_b);
    let e_per_chain = rep.internal.total / 2.0;

    Ok(AbcdefDimerEval {
        candidate_id: cand_id,
        dimer_kind: "AB_het".to_string(),
        opt_radius: opt_r,
        opt_pitch: opt_p,
        opt_phi_a_deg: opt_pha,
        opt_phi_b_deg: opt_phb,
        opt_z_offset: opt_zb,
        min_interchain_ca_dist: min_ca,
        e_bundle_internal: rep.internal.total,
        e_per_chain,
        de_assoc_per_chain: e_per_chain - mono_ref,
        e_inter_per_chain: rep.interaction.total / 2.0,
        buried_total_sasa_per_chain: sasa.buried_total_per_chain,
        buried_sc_hydro_sasa_per_chain: sasa.buried_sc_hydro_per_chain,
        buried_sc_hydro_fraction: sasa.buried_sc_hydro_fraction,
        still_minimizing: still_min,
        tail_drop_per_chain,
        best_pdb: packed,
    })
}

fn run_homotypic_dimer_de<F: ForceField + ?Sized>(
    seed: &AbcdefSeed,
    cand_id: usize,
    is_a: bool,
    config: &AbcdefWorkflowConfig,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<AbcdefDimerEval, OligomerError> {
    let seq_str = if is_a {
        &seed.seq_a_str
    } else {
        &seed.seq_b_str
    };
    let phi0 = if is_a {
        seed.layout.phi_face_a_inward_deg(&config.target_params)
    } else {
        seed.layout.phi_face_b_inward_deg(&config.target_params)
    };
    let mono_e = if is_a { seed.e_mono_a } else { seed.e_mono_b };
    let label = if is_a { "AA_hom" } else { "BB_hom" };

    let r0 = estimated_major_radius_for_sym(Symmetry::Cn(2), &config.target_params);
    let r_min_safe = r_min_safe_for_sym(Symmetry::Cn(2), &config.target_params);
    let r_center = (r0 + 0.6).max(r_min_safe + 0.8);
    let r_half = (r_center - r_min_safe).clamp(0.4, 1.4);

    let opt_spec = OptimizeSpec {
        symmetry: Symmetry::Cn(2),
        objective: OptObjective::Internal,
        keep_gly: true,
        de: DeConfig {
            pop_size: config.dimer_de_pop,
            generations: config.dimer_de_gens,
            cxpb: 0.7,
            diff_weight: 0.5,
            neighbours: None,
            seed: config.seed ^ ((cand_id as u64 * 257) + usize::from(!is_a) as u64),
            threads: None,
            store_history: false,
            early_stop_patience: config.early_stop_patience,
            ..DeConfig::default()
        },
        helices: vec![OptHelixSpec {
            sequence: seq_str.clone(),
            bundle_radius: ParamValue::dynamic(r_center, r_half),
            pitch: Some(ParamValue::dynamic(-140.0, 450.0)),
            phi_c_alpha_deg: ParamValue::dynamic(phi0, 35.0),
            azimuth_deg: None,
            z_offset: ParamValue::fixed(0.0),
            residues_per_turn: None,
            orientation: Orientation::Parallel,
            twist_mode: TwistMode::UncoupledLabFrame,
            minor_params: config.target_params.clone(),
            chain_id: None,
        }],
        ..OptimizeSpec::default()
    };

    let opt_res = optimize_bundle(&opt_spec, ff, energy_opts, daspr_cfg)
        .map_err(|e| OligomerError::Evaluation(e.to_string()))?;
    let conv = opt_res.convergence_diagnostics(
        2,
        3,
        config.tail_drop_tol_per_chain,
        config.last_drop_tol_per_chain,
    );
    let st = ScoredStructure::from_pdb_str(&opt_res.best_pdb)
        .map_err(|e| OligomerError::Evaluation(e.to_string()))?;
    let sasa = compute_buried_sasa(&st, ff, 1.4, 92);
    let h0 = &opt_res.best_spec.helices[0];
    let min_ca = measure_min_ca_distance(&opt_res.best_spec);
    let e_int = opt_res.best_energy.internal.total;
    let e_per_chain = e_int / 2.0;

    Ok(AbcdefDimerEval {
        candidate_id: cand_id,
        dimer_kind: label.to_string(),
        opt_radius: h0.bundle_radius,
        opt_pitch: h0.pitch.unwrap_or(0.0),
        opt_phi_a_deg: if is_a { h0.phi_c_alpha_deg } else { 0.0 },
        opt_phi_b_deg: if is_a { 0.0 } else { h0.phi_c_alpha_deg },
        opt_z_offset: h0.z_offset,
        min_interchain_ca_dist: min_ca,
        e_bundle_internal: e_int,
        e_per_chain,
        de_assoc_per_chain: e_per_chain - mono_e,
        e_inter_per_chain: opt_res.best_energy.interaction.total / 2.0,
        buried_total_sasa_per_chain: sasa.buried_total_per_chain,
        buried_sc_hydro_sasa_per_chain: sasa.buried_sc_hydro_per_chain,
        buried_sc_hydro_fraction: sasa.buried_sc_hydro_fraction,
        still_minimizing: conv.still_minimizing,
        tail_drop_per_chain: conv.tail_drop_per_chain,
        best_pdb: opt_res.best_pdb,
    })
}

#[derive(Serialize, Deserialize)]
struct AbcdefDimerCkpt {
    seq_with_caps: String,
    ab: AbcdefDimerEval,
    aa: AbcdefDimerEval,
    bb: AbcdefDimerEval,
}

fn run_abcdef_inner<F: ForceField + ?Sized>(
    config: &AbcdefWorkflowConfig,
    surrogate: &PairSurrogateModel,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<AbcdefWorkflowReport, OligomerError> {
    let layout = AbcdefLayout::build(config.length)?;

    // Stage 1: Diverse `abcdef` SA search across restarts (supports SmallAdSplitBc, AliphaticAdClassic, or Both)
    let mut sa_samples: Vec<(AbcdefRoleMode, BcSplitOrient, Vec<usize>, f64, f64, f64)> = (0
        ..config.sa_restarts)
        .into_par_iter()
        .flat_map(|r_idx| {
            let (eff_role, orient) = match config.role_mode {
                AbcdefRoleMode::SmallAdSplitBc => (
                    AbcdefRoleMode::SmallAdSplitBc,
                    if r_idx % 2 == 0 {
                        BcSplitOrient::AromBAliphC
                    } else {
                        BcSplitOrient::AliphBAromC
                    },
                ),
                AbcdefRoleMode::AliphaticAdClassic => (
                    AbcdefRoleMode::AliphaticAdClassic,
                    BcSplitOrient::AromBAliphC,
                ),
                AbcdefRoleMode::Both => match r_idx % 3 {
                    0 => (AbcdefRoleMode::SmallAdSplitBc, BcSplitOrient::AromBAliphC),
                    1 => (AbcdefRoleMode::SmallAdSplitBc, BcSplitOrient::AliphBAromC),
                    _ => (
                        AbcdefRoleMode::AliphaticAdClassic,
                        BcSplitOrient::AromBAliphC,
                    ),
                },
            };
            let seed = config.seed
                ^ ((r_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            generate_stage1_abcdef_with_role(&layout, surrogate, config, eff_role, orient, &mut rng)
                .into_iter()
                .map(|(ix, st, sg, asym)| (eff_role, orient, ix, st, sg, asym))
                .collect::<Vec<_>>()
        })
        .collect();

    sa_samples.sort_by(|a, b| {
        let sa = a.3 - config.monomer_specificity_weight * a.4 - 1.5 * a.5;
        let sb = b.3 - config.monomer_specificity_weight * b.4 - 1.5 * b.5;
        sa.total_cmp(&sb).then_with(|| a.2.cmp(&b.2))
    });

    // Deduplicate and apply pre-3D diversity filter across role/orientation subclasses
    let mut seen = HashSet::new();
    let mut deduped: Vec<(AbcdefRoleMode, BcSplitOrient, String, Vec<usize>)> = Vec::new();
    for (eff_role, orient, idx, _, _, _) in sa_samples {
        if seen.insert(idx.clone()) {
            let seq_core = indices_to_sequence(&idx, config.n_cap, config.c_cap).to_daspr_string();
            deduped.push((eff_role, orient, seq_core, idx));
        }
    }
    let target_stage2 = config.dimer_pool_size * 2;
    let pre_div = DiversityConfig {
        max_seq_identity: (config.max_seq_identity + 0.05).min(0.92),
        require_distinct_interface: true,
        min_per_stratum: (target_stage2 / 4).max(1),
    };
    let unique_entries: Vec<(AbcdefRoleMode, BcSplitOrient, Vec<usize>)> = select_diverse_top_n(
        deduped,
        target_stage2,
        &pre_div,
        |x| &x.2,
        |x| {
            format!(
                "{}+{}+{}+{}",
                format_sector_codes(&layout.a_indices, &x.3),
                format_sector_codes(&layout.b_indices, &x.3),
                format_sector_codes(&layout.c_indices, &x.3),
                format_sector_codes(&layout.d_indices, &x.3),
            )
        },
        |x| {
            let o = match x.1 {
                BcSplitOrient::AromBAliphC => "ab",
                BcSplitOrient::AliphBAromC => "ba",
            };
            format!("{}_{}", x.0.label(), o)
        },
    )
    .into_iter()
    .map(|(r, o, _, ix)| (r, o, ix))
    .collect();

    if unique_entries.is_empty() {
        return Err(OligomerError::Evaluation(
            "Stage 1 produced zero valid abcdef monomer sequences".to_string(),
        ));
    }

    // Stage 2: Parallel 3D scoring of unmasked (R & L) + masked (H_A, H_B) monomers
    let decoy_params = config.target_params.mirror_enantiomer();
    let mut seeds: Vec<AbcdefSeed> = unique_entries
        .into_par_iter()
        .filter_map(|(eff_role, split_orient, indices)| {
            let seq = indices_to_sequence(&indices, config.n_cap, config.c_cap);
            let idx_a = layout.mask_for_interface_a(&indices);
            let idx_b = layout.mask_for_interface_b(&indices);
            let seq_a = indices_to_sequence(&idx_a, config.n_cap, config.c_cap);
            let seq_b = indices_to_sequence(&idx_b, config.n_cap, config.c_cap);

            let (e_r, e_l) = score_monomer_right_left_3d(
                &seq,
                &config.target_params,
                &decoy_params,
                ff,
                energy_opts,
                daspr_cfg,
            )
            .ok()?;
            let e_ma = score_single_chain_3d(&seq_a, &config.target_params, ff, energy_opts, daspr_cfg)
                .ok()?;
            let e_mb = score_single_chain_3d(&seq_b, &config.target_params, ff, energy_opts, daspr_cfg)
                .ok()?;

            let mode_str = match (eff_role, split_orient) {
                (AbcdefRoleMode::SmallAdSplitBc | AbcdefRoleMode::Both, BcSplitOrient::AromBAliphC) => {
                    "ast_aromB_aliphC"
                }
                (AbcdefRoleMode::SmallAdSplitBc | AbcdefRoleMode::Both, BcSplitOrient::AliphBAromC) => {
                    "ast_aliphB_aromC"
                }
                (AbcdefRoleMode::AliphaticAdClassic, _) => "ilv_classic",
            };

            Some(AbcdefSeed {
                layout: layout.clone(),
                role_mode_label: mode_str.to_string(),
                split_orient,
                seq_with_caps: format_capped_sequence(&seq),
                seq_a_str: format_capped_sequence(&seq_a),
                seq_b_str: format_capped_sequence(&seq_b),
                a_core: format_sector_codes(&layout.a_indices, &indices),
                b_core: format_sector_codes(&layout.b_indices, &indices),
                c_core: format_sector_codes(&layout.c_indices, &indices),
                d_core: format_sector_codes(&layout.d_indices, &indices),
                e_polar: format_sector_codes(&layout.e_indices, &indices),
                f_polar: format_sector_codes(&layout.f_indices, &indices),
                aromatic_count: count_aromatics(&indices),
                net_q: net_charge_of(&indices),
                e_r,
                e_l,
                hand_gap: e_l - e_r,
                e_mono_a: e_ma,
                e_mono_b: e_mb,
            })
        })
        .collect();

    if seeds.is_empty() {
        return Err(OligomerError::Evaluation(
            "failed to evaluate any abcdef monomers in 3D".to_string(),
        ));
    }

    seeds.sort_by(|a, b| {
        let ga = a.hand_gap >= config.min_monomer_hand_gap;
        let gb = b.hand_gap >= config.min_monomer_hand_gap;
        gb.cmp(&ga)
            .then_with(|| {
                let sa = a.e_r - config.monomer_specificity_weight * a.hand_gap;
                let sb = b.e_r - config.monomer_specificity_weight * b.hand_gap;
                sa.total_cmp(&sb)
            })
            .then_with(|| a.seq_with_caps.cmp(&b.seq_with_caps))
    });
    let stage2_div = DiversityConfig {
        max_seq_identity: config.max_seq_identity,
        require_distinct_interface: true,
        min_per_stratum: (config.dimer_pool_size / 4).max(1),
    };
    seeds = select_diverse_top_n(
        seeds,
        config.dimer_pool_size,
        &stage2_div,
        |s| &s.seq_with_caps,
        |s| format!("{}+{}+{}+{}", s.a_core, s.b_core, s.c_core, s.d_core),
        |s| s.role_mode_label.clone(),
    );

    let store = match &config.checkpoint_dir {
        Some(dir) => Some(
            CheckpointStore::open(dir)
                .map_err(|e| OligomerError::Evaluation(format!("checkpoint open failed: {e}")))?,
        ),
        None => None,
    };
    let shard_tag = config
        .shard
        .map_or_else(|| "all".to_string(), |s| s.file_tag());
    let dimer_ckpt_file = format!("stage3a_dimers_{shard_tag}.jsonl");
    let olig_ckpt_file = format!("stage3b_abcdef_{shard_tag}.jsonl");

    let mut resumed_dimers: HashMap<String, AbcdefDimerCkpt> = HashMap::new();
    let mut resumed_olig: HashMap<(String, String), AbcdefOligomerEval> = HashMap::new();
    if config.resume
        && let Some(st) = &store
    {
        for rec in st
            .read_jsonl::<AbcdefDimerCkpt>(&dimer_ckpt_file)
            .map_err(|e| OligomerError::Evaluation(e.to_string()))?
        {
            resumed_dimers.insert(rec.seq_with_caps.clone(), rec);
        }
        for rec in st
            .read_jsonl::<AbcdefOligomerEval>(&olig_ckpt_file)
            .map_err(|e| OligomerError::Evaluation(e.to_string()))?
        {
            resumed_olig.insert((rec.sequence_with_caps.clone(), rec.state_label.clone()), rec);
        }
    }

    // Stage 3A: Flat-parallel `Ser`-masked AB_het / AA_hom / BB_hom dimer screen + SASA
    #[derive(Clone, Copy)]
    enum DimerJobKind {
        Ab,
        Aa,
        Bb,
    }
    let mut dimer_jobs = Vec::with_capacity(seeds.len() * 3);
    let mut dimer_evals_out = Vec::with_capacity(seeds.len() * 3);
    let mut dimers_by_cand: HashMap<usize, (AbcdefDimerEval, AbcdefDimerEval, AbcdefDimerEval)> =
        HashMap::new();

    for (ci, seed) in seeds.iter().enumerate() {
        let cand_id = ci + 1;
        if let Some(sh) = config.shard
            && !sh.contains(cand_id)
        {
            continue;
        }
        if let Some(prev) = resumed_dimers.get(&seed.seq_with_caps) {
            let mut ab = prev.ab.clone();
            let mut aa = prev.aa.clone();
            let mut bb = prev.bb.clone();
            ab.candidate_id = cand_id;
            aa.candidate_id = cand_id;
            bb.candidate_id = cand_id;
            dimer_evals_out.push(ab.clone());
            dimer_evals_out.push(aa.clone());
            dimer_evals_out.push(bb.clone());
            dimers_by_cand.insert(ci, (ab, aa, bb));
            continue;
        }
        dimer_jobs.push((ci, seed, DimerJobKind::Ab));
        dimer_jobs.push((ci, seed, DimerJobKind::Aa));
        dimer_jobs.push((ci, seed, DimerJobKind::Bb));
    }

    let dimer_res: Vec<(usize, Option<AbcdefDimerEval>)> = dimer_jobs
        .into_par_iter()
        .map(|(ci, seed, kind)| {
            let res = match kind {
                DimerJobKind::Ab => {
                    run_ab_heterodimer_de(seed, ci + 1, config, ff, energy_opts, daspr_cfg)
                }
                DimerJobKind::Aa => {
                    run_homotypic_dimer_de(seed, ci + 1, true, config, ff, energy_opts, daspr_cfg)
                }
                DimerJobKind::Bb => {
                    run_homotypic_dimer_de(seed, ci + 1, false, config, ff, energy_opts, daspr_cfg)
                }
            };
            match res {
                Ok(ev) => (ci, Some(ev)),
                Err(err) => {
                    eprintln!(
                        "warning: skipping candidate #{:02} dimer evaluation ({err})",
                        ci + 1
                    );
                    (ci, None)
                }
            }
        })
        .collect();

    let mut grouped: HashMap<usize, Vec<AbcdefDimerEval>> = HashMap::new();
    for (ci, ev_opt) in dimer_res {
        if let Some(ev) = ev_opt {
            grouped.entry(ci).or_default().push(ev);
        }
    }
    for (ci, list) in grouped {
        if let (Some(ab), Some(aa), Some(bb)) = (
            list.iter().find(|d| d.dimer_kind == "AB_het").cloned(),
            list.iter().find(|d| d.dimer_kind == "AA_hom").cloned(),
            list.iter().find(|d| d.dimer_kind == "BB_hom").cloned(),
        ) {
            if let Some(st) = &store {
                let _ = st.append_jsonl(
                    &dimer_ckpt_file,
                    &AbcdefDimerCkpt {
                        seq_with_caps: seeds[ci].seq_with_caps.clone(),
                        ab: ab.clone(),
                        aa: aa.clone(),
                        bb: bb.clone(),
                    },
                );
            }
            dimer_evals_out.push(ab.clone());
            dimer_evals_out.push(aa.clone());
            dimer_evals_out.push(bb.clone());
            dimers_by_cand.insert(ci, (ab, aa, bb));
        }
    }
    if dimers_by_cand.is_empty() && config.shard.is_none() {
        return Err(OligomerError::Evaluation(
            "all Stage-3A Ser-masked dimer candidates failed packing".to_string(),
        ));
    }

    // Rank Stage-3A candidates: handedness gate -> tight contact -> SASA gate -> AB selectivity + SASA objective
    let mut rank_idx: Vec<usize> = dimers_by_cand.keys().copied().collect();
    rank_idx.sort_by(|&i, &j| {
        let hi_ok = seeds[i].hand_gap >= config.min_monomer_hand_gap;
        let hj_ok = seeds[j].hand_gap >= config.min_monomer_hand_gap;
        let (abi, aai, bbi) = &dimers_by_cand[&i];
        let (abj, aaj, bbj) = &dimers_by_cand[&j];
        let contact_i = abi.min_interchain_ca_dist <= config.max_contact_ca_dist
            && abi.e_inter_per_chain < -2.0;
        let contact_j = abj.min_interchain_ca_dist <= config.max_contact_ca_dist
            && abj.e_inter_per_chain < -2.0;
        let si_ok = abi.buried_sc_hydro_sasa_per_chain >= config.min_ab_hydro_sasa;
        let sj_ok = abj.buried_sc_hydro_sasa_per_chain >= config.min_ab_hydro_sasa;
        let gap_i = aai.de_assoc_per_chain.min(bbi.de_assoc_per_chain) - abi.de_assoc_per_chain;
        let gap_j = aaj.de_assoc_per_chain.min(bbj.de_assoc_per_chain) - abj.de_assoc_per_chain;
        let obj_i = abi.de_assoc_per_chain
            - config.dimer_selectivity_weight * gap_i
            - config.sasa_weight * abi.buried_sc_hydro_sasa_per_chain;
        let obj_j = abj.de_assoc_per_chain
            - config.dimer_selectivity_weight * gap_j
            - config.sasa_weight * abj.buried_sc_hydro_sasa_per_chain;
        hj_ok
            .cmp(&hi_ok)
            .then_with(|| contact_j.cmp(&contact_i))
            .then_with(|| sj_ok.cmp(&si_ok))
            .then_with(|| obj_i.total_cmp(&obj_j))
            .then_with(|| i.cmp(&j))
    });

    // Guarantee both AromBAliphC and AliphBAromC get representation in promoted Stage-3B DE when available
    let mut promoted_vec = Vec::with_capacity(config.top_de);
    for orient in [BcSplitOrient::AromBAliphC, BcSplitOrient::AliphBAromC] {
        if promoted_vec.len() >= config.top_de {
            break;
        }
        if let Some(&idx) = rank_idx
            .iter()
            .find(|&&ci| !promoted_vec.contains(&ci) && seeds[ci].split_orient == orient)
        {
            promoted_vec.push(idx);
        }
    }
    for idx in rank_idx {
        if promoted_vec.len() >= config.top_de {
            break;
        }
        if !promoted_vec.contains(&idx) {
            promoted_vec.push(idx);
        }
    }
    let promoted_set: HashSet<usize> = promoted_vec.into_iter().collect();

    // Stage 3B: Full unmasked multi-state validation (`C2..C8, D2, D3`) with tight-packing radius bounds
    let phi_c6 = layout.phi_c6_bisector_inward_deg(&config.target_params);
    let r_min_minor = 0.5 * (config.target_params.radius_l + config.target_params.radius_d);
    let mut full_coarse_jobs = Vec::new();
    for &ci in &promoted_set {
        let seed = &seeds[ci];
        for (si, target) in config.states.iter().enumerate() {
            let m = target.num_chains();
            let r_min_safe = r_min_safe_for_sym(target.symmetry, &config.target_params);
            let radii = if m >= 5 {
                let r_tight = (r_min_minor + 2.2) / (std::f64::consts::PI / (m as f64)).sin();
                [
                    (r_tight - 1.2).max(r_min_safe + 0.1),
                    (r_tight - 0.3).max(r_min_safe + 0.4),
                    (r_tight + 0.6).max(r_min_safe + 0.8),
                    (r_tight + 1.6).max(r_min_safe + 1.2),
                ]
            } else {
                let r0 = estimated_major_radius_for_sym(target.symmetry, &config.target_params);
                [
                    (r0 - 1.2).max(r_min_safe + 0.1),
                    (r0 - 0.3).max(r_min_safe + 0.4),
                    (r0 + 0.6).max(r_min_safe + 0.8),
                    (r0 + 1.5).max(r_min_safe + 1.2),
                ]
            };
            for r in radii {
                for p in [-140.0, -320.0, 900.0, 260.0] {
                    full_coarse_jobs.push((ci, si, seed, target, r, p));
                }
            }
        }
    }

    type CoarseGridResult = ((usize, usize), Option<(f64, f64, f64)>);
    let full_coarse_raw: Vec<CoarseGridResult> = full_coarse_jobs
        .into_par_iter()
        .map(|(ci, si, seed, target, r, p)| {
            let eval = || -> Option<(f64, f64, f64)> {
                let spec = BundleSpec {
                    symmetry: target.symmetry,
                    keep_gly: true,
                    pack: true,
                    helices: vec![HelixPlacementParams {
                        sequence: seed.seq_with_caps.clone(),
                        bundle_radius: r,
                        pitch: Some(p),
                        phi_c_alpha_deg: phi_c6,
                        azimuth_deg: None,
                        z_offset: 0.0,
                        orientation: Orientation::Parallel,
                        twist_mode: TwistMode::UncoupledLabFrame,
                        minor_params: config.target_params.clone(),
                        chain_id: None,
                    }],
                };
                let bundle = build_bundle(&spec).ok()?;
                if bundle.min_interchain_ca_distance().is_some_and(|d| d < 3.8) {
                    return None;
                }
                let seqs = bundle_target_sequences(&spec).ok()?;
                let st = pack_bundle_to_structure(&bundle, &seqs, daspr_cfg).ok()?;
                let rep = evaluate_bundle(&st, ff, energy_opts);
                Some((r, p, rep.internal.total))
            };
            ((ci, si), eval())
        })
        .collect();

    let mut best_coarse: HashMap<(usize, usize), (f64, f64, f64)> = HashMap::new();
    for (key, res) in full_coarse_raw {
        if let Some((r, p, e)) = res {
            best_coarse
                .entry(key)
                .and_modify(|cur| {
                    if e < cur.2 {
                        *cur = (r, p, e);
                    }
                })
                .or_insert((r, p, e));
        }
    }

    let bc_1based: HashSet<usize> = layout
        .b_indices
        .iter()
        .chain(layout.c_indices.iter())
        .map(|&i| i + 1)
        .collect();
    let mut de_jobs = Vec::with_capacity(promoted_set.len() * config.states.len());
    for &ci in &promoted_set {
        for (si, target) in config.states.iter().enumerate() {
            de_jobs.push((ci, si, &seeds[ci], target));
        }
    }

    let de_raw: Vec<Option<(usize, AbcdefOligomerEval)>> = de_jobs
        .into_par_iter()
        .map(|(ci, si, seed, target)| {
            if let Some(prev) = resumed_olig.get(&(seed.seq_with_caps.clone(), target.label.clone())) {
                let mut ev = prev.clone();
                ev.candidate_id = ci + 1;
                return Some((ci, ev));
            }
            let cand_id = ci + 1;
            let (coarse_r, coarse_p, _) = best_coarse.get(&(ci, si)).copied().unwrap_or_else(|| {
                (
                    estimated_major_radius_for_sym(target.symmetry, &config.target_params),
                    -140.0,
                    f64::INFINITY,
                )
            });
            let r_min_safe = r_min_safe_for_sym(target.symmetry, &config.target_params);
            let coarse_r_safe = coarse_r.max(r_min_safe + 0.3);
            let r_half = if target.num_chains() >= 5 {
                (coarse_r_safe - r_min_safe).clamp(0.3, 2.0)
            } else {
                (coarse_r_safe - r_min_safe).clamp(0.3, 1.5)
            };
            let pitch_half = if coarse_p.abs() > 450.0 { 450.0 } else { 150.0 };
            let phi_half = if target.num_chains() == 2 && target.is_parallel() {
                180.0
            } else {
                45.0
            };
            let z_param = match target.symmetry {
                Symmetry::Dn(_) => ParamValue::dynamic(0.0, 3.0),
                _ => ParamValue::fixed(0.0),
            };

            let opt_spec = OptimizeSpec {
                symmetry: target.symmetry,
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
                    phi_c_alpha_deg: ParamValue::dynamic(phi_c6, phi_half),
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
                        "warning: skipping cand #{cand_id:02} state {} DE ({err})",
                        target.label
                    );
                    return None;
                }
            };
            let m_chains = target.num_chains();
            let conv: ConvergenceStats = opt_res.convergence_diagnostics(
                m_chains,
                3,
                config.tail_drop_tol_per_chain,
                config.last_drop_tol_per_chain,
            );
            let st = ScoredStructure::from_pdb_str(&opt_res.best_pdb).ok()?;
            let sasa = compute_buried_sasa(&st, ff, 1.4, 92);
            let (min_pore_diam, _) = measure_pore_diameter_angstrom(&opt_res.best_pdb, &bc_1based);
            let h0 = &opt_res.best_spec.helices[0];
            let e_int = opt_res.best_energy.internal.total;
            let e_per_chain = e_int / (m_chains as f64);

            let ev = AbcdefOligomerEval {
                candidate_id: cand_id,
                sequence_with_caps: seed.seq_with_caps.clone(),
                state_label: target.label.clone(),
                num_chains: m_chains,
                is_parallel: target.is_parallel(),
                coarse_best_radius: coarse_r,
                coarse_best_pitch: coarse_p,
                opt_radius: h0.bundle_radius,
                opt_pitch: h0.pitch.unwrap_or(0.0),
                opt_phi_c_alpha_deg: h0.phi_c_alpha_deg,
                opt_z_offset: h0.z_offset,
                min_interchain_ca_dist: measure_min_ca_distance(&opt_res.best_spec),
                min_pore_diameter_a: if min_pore_diam.is_finite() { min_pore_diam } else { 0.0 },
                buried_total_sasa_per_chain: sasa.buried_total_per_chain,
                buried_sc_hydro_sasa_per_chain: sasa.buried_sc_hydro_per_chain,
                buried_sc_hydro_fraction: sasa.buried_sc_hydro_fraction,
                e_bundle_internal: e_int,
                e_per_chain,
                de_assoc_per_chain: e_per_chain - seed.e_r,
                e_inter_per_chain: opt_res.best_energy.interaction.total / (m_chains as f64),
                still_minimizing: conv.still_minimizing,
                tail_drop_per_chain: conv.tail_drop_per_chain,
                last_gen_drop_per_chain: conv.last_gen_drop_per_chain,
                final_pop_std_per_chain: conv.final_pop_std_per_chain,
                boundary_hits: conv.boundary_hits,
                best_pdb: opt_res.best_pdb,
            };
            if let Some(st) = &store {
                let _ = st.append_jsonl(&olig_ckpt_file, &ev);
            }
            Some((ci, ev))
        })
        .collect();

    let mut de_evals_out = Vec::with_capacity(promoted_set.len() * config.states.len());
    let mut de_by_cand: HashMap<usize, Vec<AbcdefOligomerEval>> = HashMap::new();
    for (ci, ev) in de_raw.into_iter().flatten() {
        de_evals_out.push(ev.clone());
        de_by_cand.entry(ci).or_default().push(ev);
    }

    let target_label = if config.min_target_chains == config.max_target_chains {
        format!("C{}", config.min_target_chains)
    } else {
        format!("C{}-C{}", config.min_target_chains, config.max_target_chains)
    };
    let mut monomers_out = Vec::with_capacity(seeds.len());
    for (ci, seed) in seeds.iter().enumerate() {
        let Some((ab, aa, bb)) = dimers_by_cand.get(&ci) else {
            continue;
        };
        let homo_e = aa.de_assoc_per_chain.min(bb.de_assoc_per_chain);
        let ab_gap = homo_e - ab.de_assoc_per_chain;
        let homo_sasa = aa
            .buried_sc_hydro_sasa_per_chain
            .max(bb.buried_sc_hydro_sasa_per_chain);
        let sasa_adv = ab.buried_sc_hydro_sasa_per_chain - homo_sasa;
        let sasa_ok = ab.buried_sc_hydro_sasa_per_chain >= config.min_ab_hydro_sasa;

        let (best_st, best_as, best_high_st, tgt_as, comp_gap, tgt_sasa, pore_d, min_ca_d, promoted) =
            if let Some(evals) = de_by_cand.get(&ci) {
                let best_all = evals
                    .iter()
                    .min_by(|x, y| x.de_assoc_per_chain.total_cmp(&y.de_assoc_per_chain))
                    .expect("non-empty DE results");
                let is_target_band = |e: &&AbcdefOligomerEval| {
                    e.is_parallel
                        && (config.min_target_chains..=config.max_target_chains)
                            .contains(&e.num_chains)
                };
                let best_high = evals
                    .iter()
                    .filter(|e| {
                        is_target_band(e)
                            && e.min_interchain_ca_dist <= config.max_contact_ca_dist
                            && e.e_inter_per_chain < -2.0
                    })
                    .min_by(|x, y| x.de_assoc_per_chain.total_cmp(&y.de_assoc_per_chain))
                    .or_else(|| {
                        evals
                            .iter()
                            .filter(is_target_band)
                            .min_by(|x, y| x.de_assoc_per_chain.total_cmp(&y.de_assoc_per_chain))
                    });
                let high_label = best_high.map_or_else(|| "none".to_string(), |e| e.state_label.clone());
                let t_assoc = best_high.map_or(f64::NAN, |e| e.de_assoc_per_chain);
                let t_sasa = best_high.map_or(f64::NAN, |e| e.buried_sc_hydro_sasa_per_chain);
                let pore = best_high.map_or(f64::NAN, |e| e.min_pore_diameter_a);
                let min_ca = best_high.map_or(f64::NAN, |e| e.min_interchain_ca_dist);
                // Specificity vs ALL competitors outside target stoichiometry band (including C2..C4, C8, D2, D3)
                let best_low = evals
                    .iter()
                    .filter(|e| {
                        !e.is_parallel
                            || e.num_chains < config.min_target_chains
                            || e.num_chains > config.max_target_chains
                    })
                    .map(|e| e.de_assoc_per_chain)
                    .fold(f64::INFINITY, f64::min);
                let c_gap = if best_low.is_finite() && t_assoc.is_finite() {
                    best_low - t_assoc
                } else {
                    0.0
                };
                (
                    best_all.state_label.clone(),
                    best_all.de_assoc_per_chain,
                    high_label,
                    t_assoc,
                    c_gap,
                    t_sasa,
                    pore,
                    min_ca,
                    true,
                )
            } else {
                (
                    "dimer_only".to_string(),
                    f64::NAN,
                    "none".to_string(),
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    false,
                )
            };

        monomers_out.push(AbcdefMonomerCandidate {
            candidate_id: ci + 1,
            sequence_with_caps: seed.seq_with_caps.clone(),
            sequence_a_masked: seed.seq_a_str.clone(),
            sequence_b_masked: seed.seq_b_str.clone(),
            role_mode: seed.role_mode_label.clone(),
            a_core: seed.a_core.clone(),
            b_core: seed.b_core.clone(),
            c_core: seed.c_core.clone(),
            d_core: seed.d_core.clone(),
            e_polar: seed.e_polar.clone(),
            f_polar: seed.f_polar.clone(),
            aromatic_count: seed.aromatic_count,
            net_charge: seed.net_q,
            e_3d_right: seed.e_r,
            e_3d_left_decoy: seed.e_l,
            e_3d_hand_gap: seed.hand_gap,
            e_mono_a_masked: seed.e_mono_a,
            e_mono_b_masked: seed.e_mono_b,
            passed_hand_gate: seed.hand_gap >= config.min_monomer_hand_gap,
            ab_het_de_assoc: ab.de_assoc_per_chain,
            aa_hom_de_assoc: aa.de_assoc_per_chain,
            bb_hom_de_assoc: bb.de_assoc_per_chain,
            ab_vs_aa_bb_gap: ab_gap,
            ab_buried_hydro_sasa: ab.buried_sc_hydro_sasa_per_chain,
            aa_buried_hydro_sasa: aa.buried_sc_hydro_sasa_per_chain,
            bb_buried_hydro_sasa: bb.buried_sc_hydro_sasa_per_chain,
            ab_hydro_sasa_advantage: sasa_adv,
            passed_ab_sasa_gate: sasa_ok,
            promoted_to_de: promoted,
            best_oligomer_state: best_st,
            best_assoc_per_chain: best_as,
            best_high_oligomer_state: best_high_st,
            target_assoc_per_chain: tgt_as,
            target_vs_competitors_gap: comp_gap,
            target_buried_hydro_sasa: tgt_sasa,
            target_pore_diameter_a: pore_d,
            target_min_ca_dist: min_ca_d,
        });
    }

    Ok(AbcdefWorkflowReport {
        target_state_label: target_label,
        monomers: monomers_out,
        dimer_evaluations: dimer_evals_out,
        de_evaluations: de_evals_out,
    })
}

/// Runs the `abcdef` two-interface parallel hexamer (`C6`) workflow with `Ser`-masked
/// heterodimer/homodimer triage and Shrake-Rupley buried hydrophobic SASA scoring.
pub fn design_abcdef_hexamers<F: ForceField + ?Sized>(
    config: &AbcdefWorkflowConfig,
    surrogate: Option<&PairSurrogateModel>,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<AbcdefWorkflowReport, OligomerError> {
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
        pool.install(|| run_abcdef_inner(config, model, ff, energy_opts, daspr_cfg))
    } else {
        run_abcdef_inner(config, model, ff, energy_opts, daspr_cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abcdef_layout_masks_interfaces_with_ser_and_aligns_faces() {
        let params = HelixParams::beta_6_3();
        let layout = AbcdefLayout::build(30).unwrap();
        assert_eq!(layout.a_indices, vec![0, 6, 12, 18, 24]);
        assert_eq!(layout.d_indices, vec![3, 9, 15, 21, 27]);

        // Angle between Interface A (a,b midpoint) and Interface B (c,d midpoint) ≈ 116.1 deg
        let phi_a = layout.phi_face_a_inward_deg(&params);
        let phi_b = layout.phi_face_b_inward_deg(&params);
        let mut diff = (phi_b - phi_a).abs() % 360.0;
        if diff > 180.0 {
            diff = 360.0 - diff;
        }
        assert!(
            (diff - 116.129).abs() < 1.0,
            "expected ~116.1 deg wedge between (a,b) and (c,d), got {diff}"
        );

        let model = crate::design::tests::synthetic_surrogate();
        let cfg = AbcdefWorkflowConfig {
            sa_steps: 250,
            max_aromatics: 2,
            ..AbcdefWorkflowConfig::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let out = generate_stage1_abcdef(
            &layout,
            &model,
            &cfg,
            BcSplitOrient::AromBAliphC,
            &mut rng,
        );
        assert!(!out.is_empty());
        let idx = &out.last().unwrap().0;
        assert!(validate_abcdef_indices(
            &layout,
            idx,
            &cfg,
            BcSplitOrient::AromBAliphC
        ));
        assert!((1..=2).contains(&count_aromatics(idx)));
        for &i in layout.a_indices.iter().chain(layout.d_indices.iter()) {
            assert!(SMALL_AD_RES.contains(&CHEM_GROUP_ORDER[idx[i]]));
        }
        for &i in &layout.c_indices {
            assert!(ALIPHATIC_SEAM.contains(&CHEM_GROUP_ORDER[idx[i]]));
        }
        let bc_set = bc_allowed_residues();
        for &i in &layout.b_indices {
            let aa = CHEM_GROUP_ORDER[idx[i]];
            assert!(bc_set.contains(&aa) && residue_formal_charge(aa) == 0);
        }
        let ma = layout.mask_for_interface_a(idx);
        let mb = layout.mask_for_interface_b(idx);
        for &i in layout.d_indices.iter().chain(layout.e_indices.iter()) {
            assert_eq!(CHEM_GROUP_ORDER[ma[i]], CanonicalResidue::Ser);
        }
        for &i in layout.f_indices.iter().chain(layout.a_indices.iter()) {
            assert_eq!(CHEM_GROUP_ORDER[mb[i]], CanonicalResidue::Ser);
        }
    }
}
