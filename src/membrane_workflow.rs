//! Transmembrane single-pass (`38..=48` residue) beta-helical oligomer (`C4–C7`) design workflow.
//!
//! Combines `AbcdefLayout` cylindrical sector mapping (`(a, d)` seams, `(b, c)` central hydrated
//! pore, `(e, f)` bilayer-exposed exterior) with axial zone partitioning (hydrophobic acyl core,
//! `Trp`/`Tyr` headgroup belt, optional positive-inside `Lys`/`Arg` aqueous caps), 3D monomer
//! right/left chiral gating, coarse multi-state screening, and implicit-bilayer Differential
//! Evolution refinement (`optimize_bundle_with_scorer`).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use rand::Rng;
use rand::SeedableRng;
use rand::seq::IndexedRandom;
use rand_chacha::ChaCha8Rng;
use rayon::ThreadPoolBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::abcdef::{AbcdefLayout, r_min_safe_for_sym};
use crate::bundle::{build_bundle, bundle_target_sequences};
use crate::checkpoint::{CheckpointStore, ShardSpec};
use crate::design::{PairSurrogateModel, residue_formal_charge};
use crate::diversity::{DiversityConfig, select_diverse_top_n};
use crate::energy::{EnergyOptions, ForceField, ScoredStructure};
use crate::membrane::{MembraneParams, evaluate_membrane_bundle, evaluate_membrane_monomer};
use crate::input::{
    BundleSpec, CCap, CanonicalResidue, Chirality, HelixParams, HelixPlacementParams, NCap,
    Orientation, Sequence, Symmetry, TwistMode,
};
use crate::oligomer::{
    OligomerError, SeamPattern, estimated_major_radius_for_sym, format_capped_sequence,
    indices_to_sequence, measure_min_ca_distance, net_charge_of, res_idx,
    score_monomer_right_left_3d,
};
use crate::optimization::{
    ConvergenceStats, DeConfig, OptHelixSpec, OptObjective, OptimizeSpec, ParamValue,
    optimize_bundle_with_scorer,
};
use crate::probe::{AnchorParity, CHEM_GROUP_ORDER, ProbeConfig, probe_pair_interactions};
use crate::sidechain::{DasprConfig, pack_bundle_to_structure, resolve_daspr_available};

const HYDROPHOBIC_CORE_RES: [CanonicalResidue; 6] = [
    CanonicalResidue::Leu,
    CanonicalResidue::Ile,
    CanonicalResidue::Val,
    CanonicalResidue::Phe,
    CanonicalResidue::Ala,
    CanonicalResidue::Met,
];

const INTERFACIAL_BELT_RES: [CanonicalResidue; 2] =
    [CanonicalResidue::Trp, CanonicalResidue::Tyr];

const POSITIVE_CAP_RES: [CanonicalResidue; 2] =
    [CanonicalResidue::Lys, CanonicalResidue::Arg];

const AQUEOUS_CAP_POLAR: [CanonicalResidue; 5] = [
    CanonicalResidue::Ser,
    CanonicalResidue::Thr,
    CanonicalResidue::Asn,
    CanonicalResidue::Gln,
    CanonicalResidue::Glu,
];

const STERIC_ZIPPER_AD: [CanonicalResidue; 7] = [
    CanonicalResidue::Gly,
    CanonicalResidue::Ala,
    CanonicalResidue::Ser,
    CanonicalResidue::Thr,
    CanonicalResidue::Val,
    CanonicalResidue::Ile,
    CanonicalResidue::Leu,
];

const POLAR_HBOND_AD: [CanonicalResidue; 4] = [
    CanonicalResidue::Ser,
    CanonicalResidue::Thr,
    CanonicalResidue::Asn,
    CanonicalResidue::Gln,
];

const NEUTRAL_PORE_BC: [CanonicalResidue; 5] = [
    CanonicalResidue::Ser,
    CanonicalResidue::Thr,
    CanonicalResidue::Asn,
    CanonicalResidue::Gln,
    CanonicalResidue::Tyr,
];

const ION_RING_SELECTIVITY_RES: [CanonicalResidue; 4] = [
    CanonicalResidue::Asp,
    CanonicalResidue::Glu,
    CanonicalResidue::Lys,
    CanonicalResidue::Arg,
];

/// Interhelical interface packing grammar for transmembrane oligomers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MembraneInterfaceGrammar {
    /// Small/aliphatic `(G/A/S/T/V/I/L)` steric packing seams along `(a, d)`.
    StericSmallZipper,
    /// Interhelical polar H-bonding `(S/T/N/Q)` seams along `(a, d)`.
    PolarHBondZipper,
}

impl MembraneInterfaceGrammar {
    /// Returns a short display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::StericSmallZipper => "steric_zipper",
            Self::PolarHBondZipper => "polar_hbond",
        }
    }
}

/// Central pore lumen chemistry for transmembrane oligomers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MembraneLumenGrammar {
    /// Neutral H-bonding polar pore (`Ser/Thr/Asn/Gln/Tyr`).
    NeutralPolarPore,
    /// Polar pore plus an ion-selectivity mid-plane acidic/basic ring (`Asp/Glu` or `Lys/Arg`).
    IonSelectivityPore,
}

impl MembraneLumenGrammar {
    /// Returns a short display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::NeutralPolarPore => "neutral_pore",
            Self::IonSelectivityPore => "ion_selectivity",
        }
    }
}

/// Axial depth zone for a transmembrane single-pass residue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxialZone {
    /// Hydrocarbon core ($|z| < 11.5\,\text{\AA}$).
    HydrophobicCore,
    /// Lipid headgroup / interfacial belt ($11.5 \le |z| \le 16.5\,\text{\AA}$).
    InterfacialBelt,
    /// Extramembrane aqueous cap ($|z| > 16.5\,\text{\AA}$).
    AqueousCap,
}

/// Transmembrane helix position mapping combining `abcdef` cylindrical sectors and axial depth zones.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneLayout {
    pub sectors: AbcdefLayout,
    pub zones: Vec<AxialZone>,
    pub core_z_limit_a: f64,
    pub belt_z_limit_a: f64,
}

impl MembraneLayout {
    /// Builds transmembrane zones and `abcdef` registers for `length` in `38..=48`.
    pub fn build(length: usize, params: &HelixParams) -> Result<Self, OligomerError> {
        if !(38..=48).contains(&length) {
            return Err(OligomerError::InvalidConfig(format!(
                "transmembrane length must be in 38..=48 (single-pass ~29-37 A), got {length}"
            )));
        }
        let sectors = AbcdefLayout::build(length)?;
        let mean_rise = 0.5 * (params.rise_ld + params.rise_dl);
        let mid = 0.5 * ((length as f64) - 1.0);
        let core_z_limit_a = 11.2;
        let belt_z_limit_a = 16.4;

        let mut zones = Vec::with_capacity(length);
        for i in 0..length {
            let abs_z = (((i as f64) - mid) * mean_rise).abs();
            // Ensure outermost 2 residues on shorter helices can carry cap/belt charges
            let zone = if abs_z > belt_z_limit_a {
                AxialZone::AqueousCap
            } else if abs_z >= core_z_limit_a || i <= 1 || i + 2 >= length {
                AxialZone::InterfacialBelt
            } else {
                AxialZone::HydrophobicCore
            };
            zones.push(zone);
        }

        Ok(Self {
            sectors,
            zones,
            core_z_limit_a,
            belt_z_limit_a,
        })
    }

    /// Returns `(b, c)` inward-facing orientation angle (`phi_c_alpha_deg`) for the central pore.
    pub fn phi_pore_inward_deg(&self, params: &HelixParams) -> f64 {
        self.sectors.phi_c6_bisector_inward_deg(params)
    }

    /// Indices of lipid-exposed `(e, f)` residues.
    pub fn exterior_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.sectors
            .e_indices
            .iter()
            .chain(self.sectors.f_indices.iter())
            .copied()
    }

    /// Indices of inter-chain `(a, d)` packing residues.
    pub fn seam_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.sectors
            .a_indices
            .iter()
            .chain(self.sectors.d_indices.iter())
            .copied()
    }

    /// Indices of central pore `(b, c)` residues (`1-based`).
    pub fn lumen_1based_set(&self) -> HashSet<usize> {
        self.sectors
            .b_indices
            .iter()
            .chain(self.sectors.c_indices.iter())
            .map(|&i| i + 1)
            .collect()
    }
}

/// Multi-state target specification for transmembrane screening (`C2..C8, D2, D3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MembraneOligomerTarget {
    pub label: String,
    pub symmetry: Symmetry,
}

impl MembraneOligomerTarget {
    /// Default 9-state transmembrane specificity panel (`C2..C8, D2, D3`).
    pub fn default_panel() -> Vec<Self> {
        vec![
            Self { label: "C2".into(), symmetry: Symmetry::Cn(2) },
            Self { label: "C3".into(), symmetry: Symmetry::Cn(3) },
            Self { label: "C4".into(), symmetry: Symmetry::Cn(4) },
            Self { label: "C5".into(), symmetry: Symmetry::Cn(5) },
            Self { label: "C6".into(), symmetry: Symmetry::Cn(6) },
            Self { label: "C7".into(), symmetry: Symmetry::Cn(7) },
            Self { label: "C8".into(), symmetry: Symmetry::Cn(8) },
            Self { label: "D2".into(), symmetry: Symmetry::Dn(2) },
            Self { label: "D3".into(), symmetry: Symmetry::Dn(3) },
        ]
    }

    /// Parses comma/space tokens like `C4`, `C5`, `D2`.
    pub fn parse(token: &str) -> Result<Self, OligomerError> {
        let up = token.trim().to_ascii_uppercase();
        if let Some(rest) = up.strip_prefix('C')
            && let Ok(n) = rest.parse::<usize>()
            && n >= 2
        {
            return Ok(Self {
                label: format!("C{n}"),
                symmetry: Symmetry::Cn(n),
            });
        }
        if let Some(rest) = up.strip_prefix('D')
            && let Ok(n) = rest.parse::<usize>()
            && n >= 1
        {
            return Ok(Self {
                label: format!("D{n}"),
                symmetry: Symmetry::Dn(n),
            });
        }
        Err(OligomerError::InvalidConfig(format!(
            "invalid membrane state target '{token}'"
        )))
    }

    pub fn num_chains(&self) -> usize {
        match self.symmetry {
            Symmetry::Cn(n) => n,
            Symmetry::Dn(n) => 2 * n,
            Symmetry::None => 1,
        }
    }

    pub fn is_parallel(&self) -> bool {
        matches!(self.symmetry, Symmetry::Cn(_))
    }
}

/// Workflow configuration for transmembrane `C4..=C7` beta-helical oligomer design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneWorkflowConfig {
    /// Peptide length in `38..=48` (default `42`, $\approx 32.2\,\text{\AA}$ hydrophobic span).
    pub length: usize,
    pub n_cap: NCap,
    pub c_cap: CCap,
    pub target_params: HelixParams,
    /// Minimum target parallel cyclic stoichiometry (default `4` for `C4..=C7`).
    pub target_min_n: usize,
    /// Maximum target parallel cyclic stoichiometry (default `7` for `C4..=C7`).
    pub target_max_n: usize,
    pub seam_pattern: SeamPattern,
    pub interface_grammars: Vec<MembraneInterfaceGrammar>,
    pub lumen_grammars: Vec<MembraneLumenGrammar>,
    pub membrane_params: MembraneParams,
    /// Stage-1 weight on monomer 3D/surrogate handedness gap.
    pub monomer_specificity_weight: f64,
    /// Required monomer 3D handedness gap $E_{\mathrm{left}} - E_{\mathrm{right}} \ge 5.0$.
    pub min_monomer_hand_gap: f64,
    /// Maximum allowed bilayer insertion free energy $\Delta G_{\mathrm{insert}}$ (default `-5.0` kcal/mol).
    pub max_dg_insert: f64,
    /// Minimum central transmembrane pore diameter ($\text{\AA}$, default `3.5`).
    pub min_pore_diameter_a: f64,
    pub sa_restarts_per_class: usize,
    pub sa_steps: usize,
    pub coarse_pool_size: usize,
    pub top_de: usize,
    pub states: Vec<MembraneOligomerTarget>,
    pub de_pop_size: usize,
    pub de_generations: usize,
    #[serde(default)]
    pub early_stop_patience: Option<usize>,
    #[serde(default = "default_max_seq_id")]
    pub max_seq_identity: f64,
    pub tail_drop_tol_per_chain: f64,
    pub last_drop_tol_per_chain: f64,
    #[serde(default)]
    pub checkpoint_dir: Option<PathBuf>,
    #[serde(default)]
    pub resume: bool,
    #[serde(default)]
    pub shard: Option<ShardSpec>,
    pub seed: u64,
    pub threads: Option<usize>,
}

fn default_max_seq_id() -> f64 {
    0.85
}

impl MembraneWorkflowConfig {
    fn is_target_state(&self, target: &MembraneOligomerTarget) -> bool {
        target.is_parallel() && (self.target_min_n..=self.target_max_n).contains(&target.num_chains())
    }
}

impl Default for MembraneWorkflowConfig {
    fn default() -> Self {
        Self {
            length: 42,
            n_cap: NCap::Acetyl,
            c_cap: CCap::Amide,
            target_params: HelixParams::beta_6_3(),
            target_min_n: 4,
            target_max_n: 7,
            seam_pattern: SeamPattern::Strict6,
            interface_grammars: vec![
                MembraneInterfaceGrammar::StericSmallZipper,
                MembraneInterfaceGrammar::PolarHBondZipper,
            ],
            lumen_grammars: vec![
                MembraneLumenGrammar::NeutralPolarPore,
                MembraneLumenGrammar::IonSelectivityPore,
            ],
            membrane_params: MembraneParams::default(),
            monomer_specificity_weight: 0.45,
            min_monomer_hand_gap: 5.0,
            max_dg_insert: -5.0,
            min_pore_diameter_a: 3.5,
            sa_restarts_per_class: 8,
            sa_steps: 2000,
            coarse_pool_size: 20,
            top_de: 8,
            states: MembraneOligomerTarget::default_panel(),
            de_pop_size: 16,
            de_generations: 10,
            early_stop_patience: Some(4),
            max_seq_identity: 0.85,
            tail_drop_tol_per_chain: 0.30,
            last_drop_tol_per_chain: 0.08,
            checkpoint_dir: None,
            resume: false,
            shard: None,
            seed: 42,
            threads: None,
        }
    }
}

/// Summary per designed transmembrane sequence candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneMonomerCandidate {
    pub candidate_id: usize,
    pub sequence_with_caps: String,
    pub sequence_core: String,
    pub interface_grammar: MembraneInterfaceGrammar,
    pub lumen_grammar: MembraneLumenGrammar,
    pub seam_residues: String,
    pub lumen_residues: String,
    pub exterior_residues: String,
    pub net_charge: i32,
    pub surr_target_de: f64,
    pub surr_hand_gap: f64,
    pub e_3d_right: f64,
    pub e_3d_left_decoy: f64,
    pub e_3d_hand_gap: f64,
    pub passed_hand_gate: bool,
    pub promoted_to_de: bool,
    pub best_oligomer_state: String,
    pub best_assoc_per_chain: f64,
    pub target_assoc_per_chain: f64,
    pub target_vs_competitors_gap: f64,
    pub target_dg_insert: f64,
    pub target_pore_diameter_a: f64,
    pub passed_membrane_gates: bool,
}

/// Coarse `(radius, pitch)` grid evaluation record for one `(candidate, state)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneCoarseEval {
    pub candidate_id: usize,
    pub sequence_with_caps: String,
    pub interface_grammar: MembraneInterfaceGrammar,
    pub lumen_grammar: MembraneLumenGrammar,
    pub state_label: String,
    pub num_chains: usize,
    pub coarse_best_radius: f64,
    pub coarse_best_pitch: f64,
    pub coarse_best_phi_deg: f64,
    pub coarse_e_total_membrane: f64,
    pub coarse_de_assoc_per_chain: f64,
    pub coarse_dg_insert: f64,
}

/// Full implicit-bilayer DE oligomer evaluation record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneOligomerEval {
    pub candidate_id: usize,
    pub sequence_with_caps: String,
    pub interface_grammar: MembraneInterfaceGrammar,
    pub lumen_grammar: MembraneLumenGrammar,
    pub state_label: String,
    pub num_chains: usize,
    pub is_parallel: bool,
    pub opt_radius: f64,
    pub opt_pitch: f64,
    pub opt_phi_c_alpha_deg: f64,
    pub opt_z_offset: f64,
    pub min_interchain_ca_dist: f64,
    pub e_bundle_bude_internal: f64,
    pub dg_membrane_solvation: f64,
    pub dg_insertion_est: f64,
    pub e_total_membrane: f64,
    pub de_assoc_per_chain: f64,
    pub buried_interface_sasa_per_chain: f64,
    pub lipid_exposed_sasa_per_chain: f64,
    pub lumen_exposed_sasa_per_chain: f64,
    pub min_pore_diameter_a: f64,
    pub mean_pore_diameter_a: f64,
    pub still_minimizing: bool,
    pub tail_drop_per_chain: f64,
    pub last_gen_drop_per_chain: f64,
    pub boundary_hits: usize,
    #[serde(skip)]
    pub best_pdb: String,
}

/// JSONL checkpoint record emitted per transmembrane Stage 3B evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneDeCheckpointRecord {
    pub sequence_with_caps: String,
    pub state_label: String,
    pub eval: MembraneOligomerEval,
    pub best_pdb: String,
}

/// Complete report produced by [`design_membrane_oligomers`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneWorkflowReport {
    pub target_state_label: String,
    pub monomers: Vec<MembraneMonomerCandidate>,
    pub coarse_evaluations: Vec<MembraneCoarseEval>,
    pub de_evaluations: Vec<MembraneOligomerEval>,
}

impl MembraneWorkflowReport {
    /// Formats a summary of designed transmembrane pore candidates.
    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "=== Transmembrane {} Oligomer Workflow ({} coarse, {} DE runs) ===\n",
            self.target_state_label,
            self.coarse_evaluations.len(),
            self.de_evaluations.len(),
        ));
        for m in self.monomers.iter().filter(|m| m.promoted_to_de) {
            out.push_str(&format!(
                "\n[Mem #{:02}] {} ({}, {}, net={:+})\n  Monomer 3D: gap={:+.2} | Best={} dG_assoc={:+.2} sel={:+.2} dG_ins={:+.2} pore={:.2} A [{}]\n",
                m.candidate_id,
                m.sequence_with_caps,
                m.interface_grammar.label(),
                m.lumen_grammar.label(),
                m.net_charge,
                m.e_3d_hand_gap,
                m.best_oligomer_state,
                m.best_assoc_per_chain,
                m.target_vs_competitors_gap,
                m.target_dg_insert,
                m.target_pore_diameter_a,
                if m.passed_membrane_gates { "PASS" } else { "FILTERED" },
            ));
        }
        out
    }
}

fn validate_config(config: &MembraneWorkflowConfig) -> Result<(), OligomerError> {
    if !(38..=48).contains(&config.length) {
        return Err(OligomerError::InvalidConfig(format!(
            "transmembrane peptide length must be in 38..=48, got {}",
            config.length
        )));
    }
    if config.target_min_n < 4 || config.target_min_n > config.target_max_n {
        return Err(OligomerError::InvalidConfig(format!(
            "target stoichiometry band must satisfy 4 <= min <= max, got C{}..=C{}",
            config.target_min_n, config.target_max_n
        )));
    }
    if config.interface_grammars.is_empty()
        || config.lumen_grammars.is_empty()
        || config.states.is_empty()
    {
        return Err(OligomerError::InvalidConfig(
            "interface_grammars, lumen_grammars, and states must be non-empty".to_string(),
        ));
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
    config
        .target_params
        .validate(config.length)
        .map_err(|e| OligomerError::InvalidConfig(e.to_string()))
}

fn format_index_codes(indices: &[usize], res_indices: &[usize]) -> String {
    indices
        .iter()
        .map(|&idx| {
            let aa = CHEM_GROUP_ORDER[res_indices[idx]];
            let ch = if aa == CanonicalResidue::Gly {
                Chirality::Achiral
            } else if idx % 2 == 0 {
                Chirality::L
            } else {
                Chirality::D
            };
            aa.case_char(ch)
        })
        .collect()
}

fn allowed_aas_for_position(
    layout: &MembraneLayout,
    pos: usize,
    if_gram: MembraneInterfaceGrammar,
    lum_gram: MembraneLumenGrammar,
) -> Vec<usize> {
    let zone = layout.zones[pos];
    let mod6 = pos % 6;
    let is_mid_ion_ring = (pos >= layout.sectors.length / 2 - 3)
        && (pos <= layout.sectors.length / 2 + 2)
        && (mod6 == 1 || mod6 == 2);

    let list: Vec<CanonicalResidue> = match (mod6, zone) {
        // Exterior lipid / belt / cap (e, f)
        (4 | 5, AxialZone::HydrophobicCore) => HYDROPHOBIC_CORE_RES.to_vec(),
        (4 | 5, AxialZone::InterfacialBelt) => {
            let mut v = INTERFACIAL_BELT_RES.to_vec();
            v.extend_from_slice(&HYDROPHOBIC_CORE_RES[..3]);
            v
        }
        (4 | 5, AxialZone::AqueousCap) => {
            let mut v = POSITIVE_CAP_RES.to_vec();
            v.extend_from_slice(&AQUEOUS_CAP_POLAR);
            v
        }
        // Packing interface seams (a, d)
        (0 | 3, AxialZone::AqueousCap) => AQUEOUS_CAP_POLAR.to_vec(),
        (0 | 3, _) => match if_gram {
            MembraneInterfaceGrammar::StericSmallZipper => STERIC_ZIPPER_AD.to_vec(),
            MembraneInterfaceGrammar::PolarHBondZipper => POLAR_HBOND_AD.to_vec(),
        },
        // Central hydrated pore lumen (b, c)
        (1 | 2, AxialZone::AqueousCap) => AQUEOUS_CAP_POLAR.to_vec(),
        (1 | 2, _) => match lum_gram {
            MembraneLumenGrammar::NeutralPolarPore => NEUTRAL_PORE_BC.to_vec(),
            MembraneLumenGrammar::IonSelectivityPore => {
                if is_mid_ion_ring {
                    ION_RING_SELECTIVITY_RES.to_vec()
                } else {
                    NEUTRAL_PORE_BC.to_vec()
                }
            }
        },
        _ => HYDROPHOBIC_CORE_RES.to_vec(),
    };
    list.into_iter().map(res_idx).collect()
}

fn generate_stage1_membrane_class(
    layout: &MembraneLayout,
    if_gram: MembraneInterfaceGrammar,
    lum_gram: MembraneLumenGrammar,
    model: &PairSurrogateModel,
    config: &MembraneWorkflowConfig,
    rng: &mut ChaCha8Rng,
) -> Vec<(Vec<usize>, f64, f64)> {
    let n = layout.sectors.length;
    let allowed: Vec<Vec<usize>> = (0..n)
        .map(|i| allowed_aas_for_position(layout, i, if_gram, lum_gram))
        .collect();

    let eval_surrogate = |seq_idx: &[usize]| -> (f64, f64) {
        model.evaluate_indices(seq_idx, config.target_params.handedness)
    };

    let mut out = Vec::new();
    for _ in 0..config.sa_restarts_per_class {
        let mut seq_idx: Vec<usize> = allowed
            .iter()
            .map(|opts| *opts.choose(rng).expect("non-empty allowed list"))
            .collect();
        let (mut e_tgt, mut e_dec) = eval_surrogate(&seq_idx);
        let mut obj = e_tgt - config.monomer_specificity_weight * (e_dec - e_tgt);

        let mut best_seq = seq_idx.clone();
        let mut best_tgt = e_tgt;
        let mut best_gap = e_dec - e_tgt;
        let mut best_obj = obj;

        for step in 0..config.sa_steps.max(1) {
            let temp = 2.0 * (0.02 / 2.0_f64).powf((step as f64) / (config.sa_steps.max(1) as f64));
            let pos = rng.random_range(0..n);
            if allowed[pos].len() < 2 {
                continue;
            }
            let prev = seq_idx[pos];
            let cand = *allowed[pos].choose(rng).unwrap();
            if cand == prev {
                continue;
            }
            seq_idx[pos] = cand;
            let (nt, nd) = eval_surrogate(&seq_idx);
            let nobj = nt - config.monomer_specificity_weight * (nd - nt);
            let delta = nobj - obj;
            if delta <= 0.0 || rng.random::<f64>() < (-delta / temp.max(1e-4)).exp() {
                e_tgt = nt;
                e_dec = nd;
                obj = nobj;
                if obj < best_obj {
                    best_obj = obj;
                    best_seq = seq_idx.clone();
                    best_tgt = e_tgt;
                    best_gap = e_dec - e_tgt;
                }
            } else {
                seq_idx[pos] = prev;
            }
        }
        out.push((best_seq, best_tgt, best_gap));
    }
    out
}

#[derive(Clone)]
struct MemSeed {
    layout: MembraneLayout,
    if_gram: MembraneInterfaceGrammar,
    lum_gram: MembraneLumenGrammar,
    seq: Sequence,
    seq_with_caps: String,
    seam_codes: String,
    lum_codes: String,
    ext_codes: String,
    net_q: i32,
    phi_pore: f64,
    surr_tgt: f64,
    surr_gap: f64,
    e_r: f64,
    e_l: f64,
    hand_gap: f64,
    #[allow(dead_code)]
    mono_dg_mem: f64,
}

fn score_membrane_monomer_3d<F: ForceField + ?Sized>(
    seq: &Sequence,
    target_params: &HelixParams,
    decoy_params: &HelixParams,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
    mem_params: &MembraneParams,
) -> Result<(f64, f64, f64), OligomerError> {
    let (e_r, e_l) = score_monomer_right_left_3d(
        seq,
        target_params,
        decoy_params,
        ff,
        energy_opts,
        daspr_cfg,
    )?;
    let bb = crate::geometry::build_beta_helix(
        &seq.as_poly_ala(target_params.handedness == crate::input::Handedness::Right),
        target_params,
        'A',
    )
    .map_err(|e| OligomerError::Evaluation(e.to_string()))?;
    let st = crate::sidechain::pack_chain_to_structure(&bb, seq, daspr_cfg)?;
    let mem = evaluate_membrane_monomer(&st, ff, energy_opts, mem_params);
    Ok((e_r, e_l, mem.dg_insertion_est))
}

fn coarse_grid_for_target(
    target: &MembraneOligomerTarget,
    layout: &MembraneLayout,
    params: &HelixParams,
) -> Vec<(f64, f64, f64)> {
    let r0 = estimated_major_radius_for_sym(target.symmetry, params);
    let r_min = r_min_safe_for_sym(target.symmetry, params);
    let m = target.num_chains();
    let r_vals = if m >= 4 {
        vec![(r0 - 1.2).max(r_min), r0, r0 + 1.2]
    } else {
        vec![(r0 - 0.8).max(r_min), r0, r0 + 1.0]
    };
    let pitch_vals = vec![-240.0, -140.0, 240.0];
    let phi = layout.phi_pore_inward_deg(params);
    let mut grid = Vec::with_capacity(r_vals.len() * pitch_vals.len());
    for r in r_vals {
        for &p in &pitch_vals {
            grid.push((r, p, phi));
        }
    }
    grid
}

fn run_membrane_workflow_inner<F: ForceField + ?Sized>(
    config: &MembraneWorkflowConfig,
    model: &PairSurrogateModel,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<MembraneWorkflowReport, OligomerError> {
    let layout = MembraneLayout::build(config.length, &config.target_params)?;
    let mut class_jobs = Vec::new();
    for &if_g in &config.interface_grammars {
        for &lum_g in &config.lumen_grammars {
            class_jobs.push((if_g, lum_g));
        }
    }

    let mut class_hits = Vec::new();
    for (ci, &(if_g, lum_g)) in class_jobs.iter().enumerate() {
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ ((ci as u64 + 1) * 0x517cc1b7));
        for (indices, surr_tgt, surr_gap) in
            generate_stage1_membrane_class(&layout, if_g, lum_g, model, config, &mut rng)
        {
            class_hits.push((if_g, lum_g, indices, surr_tgt, surr_gap));
        }
    }

    let mut seen_seq = HashSet::new();
    let unique_hits: Vec<_> = class_hits
        .into_iter()
        .filter(|h| seen_seq.insert(h.2.clone()))
        .collect();
    if unique_hits.is_empty() {
        return Err(OligomerError::Evaluation(
            "Stage 1 generated zero transmembrane candidates".to_string(),
        ));
    }

    let decoy_params = config.target_params.mirror_enantiomer();
    let mut fast_mem = config.membrane_params.clone();
    fast_mem.sasa_sphere_points = fast_mem.sasa_sphere_points.min(42);

    let mut seeds: Vec<MemSeed> = unique_hits
        .into_par_iter()
        .filter_map(|(if_gram, lum_gram, indices, surr_tgt, surr_gap)| {
            let seq = indices_to_sequence(&indices, config.n_cap, config.c_cap);
            let (e_r, e_l, mono_dg_mem) = score_membrane_monomer_3d(
                &seq,
                &config.target_params,
                &decoy_params,
                ff,
                energy_opts,
                daspr_cfg,
                &fast_mem,
            )
            .ok()?;
            let seam_idx: Vec<usize> = layout.seam_indices().collect();
            let lum_idx: Vec<usize> = layout
                .sectors
                .b_indices
                .iter()
                .chain(layout.sectors.c_indices.iter())
                .copied()
                .collect();
            let ext_idx: Vec<usize> = layout.exterior_indices().collect();
            Some(MemSeed {
                seam_codes: format_index_codes(&seam_idx, &indices),
                lum_codes: format_index_codes(&lum_idx, &indices),
                ext_codes: format_index_codes(&ext_idx, &indices),
                net_q: net_charge_of(&indices),
                phi_pore: layout.phi_pore_inward_deg(&config.target_params),
                layout: layout.clone(),
                if_gram,
                lum_gram,
                seq_with_caps: format_capped_sequence(&seq),
                seq,
                surr_tgt,
                surr_gap,
                e_r,
                e_l,
                hand_gap: e_l - e_r,
                mono_dg_mem,
            })
        })
        .collect();

    if seeds.is_empty() {
        return Err(OligomerError::Evaluation(
            "failed to evaluate transmembrane monomers in 3D".to_string(),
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
    seeds.truncate(config.coarse_pool_size);
    if let Some(shard) = config.shard {
        seeds = seeds
            .into_iter()
            .enumerate()
            .filter(|(idx, _)| shard.contains(*idx + 1))
            .map(|(_, s)| s)
            .collect();
        if seeds.is_empty() {
            return Ok(MembraneWorkflowReport {
                target_state_label: format!("C{}-C{}", config.target_min_n, config.target_max_n),
                monomers: Vec::new(),
                coarse_evaluations: Vec::new(),
                de_evaluations: Vec::new(),
            });
        }
    }

    // Stage 3A: coarse (radius x pitch) screen using fast membrane SASA scoring
    let mut coarse_jobs = Vec::new();
    for (ci, seed) in seeds.iter().enumerate() {
        for (si, target) in config.states.iter().enumerate() {
            for (r, p, phi) in coarse_grid_for_target(target, &seed.layout, &config.target_params) {
                coarse_jobs.push((ci, si, seed, target, r, p, phi));
            }
        }
    }

    let coarse_raw: Vec<((usize, usize), Option<(f64, f64, f64, f64, f64)>)> = coarse_jobs
        .into_par_iter()
        .map(|(ci, si, seed, target, r, p, phi)| {
            let eval = || -> Option<(f64, f64, f64, f64, f64)> {
                let spec = BundleSpec {
                    symmetry: target.symmetry,
                    keep_gly: true,
                    pack: true,
                    helices: vec![HelixPlacementParams {
                        sequence: seed.seq_with_caps.clone(),
                        bundle_radius: r,
                        pitch: Some(p),
                        phi_c_alpha_deg: phi,
                        azimuth_deg: None,
                        z_offset: 0.0,
                        orientation: Orientation::Parallel,
                        twist_mode: TwistMode::UncoupledLabFrame,
                        minor_params: config.target_params.clone(),
                        chain_id: None,
                    }],
                };
                let bundle = build_bundle(&spec).ok()?;
                if let Some(d_min) = bundle.min_interchain_ca_distance()
                    && d_min < 3.6
                {
                    return None;
                }
                let seqs = bundle_target_sequences(&spec).ok()?;
                let st = pack_bundle_to_structure(&bundle, &seqs, daspr_cfg).ok()?;
                let mem = evaluate_membrane_bundle(&st, ff, energy_opts, &fast_mem);
                Some((r, p, phi, mem.e_total_membrane, mem.dg_insertion_est))
            };
            ((ci, si), eval())
        })
        .collect();

    let mut best_coarse: HashMap<(usize, usize), (f64, f64, f64, f64, f64)> = HashMap::new();
    for (key, res) in coarse_raw {
        if let Some(val) = res {
            best_coarse
                .entry(key)
                .and_modify(|cur| {
                    if val.3 < cur.3 {
                        *cur = val;
                    }
                })
                .or_insert(val);
        }
    }

    let mut coarse_evals_out = Vec::with_capacity(seeds.len() * config.states.len());
    let mut coarse_target_assoc = vec![f64::INFINITY; seeds.len()];
    for (ci, seed) in seeds.iter().enumerate() {
        let mut target_de = f64::INFINITY;
        for (si, target) in config.states.iter().enumerate() {
            let r0 = estimated_major_radius_for_sym(target.symmetry, &config.target_params);
            let (r, p, ph, e_tot, dg_ins) = best_coarse
                .get(&(ci, si))
                .copied()
                .unwrap_or((r0, -140.0, seed.phi_pore, f64::INFINITY, f64::INFINITY));
            let m = target.num_chains() as f64;
            let de = if e_tot.is_finite() {
                e_tot / m - seed.e_r
            } else {
                f64::INFINITY
            };
            if config.is_target_state(target) && de < target_de {
                target_de = de;
            }
            coarse_evals_out.push(MembraneCoarseEval {
                candidate_id: ci + 1,
                sequence_with_caps: seed.seq_with_caps.clone(),
                interface_grammar: seed.if_gram,
                lumen_grammar: seed.lum_gram,
                state_label: target.label.clone(),
                num_chains: target.num_chains(),
                coarse_best_radius: r,
                coarse_best_pitch: p,
                coarse_best_phi_deg: ph,
                coarse_e_total_membrane: e_tot,
                coarse_de_assoc_per_chain: de,
                coarse_dg_insert: dg_ins,
            });
        }
        coarse_target_assoc[ci] = target_de;
    }

    // Diverse top_de promotion
    let mut ranked_cands: Vec<usize> = (0..seeds.len()).collect();
    ranked_cands.sort_by(|&a, &b| coarse_target_assoc[a].total_cmp(&coarse_target_assoc[b]));
    let ranked_pairs: Vec<(usize, String, String, String)> = ranked_cands
        .iter()
        .map(|&ci| {
            let s = &seeds[ci];
            (
                ci,
                s.seq_with_caps.clone(),
                format!("{}:{}", s.seam_codes, s.lum_codes),
                format!("{}:{}", s.if_gram.label(), s.lum_gram.label()),
            )
        })
        .collect();
    let div_cfg = DiversityConfig {
        max_seq_identity: config.max_seq_identity,
        require_distinct_interface: true,
        min_per_stratum: 1,
    };
    let mut promoted_indices: Vec<usize> = select_diverse_top_n(
        ranked_pairs,
        config.top_de,
        &div_cfg,
        |it| it.1.as_str(),
        |it| it.2.clone(),
        |it| it.3.clone(),
    )
    .into_iter()
    .map(|(ci, _, _, _)| ci)
    .collect();
    for &idx in &ranked_cands {
        if promoted_indices.len() >= config.top_de {
            break;
        }
        if !promoted_indices.contains(&idx) {
            promoted_indices.push(idx);
        }
    }

    let checkpoint_store = match &config.checkpoint_dir {
        Some(dir) => Some(
            CheckpointStore::open(dir).map_err(|e| OligomerError::Evaluation(e.to_string()))?,
        ),
        None => None,
    };
    let checkpoint_file = match config.shard {
        Some(shard) => format!("stage3b_membrane_{}.jsonl", shard.file_tag()),
        None => "stage3b_membrane_all.jsonl".to_string(),
    };
    let mut cached_de: HashMap<(String, String), (usize, MembraneOligomerEval)> = HashMap::new();
    if config.resume
        && let Some(store) = &checkpoint_store
    {
        let seq_map: HashMap<&str, usize> = promoted_indices
            .iter()
            .map(|&ci| (seeds[ci].seq_with_caps.as_str(), ci))
            .collect();
        let records: Vec<MembraneDeCheckpointRecord> = if config.shard.is_some() {
            store
                .read_jsonl(&checkpoint_file)
                .map_err(|e| OligomerError::Evaluation(e.to_string()))?
        } else {
            store
                .read_jsonl_prefix("stage3b_membrane")
                .map_err(|e| OligomerError::Evaluation(e.to_string()))?
        };
        for mut rec in records {
            if let Some(&ci) = seq_map.get(rec.sequence_with_caps.as_str()) {
                rec.eval.candidate_id = ci + 1;
                rec.eval.best_pdb = rec.best_pdb;
                cached_de.insert((rec.sequence_with_caps, rec.state_label), (ci, rec.eval));
            }
        }
    }

    let mut de_jobs = Vec::with_capacity(promoted_indices.len() * config.states.len());
    for &ci in &promoted_indices {
        let seed = &seeds[ci];
        for (si, target) in config.states.iter().enumerate() {
            let key = (seed.seq_with_caps.clone(), target.label.clone());
            if !cached_de.contains_key(&key) {
                de_jobs.push((ci, si, seed, target));
            }
        }
    }

    let de_raw: Result<Vec<(usize, MembraneOligomerEval)>, OligomerError> = de_jobs
        .into_par_iter()
        .map(|(ci, si, seed, target)| {
            let cand_id = ci + 1;
            let (coarse_r, coarse_p, coarse_phi, _, _) = best_coarse
                .get(&(ci, si))
                .copied()
                .unwrap_or_else(|| {
                    (
                        estimated_major_radius_for_sym(target.symmetry, &config.target_params),
                        -140.0,
                        seed.phi_pore,
                        f64::INFINITY,
                        f64::INFINITY,
                    )
                });
            let r_min_safe = r_min_safe_for_sym(target.symmetry, &config.target_params);
            let r_half = (coarse_r - r_min_safe).clamp(0.7, 2.8);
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
                    seed: config.seed ^ ((cand_id as u64 * 173) + si as u64),
                    threads: None,
                    store_history: false,
                    early_stop_patience: config.early_stop_patience,
                    ..DeConfig::default()
                },
                helices: vec![OptHelixSpec {
                    sequence: seed.seq_with_caps.clone(),
                    bundle_radius: ParamValue::dynamic(coarse_r, r_half),
                    pitch: Some(ParamValue::dynamic(coarse_p, 160.0)),
                    phi_c_alpha_deg: ParamValue::dynamic(coarse_phi, 35.0),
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

            let opt_res = optimize_bundle_with_scorer(
                &opt_spec,
                |_bs, st| {
                    let mem = evaluate_membrane_bundle(st, ff, energy_opts, &fast_mem);
                    (mem.e_total_membrane, mem.bude)
                },
                daspr_cfg,
            )
            .map_err(|e| OligomerError::Evaluation(e.to_string()))?;

            let m_chains = target.num_chains();
            let conv: ConvergenceStats = opt_res.convergence_diagnostics(
                m_chains,
                3,
                config.tail_drop_tol_per_chain,
                config.last_drop_tol_per_chain,
            );
            let best_st = ScoredStructure::from_pdb_str(&opt_res.best_pdb)
                .map_err(|e| OligomerError::Evaluation(e.to_string()))?;
            let final_mem =
                evaluate_membrane_bundle(&best_st, ff, energy_opts, &config.membrane_params);

            let h0 = &opt_res.best_spec.helices[0];
            let de_assoc = final_mem.e_total_membrane / (m_chains as f64) - seed.e_r;
            let min_ca = measure_min_ca_distance(&opt_res.best_spec);

            Ok((
                ci,
                MembraneOligomerEval {
                    candidate_id: cand_id,
                    sequence_with_caps: seed.seq_with_caps.clone(),
                    interface_grammar: seed.if_gram,
                    lumen_grammar: seed.lum_gram,
                    state_label: target.label.clone(),
                    num_chains: m_chains,
                    is_parallel: target.is_parallel(),
                    opt_radius: h0.bundle_radius,
                    opt_pitch: h0.pitch.unwrap_or(0.0),
                    opt_phi_c_alpha_deg: h0.phi_c_alpha_deg,
                    opt_z_offset: h0.z_offset,
                    min_interchain_ca_dist: min_ca,
                    e_bundle_bude_internal: final_mem.bude.internal.total,
                    dg_membrane_solvation: final_mem.dg_membrane_solvation,
                    dg_insertion_est: final_mem.dg_insertion_est,
                    e_total_membrane: final_mem.e_total_membrane,
                    de_assoc_per_chain: de_assoc,
                    buried_interface_sasa_per_chain: final_mem.buried_interface_sasa_per_chain,
                    lipid_exposed_sasa_per_chain: final_mem.lipid_exposed_sasa_per_chain,
                    lumen_exposed_sasa_per_chain: final_mem.lumen_exposed_sasa_per_chain,
                    min_pore_diameter_a: final_mem.min_pore_diameter_a,
                    mean_pore_diameter_a: final_mem.mean_pore_diameter_a,
                    still_minimizing: conv.still_minimizing,
                    tail_drop_per_chain: conv.tail_drop_per_chain,
                    last_gen_drop_per_chain: conv.last_gen_drop_per_chain,
                    boundary_hits: conv.boundary_hits,
                    best_pdb: opt_res.best_pdb,
                },
            ))
        })
        .collect();

    let new_de = de_raw?;
    if let Some(store) = &checkpoint_store {
        for (_, eval) in &new_de {
            let rec = MembraneDeCheckpointRecord {
                sequence_with_caps: eval.sequence_with_caps.clone(),
                state_label: eval.state_label.clone(),
                eval: eval.clone(),
                best_pdb: eval.best_pdb.clone(),
            };
            store
                .append_jsonl(&checkpoint_file, &rec)
                .map_err(|e| OligomerError::Evaluation(e.to_string()))?;
        }
    }

    let mut de_evals_out = Vec::with_capacity(promoted_indices.len() * config.states.len());
    let mut de_by_cand: HashMap<usize, Vec<MembraneOligomerEval>> = HashMap::new();
    for (_, (ci, eval)) in cached_de {
        de_evals_out.push(eval.clone());
        de_by_cand.entry(ci).or_default().push(eval);
    }
    for (ci, eval) in new_de {
        de_evals_out.push(eval.clone());
        de_by_cand.entry(ci).or_default().push(eval);
    }

    let is_target_eval = |e: &MembraneOligomerEval| {
        e.is_parallel && (config.target_min_n..=config.target_max_n).contains(&e.num_chains)
    };
    let mut monomers_out = Vec::with_capacity(seeds.len());
    for (ci, seed) in seeds.iter().enumerate() {
        let (
            best_label,
            best_assoc,
            target_assoc,
            comp_gap,
            dg_ins,
            pore_d,
            promoted,
            passed_mem,
        ) = if let Some(evals) = de_by_cand.get(&ci) {
            let best_all = evals
                .iter()
                .min_by(|a, b| a.de_assoc_per_chain.total_cmp(&b.de_assoc_per_chain))
                .expect("non-empty evals");
            let tgt_eval = evals
                .iter()
                .filter(|e| is_target_eval(e))
                .min_by(|a, b| a.de_assoc_per_chain.total_cmp(&b.de_assoc_per_chain));
            let t_assoc = tgt_eval.map_or(coarse_target_assoc[ci], |e| e.de_assoc_per_chain);
            let ins = tgt_eval.map_or(0.0, |e| e.dg_insertion_est);
            let pore = tgt_eval.map_or(0.0, |e| e.min_pore_diameter_a);
            let best_comp = evals
                .iter()
                .filter(|e| !is_target_eval(e))
                .map(|e| e.de_assoc_per_chain)
                .fold(f64::INFINITY, f64::min);
            let c_gap = if best_comp.is_finite() && t_assoc.is_finite() {
                best_comp - t_assoc
            } else {
                0.0
            };
            let pass_gate = seed.hand_gap >= config.min_monomer_hand_gap
                && ins < config.max_dg_insert
                && pore >= config.min_pore_diameter_a;
            (
                best_all.state_label.clone(),
                best_all.de_assoc_per_chain,
                t_assoc,
                c_gap,
                ins,
                pore,
                true,
                pass_gate,
            )
        } else {
            (
                "coarse_only".to_string(),
                coarse_target_assoc[ci],
                coarse_target_assoc[ci],
                0.0,
                seed.mono_dg_mem,
                0.0,
                false,
                false,
            )
        };

        let _q_sum: i32 = seed
            .seq
            .residues
            .iter()
            .map(|r| residue_formal_charge(r.residue))
            .sum();

        monomers_out.push(MembraneMonomerCandidate {
            candidate_id: ci + 1,
            sequence_with_caps: seed.seq_with_caps.clone(),
            sequence_core: seed.seq.to_daspr_string(),
            interface_grammar: seed.if_gram,
            lumen_grammar: seed.lum_gram,
            seam_residues: seed.seam_codes.clone(),
            lumen_residues: seed.lum_codes.clone(),
            exterior_residues: seed.ext_codes.clone(),
            net_charge: seed.net_q,
            surr_target_de: seed.surr_tgt,
            surr_hand_gap: seed.surr_gap,
            e_3d_right: seed.e_r,
            e_3d_left_decoy: seed.e_l,
            e_3d_hand_gap: seed.hand_gap,
            passed_hand_gate: seed.hand_gap >= config.min_monomer_hand_gap,
            promoted_to_de: promoted,
            best_oligomer_state: best_label,
            best_assoc_per_chain: best_assoc,
            target_assoc_per_chain: target_assoc,
            target_vs_competitors_gap: comp_gap,
            target_dg_insert: dg_ins,
            target_pore_diameter_a: pore_d,
            passed_membrane_gates: passed_mem,
        });
    }

    let target_state_label = if config.target_min_n == config.target_max_n {
        format!("C{}", config.target_min_n)
    } else {
        format!("C{}-C{}", config.target_min_n, config.target_max_n)
    };
    Ok(MembraneWorkflowReport {
        target_state_label,
        monomers: monomers_out,
        coarse_evaluations: coarse_evals_out,
        de_evaluations: de_evals_out,
    })
}

/// Runs the transmembrane `C4–C7` single-pass oligomer design and implicit-bilayer DE assessment workflow.
pub fn design_membrane_oligomers<F: ForceField + ?Sized>(
    config: &MembraneWorkflowConfig,
    surrogate: Option<&PairSurrogateModel>,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<MembraneWorkflowReport, OligomerError> {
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
        pool.install(|| run_membrane_workflow_inner(config, model, ff, energy_opts, daspr_cfg))
    } else {
        run_membrane_workflow_inner(config, model, ff, energy_opts, daspr_cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membrane_layout_assigns_core_belt_and_inward_pore_angle() {
        let params = HelixParams::beta_6_3();
        let layout = MembraneLayout::build(42, &params).unwrap();
        assert_eq!(layout.zones.len(), 42);
        assert_eq!(layout.zones[20], AxialZone::HydrophobicCore);
        assert_eq!(layout.zones[0], AxialZone::InterfacialBelt);
        assert_eq!(layout.zones[41], AxialZone::InterfacialBelt);

        // Extended 48-mer reaches extramembrane aqueous caps at both termini
        let layout48 = MembraneLayout::build(48, &params).unwrap();
        assert_eq!(layout48.zones[0], AxialZone::AqueousCap);
        assert_eq!(layout48.zones[47], AxialZone::AqueousCap);
        assert_eq!(layout48.zones[24], AxialZone::HydrophobicCore);

        let allowed_ext_core = allowed_aas_for_position(
            &layout,
            layout.sectors.e_indices[3],
            MembraneInterfaceGrammar::StericSmallZipper,
            MembraneLumenGrammar::NeutralPolarPore,
        );
        assert!(allowed_ext_core.contains(&res_idx(CanonicalResidue::Leu)));
        assert!(!allowed_ext_core.contains(&res_idx(CanonicalResidue::Glu)));
    }

    #[test]
    fn membrane_targets_parse_c4_to_c7_and_reject_bad_length() {
        let params = HelixParams::beta_6_3();
        assert!(MembraneLayout::build(30, &params).is_err());
        let c5 = MembraneOligomerTarget::parse("c5").unwrap();
        let d2 = MembraneOligomerTarget::parse("d2").unwrap();
        assert!(c5.is_parallel());
        assert_eq!(c5.num_chains(), 5);
        assert!(!d2.is_parallel());
    }
}
