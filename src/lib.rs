//! Parametric beta-helix peptide modelling library.
//!
//! Phase 1 implements Crick-style monomeric poly-D/L-alanine backbone generation,
//! case-based stereochemical sequence parsing, and standard PDB output.
//! Phase 2 adds supercoiled oligomeric bundles with Cn/Dn symmetry and heteromeric specs.
//! Phase 3 adds side-chain packing via `dASPR` for mixed L/D canonical sequences.
//! Phase 4 adds native Rust BUDEFF energy scoring for L- and D-amino acid structures.
//! Phase 5 adds Differential Evolution bundle parameter optimisation.

pub mod abcdef;
pub mod bundle;
pub mod c4_ga;
pub mod checkpoint;
pub mod daspr_ffi;
pub mod design;
pub mod diversity;
pub mod endcap;
pub mod energy;
pub mod evoef2;
pub mod geometry;
pub mod hexamer;
pub mod input;
pub mod membrane;
pub mod membrane_workflow;
pub mod oligomer;
pub mod optimization;
pub mod pdb;
pub mod polar_h;
pub mod probe;
pub mod sidechain;
pub mod triad;

pub use abcdef::{
    AbcdefDimerEval, AbcdefLayout, AbcdefMonomerCandidate, AbcdefOligomerEval, AbcdefRoleMode,
    AbcdefWorkflowConfig, AbcdefWorkflowReport, design_abcdef_hexamers,
};
pub use bundle::{Bundle, build_bundle, bundle_target_sequences, supercoil_samples};
pub use c4_ga::{
    C4AromChem, C4AromContactMetrics, C4GaArchiveEntry, C4GaConfig, C4GaDeCheckpointRecord,
    C4GaOligomerEval, C4GaReport, C4PatternFamily, C4RepeatTier, design_c4_ga,
    measure_interchain_aromatic_contacts, recommended_endcaps_for_schedule,
};
pub use checkpoint::{CampaignManifest, CheckpointStore, ShardSpec, load_or_build_surrogate};
pub use design::{
    DesignCandidate, DesignConfig, DesignConstraints, DesignError, DesignReport, FrameMode,
    MonomerNegativeDesignConfig, PairSurrogateModel, design_sequences, residue_formal_charge,
    run_monomer_campaign,
};
pub use diversity::{DiversityConfig, select_diverse_top_n, sequence_identity};
pub use endcap::{
    EndCapConfig, EndCapHost, EndCapParametricRow, EndCapRelaxRow, EndCapRelaxSpec, EndCapReport,
    EndCapVariantSpec, build_host_relax_specs, build_host_variants, count_backbone_hbonds,
    default_endcap_hosts, run_endcap_screen, write_endcap_outputs,
};
pub use energy::{
    ActiveForceField, AtomFfParams, BudeForceField, BundleEnergyReport, ElectrostaticType,
    EnergyError, EnergyOptions, EnergyScore, EvoEf2Breakdown, ForceField, ForceFieldKind,
    PairInteraction, SasaReport, ScoredAtom, ScoredChain, ScoredResidue, ScoredStructure,
    compute_buried_sasa, compute_terminal_sasa, direct_residue_pair_energy, evaluate_bundle,
    interaction_energy, internal_energy, pair_energy,
};
pub use evoef2::{EvoEf2ForceField, EvoEf2Options, EvoEf2WeightSet};
pub use geometry::{
    AcetylCap, AmideCap, BuildError, Chain, CurveSample, ResidueAtoms, apply_terminal_dihedrals,
    backbone_dihedrals, bond_angle_deg, bond_length, build_beta_helix, build_helix_along_curve,
    dihedral_deg, improper_chirality_deg, kabsch_rmsd,
};
pub use hexamer::{
    HexCoarseEval, HexDeCheckpointRecord, HexMonomerCandidate, HexOligomerEval,
    HexOligomerTarget, HexSeamLayout, HexStateKind, HexamerWorkflowConfig,
    HexamerWorkflowReport, LumenMode, design_hexamers, measure_pore_diameter_angstrom,
};
pub use membrane::{
    MembraneEnergyReport, MembraneParams, MembraneSasaReport, canonical_residue_from_pdb_code,
    compute_membrane_sasa_and_solvation, core_fraction, evaluate_membrane_bundle,
    evaluate_membrane_monomer, interface_weight, measure_axial_pore_profile, transfer_dg_core,
    transfer_dg_interface,
};
pub use membrane_workflow::{
    AxialZone, MembraneCoarseEval, MembraneDeCheckpointRecord, MembraneInterfaceGrammar,
    MembraneLayout, MembraneLumenGrammar, MembraneMonomerCandidate, MembraneOligomerEval,
    MembraneOligomerTarget, MembraneWorkflowConfig, MembraneWorkflowReport,
    design_membrane_oligomers,
};
pub use input::{
    BundleSpec, CCap, CanonicalResidue, Chirality, Handedness, HelixParams, HelixPlacementParams,
    InputError, MonomerSpec, NCap, Orientation, ResidueSpec, Sequence, Symmetry, TwistMode,
};
pub use oligomer::{
    EdgePattern, MonomerGateCandidate, OligomerError, OligomerEval, OligomerState,
    OligomerWorkflowConfig, OligomerWorkflowReport, RepeatSchedule, SeamComposition, SeamLayout,
    SeamPattern, SeamWidth, design_oligomers,
};
pub use optimization::{
    ConvergenceStats, DeConfig, DeSolverResult, EvalRecord, GenerationStats, NamedParamValue,
    OptError, OptHelixSpec, OptObjective, OptimizeResult, OptimizeSpec, ParamDescriptor, ParamRange,
    ParamValue, differential_evolution, optimize_bundle, optimize_bundle_with_scorer,
};
pub use pdb::{bundle_to_pdb_string, scored_structure_to_pdb_string, to_pdb_string, write_bundle_pdb, write_pdb};
pub use probe::{
    AnchorParity, CHEM_GROUP_ORDER, PairProbeRow, ParityComparison, ProbeConfig, ProbeError,
    ProbeReport, RankBy, SkippedPair, compute_parity_comparisons, probe_pair_interactions,
};
pub use sidechain::{
    DasprBackend, DasprConfig, SidechainError, normalize_daspr_pdb, pack_bundle,
    pack_bundle_to_structure, pack_chain, pack_chain_to_structure, pack_pdb_with_daspr,
    reattach_caps_and_oxt, resolve_daspr_available, resolve_daspr_binary, resolve_scratch_dir,
};
pub use triad::{
    StabilityScoreMode, StabilityWeights, TriadCenterClass, TriadDeCheckpointRecord, TriadFlankMode,
    TriadLayout, TriadMonomerCandidate, TriadOligomerEval, TriadOrientationMetrics,
    TriadWorkflowConfig, TriadWorkflowReport, count_trp, default_dimer_trimer_tetramer_targets,
    default_triad_states, default_trimer_tetramer_targets, default_trp_unit_loads,
    design_repeat_triad_oligomers, is_dimer_trimer_tetramer_target, is_trimer_tetramer_target,
    measure_triad_orientation, sequence_sc_heavy_atoms, synthesis_friendly_exclusions,
    triad_class_key, triad_extensive_stability_score, triad_score_for_mode, triad_stability_score,
    triad_subclass_key, trp_unit_pattern, wrap_angle_180_deg,
};
