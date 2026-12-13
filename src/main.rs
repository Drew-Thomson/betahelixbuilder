//! CLI entrypoint for generating and scoring monomeric and bundled beta-helix PDB structures.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command as ProcessCommand};
use std::time::Instant;

use betahelixbuilder::{
    AbcdefOligomerEval, AbcdefRoleMode, AbcdefWorkflowConfig, ActiveForceField, AnchorParity,
    BundleEnergyReport, BundleSpec, C4GaConfig, C4GaDeCheckpointRecord, C4GaOligomerEval,
    C4PatternFamily, C4RepeatTier, CCap, CampaignManifest, CanonicalResidue, CheckpointStore,
    Chirality,
    DasprBackend, DasprConfig, DesignCandidate, DesignConfig, DesignConstraints, DiversityConfig,
    EdgePattern, EndCapConfig, EnergyOptions, EnergyScore, ForceField, ForceFieldKind, FrameMode,
    Handedness,
    HelixParams, HelixPlacementParams, HexDeCheckpointRecord, HexOligomerEval, HexOligomerTarget,
    HexamerWorkflowConfig, LumenMode, MembraneDeCheckpointRecord, MembraneInterfaceGrammar,
    MembraneLumenGrammar, MembraneOligomerEval, MembraneOligomerTarget, MembraneParams,
    MembraneWorkflowConfig, MonomerNegativeDesignConfig, MonomerSpec, NCap, OligomerState,
    OligomerWorkflowConfig, OptObjective, OptimizeSpec, Orientation, PairSurrogateModel,
    ParamValue, ProbeConfig, RankBy, RepeatSchedule, ScoredStructure, SeamComposition,
    SeamPattern, SeamWidth, Sequence, ShardSpec, StabilityScoreMode, StabilityWeights, Symmetry,
    TriadCenterClass, TriadDeCheckpointRecord, TriadOligomerEval, TriadWorkflowConfig, TwistMode,
    build_beta_helix, build_bundle, bundle_target_sequences, bundle_to_pdb_string, count_trp,
    default_dimer_trimer_tetramer_targets, default_trimer_tetramer_targets,
    default_trp_unit_loads, design_abcdef_hexamers, design_c4_ga, design_hexamers,
    design_membrane_oligomers, design_oligomers, design_repeat_triad_oligomers, design_sequences,
    evaluate_bundle, interaction_energy, internal_energy, kabsch_rmsd, load_or_build_surrogate,
    optimize_bundle, pack_bundle, pack_bundle_to_structure, pack_chain, pack_chain_to_structure,
    probe_pair_interactions, recommended_endcaps_for_schedule, resolve_daspr_available,
    run_endcap_screen, run_monomer_campaign, select_diverse_top_n, synthesis_friendly_exclusions,
    to_pdb_string, triad_score_for_mode, triad_subclass_key, write_endcap_outputs,
};
use clap::{Args, Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Preset {
    Beta63,
    Gramicidin,
    Polytheonamide,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliHandedness {
    Right,
    Left,
}

impl From<CliHandedness> for Handedness {
    fn from(h: CliHandedness) -> Self {
        match h {
            CliHandedness::Right => Self::Right,
            CliHandedness::Left => Self::Left,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTwistMode {
    CoupledDarboux,
    UncoupledLabFrame,
}

impl From<CliTwistMode> for TwistMode {
    fn from(m: CliTwistMode) -> Self {
        match m {
            CliTwistMode::CoupledDarboux => Self::CoupledDarboux,
            CliTwistMode::UncoupledLabFrame => Self::UncoupledLabFrame,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliOrientation {
    Parallel,
    Antiparallel,
}

impl From<CliOrientation> for Orientation {
    fn from(o: CliOrientation) -> Self {
        match o {
            CliOrientation::Parallel => Self::Parallel,
            CliOrientation::Antiparallel => Self::Antiparallel,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum, Default)]
enum CliForceField {
    #[default]
    Bude,
    Evoef2,
    Evoef1,
}

impl From<CliForceField> for ForceFieldKind {
    fn from(ff: CliForceField) -> Self {
        match ff {
            CliForceField::Bude => Self::Bude,
            CliForceField::Evoef2 => Self::EvoEf2,
            CliForceField::Evoef1 => Self::EvoEf1,
        }
    }
}

fn load_active_ff(
    ff: CliForceField,
    custom_path: Option<&Path>,
) -> Result<ActiveForceField, Box<dyn std::error::Error>> {
    Ok(ActiveForceField::load(ff.into(), custom_path)?)
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ScoreMode {
    Internal,
    Interaction,
    Both,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliOptObjective {
    Internal,
    Interaction,
}

impl From<CliOptObjective> for OptObjective {
    fn from(o: CliOptObjective) -> Self {
        match o {
            CliOptObjective::Internal => Self::Internal,
            CliOptObjective::Interaction => Self::Interaction,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliAnchorParity {
    L,
    D,
    Both,
}

impl From<CliAnchorParity> for AnchorParity {
    fn from(a: CliAnchorParity) -> Self {
        match a {
            CliAnchorParity::L => Self::L,
            CliAnchorParity::D => Self::D,
            CliAnchorParity::Both => Self::Both,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliRankBy {
    Dmc,
    VsAla,
    DirectPair,
}

impl From<CliRankBy> for RankBy {
    fn from(r: CliRankBy) -> Self {
        match r {
            CliRankBy::Dmc => Self::Dmc,
            CliRankBy::VsAla => Self::VsAla,
            CliRankBy::DirectPair => Self::DirectPair,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFrameMode {
    Alternating,
    Strict,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSeamPattern {
    Strict6,
    Staggered6676,
    Both,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSeamWidth {
    #[value(name = "1")]
    One,
    #[value(name = "2")]
    Two,
    Both,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSeamComp {
    Aliphatic,
    Mixed,
    Both,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliEdgePattern {
    Parallel,
    Alternating,
    Neutral,
    All,
}

#[derive(Debug, Parser)]
#[command(name = "betahelixbuilder")]
#[command(about = "Parametric Crick-style beta-helix monomer, bundle, and BUDE energy tool")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum, Default)]
enum CliDasprBackend {
    #[default]
    Auto,
    Ffi,
    Subprocess,
}

impl From<CliDasprBackend> for DasprBackend {
    fn from(b: CliDasprBackend) -> Self {
        match b {
            CliDasprBackend::Auto => Self::Auto,
            CliDasprBackend::Ffi => Self::EmbeddedFfi,
            CliDasprBackend::Subprocess => Self::Subprocess,
        }
    }
}

#[derive(Debug, Args, Clone, Default)]
struct DasprCliArgs {
    /// dASPR backend: `auto` (prefer embedded FFI), `ffi` (in-process C++), or `subprocess`.
    #[arg(long, value_enum, default_value = "auto")]
    daspr_backend: CliDasprBackend,

    /// Path to dASPR binary (defaults to DASPR_BIN, PATH, or ~/dASPR/dASPR).
    #[arg(long)]
    daspr_bin: Option<PathBuf>,

    /// Path to dASPR rotamer library (`dun2010_mirror.bin`).
    #[arg(long)]
    rotlib: Option<PathBuf>,

    /// Scratch directory for external subprocess files (defaults to /dev/shm on Linux).
    #[arg(long)]
    scratch_dir: Option<PathBuf>,
}

impl DasprCliArgs {
    fn into_daspr_config(self) -> DasprConfig {
        DasprConfig {
            daspr_bin: self.daspr_bin,
            rotlib_path: self.rotlib,
            backend: self.daspr_backend.into(),
            scratch_dir: self.scratch_dir,
        }
    }
}

fn parse_shard_arg(raw: &str) -> Result<ShardSpec, String> {
    let mut parts = raw.trim().split('/');
    let idx = parts
        .next()
        .ok_or_else(|| format!("expected shard format k/M, got '{raw}'"))?
        .parse::<usize>()
        .map_err(|_| format!("invalid shard index in '{raw}'"))?;
    let total = parts
        .next()
        .ok_or_else(|| format!("expected shard format k/M, got '{raw}'"))?
        .parse::<usize>()
        .map_err(|_| format!("invalid shard total in '{raw}'"))?;
    if parts.next().is_some() {
        return Err(format!("expected shard format k/M, got '{raw}'"));
    }
    ShardSpec::new(idx, total)
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Generate a single monomeric beta-helix PDB structure.
    Monomer(MonomerArgs),
    /// Generate a symmetric (Cn/Dn) or heteromeric supercoiled beta-helix bundle PDB structure.
    Bundle(BundleArgs),
    /// Score an existing PDB file with the native BUDE force field.
    Score(ScoreArgs),
    /// Optimise bundle parameters via Differential Evolution with implicit dASPR packing.
    Optimize(Box<OptimizeArgs>),
    /// Systematically probe pairwise L/D side-chain couplings across beta-helix offsets.
    ProbePairs(ProbePairsArgs),
    /// Design stable, handedness-specific repetitive beta-helix sequences (~30 residues).
    DesignSeq(Box<DesignSeqArgs>),
    /// Design water-soluble seam-bearing beta-helices and assess oligomerization via multi-state DE.
    DesignOligomers(Box<DesignOligomersArgs>),
    /// Design two-interface (AB >> AA/BB) asymmetric parallel oligomers (C5-C7) and scale across pools.
    DesignHexamers(Box<DesignHexamersArgs>),
    /// Design single-pass transmembrane (38-48 res) beta-helical oligomers (C4-C7) in implicit bilayer.
    DesignMembrane(Box<DesignMembraneArgs>),
    /// High-throughput cloud/local campaign runner with sharding, diversity clustering, and checkpointing.
    Campaign(Box<CampaignArgs>),
    /// Merge completed sharded JSONL checkpoints into global top-N diverse candidates, FASTA, and PDBs.
    MergeShards(MergeShardsArgs),
    /// Benchmark and compare BUDEFF vs EvoEF2/EvoEF1 on throughput, accuracy, and pair couplings.
    CompareFf(CompareFfArgs),
    /// Explore monomeric Gly/Pro/dipeptide end-capping across beta-helix hosts (`EvoEF2` + `BUDEFF`).
    #[command(name = "cap-screen")]
    CapScreen(CapScreenArgs),
}

#[derive(Debug, Args, Default)]
struct EnergyFlags {
    /// Evaluate force-field energy.
    #[arg(long)]
    energy: bool,

    /// Include full pairwise interaction breakdown in energy output.
    #[arg(long)]
    energy_details: bool,

    /// Emit full energy report as JSON.
    #[arg(long)]
    energy_json: bool,

    /// Force field backend (`bude`, `evoef2`, or `evoef1`).
    #[arg(long, value_enum, default_value_t = CliForceField::Bude)]
    ff: CliForceField,

    /// Override force-field JSON path (defaults to bundled table for the selected `--ff`).
    #[arg(long)]
    force_field: Option<PathBuf>,

    /// Mirror budeff C++ unassigned electrostaticType behavior for exact comparison.
    #[arg(long)]
    legacy_electrostatics: bool,
}

impl EnergyFlags {
    fn enabled(&self) -> bool {
        self.energy || self.energy_details || self.energy_json
    }

    fn load_ff(&self) -> Result<ActiveForceField, Box<dyn std::error::Error>> {
        load_active_ff(self.ff, self.force_field.as_deref())
    }

    fn options(&self) -> EnergyOptions {
        EnergyOptions {
            include_interactions: self.energy_details || self.energy_json,
            no_neighbour_backbone: true,
            legacy_unassigned_electrostatic_type: self.legacy_electrostatics,
        }
    }
}

#[derive(Debug, Args)]
struct MonomerArgs {
    /// Optional YAML monomer configuration file.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Case-encoded sequence (uppercase = L, lowercase = D, uppercase G = Gly).
    #[arg(short, long)]
    sequence: Option<String>,

    /// Parameter preset.
    #[arg(long, value_enum)]
    preset: Option<Preset>,

    /// Cylinder radius (Å) for L-parity Cα atoms.
    #[arg(long)]
    radius_l: Option<f64>,

    /// Cylinder radius (Å) for D-parity Cα atoms.
    #[arg(long)]
    radius_d: Option<f64>,

    /// Base residues per helical turn.
    #[arg(long)]
    res_per_turn: Option<f64>,

    /// Comma-separated per-step residues-per-turn profile (`len == n_res - 1`).
    #[arg(long, value_delimiter = ',')]
    res_per_turn_profile: Option<Vec<f64>>,

    /// Helical handedness.
    #[arg(long, value_enum)]
    handedness: Option<CliHandedness>,

    /// PDB chain identifier.
    #[arg(long)]
    chain: Option<char>,

    /// Keep glycine residues as GLY instead of converting to poly-D/L-Ala.
    #[arg(long)]
    keep_gly: bool,

    /// Pack side chains for the full target sequence using dASPR.
    #[arg(long)]
    pack: bool,

    #[command(flatten)]
    daspr: DasprCliArgs,

    #[command(flatten)]
    energy: EnergyFlags,

    /// Output PDB file path (defaults to stdout).
    #[arg(short, long)]
    output: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct BundleArgs {
    /// Optional YAML bundle configuration file (supports Dn/Cn and heteromeric assemblies).
    #[arg(long)]
    config: Option<PathBuf>,

    /// Bundle symmetry (`none`, `c2`, `d2`, `d3`, ...).
    #[arg(long)]
    symmetry: Option<String>,

    /// Case-encoded sequence for template helix (uppercase = L, lowercase = D, uppercase G = Gly).
    #[arg(short, long)]
    sequence: Option<String>,

    /// Bundle radius (Å) from bundle Z-axis to helix centerline.
    #[arg(long)]
    bundle_radius: Option<f64>,

    /// Signed supercoil pitch (Å): >0 right-handed, <0 left-handed, 0 = straight.
    #[arg(long, allow_hyphen_values = true)]
    pitch: Option<f64>,

    /// Helix rotation φ_Cα (degrees; 0° points inward toward bundle axis).
    #[arg(long, allow_hyphen_values = true)]
    phi_c_alpha: Option<f64>,

    /// Longitudinal offset (Å) relative to helix 0.
    #[arg(long, allow_hyphen_values = true)]
    z_offset: Option<f64>,

    /// Orientation for single/template helix.
    #[arg(long, value_enum)]
    orientation: Option<CliOrientation>,

    /// Supercoil twist coupling mode.
    #[arg(long, value_enum)]
    twist_mode: Option<CliTwistMode>,

    /// Minor helix residues per turn.
    #[arg(long)]
    res_per_turn: Option<f64>,

    /// Minor helix handedness.
    #[arg(long, value_enum)]
    handedness: Option<CliHandedness>,

    /// Keep glycine residues as GLY instead of converting to poly-D/L-Ala.
    #[arg(long)]
    keep_gly: bool,

    /// Pack side chains for the full target sequence(s) using dASPR.
    #[arg(long)]
    pack: bool,

    #[command(flatten)]
    daspr: DasprCliArgs,

    #[command(flatten)]
    energy: EnergyFlags,

    /// Output PDB file path (defaults to stdout).
    #[arg(short, long)]
    output: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct ScoreArgs {
    /// Input PDB file to evaluate.
    pdb: PathBuf,

    /// Scoring mode (defaults to internal for 1 chain, both for multi-chain).
    #[arg(long, value_enum)]
    mode: Option<ScoreMode>,

    #[command(flatten)]
    energy: EnergyFlags,
}

#[derive(Debug, Args)]
struct OptimizeArgs {
    /// Optional YAML optimisation configuration file (supports per-helix heteromeric ranges).
    #[arg(long)]
    config: Option<PathBuf>,

    /// Bundle symmetry (`none`, `c2`, `d2`, `d3`, ...).
    #[arg(long)]
    symmetry: Option<String>,

    /// Case-encoded sequence for template helix (uppercase = L, lowercase = D, uppercase G = Gly).
    #[arg(short, long)]
    sequence: Option<String>,

    /// Mean bundle radius (Å).
    #[arg(long)]
    bundle_radius: Option<f64>,
    /// Half-range (±Å) for bundle radius search.
    #[arg(long)]
    bundle_radius_range: Option<f64>,

    /// Mean signed supercoil pitch (Å).
    #[arg(long, allow_hyphen_values = true)]
    pitch: Option<f64>,
    /// Half-range (±Å) for supercoil pitch search.
    #[arg(long)]
    pitch_range: Option<f64>,

    /// Mean helix rotation φ_Cα (degrees).
    #[arg(long, allow_hyphen_values = true)]
    phi_c_alpha: Option<f64>,
    /// Half-range (±°) for φ_Cα search.
    #[arg(long)]
    phi_c_alpha_range: Option<f64>,

    /// Mean longitudinal offset (Å) relative to helix 0.
    #[arg(long, allow_hyphen_values = true)]
    z_offset: Option<f64>,
    /// Half-range (±Å) for longitudinal offset search.
    #[arg(long)]
    z_offset_range: Option<f64>,

    /// Mean minor helix residues per turn.
    #[arg(long)]
    res_per_turn: Option<f64>,
    /// Half-range for minor residues per turn search.
    #[arg(long)]
    res_per_turn_range: Option<f64>,

    /// Supercoil twist coupling mode.
    #[arg(long, value_enum)]
    twist_mode: Option<CliTwistMode>,

    /// Keep glycine residues as GLY instead of converting to poly-D/L-Ala.
    #[arg(long)]
    keep_gly: bool,

    /// Energy objective to minimise (`internal` default or `interaction`).
    #[arg(long, value_enum)]
    objective: Option<CliOptObjective>,

    /// Population size per DE generation.
    #[arg(long)]
    pop_size: Option<usize>,

    /// Number of DE generations.
    #[arg(long)]
    generations: Option<usize>,

    /// DE crossover probability `[0, 1]`.
    #[arg(long)]
    cxpb: Option<f64>,

    /// DE differential weight (> 0).
    #[arg(long)]
    diff_weight: Option<f64>,

    /// Optional ring neighbourhood radius.
    #[arg(long)]
    neighbours: Option<usize>,

    /// Deterministic PRNG seed.
    #[arg(long)]
    seed: Option<u64>,

    /// Parallel rayon worker threads.
    #[arg(long)]
    threads: Option<usize>,

    #[command(flatten)]
    daspr: DasprCliArgs,

    /// Force field backend (`bude`, `evoef2`, or `evoef1`).
    #[arg(long, value_enum, default_value_t = CliForceField::Bude)]
    ff: CliForceField,

    /// Override force-field JSON path.
    #[arg(long)]
    force_field: Option<PathBuf>,

    /// Mirror budeff C++ unassigned electrostaticType behavior.
    #[arg(long)]
    legacy_electrostatics: bool,

    /// Output PDB path for best packed model.
    #[arg(short, long, default_value = "optimized_best.pdb")]
    output: PathBuf,

    /// Optional file path to save the text optimisation log.
    #[arg(long)]
    log_file: Option<PathBuf>,

    /// Optional CSV file path for full evaluation funnel history.
    #[arg(long)]
    history_csv: Option<PathBuf>,

    /// Optional JSON file path for full evaluation history.
    #[arg(long)]
    history_json: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct ProbePairsArgs {
    /// Optional YAML monomer configuration file supplying host `HelixParams`.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Backbone parameter preset for the host beta-helix.
    #[arg(long, value_enum)]
    preset: Option<Preset>,

    /// Host poly-(L/D-Ala) peptide length.
    #[arg(long, default_value_t = 22)]
    host_length: usize,

    /// Comma-separated relative partner offsets `j - i` to scan.
    #[arg(long, default_value = "-1,1,5,6,7", allow_hyphen_values = true)]
    offsets: String,

    /// Which anchor chirality position(s) to scan.
    #[arg(long, value_enum, default_value = "both")]
    anchor: CliAnchorParity,

    /// Exclude Proline (`P`/`p`) from the scanned residue alphabet.
    #[arg(long)]
    exclude_proline: bool,

    /// Optional comma-separated uppercase one-letter residue subset (e.g. `A,W,D,K,P`).
    #[arg(long)]
    residues: Option<String>,

    /// Primary ranking metric for sorting CSV and summary tables.
    #[arg(long, value_enum, default_value = "dmc")]
    rank_by: CliRankBy,

    /// Number of top/bottom pairs printed per `(anchor, offset)` summary table.
    #[arg(long, default_value_t = 10)]
    top: usize,

    /// Threshold on `max |ddE_L - ddE_D|` for flagging L-vs-D asymmetry.
    #[arg(long, default_value_t = 0.5)]
    parity_max_diff: f64,

    /// Threshold on RMSD(ddE_L, ddE_D) for flagging L-vs-D asymmetry.
    #[arg(long, default_value_t = 0.15)]
    parity_rmsd: f64,

    /// Fail immediately instead of recording NaN if an external dASPR call errors on an isolated pair.
    #[arg(long)]
    strict: bool,

    /// Parallel rayon worker threads.
    #[arg(long)]
    threads: Option<usize>,

    #[command(flatten)]
    daspr: DasprCliArgs,

    /// Force field backend (`bude`, `evoef2`, or `evoef1`).
    #[arg(long, value_enum, default_value_t = CliForceField::Bude)]
    ff: CliForceField,

    /// Override force-field JSON path.
    #[arg(long)]
    force_field: Option<PathBuf>,

    /// Mirror budeff C++ unassigned electrostaticType behavior.
    #[arg(long)]
    legacy_electrostatics: bool,

    /// Output CSV file path containing all ranked pairings and decomposed metrics.
    #[arg(short, long, default_value = "pair_scan_ranked.csv")]
    output: PathBuf,

    /// Optional directory to write per-(anchor, offset) 20x20 matrix CSVs.
    #[arg(long)]
    matrix_dir: Option<PathBuf>,

    /// Optional directory to render heatmap & L-vs-D parity PNG plots via Python/Matplotlib.
    #[arg(long)]
    plot_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct DesignSeqArgs {
    /// Precomputed `probe-pairs` CSV file to build Stage-1 surrogate without re-running `probe-pairs`.
    #[arg(long)]
    pair_csv: Option<PathBuf>,

    /// Handedness under which `--pair-csv` was recorded (default: right).
    #[arg(long, value_enum, default_value = "right")]
    pair_handedness: CliHandedness,

    /// Optional YAML monomer configuration supplying target `HelixParams`.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Target backbone parameter preset.
    #[arg(long, value_enum)]
    preset: Option<Preset>,

    /// Target helical handedness to stabilize relative to its mirror enantiomer decoy.
    #[arg(long, value_enum)]
    target_handedness: Option<CliHandedness>,

    /// Designed peptide length in residues (default 30 = 5 hexapeptide turns).
    #[arg(long, default_value_t = 30)]
    length: usize,

    /// Disable N-terminal acetyl cap (`Ac-`).
    #[arg(long)]
    no_n_cap: bool,

    /// Disable C-terminal primary amide cap (`-NH2`).
    #[arg(long)]
    no_c_cap: bool,

    /// Repeat template mode (`alternating` 12-mer super-repeat or `strict` 6-mer repeat).
    #[arg(long, value_enum, default_value = "alternating")]
    frame_mode: CliFrameMode,

    /// Maximum differing columns between alternating 6-mer halves (`A` and `B`).
    #[arg(long, default_value_t = 2)]
    max_alternating_cols: usize,

    /// Allow Cysteine (`C`/`c`) in designed sequences.
    #[arg(long)]
    allow_cys: bool,

    /// Allow Methionine (`M`/`m`) in designed sequences.
    #[arg(long)]
    allow_met: bool,

    /// Exclude Arginine (`R`/`r`), leaving Lysine as the positive charge option.
    #[arg(long)]
    exclude_arg: bool,

    /// Allow Proline (`P`/`p`) in the repeating core frame.
    #[arg(long)]
    allow_pro: bool,

    /// Allow Proline (`P`/`p`) in the first/last 4 terminal residues during `--refine`.
    #[arg(long)]
    allow_terminal_pro: bool,

    /// Minimum formal net charge (default +1).
    #[arg(long, default_value_t = 1)]
    min_charge: i32,

    /// Maximum formal net charge (default +4).
    #[arg(long, default_value_t = 4)]
    max_charge: i32,

    /// Minimum total Trp + Tyr residue count (default 1).
    #[arg(long, default_value_t = 1)]
    min_trp_tyr: usize,

    /// Optional maximum total aromatic (`Phe` + `Tyr` + `Trp`) count across the sequence.
    #[arg(long)]
    max_aromatic: Option<usize>,

    /// Optional maximum Histidine (`His`) count across the sequence.
    #[arg(long)]
    max_his: Option<usize>,

    /// Optional maximum bulky hydrophobic aliphatic (`Val` + `Leu` + `Ile`) count across the sequence.
    #[arg(long)]
    max_aliphatic: Option<usize>,

    /// Forbid continuous vertical `Val`/`Leu`/`Ile` ladders (`col_a[k]` and `col_b[k]` both in `{V,L,I}`).
    #[arg(long)]
    no_aliphatic_ladders: bool,

    /// Minimum count of soluble polar/charged residues (`S,T,N,Q,H,D,E,K,R`).
    #[arg(long, default_value_t = 0)]
    min_polar: usize,

    /// Handedness specificity weight (`score = E_target - weight * (E_decoy - E_target)`).
    #[arg(long, default_value_t = 0.5)]
    specificity_weight: f64,

    /// Number of Stage-1 Simulated Annealing restarts.
    #[arg(long, default_value_t = 32)]
    sa_restarts: usize,

    /// Steps per Stage-1 Simulated Annealing trajectory.
    #[arg(long, default_value_t = 6000)]
    sa_steps: usize,

    /// Number of Stage-1 Pareto-diverse candidates verified in full 3D (`dASPR` + `BUDEFF`).
    #[arg(long, default_value_t = 25)]
    top_k_3d: usize,

    /// Polish first/last 4 residues of top candidates directly in 3D (`dASPR` + `BUDEFF`).
    #[arg(long)]
    refine: bool,

    /// Number of top 3D candidates refined when `--refine` is active.
    #[arg(long, default_value_t = 4)]
    refine_top_n: usize,

    /// Number of top candidates displayed to stdout.
    #[arg(long, default_value_t = 10)]
    top: usize,

    /// Deterministic Stage-1 PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Screen top monomers against C2/D1 homodimerization (`--check-monomer-specificity`).
    #[arg(long)]
    check_monomer_specificity: bool,

    /// Maximum stereochemical sequence identity during top-K diversity pruning (default 0.85).
    #[arg(long, default_value_t = 0.85)]
    max_seq_identity: f64,

    /// Checkpoint directory for JSONL campaign recovery.
    #[arg(long)]
    checkpoint_dir: Option<PathBuf>,

    /// Resume from existing JSONL checkpoints.
    #[arg(long)]
    resume: bool,

    /// Work shard specification `k/M`.
    #[arg(long)]
    shard: Option<String>,

    /// Parallel rayon worker threads.
    #[arg(long)]
    threads: Option<usize>,

    #[command(flatten)]
    daspr: DasprCliArgs,

    /// Force field backend (`bude`, `evoef2`, or `evoef1`).
    #[arg(long, value_enum, default_value_t = CliForceField::Bude)]
    ff: CliForceField,

    /// Override force-field JSON path.
    #[arg(long)]
    force_field: Option<PathBuf>,

    /// Mirror budeff C++ unassigned electrostaticType behavior.
    #[arg(long)]
    legacy_electrostatics: bool,

    /// Ranked CSV output path.
    #[arg(short, long, default_value = "designed_sequences.csv")]
    output: PathBuf,

    /// Optional directory to write packed 3D target & mirror-decoy PDBs for top candidates.
    #[arg(long)]
    pdb_dir: Option<PathBuf>,

    /// Optional output PNG path for Stability vs Handedness Pareto plot.
    #[arg(long)]
    plot: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct DesignOligomersArgs {
    /// Precomputed `probe-pairs` CSV file to build Stage-1 surrogate without re-running `probe-pairs`.
    #[arg(long)]
    pair_csv: Option<PathBuf>,

    /// Handedness under which `--pair-csv` was recorded (default: right).
    #[arg(long, value_enum, default_value = "right")]
    pair_handedness: CliHandedness,

    /// Optional YAML monomer configuration supplying target `HelixParams`.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Target backbone parameter preset.
    #[arg(long, value_enum)]
    preset: Option<Preset>,

    /// Designed peptide length (recommended 28-30; default 30).
    #[arg(long, default_value_t = 30)]
    length: usize,

    /// Disable N-terminal acetyl cap (`Ac-`).
    #[arg(long)]
    no_n_cap: bool,

    /// Disable C-terminal primary amide cap (`-NH2`).
    #[arg(long)]
    no_c_cap: bool,

    /// Hydrophobic seam repeating step pattern.
    #[arg(long, value_enum, default_value = "both")]
    seam_pattern: CliSeamPattern,

    /// Lateral seam width (1 residue/turn vs 2-residue L+D pair/turn).
    #[arg(long, value_enum, default_value = "both")]
    seam_width: CliSeamWidth,

    /// Seam residue composition (`aliphatic` = I/L/V, `mixed` = I/L/V + W/Y/F).
    #[arg(long, value_enum, default_value = "both")]
    seam_comp: CliSeamComp,

    /// Seam-flanking charge edge grammar (`parallel` default).
    #[arg(long, value_enum, default_value = "parallel")]
    edge_pattern: CliEdgePattern,

    /// Exclude Arginine (`R`/`r`), leaving Lysine as the positive charge option.
    #[arg(long)]
    exclude_arg: bool,

    /// Skip adding terminal Trp on pure aliphatic seams.
    #[arg(long)]
    no_terminal_wy: bool,

    /// Minimum right-handed monomer gap `E_left - E_right` for gating (default 5.0).
    #[arg(long, default_value_t = 5.0)]
    min_hand_gap: f64,

    /// Stage-1 SA restarts per `(pattern, width, comp, edge)` class.
    #[arg(long, default_value_t = 6)]
    sa_restarts: usize,

    /// Stage-1 SA steps per restart.
    #[arg(long, default_value_t = 2500)]
    sa_steps: usize,

    /// Top diverse monomers carried into multi-state 3D oligomer optimization.
    #[arg(long, default_value_t = 6)]
    top_monomers: usize,

    /// Comma-separated oligomer symmetry states to optimize (supports `c2,d1,c3,d2,c4,c6,d3`).
    #[arg(long, default_value = "c2,d1,c3,d2,c4")]
    states: String,

    /// Skip the coarse 2D `(bundle_radius, pitch)` pre-screen before DE.
    #[arg(long)]
    skip_coarse: bool,

    /// DE population size per oligomer state optimization.
    #[arg(long, default_value_t = 14)]
    de_pop: usize,

    /// DE generations per oligomer state optimization.
    #[arg(long, default_value_t = 12)]
    de_gens: usize,

    /// Per-chain tail energy drop threshold flagging `still_minimizing` (default 0.25).
    #[arg(long, default_value_t = 0.25)]
    tail_drop_tol: f64,

    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Parallel rayon worker threads.
    #[arg(long)]
    threads: Option<usize>,

    #[command(flatten)]
    daspr: DasprCliArgs,

    /// Force field backend (`bude`, `evoef2`, or `evoef1`).
    #[arg(long, value_enum, default_value_t = CliForceField::Bude)]
    ff: CliForceField,

    /// Override force-field JSON path.
    #[arg(long)]
    force_field: Option<PathBuf>,

    /// Mirror budeff C++ unassigned electrostaticType behavior.
    #[arg(long)]
    legacy_electrostatics: bool,

    /// Output directory for `monomer_screen.csv`, `oligomer_screen.csv`, PDBs, and optional plot.
    #[arg(short, long, default_value = "oligomer_workflow_out")]
    output_dir: PathBuf,

    /// Generate `oligomer_landscape.png` heatmap and selectivity plot in `--output-dir`.
    #[arg(long)]
    plot: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliHexRegister {
    /// 6-residue `abcdef` register (`a,d` aliphatic; `b,c` aromatic/polar; `e,f` polar) + `Ser`-masked AB/AA/BB dimers + SASA.
    Abcdef,
    /// Two-interface `(A, Lumen, B)` sector layout with aromatic/salt-bridge lumen modes.
    Lumen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliAbcdefRoleMode {
    /// Small `(A/S/T)` at `a, d`; one of `(b, c)` aliphatic (`I/L/V`), the other capped aromatics (`W/Y/F`) + polar.
    SmallAd,
    /// Legacy aliphatic `(I/L/V)` at `a, d`; mixed aromatics + uncharged polar at `b, c`.
    AliphaticAd,
    /// Pooled exploration combining both `SmallAdSplitBc` and `AliphaticAdClassic`.
    Both,
}

#[derive(Debug, Args)]
struct DesignHexamersArgs {
    /// Design register workflow (`abcdef` with `Ser`-masked dimers & SASA, or `lumen`).
    #[arg(long, value_enum, default_value = "abcdef")]
    register: CliHexRegister,

    /// Register role grammar for `--register abcdef` (`small-ad`, `aliphatic-ad`, or `both`).
    #[arg(long, value_enum, default_value = "small-ad")]
    role_mode: CliAbcdefRoleMode,

    /// Minimum total aromatic (`W/Y/F`) residues per peptide in `--register abcdef`.
    #[arg(long, default_value_t = 1)]
    min_aromatics: usize,

    /// Maximum total aromatic (`W/Y/F`) residues per peptide in `--register abcdef`.
    #[arg(long, default_value_t = 2)]
    max_aromatics: usize,

    /// Minimum parallel chain count for high-oligomer targets (`5` = strictly `> tetramer`).
    #[arg(long, default_value_t = 5)]
    min_target_chains: usize,

    /// Maximum parallel chain count for pooled high-oligomer targets (`7` = up to heptamer `C7`).
    #[arg(long, default_value_t = 7)]
    max_target_chains: usize,
    /// Precomputed `probe-pairs` CSV file to build Stage-1 surrogate without re-running `probe-pairs`.
    #[arg(long)]
    pair_csv: Option<PathBuf>,

    /// Handedness under which `--pair-csv` was recorded (default: right).
    #[arg(long, value_enum, default_value = "right")]
    pair_handedness: CliHandedness,

    /// Optional YAML monomer configuration supplying target `HelixParams`.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Target backbone parameter preset.
    #[arg(long, value_enum)]
    preset: Option<Preset>,

    /// Designed peptide length (recommended 28-30; default 30).
    #[arg(long, default_value_t = 30)]
    length: usize,

    /// Target parallel cyclic oligomer stoichiometry (default `6` for C6).
    #[arg(long, default_value_t = 6)]
    target_n: usize,

    /// Disable N-terminal acetyl cap (`Ac-`).
    #[arg(long)]
    no_n_cap: bool,

    /// Disable C-terminal primary amide cap (`-NH2`).
    #[arg(long)]
    no_c_cap: bool,

    /// Seam repeating step schedule (`strict6`, `staggered6676`, or `both`).
    #[arg(long, value_enum, default_value = "both")]
    seam_pattern: CliSeamPattern,

    /// Comma-separated central lumen chemistries (`aromatic`, `salt-bridge`, `polar`).
    #[arg(long, default_value = "aromatic,salt-bridge")]
    lumen_mode: String,

    /// Exclude Arginine (`R`/`r`), leaving Lysine as positive option.
    #[arg(long)]
    exclude_arg: bool,

    /// Minimum right-handed monomer gap `E_left - E_right` (default 5.0).
    #[arg(long, default_value_t = 5.0)]
    min_hand_gap: f64,

    /// Stage-1 SA restarts per `(seam_pattern, lumen_mode)` class.
    #[arg(long, default_value_t = 10)]
    sa_restarts: usize,

    /// Stage-1 SA steps per restart.
    #[arg(long, default_value_t = 2500)]
    sa_steps: usize,

    /// Monomer-gated sequences pushed through flat-parallel Stage 3A coarse multi-state screen.
    #[arg(long, default_value_t = 20)]
    coarse_pool: usize,

    /// Top coarse-screen winners promoted to full Stage 3B DE optimization.
    #[arg(long, default_value_t = 8)]
    top_de: usize,

    /// Comma-separated targets (supports `c2_aa,c2_bb,c2,c3,c4,c5,c6,c7,c8,d2,d3`).
    #[arg(long, default_value = "c2_aa,c2_bb,c2,c3,c4,c5,c6,c7,c8,d2,d3")]
    states: String,

    /// Minimum buried side-chain hydrophobic SASA (Å^2/chain) preferred in `AB_het` (`abcdef` mode).
    #[arg(long, default_value_t = 60.0)]
    min_ab_hydro_sasa: f64,

    /// Weight on buried side-chain hydrophobic SASA (Å^2/chain) during Stage-3A `abcdef` triage.
    #[arg(long, default_value_t = 0.15)]
    sasa_weight: f64,

    /// DE population size for Stage-3A `Ser`-masked `AB/AA/BB` dimers (`abcdef` mode).
    #[arg(long, default_value_t = 12)]
    dimer_de_pop: usize,

    /// DE generations for Stage-3A `Ser`-masked `AB/AA/BB` dimers (`abcdef` mode).
    #[arg(long, default_value_t = 8)]
    dimer_de_gens: usize,

    /// DE population size per promoted `(candidate, state)` refinement.
    #[arg(long, default_value_t = 16)]
    de_pop: usize,

    /// DE generations per promoted `(candidate, state)` refinement.
    #[arg(long, default_value_t = 12)]
    de_gens: usize,

    /// Optional DE early-stopping generation patience.
    #[arg(long)]
    early_stop_patience: Option<usize>,

    /// Maximum stereochemical sequence identity allowed during diverse Stage 3B selection (default 0.85).
    #[arg(long, default_value_t = 0.85)]
    max_seq_identity: f64,

    /// Per-chain tail energy drop threshold flagging `still_minimizing` (default 0.25).
    #[arg(long, default_value_t = 0.25)]
    tail_drop_tol: f64,

    /// Checkpoint directory for JSONL campaign recovery.
    #[arg(long)]
    checkpoint_dir: Option<PathBuf>,

    /// Resume from existing JSONL checkpoints.
    #[arg(long)]
    resume: bool,

    /// Work shard specification `k/M`.
    #[arg(long)]
    shard: Option<String>,

    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Parallel rayon worker threads.
    #[arg(long)]
    threads: Option<usize>,

    #[command(flatten)]
    daspr: DasprCliArgs,

    /// Force field backend (`bude`, `evoef2`, or `evoef1`).
    #[arg(long, value_enum, default_value_t = CliForceField::Bude)]
    ff: CliForceField,

    /// Override force-field JSON path.
    #[arg(long)]
    force_field: Option<PathBuf>,

    /// Mirror budeff C++ unassigned electrostaticType behavior.
    #[arg(long)]
    legacy_electrostatics: bool,

    /// Output directory for `monomer_screen.csv`, `coarse_screen.csv`, `hexamer_screen.csv`, PDBs, and optional plot.
    #[arg(short, long, default_value = "hexamer_workflow_out")]
    output_dir: PathBuf,

    /// Generate `hexamer_landscape.png` heatmap and pore/selectivity plot in `--output-dir`.
    #[arg(long)]
    plot: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliCampaignGoal {
    /// Goal (i): water-soluble monomeric right-handed beta-helices (~30 res).
    Monomer,
    /// Goal (ii): water-soluble higher-order oligomers (C5-C7).
    WaterOligomer,
    /// Goal (ii-b): repetitive 3-residue triad water-soluble trimers/tetramers (C3, C4, D2).
    WaterTrimerTetramer,
    /// Goal (ii-c): repetitive 3-residue triad water-soluble dimers/trimers/tetramers (C2, D1, C3, D2, C4).
    WaterDimerTrimerTetramer,
    /// Goal (ii-d): MAP-Elites memetic GA targeting parallel C4 tetramers across repeat tiers and aromatic placements.
    WaterC4Ga,
    /// Goal (iii): transmembrane single-pass oligomers (38-48 res, C4-C7).
    MembraneOligomer,
}

impl CliCampaignGoal {
    fn slug(self) -> &'static str {
        match self {
            Self::Monomer => "monomer",
            Self::WaterOligomer => "water_oligomer",
            Self::WaterTrimerTetramer => "water_trimer_tetramer",
            Self::WaterDimerTrimerTetramer => "water_dimer_trimer_tetramer",
            Self::WaterC4Ga => "water_c4_ga",
            Self::MembraneOligomer => "membrane_oligomer",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliRepeatMode {
    Free,
    #[value(name = "6x4")]
    Repeat6x4,
    #[value(name = "6766")]
    Repeat6766,
    Both,
}

impl CliRepeatMode {
    fn label(self) -> &'static str {
        match self {
            Self::Free => "free",
            Self::Repeat6x4 => "6x4",
            Self::Repeat6766 => "6766",
            Self::Both => "both",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
enum CliStabilityScoreMode {
    /// Extensive per-chain objective rewarding raw interaction energy and buried hydrophobic SASA (Å²/chain).
    #[default]
    Extensive,
    /// Size-normalised per-side-chain-heavy-atom packing-quality objective.
    PerAtom,
}

impl From<CliStabilityScoreMode> for StabilityScoreMode {
    fn from(m: CliStabilityScoreMode) -> Self {
        match m {
            CliStabilityScoreMode::Extensive => Self::Extensive,
            CliStabilityScoreMode::PerAtom => Self::PerAtom,
        }
    }
}

#[derive(Debug, Args)]
struct DesignMembraneArgs {
    /// Precomputed `probe-pairs` CSV file to build Stage-1 surrogate without re-running `probe-pairs`.
    #[arg(long)]
    pair_csv: Option<PathBuf>,

    /// Handedness under which `--pair-csv` was recorded (default: right).
    #[arg(long, value_enum, default_value = "right")]
    pair_handedness: CliHandedness,

    /// Optional YAML monomer configuration supplying target `HelixParams`.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Target backbone parameter preset.
    #[arg(long, value_enum)]
    preset: Option<Preset>,

    /// Transmembrane peptide length (38-48; default 42).
    #[arg(long, default_value_t = 42)]
    length: usize,

    /// Minimum target parallel cyclic stoichiometry (default `4` for C4-C7).
    #[arg(long, default_value_t = 4)]
    target_min_n: usize,

    /// Maximum target parallel cyclic stoichiometry (default `7` for C4-C7).
    #[arg(long, default_value_t = 7)]
    target_max_n: usize,

    /// Disable N-terminal acetyl cap (`Ac-`).
    #[arg(long)]
    no_n_cap: bool,

    /// Disable C-terminal primary amide cap (`-NH2`).
    #[arg(long)]
    no_c_cap: bool,

    /// Comma-separated transmembrane oligomer states (`C2..C8,D2,D3`).
    #[arg(long, default_value = "C2,C3,C4,C5,C6,C7,C8,D2,D3")]
    states: String,

    /// Comma-separated interface packing grammars (`steric-zipper,polar-hbond`).
    #[arg(long, default_value = "steric-zipper,polar-hbond")]
    interface_grammars: String,

    /// Comma-separated central pore lumen grammars (`neutral-pore,ion-selectivity`).
    #[arg(long, default_value = "neutral-pore,ion-selectivity")]
    lumen_grammars: String,

    /// Minimum right-handed monomer gap `E_left - E_right` (default 5.0).
    #[arg(long, default_value_t = 5.0)]
    min_hand_gap: f64,

    /// Maximum bilayer insertion free energy dG_insert (kcal/mol, default -5.0).
    #[arg(long, default_value_t = -5.0, allow_hyphen_values = true)]
    max_dg_insert: f64,

    /// Minimum transmembrane pore diameter (Å, default 3.5).
    #[arg(long, default_value_t = 3.5)]
    min_pore_diameter: f64,

    #[arg(long, default_value_t = 8)]
    sa_restarts: usize,

    #[arg(long, default_value_t = 2000)]
    sa_steps: usize,

    #[arg(long, default_value_t = 20)]
    coarse_pool: usize,

    #[arg(long, default_value_t = 8)]
    top_de: usize,

    #[arg(long, default_value_t = 16)]
    de_pop: usize,

    #[arg(long, default_value_t = 10)]
    de_gens: usize,

    #[arg(long)]
    early_stop_patience: Option<usize>,

    #[arg(long, default_value_t = 0.85)]
    max_seq_identity: f64,

    #[arg(long)]
    checkpoint_dir: Option<PathBuf>,

    #[arg(long)]
    resume: bool,

    #[arg(long)]
    shard: Option<String>,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    #[arg(long)]
    threads: Option<usize>,

    #[command(flatten)]
    daspr: DasprCliArgs,

    #[arg(long, value_enum, default_value_t = CliForceField::Bude)]
    ff: CliForceField,

    #[arg(long)]
    force_field: Option<PathBuf>,

    #[arg(long)]
    legacy_electrostatics: bool,

    #[arg(short, long, default_value = "membrane_workflow_out")]
    output_dir: PathBuf,

    #[arg(long)]
    plot: bool,
}

#[derive(Debug, Args)]
struct CampaignArgs {
    /// Experimental design campaign goal.
    #[arg(long, value_enum)]
    goal: CliCampaignGoal,

    /// Target number of diverse experimental candidates to select (default 100).
    #[arg(long, default_value_t = 100)]
    target_candidates: usize,

    /// Output directory for `top{N}_candidates.csv`, `top{N}_order.fasta`, `pdbs/`, and `manifest.json`.
    #[arg(short, long, default_value = "campaign_out")]
    out_dir: PathBuf,

    /// Resumable checkpoint directory (defaults to `<out-dir>/checkpoints`).
    #[arg(long)]
    checkpoint_dir: Option<PathBuf>,

    /// Skip already-checkpointed tasks on resume.
    #[arg(long)]
    resume: bool,

    /// Work shard specification `k/M`.
    #[arg(long)]
    shard: Option<String>,

    /// Maximum stereochemical sequence identity during top-N diversity clustering (default 0.85).
    #[arg(long, default_value_t = 0.85)]
    max_seq_identity: f64,

    /// Sequence length (defaults to 30 for monomer/water-oligomer, 24/25 for water-trimer-tetramer, 42 for membrane-oligomer).
    #[arg(long)]
    length: Option<usize>,

    /// Repeat schedule mode (`free`, `6x4`, `6766`, or `both`; defaults to `both` for `water-trimer-tetramer`, `free` otherwise).
    #[arg(long, value_enum)]
    repeat_mode: Option<CliRepeatMode>,

    #[arg(long)]
    pair_csv: Option<PathBuf>,

    #[arg(long, value_enum, default_value = "right")]
    pair_handedness: CliHandedness,

    #[arg(long)]
    config: Option<PathBuf>,

    #[arg(long, value_enum)]
    preset: Option<Preset>,

    #[arg(long)]
    sa_restarts: Option<usize>,

    #[arg(long)]
    sa_steps: Option<usize>,

    #[arg(long)]
    coarse_pool: Option<usize>,

    #[arg(long)]
    top_de: Option<usize>,

    #[arg(long)]
    de_pop: Option<usize>,

    #[arg(long)]
    de_gens: Option<usize>,

    #[arg(long)]
    early_stop_patience: Option<usize>,

    #[arg(long, default_value_t = 42)]
    seed: u64,

    #[arg(long)]
    threads: Option<usize>,

    #[command(flatten)]
    daspr: DasprCliArgs,

    #[arg(long, value_enum, default_value_t = CliForceField::Bude)]
    ff: CliForceField,

    #[arg(long)]
    force_field: Option<PathBuf>,

    #[arg(long)]
    legacy_electrostatics: bool,

    /// Hard-exclude R, H, and T for synthesis-friendly SPPS sequences (favoring K, N, S).
    #[arg(long)]
    synthesis_friendly: bool,

    /// Comma-separated one-letter amino acid codes to hard-exclude (e.g. `R,H,T`).
    #[arg(long)]
    exclude_aa: Option<String>,

    /// Exclude Arginine (`R`/`r`), favoring Lysine (`K`/`k`).
    #[arg(long)]
    exclude_arg: bool,

    /// Promote dimers (`C2`, `D1`) into target states alongside trimers/tetramers (`C3`, `D2`, `C4`).
    #[arg(long)]
    include_dimers: bool,

    /// Comma-separated target oligomer states override (e.g. `C2,D1,C3,D2,C4`).
    #[arg(long)]
    target_states: Option<String>,

    /// Comma-separated triad center classes to scan (`aliphatic`, `aromatic`, `trp`, `periph_trp`, `periph_trp_dual`, `periph_aromatic`).
    #[arg(long)]
    center_classes: Option<String>,

    /// Comma-separated tryptophan loads in repeat units for the `trp` center class (e.g. `1,2,4`).
    #[arg(long)]
    trp_loads: Option<String>,

    /// Triad ranking score mode (`extensive` default vs `per-atom`).
    #[arg(long, value_enum, default_value_t = CliStabilityScoreMode::Extensive)]
    score_mode: CliStabilityScoreMode,

    /// Weight on inter-chain energy in the triad stability score.
    #[arg(long, default_value_t = 0.5)]
    interface_weight: f64,

    /// Weight on buried side-chain hydrophobic fraction in `per-atom` mode.
    #[arg(long, default_value_t = 1.0)]
    pack_weight: f64,

    /// Weight on buried side-chain hydrophobic SASA (Å²/chain) in `extensive` mode.
    #[arg(long, default_value_t = 0.15)]
    sasa_weight: f64,

    /// Weight on the target-vs-competitor selectivity gap in the triad stability score.
    #[arg(long, default_value_t = 0.35)]
    selectivity_weight: f64,

    /// Weight on coarse selectivity gap during Stage-3A triad DE promotion.
    #[arg(long, default_value_t = 1.0)]
    coarse_selectivity_weight: f64,

    /// Stage-1 SA bonus per A/S/T outer triad residue (default 0.0).
    #[arg(long, default_value_t = 0.0)]
    small_outer_bonus: f64,

    /// Maximum allowed DE azimuthal deviation (deg) from `aligned_phi_deg` (default 30.0).
    #[arg(long, default_value_t = 30.0)]
    max_phi_dev: f64,

    /// Leave competitor states (`C2, D1, C5, C6, D3`) unlocked (`±45°`/`±180°`) instead of applying `--max-phi-dev`.
    #[arg(long)]
    unlock_competitor_phi: bool,

    /// Minimum `buried_sc_hydro_sasa / buried_total_sasa` ratio required for a core-in topology (default 0.60).
    #[arg(long, default_value_t = 0.60)]
    min_buried_hydro_ratio: f64,

    /// Optional minimum buried side-chain hydrophobic SASA (Å²/chain) gate (default 0.0).
    #[arg(long, default_value_t = 0.0)]
    min_hydro_sasa: f64,

    /// GA population size for `--goal water-c4-ga` (default 80).
    #[arg(long, default_value_t = 80)]
    ga_pop: usize,

    /// GA generations for `--goal water-c4-ga` (default 40).
    #[arg(long, default_value_t = 40)]
    ga_gens: usize,

    /// Minimum total aromatic residues (`F/Y/W`) per chain in `--goal water-c4-ga` (default 1).
    #[arg(long, default_value_t = 1)]
    min_aromatics: usize,

    /// Maximum total aromatic residues (`F/Y/W`) per chain in `--goal water-c4-ga` (default 4).
    #[arg(long, default_value_t = 4)]
    max_aromatics: usize,

    /// Minimum `Trp + Tyr` residues per chain in `--goal water-c4-ga` (default 1).
    #[arg(long, default_value_t = 1)]
    min_trp_tyr: usize,

    /// Minimum `Trp` residues per chain in `--goal water-c4-ga` (default 0).
    #[arg(long, default_value_t = 0)]
    min_trp: usize,

    /// Comma-separated repeat tiers for `--goal water-c4-ga` (`strict_4x,period_2,free_axial`).
    #[arg(long)]
    ga_repeat_tiers: Option<String>,

    /// Comma-separated allowed placement families for `--goal water-c4-ga`
    /// (`periph_right,periph_left,dual_rim,center_only,core_and_rim`).
    #[arg(long)]
    ga_pattern_families: Option<String>,

    /// GA fitness bonus (kcal/mol) per inter-chain aromatic–aromatic contact/chain in `--goal water-c4-ga` (default 0.0).
    #[arg(long, default_value_t = 0.0)]
    arom_contact_weight: f64,

    /// Minimum required inter-chain aromatic–aromatic ring pairs (`<= 4.5 Å`, centroid `<= 6.5 Å`) in `C4` (default 0).
    #[arg(long, default_value_t = 0)]
    min_arom_contacts: usize,

    /// Probability bias in `[0, 1]` toward `Ile` for aliphatic `center` positions in `--goal water-c4-ga` (default 0.0).
    #[arg(long, default_value_t = 0.0)]
    ga_ile_core_bias: f64,

    /// Require `1..=2` `Trp` residues in `center_only` cores for `--goal water-c4-ga`.
    #[arg(long)]
    ga_center_require_trp: bool,

    /// Append pre-relaxed Tier-2 end caps (`Ac-PG-...-Np-NH2` / `-nG-NH2`) for `--goal water-c4-ga`.
    #[arg(long)]
    ga_append_endcaps: bool,

    #[arg(long)]
    plot: bool,
}

#[derive(Debug, Args)]
struct MergeShardsArgs {
    /// Campaign goal whose checkpoint shards to merge.
    #[arg(long, value_enum)]
    goal: CliCampaignGoal,

    /// Checkpoint directory containing `*.jsonl` shard files.
    #[arg(long)]
    checkpoint_dir: PathBuf,

    /// Output directory for merged `top{N}_candidates.csv`, `top{N}_order.fasta`, and `pdbs/`.
    #[arg(short, long, default_value = "merged_out")]
    out_dir: PathBuf,

    /// Target diverse candidate count (default 100).
    #[arg(long, default_value_t = 100)]
    target_candidates: usize,

    /// Maximum stereochemical sequence identity (default 0.85).
    #[arg(long, default_value_t = 0.85)]
    max_seq_identity: f64,
}

#[derive(Debug, Args)]
struct CompareFfArgs {
    /// Optional output directory for `compare_ff_summary.json` and `compare_ff_report.md`.
    #[arg(long)]
    out_dir: Option<PathBuf>,

    /// Number of sequential timing iterations per structure (default 50).
    #[arg(long, default_value_t = 50)]
    iters: usize,

    /// Include full 20x20 `probe-pairs` correlation comparison (takes longer).
    #[arg(long)]
    include_probe: bool,

    /// Skip `D2` gramicidin Differential Evolution optimization benchmark.
    #[arg(long)]
    skip_optimize: bool,

    /// Deterministic seed for optimization comparison.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Parallel rayon worker threads.
    #[arg(long)]
    threads: Option<usize>,

    #[command(flatten)]
    daspr: DasprCliArgs,
}

#[derive(Debug, Args)]
struct CapScreenArgs {
    /// Output directory for `endcap_parametric.csv`, `endcap_relaxed.csv`, and relaxed PDBs.
    #[arg(long, default_value = "endcap_screen")]
    out_dir: PathBuf,

    /// Skip Tier-2 non-helical terminal dihedral DE relaxation.
    #[arg(long)]
    no_relax: bool,

    /// DE population size for Tier-2 terminal dihedral relaxation (default 20).
    #[arg(long, default_value_t = 20)]
    relax_pop: usize,

    /// DE generations for Tier-2 terminal dihedral relaxation (default 20).
    #[arg(long, default_value_t = 20)]
    relax_gens: usize,

    /// Deterministic PRNG seed (default 42).
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Parallel rayon worker threads.
    #[arg(long)]
    threads: Option<usize>,

    /// Render `endcap_summary.png` via `scripts/plot_endcap_summary.py`.
    #[arg(long)]
    plot: bool,

    #[command(flatten)]
    daspr: DasprCliArgs,
}

fn default_sequence(preset: Preset) -> &'static str {
    match preset {
        Preset::Beta63 | Preset::Gramicidin => "AaAaAaAaAaAaAaA",
        Preset::Polytheonamide => "AAaAaAaAaAaAaAaAaAaAaAaAaAaAaAaAaAaAaAaAaAaAaAaA",
    }
}

fn open_output(path: Option<PathBuf>) -> io::Result<Box<dyn Write>> {
    match path {
        Some(p) => Ok(Box::new(BufWriter::new(File::create(p)?))),
        None => Ok(Box::new(BufWriter::new(io::stdout().lock()))),
    }
}

fn write_score_text(
    writer: &mut impl Write,
    label: &str,
    score: &EnergyScore,
    show_details: bool,
) -> io::Result<()> {
    writeln!(writer, "{label}: {score}")?;
    if let Some(ev) = &score.evoef2
        && show_details
    {
        writeln!(
            writer,
            "  evoef2_terms: vdw_att={:.3} vdw_rep={:.3} elec={:.3} desolv_p={:.3} desolv_h={:.3} hb_bbbb={:.3} hb_scbb={:.3} hb_scsc={:.3} ssbond={:.3} ref={:.3} rot={:.3}",
            ev.vdw_att,
            ev.vdw_rep,
            ev.elec,
            ev.desolv_polar,
            ev.desolv_hydro,
            ev.hb_bb_bb,
            ev.hb_sc_bb,
            ev.hb_sc_sc,
            ev.ssbond,
            ev.reference,
            ev.rotamer,
        )?;
    }
    if !score.unparameterized_atoms.is_empty() {
        writeln!(
            writer,
            "  unparameterized_atoms ({}): {}",
            score.unparameterized_atoms.len(),
            score.unparameterized_atoms.join(", ")
        )?;
    }
    if show_details {
        for inter in &score.interactions {
            writeln!(
                writer,
                "  {}:{} {} {} <-> {}:{} {} {} d={:.3} st={:.3} de={:.3} ch={:.3}",
                inter.chain_a,
                inter.seq_id_a,
                inter.res_name_a,
                inter.atom_name_a,
                inter.chain_b,
                inter.seq_id_b,
                inter.res_name_b,
                inter.atom_name_b,
                inter.distance,
                inter.steric,
                inter.desolvation,
                inter.charge
            )?;
        }
    }
    Ok(())
}

fn emit_monomer_energy(
    writer: &mut impl Write,
    flags: &EnergyFlags,
    score: &EnergyScore,
) -> Result<(), Box<dyn std::error::Error>> {
    if flags.energy_json {
        writeln!(writer, "{}", serde_json::to_string_pretty(score)?)?;
    } else {
        write_score_text(writer, "internal", score, flags.energy_details)?;
    }
    writer.flush()?;
    Ok(())
}

fn emit_bundle_energy(
    writer: &mut impl Write,
    flags: &EnergyFlags,
    report: &BundleEnergyReport,
) -> Result<(), Box<dyn std::error::Error>> {
    if flags.energy_json {
        writeln!(writer, "{}", serde_json::to_string_pretty(report)?)?;
    } else {
        write_score_text(writer, "internal", &report.internal, flags.energy_details)?;
        write_score_text(
            writer,
            "interaction",
            &report.interaction,
            flags.energy_details,
        )?;
    }
    writer.flush()?;
    Ok(())
}

fn run_monomer(args: MonomerArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut spec = match args.config {
        Some(path) => serde_yml::from_str::<MonomerSpec>(&fs::read_to_string(path)?)?,
        None => MonomerSpec::default(),
    };

    if let Some(preset) = args.preset {
        spec.params = match preset {
            Preset::Beta63 => HelixParams::beta_6_3(),
            Preset::Gramicidin => HelixParams::beta_6_3_gramicidin(),
            Preset::Polytheonamide => HelixParams::beta_6_3_polytheonamide(),
        };
        if args.sequence.is_none() {
            spec.sequence = default_sequence(preset).to_string();
        }
    }
    if let Some(s) = args.sequence {
        spec.sequence = s;
    }
    if let Some(r) = args.radius_l {
        spec.params.radius_l = r;
    }
    if let Some(r) = args.radius_d {
        spec.params.radius_d = r;
    }
    if let Some(n) = args.res_per_turn {
        spec.params.residues_per_turn = n;
    }
    if let Some(prof) = args.res_per_turn_profile {
        spec.params.residues_per_turn_profile = Some(prof);
    }
    if let Some(h) = args.handedness {
        spec.params.handedness = h.into();
    }
    if let Some(ch) = args.chain {
        spec.chain_id = ch;
    }
    if args.keep_gly {
        spec.keep_gly = true;
    }
    if args.pack {
        spec.pack = true;
    }

    let target_seq = Sequence::parse(&spec.sequence)?;
    let backbone_seq = target_seq.as_poly_ala(spec.keep_gly || spec.pack);
    let chain = build_beta_helix(&backbone_seq, &spec.params, spec.chain_id)?;
    let pdb_text = if spec.pack {
        let daspr_cfg = args.daspr.into_daspr_config();
        pack_chain(&chain, &target_seq, &daspr_cfg)?
    } else {
        to_pdb_string(&chain)
    };

    let mut writer = open_output(args.output)?;
    writer.write_all(pdb_text.as_bytes())?;
    writer.flush()?;

    if args.energy.enabled() {
        let ff = args.energy.load_ff()?;
        let structure = if spec.pack {
            ScoredStructure::from_pdb_str(&pdb_text)?
        } else {
            ScoredStructure::from_chain(&chain)
        };
        let score = internal_energy(&structure, &ff, &args.energy.options());
        let mut stderr = io::stderr().lock();
        emit_monomer_energy(&mut stderr, &args.energy, &score)?;
    }

    Ok(())
}

fn run_bundle(args: BundleArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut spec = match args.config {
        Some(path) => serde_yml::from_str::<BundleSpec>(&fs::read_to_string(path)?)?,
        None => BundleSpec {
            symmetry: Symmetry::Dn(2),
            keep_gly: false,
            pack: false,
            helices: vec![HelixPlacementParams::default()],
        },
    };

    if let Some(sym) = args.symmetry {
        spec.symmetry = sym.parse()?;
    }
    if args.keep_gly {
        spec.keep_gly = true;
    }
    if args.pack {
        spec.pack = true;
    }
    if let Some(tpl) = spec.helices.first_mut() {
        if let Some(s) = args.sequence {
            tpl.sequence = s;
        }
        if let Some(r) = args.bundle_radius {
            tpl.bundle_radius = r;
        }
        if let Some(p) = args.pitch {
            tpl.pitch = Some(p);
        }
        if let Some(phi) = args.phi_c_alpha {
            tpl.phi_c_alpha_deg = phi;
        }
        if let Some(z) = args.z_offset {
            tpl.z_offset = z;
        }
        if let Some(o) = args.orientation {
            tpl.orientation = o.into();
        }
        if let Some(tm) = args.twist_mode {
            tpl.twist_mode = tm.into();
        }
        if let Some(n) = args.res_per_turn {
            tpl.minor_params.residues_per_turn = n;
        }
        if let Some(h) = args.handedness {
            tpl.minor_params.handedness = h.into();
        }
    }

    let bundle = build_bundle(&spec)?;
    let pdb_text = if spec.pack {
        let daspr_cfg = args.daspr.into_daspr_config();
        let target_seqs = bundle_target_sequences(&spec)?;
        pack_bundle(&bundle, &target_seqs, &daspr_cfg)?
    } else {
        bundle_to_pdb_string(&bundle)
    };

    let mut writer = open_output(args.output)?;
    writer.write_all(pdb_text.as_bytes())?;
    writer.flush()?;

    if args.energy.enabled() {
        let ff = args.energy.load_ff()?;
        let structure = if spec.pack {
            ScoredStructure::from_pdb_str(&pdb_text)?
        } else {
            ScoredStructure::from_bundle(&bundle)
        };
        let report = evaluate_bundle(&structure, &ff, &args.energy.options());
        let mut stderr = io::stderr().lock();
        emit_bundle_energy(&mut stderr, &args.energy, &report)?;
    }

    Ok(())
}

fn run_score(args: ScoreArgs) -> Result<(), Box<dyn std::error::Error>> {
    let ff = args.energy.load_ff()?;
    let pdb_text = fs::read_to_string(&args.pdb)?;
    let structure = ScoredStructure::from_pdb_str(&pdb_text)?;
    let opts = args.energy.options();

    let mode = args.mode.unwrap_or({
        if structure.chains.len() > 1 {
            ScoreMode::Both
        } else {
            ScoreMode::Internal
        }
    });

    let mut stdout = io::stdout().lock();
    match mode {
        ScoreMode::Internal => {
            let score = internal_energy(&structure, &ff, &opts);
            emit_monomer_energy(&mut stdout, &args.energy, &score)?;
        }
        ScoreMode::Interaction => {
            let score = interaction_energy(&structure, &ff, &opts);
            if args.energy.energy_json {
                writeln!(stdout, "{}", serde_json::to_string_pretty(&score)?)?;
            } else {
                write_score_text(&mut stdout, "interaction", &score, args.energy.energy_details)?;
            }
            stdout.flush()?;
        }
        ScoreMode::Both => {
            let report = evaluate_bundle(&structure, &ff, &opts);
            emit_bundle_energy(&mut stdout, &args.energy, &report)?;
        }
    }
    Ok(())
}

fn apply_param_override(
    target: &mut ParamValue,
    mean_opt: Option<f64>,
    range_opt: Option<f64>,
) {
    if mean_opt.is_none() && range_opt.is_none() {
        return;
    }
    let mean = mean_opt.unwrap_or_else(|| target.mean());
    let range = match range_opt {
        Some(r) => r,
        None => match *target {
            ParamValue::Static(_) => 0.0,
            ParamValue::Dynamic(pr) => pr.half_range,
        },
    };
    *target = ParamValue::dynamic(mean, range);
}

fn run_optimize(args: Box<OptimizeArgs>) -> Result<(), Box<dyn std::error::Error>> {
    let args = *args;
    let mut spec = match args.config {
        Some(path) => serde_yml::from_str::<OptimizeSpec>(&fs::read_to_string(path)?)?,
        None => OptimizeSpec::default(),
    };

    if let Some(sym) = args.symmetry {
        spec.symmetry = sym.parse()?;
    }
    if args.keep_gly {
        spec.keep_gly = true;
    }
    if let Some(obj) = args.objective {
        spec.objective = obj.into();
    }
    if let Some(p) = args.pop_size {
        spec.de.pop_size = p;
    }
    if let Some(g) = args.generations {
        spec.de.generations = g;
    }
    if let Some(c) = args.cxpb {
        spec.de.cxpb = c;
    }
    if let Some(w) = args.diff_weight {
        spec.de.diff_weight = w;
    }
    if let Some(n) = args.neighbours {
        spec.de.neighbours = Some(n);
    }
    if let Some(s) = args.seed {
        spec.de.seed = s;
    }
    if let Some(t) = args.threads {
        spec.de.threads = Some(t);
    }

    if let Some(tpl) = spec.helices.first_mut() {
        if let Some(seq) = args.sequence {
            tpl.sequence = seq;
        }
        apply_param_override(
            &mut tpl.bundle_radius,
            args.bundle_radius,
            args.bundle_radius_range,
        );
        if args.pitch.is_some() || args.pitch_range.is_some() {
            let mut p = tpl.pitch.unwrap_or_else(|| ParamValue::fixed(140.0));
            apply_param_override(&mut p, args.pitch, args.pitch_range);
            tpl.pitch = Some(p);
        }
        apply_param_override(
            &mut tpl.phi_c_alpha_deg,
            args.phi_c_alpha,
            args.phi_c_alpha_range,
        );
        apply_param_override(&mut tpl.z_offset, args.z_offset, args.z_offset_range);
        if args.res_per_turn.is_some() || args.res_per_turn_range.is_some() {
            let mut rpt = tpl
                .residues_per_turn
                .unwrap_or_else(|| ParamValue::fixed(tpl.minor_params.residues_per_turn));
            apply_param_override(&mut rpt, args.res_per_turn, args.res_per_turn_range);
            tpl.residues_per_turn = Some(rpt);
        }
        if let Some(tm) = args.twist_mode {
            tpl.twist_mode = tm.into();
        }
    }

    let ff = load_active_ff(args.ff, args.force_field.as_deref())?;
    let energy_opts = EnergyOptions {
        include_interactions: false,
        no_neighbour_backbone: true,
        legacy_unassigned_electrostatic_type: args.legacy_electrostatics,
    };
    let daspr_cfg = args.daspr.into_daspr_config();

    let result = optimize_bundle(&spec, &ff, &energy_opts, &daspr_cfg)?;
    fs::write(&args.output, &result.best_pdb)?;

    let log_text = result.format_log();
    print!("{log_text}");
    if let Some(log_path) = args.log_file {
        fs::write(log_path, &log_text)?;
    }
    if let Some(csv_path) = args.history_csv {
        fs::write(csv_path, result.history_to_csv())?;
    }
    if let Some(json_path) = args.history_json {
        fs::write(json_path, serde_json::to_string_pretty(&result.history)?)?;
    }
    Ok(())
}

fn parse_probe_offsets(raw: &str) -> Result<Vec<isize>, Box<dyn std::error::Error>> {
    let mut offsets = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        offsets.push(tok.parse::<isize>()?);
    }
    Ok(offsets)
}

fn parse_probe_residues(raw: &str) -> Result<Vec<CanonicalResidue>, Box<dyn std::error::Error>> {
    let mut residues = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let mut chars = tok.chars();
        let ch = chars
            .next()
            .ok_or_else(|| format!("empty residue token in '{raw}'"))?;
        if chars.next().is_some() {
            return Err(format!("expected single-letter residue code, got '{tok}'").into());
        }
        let (res, _, _) = CanonicalResidue::from_case_char(ch.to_ascii_uppercase())?;
        residues.push(res);
    }
    Ok(residues)
}

fn find_repo_script(filename: &str) -> Option<PathBuf> {
    let rel = PathBuf::from("scripts").join(filename);
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join(filename);
    [rel, manifest].into_iter().find(|p| p.is_file())
}

fn preset_params(preset: Preset) -> HelixParams {
    match preset {
        Preset::Beta63 => HelixParams::beta_6_3(),
        Preset::Gramicidin => HelixParams::beta_6_3_gramicidin(),
        Preset::Polytheonamide => HelixParams::beta_6_3_polytheonamide(),
    }
}

fn anchor_slug(chirality: Chirality) -> &'static str {
    match chirality {
        Chirality::L => "L",
        Chirality::D => "D",
        Chirality::Achiral => "Achiral",
    }
}

fn offset_slug(offset: isize) -> String {
    if offset >= 0 {
        format!("p{offset}")
    } else {
        format!("m{}", offset.unsigned_abs())
    }
}

fn run_probe_pairs(args: ProbePairsArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = ProbeConfig {
        host_length: args.host_length,
        offsets: parse_probe_offsets(&args.offsets)?,
        anchor: args.anchor.into(),
        include_proline: !args.exclude_proline,
        rank_by: args.rank_by.into(),
        parity_max_diff_threshold: args.parity_max_diff,
        parity_rmsd_threshold: args.parity_rmsd,
        skip_pack_errors: !args.strict,
        threads: args.threads,
        ..ProbeConfig::default()
    };

    if let Some(config_path) = &args.config {
        let mono = serde_yml::from_str::<MonomerSpec>(&fs::read_to_string(config_path)?)?;
        cfg.minor_params = mono.params;
    }
    if let Some(preset) = args.preset {
        cfg.minor_params = preset_params(preset);
    }
    if let Some(res_str) = &args.residues {
        cfg.residues = Some(parse_probe_residues(res_str)?);
    }

    let ff = load_active_ff(args.ff, args.force_field.as_deref())?;
    let energy_opts = EnergyOptions {
        include_interactions: false,
        no_neighbour_backbone: true,
        legacy_unassigned_electrostatic_type: args.legacy_electrostatics,
    };
    let daspr_cfg = args.daspr.into_daspr_config();

    let report = probe_pair_interactions(&cfg, &ff, &energy_opts, &daspr_cfg)?;
    if let Some(parent) = args.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.output, report.to_csv())?;

    if let Some(matrix_dir) = &args.matrix_dir {
        fs::create_dir_all(matrix_dir)?;
        for chirality in cfg.anchor.active_chirality_slots() {
            for &offset in &report.offsets {
                for &metric in &[RankBy::Dmc, RankBy::VsAla, RankBy::DirectPair] {
                    let filename = format!(
                        "{}_{}_{}.csv",
                        metric.slug(),
                        anchor_slug(chirality),
                        offset_slug(offset)
                    );
                    let path = Path::new(matrix_dir).join(filename);
                    fs::write(path, report.matrix_csv(chirality, offset, metric)?)?;
                }
            }
        }
    }

    print!("{}", report.format_summary(args.top));

    if let Some(plot_dir) = &args.plot_dir {
        let script = find_repo_script("plot_pair_heatmaps.py").ok_or(
            "could not locate scripts/plot_pair_heatmaps.py relative to cwd or CARGO_MANIFEST_DIR",
        )?;
        let status = ProcessCommand::new("python3")
            .arg(&script)
            .arg(&args.output)
            .arg("--output-dir")
            .arg(plot_dir)
            .arg("--metric")
            .arg(match cfg.rank_by {
                RankBy::Dmc => "ddE_dmc",
                RankBy::VsAla => "dE_vs_ala",
                RankBy::DirectPair => "direct_total",
            })
            .status()?;
        if !status.success() {
            return Err(format!("heatmap plotting script exited with {status}").into());
        }
    }
    Ok(())
}

fn run_design_seq(args: DesignSeqArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut target_params = HelixParams::beta_6_3();
    if let Some(config_path) = &args.config {
        let mono = serde_yml::from_str::<MonomerSpec>(&fs::read_to_string(config_path)?)?;
        target_params = mono.params;
    }
    if let Some(preset) = args.preset {
        target_params = preset_params(preset);
    }
    if let Some(handedness) = args.target_handedness {
        let desired: Handedness = handedness.into();
        if target_params.handedness != desired {
            target_params = target_params.mirror_enantiomer();
        }
    }

    let frame_mode = match args.frame_mode {
        CliFrameMode::Alternating => FrameMode::Alternating {
            max_alternating_cols: args.max_alternating_cols,
        },
        CliFrameMode::Strict => FrameMode::Strict,
    };

    let cfg = DesignConfig {
        length: args.length,
        n_cap: if args.no_n_cap { NCap::None } else { NCap::Acetyl },
        c_cap: if args.no_c_cap { CCap::Hydroxyl } else { CCap::Amide },
        target_params,
        frame_mode,
        constraints: DesignConstraints {
            allow_cys: args.allow_cys,
            allow_met: args.allow_met,
            allow_arg: !args.exclude_arg,
            allow_pro: args.allow_pro,
            allow_terminal_pro: args.allow_terminal_pro,
            min_net_charge: args.min_charge,
            max_net_charge: args.max_charge,
            min_trp_tyr: args.min_trp_tyr,
            max_aromatic: args.max_aromatic,
            max_his: args.max_his,
            max_aliphatic: args.max_aliphatic,
            no_aliphatic_ladders: args.no_aliphatic_ladders,
            min_polar: args.min_polar,
            ..DesignConstraints::default()
        },
        specificity_weight: args.specificity_weight,
        sa_restarts: args.sa_restarts,
        sa_steps: args.sa_steps,
        top_k_3d: args.top_k_3d,
        refine_termini: args.refine,
        refine_top_n: args.refine_top_n,
        seed: args.seed,
        threads: args.threads,
        negative_design: MonomerNegativeDesignConfig {
            check_monomer_specificity: args.check_monomer_specificity,
            checkpoint_dir: args.checkpoint_dir.clone(),
            resume: args.resume,
            shard: args.shard.as_deref().map(parse_shard_arg).transpose()?,
            max_seq_identity: args.max_seq_identity,
            ..MonomerNegativeDesignConfig::default()
        },
        ..DesignConfig::default()
    };

    let ff = load_active_ff(args.ff, args.force_field.as_deref())?;
    let energy_opts = EnergyOptions {
        include_interactions: false,
        no_neighbour_backbone: true,
        legacy_unassigned_electrostatic_type: args.legacy_electrostatics,
    };
    let daspr_cfg = args.daspr.into_daspr_config();

    let surrogate = match &args.pair_csv {
        Some(path) => Some(PairSurrogateModel::from_csv(path, args.pair_handedness.into())?),
        None => None,
    };

    let report = design_sequences(&cfg, surrogate.as_ref(), &ff, &energy_opts, &daspr_cfg)?;

    if let Some(parent) = args.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.output, report.to_csv())?;

    if let Some(pdb_dir) = &args.pdb_dir {
        fs::create_dir_all(pdb_dir)?;
        for cand in report.candidates.iter().take(args.top) {
            let tgt_path = Path::new(pdb_dir).join(format!("design_{:02}_target.pdb", cand.rank));
            let dec_path = Path::new(pdb_dir).join(format!("design_{:02}_decoy.pdb", cand.rank));
            fs::write(tgt_path, &cand.target_pdb)?;
            fs::write(dec_path, &cand.decoy_pdb)?;
        }
    }

    print!("{}", report.format_summary(args.top));

    if let Some(plot_path) = &args.plot {
        let script = find_repo_script("plot_design_pareto.py").ok_or(
            "could not locate scripts/plot_design_pareto.py relative to cwd or CARGO_MANIFEST_DIR",
        )?;
        let status = ProcessCommand::new("python3")
            .arg(&script)
            .arg(&args.output)
            .arg("--output")
            .arg(plot_path)
            .arg("--host-energy")
            .arg(format!("{:.4}", report.host_3d_target_energy))
            .status()?;
        if !status.success() {
            return Err(format!("design Pareto plotting script exited with {status}").into());
        }
    }
    Ok(())
}

fn resolve_target_helix_params(
    config: Option<&PathBuf>,
    preset: Option<Preset>,
) -> Result<HelixParams, Box<dyn std::error::Error>> {
    let mut target_params = HelixParams::beta_6_3();
    if let Some(config_path) = config {
        let mono = serde_yml::from_str::<MonomerSpec>(&fs::read_to_string(config_path)?)?;
        target_params = mono.params;
    }
    if let Some(p) = preset {
        target_params = preset_params(p);
    }
    Ok(target_params)
}

fn parse_seam_patterns(cli: CliSeamPattern) -> Vec<SeamPattern> {
    match cli {
        CliSeamPattern::Strict6 => vec![SeamPattern::Strict6],
        CliSeamPattern::Staggered6676 => vec![SeamPattern::Staggered6676],
        CliSeamPattern::Both => vec![SeamPattern::Strict6, SeamPattern::Staggered6676],
    }
}

fn run_design_oligomers(args: DesignOligomersArgs) -> Result<(), Box<dyn std::error::Error>> {
    let target_params = resolve_target_helix_params(args.config.as_ref(), args.preset)?;
    let seam_patterns = parse_seam_patterns(args.seam_pattern);
    let seam_widths = match args.seam_width {
        CliSeamWidth::One => vec![SeamWidth::Single],
        CliSeamWidth::Two => vec![SeamWidth::PairedLD],
        CliSeamWidth::Both => vec![SeamWidth::Single, SeamWidth::PairedLD],
    };
    let seam_compositions = match args.seam_comp {
        CliSeamComp::Aliphatic => vec![SeamComposition::AliphaticOnly],
        CliSeamComp::Mixed => vec![SeamComposition::MixedAliphaticAromatic],
        CliSeamComp::Both => vec![
            SeamComposition::AliphaticOnly,
            SeamComposition::MixedAliphaticAromatic,
        ],
    };
    let edge_patterns = match args.edge_pattern {
        CliEdgePattern::Parallel => vec![EdgePattern::ParallelBias],
        CliEdgePattern::Alternating => vec![EdgePattern::Alternating],
        CliEdgePattern::Neutral => vec![EdgePattern::NeutralPolar],
        CliEdgePattern::All => vec![
            EdgePattern::ParallelBias,
            EdgePattern::Alternating,
            EdgePattern::NeutralPolar,
        ],
    };

    let mut states = Vec::new();
    for tok in args.states.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        states.push(OligomerState::parse(tok)?);
    }

    let cfg = OligomerWorkflowConfig {
        length: args.length,
        n_cap: if args.no_n_cap { NCap::None } else { NCap::Acetyl },
        c_cap: if args.no_c_cap { CCap::Hydroxyl } else { CCap::Amide },
        target_params,
        seam_patterns,
        seam_widths,
        seam_compositions,
        edge_patterns,
        exclude_arg: args.exclude_arg,
        allow_terminal_wy: !args.no_terminal_wy,
        min_monomer_hand_gap: args.min_hand_gap,
        sa_restarts_per_class: args.sa_restarts,
        sa_steps: args.sa_steps,
        top_monomers: args.top_monomers,
        states,
        run_coarse_screen: !args.skip_coarse,
        de_pop_size: args.de_pop,
        de_generations: args.de_gens,
        tail_drop_tol_per_chain: args.tail_drop_tol,
        seed: args.seed,
        threads: args.threads,
        ..OligomerWorkflowConfig::default()
    };

    let ff = load_active_ff(args.ff, args.force_field.as_deref())?;
    let energy_opts = EnergyOptions {
        include_interactions: false,
        no_neighbour_backbone: true,
        legacy_unassigned_electrostatic_type: args.legacy_electrostatics,
    };
    let daspr_cfg = args.daspr.into_daspr_config();
    let surrogate = match &args.pair_csv {
        Some(path) => Some(PairSurrogateModel::from_csv(path, args.pair_handedness.into())?),
        None => None,
    };

    let report = design_oligomers(&cfg, surrogate.as_ref(), &ff, &energy_opts, &daspr_cfg)?;

    fs::create_dir_all(&args.output_dir)?;
    let mono_csv = args.output_dir.join("monomer_screen.csv");
    let oligo_csv = args.output_dir.join("oligomer_screen.csv");
    let pdb_dir = args.output_dir.join("pdbs");
    fs::write(&mono_csv, report.monomer_csv())?;
    fs::write(&oligo_csv, report.oligomer_csv())?;
    fs::create_dir_all(&pdb_dir)?;
    for ev in &report.evaluations {
        let pdb_path = pdb_dir.join(format!("cand_{:02}_{}.pdb", ev.candidate_id, ev.state_label));
        fs::write(pdb_path, &ev.best_pdb)?;
    }

    print!("{}", report.format_summary());

    if args.plot {
        let script = find_repo_script("plot_oligomer_landscape.py").ok_or(
            "could not locate scripts/plot_oligomer_landscape.py relative to cwd or CARGO_MANIFEST_DIR",
        )?;
        let plot_path = args.output_dir.join("oligomer_landscape.png");
        let status = ProcessCommand::new("python3")
            .arg(&script)
            .arg(&mono_csv)
            .arg(&oligo_csv)
            .arg("--output")
            .arg(&plot_path)
            .status()?;
        if !status.success() {
            return Err(format!("oligomer landscape script exited with {status}").into());
        }
    }
    Ok(())
}

fn run_design_hexamers(args: DesignHexamersArgs) -> Result<(), Box<dyn std::error::Error>> {
    let target_params = resolve_target_helix_params(args.config.as_ref(), args.preset)?;
    let seam_patterns = parse_seam_patterns(args.seam_pattern);

    let mut lumen_modes = Vec::new();
    for tok in args.lumen_mode.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        lumen_modes.push(LumenMode::parse(tok)?);
    }
    let mut states = Vec::new();
    for tok in args.states.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        states.push(HexOligomerTarget::parse(tok)?);
    }

    let ff = load_active_ff(args.ff, args.force_field.as_deref())?;
    let energy_opts = EnergyOptions {
        include_interactions: false,
        no_neighbour_backbone: true,
        legacy_unassigned_electrostatic_type: args.legacy_electrostatics,
    };
    let shard_spec = args.shard.as_deref().map(parse_shard_arg).transpose()?;
    let daspr_cfg = args.daspr.into_daspr_config();
    let surrogate = match &args.pair_csv {
        Some(path) => Some(PairSurrogateModel::from_csv(path, args.pair_handedness.into())?),
        None => None,
    };

    fs::create_dir_all(&args.output_dir)?;
    let mono_csv = args.output_dir.join("monomer_screen.csv");
    let hex_csv = args.output_dir.join("hexamer_screen.csv");
    let pdb_dir = args.output_dir.join("pdbs");
    fs::create_dir_all(&pdb_dir)?;

    let target_label: String;
    let dimer_csv_opt: Option<PathBuf>;

    match args.register {
        CliHexRegister::Abcdef => {
            let abc_states: Vec<HexOligomerTarget> = states
                .into_iter()
                .filter(|s| !s.is_homotypic_control())
                .collect();
            let role_mode = match args.role_mode {
                CliAbcdefRoleMode::SmallAd => AbcdefRoleMode::SmallAdSplitBc,
                CliAbcdefRoleMode::AliphaticAd => AbcdefRoleMode::AliphaticAdClassic,
                CliAbcdefRoleMode::Both => AbcdefRoleMode::Both,
            };
            let abc_cfg = AbcdefWorkflowConfig {
                length: args.length,
                n_cap: if args.no_n_cap { NCap::None } else { NCap::Acetyl },
                c_cap: if args.no_c_cap { CCap::Hydroxyl } else { CCap::Amide },
                target_params,
                role_mode,
                min_aromatics: args.min_aromatics,
                max_aromatics: args.max_aromatics,
                min_target_chains: args.min_target_chains,
                max_target_chains: args.max_target_chains,
                exclude_arg: args.exclude_arg,
                monomer_specificity_weight: 0.45,
                sa_restarts: args.sa_restarts,
                sa_steps: args.sa_steps,
                min_monomer_hand_gap: args.min_hand_gap,
                dimer_pool_size: args.coarse_pool,
                min_ab_hydro_sasa: args.min_ab_hydro_sasa,
                sasa_weight: args.sasa_weight,
                dimer_de_pop: args.dimer_de_pop,
                dimer_de_gens: args.dimer_de_gens,
                top_de: args.top_de,
                states: abc_states,
                de_pop_size: args.de_pop,
                de_generations: args.de_gens,
                early_stop_patience: args.early_stop_patience,
                max_seq_identity: args.max_seq_identity,
                tail_drop_tol_per_chain: args.tail_drop_tol,
                checkpoint_dir: args.checkpoint_dir.clone(),
                resume: args.resume,
                shard: shard_spec,
                seed: args.seed,
                threads: args.threads,
                ..AbcdefWorkflowConfig::default()
            };
            let report =
                design_abcdef_hexamers(&abc_cfg, surrogate.as_ref(), &ff, &energy_opts, &daspr_cfg)?;
            let dimer_csv = args.output_dir.join("dimer_screen.csv");
            fs::write(&mono_csv, report.monomer_csv())?;
            fs::write(&dimer_csv, report.dimer_csv())?;
            fs::write(&hex_csv, report.hexamer_csv())?;
            for d in &report.dimer_evaluations {
                let p = pdb_dir.join(format!("cand_{:02}_{}.pdb", d.candidate_id, d.dimer_kind));
                fs::write(p, &d.best_pdb)?;
            }
            for ev in &report.de_evaluations {
                let p = pdb_dir.join(format!("cand_{:02}_{}.pdb", ev.candidate_id, ev.state_label));
                fs::write(p, &ev.best_pdb)?;
            }
            print!("{}", report.format_summary());
            target_label = report.target_state_label;
            dimer_csv_opt = Some(dimer_csv);
        }
        CliHexRegister::Lumen => {
            let cfg = HexamerWorkflowConfig {
                length: args.length,
                n_cap: if args.no_n_cap { NCap::None } else { NCap::Acetyl },
                c_cap: if args.no_c_cap { CCap::Hydroxyl } else { CCap::Amide },
                target_params,
                target_oligomer_n: args.target_n,
                target_min_n: args.min_target_chains,
                target_max_n: args.max_target_chains,
                seam_patterns,
                lumen_modes,
                exclude_arg: args.exclude_arg,
                min_monomer_hand_gap: args.min_hand_gap,
                sa_restarts_per_class: args.sa_restarts,
                sa_steps: args.sa_steps,
                coarse_pool_size: args.coarse_pool,
                top_de: args.top_de,
                states,
                de_pop_size: args.de_pop,
                de_generations: args.de_gens,
                early_stop_patience: args.early_stop_patience,
                max_seq_identity: args.max_seq_identity,
                tail_drop_tol_per_chain: args.tail_drop_tol,
                checkpoint_dir: args.checkpoint_dir.clone(),
                resume: args.resume,
                shard: shard_spec,
                seed: args.seed,
                threads: args.threads,
                ..HexamerWorkflowConfig::default()
            };
            let report = design_hexamers(&cfg, surrogate.as_ref(), &ff, &energy_opts, &daspr_cfg)?;
            let coarse_csv = args.output_dir.join("coarse_screen.csv");
            fs::write(&mono_csv, report.monomer_csv())?;
            fs::write(&coarse_csv, report.coarse_csv())?;
            fs::write(&hex_csv, report.hexamer_csv())?;
            for ev in &report.de_evaluations {
                let pdb_path =
                    pdb_dir.join(format!("cand_{:02}_{}.pdb", ev.candidate_id, ev.state_label));
                fs::write(pdb_path, &ev.best_pdb)?;
            }
            print!("{}", report.format_summary());
            target_label = report.target_state_label;
            dimer_csv_opt = None;
        }
    }

    if args.plot {
        let script = find_repo_script("plot_hexamer_landscape.py").ok_or(
            "could not locate scripts/plot_hexamer_landscape.py relative to cwd or CARGO_MANIFEST_DIR",
        )?;
        let plot_path = args.output_dir.join("hexamer_landscape.png");
        let mut cmd = ProcessCommand::new("python3");
        cmd.arg(&script)
            .arg(&mono_csv)
            .arg(&hex_csv)
            .arg("--target-state")
            .arg(&target_label)
            .arg("--output")
            .arg(&plot_path);
        if let Some(dim_p) = dimer_csv_opt {
            cmd.arg("--dimer-csv").arg(dim_p);
        }
        let status = cmd.status()?;
        if !status.success() {
            return Err(format!("hexamer landscape script exited with {status}").into());
        }
    }
    Ok(())
}

fn parse_membrane_interface_grammars(
    raw: &str,
) -> Result<Vec<MembraneInterfaceGrammar>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match tok.to_ascii_lowercase().as_str() {
            "steric-zipper" | "steric_zipper" => out.push(MembraneInterfaceGrammar::StericSmallZipper),
            "polar-hbond" | "polar_hbond" => out.push(MembraneInterfaceGrammar::PolarHBondZipper),
            other => return Err(format!("unknown membrane interface grammar '{other}'").into()),
        }
    }
    Ok(out)
}

fn parse_membrane_lumen_grammars(
    raw: &str,
) -> Result<Vec<MembraneLumenGrammar>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match tok.to_ascii_lowercase().as_str() {
            "neutral-pore" | "neutral_pore" => out.push(MembraneLumenGrammar::NeutralPolarPore),
            "ion-selectivity" | "ion_selectivity" => {
                out.push(MembraneLumenGrammar::IonSelectivityPore)
            }
            other => return Err(format!("unknown membrane lumen grammar '{other}'").into()),
        }
    }
    Ok(out)
}

fn write_membrane_report_files(
    out_dir: &Path,
    report: &betahelixbuilder::MembraneWorkflowReport,
) -> Result<(PathBuf, PathBuf, PathBuf), Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    let mono_csv = out_dir.join("membrane_monomers.csv");
    let coarse_csv = out_dir.join("membrane_coarse.csv");
    let oligo_csv = out_dir.join("membrane_oligomers.csv");
    let pdb_dir = out_dir.join("pdbs");
    fs::create_dir_all(&pdb_dir)?;

    let mut m_buf = String::from(
        "candidate_id,sequence_with_caps,sequence_core,interface_grammar,lumen_grammar,net_charge,surr_target_de,surr_hand_gap,e_3d_right,e_3d_left_decoy,e_3d_hand_gap,passed_hand_gate,promoted_to_de,best_oligomer_state,best_assoc_per_chain,target_assoc_per_chain,target_vs_competitors_gap,target_dg_insert,target_pore_diameter_a,passed_membrane_gates\n",
    );
    for m in &report.monomers {
        m_buf.push_str(&format!(
            "{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{}\n",
            m.candidate_id,
            m.sequence_with_caps,
            m.sequence_core,
            m.interface_grammar.label(),
            m.lumen_grammar.label(),
            m.net_charge,
            m.surr_target_de,
            m.surr_hand_gap,
            m.e_3d_right,
            m.e_3d_left_decoy,
            m.e_3d_hand_gap,
            m.passed_hand_gate,
            m.promoted_to_de,
            m.best_oligomer_state,
            m.best_assoc_per_chain,
            m.target_assoc_per_chain,
            m.target_vs_competitors_gap,
            m.target_dg_insert,
            m.target_pore_diameter_a,
            m.passed_membrane_gates,
        ));
    }
    fs::write(&mono_csv, m_buf)?;

    let mut c_buf = String::from(
        "candidate_id,sequence_with_caps,interface_grammar,lumen_grammar,state_label,num_chains,coarse_best_radius,coarse_best_pitch,coarse_best_phi_deg,coarse_e_total_membrane,coarse_de_assoc_per_chain,coarse_dg_insert\n",
    );
    for c in &report.coarse_evaluations {
        c_buf.push_str(&format!(
            "{},{},{},{},{},{},{:.3},{:.2},{:.2},{:.4},{:.4},{:.4}\n",
            c.candidate_id,
            c.sequence_with_caps,
            c.interface_grammar.label(),
            c.lumen_grammar.label(),
            c.state_label,
            c.num_chains,
            c.coarse_best_radius,
            c.coarse_best_pitch,
            c.coarse_best_phi_deg,
            c.coarse_e_total_membrane,
            c.coarse_de_assoc_per_chain,
            c.coarse_dg_insert,
        ));
    }
    fs::write(&coarse_csv, c_buf)?;

    let mut o_buf = String::from(
        "candidate_id,sequence_with_caps,interface_grammar,lumen_grammar,state_label,num_chains,is_parallel,opt_radius,opt_pitch,opt_phi_c_alpha_deg,opt_z_offset,min_interchain_ca_dist,e_bundle_bude_internal,dg_membrane_solvation,dg_insertion_est,e_total_membrane,de_assoc_per_chain,buried_interface_sasa_per_chain,lipid_exposed_sasa_per_chain,lumen_exposed_sasa_per_chain,min_pore_diameter_a,mean_pore_diameter_a,still_minimizing,boundary_hits\n",
    );
    for ev in &report.de_evaluations {
        o_buf.push_str(&format!(
            "{},{},{},{},{},{},{},{:.3},{:.2},{:.2},{:.2},{:.3},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{:.2},{:.2},{:.3},{:.3},{},{}\n",
            ev.candidate_id,
            ev.sequence_with_caps,
            ev.interface_grammar.label(),
            ev.lumen_grammar.label(),
            ev.state_label,
            ev.num_chains,
            ev.is_parallel,
            ev.opt_radius,
            ev.opt_pitch,
            ev.opt_phi_c_alpha_deg,
            ev.opt_z_offset,
            ev.min_interchain_ca_dist,
            ev.e_bundle_bude_internal,
            ev.dg_membrane_solvation,
            ev.dg_insertion_est,
            ev.e_total_membrane,
            ev.de_assoc_per_chain,
            ev.buried_interface_sasa_per_chain,
            ev.lipid_exposed_sasa_per_chain,
            ev.lumen_exposed_sasa_per_chain,
            ev.min_pore_diameter_a,
            ev.mean_pore_diameter_a,
            ev.still_minimizing,
            ev.boundary_hits,
        ));
        let p = pdb_dir.join(format!("mem_cand_{:02}_{}.pdb", ev.candidate_id, ev.state_label));
        fs::write(p, &ev.best_pdb)?;
    }
    fs::write(&oligo_csv, o_buf)?;
    Ok((mono_csv, coarse_csv, oligo_csv))
}

fn run_design_membrane(args: DesignMembraneArgs) -> Result<(), Box<dyn std::error::Error>> {
    let target_params = resolve_target_helix_params(args.config.as_ref(), args.preset)?;
    let mut states = Vec::new();
    for tok in args.states.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        states.push(MembraneOligomerTarget::parse(tok)?);
    }
    let interface_grammars = parse_membrane_interface_grammars(&args.interface_grammars)?;
    let lumen_grammars = parse_membrane_lumen_grammars(&args.lumen_grammars)?;
    let shard_spec = args.shard.as_deref().map(parse_shard_arg).transpose()?;

    let cfg = MembraneWorkflowConfig {
        length: args.length,
        n_cap: if args.no_n_cap { NCap::None } else { NCap::Acetyl },
        c_cap: if args.no_c_cap { CCap::Hydroxyl } else { CCap::Amide },
        target_params,
        target_min_n: args.target_min_n,
        target_max_n: args.target_max_n,
        interface_grammars,
        lumen_grammars,
        membrane_params: MembraneParams::default(),
        min_monomer_hand_gap: args.min_hand_gap,
        max_dg_insert: args.max_dg_insert,
        min_pore_diameter_a: args.min_pore_diameter,
        sa_restarts_per_class: args.sa_restarts,
        sa_steps: args.sa_steps,
        coarse_pool_size: args.coarse_pool,
        top_de: args.top_de,
        states,
        de_pop_size: args.de_pop,
        de_generations: args.de_gens,
        early_stop_patience: args.early_stop_patience,
        max_seq_identity: args.max_seq_identity,
        checkpoint_dir: args.checkpoint_dir,
        resume: args.resume,
        shard: shard_spec,
        seed: args.seed,
        threads: args.threads,
        ..MembraneWorkflowConfig::default()
    };

    let ff = load_active_ff(args.ff, args.force_field.as_deref())?;
    let energy_opts = EnergyOptions {
        include_interactions: false,
        no_neighbour_backbone: true,
        legacy_unassigned_electrostatic_type: args.legacy_electrostatics,
    };
    let daspr_cfg = args.daspr.into_daspr_config();
    let surrogate = match &args.pair_csv {
        Some(path) => Some(PairSurrogateModel::from_csv(path, args.pair_handedness.into())?),
        None => None,
    };

    let report = design_membrane_oligomers(&cfg, surrogate.as_ref(), &ff, &energy_opts, &daspr_cfg)?;
    let (mono_csv, _, oligo_csv) = write_membrane_report_files(&args.output_dir, &report)?;
    fs::write(
        args.output_dir.join("membrane_report.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    print!("{}", report.format_summary());

    if args.plot {
        let script = find_repo_script("plot_membrane_landscape.py").ok_or(
            "could not locate scripts/plot_membrane_landscape.py relative to cwd or CARGO_MANIFEST_DIR",
        )?;
        let plot_path = args.output_dir.join("membrane_landscape.png");
        let status = ProcessCommand::new("python3")
            .arg(&script)
            .arg(&mono_csv)
            .arg(&oligo_csv)
            .arg("--output")
            .arg(&plot_path)
            .status()?;
        if !status.success() {
            return Err(format!("membrane landscape script exited with {status}").into());
        }
    }
    Ok(())
}

#[derive(Clone)]
struct ExportedCandidate {
    goal: String,
    subclass: String,
    sequence_with_caps: String,
    sequence_core: String,
    best_state: String,
    num_chains: usize,
    score_primary: f64,
    hand_gap: f64,
    selectivity_gap: f64,
    runner_up_state: String,
    state_selectivity_gap: f64,
    dg_insert: f64,
    pore_diameter_a: f64,
    hydro_sasa_per_chain: f64,
    /// Tryptophan count per chain (the near-UV CD reporter load); `0` for non-triad goals.
    trp_count: usize,
    /// Fraction of side-chain hydrophobic SASA buried on assembly (`0..=1`), size-normalised.
    buried_sc_hydro_fraction: f64,
    /// Side-chain heavy atoms per chain, the divisor behind `score_primary` in `per_atom` mode.
    sc_heavy_atoms: f64,
    /// Per-chain association energy `dE_assoc` (kcal/mol) for the selected best target state.
    de_assoc_per_chain: f64,
    /// Per-chain inter-chain interaction energy `E_inter` (kcal/mol) for the selected best target state.
    e_inter_per_chain: f64,
    /// Absolute azimuthal deviation (deg) from `aligned_phi_deg`.
    abs_phi_dev_deg: f64,
    /// Ratio `buried_sc_hydro_sasa / buried_total_sasa` (`0..=1`).
    buried_hydro_to_total_ratio: f64,
    /// Mean inward projection (Å) of `center` side-chain centroids (`> 0` = core-facing).
    center_inward_proj_a: f64,
    /// Inter-chain aromatic–aromatic ring-pair count (`<= 4.5 Å`, centroid `<= 6.5 Å`).
    interchain_arom_pairs: usize,
    /// Minimum inter-chain aromatic ring heavy-atom distance (Å; `999.0` if absent).
    min_interchain_arom_dist_a: f64,
    passed_gates: bool,
    iface_key: String,
    pdb_text: String,
}

fn strip_caps(seq_with_caps: &str) -> String {
    seq_with_caps
        .strip_prefix("Ac-")
        .unwrap_or(seq_with_caps)
        .strip_suffix("-NH2")
        .unwrap_or(seq_with_caps)
        .to_string()
}

fn export_top_candidates(
    out_dir: &Path,
    target_n: usize,
    max_seq_identity: f64,
    pool: Vec<ExportedCandidate>,
) -> Result<Vec<ExportedCandidate>, Box<dyn std::error::Error>> {
    fs::create_dir_all(out_dir)?;
    let pdb_dir = out_dir.join("pdbs");
    fs::create_dir_all(&pdb_dir)?;

    let sort_candidates = |items: &mut Vec<ExportedCandidate>| {
        items.sort_by(|a, b| {
            b.passed_gates
                .cmp(&a.passed_gates)
                .then_with(|| a.score_primary.total_cmp(&b.score_primary))
                .then_with(|| b.selectivity_gap.total_cmp(&a.selectivity_gap))
                .then_with(|| a.sequence_with_caps.cmp(&b.sequence_with_caps))
        });
    };

    let (mut passing_pool, mut failing_pool): (Vec<_>, Vec<_>) =
        pool.into_iter().partition(|c| c.passed_gates);
    sort_candidates(&mut passing_pool);
    sort_candidates(&mut failing_pool);

    let div_cfg = DiversityConfig {
        max_seq_identity,
        require_distinct_interface: true,
        min_per_stratum: 1,
    };
    let relax_cfg = DiversityConfig {
        max_seq_identity,
        require_distinct_interface: false,
        min_per_stratum: 0,
    };

    let mut selected: Vec<ExportedCandidate> = Vec::with_capacity(target_n);
    for bucket in [&passing_pool, &failing_pool] {
        if selected.len() >= target_n || bucket.is_empty() {
            continue;
        }
        let rem = target_n - selected.len();
        for cfg in [&div_cfg, &relax_cfg] {
            if selected.len() >= target_n {
                break;
            }
            let picked = select_diverse_top_n(
                bucket.clone(),
                rem,
                cfg,
                |c| c.sequence_with_caps.as_str(),
                |c| c.iface_key.clone(),
                |c| c.subclass.clone(),
            );
            for c in picked {
                if selected.len() >= target_n {
                    break;
                }
                if selected
                    .iter()
                    .any(|s| s.sequence_with_caps == c.sequence_with_caps)
                {
                    continue;
                }
                if cfg.require_distinct_interface
                    && selected.iter().any(|s| s.iface_key == c.iface_key)
                {
                    continue;
                }
                if selected
                    .iter()
                    .any(|s| betahelixbuilder::sequence_identity(&s.sequence_core, &c.sequence_core) > max_seq_identity + 1e-12)
                {
                    continue;
                }
                selected.push(c);
            }
        }
    }

    let csv_path = out_dir.join(format!("top{target_n}_candidates.csv"));
    let fasta_path = out_dir.join(format!("top{target_n}_order.fasta"));
    let mut csv_buf = String::from(
        "rank,goal,subclass,sequence_with_caps,sequence_core,best_state,num_chains,stability_score,handedness_gap,selectivity_gap,dg_insert,pore_diameter_a,hydro_sasa_per_chain,buried_sc_hydro_fraction,sc_heavy_atoms,trp_count,passed_gates,runner_up_state,state_selectivity_gap,de_assoc_per_chain,e_inter_per_chain,abs_phi_dev_deg,buried_hydro_to_total_ratio,center_inward_proj_a,interchain_arom_pairs,min_interchain_arom_dist_a\n",
    );
    let mut fasta_buf = String::new();

    for (idx, c) in selected.iter().enumerate() {
        let rank = idx + 1;
        csv_buf.push_str(&format!(
            "{},{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{:.4},{:.0},{},{},{},{:.4},{:.4},{:.4},{:.2},{:.4},{:.3},{},{:.2}\n",
            rank,
            c.goal,
            c.subclass,
            c.sequence_with_caps,
            c.sequence_core,
            c.best_state,
            c.num_chains,
            c.score_primary,
            c.hand_gap,
            c.selectivity_gap,
            c.dg_insert,
            c.pore_diameter_a,
            c.hydro_sasa_per_chain,
            c.buried_sc_hydro_fraction,
            c.sc_heavy_atoms,
            c.trp_count,
            c.passed_gates,
            c.runner_up_state,
            c.state_selectivity_gap,
            c.de_assoc_per_chain,
            c.e_inter_per_chain,
            c.abs_phi_dev_deg,
            c.buried_hydro_to_total_ratio,
            c.center_inward_proj_a,
            c.interchain_arom_pairs,
            c.min_interchain_arom_dist_a,
        ));
        fasta_buf.push_str(&format!(
            ">cand_{rank:03}|{goal}|{sub}|{st}|sel={sel:+.2}|score={sc:.3}|w={w}\n{core}\n",
            goal = c.goal,
            sub = c.subclass,
            st = c.best_state,
            sel = c.selectivity_gap,
            sc = c.score_primary,
            w = c.trp_count,
            core = c.sequence_core,
        ));
        if !c.pdb_text.trim().is_empty() {
            fs::write(
                pdb_dir.join(format!("top_{rank:03}_{}.pdb", c.best_state)),
                &c.pdb_text,
            )?;
        }
    }
    fs::write(&csv_path, csv_buf)?;
    fs::write(&fasta_path, fasta_buf)?;
    println!(
        "Exported {} diverse {} candidates -> {} & {}",
        selected.len(),
        selected.first().map_or("campaign", |c| c.goal.as_str()),
        csv_path.display(),
        fasta_path.display()
    );
    Ok(selected)
}

fn aggregate_water_de_records(
    abcdef_evals: Vec<AbcdefOligomerEval>,
    lumen_evals: Vec<HexOligomerEval>,
    min_target_n: usize,
    max_target_n: usize,
) -> Vec<ExportedCandidate> {
    enum RawEv {
        Abcdef(AbcdefOligomerEval),
        Lumen(HexOligomerEval),
    }
    let mut by_seq: HashMap<String, Vec<RawEv>> = HashMap::new();
    let mut seen_key: HashMap<(String, String), RawEv> = HashMap::new();

    for ev in abcdef_evals {
        seen_key.insert(
            (ev.sequence_with_caps.clone(), ev.state_label.clone()),
            RawEv::Abcdef(ev),
        );
    }
    for ev in lumen_evals {
        seen_key
            .entry((ev.sequence_with_caps.clone(), ev.state_label.clone()))
            .or_insert(RawEv::Lumen(ev));
    }
    for ((seq, _), ev) in seen_key {
        by_seq.entry(seq).or_default().push(ev);
    }

    let mut out = Vec::with_capacity(by_seq.len());
    for (seq, evals) in by_seq {
        let core = strip_caps(&seq);
        let mut best_tgt_score = f64::INFINITY;
        let mut best_tgt_label = String::from("C6");
        let mut best_tgt_n = 6usize;
        let mut best_tgt_sasa = 0.0;
        let mut best_tgt_pore = 0.0;
        let mut best_tgt_pdb = String::new();
        let mut best_comp = f64::INFINITY;
        let mut subclass = String::from("water_oligomer");

        for ev in evals {
            match ev {
                RawEv::Abcdef(e) => {
                    subclass = "abcdef".to_string();
                    let is_tgt = e.is_parallel && (min_target_n..=max_target_n).contains(&e.num_chains);
                    if is_tgt && e.de_assoc_per_chain < best_tgt_score {
                        best_tgt_score = e.de_assoc_per_chain;
                        best_tgt_label = e.state_label;
                        best_tgt_n = e.num_chains;
                        best_tgt_sasa = e.buried_sc_hydro_sasa_per_chain;
                        best_tgt_pore = e.min_pore_diameter_a;
                        best_tgt_pdb = e.best_pdb;
                    } else if !is_tgt && e.de_assoc_per_chain < best_comp {
                        best_comp = e.de_assoc_per_chain;
                    }
                }
                RawEv::Lumen(e) => {
                    subclass = format!("{}:{}", e.pattern.label(), e.lumen_mode.label());
                    let is_tgt = !e.is_homotypic_control
                        && e.is_parallel
                        && (min_target_n..=max_target_n).contains(&e.num_chains);
                    if is_tgt && e.de_assoc_per_chain < best_tgt_score {
                        best_tgt_score = e.de_assoc_per_chain;
                        best_tgt_label = e.state_label;
                        best_tgt_n = e.num_chains;
                        best_tgt_sasa = 0.0;
                        best_tgt_pore = e.min_pore_diameter_a;
                        best_tgt_pdb = e.best_pdb;
                    } else if !is_tgt && e.de_assoc_per_chain < best_comp {
                        best_comp = e.de_assoc_per_chain;
                    }
                }
            }
        }
        if !best_tgt_score.is_finite() {
            continue;
        }
        let sel = if best_comp.is_finite() {
            best_comp - best_tgt_score
        } else {
            0.0
        };
        let iface: String = core.chars().step_by(3).collect();
        let trp_count = count_trp(&core);
        let sc_heavy_atoms = sequence_sc_heavy_atoms_of_core(&core);
        out.push(ExportedCandidate {
            goal: "water_oligomer".to_string(),
            subclass,
            sequence_with_caps: seq,
            sequence_core: core,
            best_state: best_tgt_label,
            num_chains: best_tgt_n,
            score_primary: best_tgt_score,
            hand_gap: 0.0,
            selectivity_gap: sel,
            runner_up_state: String::new(),
            state_selectivity_gap: 0.0,
            dg_insert: 0.0,
            pore_diameter_a: if best_tgt_pore.is_finite() { best_tgt_pore } else { 0.0 },
            hydro_sasa_per_chain: best_tgt_sasa,
            trp_count,
            buried_sc_hydro_fraction: 0.0,
            sc_heavy_atoms,
            de_assoc_per_chain: best_tgt_score,
            e_inter_per_chain: 0.0,
            abs_phi_dev_deg: 0.0,
            buried_hydro_to_total_ratio: 0.0,
            center_inward_proj_a: 0.0,
            interchain_arom_pairs: 0,
            min_interchain_arom_dist_a: 999.0,
            passed_gates: sel > 0.0,
            iface_key: iface,
            pdb_text: best_tgt_pdb,
        });
    }
    out
}

fn aggregate_membrane_de_records(
    evals: Vec<MembraneOligomerEval>,
    min_target_n: usize,
    max_target_n: usize,
    max_dg_insert: f64,
    min_pore_diam: f64,
) -> Vec<ExportedCandidate> {
    let mut dedup: HashMap<(String, String), MembraneOligomerEval> = HashMap::new();
    for ev in evals {
        dedup.insert((ev.sequence_with_caps.clone(), ev.state_label.clone()), ev);
    }
    let mut by_seq: HashMap<String, Vec<MembraneOligomerEval>> = HashMap::new();
    for ((seq, _), ev) in dedup {
        by_seq.entry(seq).or_default().push(ev);
    }

    let mut out = Vec::with_capacity(by_seq.len());
    for (seq, list) in by_seq {
        let core = strip_caps(&seq);
        let mut best_tgt: Option<&MembraneOligomerEval> = None;
        let mut best_comp = f64::INFINITY;
        for ev in &list {
            let is_tgt = ev.is_parallel && (min_target_n..=max_target_n).contains(&ev.num_chains);
            if is_tgt {
                if best_tgt.is_none_or(|b| ev.de_assoc_per_chain < b.de_assoc_per_chain) {
                    best_tgt = Some(ev);
                }
            } else if ev.de_assoc_per_chain < best_comp {
                best_comp = ev.de_assoc_per_chain;
            }
        }
        let Some(tgt) = best_tgt else {
            continue;
        };
        let sel = if best_comp.is_finite() {
            best_comp - tgt.de_assoc_per_chain
        } else {
            0.0
        };
        let passed = tgt.dg_insertion_est < max_dg_insert && tgt.min_pore_diameter_a >= min_pore_diam;
        let iface: String = core.chars().step_by(3).collect();
        let trp_count = count_trp(&core);
        let sc_heavy_atoms = sequence_sc_heavy_atoms_of_core(&core);
        out.push(ExportedCandidate {
            goal: "membrane_oligomer".to_string(),
            subclass: format!(
                "{}:{}",
                tgt.interface_grammar.label(),
                tgt.lumen_grammar.label()
            ),
            sequence_with_caps: seq,
            sequence_core: core,
            best_state: tgt.state_label.clone(),
            num_chains: tgt.num_chains,
            score_primary: tgt.de_assoc_per_chain,
            hand_gap: 0.0,
            selectivity_gap: sel,
            runner_up_state: String::new(),
            state_selectivity_gap: 0.0,
            dg_insert: tgt.dg_insertion_est,
            pore_diameter_a: tgt.min_pore_diameter_a,
            hydro_sasa_per_chain: tgt.buried_interface_sasa_per_chain,
            trp_count,
            buried_sc_hydro_fraction: 0.0,
            sc_heavy_atoms,
            de_assoc_per_chain: tgt.de_assoc_per_chain,
            e_inter_per_chain: 0.0,
            abs_phi_dev_deg: 0.0,
            buried_hydro_to_total_ratio: 0.0,
            center_inward_proj_a: 0.0,
            interchain_arom_pairs: 0,
            min_interchain_arom_dist_a: 999.0,
            passed_gates: passed,
            iface_key: iface,
            pdb_text: tgt.best_pdb.clone(),
        });
    }
    out
}

/// Sums side-chain heavy atoms over an uncapped one-letter core sequence (L and D alike).
fn sequence_sc_heavy_atoms_of_core(core: &str) -> f64 {
    core.chars()
        .filter_map(|c| CanonicalResidue::from_case_char(c).ok())
        .map(|(r, _, _)| r.sidechain_heavy_atom_count() as f64)
        .sum()
}

fn aggregate_triad_de_records(
    evals: Vec<TriadOligomerEval>,
    goal_slug: &str,
    score_mode: StabilityScoreMode,
    weights: &StabilityWeights,
    max_phi_dev_deg: f64,
    min_buried_hydro_ratio: f64,
    min_hydro_sasa: f64,
) -> Vec<ExportedCandidate> {
    let mut dedup: HashMap<(String, String), TriadOligomerEval> = HashMap::new();
    for ev in evals {
        dedup.insert((ev.sequence_with_caps.clone(), ev.state_label.clone()), ev);
    }
    let mut by_seq: HashMap<String, Vec<TriadOligomerEval>> = HashMap::new();
    for ((seq, _), ev) in dedup {
        by_seq.entry(seq).or_default().push(ev);
    }

    let mut out = Vec::with_capacity(by_seq.len());
    for (seq, list) in by_seq {
        let core = strip_caps(&seq);
        let mut best_tgt: Option<&TriadOligomerEval> = None;
        let mut best_comp = f64::INFINITY;
        for ev in &list {
            if ev.is_target_state {
                if best_tgt.is_none_or(|b| ev.de_assoc_per_chain < b.de_assoc_per_chain) {
                    best_tgt = Some(ev);
                }
            } else if ev.de_assoc_per_chain < best_comp {
                best_comp = ev.de_assoc_per_chain;
            }
        }
        let Some(tgt) = best_tgt else {
            continue;
        };
        let runner_up = list
            .iter()
            .filter(|ev| ev.state_label != tgt.state_label)
            .min_by(|a, b| a.de_assoc_per_chain.total_cmp(&b.de_assoc_per_chain));
        let sel = if best_comp.is_finite() {
            best_comp - tgt.de_assoc_per_chain
        } else {
            0.0
        };
        let (runner_up_state, state_selectivity_gap) = match runner_up {
            Some(ru) if ru.de_assoc_per_chain.is_finite() => (
                ru.state_label.clone(),
                ru.de_assoc_per_chain - tgt.de_assoc_per_chain,
            ),
            _ => ("none".to_string(), 0.0),
        };
        let hydro_ratio = if tgt.buried_total_sasa_per_chain > 1e-9 {
            (tgt.buried_sc_hydro_sasa_per_chain / tgt.buried_total_sasa_per_chain).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let orientation_ok = tgt.abs_phi_dev_deg <= max_phi_dev_deg + 1.0
            && hydro_ratio >= min_buried_hydro_ratio
            && tgt.buried_sc_hydro_sasa_per_chain >= min_hydro_sasa
            && (tgt.center_inward_proj_a == 0.0 || tgt.center_inward_proj_a > 0.0);
        let passed = sel > 0.0
            && tgt.de_assoc_per_chain < 0.0
            && tgt.min_interchain_ca_dist <= 10.0
            && orientation_ok;
        let sc_heavy = sequence_sc_heavy_atoms_of_core(&core);
        let score_primary = triad_score_for_mode(
            score_mode,
            tgt.de_assoc_per_chain,
            tgt.e_inter_per_chain,
            tgt.buried_sc_hydro_sasa_per_chain,
            tgt.buried_sc_hydro_fraction,
            sel,
            sc_heavy,
            weights,
        );
        out.push(ExportedCandidate {
            goal: goal_slug.to_string(),
            subclass: format!(
                "{}:{}:{}",
                tgt.schedule.label(),
                triad_subclass_key(tgt.center_class, tgt.trp_load),
                tgt.flank_mode.label()
            ),
            sequence_with_caps: seq,
            sequence_core: core,
            best_state: tgt.state_label.clone(),
            num_chains: tgt.num_chains,
            score_primary,
            hand_gap: tgt.e_3d_hand_gap,
            selectivity_gap: sel,
            runner_up_state,
            state_selectivity_gap,
            dg_insert: 0.0,
            pore_diameter_a: 0.0,
            hydro_sasa_per_chain: tgt.buried_sc_hydro_sasa_per_chain,
            trp_count: tgt.trp_count,
            buried_sc_hydro_fraction: tgt.buried_sc_hydro_fraction,
            sc_heavy_atoms: sc_heavy,
            de_assoc_per_chain: tgt.de_assoc_per_chain,
            e_inter_per_chain: tgt.e_inter_per_chain,
            abs_phi_dev_deg: tgt.abs_phi_dev_deg,
            buried_hydro_to_total_ratio: hydro_ratio,
            center_inward_proj_a: tgt.center_inward_proj_a,
            interchain_arom_pairs: 0,
            min_interchain_arom_dist_a: 999.0,
            passed_gates: passed,
            iface_key: format!("{}:{}", tgt.schedule.label(), tgt.triad_motif),
            pdb_text: tgt.best_pdb.clone(),
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn aggregate_c4_ga_de_records(
    evals: Vec<C4GaOligomerEval>,
    goal_slug: &str,
    score_mode: StabilityScoreMode,
    weights: &StabilityWeights,
    max_phi_dev_deg: f64,
    min_buried_hydro_ratio: f64,
    min_hydro_sasa: f64,
    min_arom_contacts: usize,
) -> Vec<ExportedCandidate> {
    let mut dedup: HashMap<(String, String), C4GaOligomerEval> = HashMap::new();
    for ev in evals {
        dedup.insert((ev.sequence_with_caps.clone(), ev.state_label.clone()), ev);
    }
    let mut by_seq: HashMap<String, Vec<C4GaOligomerEval>> = HashMap::new();
    for ((seq, _), ev) in dedup {
        by_seq.entry(seq).or_default().push(ev);
    }

    let mut out = Vec::with_capacity(by_seq.len());
    for (seq, list) in by_seq {
        let core = strip_caps(&seq);
        let Some(tgt) = list.iter().find(|ev| ev.is_target_state) else {
            continue;
        };
        let runner_up = list
            .iter()
            .filter(|ev| ev.state_label != tgt.state_label)
            .min_by(|a, b| a.de_assoc_per_chain.total_cmp(&b.de_assoc_per_chain));
        let (runner_up_state, state_selectivity_gap) = match runner_up {
            Some(ru) if ru.de_assoc_per_chain.is_finite() => (
                ru.state_label.clone(),
                ru.de_assoc_per_chain - tgt.de_assoc_per_chain,
            ),
            _ => ("none".to_string(), 0.0),
        };
        let sel = state_selectivity_gap;
        let hydro_ratio = if tgt.buried_total_sasa_per_chain > 1e-9 {
            (tgt.buried_sc_hydro_sasa_per_chain / tgt.buried_total_sasa_per_chain).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let orientation_ok = tgt.abs_phi_dev_deg <= max_phi_dev_deg + 1.0
            && hydro_ratio >= min_buried_hydro_ratio
            && tgt.buried_sc_hydro_sasa_per_chain >= min_hydro_sasa
            && (tgt.center_inward_proj_a == 0.0 || tgt.center_inward_proj_a > 0.0);
        let arom_ok = min_arom_contacts == 0
            || (tgt.interchain_arom_pairs >= min_arom_contacts
                && tgt.min_interchain_arom_dist_a >= 2.6);
        let passed = sel > 0.0
            && tgt.de_assoc_per_chain < 0.0
            && tgt.min_interchain_ca_dist <= 10.0
            && arom_ok
            && orientation_ok;
        let sc_heavy = sequence_sc_heavy_atoms_of_core(&core);
        let score_primary = triad_score_for_mode(
            score_mode,
            tgt.de_assoc_per_chain,
            tgt.e_inter_per_chain,
            tgt.buried_sc_hydro_sasa_per_chain,
            tgt.buried_sc_hydro_fraction,
            sel,
            sc_heavy,
            weights,
        );
        out.push(ExportedCandidate {
            goal: goal_slug.to_string(),
            subclass: format!(
                "{}:{}:{}:{}",
                tgt.schedule.label(),
                tgt.repeat_tier.label(),
                tgt.pattern_family.label(),
                tgt.arom_chem.label(),
            ),
            sequence_with_caps: seq,
            sequence_core: core,
            best_state: tgt.state_label.clone(),
            num_chains: tgt.num_chains,
            score_primary,
            hand_gap: tgt.e_3d_hand_gap,
            selectivity_gap: sel,
            runner_up_state,
            state_selectivity_gap,
            dg_insert: 0.0,
            pore_diameter_a: 0.0,
            hydro_sasa_per_chain: tgt.buried_sc_hydro_sasa_per_chain,
            trp_count: tgt.trp_count,
            buried_sc_hydro_fraction: tgt.buried_sc_hydro_fraction,
            sc_heavy_atoms: sc_heavy,
            de_assoc_per_chain: tgt.de_assoc_per_chain,
            e_inter_per_chain: tgt.e_inter_per_chain,
            abs_phi_dev_deg: tgt.abs_phi_dev_deg,
            buried_hydro_to_total_ratio: hydro_ratio,
            center_inward_proj_a: tgt.center_inward_proj_a,
            interchain_arom_pairs: tgt.interchain_arom_pairs,
            min_interchain_arom_dist_a: tgt.min_interchain_arom_dist_a,
            passed_gates: passed,
            iface_key: format!("{}:{}", tgt.schedule.label(), tgt.motif),
            pdb_text: tgt.best_pdb.clone(),
        });
    }
    out
}

fn monomer_cands_to_exported(cands: Vec<DesignCandidate>) -> Vec<ExportedCandidate> {
    cands
        .into_iter()
        .map(|c| {
            let sel = match (c.c2_min_de_assoc_per_chain, c.d1_min_de_assoc_per_chain) {
                (Some(c2), Some(d1)) => c2.min(d1),
                (Some(c2), None) => c2,
                (None, Some(d1)) => d1,
                (None, None) => c.e_3d_hand_gap,
            };
            let trp_count = count_trp(&c.sequence_core);
            let sc_heavy_atoms = sequence_sc_heavy_atoms_of_core(&c.sequence_core);
            ExportedCandidate {
                goal: "monomer".to_string(),
                subclass: c.subclass_label,
                sequence_with_caps: c.sequence_with_caps,
                sequence_core: c.sequence_core,
                best_state: "monomer".to_string(),
                num_chains: 1,
                score_primary: c.e_3d_target,
                hand_gap: c.e_3d_hand_gap,
                selectivity_gap: sel,
                runner_up_state: String::new(),
                state_selectivity_gap: 0.0,
                dg_insert: 0.0,
                pore_diameter_a: 0.0,
                hydro_sasa_per_chain: c.dimer_max_buried_hydro_sasa.unwrap_or(0.0),
                trp_count,
                buried_sc_hydro_fraction: 0.0,
                sc_heavy_atoms,
                de_assoc_per_chain: 0.0,
                e_inter_per_chain: 0.0,
                abs_phi_dev_deg: 0.0,
                buried_hydro_to_total_ratio: 0.0,
                center_inward_proj_a: 0.0,
                interchain_arom_pairs: 0,
                min_interchain_arom_dist_a: 999.0,
                passed_gates: c.passed_monomer_gate,
                iface_key: c.frame_a,
                pdb_text: c.target_pdb,
            }
        })
        .collect()
}

fn resolve_campaign_exclusions(args: &CampaignArgs) -> Result<Vec<CanonicalResidue>, Box<dyn std::error::Error>> {
    let mut set: std::collections::HashSet<CanonicalResidue> = std::collections::HashSet::new();
    if args.synthesis_friendly {
        set.extend(synthesis_friendly_exclusions());
    }
    if args.exclude_arg {
        set.insert(CanonicalResidue::Arg);
    }
    if let Some(raw) = &args.exclude_aa {
        set.extend(parse_probe_residues(raw)?);
    }
    let mut out: Vec<CanonicalResidue> = set.into_iter().collect();
    out.sort_by_key(|aa| aa.case_char(Chirality::L));
    Ok(out)
}

/// Weights for the triad stability objective, from CLI flags.
fn resolve_stability_weights(args: &CampaignArgs) -> StabilityWeights {
    StabilityWeights {
        interface: args.interface_weight,
        pack: args.pack_weight,
        sasa: args.sasa_weight,
        selectivity: args.selectivity_weight,
    }
}

/// Parses `--center-classes`, defaulting to the full aliphatic/aromatic/trp panel.
fn resolve_center_classes(
    args: &CampaignArgs,
) -> Result<Vec<TriadCenterClass>, Box<dyn std::error::Error>> {
    let Some(raw) = &args.center_classes else {
        return Ok(TriadWorkflowConfig::default().center_classes);
    };
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let cc = match tok.to_ascii_lowercase().as_str() {
            "aliphatic" => TriadCenterClass::Aliphatic,
            "aromatic" => TriadCenterClass::Aromatic,
            "trp" | "w" | "tryptophan" => TriadCenterClass::Trp,
            "periph_trp" | "periph-trp" => TriadCenterClass::PeriphTrp,
            "periph_trp_dual" | "periph-trp-dual" => TriadCenterClass::PeriphTrpDual,
            "periph_aromatic" | "periph-aromatic" => TriadCenterClass::PeriphAromatic,
            other => {
                return Err(format!(
                    "unknown center class '{other}' (expected aliphatic, aromatic, trp, periph_trp, periph_trp_dual, or periph_aromatic)"
                )
                .into());
            }
        };
        if !out.contains(&cc) {
            out.push(cc);
        }
    }
    if out.is_empty() {
        return Err("--center-classes must name at least one class".into());
    }
    Ok(out)
}

/// Parses `--trp-loads` (repeat units carrying `Trp`), defaulting to `1,2,4`.
fn resolve_trp_loads(args: &CampaignArgs) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    let Some(raw) = &args.trp_loads else {
        return Ok(default_trp_unit_loads());
    };
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let load: usize = tok
            .parse()
            .map_err(|_| format!("invalid trp load '{tok}' (expected an integer in 1..=4)"))?;
        if !(1..=4).contains(&load) {
            return Err(format!("trp load must be in 1..=4, got {load}").into());
        }
        if !out.contains(&load) {
            out.push(load);
        }
    }
    if out.is_empty() {
        return Err("--trp-loads must name at least one load".into());
    }
    out.sort_unstable();
    Ok(out)
}

fn resolve_ga_repeat_tiers(
    args: &CampaignArgs,
) -> Result<Vec<C4RepeatTier>, Box<dyn std::error::Error>> {
    let Some(raw) = &args.ga_repeat_tiers else {
        return Ok(C4GaConfig::default().repeat_tiers);
    };
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let tier = C4RepeatTier::parse(tok)?;
        if !out.contains(&tier) {
            out.push(tier);
        }
    }
    if out.is_empty() {
        return Err("--ga-repeat-tiers must name at least one tier".into());
    }
    Ok(out)
}

fn resolve_ga_pattern_families(
    args: &CampaignArgs,
) -> Result<Vec<C4PatternFamily>, Box<dyn std::error::Error>> {
    let Some(raw) = &args.ga_pattern_families else {
        return Ok(C4GaConfig::default().allowed_pattern_families);
    };
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let fam = C4PatternFamily::parse(tok)?;
        if !out.contains(&fam) {
            out.push(fam);
        }
    }
    if out.is_empty() {
        return Err("--ga-pattern-families must name at least one placement family".into());
    }
    Ok(out)
}

fn resolve_triad_target_states(
    args: &CampaignArgs,
) -> Result<Vec<OligomerState>, Box<dyn std::error::Error>> {
    if let Some(raw) = &args.target_states {
        let mut out = Vec::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            out.push(OligomerState::parse(tok)?);
        }
        return Ok(out);
    }
    if matches!(args.goal, CliCampaignGoal::WaterDimerTrimerTetramer) || args.include_dimers {
        Ok(default_dimer_trimer_tetramer_targets())
    } else {
        Ok(default_trimer_tetramer_targets())
    }
}

fn run_campaign(args: CampaignArgs) -> Result<(), Box<dyn std::error::Error>> {
    let target_params = resolve_target_helix_params(args.config.as_ref(), args.preset)?;
    let excluded_residues = resolve_campaign_exclusions(&args)?;
    let exclude_arg = excluded_residues.contains(&CanonicalResidue::Arg);
    let triad_target_states = resolve_triad_target_states(&args)?;
    let center_classes = resolve_center_classes(&args)?;
    let trp_loads = resolve_trp_loads(&args)?;
    let ga_repeat_tiers = resolve_ga_repeat_tiers(&args)?;
    let ga_pattern_families = resolve_ga_pattern_families(&args)?;
    let score_mode: StabilityScoreMode = args.score_mode.into();
    let stability_weights = resolve_stability_weights(&args);

    let effective_repeat_mode = args.repeat_mode.unwrap_or(match args.goal {
        CliCampaignGoal::WaterTrimerTetramer
        | CliCampaignGoal::WaterDimerTrimerTetramer
        | CliCampaignGoal::WaterC4Ga => CliRepeatMode::Both,
        _ => CliRepeatMode::Free,
    });
    let default_len = match args.goal {
        CliCampaignGoal::Monomer | CliCampaignGoal::WaterOligomer => 30,
        CliCampaignGoal::WaterTrimerTetramer
        | CliCampaignGoal::WaterDimerTrimerTetramer
        | CliCampaignGoal::WaterC4Ga => match effective_repeat_mode {
            CliRepeatMode::Repeat6766 => 25,
            _ => 24,
        },
        CliCampaignGoal::MembraneOligomer => 42,
    };
    let length = args.length.unwrap_or(default_len);
    let shard_spec = args.shard.as_deref().map(parse_shard_arg).transpose()?;
    let ckpt_dir = args
        .checkpoint_dir
        .clone()
        .unwrap_or_else(|| args.out_dir.join("checkpoints"));
    let store = CheckpointStore::open(&ckpt_dir)?;
    let ff = load_active_ff(args.ff, args.force_field.as_deref())?;
    let excluded_codes: Vec<String> = excluded_residues
        .iter()
        .map(|aa| aa.case_char(Chirality::L).to_string())
        .collect();
    let is_triad_goal = matches!(
        args.goal,
        CliCampaignGoal::WaterTrimerTetramer | CliCampaignGoal::WaterDimerTrimerTetramer
    );
    let is_c4_ga_goal = matches!(args.goal, CliCampaignGoal::WaterC4Ga);
    let target_state_labels: Vec<String> = if is_triad_goal {
        triad_target_states.iter().map(|s| s.label.clone()).collect()
    } else if is_c4_ga_goal {
        vec!["C4".to_string()]
    } else {
        Vec::new()
    };
    let (class_labels, manifest_trp_loads) = if is_triad_goal {
        (
            center_classes.iter().map(|c| c.label().to_string()).collect(),
            trp_loads.clone(),
        )
    } else if is_c4_ga_goal {
        (
            ga_repeat_tiers
                .iter()
                .map(|t| t.label().to_string())
                .collect(),
            Vec::new(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let mut manifest = CampaignManifest::new(
        args.goal.slug(),
        args.seed,
        length,
        args.max_seq_identity,
        shard_spec,
    )
    .with_force_field(ff.name())
    .with_repeat_mode(effective_repeat_mode.label())
    .with_excluded_residues(excluded_codes)
    .with_target_states(target_state_labels)
    .with_trp_scan(class_labels, manifest_trp_loads)
    .with_stability_weights(
        stability_weights.interface,
        stability_weights.pack,
        stability_weights.selectivity,
    );
    if is_triad_goal || is_c4_ga_goal {
        manifest = manifest
            .with_score_mode(score_mode.label())
            .with_sasa_weight(stability_weights.sasa)
            .with_orientation_gates(args.max_phi_dev, args.min_buried_hydro_ratio);
    }
    store.write_manifest(&manifest)?;
    fs::create_dir_all(&args.out_dir)?;
    fs::write(
        args.out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    let energy_opts = EnergyOptions {
        include_interactions: false,
        no_neighbour_backbone: true,
        legacy_unassigned_electrostatic_type: args.legacy_electrostatics,
    };
    let daspr_cfg = args.daspr.into_daspr_config();
    let surrogate = match &args.pair_csv {
        Some(path) => PairSurrogateModel::from_csv(path, args.pair_handedness.into())?,
        None => {
            let cache_path = ckpt_dir.join(format!("pair_surrogate_{}.csv", ff.name()));
            load_or_build_surrogate(
                &cache_path,
                &target_params,
                &ff,
                &energy_opts,
                &daspr_cfg,
                args.threads,
            )?
        }
    };

    let exported: Vec<ExportedCandidate> = match args.goal {
        CliCampaignGoal::Monomer => {
            let cfg = DesignConfig {
                length,
                target_params,
                constraints: DesignConstraints {
                    allow_arg: !exclude_arg,
                    ..DesignConstraints::default()
                },
                sa_restarts: args.sa_restarts.unwrap_or(40),
                sa_steps: args.sa_steps.unwrap_or(4000),
                top_k_3d: args.coarse_pool.unwrap_or(80),
                seed: args.seed,
                threads: args.threads,
                negative_design: MonomerNegativeDesignConfig {
                    check_monomer_specificity: true,
                    checkpoint_dir: Some(ckpt_dir.clone()),
                    resume: args.resume,
                    shard: shard_spec,
                    max_seq_identity: args.max_seq_identity,
                    ..MonomerNegativeDesignConfig::default()
                },
                ..DesignConfig::default()
            };
            let report = run_monomer_campaign(
                &cfg,
                args.target_candidates,
                Some(&surrogate),
                &ff,
                &energy_opts,
                &daspr_cfg,
            )?;
            fs::write(args.out_dir.join("monomer_campaign.csv"), report.to_csv())?;
            monomer_cands_to_exported(report.candidates)
        }
        CliCampaignGoal::WaterOligomer => {
            let abc_cfg = AbcdefWorkflowConfig {
                length,
                target_params: target_params.clone(),
                role_mode: AbcdefRoleMode::Both,
                min_target_chains: 5,
                max_target_chains: 7,
                exclude_arg,
                sa_restarts: args.sa_restarts.unwrap_or(30),
                sa_steps: args.sa_steps.unwrap_or(2500),
                dimer_pool_size: args.coarse_pool.unwrap_or(60),
                dimer_de_pop: args.de_pop.unwrap_or(12),
                dimer_de_gens: args.de_gens.unwrap_or(8),
                top_de: args.top_de.unwrap_or(30),
                de_pop_size: args.de_pop.unwrap_or(16),
                de_generations: args.de_gens.unwrap_or(12),
                early_stop_patience: args.early_stop_patience.or(Some(4)),
                max_seq_identity: args.max_seq_identity,
                checkpoint_dir: Some(ckpt_dir.clone()),
                resume: args.resume,
                shard: shard_spec,
                seed: args.seed,
                threads: args.threads,
                ..AbcdefWorkflowConfig::default()
            };
            let abc_rep = design_abcdef_hexamers(
                &abc_cfg,
                Some(&surrogate),
                &ff,
                &energy_opts,
                &daspr_cfg,
            )?;
            fs::write(args.out_dir.join("water_abcdef_screen.csv"), abc_rep.hexamer_csv())?;

            let lum_cfg = HexamerWorkflowConfig {
                length,
                target_params,
                target_min_n: 5,
                target_max_n: 7,
                exclude_arg,
                sa_restarts_per_class: args.sa_restarts.unwrap_or(20),
                sa_steps: args.sa_steps.unwrap_or(2500),
                coarse_pool_size: args.coarse_pool.unwrap_or(40),
                top_de: args.top_de.unwrap_or(20),
                de_pop_size: args.de_pop.unwrap_or(16),
                de_generations: args.de_gens.unwrap_or(12),
                early_stop_patience: args.early_stop_patience.or(Some(4)),
                max_seq_identity: args.max_seq_identity,
                checkpoint_dir: Some(ckpt_dir.clone()),
                resume: args.resume,
                shard: shard_spec,
                seed: args.seed ^ 0x9e37_79b9,
                threads: args.threads,
                ..HexamerWorkflowConfig::default()
            };
            let lum_rep =
                design_hexamers(&lum_cfg, Some(&surrogate), &ff, &energy_opts, &daspr_cfg)?;
            fs::write(args.out_dir.join("water_lumen_screen.csv"), lum_rep.hexamer_csv())?;
            aggregate_water_de_records(abc_rep.de_evaluations, lum_rep.de_evaluations, 5, 7)
        }
        CliCampaignGoal::WaterTrimerTetramer | CliCampaignGoal::WaterDimerTrimerTetramer => {
            let schedules: Vec<RepeatSchedule> = match effective_repeat_mode {
                CliRepeatMode::Free => {
                    return Err(
                        "water-trimer-tetramer / water-dimer-trimer-tetramer requires --repeat-mode 6x4, 6766, or both".into(),
                    );
                }
                CliRepeatMode::Repeat6x4 => vec![RepeatSchedule::Repeat6x4],
                CliRepeatMode::Repeat6766 => vec![RepeatSchedule::Repeat6766],
                CliRepeatMode::Both => {
                    vec![RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766]
                }
            };
            let mut all_evals = Vec::new();
            // Fall back to the workflow defaults rather than re-stating them here, so a change to
            // the triad search budget is picked up by the CLI automatically.
            let td = TriadWorkflowConfig::default();
            for (s_idx, schedule) in schedules.into_iter().enumerate() {
                let triad_cfg = TriadWorkflowConfig {
                    schedule,
                    target_params: target_params.clone(),
                    exclude_arg,
                    excluded_residues: excluded_residues.clone(),
                    target_states: triad_target_states.clone(),
                    center_classes: center_classes.clone(),
                    trp_unit_loads: trp_loads.clone(),
                    score_mode,
                    interface_weight: stability_weights.interface,
                    pack_weight: stability_weights.pack,
                    sasa_weight: stability_weights.sasa,
                    selectivity_weight: stability_weights.selectivity,
                    coarse_selectivity_weight: args.coarse_selectivity_weight,
                    small_outer_bonus: args.small_outer_bonus,
                    max_phi_dev_deg: args.max_phi_dev,
                    lock_competitor_phi: !args.unlock_competitor_phi,
                    min_buried_hydro_ratio: args.min_buried_hydro_ratio,
                    min_buried_hydro_sasa: args.min_hydro_sasa,
                    sa_restarts_per_class: args.sa_restarts.unwrap_or(td.sa_restarts_per_class),
                    sa_steps: args.sa_steps.unwrap_or(td.sa_steps),
                    coarse_pool_size: args.coarse_pool.unwrap_or(td.coarse_pool_size),
                    top_de: args.top_de.unwrap_or(td.top_de),
                    de_pop_size: args.de_pop.unwrap_or(td.de_pop_size),
                    de_generations: args.de_gens.unwrap_or(td.de_generations),
                    early_stop_patience: args.early_stop_patience.or(td.early_stop_patience),
                    max_seq_identity: args.max_seq_identity,
                    checkpoint_dir: Some(ckpt_dir.clone()),
                    resume: args.resume,
                    shard: shard_spec,
                    seed: args.seed ^ ((s_idx as u64) * 0x9e37_79b9),
                    threads: args.threads,
                    ..TriadWorkflowConfig::default()
                };
                let rep = design_repeat_triad_oligomers(
                    &triad_cfg,
                    Some(&surrogate),
                    &ff,
                    &energy_opts,
                    &daspr_cfg,
                )?;
                let tag = schedule.label();
                fs::write(
                    args.out_dir.join(format!("water_triad_{tag}_monomers.csv")),
                    rep.monomer_csv(),
                )?;
                fs::write(
                    args.out_dir.join(format!("water_triad_{tag}_screen.csv")),
                    rep.oligomer_csv(),
                )?;
                all_evals.extend(rep.de_evaluations);
            }
            aggregate_triad_de_records(
                all_evals,
                args.goal.slug(),
                score_mode,
                &stability_weights,
                args.max_phi_dev,
                args.min_buried_hydro_ratio,
                args.min_hydro_sasa,
            )
        }
        CliCampaignGoal::WaterC4Ga => {
            let schedules: Vec<RepeatSchedule> = match effective_repeat_mode {
                CliRepeatMode::Free => {
                    return Err("water-c4-ga requires --repeat-mode 6x4, 6766, or both".into());
                }
                CliRepeatMode::Repeat6x4 => vec![RepeatSchedule::Repeat6x4],
                CliRepeatMode::Repeat6766 => vec![RepeatSchedule::Repeat6766],
                CliRepeatMode::Both => {
                    vec![RepeatSchedule::Repeat6x4, RepeatSchedule::Repeat6766]
                }
            };
            let mut all_evals = Vec::new();
            let gd = C4GaConfig::default();
            for (s_idx, schedule) in schedules.into_iter().enumerate() {
                let mut sched_params = target_params.clone();
                let (n_cap_prefix, c_cap_suffix) = if args.ga_append_endcaps {
                    let (pre, suf, n_dh, c_dh) = recommended_endcaps_for_schedule(schedule);
                    sched_params.n_term_dihedrals = n_dh;
                    sched_params.c_term_dihedrals = c_dh;
                    (pre, suf)
                } else {
                    (Vec::new(), Vec::new())
                };
                let ga_cfg = C4GaConfig {
                    schedule,
                    n_cap_prefix,
                    c_cap_suffix,
                    target_params: sched_params,
                    excluded_residues: excluded_residues.clone(),
                    repeat_tiers: ga_repeat_tiers.clone(),
                    allowed_pattern_families: ga_pattern_families.clone(),
                    arom_contact_weight: args.arom_contact_weight,
                    min_interchain_arom_pairs: args.min_arom_contacts,
                    ile_core_bias: args.ga_ile_core_bias,
                    center_require_trp: args.ga_center_require_trp,
                    min_aromatics: args.min_aromatics,
                    max_aromatics: args.max_aromatics,
                    min_trp_tyr: args.min_trp_tyr,
                    min_trp: args.min_trp,
                    max_phi_dev_deg: args.max_phi_dev,
                    lock_competitor_phi: !args.unlock_competitor_phi,
                    min_buried_hydro_ratio: args.min_buried_hydro_ratio,
                    min_buried_hydro_sasa: args.min_hydro_sasa,
                    score_mode,
                    interface_weight: stability_weights.interface,
                    pack_weight: stability_weights.pack,
                    sasa_weight: stability_weights.sasa,
                    selectivity_weight: stability_weights.selectivity,
                    ga_pop_size: args.ga_pop,
                    ga_generations: args.ga_gens,
                    top_de: args.top_de.unwrap_or(gd.top_de),
                    de_pop_size: args.de_pop.unwrap_or(gd.de_pop_size),
                    de_generations: args.de_gens.unwrap_or(gd.de_generations),
                    early_stop_patience: args.early_stop_patience.or(gd.early_stop_patience),
                    max_seq_identity: args.max_seq_identity,
                    checkpoint_dir: Some(ckpt_dir.clone()),
                    resume: args.resume,
                    shard: shard_spec,
                    seed: args.seed ^ ((s_idx as u64) * 0x9e37_79b9),
                    threads: args.threads,
                    ..C4GaConfig::default()
                };
                let rep = design_c4_ga(
                    &ga_cfg,
                    Some(&surrogate),
                    &ff,
                    &energy_opts,
                    &daspr_cfg,
                )?;
                let tag = schedule.label();
                fs::write(
                    args.out_dir.join(format!("water_c4_ga_{tag}_archive.csv")),
                    rep.archive_csv(),
                )?;
                fs::write(
                    args.out_dir.join(format!("water_c4_ga_{tag}_screen.csv")),
                    rep.screen_csv(),
                )?;
                all_evals.extend(rep.de_evaluations);
            }
            aggregate_c4_ga_de_records(
                all_evals,
                args.goal.slug(),
                score_mode,
                &stability_weights,
                args.max_phi_dev,
                args.min_buried_hydro_ratio,
                args.min_hydro_sasa,
                args.min_arom_contacts,
            )
        }
        CliCampaignGoal::MembraneOligomer => {
            let mem_cfg = MembraneWorkflowConfig {
                length,
                target_params,
                target_min_n: 4,
                target_max_n: 7,
                sa_restarts_per_class: args.sa_restarts.unwrap_or(24),
                sa_steps: args.sa_steps.unwrap_or(2200),
                coarse_pool_size: args.coarse_pool.unwrap_or(60),
                top_de: args.top_de.unwrap_or(30),
                de_pop_size: args.de_pop.unwrap_or(16),
                de_generations: args.de_gens.unwrap_or(10),
                early_stop_patience: args.early_stop_patience.or(Some(4)),
                max_seq_identity: args.max_seq_identity,
                checkpoint_dir: Some(ckpt_dir.clone()),
                resume: args.resume,
                shard: shard_spec,
                seed: args.seed,
                threads: args.threads,
                ..MembraneWorkflowConfig::default()
            };
            let rep = design_membrane_oligomers(
                &mem_cfg,
                Some(&surrogate),
                &ff,
                &energy_opts,
                &daspr_cfg,
            )?;
            let _ = write_membrane_report_files(&args.out_dir, &rep)?;
            aggregate_membrane_de_records(rep.de_evaluations, 4, 7, mem_cfg.max_dg_insert, mem_cfg.min_pore_diameter_a)
        }
    };

    export_top_candidates(&args.out_dir, args.target_candidates, args.max_seq_identity, exported)?;

    if args.plot {
        let top_csv = args.out_dir.join(format!("top{}_candidates.csv", args.target_candidates));
        if let Some(script) = find_repo_script("plot_campaign_summary.py") {
            let status = ProcessCommand::new("python3")
                .arg(&script)
                .arg(&top_csv)
                .arg("--output")
                .arg(args.out_dir.join("campaign_summary.png"))
                .status()?;
            if !status.success() {
                return Err(format!("campaign summary script exited with {status}").into());
            }
        }
    }
    Ok(())
}

fn run_merge_shards(args: MergeShardsArgs) -> Result<(), Box<dyn std::error::Error>> {
    let store = CheckpointStore::open(&args.checkpoint_dir)?;
    let pool = match args.goal {
        CliCampaignGoal::Monomer => {
            let raw: Vec<DesignCandidate> = store.read_jsonl_prefix("stage2_monomers")?;
            let mut dedup: HashMap<String, DesignCandidate> = HashMap::new();
            for c in raw {
                dedup.insert(c.sequence_with_caps.clone(), c);
            }
            monomer_cands_to_exported(dedup.into_values().collect())
        }
        CliCampaignGoal::WaterOligomer => {
            let abc: Vec<AbcdefOligomerEval> = store.read_jsonl_prefix("stage3b_abcdef")?;
            let lum_recs: Vec<HexDeCheckpointRecord> = store.read_jsonl_prefix("stage3b_lumen")?;
            let lum: Vec<HexOligomerEval> = lum_recs
                .into_iter()
                .map(|mut r| {
                    r.eval.best_pdb = r.best_pdb;
                    r.eval
                })
                .collect();
            aggregate_water_de_records(abc, lum, 5, 7)
        }
        CliCampaignGoal::WaterTrimerTetramer | CliCampaignGoal::WaterDimerTrimerTetramer => {
            let recs: Vec<TriadDeCheckpointRecord> =
                store.read_jsonl_prefix("stage3b_triad")?;
            let evals: Vec<TriadOligomerEval> = recs
                .into_iter()
                .map(|mut r| {
                    r.eval.best_pdb = r.best_pdb;
                    r.eval
                })
                .collect();
            // merge-shards re-ranks persisted evaluations; it has no weight flags of its own, so
            // it uses the same defaults the campaign run would have used.
            aggregate_triad_de_records(
                evals,
                args.goal.slug(),
                StabilityScoreMode::default(),
                &StabilityWeights::default(),
                30.0,
                0.60,
                0.0,
            )
        }
        CliCampaignGoal::WaterC4Ga => {
            let recs: Vec<C4GaDeCheckpointRecord> =
                store.read_jsonl_prefix("stage3b_c4_ga")?;
            let evals: Vec<C4GaOligomerEval> = recs
                .into_iter()
                .map(|mut r| {
                    r.eval.best_pdb = r.best_pdb;
                    r.eval
                })
                .collect();
            aggregate_c4_ga_de_records(
                evals,
                args.goal.slug(),
                StabilityScoreMode::default(),
                &StabilityWeights::default(),
                30.0,
                0.60,
                0.0,
                0,
            )
        }
        CliCampaignGoal::MembraneOligomer => {
            let recs: Vec<MembraneDeCheckpointRecord> =
                store.read_jsonl_prefix("stage3b_membrane")?;
            let evals: Vec<MembraneOligomerEval> = recs
                .into_iter()
                .map(|mut r| {
                    r.eval.best_pdb = r.best_pdb;
                    r.eval
                })
                .collect();
            aggregate_membrane_de_records(evals, 4, 7, -5.0, 3.5)
        }
    };
    export_top_candidates(&args.out_dir, args.target_candidates, args.max_seq_identity, pool)?;
    Ok(())
}

#[derive(Debug, Serialize)]
struct ThroughputRow {
    benchmark: String,
    atoms: usize,
    bude_us: f64,
    evoef2_us: f64,
    evoef1_us: f64,
    evoef2_vs_bude_ratio: f64,
    bude_rayon_ms: f64,
    evoef2_rayon_ms: f64,
}

#[derive(Debug, Serialize)]
struct RefScoreRow {
    structure: String,
    ff: String,
    total: f64,
    steric: f64,
    desolvation: f64,
    charge: f64,
    unparameterized_count: usize,
}

#[derive(Debug, Serialize)]
struct HandednessRow {
    label: String,
    sequence: String,
    ff: String,
    e_right: f64,
    e_left_mirror: f64,
    gap_left_minus_right: f64,
}

#[derive(Debug, Serialize)]
struct OptimizeCompareRow {
    ff: String,
    wall_secs: f64,
    total_evals: usize,
    bundle_radius: f64,
    pitch: f64,
    phi_c_alpha_deg: f64,
    internal_total: f64,
    interaction_total: f64,
    chain_a_ca_rmsd_1nrm: Option<f64>,
}

#[derive(Debug, Serialize)]
struct ProbeDivergenceRow {
    offset: isize,
    anchor: String,
    pair: String,
    dde_bude: f64,
    dde_evoef2: f64,
    de_ala_bude: f64,
    de_ala_evoef2: f64,
    abs_diff_dde: f64,
}

#[derive(Debug, Serialize)]
struct ProbeCompareSummary {
    n_pairs: usize,
    pearson_dde_dmc: f64,
    spearman_dde_dmc: f64,
    pearson_de_vs_ala: f64,
    spearman_de_vs_ala: f64,
    top_diverging_pairs: Vec<ProbeDivergenceRow>,
}

#[derive(Debug, Serialize)]
struct CompareFfReport {
    throughput: Vec<ThroughputRow>,
    reference_scores: Vec<RefScoreRow>,
    handedness: Vec<HandednessRow>,
    optimization: Vec<OptimizeCompareRow>,
    probe_comparison: Option<ProbeCompareSummary>,
}

fn median_us_per_eval(iters: usize, mut f: impl FnMut() -> f64) -> f64 {
    let n = iters.max(3);
    let _ = f(); // warmup
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        let t0 = Instant::now();
        let val = f();
        std::hint::black_box(val);
        samples.push(t0.elapsed().as_secs_f64() * 1.0e6);
    }
    samples.sort_by(f64::total_cmp);
    samples[n / 2]
}

fn rayon_batch_ms(batch: usize, f: impl Fn() -> f64 + Sync) -> f64 {
    let t0 = Instant::now();
    let sum: f64 = (0..batch).into_par_iter().map(|_| f()).sum();
    std::hint::black_box(sum);
    t0.elapsed().as_secs_f64() * 1.0e3
}

fn pearson_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return f64::NAN;
    }
    let mx = xs[..n].iter().sum::<f64>() / (n as f64);
    let my = ys[..n].iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs[..n].iter().zip(&ys[..n]) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        num / denom
    }
}

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0_f64; vals.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i + 1;
        while j < idx.len() && (vals[idx[j]] - vals[idx[i]]).abs() < 1e-12 {
            j += 1;
        }
        let avg = 0.5 * ((i + 1) as f64 + j as f64);
        for k in i..j {
            ranks[idx[k]] = avg;
        }
        i = j;
    }
    ranks
}

fn spearman_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let rx = average_ranks(xs);
    let ry = average_ranks(ys);
    pearson_corr(&rx, &ry)
}

fn extract_chain_ca(st: &ScoredStructure, chain_id: char) -> Vec<nalgebra::Point3<f64>> {
    st.chains
        .iter()
        .find(|c| c.chain_id == chain_id)
        .map(|c| {
            c.residues
                .iter()
                .filter(|r| r.seq_id >= 1 && !matches!(r.res_name.as_str(), "ACE" | "NH2"))
                .filter_map(|r| r.atoms.iter().find(|a| a.atom_name == "CA").map(|a| a.pos))
                .collect()
        })
        .unwrap_or_default()
}

fn run_compare_ff(args: CompareFfArgs) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(threads) = args.threads {
        if threads == 0 {
            return Err("threads must be >= 1".into());
        }
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }

    let bude_ff = ActiveForceField::load(ForceFieldKind::Bude, None)?;
    let evo2_ff = ActiveForceField::load(ForceFieldKind::EvoEf2, None)?;
    let evo1_ff = ActiveForceField::load(ForceFieldKind::EvoEf1, None)?;
    let opts = EnergyOptions::standard();
    let daspr_cfg = args.daspr.into_daspr_config();
    let has_daspr = resolve_daspr_available(&daspr_cfg).is_ok();

    let build_mono = |seq_str: &str, params: &HelixParams| -> Result<ScoredStructure, Box<dyn std::error::Error>> {
        let seq = Sequence::parse(seq_str)?;
        let bb = build_beta_helix(&seq.as_poly_ala(true), params, 'A')?;
        if has_daspr {
            Ok(pack_chain_to_structure(&bb, &seq, &daspr_cfg)?)
        } else {
            Ok(ScoredStructure::from_chain(&bb))
        }
    };

    let build_bndl = |sym: Symmetry, seq_str: &str, radius: f64, pitch: f64| -> Result<ScoredStructure, Box<dyn std::error::Error>> {
        let spec = BundleSpec {
            symmetry: sym,
            keep_gly: false,
            pack: has_daspr,
            helices: vec![HelixPlacementParams {
                sequence: seq_str.to_string(),
                bundle_radius: radius,
                pitch: Some(pitch),
                phi_c_alpha_deg: 0.0,
                azimuth_deg: None,
                z_offset: 0.0,
                orientation: Orientation::Parallel,
                twist_mode: TwistMode::CoupledDarboux,
                minor_params: HelixParams::beta_6_3(),
                chain_id: None,
            }],
        };
        let bundle = build_bundle(&spec)?;
        if has_daspr {
            let seqs = bundle_target_sequences(&spec)?;
            Ok(pack_bundle_to_structure(&bundle, &seqs, &daspr_cfg)?)
        } else {
            Ok(ScoredStructure::from_bundle(&bundle))
        }
    };

    let bench_cases: Vec<(&str, ScoredStructure)> = vec![
        ("monomer_15mer", build_mono("Ac-VGAlAvVvWlWlWlW-NH2", &HelixParams::beta_6_3_gramicidin())?),
        ("monomer_30mer", build_mono("Ac-AaLlVvWwYyKkEeQqSsTtAaLlVvWwYy-NH2", &HelixParams::beta_6_3())?),
        ("bundle_d2_tetramer", build_bndl(Symmetry::Dn(2), "VGAlAvVvWlWlWlW", 8.0, 140.0)?),
        ("bundle_c6_hexamer", build_bndl(Symmetry::Cn(6), "Ac-AaLlVvWwYyKkEeQqSsTtAaLlVvWwYy-NH2", 12.0, -140.0)?),
    ];

    let mut throughput = Vec::new();
    for (name, st) in &bench_cases {
        let atoms: usize = st.chains.iter().flat_map(|c| &c.residues).map(|r| r.atoms.len()).sum();
        let bude_us = median_us_per_eval(args.iters, || internal_energy(st, &bude_ff, &opts).total);
        let evoef2_us = median_us_per_eval(args.iters, || internal_energy(st, &evo2_ff, &opts).total);
        let evoef1_us = median_us_per_eval(args.iters, || internal_energy(st, &evo1_ff, &opts).total);
        let bude_rayon_ms = rayon_batch_ms(64, || internal_energy(st, &bude_ff, &opts).total);
        let evoef2_rayon_ms = rayon_batch_ms(64, || internal_energy(st, &evo2_ff, &opts).total);
        throughput.push(ThroughputRow {
            benchmark: (*name).to_string(),
            atoms,
            bude_us,
            evoef2_us,
            evoef1_us,
            evoef2_vs_bude_ratio: evoef2_us / bude_us.max(1e-6),
            bude_rayon_ms,
            evoef2_rayon_ms,
        });
    }

    let mut reference_scores = Vec::new();
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in ["examples/1NRM_poly_ala.pdb", "examples/2RQO_poly_ala.pdb"] {
        let path = manifest_dir.join(rel);
        if path.is_file() {
            let st = ScoredStructure::from_pdb_str(&fs::read_to_string(&path)?)?;
            for ff in [&bude_ff, &evo2_ff, &evo1_ff] {
                let s = internal_energy(&st, ff, &opts);
                reference_scores.push(RefScoreRow {
                    structure: rel.to_string(),
                    ff: ff.name().to_string(),
                    total: s.total,
                    steric: s.steric,
                    desolvation: s.desolvation,
                    charge: s.charge,
                    unparameterized_count: s.unparameterized_atoms.len(),
                });
            }
        }
    }

    let mut handedness = Vec::new();
    let hand_cases = [
        ("poly_ala_16", "Ac-AaAaAaAaAaAaAaAa-NH2", HelixParams::beta_6_3()),
        ("gramicidin_15", "VGAlAvVvWlWlWlW", HelixParams::beta_6_3_gramicidin()),
        ("polar_salt_12", "Ac-SsKkEeRrQqNnWwYyAaLlVvIi-NH2", HelixParams::beta_6_3()),
    ];
    for (label, seq_str, r_params) in hand_cases {
        let l_params = r_params.mirror_enantiomer();
        let st_r = build_mono(seq_str, &r_params)?;
        let st_l = build_mono(seq_str, &l_params)?;
        for ff in [&bude_ff, &evo2_ff, &evo1_ff] {
            let er = internal_energy(&st_r, ff, &opts).total;
            let el = internal_energy(&st_l, ff, &opts).total;
            handedness.push(HandednessRow {
                label: label.to_string(),
                sequence: seq_str.to_string(),
                ff: ff.name().to_string(),
                e_right: er,
                e_left_mirror: el,
                gap_left_minus_right: el - er,
            });
        }
    }

    let mut optimization = Vec::new();
    let opt_yaml = manifest_dir.join("examples/optimize_d2_gramicidin.yaml");
    let ref_1nrm_ca = manifest_dir
        .join("examples/1NRM_poly_ala.pdb")
        .is_file()
        .then(|| {
            fs::read_to_string(manifest_dir.join("examples/1NRM_poly_ala.pdb"))
                .ok()
                .and_then(|txt| ScoredStructure::from_pdb_str(&txt).ok())
                .map(|st| extract_chain_ca(&st, 'A'))
        })
        .flatten();

    if !args.skip_optimize && has_daspr && opt_yaml.is_file() {
        let mut spec: OptimizeSpec = serde_yml::from_str(&fs::read_to_string(&opt_yaml)?)?;
        spec.de.seed = args.seed;
        for ff in [&bude_ff, &evo2_ff, &evo1_ff] {
            let t0 = Instant::now();
            let res = optimize_bundle(&spec, ff, &opts, &daspr_cfg)?;
            let wall_secs = t0.elapsed().as_secs_f64();
            let h0 = &res.best_spec.helices[0];
            let best_st = ScoredStructure::from_pdb_str(&res.best_pdb)?;
            let chain_a_ca = extract_chain_ca(&best_st, 'A');
            let rmsd = ref_1nrm_ca.as_ref().and_then(|ref_ca| {
                if ref_ca.len() == chain_a_ca.len() && !ref_ca.is_empty() {
                    kabsch_rmsd(&chain_a_ca, ref_ca).ok()
                } else {
                    None
                }
            });
            optimization.push(OptimizeCompareRow {
                ff: ff.name().to_string(),
                wall_secs,
                total_evals: res.total_evals,
                bundle_radius: h0.bundle_radius,
                pitch: h0.pitch.unwrap_or(0.0),
                phi_c_alpha_deg: h0.phi_c_alpha_deg,
                internal_total: res.best_energy.internal.total,
                interaction_total: res.best_energy.interaction.total,
                chain_a_ca_rmsd_1nrm: rmsd,
            });
        }
    }

    let probe_comparison = if args.include_probe && has_daspr {
        let pcfg = ProbeConfig {
            threads: args.threads,
            ..ProbeConfig::default()
        };
        let rep_bude = probe_pair_interactions(&pcfg, &bude_ff, &opts, &daspr_cfg)?;
        let rep_evo2 = probe_pair_interactions(&pcfg, &evo2_ff, &opts, &daspr_cfg)?;
        let mut map_bude: HashMap<(isize, Chirality, char, char), (f64, f64)> = HashMap::new();
        for r in &rep_bude.rows {
            map_bude.insert(
                (r.offset, r.anchor_chirality, r.res_i_code, r.res_j_code),
                (r.dde_dmc, r.de_vs_ala),
            );
        }
        let mut xs_dmc = Vec::new();
        let mut ys_dmc = Vec::new();
        let mut xs_ala = Vec::new();
        let mut ys_ala = Vec::new();
        let mut divs = Vec::new();
        for r in &rep_evo2.rows {
            if let Some(&(b_dmc, b_ala)) =
                map_bude.get(&(r.offset, r.anchor_chirality, r.res_i_code, r.res_j_code))
                && b_dmc.is_finite()
                && r.dde_dmc.is_finite()
            {
                xs_dmc.push(b_dmc);
                ys_dmc.push(r.dde_dmc);
                xs_ala.push(b_ala);
                ys_ala.push(r.de_vs_ala);
                divs.push(ProbeDivergenceRow {
                    offset: r.offset,
                    anchor: format!("{:?}", r.anchor_chirality),
                    pair: format!("{}-{}", r.res_i_code, r.res_j_code),
                    dde_bude: b_dmc,
                    dde_evoef2: r.dde_dmc,
                    de_ala_bude: b_ala,
                    de_ala_evoef2: r.de_vs_ala,
                    abs_diff_dde: (r.dde_dmc - b_dmc).abs(),
                });
            }
        }
        divs.sort_by(|a, b| b.abs_diff_dde.total_cmp(&a.abs_diff_dde));
        divs.truncate(10);
        Some(ProbeCompareSummary {
            n_pairs: xs_dmc.len(),
            pearson_dde_dmc: pearson_corr(&xs_dmc, &ys_dmc),
            spearman_dde_dmc: spearman_corr(&xs_dmc, &ys_dmc),
            pearson_de_vs_ala: pearson_corr(&xs_ala, &ys_ala),
            spearman_de_vs_ala: spearman_corr(&xs_ala, &ys_ala),
            top_diverging_pairs: divs,
        })
    } else {
        None
    };

    let mut md = String::new();
    md.push_str("# Force Field Comparison: BUDEFF vs EvoEF2 / EvoEF1\n\n");
    if !has_daspr {
        md.push_str("> Note: `dASPR` rotamer library was not found in this environment; side-chain packing fell back to poly-Ala/Gly and DE optimization / probe-pairs were skipped.\n\n");
    }
    md.push_str("## 1. Throughput (median us/eval & 64-eval Rayon batch ms)\n\n");
    md.push_str("| Benchmark | Heavy Atoms | BUDE (us) | EvoEF2 (us) | EvoEF1 (us) | EvoEF2/BUDE | BUDE 64x (ms) | EvoEF2 64x (ms) |\n");
    md.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for r in &throughput {
        md.push_str(&format!(
            "| {} | {} | {:.1} | {:.1} | {:.1} | {:.2}x | {:.2} | {:.2} |\n",
            r.benchmark,
            r.atoms,
            r.bude_us,
            r.evoef2_us,
            r.evoef1_us,
            r.evoef2_vs_bude_ratio,
            r.bude_rayon_ms,
            r.evoef2_rayon_ms
        ));
    }

    if !reference_scores.is_empty() {
        md.push_str("\n## 2. Reference Structures\n\n");
        md.push_str("| Structure | FF | Total | Steric | Desolv | Charge | Unparam |\n");
        md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |\n");
        for r in &reference_scores {
            md.push_str(&format!(
                "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {} |\n",
                r.structure, r.ff, r.total, r.steric, r.desolvation, r.charge, r.unparameterized_count
            ));
        }
    }

    md.push_str("\n## 3. Mirror-Decoy Handedness Gaps (`E_left - E_right`)\n\n");
    md.push_str("| Case | FF | E_right | E_left_mirror | Gap (L - R) |\n");
    md.push_str("| :--- | :--- | ---: | ---: | ---: |\n");
    for r in &handedness {
        md.push_str(&format!(
            "| {} | {} | {:.3} | {:.3} | {:+.3} |\n",
            r.label, r.ff, r.e_right, r.e_left_mirror, r.gap_left_minus_right
        ));
    }

    if !optimization.is_empty() {
        md.push_str("\n## 4. Seeded D2 Gramicidin DE Optimization\n\n");
        md.push_str("| FF | Time (s) | Evals | Radius (A) | Pitch (A) | Phi (deg) | Internal | Interaction | ChainA CA RMSD vs 1NRM |\n");
        md.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for r in &optimization {
            let rmsd_s = r
                .chain_a_ca_rmsd_1nrm
                .map_or_else(|| "N/A".to_string(), |v| format!("{v:.3}"));
            md.push_str(&format!(
                "| {} | {:.2} | {} | {:.3} | {:.2} | {:.2} | {:.3} | {:.3} | {} |\n",
                r.ff,
                r.wall_secs,
                r.total_evals,
                r.bundle_radius,
                r.pitch,
                r.phi_c_alpha_deg,
                r.internal_total,
                r.interaction_total,
                rmsd_s
            ));
        }
    }

    if let Some(p) = &probe_comparison {
        md.push_str("\n## 5. Pairwise Probing Correlation (BUDEFF vs EvoEF2)\n\n");
        md.push_str(&format!(
            "- Pairs compared: `{}`\n- `ddE_DMC`: Pearson `r = {:.4}`, Spearman `rho = {:.4}`\n- `dE_vs_Ala`: Pearson `r = {:.4}`, Spearman `rho = {:.4}`\n\n",
            p.n_pairs, p.pearson_dde_dmc, p.spearman_dde_dmc, p.pearson_de_vs_ala, p.spearman_de_vs_ala
        ));
        md.push_str("| Offset | Anchor | Pair | ddE BUDE | ddE EvoEF2 | dE_Ala BUDE | dE_Ala EvoEF2 |\n");
        md.push_str("| ---: | :--- | :--- | ---: | ---: | ---: | ---: |\n");
        for d in &p.top_diverging_pairs {
            md.push_str(&format!(
                "| {:+} | {} | {} | {:+.3} | {:+.3} | {:+.3} | {:+.3} |\n",
                d.offset, d.anchor, d.pair, d.dde_bude, d.dde_evoef2, d.de_ala_bude, d.de_ala_evoef2
            ));
        }
    }

    print!("{md}");

    if let Some(out_dir) = &args.out_dir {
        fs::create_dir_all(out_dir)?;
        let report = CompareFfReport {
            throughput,
            reference_scores,
            handedness,
            optimization,
            probe_comparison,
        };
        fs::write(
            out_dir.join("compare_ff_summary.json"),
            serde_json::to_string_pretty(&report)?,
        )?;
        fs::write(out_dir.join("compare_ff_report.md"), &md)?;
    }
    Ok(())
}

fn run_cap_screen(args: CapScreenArgs) -> Result<(), Box<dyn std::error::Error>> {
    let daspr_cfg = args.daspr.into_daspr_config();
    let cfg = EndCapConfig {
        run_relaxation: !args.no_relax,
        relax_de_pop: args.relax_pop,
        relax_de_gens: args.relax_gens,
        seed: args.seed,
        threads: args.threads,
        ..EndCapConfig::default()
    };
    let report = run_endcap_screen(&cfg, &daspr_cfg)?;
    write_endcap_outputs(&args.out_dir, &report)?;
    println!(
        "End-cap screen complete: {} parametric variants, {} relaxed caps -> {}",
        report.parametric_rows.len(),
        report.relax_rows.len(),
        args.out_dir.display()
    );
    if args.plot {
        let script = find_repo_script("plot_endcap_summary.py").ok_or(
            "could not locate scripts/plot_endcap_summary.py relative to cwd or CARGO_MANIFEST_DIR",
        )?;
        let status = ProcessCommand::new("python3")
            .arg(&script)
            .arg(args.out_dir.join("endcap_parametric.csv"))
            .arg(args.out_dir.join("endcap_relaxed.csv"))
            .arg("--output")
            .arg(args.out_dir.join("endcap_summary.png"))
            .status()?;
        if !status.success() {
            return Err(format!("endcap plotting script exited with {status}").into());
        }
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.command {
        Command::Monomer(args) => run_monomer(args),
        Command::Bundle(args) => run_bundle(args),
        Command::Score(args) => run_score(args),
        Command::Optimize(args) => run_optimize(args),
        Command::ProbePairs(args) => run_probe_pairs(args),
        Command::DesignSeq(args) => run_design_seq(*args),
        Command::DesignOligomers(args) => run_design_oligomers(*args),
        Command::DesignHexamers(args) => run_design_hexamers(*args),
        Command::DesignMembrane(args) => run_design_membrane(*args),
        Command::Campaign(args) => run_campaign(*args),
        Command::MergeShards(args) => run_merge_shards(args),
        Command::CompareFf(args) => run_compare_ff(args),
        Command::CapScreen(args) => run_cap_screen(args),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
