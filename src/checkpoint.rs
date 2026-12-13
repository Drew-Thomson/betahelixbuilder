//! Crash-safe JSONL checkpointing, deterministic shard partitioning, and surrogate caching.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::design::{DesignError, PairSurrogateModel};
use crate::energy::{EnergyOptions, ForceField};
use crate::input::HelixParams;
use crate::probe::{AnchorParity, ProbeConfig, probe_pair_interactions};
use crate::sidechain::DasprConfig;

/// Deterministic work-sharding descriptor (`candidate_id` partitioned modulo `total`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardSpec {
    pub index: usize,
    pub total: usize,
}

impl ShardSpec {
    /// Creates and validates a shard specification (`total >= 1`, `index < total`).
    pub fn new(index: usize, total: usize) -> Result<Self, String> {
        if total == 0 {
            return Err("num_shards must be >= 1".to_string());
        }
        if index >= total {
            return Err(format!(
                "shard_index ({index}) must be < num_shards ({total})"
            ));
        }
        Ok(Self { index, total })
    }

    /// Returns `true` if 1-based `candidate_id` belongs to this shard.
    pub fn contains(self, candidate_id: usize) -> bool {
        (candidate_id.saturating_sub(1)) % self.total == self.index
    }

    /// Returns shard suffix tag (`shard_00_of_04`) or `all` when single-shard.
    pub fn file_tag(self) -> String {
        format!("shard_{:02}_of_{:02}", self.index, self.total)
    }
}

/// Metadata written alongside JSONL campaign checkpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignManifest {
    pub goal: String,
    pub seed: u64,
    pub length: usize,
    pub max_seq_identity: f64,
    pub shard_index: usize,
    pub num_shards: usize,
    #[serde(default)]
    pub force_field: String,
    #[serde(default)]
    pub repeat_mode: String,
    #[serde(default)]
    pub excluded_residues: Vec<String>,
    #[serde(default)]
    pub target_states: Vec<String>,
    /// Triad center classes scanned (`aliphatic`, `aromatic`, `trp`).
    #[serde(default)]
    pub center_classes: Vec<String>,
    /// Tryptophan loads in repeat units scanned for the `trp` center class.
    #[serde(default)]
    pub trp_unit_loads: Vec<usize>,
    /// Weights of the triad stability objective: `[interface, pack, selectivity]`.
    #[serde(default)]
    pub stability_weights: Vec<f64>,
    /// Triad ranking score mode (`extensive` or `per_atom`).
    #[serde(default)]
    pub score_mode: String,
    /// Weight on buried side-chain hydrophobic SASA (Å²/chain) in `extensive` mode.
    #[serde(default)]
    pub sasa_weight: Option<f64>,
    /// Maximum allowed DE azimuthal deviation (deg) from `aligned_phi_deg`.
    #[serde(default)]
    pub max_phi_dev_deg: Option<f64>,
    /// Minimum buried hydrophobic-to-total SASA ratio for core-in orientation gating.
    #[serde(default)]
    pub min_buried_hydro_ratio: Option<f64>,
    pub version: String,
    pub timestamp_unix: u64,
}

impl CampaignManifest {
    /// Constructs a new manifest stamped with current UTC seconds and crate version.
    pub fn new(
        goal: impl Into<String>,
        seed: u64,
        length: usize,
        max_seq_identity: f64,
        shard: Option<ShardSpec>,
    ) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let (shard_index, num_shards) = shard.map_or((0, 1), |s| (s.index, s.total));
        Self {
            goal: goal.into(),
            seed,
            length,
            max_seq_identity,
            shard_index,
            num_shards,
            force_field: String::new(),
            repeat_mode: String::new(),
            excluded_residues: Vec::new(),
            target_states: Vec::new(),
            center_classes: Vec::new(),
            trp_unit_loads: Vec::new(),
            stability_weights: Vec::new(),
            score_mode: String::new(),
            sasa_weight: None,
            max_phi_dev_deg: None,
            min_buried_hydro_ratio: None,
            version: env!("CARGO_PKG_VERSION").to_string(),
            timestamp_unix: now,
        }
    }

    /// Stamps the manifest with the active force-field name.
    pub fn with_force_field(mut self, force_field: impl Into<String>) -> Self {
        self.force_field = force_field.into();
        self
    }

    /// Stamps the manifest with the active repeat schedule mode.
    pub fn with_repeat_mode(mut self, repeat_mode: impl Into<String>) -> Self {
        self.repeat_mode = repeat_mode.into();
        self
    }

    /// Stamps the manifest with hard-excluded amino acid codes.
    pub fn with_excluded_residues(mut self, excluded: Vec<String>) -> Self {
        self.excluded_residues = excluded;
        self
    }

    /// Stamps the manifest with target oligomer state labels.
    pub fn with_target_states(mut self, targets: Vec<String>) -> Self {
        self.target_states = targets;
        self
    }

    /// Stamps the manifest with the triad center classes and tryptophan loads scanned.
    pub fn with_trp_scan(mut self, center_classes: Vec<String>, trp_unit_loads: Vec<usize>) -> Self {
        self.center_classes = center_classes;
        self.trp_unit_loads = trp_unit_loads;
        self
    }

    /// Stamps the manifest with the stability weights as `[interface, pack, selectivity]`.
    pub fn with_stability_weights(mut self, interface: f64, pack: f64, selectivity: f64) -> Self {
        self.stability_weights = vec![interface, pack, selectivity];
        self
    }

    /// Stamps the manifest with the triad ranking score mode (`extensive` or `per_atom`).
    pub fn with_score_mode(mut self, score_mode: impl Into<String>) -> Self {
        self.score_mode = score_mode.into();
        self
    }

    /// Stamps the manifest with the buried hydrophobic SASA weight (Å²/chain).
    pub fn with_sasa_weight(mut self, sasa_weight: f64) -> Self {
        self.sasa_weight = Some(sasa_weight);
        self
    }

    /// Stamps the manifest with the triad rotational lock and hydrophobic-core ratio gate.
    pub fn with_orientation_gates(
        mut self,
        max_phi_dev_deg: f64,
        min_buried_hydro_ratio: f64,
    ) -> Self {
        self.max_phi_dev_deg = Some(max_phi_dev_deg);
        self.min_buried_hydro_ratio = Some(min_buried_hydro_ratio);
        self
    }
}

/// Thread-safe append-only JSONL checkpoint store for resumable cloud/local campaigns.
pub struct CheckpointStore {
    dir: PathBuf,
    lock: Mutex<()>,
}

impl CheckpointStore {
    /// Opens or creates a checkpoint directory on disk.
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Self> {
        let path = dir.as_ref().to_path_buf();
        fs::create_dir_all(&path)?;
        Ok(Self {
            dir: path,
            lock: Mutex::new(()),
        })
    }

    /// Returns the underlying checkpoint directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Writes `manifest` to `campaign_manifest.json` (and per-shard manifest if sharded).
    pub fn write_manifest(&self, manifest: &CampaignManifest) -> io::Result<()> {
        let _guard = self.lock.lock().expect("checkpoint mutex poisoned");
        let payload = serde_json::to_string_pretty(manifest).map_err(io::Error::other)?;
        fs::write(self.dir.join("campaign_manifest.json"), &payload)?;
        if manifest.num_shards > 1 {
            let shard_name = format!(
                "campaign_manifest_shard_{:02}_of_{:02}.json",
                manifest.shard_index, manifest.num_shards
            );
            fs::write(self.dir.join(shard_name), &payload)?;
        }
        Ok(())
    }

    /// Appends a single serialized record as one JSON line and flushes immediately.
    pub fn append_jsonl<T: Serialize>(&self, filename: &str, record: &T) -> io::Result<()> {
        let line = serde_json::to_string(record).map_err(io::Error::other)?;
        let _guard = self.lock.lock().expect("checkpoint mutex poisoned");
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join(filename))?;
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
        file.flush()
    }

    /// Reads all valid records from `filename`, ignoring any truncated trailing line after a crash.
    pub fn read_jsonl<T: DeserializeOwned>(&self, filename: &str) -> io::Result<Vec<T>> {
        let path = self.dir.join(filename);
        if !path.is_file() {
            return Ok(Vec::new());
        }
        let file = File::open(&path)?;
        let reader = BufReader::new(file);
        let mut out = Vec::new();
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = match line_res {
                Ok(l) => l,
                Err(err) => {
                    eprintln!(
                        "warning: stopping JSONL read of '{}' at line {} ({err})",
                        path.display(),
                        line_idx + 1
                    );
                    break;
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<T>(trimmed) {
                Ok(val) => out.push(val),
                Err(err) => {
                    eprintln!(
                        "warning: skipping malformed JSONL line {} in '{}': {err}",
                        line_idx + 1,
                        path.display()
                    );
                }
            }
        }
        Ok(out)
    }

    /// Lists and loads all JSONL files matching a filename prefix (e.g. `stage3b_` across shards).
    pub fn read_jsonl_prefix<T: DeserializeOwned>(&self, prefix: &str) -> io::Result<Vec<T>> {
        let mut files: Vec<String> = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file()
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name.starts_with(prefix)
                && name.ends_with(".jsonl")
            {
                files.push(name.to_string());
            }
        }
        files.sort();
        let mut merged = Vec::new();
        for name in files {
            merged.extend(self.read_jsonl::<T>(&name)?);
        }
        Ok(merged)
    }
}

/// Loads a cached `probe-pairs` CSV if present, otherwise computes and caches it atomically.
pub fn load_or_build_surrogate<F: ForceField + ?Sized>(
    cache_path: &Path,
    params: &HelixParams,
    ff: &F,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
    threads: Option<usize>,
) -> Result<PairSurrogateModel, DesignError> {
    if cache_path.is_file() {
        return PairSurrogateModel::from_csv(cache_path, params.handedness);
    }
    let probe_cfg = ProbeConfig {
        minor_params: params.clone(),
        anchor: AnchorParity::Both,
        threads,
        ..ProbeConfig::default()
    };
    let report = probe_pair_interactions(&probe_cfg, ff, energy_opts, daspr_cfg)?;
    if let Some(parent) = cache_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| DesignError::Io(e.to_string()))?;
    }
    let tmp_path = cache_path.with_extension("csv.tmp");
    fs::write(&tmp_path, report.to_csv()).map_err(|e| DesignError::Io(e.to_string()))?;
    fs::rename(&tmp_path, cache_path).map_err(|e| DesignError::Io(e.to_string()))?;
    PairSurrogateModel::from_probe_report(&report, params.handedness)
}
