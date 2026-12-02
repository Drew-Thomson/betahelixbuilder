//! Native Rust implementation of the EvoEF2 / EvoEF1 all-atom force field.
//!
//! Adapted from the MIT-licensed EvoEF2 library (Copyright (c) 2019 Xiaoqiang Huang,
//! Huang, Pearce & Zhang, *Bioinformatics* 2020, 36:1135–1142) with full wwPDB
//! D-amino acid mirror symmetry, terminal cap support (`ACE`, `NH2`, `OXT`), and
//! deterministic reflection-invariant polar hydrogen placement ([`crate::polar_h`]).

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;

use nalgebra::Point3;
use serde::{Deserialize, Serialize};

use crate::energy::{
    EnergyError, EnergyOptions, EnergyScore, EvoEf2Breakdown, ForceField, PairInteraction,
    ScoredResidue, ScoredStructure,
};
use crate::geometry::dihedral_deg;
use crate::polar_h::{canonicalize_charmm19_h_name, generate_missing_polar_hydrogens};

const EMBEDDED_EVOEF2_JSON: &str = include_str!("../resources/evoef2_2020.json");

const ENERGY_DISTANCE_CUTOFF: f64 = 6.0;
const SCALE_BOND_14: f64 = 0.2;
const RADIUS_SCALE_VDW: f64 = 0.95;
const VDW_SPLIT_RATIO: f64 = 0.8909;
const VDW_REP_RATIO_CUTOFF: f64 = 0.70;
const HBOND_CUTOFF_MAX: f64 = 3.0;
const HBOND_OPT_DIST: f64 = 1.9;
const HBOND_LOCAL_REDUCE: f64 = 0.5;
const COULOMB_CONST: f64 = 332.0;
const DIELECTRIC_SLOPE: f64 = 40.0;
const LK_COEFF: f64 = -0.089_793_561_062_582_97; // -0.5 / pi^(3/2)
const SSBOND_DIST_OPT: f64 = 2.03;
const SSBOND_ANGL_OPT: f64 = 105.0;
const SSBOND_CUTOFF_MIN: f64 = 1.95;
const SSBOND_CUTOFF_MAX: f64 = 2.15;

/// Weight preset for the EvoEF evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvoEf2WeightSet {
    /// EvoEF2 weights optimized for protein sequence design (Table S3/S4).
    #[default]
    EvoEf2,
    /// EvoEF1 weights optimized for mutation / binding ΔΔG prediction.
    EvoEf1,
}

/// Optional physical behavior toggles for EvoEF2 scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EvoEf2Options {
    /// Replace upstream `a*eps` short-range clash constant with clean C1 linear ramp below `0.70*rmin`.
    pub linear_clash_ramp: bool,
    /// Include Table S4 amino-acid reference energy in `internal_energy` (default `true`).
    pub include_reference: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Polarity {
    Polar,
    Charged,
    NonPolar1,
    NonPolar2,
}

impl Polarity {
    fn parse(s: &str) -> Result<Self, EnergyError> {
        match s {
            "P" => Ok(Self::Polar),
            "C" => Ok(Self::Charged),
            "NP1" => Ok(Self::NonPolar1),
            "NP2" => Ok(Self::NonPolar2),
            other => Err(EnergyError::InvalidForceField(format!(
                "unknown EvoEF2 polarity '{other}'"
            ))),
        }
    }

    #[inline]
    fn is_polar_or_charged(self) -> bool {
        matches!(self, Self::Polar | Self::Charged)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HbRole {
    None,
    DonorH,
    Acceptor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Hybridization {
    None,
    Sp2,
    Sp3,
}

#[derive(Debug, Clone)]
struct EvoAtomTemplate {
    is_backbone: bool,
    is_hydrogen: bool,
    is_cb: bool,
    polarity: Polarity,
    epsilon: f64,
    radius: f64,
    charge: f64,
    hb_role: HbRole,
    hb_base_name: Option<String>,
    hybridization: Hybridization,
    dg_free: f64,
    volume: f64,
    lambda: f64,
}

#[derive(Debug, Clone)]
struct EvoResidueTemplate {
    atoms: Vec<EvoAtomTemplate>,
    name_to_idx: HashMap<String, usize>,
    /// Flat `n * n` matrix of bond separations (`12`, `13`, `14`, or `15`).
    bond_seps: Vec<u8>,
    n_atoms: usize,
    has_intra_sc_sc: bool,
}

impl EvoResidueTemplate {
    #[inline]
    fn bond_type(&self, i: usize, j: usize) -> u8 {
        self.bond_seps[i * self.n_atoms + j]
    }
}

#[derive(Debug, Clone)]
struct EvoWeights {
    intra_vdwatt: f64,
    intra_vdwrep: f64,
    intra_elec: f64,
    intra_deslv_p: f64,
    intra_deslv_h: f64,
    intra_hbscbb_dis: f64,
    intra_hbscbb_the: f64,
    intra_hbscbb_phi: f64,

    inters_vdwatt: f64,
    inters_vdwrep: f64,
    inters_elec: f64,
    inters_deslv_p: f64,
    inters_deslv_h: f64,
    inters_ssbond: f64,
    inters_hbbbbb_dis: f64,
    inters_hbbbbb_the: f64,
    inters_hbbbbb_phi: f64,
    inters_hbscbb_dis: f64,
    inters_hbscbb_the: f64,
    inters_hbscbb_phi: f64,
    inters_hbscsc_dis: f64,
    inters_hbscsc_the: f64,
    inters_hbscsc_phi: f64,

    interd_vdwatt: f64,
    interd_vdwrep: f64,
    interd_elec: f64,
    interd_deslv_p: f64,
    interd_deslv_h: f64,
    interd_ssbond: f64,
    interd_hbbbbb_dis: f64,
    interd_hbbbbb_the: f64,
    interd_hbbbbb_phi: f64,
    interd_hbscbb_dis: f64,
    interd_hbscbb_the: f64,
    interd_hbscbb_phi: f64,
    interd_hbscsc_dis: f64,
    interd_hbscsc_the: f64,
    interd_hbscsc_phi: f64,
}

impl EvoWeights {
    fn from_map(w: &HashMap<String, f64>) -> Result<Self, EnergyError> {
        let get = |k: &str| -> Result<f64, EnergyError> {
            w.get(k).copied().ok_or_else(|| {
                EnergyError::InvalidForceField(format!("missing EvoEF2 weight '{k}'"))
            })
        };
        Ok(Self {
            intra_vdwatt: get("intraR_vdwatt")?,
            intra_vdwrep: get("intraR_vdwrep")?,
            intra_elec: get("intraR_electr")?,
            intra_deslv_p: get("intraR_deslvP")?,
            intra_deslv_h: get("intraR_deslvH")?,
            intra_hbscbb_dis: get("intraR_hbscbb_dis")?,
            intra_hbscbb_the: get("intraR_hbscbb_the")?,
            intra_hbscbb_phi: get("intraR_hbscbb_phi")?,

            inters_vdwatt: get("interS_vdwatt")?,
            inters_vdwrep: get("interS_vdwrep")?,
            inters_elec: get("interS_electr")?,
            inters_deslv_p: get("interS_deslvP")?,
            inters_deslv_h: get("interS_deslvH")?,
            inters_ssbond: get("interS_ssbond")?,
            inters_hbbbbb_dis: get("interS_hbbbbb_dis")?,
            inters_hbbbbb_the: get("interS_hbbbbb_the")?,
            inters_hbbbbb_phi: get("interS_hbbbbb_phi")?,
            inters_hbscbb_dis: get("interS_hbscbb_dis")?,
            inters_hbscbb_the: get("interS_hbscbb_the")?,
            inters_hbscbb_phi: get("interS_hbscbb_phi")?,
            inters_hbscsc_dis: get("interS_hbscsc_dis")?,
            inters_hbscsc_the: get("interS_hbscsc_the")?,
            inters_hbscsc_phi: get("interS_hbscsc_phi")?,

            interd_vdwatt: get("interD_vdwatt")?,
            interd_vdwrep: get("interD_vdwrep")?,
            interd_elec: get("interD_elec")
                .or_else(|_| get("interD_electr"))?,
            interd_deslv_p: get("interD_deslvP")?,
            interd_deslv_h: get("interD_deslvH")?,
            interd_ssbond: get("interD_ssbond")?,
            interd_hbbbbb_dis: get("interD_hbbbbb_dis")?,
            interd_hbbbbb_the: get("interD_hbbbbb_the")?,
            interd_hbbbbb_phi: get("interD_hbbbbb_phi")?,
            interd_hbscbb_dis: get("interD_hbscbb_dis")?,
            interd_hbscbb_the: get("interD_hbscbb_the")?,
            interd_hbscbb_phi: get("interD_hbscbb_phi")?,
            interd_hbscsc_dis: get("interD_hbscsc_dis")?,
            interd_hbscsc_the: get("interD_hbscsc_the")?,
            interd_hbscsc_phi: get("interD_hbscsc_phi")?,
        })
    }
}

/// Loaded native Rust EvoEF2 / EvoEF1 force field.
#[derive(Debug, Clone)]
pub struct EvoEf2ForceField {
    weight_set: EvoEf2WeightSet,
    evo_opts: EvoEf2Options,
    weights: EvoWeights,
    reference_energies: HashMap<String, f64>,
    residues: HashMap<String, EvoResidueTemplate>,
    patches: HashMap<String, HashMap<String, EvoAtomTemplate>>,
}

#[derive(Deserialize)]
struct JsonAtomSpec {
    is_backbone: bool,
    is_hydrogen: bool,
    polarity: String,
    epsilon: f64,
    radius: f64,
    charge: f64,
    hb_role: Option<String>,
    hb_base: Option<String>,
    hybridization: Option<String>,
    dg_free: f64,
    volume: f64,
    lambda: f64,
}

#[derive(Deserialize)]
struct JsonResidueSpec {
    atoms: HashMap<String, JsonAtomSpec>,
    bonds: Vec<[String; 2]>,
}

#[derive(Deserialize)]
struct JsonEvoEf2File {
    weights: HashMap<String, HashMap<String, f64>>,
    reference_energies: HashMap<String, HashMap<String, f64>>,
    patches: HashMap<String, HashMap<String, JsonAtomSpec>>,
    residues: HashMap<String, JsonResidueSpec>,
}

fn parse_atom_spec(name_upper: &str, spec: JsonAtomSpec) -> Result<EvoAtomTemplate, EnergyError> {
    let hb_role = match spec.hb_role.as_deref() {
        None => HbRole::None,
        Some("H") => HbRole::DonorH,
        Some("A") => HbRole::Acceptor,
        Some(other) => {
            return Err(EnergyError::InvalidForceField(format!(
                "unknown hb_role '{other}'"
            )));
        }
    };
    let hybridization = match spec.hybridization.as_deref() {
        None => Hybridization::None,
        Some("SP2") => Hybridization::Sp2,
        Some("SP3") => Hybridization::Sp3,
        Some(other) => {
            return Err(EnergyError::InvalidForceField(format!(
                "unknown hybridization '{other}'"
            )));
        }
    };
    let is_cb = name_upper == "CB";
    Ok(EvoAtomTemplate {
        is_backbone: spec.is_backbone,
        is_hydrogen: spec.is_hydrogen,
        is_cb,
        polarity: Polarity::parse(&spec.polarity)?,
        epsilon: spec.epsilon,
        radius: spec.radius,
        charge: spec.charge,
        hb_role,
        hb_base_name: spec.hb_base,
        hybridization,
        dg_free: spec.dg_free,
        volume: spec.volume,
        lambda: spec.lambda,
    })
}

fn build_bond_seps(
    name_to_idx: &HashMap<String, usize>,
    n_atoms: usize,
    bonds: &[[String; 2]],
) -> Vec<u8> {
    let mut adj = vec![Vec::new(); n_atoms];
    for pair in bonds {
        if let (Some(&u), Some(&v)) = (name_to_idx.get(&pair[0]), name_to_idx.get(&pair[1])) {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    let mut matrix = vec![15_u8; n_atoms * n_atoms];
    let mut dist = vec![u8::MAX; n_atoms];
    let mut queue = VecDeque::with_capacity(n_atoms);
    for src in 0..n_atoms {
        dist.fill(u8::MAX);
        dist[src] = 0;
        queue.clear();
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            let d = dist[u];
            if d >= 3 {
                continue;
            }
            for &v in &adj[u] {
                if dist[v] == u8::MAX {
                    dist[v] = d + 1;
                    queue.push_back(v);
                }
            }
        }
        for dst in 0..n_atoms {
            let sep = match dist[dst] {
                0 => 12,
                1 => 12,
                2 => 13,
                3 => 14,
                _ => 15,
            };
            matrix[src * n_atoms + dst] = sep;
        }
    }
    matrix
}

impl EvoEf2ForceField {
    /// Loads the embedded EvoEF2 force field with Table S3/S4 design weights.
    pub fn evoef2() -> Result<Self, EnergyError> {
        Self::from_json_str(EMBEDDED_EVOEF2_JSON, EvoEf2WeightSet::EvoEf2)
    }

    /// Loads the embedded EvoEF1 force field with ΔΔG stability weights.
    pub fn evoef1() -> Result<Self, EnergyError> {
        Self::from_json_str(EMBEDDED_EVOEF2_JSON, EvoEf2WeightSet::EvoEf1)
    }

    /// Loads an EvoEF2 JSON parameter file from disk.
    pub fn from_file(path: &Path, weight_set: EvoEf2WeightSet) -> Result<Self, EnergyError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            EnergyError::Io(format!(
                "failed to read EvoEF2 force field '{}': {e}",
                path.display()
            ))
        })?;
        Self::from_json_str(&raw, weight_set)
    }

    /// Parses an EvoEF2 JSON parameter string.
    pub fn from_json_str(raw: &str, weight_set: EvoEf2WeightSet) -> Result<Self, EnergyError> {
        let parsed: JsonEvoEf2File = serde_json::from_str(raw).map_err(|e| {
            EnergyError::InvalidForceField(format!("EvoEF2 JSON parse error: {e}"))
        })?;

        let preset_key = match weight_set {
            EvoEf2WeightSet::EvoEf2 => "evoef2",
            EvoEf2WeightSet::EvoEf1 => "evoef1",
        };

        let weight_map = parsed.weights.get(preset_key).ok_or_else(|| {
            EnergyError::InvalidForceField(format!("missing weight preset '{preset_key}'"))
        })?;
        let weights = EvoWeights::from_map(weight_map)?;

        let ref_raw = parsed
            .reference_energies
            .get(preset_key)
            .ok_or_else(|| {
                EnergyError::InvalidForceField(format!(
                    "missing reference energies '{preset_key}'"
                ))
            })?;
        let reference_energies: HashMap<String, f64> = ref_raw
            .iter()
            .map(|(k, &v)| (k.to_ascii_uppercase(), v))
            .collect();

        let mut patches = HashMap::new();
        for (pname, pmap) in parsed.patches {
            let mut parsed_map = HashMap::new();
            for (aname, spec) in pmap {
                let up = aname.to_ascii_uppercase();
                let parsed_atom = parse_atom_spec(&up, spec)?;
                parsed_map.insert(up, parsed_atom);
            }
            patches.insert(pname.to_ascii_uppercase(), parsed_map);
        }

        let mut residues = HashMap::new();
        for (rname, rspec) in parsed.residues {
            let r_upper = rname.to_ascii_uppercase();
            let mut raw_atoms = rspec.atoms;
            let mut sorted_keys: Vec<String> = raw_atoms.keys().cloned().collect();
            sorted_keys.sort();
            let mut atoms = Vec::with_capacity(sorted_keys.len());
            let mut name_to_idx = HashMap::with_capacity(sorted_keys.len());
            for (idx, aname) in sorted_keys.into_iter().enumerate() {
                let up = aname.to_ascii_uppercase();
                let spec = raw_atoms.remove(&aname).expect("key came from map");
                atoms.push(parse_atom_spec(&up, spec)?);
                name_to_idx.insert(up, idx);
            }
            let n_atoms = atoms.len();
            let bond_seps = build_bond_seps(&name_to_idx, n_atoms, &rspec.bonds);
            let has_intra_sc_sc = matches!(
                r_upper.as_str(),
                "ILE" | "DIL" | "MET" | "MED" | "GLN" | "DGN" | "GLU" | "DGL" | "LYS" | "DLY"
                    | "ARG" | "DAR"
            );
            residues.insert(
                r_upper,
                EvoResidueTemplate {
                    atoms,
                    name_to_idx,
                    bond_seps,
                    n_atoms,
                    has_intra_sc_sc,
                },
            );
        }

        Ok(Self {
            weight_set,
            evo_opts: EvoEf2Options {
                linear_clash_ramp: false,
                include_reference: true,
            },
            weights,
            reference_energies,
            residues,
            patches,
        })
    }

    /// Returns a copy of this force field with custom [`EvoEf2Options`].
    pub fn with_options(mut self, opts: EvoEf2Options) -> Self {
        self.evo_opts = opts;
        self
    }

    /// Returns the weight preset used by this instance.
    pub fn weight_set(&self) -> EvoEf2WeightSet {
        self.weight_set
    }

    /// Normalizes wwPDB/dASPR atom names to CHARMM19 topology names.
    fn normalize_atom_name<'a>(&self, res_upper: &str, atom_name: &'a str) -> &'a str {
        let trimmed = canonicalize_charmm19_h_name(atom_name);
        if matches!(res_upper, "ILE" | "DIL") && trimmed.eq_ignore_ascii_case("CD1") {
            return "CD";
        }
        if trimmed.eq_ignore_ascii_case("OT1") {
            return "O";
        }
        if trimmed.eq_ignore_ascii_case("OT2") {
            return "OXT";
        }
        trimmed
    }
}

#[derive(Debug, Clone)]
struct PreparedAtom<'a> {
    atom_name: String,
    pos: Point3<f64>,
    params: &'a EvoAtomTemplate,
    local_idx: usize,
    hb_base_pos: Option<Point3<f64>>,
}

#[derive(Debug, Clone)]
struct PreparedResidue<'a> {
    chain_id: char,
    seq_id: i32,
    res_name: String,
    template: &'a EvoResidueTemplate,
    atoms: Vec<PreparedAtom<'a>>,
    center: Point3<f64>,
    bounding_radius: f64,
    is_cys: bool,
    cys_chirality_sign: f64,
}

fn prepare_chain<'a>(
    chain_id: char,
    residues: &[ScoredResidue],
    ff: &'a EvoEf2ForceField,
    sidechain_only: bool,
    extra_hs: &[Vec<crate::polar_h::PlacedPolarH>],
    unparameterized: &mut Vec<String>,
) -> Vec<PreparedResidue<'a>> {
    let mut out = Vec::with_capacity(residues.len());
    let n_res = residues.len();

    for (ri, res) in residues.iter().enumerate() {
        let res_upper = res.res_name.trim().to_ascii_uppercase();
        let Some(template) = ff.residues.get(&res_upper) else {
            for atom in &res.atoms {
                unparameterized.push(format!(
                    "{chain_id}:{} {} {}",
                    res.seq_id, res.res_name, atom.atom_name
                ));
            }
            continue;
        };

        // Determine NTER / CTER terminal status
        let has_prev_c_bond = if ri > 0 {
            let prev = &residues[ri - 1];
            let prev_c = prev.atoms.iter().find(|a| a.atom_name == "C").map(|a| a.pos);
            let cur_n = res.atoms.iter().find(|a| a.atom_name == "N").map(|a| a.pos);
            matches!((prev_c, cur_n), (Some(c), Some(n)) if (n - c).norm() < 1.85)
        } else {
            false
        };
        let is_cap = matches!(res_upper.as_str(), "ACE" | "NH2");
        let is_nter = !is_cap && !has_prev_c_bond;
        let is_cter = !is_cap && res.atoms.iter().any(|a| {
            let up = a.atom_name.trim().to_ascii_uppercase();
            up == "OXT" || up == "OT2"
        });

        let nter_patch = if is_nter {
            let key = if res_upper == "GLY" {
                "GLYP"
            } else if matches!(res_upper.as_str(), "PRO" | "DPR") {
                "PROP"
            } else {
                "NTER"
            };
            ff.patches.get(key)
        } else {
            None
        };
        let cter_patch = if is_cter {
            ff.patches.get("CTER")
        } else {
            None
        };

        // First collect raw (atom_name, pos, template, local_idx)
        let mut raw_entries: Vec<(String, Point3<f64>, &'a EvoAtomTemplate, usize)> =
            Vec::with_capacity(res.atoms.len() + extra_hs[ri].len());
        let mut name_to_pos: HashMap<String, Point3<f64>> =
            HashMap::with_capacity(res.atoms.len() + extra_hs[ri].len());

        for atom in &res.atoms {
            let norm = ff.normalize_atom_name(&res_upper, &atom.atom_name).to_ascii_uppercase();
            if norm.starts_with('H') && !template.name_to_idx.contains_key(&norm) {
                // Non-polar explicit hydrogen (e.g., HA/HB from external PDB) is ignored in CHARMM19 united-atom
                continue;
            }
            let Some(&local_idx) = template.name_to_idx.get(&norm) else {
                unparameterized.push(format!(
                    "{chain_id}:{} {} {}",
                    res.seq_id, res.res_name, atom.atom_name
                ));
                continue;
            };
            let patched_params = nter_patch
                .and_then(|p| p.get(&norm))
                .or_else(|| cter_patch.and_then(|p| p.get(&norm)))
                .unwrap_or(&template.atoms[local_idx]);
            name_to_pos.insert(norm.clone(), atom.pos);
            if sidechain_only && patched_params.is_backbone {
                continue;
            }
            raw_entries.push((norm, atom.pos, patched_params, local_idx));
        }

        for h in &extra_hs[ri] {
            let norm = h.atom_name.to_ascii_uppercase();
            if name_to_pos.contains_key(&norm) {
                continue;
            }
            if let Some(&local_idx) = template.name_to_idx.get(&norm) {
                let patched_params = nter_patch
                    .and_then(|p| p.get(&norm))
                    .unwrap_or(&template.atoms[local_idx]);
                name_to_pos.insert(norm.clone(), h.pos);
                if sidechain_only && patched_params.is_backbone {
                    continue;
                }
                raw_entries.push((norm, h.pos, patched_params, local_idx));
            }
        }

        let mut atoms = Vec::with_capacity(raw_entries.len());
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sz = 0.0;
        for (name, pos, params, local_idx) in raw_entries {
            let hb_base_pos = params
                .hb_base_name
                .as_deref()
                .and_then(|b| name_to_pos.get(b).copied());
            sx += pos.x;
            sy += pos.y;
            sz += pos.z;
            atoms.push(PreparedAtom {
                atom_name: name,
                pos,
                params,
                local_idx,
                hb_base_pos,
            });
        }

        let (center, bounding_radius) = if atoms.is_empty() {
            (res.reference_pos, 0.0)
        } else {
            let inv = 1.0 / (atoms.len() as f64);
            let c = Point3::new(sx * inv, sy * inv, sz * inv);
            let mut max_r2 = 0.0_f64;
            for a in &atoms {
                max_r2 = max_r2.max((a.pos - c).norm_squared());
            }
            (c, max_r2.sqrt())
        };

        let is_cys = matches!(res_upper.as_str(), "CYS" | "DCY");
        let cys_chirality_sign = if res_upper == "DCY" { -1.0 } else { 1.0 };
        let _ = n_res;
        out.push(PreparedResidue {
            chain_id,
            seq_id: res.seq_id,
            res_name: res_upper,
            template,
            atoms,
            center,
            bounding_radius,
            is_cys,
            cys_chirality_sign,
        });
    }

    out
}

/// Evaluates `vdw_att` between two heavy atoms at `dist`.
#[inline]
pub fn evoef2_vdw_att(r1: f64, eps1: f64, r2: f64, eps2: f64, dist: f64, bond_type: u8) -> f64 {
    if bond_type == 12 || bond_type == 13 || dist >= ENERGY_DISTANCE_CUTOFF {
        return 0.0;
    }
    let rmin = RADIUS_SCALE_VDW * (r1 + r2);
    let ratio = dist / rmin;
    if ratio < VDW_SPLIT_RATIO {
        return 0.0;
    }
    let eps = (eps1 * eps2).sqrt();
    let energy = if dist <= 5.0 {
        let inv_r6 = (1.0 / ratio).powi(6);
        eps * (inv_r6 * inv_r6 - 2.0 * inv_r6)
    } else {
        let b6 = (rmin / 5.0).powi(6);
        let a12 = b6 * b6;
        let m = eps * (a12 - 2.0 * b6);
        let n = 2.4 * eps * (b6 - a12);
        let a = 2.0 * m + n;
        let b = -33.0 * m - 17.0 * n;
        let c = 180.0 * m + 96.0 * n;
        let d = -324.0 * m - 180.0 * n;
        ((a * dist + b) * dist + c) * dist + d
    };
    let scale = if bond_type == 14 { SCALE_BOND_14 } else { 1.0 };
    energy * scale
}

/// Evaluates `vdw_rep` between two atoms (including H) at `dist`.
#[inline]
pub fn evoef2_vdw_rep(
    r1: f64,
    eps1: f64,
    r2: f64,
    eps2: f64,
    dist: f64,
    bond_type: u8,
    linear_clash_ramp: bool,
) -> f64 {
    if bond_type == 12 || bond_type == 13 {
        return 0.0;
    }
    let rmin = RADIUS_SCALE_VDW * (r1 + r2);
    let ratio = dist / rmin;
    if ratio > VDW_SPLIT_RATIO {
        return 0.0;
    }
    let eps = (eps1 * eps2).sqrt();
    let energy = if ratio >= VDW_REP_RATIO_CUTOFF {
        let inv_r6 = (1.0 / ratio).powi(6);
        eps * (inv_r6 * inv_r6 - 2.0 * inv_r6)
    } else {
        let b6_0 = (1.0 / VDW_REP_RATIO_CUTOFF).powi(6);
        let a = eps * (b6_0 * b6_0 - 2.0 * b6_0);
        let b = eps * 12.0 * (b6_0 / VDW_REP_RATIO_CUTOFF - b6_0 * b6_0 / VDW_REP_RATIO_CUTOFF);
        if linear_clash_ramp {
            b * (ratio - VDW_REP_RATIO_CUTOFF) + a
        } else {
            // Matches upstream EvoEF2 `EnergyFunction.cpp` lines 424-426 (`y0 = a * eps`, `k = b * eps`).
            (b * eps) * (ratio - VDW_REP_RATIO_CUTOFF) + (a * eps)
        }
    };
    let scale = if bond_type == 14 { SCALE_BOND_14 } else { 1.0 };
    energy * scale
}

/// Evaluates distance-dependent dielectric electrostatics (`332 * q1 * q2 / (40 * r^2)`).
#[inline]
pub fn evoef2_elec(
    r1: f64,
    q1: f64,
    r2: f64,
    q2: f64,
    dist: f64,
    bond_type: u8,
) -> f64 {
    if bond_type == 12 || bond_type == 13 || dist > ENERGY_DISTANCE_CUTOFF {
        return 0.0;
    }
    if q1.abs() < 1e-2 || q2.abs() < 1e-2 {
        return 0.0;
    }
    let d_eff = dist.max(0.8 * (r1 + r2));
    let scale = if bond_type == 14 { SCALE_BOND_14 } else { 1.0 };
    (COULOMB_CONST * q1 * q2 / (DIELECTRIC_SLOPE * d_eff * d_eff)) * scale
}

/// Evaluates Lazaridis–Karplus Gaussian desolvation `(desolv_p, desolv_h)` for two heavy atoms.
#[inline]
fn evoef2_desolv(
    a1: &EvoAtomTemplate,
    a2: &EvoAtomTemplate,
    dist: f64,
    bond_type: u8,
) -> (f64, f64) {
    if bond_type == 12 || bond_type == 13 || dist > ENERGY_DISTANCE_CUTOFF {
        return (0.0, 0.0);
    }
    let r12 = a1.radius + a2.radius;
    let d_eff = dist.max(r12);
    let inv_d2 = 1.0 / (d_eff * d_eff);
    let x1 = (d_eff - a1.radius) / a1.lambda;
    let x2 = (d_eff - a2.radius) / a2.lambda;
    let d12 = LK_COEFF * a2.volume * a1.dg_free * inv_d2 / a1.lambda * (-x1 * x1).exp();
    let d21 = LK_COEFF * a1.volume * a2.dg_free * inv_d2 / a2.lambda * (-x2 * x2).exp();

    let mut dp = 0.0;
    let mut dh = 0.0;
    if a1.polarity.is_polar_or_charged() {
        dp += d12;
    } else {
        dh += d12;
    }
    if a2.polarity.is_polar_or_charged() {
        dp += d21;
    } else {
        dh += d21;
    }
    (dp, dh)
}

/// Evaluates directional H-bond `(edist, etheta, ephi)` given donor `D -> H` and acceptor `A <- B`.
#[inline]
fn evoef2_hbond(
    h_pos: Point3<f64>,
    a_pos: Point3<f64>,
    d_pos: Point3<f64>,
    b_pos: Point3<f64>,
    dist_ha: f64,
    both_bb: bool,
    acc_hybrid: Hybridization,
) -> Option<(f64, f64, f64)> {
    if dist_ha >= HBOND_CUTOFF_MAX {
        return None;
    }
    let v_dh = h_pos - d_pos;
    let v_ha = a_pos - h_pos;
    let v_ab = b_pos - a_pos;
    let n_dh = v_dh.norm();
    let n_ab = v_ab.norm();
    if n_dh < 1e-8 || dist_ha < 1e-8 || n_ab < 1e-8 {
        return None;
    }
    // theta = angle(D - H - A), i.e. angle(-v_dh, v_ha)
    let cos_theta = ((-v_dh).dot(&v_ha) / (n_dh * dist_ha)).clamp(-1.0, 1.0);
    if cos_theta > 0.0 {
        // theta < 90 deg
        return None;
    }
    // phi = angle(H - A - B), i.e. angle(-v_ha, v_ab)
    let cos_phi = ((-v_ha).dot(&v_ab) / (dist_ha * n_ab)).clamp(-1.0, 1.0);
    let phi = cos_phi.acos();
    if phi.to_degrees() < 80.0 {
        return None;
    }

    let e_r = if dist_ha < HBOND_OPT_DIST {
        (-((dist_ha - HBOND_OPT_DIST) * std::f64::consts::PI).cos()).min(0.0)
    } else {
        -0.5 * ((std::f64::consts::PI / (HBOND_CUTOFF_MAX - HBOND_OPT_DIST))
            * (dist_ha - HBOND_OPT_DIST))
            .cos()
            - 0.5
    };
    let e_theta = -cos_theta.powi(4);
    let phi0 = if both_bb || acc_hybrid != Hybridization::Sp3 {
        150.0_f64.to_radians()
    } else {
        135.0_f64.to_radians()
    };
    let e_phi = -(phi - phi0).cos().powi(4);

    if e_r + e_theta + e_phi > 0.0 {
        return None;
    }
    Some((e_r, e_theta, e_phi))
}

fn eval_ssbond(ra: &PreparedResidue<'_>, rb: &PreparedResidue<'_>) -> f64 {
    if !ra.is_cys || !rb.is_cys {
        return 0.0;
    }
    let find = |r: &PreparedResidue<'_>, name: &str| {
        r.atoms
            .iter()
            .find(|a| a.atom_name == name)
            .map(|a| a.pos)
    };
    let (Some(sg1), Some(cb1), Some(ca1), Some(sg2), Some(cb2), Some(ca2)) = (
        find(ra, "SG"),
        find(ra, "CB"),
        find(ra, "CA"),
        find(rb, "SG"),
        find(rb, "CB"),
        find(rb, "CA"),
    ) else {
        return 0.0;
    };
    let d_ss = (sg1 - sg2).norm();
    if d_ss <= SSBOND_CUTOFF_MIN || d_ss >= SSBOND_CUTOFF_MAX {
        return 0.0;
    }
    let v_c1s1 = sg1 - cb1;
    let v_s1s2 = sg2 - sg1;
    let v_s2c2 = cb2 - sg2;
    let a_c1s1s2 = ((-v_c1s1).dot(&v_s1s2) / (v_c1s1.norm() * v_s1s2.norm()))
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    let a_c2s2s1 = ((-v_s1s2).dot(&v_s2c2) / (v_s1s2.norm() * v_s2c2.norm()))
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();

    let x_cb_sg_sg_cb = dihedral_deg(cb1, sg1, sg2, cb2).to_radians();
    // Apply chirality sign so L-CYS and D-CYS mirror disulfides have identical energy.
    let x_ca1 = ra.cys_chirality_sign * dihedral_deg(ca1, cb1, sg1, sg2).to_radians();
    let x_ca2 = rb.cys_chirality_sign * dihedral_deg(ca2, cb2, sg2, sg1).to_radians();

    let term_d = 1.0 - (-10.0 * (d_ss - SSBOND_DIST_OPT)).exp();
    let sse = 0.8 * term_d * term_d
        + 0.005 * (a_c1s1s2 - SSBOND_ANGL_OPT).powi(2)
        + 0.005 * (a_c2s2s1 - SSBOND_ANGL_OPT).powi(2)
        + (2.0 * x_cb_sg_sg_cb).cos()
        + 1.0
        + 1.25 * (x_ca1 + 2.0 * std::f64::consts::PI / 3.0).sin()
        - 1.75
        + 1.25 * (x_ca2 + 2.0 * std::f64::consts::PI / 3.0).sin()
        - 1.75;
    sse.min(0.0)
}

#[inline]
fn next_res_inter_bond_charmm19(pre_atom: &str, next_atom: &str, next_res_name: &str) -> u8 {
    let is_next_pro = matches!(next_res_name, "PRO" | "DPR");
    let pre_c_like = pre_atom == "C";
    let pre_o_or_ca_like = matches!(pre_atom, "O" | "CA" | "CH3");
    let pre_cb_or_n_like = matches!(pre_atom, "CB" | "N");

    if pre_c_like {
        if next_atom == "N" {
            return 12;
        }
        if matches!(next_atom, "CA" | "H" | "HN1" | "HN2")
            || (is_next_pro && next_atom == "CD")
        {
            return 13;
        }
        if matches!(next_atom, "CB" | "C") || (is_next_pro && next_atom == "CG") {
            return 14;
        }
    } else if pre_o_or_ca_like {
        if next_atom == "N" {
            return 13;
        }
        if matches!(next_atom, "CA" | "H" | "HN1" | "HN2")
            || (is_next_pro && next_atom == "CD")
        {
            return 14;
        }
    } else if pre_cb_or_n_like && next_atom == "N" {
        return 14;
    }
    15
}

fn score_intra_residue(
    ra: &PreparedResidue<'_>,
    ff: &EvoEf2ForceField,
    options: &EnergyOptions,
    bd: &mut EvoEf2Breakdown,
    interactions: &mut Vec<PairInteraction>,
) {
    let w = &ff.weights;
    let n = ra.atoms.len();
    for i in 0..n {
        let a = &ra.atoms[i];
        for j in (i + 1)..n {
            let b = &ra.atoms[j];
            if a.params.is_backbone && b.params.is_backbone {
                continue;
            }
            let dist_sq = (a.pos - b.pos).norm_squared();
            if dist_sq > ENERGY_DISTANCE_CUTOFF * ENERGY_DISTANCE_CUTOFF {
                continue;
            }

            let both_sc = !a.params.is_backbone && !b.params.is_backbone;
            if both_sc {
                if !ra.template.has_intra_sc_sc {
                    continue;
                }
            } else if a.params.is_cb || b.params.is_cb {
                continue;
            }

            let bond_type = ra.template.bond_type(a.local_idx, b.local_idx);
            if bond_type == 12 || bond_type == 13 {
                continue;
            }
            let dist = dist_sq.sqrt();
            let mut vdw_att = 0.0;
            let mut des_p = 0.0;
            let mut des_h = 0.0;
            if !a.params.is_hydrogen && !b.params.is_hydrogen {
                vdw_att = evoef2_vdw_att(
                    a.params.radius,
                    a.params.epsilon,
                    b.params.radius,
                    b.params.epsilon,
                    dist,
                    bond_type,
                ) * w.intra_vdwatt;
                let (dp, dh) = evoef2_desolv(a.params, b.params, dist, bond_type);
                des_p = dp * w.intra_deslv_p;
                des_h = dh * w.intra_deslv_h;
            }
            let vdw_rep = evoef2_vdw_rep(
                a.params.radius,
                a.params.epsilon,
                b.params.radius,
                b.params.epsilon,
                dist,
                bond_type,
                ff.evo_opts.linear_clash_ramp,
            ) * w.intra_vdwrep;
            let elec = if both_sc {
                0.0
            } else {
                evoef2_elec(
                    a.params.radius,
                    a.params.charge,
                    b.params.radius,
                    b.params.charge,
                    dist,
                    bond_type,
                ) * w.intra_elec
            };

            let mut hb = 0.0;
            if !both_sc && dist < HBOND_CUTOFF_MAX {
                let hb_raw = match (a.params.hb_role, b.params.hb_role) {
                    (HbRole::DonorH, HbRole::Acceptor) => a
                        .hb_base_pos
                        .zip(b.hb_base_pos)
                        .and_then(|(dp, bp)| {
                            evoef2_hbond(
                                a.pos,
                                b.pos,
                                dp,
                                bp,
                                dist,
                                false,
                                b.params.hybridization,
                            )
                        }),
                    (HbRole::Acceptor, HbRole::DonorH) => b
                        .hb_base_pos
                        .zip(a.hb_base_pos)
                        .and_then(|(dp, bp)| {
                            evoef2_hbond(
                                b.pos,
                                a.pos,
                                dp,
                                bp,
                                dist,
                                false,
                                a.params.hybridization,
                            )
                        }),
                    _ => None,
                };
                if let Some((ed, et, ep)) = hb_raw {
                    hb = ed * w.intra_hbscbb_dis
                        + et * w.intra_hbscbb_the
                        + ep * w.intra_hbscbb_phi;
                }
            }

            bd.vdw_att += vdw_att;
            bd.vdw_rep += vdw_rep;
            bd.elec += elec;
            bd.desolv_polar += des_p;
            bd.desolv_hydro += des_h;
            bd.hb_sc_bb += hb;

            if options.include_interactions {
                let st = vdw_att + vdw_rep;
                let de = des_p + des_h;
                let ch = elec + hb;
                if (st + de + ch) != 0.0 {
                    interactions.push(PairInteraction {
                        chain_a: ra.chain_id,
                        seq_id_a: ra.seq_id,
                        res_name_a: ra.res_name.clone(),
                        atom_name_a: a.atom_name.clone(),
                        chain_b: ra.chain_id,
                        seq_id_b: ra.seq_id,
                        res_name_b: ra.res_name.clone(),
                        atom_name_b: b.atom_name.clone(),
                        distance: dist,
                        steric: st,
                        desolvation: de,
                        charge: ch,
                    });
                }
            }
        }
    }
}

fn score_inter_residue(
    ra: &PreparedResidue<'_>,
    rb: &PreparedResidue<'_>,
    same_chain: bool,
    is_adjacent_seq: bool,
    ff: &EvoEf2ForceField,
    options: &EnergyOptions,
    bd: &mut EvoEf2Breakdown,
    interactions: &mut Vec<PairInteraction>,
) {
    let r_sum = ra.bounding_radius + rb.bounding_radius + ENERGY_DISTANCE_CUTOFF;
    if (ra.center - rb.center).norm_squared() > r_sum * r_sum {
        return;
    }

    let w = &ff.weights;
    let (w_att, w_rep, w_el, w_dp, w_dh, w_ss) = if same_chain {
        (
            w.inters_vdwatt,
            w.inters_vdwrep,
            w.inters_elec,
            w.inters_deslv_p,
            w.inters_deslv_h,
            w.inters_ssbond,
        )
    } else {
        (
            w.interd_vdwatt,
            w.interd_vdwrep,
            w.interd_elec,
            w.interd_deslv_p,
            w.interd_deslv_h,
            w.interd_ssbond,
        )
    };
    let local_hb_reduce = if same_chain && (ra.seq_id - rb.seq_id).abs() <= 2 {
        HBOND_LOCAL_REDUCE
    } else {
        1.0
    };

    let cutoff_sq = ENERGY_DISTANCE_CUTOFF * ENERGY_DISTANCE_CUTOFF;

    for a in &ra.atoms {
        for b in &rb.atoms {
            if is_adjacent_seq
                && options.no_neighbour_backbone
                && a.params.is_backbone
                && b.params.is_backbone
            {
                continue;
            }
            let dist_sq = (a.pos - b.pos).norm_squared();
            if dist_sq > cutoff_sq {
                continue;
            }

            let bond_type = if is_adjacent_seq {
                if !a.params.is_backbone && !b.params.is_backbone {
                    15
                } else {
                    let bt = next_res_inter_bond_charmm19(&a.atom_name, &b.atom_name, &rb.res_name);
                    if bt == 12 || bt == 13 {
                        continue;
                    }
                    bt
                }
            } else {
                15
            };

            let dist = dist_sq.sqrt();
            let mut vdw_att = 0.0;
            let mut des_p = 0.0;
            let mut des_h = 0.0;
            if !a.params.is_hydrogen && !b.params.is_hydrogen {
                vdw_att = evoef2_vdw_att(
                    a.params.radius,
                    a.params.epsilon,
                    b.params.radius,
                    b.params.epsilon,
                    dist,
                    bond_type,
                ) * w_att;
                let (dp, dh) = evoef2_desolv(a.params, b.params, dist, bond_type);
                des_p = dp * w_dp;
                des_h = dh * w_dh;
            }
            let vdw_rep = evoef2_vdw_rep(
                a.params.radius,
                a.params.epsilon,
                b.params.radius,
                b.params.epsilon,
                dist,
                bond_type,
                ff.evo_opts.linear_clash_ramp,
            ) * w_rep;
            let elec = evoef2_elec(
                a.params.radius,
                a.params.charge,
                b.params.radius,
                b.params.charge,
                dist,
                bond_type,
            ) * w_el;

            let mut hb_bb = 0.0;
            let mut hb_sb = 0.0;
            let mut hb_ss = 0.0;
            if dist < HBOND_CUTOFF_MAX {
                let both_bb = a.params.is_backbone && b.params.is_backbone;
                let both_sc = !a.params.is_backbone && !b.params.is_backbone;
                let hb_raw = match (a.params.hb_role, b.params.hb_role) {
                    (HbRole::DonorH, HbRole::Acceptor) => a
                        .hb_base_pos
                        .zip(b.hb_base_pos)
                        .and_then(|(dp, bp)| {
                            evoef2_hbond(
                                a.pos,
                                b.pos,
                                dp,
                                bp,
                                dist,
                                both_bb,
                                b.params.hybridization,
                            )
                        }),
                    (HbRole::Acceptor, HbRole::DonorH) => b
                        .hb_base_pos
                        .zip(a.hb_base_pos)
                        .and_then(|(dp, bp)| {
                            evoef2_hbond(
                                b.pos,
                                a.pos,
                                dp,
                                bp,
                                dist,
                                both_bb,
                                a.params.hybridization,
                            )
                        }),
                    _ => None,
                };
                if let Some((ed, et, ep)) = hb_raw {
                    let (wd, wt, wp) = if same_chain {
                        if both_bb {
                            (w.inters_hbbbbb_dis, w.inters_hbbbbb_the, w.inters_hbbbbb_phi)
                        } else if both_sc {
                            (w.inters_hbscsc_dis, w.inters_hbscsc_the, w.inters_hbscsc_phi)
                        } else {
                            (w.inters_hbscbb_dis, w.inters_hbscbb_the, w.inters_hbscbb_phi)
                        }
                    } else if both_bb {
                        (w.interd_hbbbbb_dis, w.interd_hbbbbb_the, w.interd_hbbbbb_phi)
                    } else if both_sc {
                        (w.interd_hbscsc_dis, w.interd_hbscsc_the, w.interd_hbscsc_phi)
                    } else {
                        (w.interd_hbscbb_dis, w.interd_hbscbb_the, w.interd_hbscbb_phi)
                    };
                    let val = local_hb_reduce * (ed * wd + et * wt + ep * wp);
                    if both_bb {
                        hb_bb = val;
                    } else if both_sc {
                        hb_ss = val;
                    } else {
                        hb_sb = val;
                    }
                }
            }

            bd.vdw_att += vdw_att;
            bd.vdw_rep += vdw_rep;
            bd.elec += elec;
            bd.desolv_polar += des_p;
            bd.desolv_hydro += des_h;
            bd.hb_bb_bb += hb_bb;
            bd.hb_sc_bb += hb_sb;
            bd.hb_sc_sc += hb_ss;

            if options.include_interactions {
                let st = vdw_att + vdw_rep;
                let de = des_p + des_h;
                let ch = elec + hb_bb + hb_sb + hb_ss;
                if (st + de + ch) != 0.0 {
                    interactions.push(PairInteraction {
                        chain_a: ra.chain_id,
                        seq_id_a: ra.seq_id,
                        res_name_a: ra.res_name.clone(),
                        atom_name_a: a.atom_name.clone(),
                        chain_b: rb.chain_id,
                        seq_id_b: rb.seq_id,
                        res_name_b: rb.res_name.clone(),
                        atom_name_b: b.atom_name.clone(),
                        distance: dist,
                        steric: st,
                        desolvation: de,
                        charge: ch,
                    });
                }
            }
        }
    }

    if !is_adjacent_seq && ra.is_cys && rb.is_cys {
        bd.ssbond += eval_ssbond(ra, rb) * w_ss;
    }
}

fn finalize_energy_score(
    bd: EvoEf2Breakdown,
    unparameterized_atoms: Vec<String>,
    interactions: Vec<PairInteraction>,
) -> EnergyScore {
    let steric = bd.vdw_att + bd.vdw_rep;
    let desolvation = bd.desolv_polar + bd.desolv_hydro;
    let charge = bd.elec + bd.hbond_total();
    let total = steric + desolvation + charge + bd.ssbond + bd.reference + bd.rotamer;
    EnergyScore {
        total,
        steric,
        desolvation,
        charge,
        unparameterized_atoms,
        interactions,
        evoef2: Some(bd),
    }
}

impl ForceField for EvoEf2ForceField {
    fn name(&self) -> &'static str {
        match self.weight_set {
            EvoEf2WeightSet::EvoEf2 => "evoef2",
            EvoEf2WeightSet::EvoEf1 => "evoef1",
        }
    }

    fn internal_energy(&self, structure: &ScoredStructure, options: &EnergyOptions) -> EnergyScore {
        let polar_hs = generate_missing_polar_hydrogens(structure);
        let mut unparameterized = Vec::new();
        let mut per_chain: Vec<Vec<PreparedResidue<'_>>> = Vec::with_capacity(structure.chains.len());
        for (ci, chain) in structure.chains.iter().enumerate() {
            per_chain.push(prepare_chain(
                chain.chain_id,
                &chain.residues,
                self,
                false,
                &polar_hs[ci],
                &mut unparameterized,
            ));
        }

        let mut bd = EvoEf2Breakdown::default();
        let mut interactions = Vec::new();

        for (ci, chain_res) in per_chain.iter().enumerate() {
            for (i, ra) in chain_res.iter().enumerate() {
                if self.evo_opts.include_reference
                    && ra.seq_id >= 1
                    && !matches!(ra.res_name.as_str(), "ACE" | "NH2")
                    && let Some(&ref_e) = self.reference_energies.get(&ra.res_name)
                {
                    bd.reference += ref_e;
                }
                score_intra_residue(ra, self, options, &mut bd, &mut interactions);
                for (j, rb) in chain_res.iter().enumerate().skip(i + 1) {
                    let is_adj = j == i + 1 && rb.seq_id == ra.seq_id + 1;
                    score_inter_residue(
                        ra,
                        rb,
                        true,
                        is_adj,
                        self,
                        options,
                        &mut bd,
                        &mut interactions,
                    );
                }
                for other_chain in &per_chain[(ci + 1)..] {
                    for rb in other_chain {
                        score_inter_residue(
                            ra,
                            rb,
                            false,
                            false,
                            self,
                            options,
                            &mut bd,
                            &mut interactions,
                        );
                    }
                }
            }
        }

        finalize_energy_score(bd, unparameterized, interactions)
    }

    fn interaction_energy(
        &self,
        structure: &ScoredStructure,
        options: &EnergyOptions,
    ) -> EnergyScore {
        let polar_hs = generate_missing_polar_hydrogens(structure);
        let mut unparameterized = Vec::new();
        let mut per_chain: Vec<Vec<PreparedResidue<'_>>> = Vec::with_capacity(structure.chains.len());
        for (ci, chain) in structure.chains.iter().enumerate() {
            per_chain.push(prepare_chain(
                chain.chain_id,
                &chain.residues,
                self,
                false,
                &polar_hs[ci],
                &mut unparameterized,
            ));
        }

        let mut bd = EvoEf2Breakdown::default();
        let mut interactions = Vec::new();
        for ci in 0..per_chain.len() {
            for cj in (ci + 1)..per_chain.len() {
                for ra in &per_chain[ci] {
                    for rb in &per_chain[cj] {
                        score_inter_residue(
                            ra,
                            rb,
                            false,
                            false,
                            self,
                            options,
                            &mut bd,
                            &mut interactions,
                        );
                    }
                }
            }
        }
        finalize_energy_score(bd, unparameterized, interactions)
    }

    fn direct_residue_pair_energy(
        &self,
        structure: &ScoredStructure,
        chain_id: char,
        seq_a: i32,
        seq_b: i32,
        sidechain_only: bool,
        options: &EnergyOptions,
    ) -> EnergyScore {
        if seq_a == seq_b {
            return EnergyScore::default();
        }
        let Some(chain_idx) = structure.chains.iter().position(|c| c.chain_id == chain_id) else {
            return EnergyScore::default();
        };
        let (lo, hi) = if seq_a < seq_b {
            (seq_a, seq_b)
        } else {
            (seq_b, seq_a)
        };
        let chain = &structure.chains[chain_idx];
        let (Some(idx_lo), Some(idx_hi)) = (
            chain.residues.iter().position(|r| r.seq_id == lo),
            chain.residues.iter().position(|r| r.seq_id == hi),
        ) else {
            return EnergyScore::default();
        };

        let polar_hs = generate_missing_polar_hydrogens(structure);
        let mut unparameterized = Vec::new();
        let prepared = prepare_chain(
            chain_id,
            &chain.residues,
            self,
            sidechain_only,
            &polar_hs[chain_idx],
            &mut unparameterized,
        );
        // Find prepared residues matching seq_id lo and hi
        let (Some(ra), Some(rb)) = (
            prepared.iter().find(|r| r.seq_id == lo),
            prepared.iter().find(|r| r.seq_id == hi),
        ) else {
            return EnergyScore::default();
        };
        let is_adj = idx_hi == idx_lo + 1 && hi == lo + 1;
        let mut bd = EvoEf2Breakdown::default();
        let mut interactions = Vec::new();
        score_inter_residue(ra, rb, true, is_adj, self, options, &mut bd, &mut interactions);
        finalize_energy_score(bd, unparameterized, interactions)
    }

    fn is_hydrophobic_atom(&self, res_name: &str, atom_name: &str) -> bool {
        let res_upper = res_name.trim().to_ascii_uppercase();
        let norm = self.normalize_atom_name(&res_upper, atom_name).to_ascii_uppercase();
        self.residues
            .get(&res_upper)
            .and_then(|tpl| tpl.name_to_idx.get(&norm).map(|&idx| &tpl.atoms[idx]))
            .is_some_and(|a| !a.is_hydrogen && !a.polarity.is_polar_or_charged() && a.dg_free > 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_evoef2_and_evoef1_with_all_l_and_d_residues() {
        let ff2 = EvoEf2ForceField::evoef2().expect("embedded JSON parses");
        let ff1 = EvoEf2ForceField::evoef1().expect("embedded JSON parses");
        assert_eq!(ff2.name(), "evoef2");
        assert_eq!(ff1.name(), "evoef1");
        for code in [
            "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
            "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "DAL", "DAR", "DSG", "DAS",
            "DCY", "DGN", "DGL", "DHI", "DIL", "DLE", "DLY", "MED", "DPN", "DPR", "DSN", "DTH",
            "DTR", "DTY", "DVA", "ACE", "NH2",
        ] {
            assert!(ff2.residues.contains_key(code), "missing residue {code}");
        }
        assert!(ff2.is_hydrophobic_atom("ALA", "CB"));
        assert!(ff2.is_hydrophobic_atom("DIL", "CD1"));
        assert!(!ff2.is_hydrophobic_atom("SER", "OG"));
    }

    #[test]
    fn analytical_terms_match_upstream_formulas() {
        // 1. VDW attractive at optimal rmin
        let r1 = 2.165;
        let r2 = 2.165;
        let eps = 0.1811;
        let rmin = 0.95 * (r1 + r2);
        let att = evoef2_vdw_att(r1, eps, r2, eps, rmin, 15);
        assert!((att - (-eps)).abs() < 1e-12);
        let rep = evoef2_vdw_rep(r1, eps, r2, eps, rmin, 15, false);
        assert_eq!(rep, 0.0);

        // 2. VDW repulsive clash below 0.8909 * rmin
        let d_clash = 0.75 * rmin;
        let rep_clash = evoef2_vdw_rep(r1, eps, r2, eps, d_clash, 15, false);
        let expected_clash = eps * ((1.0 / 0.75_f64).powi(12) - 2.0 * (1.0 / 0.75_f64).powi(6));
        assert!((rep_clash - expected_clash).abs() < 1e-12);
        assert!(rep_clash > 0.0);

        // 3. Linear vs bent H-bond
        let d = Point3::new(0.0, 0.0, 0.0);
        let h = Point3::new(1.0, 0.0, 0.0);
        let a_lin = Point3::new(2.9, 0.0, 0.0);
        let b_lin = Point3::new(3.9, 0.577_350_269, 0.0); // phi = 150 deg
        let hb_lin = evoef2_hbond(h, a_lin, d, b_lin, 1.9, true, Hybridization::Sp2).unwrap();
        assert!((hb_lin.0 - (-1.0)).abs() < 1e-10);
        assert!((hb_lin.1 - (-1.0)).abs() < 1e-10);
        assert!((hb_lin.2 - (-1.0)).abs() < 1e-6);

        let a_bent = Point3::new(1.0, 1.9, 0.0); // theta = 90 deg -> cos(theta) = 0
        let b_bent = Point3::new(1.0, 3.1, 0.0);
        let hb_bent = evoef2_hbond(h, a_bent, d, b_bent, 1.9, true, Hybridization::Sp2).unwrap();
        assert!(hb_lin.0 + hb_lin.1 + hb_lin.2 < hb_bent.0 + hb_bent.1 + hb_bent.2);
    }
}
