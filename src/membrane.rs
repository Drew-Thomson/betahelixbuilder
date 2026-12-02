//! Implicit lipid bilayer depth-dependent solvation, radial SASA decomposition,
//! and transmembrane axial pore geometry evaluation.
//!
//! Combines native BUDEFF vacuum/internal packing energies with a smooth continuum
//! POPC-like membrane model parameterized by whole-residue bilayer-core transfer free
//! energies (Moon & Fleming, *PNAS* 2011) and interfacial transfer free energies
//! (Wimley & White, *Nat. Struct. Biol.* 1996) applied symmetrically to both L- and
//! D-amino acid stereoisomers.

use serde::{Deserialize, Serialize};

use crate::energy::{
    BundleEnergyReport, EnergyOptions, ForceField, ScoredStructure, bondi_vdw_radius,
    evaluate_bundle, fibonacci_unit_sphere,
};
use crate::input::CanonicalResidue;

/// Continuum lipid bilayer parameters (axis along Cartesian $z$, center at $z = 0$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneParams {
    /// Half-width $z_0$ of the hydrocarbon core ($\text{\AA}$, default `15.0`).
    pub hydrophobic_half_thickness_a: f64,
    /// Midplane distance $z_{\mathrm{if}}$ of the headgroup interfacial belt ($\text{\AA}$, default `16.5`).
    pub interface_center_a: f64,
    /// Gaussian interfacial width $\sigma_{\mathrm{if}}$ ($\text{\AA}$, default `3.0`).
    pub interface_sigma_a: f64,
    /// Double-sigmoid boundary steepness $k$ ($\text{\AA}^{-1}$, default `0.7`).
    pub transition_steepness_k: f64,
    /// Water probe radius for Shrake-Rupley SASA ($\text{\AA}$, default `1.4`).
    pub sasa_probe_radius_a: f64,
    /// Number of Fibonacci sphere surface points per heavy atom (default `92`).
    pub sasa_sphere_points: usize,
    /// Multiplicative weight on membrane transfer solvation $\Delta G_{\mathrm{solv}}$ (default `1.0`).
    pub solvation_weight: f64,
    /// Minimum axial clearance margin inside helix ring radius defining hydrated lumen (default `2.5` Å).
    pub lumen_aqueous_radius_a: f64,
    /// Axial slice thickness ($\text{\AA}$) for transmembrane pore profiling (default `2.0`).
    pub pore_slice_width_a: f64,
    /// Inclusive axial range $[z_{\min}, z_{\max}]$ ($\text{\AA}$) over which pore slices are measured.
    pub pore_z_range_a: (f64, f64),
}

impl Default for MembraneParams {
    fn default() -> Self {
        Self {
            hydrophobic_half_thickness_a: 15.0,
            interface_center_a: 16.5,
            interface_sigma_a: 3.0,
            transition_steepness_k: 0.7,
            sasa_probe_radius_a: 1.4,
            sasa_sphere_points: 92,
            solvation_weight: 1.0,
            lumen_aqueous_radius_a: 2.5,
            pore_slice_width_a: 2.0,
            pore_z_range_a: (-10.0, 10.0),
        }
    }
}

/// Radial SASA decomposition (all values in $\text{\AA}^2$) summed over a structure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneSasaReport {
    /// Total isolated-chain SASA across all chains.
    pub isolated_total_sasa: f64,
    /// Surface area occluded by inter-chain oligomerization interfaces.
    pub buried_interface_sasa: f64,
    /// Bilayer-exposed surface area facing acyl tails or interfacial headgroups.
    pub lipid_exposed_sasa: f64,
    /// Water-exposed surface area facing an enclosed central oligomeric pore ($M \ge 4$).
    pub lumen_exposed_sasa: f64,
    /// Surface area in extramembrane aqueous cap regions ($f_{\mathrm{core}} + f_{\mathrm{if}} < 0.05$).
    pub aqueous_cap_sasa: f64,
}

/// Complete physical evaluation of a membrane monomer or oligomeric bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneEnergyReport {
    pub bude: BundleEnergyReport,
    /// Total membrane transfer free energy $\Delta G_{\mathrm{memb}}$ (kcal/mol, favorable $< 0$).
    pub dg_membrane_solvation: f64,
    /// Membrane transfer free energy per chain ($\Delta G_{\mathrm{memb}} / M$, kcal/mol).
    pub dg_transfer_per_chain: f64,
    /// Estimated membrane insertion free energy per chain (kcal/mol, favorable $< -5.0$).
    pub dg_insertion_est: f64,
    /// Combined objective `bude.internal.total + dg_membrane_solvation` used by optimizer.
    pub e_total_membrane: f64,
    pub sasa: MembraneSasaReport,
    pub buried_interface_sasa_per_chain: f64,
    pub lipid_exposed_sasa_per_chain: f64,
    pub lumen_exposed_sasa_per_chain: f64,
    pub min_pore_diameter_a: f64,
    pub mean_pore_diameter_a: f64,
    pub slice_pore_diameters_a: Vec<f64>,
}

#[inline]
fn stable_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Smooth hydrocarbon core fraction $f_{\mathrm{core}}(z) \in (0, 1]$:
/// $$f_{\mathrm{core}}(z) = \sigma\!\left(k(z + z_0)\right)\,\sigma\!\left(k(z_0 - z)\right)$$
pub fn core_fraction(z: f64, params: &MembraneParams) -> f64 {
    let k = params.transition_steepness_k.max(1e-3);
    let z0 = params.hydrophobic_half_thickness_a.max(0.0);
    stable_sigmoid(k * (z + z0)) * stable_sigmoid(k * (z0 - z))
}

/// Symmetric Gaussian interfacial belt weight $f_{\mathrm{if}}(z) \in [0, 1]$:
/// $$f_{\mathrm{if}}(z) = \min\!\left(1,\; \exp\!\left(-\frac{(z - z_{\mathrm{if}})^2}{2\sigma_{\mathrm{if}}^2}\right) + \exp\!\left(-\frac{(z + z_{\mathrm{if}})^2}{2\sigma_{\mathrm{if}}^2}\right)\right)$$
pub fn interface_weight(z: f64, params: &MembraneParams) -> f64 {
    let z_if = params.interface_center_a;
    let inv_two_sig2 = 1.0 / (2.0 * params.interface_sigma_a.max(0.1).powi(2));
    let w_pos = (-(z - z_if).powi(2) * inv_two_sig2).exp();
    let w_neg = (-(z + z_if).powi(2) * inv_two_sig2).exp();
    (w_pos + w_neg).min(1.0)
}

/// Maps any wwPDB L- or D-amino acid 3-letter code to [`CanonicalResidue`].
pub fn canonical_residue_from_pdb_code(res_name: &str) -> Option<CanonicalResidue> {
    let upper = res_name.trim().to_ascii_uppercase();
    match upper.as_str() {
        "ALA" | "DAL" => Some(CanonicalResidue::Ala),
        "ARG" | "DAR" => Some(CanonicalResidue::Arg),
        "ASN" | "DSG" => Some(CanonicalResidue::Asn),
        "ASP" | "DAS" => Some(CanonicalResidue::Asp),
        "CYS" | "DCY" => Some(CanonicalResidue::Cys),
        "GLN" | "DGN" => Some(CanonicalResidue::Gln),
        "GLU" | "DGL" => Some(CanonicalResidue::Glu),
        "GLY" => Some(CanonicalResidue::Gly),
        "HIS" | "DHI" => Some(CanonicalResidue::His),
        "ILE" | "DIL" => Some(CanonicalResidue::Ile),
        "LEU" | "DLE" => Some(CanonicalResidue::Leu),
        "LYS" | "DLY" => Some(CanonicalResidue::Lys),
        "MET" | "MED" => Some(CanonicalResidue::Met),
        "PHE" | "DPN" => Some(CanonicalResidue::Phe),
        "PRO" | "DPR" => Some(CanonicalResidue::Pro),
        "SER" | "DSN" => Some(CanonicalResidue::Ser),
        "THR" | "DTH" => Some(CanonicalResidue::Thr),
        "TRP" | "DTR" => Some(CanonicalResidue::Trp),
        "TYR" | "DTY" => Some(CanonicalResidue::Tyr),
        "VAL" | "DVA" => Some(CanonicalResidue::Val),
        _ => None,
    }
}

/// Whole-residue water-to-bilayer hydrocarbon core transfer free energy (Moon & Fleming 2011, kcal/mol).
///
/// Negative values favor hydrocarbon burial; stereochemically symmetric across L and D enantiomers.
pub fn transfer_dg_core(res_name: &str) -> f64 {
    match canonical_residue_from_pdb_code(res_name) {
        Some(CanonicalResidue::Ala) => 0.00,
        Some(CanonicalResidue::Leu) => -1.81,
        Some(CanonicalResidue::Ile) => -1.56,
        Some(CanonicalResidue::Val) => -0.78,
        Some(CanonicalResidue::Phe) => -2.20,
        Some(CanonicalResidue::Met) => -0.76,
        Some(CanonicalResidue::Trp) => -0.38,
        Some(CanonicalResidue::Tyr) => 1.09,
        Some(CanonicalResidue::Cys) => 0.49,
        Some(CanonicalResidue::Gly) => 1.72,
        Some(CanonicalResidue::Pro) => 1.52,
        Some(CanonicalResidue::Ser) => 1.83,
        Some(CanonicalResidue::Thr) => 1.78,
        Some(CanonicalResidue::Asn) => 3.47,
        Some(CanonicalResidue::Gln) => 3.01,
        Some(CanonicalResidue::His) => 4.76,
        Some(CanonicalResidue::Asp) => 2.95,
        Some(CanonicalResidue::Glu) => 1.64,
        Some(CanonicalResidue::Lys) => 5.39,
        Some(CanonicalResidue::Arg) => 3.71,
        None => 0.0,
    }
}

/// Whole-residue water-to-membrane interface transfer free energy (Wimley & White 1996, kcal/mol).
///
/// Captures the strong interfacial anchoring of Trp (`-1.85`), Phe (`-1.13`), and Tyr (`-0.94`).
/// Stereochemically symmetric across L and D enantiomers.
pub fn transfer_dg_interface(res_name: &str) -> f64 {
    match canonical_residue_from_pdb_code(res_name) {
        Some(CanonicalResidue::Trp) => -1.85,
        Some(CanonicalResidue::Phe) => -1.13,
        Some(CanonicalResidue::Tyr) => -0.94,
        Some(CanonicalResidue::Leu) => -0.56,
        Some(CanonicalResidue::Ile) => -0.31,
        Some(CanonicalResidue::Cys) => -0.24,
        Some(CanonicalResidue::Met) => -0.23,
        Some(CanonicalResidue::Val) => 0.07,
        Some(CanonicalResidue::Ala) => 0.17,
        Some(CanonicalResidue::Gly) => 0.01,
        Some(CanonicalResidue::Ser) => 0.13,
        Some(CanonicalResidue::Thr) => 0.14,
        Some(CanonicalResidue::Asn) => 0.42,
        Some(CanonicalResidue::Gln) => 0.58,
        Some(CanonicalResidue::Pro) => 0.45,
        Some(CanonicalResidue::His) => 0.17,
        Some(CanonicalResidue::Arg) => 0.81,
        Some(CanonicalResidue::Lys) => 0.99,
        Some(CanonicalResidue::Asp) => 1.23,
        Some(CanonicalResidue::Glu) => 2.02,
        None => 0.0,
    }
}

fn reference_exposed_sasa(res_name: &str) -> f64 {
    match canonical_residue_from_pdb_code(res_name) {
        Some(CanonicalResidue::Gly) => 85.0,
        Some(CanonicalResidue::Ala) => 115.0,
        Some(CanonicalResidue::Ser) | Some(CanonicalResidue::Cys) => 130.0,
        Some(CanonicalResidue::Pro)
        | Some(CanonicalResidue::Thr)
        | Some(CanonicalResidue::Val) => 150.0,
        Some(CanonicalResidue::Asp) | Some(CanonicalResidue::Asn) => 160.0,
        Some(CanonicalResidue::Leu)
        | Some(CanonicalResidue::Ile)
        | Some(CanonicalResidue::Glu)
        | Some(CanonicalResidue::Gln) => 185.0,
        Some(CanonicalResidue::His) | Some(CanonicalResidue::Met) => 200.0,
        Some(CanonicalResidue::Lys) | Some(CanonicalResidue::Phe) => 215.0,
        Some(CanonicalResidue::Tyr) | Some(CanonicalResidue::Arg) => 235.0,
        Some(CanonicalResidue::Trp) => 255.0,
        None => 160.0,
    }
}

#[derive(Clone, Copy)]
struct MemAtom {
    x: f64,
    y: f64,
    z: f64,
    r_ext: f64,
    chain_idx: usize,
    res_slot: usize,
}

/// Computes radial SASA decomposition and depth-weighted membrane transfer solvation per structure.
///
/// Each surface point on a heavy atom outside extramembrane caps ($f_{\mathrm{core}} + f_{\mathrm{if}} \ge 0.05$)
/// is classified as either hydrated central-pore lumen (when $M \ge 4$, inward relative to chain centroid, and
/// $r_{\perp} < r_{\mathrm{chain}} - r_{\mathrm{margin}}$) or lipid-exposed; occluded points relative to the
/// isolated chain accumulate into `buried_interface_sasa`.
pub fn compute_membrane_sasa_and_solvation(
    structure: &ScoredStructure,
    params: &MembraneParams,
) -> (MembraneSasaReport, f64) {
    let unit_sphere = fibonacci_unit_sphere(params.sasa_sphere_points);
    let four_pi = 4.0 * std::f64::consts::PI;
    let inv_pts = 1.0 / (unit_sphere.len() as f64);
    let m_chains = structure.chains.len();
    let probe = params.sasa_probe_radius_a.max(0.0);

    // Per-chain CA centroids in xy and helix radial distances from bundle axis
    let mut chain_centers_xy = vec![(0.0_f64, 0.0_f64); m_chains];
    let mut chain_radii_xy = vec![0.0_f64; m_chains];
    let mut chain_u_out = vec![(0.0_f64, 0.0_f64); m_chains];
    for (ci, chain) in structure.chains.iter().enumerate() {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut cnt = 0usize;
        for res in &chain.residues {
            if res.seq_id <= 0 || res.res_name == "ACE" || res.res_name == "NH2" {
                continue;
            }
            if let Some(ca) = res.atoms.iter().find(|a| a.atom_name == "CA") {
                sx += ca.pos.x;
                sy += ca.pos.y;
                cnt += 1;
            }
        }
        if cnt > 0 {
            let cx = sx / (cnt as f64);
            let cy = sy / (cnt as f64);
            let r_xy = cx.hypot(cy);
            chain_centers_xy[ci] = (cx, cy);
            chain_radii_xy[ci] = r_xy;
            if r_xy > 1e-6 {
                chain_u_out[ci] = (cx / r_xy, cy / r_xy);
            }
        }
    }

    struct ResAccum<'a> {
        res_name: &'a str,
        ca_z: f64,
        lipid_sasa: f64,
    }

    let mut atoms: Vec<MemAtom> = Vec::new();
    let mut res_accums: Vec<ResAccum<'_>> = Vec::new();
    for (ci, chain) in structure.chains.iter().enumerate() {
        for res in &chain.residues {
            if res.seq_id <= 0 || res.res_name == "ACE" || res.res_name == "NH2" {
                continue;
            }
            let ca_z = res
                .atoms
                .iter()
                .find(|a| a.atom_name == "CA")
                .map_or(0.0, |a| a.pos.z);
            let res_slot = res_accums.len();
            res_accums.push(ResAccum {
                res_name: res.res_name.as_str(),
                ca_z,
                lipid_sasa: 0.0,
            });
            for atom in &res.atoms {
                if atom.atom_name.starts_with('H') {
                    continue;
                }
                let r_ext = bondi_vdw_radius(&atom.element, &atom.atom_name) + probe;
                atoms.push(MemAtom {
                    x: atom.pos.x,
                    y: atom.pos.y,
                    z: atom.pos.z,
                    r_ext,
                    chain_idx: ci,
                    res_slot,
                });
            }
        }
    }

    let mut isolated_total_sasa = 0.0;
    let mut buried_interface_sasa = 0.0;
    let mut lipid_exposed_sasa = 0.0;
    let mut lumen_exposed_sasa = 0.0;
    let mut aqueous_cap_sasa = 0.0;

    let mut intra_neighbors: Vec<usize> = Vec::with_capacity(48);
    let mut inter_neighbors: Vec<usize> = Vec::with_capacity(48);
    let has_enclosed_pore = m_chains >= 4;

    for (i, ai) in atoms.iter().enumerate() {
        intra_neighbors.clear();
        inter_neighbors.clear();
        for (j, aj) in atoms.iter().enumerate() {
            if i == j {
                continue;
            }
            let sum_r = ai.r_ext + aj.r_ext;
            let dx = ai.x - aj.x;
            let dy = ai.y - aj.y;
            let dz = ai.z - aj.z;
            if dx * dx + dy * dy + dz * dz < sum_r * sum_r {
                if ai.chain_idx == aj.chain_idx {
                    intra_neighbors.push(j);
                } else {
                    inter_neighbors.push(j);
                }
            }
        }

        let point_area = four_pi * ai.r_ext * ai.r_ext * inv_pts;
        let (cx, cy) = chain_centers_xy[ai.chain_idx];
        let (ux, uy) = chain_u_out[ai.chain_idx];
        let r_chain = chain_radii_xy[ai.chain_idx];

        let mut iso_exposed = 0usize;
        let mut bnd_exposed = 0usize;

        for u in &unit_sphere {
            let px = ai.x + ai.r_ext * u[0];
            let py = ai.y + ai.r_ext * u[1];
            let pz = ai.z + ai.r_ext * u[2];

            let mut occluded_intra = false;
            for &j in &intra_neighbors {
                let aj = &atoms[j];
                let dx = px - aj.x;
                let dy = py - aj.y;
                let dz = pz - aj.z;
                if dx * dx + dy * dy + dz * dz < aj.r_ext * aj.r_ext {
                    occluded_intra = true;
                    break;
                }
            }
            if occluded_intra {
                continue;
            }
            iso_exposed += 1;

            let mut occluded_inter = false;
            for &j in &inter_neighbors {
                let aj = &atoms[j];
                let dx = px - aj.x;
                let dy = py - aj.y;
                let dz = pz - aj.z;
                if dx * dx + dy * dy + dz * dz < aj.r_ext * aj.r_ext {
                    occluded_inter = true;
                    break;
                }
            }
            if occluded_inter {
                continue;
            }
            bnd_exposed += 1;

            let f_memb = (core_fraction(pz, params) + interface_weight(pz, params)).min(1.0);
            if f_memb < 0.05 {
                aqueous_cap_sasa += point_area;
            } else {
                let r_pt = px.hypot(py);
                let dot_out = (px - cx) * ux + (py - cy) * uy;
                let is_lumen = has_enclosed_pore
                    && r_chain > params.lumen_aqueous_radius_a + 1.0
                    && dot_out < -0.25
                    && r_pt < r_chain - 0.5;
                if is_lumen {
                    lumen_exposed_sasa += point_area;
                } else {
                    lipid_exposed_sasa += point_area;
                    res_accums[ai.res_slot].lipid_sasa += point_area;
                }
            }
        }

        isolated_total_sasa += (iso_exposed as f64) * point_area;
        buried_interface_sasa += (iso_exposed.saturating_sub(bnd_exposed) as f64) * point_area;
    }

    let mut dg_solvation = 0.0;
    for res in &res_accums {
        if res.lipid_sasa <= 1e-9 {
            continue;
        }
        let ref_sasa = reference_exposed_sasa(res.res_name).max(1.0);
        let f_exp = (res.lipid_sasa / ref_sasa).clamp(0.0, 1.5);
        let f_core = core_fraction(res.ca_z, params);
        let f_if = interface_weight(res.ca_z, params) * (1.0 - f_core).max(0.0);
        let dg_res = f_core * transfer_dg_core(res.res_name)
            + f_if * transfer_dg_interface(res.res_name);
        dg_solvation += params.solvation_weight * f_exp * dg_res;
    }

    let sasa = MembraneSasaReport {
        isolated_total_sasa,
        buried_interface_sasa,
        lipid_exposed_sasa,
        lumen_exposed_sasa,
        aqueous_cap_sasa,
    };
    (sasa, dg_solvation)
}

/// Measures the central transmembrane pore profile in uniform axial z-slices.
///
/// For each slice $[z_k, z_k + \Delta z]$ spanning `params.pore_z_range_a`, computes
/// $D_k = 2 \min r_{xy}$ across all heavy core atoms inside that z-band. Returns
/// `(min_pore_diameter_a, mean_pore_diameter_a, slice_diameters)`.
pub fn measure_axial_pore_profile(
    structure: &ScoredStructure,
    params: &MembraneParams,
) -> (f64, f64, Vec<f64>) {
    let (z_min, z_max) = params.pore_z_range_a;
    let dz = params.pore_slice_width_a.max(0.5);
    let n_slices = (((z_max - z_min) / dz).ceil().max(1.0)) as usize;
    let mut slice_min_r = vec![f64::INFINITY; n_slices];

    for chain in &structure.chains {
        for res in &chain.residues {
            if res.seq_id <= 0 || res.res_name == "ACE" || res.res_name == "NH2" {
                continue;
            }
            for atom in &res.atoms {
                if atom.atom_name.starts_with('H') {
                    continue;
                }
                let z = atom.pos.z;
                if z < z_min || z > z_max {
                    continue;
                }
                let idx = (((z - z_min) / dz).floor() as isize).clamp(0, (n_slices as isize) - 1)
                    as usize;
                let r_xy = atom.pos.x.hypot(atom.pos.y);
                if r_xy < slice_min_r[idx] {
                    slice_min_r[idx] = r_xy;
                }
            }
        }
    }

    let mut slice_diams = Vec::new();
    for r in slice_min_r {
        if r.is_finite() {
            slice_diams.push(2.0 * r);
        }
    }
    if slice_diams.is_empty() {
        return (0.0, 0.0, Vec::new());
    }
    let min_d = slice_diams.iter().copied().fold(f64::INFINITY, f64::min);
    let mean_d = slice_diams.iter().sum::<f64>() / (slice_diams.len() as f64);
    (min_d, mean_d, slice_diams)
}

/// Evaluates a packed monomeric transmembrane helix using [`evaluate_membrane_bundle`].
pub fn evaluate_membrane_monomer<F: ForceField + ?Sized>(
    structure: &ScoredStructure,
    ff: &F,
    energy_opts: &EnergyOptions,
    membrane_params: &MembraneParams,
) -> MembraneEnergyReport {
    evaluate_membrane_bundle(structure, ff, energy_opts, membrane_params)
}

/// Evaluates an assembled membrane helix or oligomeric pore bundle.
pub fn evaluate_membrane_bundle<F: ForceField + ?Sized>(
    structure: &ScoredStructure,
    ff: &F,
    energy_opts: &EnergyOptions,
    membrane_params: &MembraneParams,
) -> MembraneEnergyReport {
    let bude = evaluate_bundle(structure, ff, energy_opts);
    let (sasa, dg_membrane_solvation) =
        compute_membrane_sasa_and_solvation(structure, membrane_params);
    let (min_pore_diameter_a, mean_pore_diameter_a, slice_pore_diameters_a) =
        measure_axial_pore_profile(structure, membrane_params);

    let m = structure.chains.len().max(1) as f64;
    let dg_transfer_per_chain = dg_membrane_solvation / m;
    let dg_insertion_est = dg_transfer_per_chain;
    let e_total_membrane = bude.internal.total + dg_membrane_solvation;

    MembraneEnergyReport {
        bude,
        dg_membrane_solvation,
        dg_transfer_per_chain,
        dg_insertion_est,
        e_total_membrane,
        buried_interface_sasa_per_chain: sasa.buried_interface_sasa / m,
        lipid_exposed_sasa_per_chain: sasa.lipid_exposed_sasa / m,
        lumen_exposed_sasa_per_chain: sasa.lumen_exposed_sasa / m,
        sasa,
        min_pore_diameter_a,
        mean_pore_diameter_a,
        slice_pore_diameters_a,
    }
}
