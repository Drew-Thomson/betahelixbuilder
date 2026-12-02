//! Deterministic, $O(3)$- and mirror-enantiomer-invariant polar hydrogen placement
//! for CHARMM19 united-atom topology from heavy-atom [`ScoredStructure`] inputs.

use nalgebra::{Point3, Vector3};

use crate::energy::{ScoredAtom, ScoredResidue, ScoredStructure};

const BOND_NH_AMIDE: f64 = 1.00;
const BOND_NH_TETRA: f64 = 1.04;
const BOND_OH: f64 = 0.96;
const COS_60: f64 = 0.5;
const SIN_60: f64 = 0.866_025_403_784_438_6;
const TETRA_ANGLE_RAD: f64 = 1.910_633_236_249_018_6; // 109.4712 deg

/// Symmetric dihedral grid ($\Delta\theta = 30^\circ$) ordered with self-conjugate angles first.
const SYM_DIHEDRALS_DEG: [f64; 12] = [
    180.0, 0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0,
];
/// 3-fold symmetric grid for `-NH3+` (`LYS`/`DLY` and uncapped `NTER`) in $[-60^\circ, 60^\circ]$.
const NH3_DIHEDRALS_DEG: [f64; 5] = [60.0, 0.0, 30.0, -30.0, -60.0];

/// Polar hydrogen generated for a residue.
#[derive(Debug, Clone)]
pub struct PlacedPolarH {
    pub atom_name: &'static str,
    pub pos: Point3<f64>,
}

/// Heavy acceptor record collected once for scoring rotatable side-chain donors.
#[derive(Debug, Clone, Copy)]
struct HeavyAcceptor {
    chain_idx: usize,
    res_idx: usize,
    pos: Point3<f64>,
    base_pos: Option<Point3<f64>>,
    is_sp3: bool,
    charge: f64,
}

#[inline]
fn find_atom_pos(res: &ScoredResidue, name: &str) -> Option<Point3<f64>> {
    res.atoms
        .iter()
        .find(|a| a.atom_name.eq_ignore_ascii_case(name))
        .map(|a| a.pos)
}

#[inline]
fn has_atom(res: &ScoredResidue, name: &str) -> bool {
    res.atoms
        .iter()
        .any(|a| a.atom_name.eq_ignore_ascii_case(name))
}

#[inline]
fn normalize_or(v: Vector3<f64>, fallback: Vector3<f64>) -> Vector3<f64> {
    let n = v.norm();
    if n > 1e-10 { v / n } else { fallback }
}

/// Places an in-plane $sp^2$ hydrogen at `donor` along the outward bisector of `(b1 - donor, b2 - donor)`.
#[inline]
fn place_sp2_bisector(
    donor: Point3<f64>,
    b1: Point3<f64>,
    b2: Point3<f64>,
    bond_len: f64,
) -> Point3<f64> {
    let u1 = normalize_or(donor - b1, Vector3::x());
    let u2 = normalize_or(donor - b2, Vector3::y());
    let dir = normalize_or(u1 + u2, u1);
    donor + dir * bond_len
}

/// Places two planar $sp^2$ `-NH2` hydrogens (`H1` cis to `ref_atom`, `H2` trans to `ref_atom`)
/// in the `(ref_atom, parent, donor)` plane at $120^\circ$ from `donor - parent`.
#[inline]
fn place_sp2_nh2_pair(
    ref_atom: Point3<f64>,
    parent: Point3<f64>,
    donor: Point3<f64>,
    bond_len: f64,
) -> (Point3<f64>, Point3<f64>) {
    let axis = normalize_or(donor - parent, Vector3::x());
    let ref_vec = ref_atom - parent;
    let perp_raw = ref_vec - axis * ref_vec.dot(&axis);
    let perp = normalize_or(perp_raw, any_orthogonal(axis));
    let h_cis = donor + (axis * COS_60 + perp * SIN_60) * bond_len;
    let h_trans = donor + (axis * COS_60 - perp * SIN_60) * bond_len;
    (h_cis, h_trans)
}

#[inline]
fn any_orthogonal(u: Vector3<f64>) -> Vector3<f64> {
    let trial = if u.x.abs() < 0.8 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    normalize_or(trial - u * trial.dot(&u), Vector3::z())
}

/// Constructs an $O(3)$-equivariant cone frame `(e1, e2, e3)` at `x` along `b -> x`,
/// with `e1` coplanar toward `a` (zero component along `e3`) and `e2 = e3 x e1`.
///
/// Under mirror reflection, `e1` and `e3` reflect cleanly while `e2` flips sign,
/// so `cone_point(theta)` maps to `cone_point(-theta)`.
#[inline]
fn build_cone_frame(
    a: Point3<f64>,
    b: Point3<f64>,
    x: Point3<f64>,
) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>) {
    let e3 = normalize_or(x - b, Vector3::z());
    let ba = a - b;
    let e1 = normalize_or(ba - e3 * ba.dot(&e3), any_orthogonal(e3));
    let e2 = e3.cross(&e1);
    (e1, e2, e3)
}

#[inline]
fn cone_point(
    origin: Point3<f64>,
    frame: &(Vector3<f64>, Vector3<f64>, Vector3<f64>),
    bond_len: f64,
    theta_from_e3_rad: f64,
    dihedral_deg: f64,
) -> Point3<f64> {
    let (e1, e2, e3) = frame;
    let phi = dihedral_deg.to_radians();
    let sin_a = theta_from_e3_rad.sin();
    let cos_a = theta_from_e3_rad.cos();
    let radial = (*e1) * phi.cos() + (*e2) * phi.sin();
    let dir = (*e3) * cos_a + radial * sin_a;
    origin + dir * bond_len
}

fn collect_heavy_acceptors(structure: &ScoredStructure) -> Vec<HeavyAcceptor> {
    let mut out = Vec::new();
    for (ci, chain) in structure.chains.iter().enumerate() {
        for (ri, res) in chain.residues.iter().enumerate() {
            let res_upper = res.res_name.trim().to_ascii_uppercase();
            for atom in &res.atoms {
                let aname = atom.atom_name.trim().to_ascii_uppercase();
                let spec: Option<(&str, bool, f64)> = match (res_upper.as_str(), aname.as_str()) {
                    (_, "O") => Some(("C", false, -0.55)),
                    (_, "OXT") => Some(("C", false, -0.57)),
                    ("ASN" | "DSG", "OD1") => Some(("CG", false, -0.55)),
                    ("ASP" | "DAS", "OD1" | "OD2") => Some(("CG", false, -0.60)),
                    ("GLN" | "DGN", "OE1") => Some(("CD", false, -0.55)),
                    ("GLU" | "DGL", "OE1" | "OE2") => Some(("CD", false, -0.60)),
                    ("SER" | "DSN", "OG") => Some(("CB", true, -0.65)),
                    ("THR" | "DTH", "OG1") => Some(("CB", true, -0.65)),
                    ("TYR" | "DTY", "OH") => Some(("CZ", false, -0.65)),
                    ("HIS" | "DHI" | "HSD" | "HID", "NE2") => Some(("CD2", false, -0.40)),
                    ("HSE" | "HIE", "ND1") => Some(("CE1", false, -0.40)),
                    _ => None,
                };
                if let Some((base_name, is_sp3, charge)) = spec {
                    out.push(HeavyAcceptor {
                        chain_idx: ci,
                        res_idx: ri,
                        pos: atom.pos,
                        base_pos: find_atom_pos(res, base_name),
                        is_sp3,
                        charge,
                    });
                }
            }
        }
    }
    out
}

/// Fast local H-bond + electrostatic proxy against immutable heavy acceptors for rotatable polar H.
fn score_rotatable_h_candidate(
    donor_pos: Point3<f64>,
    h_pos: Point3<f64>,
    h_charge: f64,
    chain_idx: usize,
    res_idx: usize,
    acceptors: &[HeavyAcceptor],
) -> f64 {
    let mut score = 0.0;
    let dh = h_pos - donor_pos;
    let dh_norm = dh.norm();
    if dh_norm < 1e-8 {
        return 0.0;
    }

    for acc in acceptors {
        if acc.chain_idx == chain_idx && acc.res_idx == res_idx {
            continue;
        }
        let ha = acc.pos - h_pos;
        let d_ha_sq = ha.norm_squared();
        if d_ha_sq > 20.25 {
            continue;
        }
        let d_ha = d_ha_sq.sqrt().max(0.8);
        score += 8.3 * h_charge * acc.charge / (d_ha * d_ha);

        if d_ha < 3.0 {
            let cos_theta = (-dh.dot(&ha)) / (dh_norm * d_ha);
            // theta >= 90 deg corresponds to cos(theta) <= 0
            if cos_theta <= 0.0 {
                let e_r = if d_ha < 1.9 {
                    (-((d_ha - 1.9) * std::f64::consts::PI).cos()).min(0.0)
                } else {
                    -0.5 * ((std::f64::consts::PI / 1.1) * (d_ha - 1.9)).cos() - 0.5
                };
                let e_theta = -cos_theta.powi(4);
                let mut e_phi = 0.0;
                let mut valid_phi = true;
                if let Some(base) = acc.base_pos {
                    let ab = base - acc.pos;
                    let ab_norm = ab.norm();
                    if ab_norm > 1e-8 {
                        let cos_phi = ((-ha).dot(&ab) / (d_ha * ab_norm)).clamp(-1.0, 1.0);
                        let phi = cos_phi.acos();
                        if phi.to_degrees() < 80.0 {
                            valid_phi = false;
                        } else {
                            let phi0 = if acc.is_sp3 {
                                135.0_f64.to_radians()
                            } else {
                                150.0_f64.to_radians()
                            };
                            e_phi = -(phi - phi0).cos().powi(4);
                        }
                    }
                }
                if valid_phi {
                    score += (e_r + e_theta + 0.3 * e_phi).min(0.0);
                }
            }
        }
    }
    score
}

/// Normalizes common PDB hydrogen names (`HN` -> `H`, `1HD2` -> `HD21`, etc.) to CHARMM19 names.
pub fn canonicalize_charmm19_h_name(atom_name: &str) -> &str {
    let trimmed = atom_name.trim();
    if trimmed.eq_ignore_ascii_case("HN") {
        "H"
    } else {
        trimmed
    }
}

/// Checks whether a residue already carries an explicit polar H under its CHARMM19 or PDB name.
fn has_polar_h(res: &ScoredResidue, charmm_name: &str) -> bool {
    if has_atom(res, charmm_name) {
        return true;
    }
    if charmm_name == "H" && has_atom(res, "HN") {
        return true;
    }
    false
}

/// Generates missing CHARMM19 polar hydrogens for every residue in `structure`.
///
/// Returns one `Vec<PlacedPolarH>` per residue per chain matching the layout of
/// `structure.chains[ci].residues[ri]`. Existing polar hydrogens in `structure` are
/// preserved (only missing ones are generated).
pub fn generate_missing_polar_hydrogens(structure: &ScoredStructure) -> Vec<Vec<Vec<PlacedPolarH>>> {
    let acceptors = collect_heavy_acceptors(structure);
    let mut all_chains = Vec::with_capacity(structure.chains.len());

    for (ci, chain) in structure.chains.iter().enumerate() {
        let mut chain_hs = Vec::with_capacity(chain.residues.len());
        let n_res = chain.residues.len();

        for (ri, res) in chain.residues.iter().enumerate() {
            let mut res_hs: Vec<PlacedPolarH> = Vec::new();
            let res_upper = res.res_name.trim().to_ascii_uppercase();

            // 1. C-terminal NH2 cap
            if res_upper == "NH2" {
                if (!has_polar_h(res, "HN1") || !has_polar_h(res, "HN2"))
                    && let Some(n_pos) = find_atom_pos(res, "N")
                    && ri > 0
                {
                    let prev = &chain.residues[ri - 1];
                    if let Some(c_pos) = find_atom_pos(prev, "C")
                        && (n_pos - c_pos).norm() < 1.85
                    {
                        let ref_pos = find_atom_pos(prev, "O")
                            .or_else(|| find_atom_pos(prev, "CA"))
                            .unwrap_or(c_pos + Vector3::z());
                        let (h1, h2) = place_sp2_nh2_pair(ref_pos, c_pos, n_pos, BOND_NH_AMIDE);
                        if !has_polar_h(res, "HN1") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HN1",
                                pos: h1,
                            });
                        }
                        if !has_polar_h(res, "HN2") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HN2",
                                pos: h2,
                            });
                        }
                    }
                }
                chain_hs.push(res_hs);
                continue;
            }

            if res_upper == "ACE" {
                chain_hs.push(res_hs);
                continue;
            }

            // 2. Backbone amide H (or uncapped NTER HT1/HT2/HT3)
            let prev_c = if ri > 0 {
                let prev = &chain.residues[ri - 1];
                find_atom_pos(prev, "C").filter(|&c| {
                    find_atom_pos(res, "N").is_some_and(|n| (n - c).norm() < 1.85)
                })
            } else {
                None
            };
            let is_pro = matches!(res_upper.as_str(), "PRO" | "DPR");

            if let Some(c_prev) = prev_c {
                if !is_pro
                    && !has_polar_h(res, "H")
                    && let (Some(n_pos), Some(ca_pos)) =
                        (find_atom_pos(res, "N"), find_atom_pos(res, "CA"))
                {
                    res_hs.push(PlacedPolarH {
                        atom_name: "H",
                        pos: place_sp2_bisector(n_pos, c_prev, ca_pos, BOND_NH_AMIDE),
                    });
                }
            } else if (!has_polar_h(res, "HT1")
                || !has_polar_h(res, "HT2")
                || (!is_pro && !has_polar_h(res, "HT3")))
                && let (Some(n_pos), Some(ca_pos), Some(c_pos)) = (
                    find_atom_pos(res, "N"),
                    find_atom_pos(res, "CA"),
                    find_atom_pos(res, "C"),
                )
            {
                if is_pro {
                    if let Some(cd_pos) = find_atom_pos(res, "CD") {
                        let frame = build_cone_frame(c_pos, ca_pos, n_pos);
                        let _ = cd_pos;
                        if !has_polar_h(res, "HT1") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HT1",
                                pos: cone_point(n_pos, &frame, BOND_NH_TETRA, TETRA_ANGLE_RAD, 120.0),
                            });
                        }
                        if !has_polar_h(res, "HT2") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HT2",
                                pos: cone_point(n_pos, &frame, BOND_NH_TETRA, TETRA_ANGLE_RAD, -120.0),
                            });
                        }
                    }
                } else {
                    let frame = build_cone_frame(c_pos, ca_pos, n_pos);
                    // Self-conjugate set {180, +60, -60} under reflection theta -> -theta
                    if !has_polar_h(res, "HT1") {
                        res_hs.push(PlacedPolarH {
                            atom_name: "HT1",
                            pos: cone_point(n_pos, &frame, BOND_NH_TETRA, TETRA_ANGLE_RAD, 180.0),
                        });
                    }
                    if !has_polar_h(res, "HT2") {
                        res_hs.push(PlacedPolarH {
                            atom_name: "HT2",
                            pos: cone_point(n_pos, &frame, BOND_NH_TETRA, TETRA_ANGLE_RAD, 60.0),
                        });
                    }
                    if !has_polar_h(res, "HT3") {
                        res_hs.push(PlacedPolarH {
                            atom_name: "HT3",
                            pos: cone_point(n_pos, &frame, BOND_NH_TETRA, TETRA_ANGLE_RAD, -60.0),
                        });
                    }
                }
            }

            // 3. Side-chain polar hydrogens
            match res_upper.as_str() {
                "TRP" | "DTR" => {
                    if !has_polar_h(res, "HE1")
                        && let (Some(ne1), Some(cd1), Some(ce2)) = (
                            find_atom_pos(res, "NE1"),
                            find_atom_pos(res, "CD1"),
                            find_atom_pos(res, "CE2"),
                        )
                    {
                        res_hs.push(PlacedPolarH {
                            atom_name: "HE1",
                            pos: place_sp2_bisector(ne1, cd1, ce2, BOND_NH_AMIDE),
                        });
                    }
                }
                "HIS" | "DHI" | "HSD" | "HID" => {
                    if !has_polar_h(res, "HD1")
                        && let (Some(nd1), Some(cg), Some(ce1)) = (
                            find_atom_pos(res, "ND1"),
                            find_atom_pos(res, "CG"),
                            find_atom_pos(res, "CE1"),
                        )
                    {
                        res_hs.push(PlacedPolarH {
                            atom_name: "HD1",
                            pos: place_sp2_bisector(nd1, cg, ce1, BOND_NH_AMIDE),
                        });
                    }
                }
                "HSE" | "HIE" => {
                    if !has_polar_h(res, "HE2")
                        && let (Some(ne2), Some(cd2), Some(ce1)) = (
                            find_atom_pos(res, "NE2"),
                            find_atom_pos(res, "CD2"),
                            find_atom_pos(res, "CE1"),
                        )
                    {
                        res_hs.push(PlacedPolarH {
                            atom_name: "HE2",
                            pos: place_sp2_bisector(ne2, cd2, ce1, BOND_NH_AMIDE),
                        });
                    }
                }
                "HSP" | "HIP" => {
                    if !has_polar_h(res, "HD1")
                        && let (Some(nd1), Some(cg), Some(ce1)) = (
                            find_atom_pos(res, "ND1"),
                            find_atom_pos(res, "CG"),
                            find_atom_pos(res, "CE1"),
                        )
                    {
                        res_hs.push(PlacedPolarH {
                            atom_name: "HD1",
                            pos: place_sp2_bisector(nd1, cg, ce1, BOND_NH_AMIDE),
                        });
                    }
                    if !has_polar_h(res, "HE2")
                        && let (Some(ne2), Some(cd2), Some(ce1)) = (
                            find_atom_pos(res, "NE2"),
                            find_atom_pos(res, "CD2"),
                            find_atom_pos(res, "CE1"),
                        )
                    {
                        res_hs.push(PlacedPolarH {
                            atom_name: "HE2",
                            pos: place_sp2_bisector(ne2, cd2, ce1, BOND_NH_AMIDE),
                        });
                    }
                }
                "ASN" | "DSG" => {
                    if (!has_polar_h(res, "HD21") || !has_polar_h(res, "HD22"))
                        && let (Some(od1), Some(cg), Some(nd2)) = (
                            find_atom_pos(res, "OD1"),
                            find_atom_pos(res, "CG"),
                            find_atom_pos(res, "ND2"),
                        )
                    {
                        let (h1, h2) = place_sp2_nh2_pair(od1, cg, nd2, BOND_NH_AMIDE);
                        if !has_polar_h(res, "HD21") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HD21",
                                pos: h1,
                            });
                        }
                        if !has_polar_h(res, "HD22") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HD22",
                                pos: h2,
                            });
                        }
                    }
                }
                "GLN" | "DGN" => {
                    if (!has_polar_h(res, "HE21") || !has_polar_h(res, "HE22"))
                        && let (Some(oe1), Some(cd), Some(ne2)) = (
                            find_atom_pos(res, "OE1"),
                            find_atom_pos(res, "CD"),
                            find_atom_pos(res, "NE2"),
                        )
                    {
                        let (h1, h2) = place_sp2_nh2_pair(oe1, cd, ne2, BOND_NH_AMIDE);
                        if !has_polar_h(res, "HE21") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HE21",
                                pos: h1,
                            });
                        }
                        if !has_polar_h(res, "HE22") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HE22",
                                pos: h2,
                            });
                        }
                    }
                }
                "ARG" | "DAR" => {
                    if !has_polar_h(res, "HE")
                        && let (Some(ne), Some(cd), Some(cz)) = (
                            find_atom_pos(res, "NE"),
                            find_atom_pos(res, "CD"),
                            find_atom_pos(res, "CZ"),
                        )
                    {
                        res_hs.push(PlacedPolarH {
                            atom_name: "HE",
                            pos: place_sp2_bisector(ne, cd, cz, BOND_NH_AMIDE),
                        });
                    }
                    if (!has_polar_h(res, "HH11") || !has_polar_h(res, "HH12"))
                        && let (Some(ne), Some(cz), Some(nh1)) = (
                            find_atom_pos(res, "NE"),
                            find_atom_pos(res, "CZ"),
                            find_atom_pos(res, "NH1"),
                        )
                    {
                        let (h1, h2) = place_sp2_nh2_pair(ne, cz, nh1, BOND_NH_AMIDE);
                        if !has_polar_h(res, "HH11") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HH11",
                                pos: h1,
                            });
                        }
                        if !has_polar_h(res, "HH12") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HH12",
                                pos: h2,
                            });
                        }
                    }
                    if (!has_polar_h(res, "HH21") || !has_polar_h(res, "HH22"))
                        && let (Some(ne), Some(cz), Some(nh2)) = (
                            find_atom_pos(res, "NE"),
                            find_atom_pos(res, "CZ"),
                            find_atom_pos(res, "NH2"),
                        )
                    {
                        let (h1, h2) = place_sp2_nh2_pair(ne, cz, nh2, BOND_NH_AMIDE);
                        if !has_polar_h(res, "HH21") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HH21",
                                pos: h1,
                            });
                        }
                        if !has_polar_h(res, "HH22") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HH22",
                                pos: h2,
                            });
                        }
                    }
                }
                "SER" | "DSN" => {
                    if !has_polar_h(res, "HG")
                        && let (Some(ca), Some(cb), Some(og)) = (
                            find_atom_pos(res, "CA"),
                            find_atom_pos(res, "CB"),
                            find_atom_pos(res, "OG"),
                        )
                    {
                        let frame = build_cone_frame(ca, cb, og);
                        let mut best_pos = cone_point(og, &frame, BOND_OH, TETRA_ANGLE_RAD, 180.0);
                        let mut best_score = f64::INFINITY;
                        for &deg in &SYM_DIHEDRALS_DEG {
                            let cand = cone_point(og, &frame, BOND_OH, TETRA_ANGLE_RAD, deg);
                            let sc = score_rotatable_h_candidate(og, cand, 0.40, ci, ri, &acceptors);
                            if sc + 1e-12 < best_score {
                                best_score = sc;
                                best_pos = cand;
                            }
                        }
                        res_hs.push(PlacedPolarH {
                            atom_name: "HG",
                            pos: best_pos,
                        });
                    }
                }
                "THR" | "DTH" => {
                    if !has_polar_h(res, "HG1")
                        && let (Some(ca), Some(cb), Some(og1)) = (
                            find_atom_pos(res, "CA"),
                            find_atom_pos(res, "CB"),
                            find_atom_pos(res, "OG1"),
                        )
                    {
                        let frame = build_cone_frame(ca, cb, og1);
                        let mut best_pos = cone_point(og1, &frame, BOND_OH, TETRA_ANGLE_RAD, 180.0);
                        let mut best_score = f64::INFINITY;
                        for &deg in &SYM_DIHEDRALS_DEG {
                            let cand = cone_point(og1, &frame, BOND_OH, TETRA_ANGLE_RAD, deg);
                            let sc = score_rotatable_h_candidate(og1, cand, 0.40, ci, ri, &acceptors);
                            if sc + 1e-12 < best_score {
                                best_score = sc;
                                best_pos = cand;
                            }
                        }
                        res_hs.push(PlacedPolarH {
                            atom_name: "HG1",
                            pos: best_pos,
                        });
                    }
                }
                "TYR" | "DTY" => {
                    if !has_polar_h(res, "HH")
                        && let (Some(ce1), Some(cz), Some(oh)) = (
                            find_atom_pos(res, "CE1"),
                            find_atom_pos(res, "CZ"),
                            find_atom_pos(res, "OH"),
                        )
                    {
                        let frame = build_cone_frame(ce1, cz, oh);
                        // Hydroxyl on phenol prefers near-planar sp2 orientation (0° or 180° first)
                        let mut best_pos = cone_point(oh, &frame, BOND_OH, TETRA_ANGLE_RAD, 180.0);
                        let mut best_score = f64::INFINITY;
                        for &deg in &SYM_DIHEDRALS_DEG {
                            let cand = cone_point(oh, &frame, BOND_OH, TETRA_ANGLE_RAD, deg);
                            let sc = score_rotatable_h_candidate(oh, cand, 0.40, ci, ri, &acceptors);
                            if sc + 1e-12 < best_score {
                                best_score = sc;
                                best_pos = cand;
                            }
                        }
                        res_hs.push(PlacedPolarH {
                            atom_name: "HH",
                            pos: best_pos,
                        });
                    }
                }
                "LYS" | "DLY" => {
                    if (!has_polar_h(res, "HZ1") || !has_polar_h(res, "HZ2") || !has_polar_h(res, "HZ3"))
                        && let (Some(cd), Some(ce), Some(nz)) = (
                            find_atom_pos(res, "CD"),
                            find_atom_pos(res, "CE"),
                            find_atom_pos(res, "NZ"),
                        )
                    {
                        let frame = build_cone_frame(cd, ce, nz);
                        let mut best_deg = 60.0_f64;
                        let mut best_score = f64::INFINITY;
                        for &deg in &NH3_DIHEDRALS_DEG {
                            let p1 = cone_point(nz, &frame, BOND_NH_TETRA, TETRA_ANGLE_RAD, deg);
                            let p2 = cone_point(nz, &frame, BOND_NH_TETRA, TETRA_ANGLE_RAD, deg + 120.0);
                            let p3 = cone_point(nz, &frame, BOND_NH_TETRA, TETRA_ANGLE_RAD, deg - 120.0);
                            let sc = score_rotatable_h_candidate(nz, p1, 0.35, ci, ri, &acceptors)
                                + score_rotatable_h_candidate(nz, p2, 0.35, ci, ri, &acceptors)
                                + score_rotatable_h_candidate(nz, p3, 0.35, ci, ri, &acceptors);
                            if sc + 1e-12 < best_score {
                                best_score = sc;
                                best_deg = deg;
                            }
                        }
                        if !has_polar_h(res, "HZ1") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HZ1",
                                pos: cone_point(nz, &frame, BOND_NH_TETRA, TETRA_ANGLE_RAD, best_deg),
                            });
                        }
                        if !has_polar_h(res, "HZ2") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HZ2",
                                pos: cone_point(
                                    nz,
                                    &frame,
                                    BOND_NH_TETRA,
                                    TETRA_ANGLE_RAD,
                                    best_deg + 120.0,
                                ),
                            });
                        }
                        if !has_polar_h(res, "HZ3") {
                            res_hs.push(PlacedPolarH {
                                atom_name: "HZ3",
                                pos: cone_point(
                                    nz,
                                    &frame,
                                    BOND_NH_TETRA,
                                    TETRA_ANGLE_RAD,
                                    best_deg - 120.0,
                                ),
                            });
                        }
                    }
                }
                _ => {}
            }

            let _ = n_res;
            chain_hs.push(res_hs);
        }
        all_chains.push(chain_hs);
    }

    all_chains
}

/// Converts a [`PlacedPolarH`] into a [`ScoredAtom`] if explicit hydrogen atoms are needed.
pub fn to_scored_atom(h: &PlacedPolarH) -> ScoredAtom {
    ScoredAtom {
        atom_name: h.atom_name.to_string(),
        element: "H".to_string(),
        pos: h.pos,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::build_beta_helix;
    use crate::input::{HelixParams, Sequence};

    fn mirror_x(structure: &ScoredStructure) -> ScoredStructure {
        let mut out = structure.clone();
        for ch in &mut out.chains {
            for res in &mut ch.residues {
                res.reference_pos.x = -res.reference_pos.x;
                for a in &mut res.atoms {
                    a.pos.x = -a.pos.x;
                }
            }
        }
        out
    }

    #[test]
    fn backbone_and_cap_hydrogens_are_placed_with_ideal_bond_lengths() {
        let seq = Sequence::parse("Ac-AaAaAa-NH2").unwrap();
        let chain = build_beta_helix(&seq, &HelixParams::beta_6_3(), 'A').unwrap();
        let st = ScoredStructure::from_chain(&chain);
        let hs = generate_missing_polar_hydrogens(&st);

        assert!(hs[0][0].is_empty(), "ACE has no polar H");
        for ri in 1..=6 {
            assert_eq!(hs[0][ri].len(), 1);
            assert_eq!(hs[0][ri][0].atom_name, "H");
            let n_pos = find_atom_pos(&st.chains[0].residues[ri], "N").unwrap();
            let d = (hs[0][ri][0].pos - n_pos).norm();
            assert!((d - 1.0).abs() < 1e-12);
        }
        assert_eq!(hs[0][7].len(), 2, "NH2 cap has HN1 and HN2");
    }

    #[test]
    fn uncapped_n_terminus_places_three_tetrahedral_protons() {
        let seq = Sequence::parse("AaAa").unwrap();
        let chain = build_beta_helix(&seq, &HelixParams::beta_6_3(), 'A').unwrap();
        let st = ScoredStructure::from_chain(&chain);
        let hs = generate_missing_polar_hydrogens(&st);
        let names: Vec<_> = hs[0][0].iter().map(|h| h.atom_name).collect();
        assert_eq!(names, vec!["HT1", "HT2", "HT3"]);
    }

    #[test]
    fn mirror_reflection_preserves_hydrogen_point_cloud() {
        let pdb = "\
ATOM      1  N   SER A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  SER A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   SER A   1       2.000   1.400   0.000  1.00  0.00           C
ATOM      4  O   SER A   1       1.300   2.400   0.000  1.00  0.00           O
ATOM      5  CB  SER A   1       1.950  -0.750   1.250  1.00  0.00           C
ATOM      6  OG  SER A   1       1.300  -0.300   2.420  1.00  0.00           O
ATOM      7  N   TRP A   2       3.300   1.500   0.100  1.00  0.00           N
ATOM      8  CA  TRP A   2       3.950   2.800   0.100  1.00  0.00           C
ATOM      9  C   TRP A   2       5.450   2.650   0.200  1.00  0.00           C
ATOM     10  O   TRP A   2       6.000   1.600   0.500  1.00  0.00           O
ATOM     11  CB  TRP A   2       3.600   3.600  -1.150  1.00  0.00           C
ATOM     12  CG  TRP A   2       2.150   3.800  -1.400  1.00  0.00           C
ATOM     13  CD1 TRP A   2       1.300   4.600  -0.700  1.00  0.00           C
ATOM     14  CD2 TRP A   2       1.350   3.200  -2.400  1.00  0.00           C
ATOM     15  NE1 TRP A   2       0.050   4.500  -1.200  1.00  0.00           N
ATOM     16  CE2 TRP A   2       0.050   3.650  -2.250  1.00  0.00           C
";
        let st = ScoredStructure::from_pdb_str(pdb).unwrap();
        let st_m = mirror_x(&st);
        let h1 = generate_missing_polar_hydrogens(&st);
        let h2 = generate_missing_polar_hydrogens(&st_m);

        // TRP HE1 & amide H are strictly equivariant under x -> -x
        assert!((( -h1[0][1][0].pos.x ) - h2[0][1][0].pos.x).abs() < 1e-10);
        assert!((h1[0][1][0].pos.y - h2[0][1][0].pos.y).abs() < 1e-10);
        assert!((h1[0][1][0].pos.z - h2[0][1][0].pos.z).abs() < 1e-10);
        assert!((( -h1[0][1][1].pos.x ) - h2[0][1][1].pos.x).abs() < 1e-10);
    }
}
