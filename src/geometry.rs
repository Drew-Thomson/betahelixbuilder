//! Crick-style beta-helix backbone geometry, atom placement, and structural metrics.

use std::fmt;

use nalgebra::{Matrix3, Point3, Vector2, Vector3};

use crate::input::{
    CCap, CanonicalResidue, Chirality, HelixParams, InputError, NCap, Sequence, TwistMode,
};

const BOND_CA_C: f64 = 1.528;
const BOND_C_N: f64 = 1.332;
const BOND_N_CA: f64 = 1.457;
const BOND_C_O: f64 = 1.233;
const BOND_CA_CB: f64 = 1.521;
const BOND_CH3_C: f64 = 1.508;
const BOND_C_OXT: f64 = 1.250;

const ANGLE_CA_C_N_DEG: f64 = 117.3;
const ANGLE_C_N_CA_DEG: f64 = 124.2;
const ANGLE_CA_C_O_DEG: f64 = 120.8;
const ANGLE_N_CA_CB_DEG: f64 = 110.3;
const ANGLE_N_CA_C_DEG: f64 = 111.2;
const ANGLE_O_C_N_DEG: f64 = 121.9;

const EPS: f64 = 1e-12;

/// N-terminal acetyl cap (`ACE`, residue 0).
#[derive(Debug, Clone, PartialEq)]
pub struct AcetylCap {
    pub seq_id: usize,
    pub ch3: Point3<f64>,
    pub c: Point3<f64>,
    pub o: Point3<f64>,
}

/// C-terminal primary amide cap (`NH2`, residue `N + 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct AmideCap {
    pub seq_id: usize,
    pub n: Point3<f64>,
}

/// Backbone and Cβ atomic coordinates for one residue.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidueAtoms {
    pub seq_id: usize,
    pub res_name: &'static str,
    pub chirality: Chirality,
    pub n: Point3<f64>,
    pub ca: Point3<f64>,
    pub c: Point3<f64>,
    pub o: Point3<f64>,
    pub cb: Option<Point3<f64>>,
    pub oxt: Option<Point3<f64>>,
}

/// Generated polypeptide chain with optional terminal caps.
#[derive(Debug, Clone, PartialEq)]
pub struct Chain {
    pub chain_id: char,
    pub n_cap: Option<AcetylCap>,
    pub residues: Vec<ResidueAtoms>,
    pub c_cap: Option<AmideCap>,
}

/// Errors produced during structure generation or RMSD evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildError {
    Input(InputError),
    DegenerateGeometry(&'static str),
    LengthMismatch { model: usize, reference: usize },
}

impl From<InputError> for BuildError {
    fn from(err: InputError) -> Self {
        Self::Input(err)
    }
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(err) => write!(f, "{err}"),
            Self::DegenerateGeometry(msg) => write!(f, "degenerate geometry: {msg}"),
            Self::LengthMismatch { model, reference } => write!(
                f,
                "coordinate count mismatch: model has {model}, reference has {reference}"
            ),
        }
    }
}

impl std::error::Error for BuildError {}

/// Trans peptide unit in a 2D virtual-bond frame where:
/// - CA(i) is at (0, 0)
/// - CA(i+1) is at (chord_len, 0)
/// - C(i)=O(i) points toward +y
struct IdealPeptideUnit {
    c: Vector2<f64>,
    o: Vector2<f64>,
    n_next: Vector2<f64>,
}

fn trans_peptide_for_angle_offset(
    delta_rad: f64,
) -> (f64, Vector2<f64>, Vector2<f64>, Vector2<f64>) {
    let ang_cacn = ANGLE_CA_C_N_DEG.to_radians() + delta_rad;
    let ang_cnca = ANGLE_C_N_CA_DEG.to_radians() + delta_rad;
    let ang_caco = ANGLE_CA_C_O_DEG.to_radians();

    let p_c = Vector2::new(BOND_CA_C, 0.0);
    let th_cn = std::f64::consts::PI - ang_cacn;
    let p_n = p_c + Vector2::new(BOND_C_N * th_cn.cos(), BOND_C_N * th_cn.sin());
    let th_nca = th_cn - (std::f64::consts::PI - ang_cnca);
    let p_ca1 = p_n + Vector2::new(BOND_N_CA * th_nca.cos(), BOND_N_CA * th_nca.sin());

    let th_co = -(std::f64::consts::PI - ang_caco);
    let p_o = p_c + Vector2::new(BOND_C_O * th_co.cos(), BOND_C_O * th_co.sin());

    let chord = p_ca1.norm();
    let rot = -p_ca1.y.atan2(p_ca1.x);
    let (sin_r, cos_r) = rot.sin_cos();
    let rotate_and_flip_y = |v: Vector2<f64>| -> Vector2<f64> {
        let rx = v.x * cos_r - v.y * sin_r;
        let ry = v.x * sin_r + v.y * cos_r;
        // Negate y so C=O points toward +y.
        Vector2::new(rx, -ry)
    };

    (
        chord,
        rotate_and_flip_y(p_c),
        rotate_and_flip_y(p_o),
        rotate_and_flip_y(p_n),
    )
}

impl IdealPeptideUnit {
    /// Solves peptide-bond angle offset `delta` by bisection so all bond lengths remain exact
    /// while matching `target_chord` between consecutive Cα atoms.
    fn for_chord_length(target_chord: f64) -> Result<Self, BuildError> {
        let mut lo = -35.0_f64.to_radians();
        let mut hi = 35.0_f64.to_radians();
        let l_min = trans_peptide_for_angle_offset(lo).0;
        let l_max = trans_peptide_for_angle_offset(hi).0;
        if target_chord < l_min || target_chord > l_max {
            return Err(BuildError::DegenerateGeometry(
                "Cα-Cα distance outside physical trans peptide range",
            ));
        }
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            if trans_peptide_for_angle_offset(mid).0 < target_chord {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (_, c, o, n_next) = trans_peptide_for_angle_offset(0.5 * (lo + hi));
        Ok(Self { c, o, n_next })
    }
}

pub(crate) fn step_params(parity: Chirality, params: &HelixParams) -> (f64, f64) {
    match parity {
        Chirality::L | Chirality::Achiral => (params.rise_ld, params.tilt_ld_deg),
        Chirality::D => (params.rise_dl, params.tilt_dl_deg),
    }
}

fn radius_for_parity(parity: Chirality, params: &HelixParams) -> f64 {
    match parity {
        Chirality::L | Chirality::Achiral => params.radius_l,
        Chirality::D => params.radius_d,
    }
}

fn opposite_parity(parity: Chirality) -> Chirality {
    match parity {
        Chirality::L | Chirality::Achiral => Chirality::D,
        Chirality::D => Chirality::L,
    }
}

/// Local Darboux frame sample along a 3D helix centerline curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurveSample {
    /// Centerline position (Å).
    pub center: Point3<f64>,
    /// Unit tangent pointing in the N-to-C progression direction.
    pub tangent: Vector3<f64>,
    /// Reference unit radial vector in the normal plane (points inward toward bundle axis).
    pub radial_in: Vector3<f64>,
    /// Unit binormal completing the right-handed frame (`tangent × radial_in`).
    pub binormal: Vector3<f64>,
}

struct PeptidePlaneAtoms {
    c: Point3<f64>,
    o: Point3<f64>,
    n_next: Point3<f64>,
}

fn place_peptide_plane(
    ca_i: Point3<f64>,
    ca_next: Point3<f64>,
    center_mid: Point3<f64>,
    tilt_deg: f64,
) -> Result<PeptidePlaneAtoms, BuildError> {
    let chord = ca_next - ca_i;
    let chord_len = chord.norm();
    if chord_len < 0.5 {
        return Err(BuildError::DegenerateGeometry(
            "consecutive Cα atoms are too close",
        ));
    }
    let unit_plane = IdealPeptideUnit::for_chord_length(chord_len)?;
    let ex = chord / chord_len;

    let ca_mid = Point3::from(0.5 * (ca_i.coords + ca_next.coords));
    let radial_vec = ca_mid - center_mid;
    let r_perp = radial_vec - ex * radial_vec.dot(&ex);
    let r_norm = r_perp.norm();
    if r_norm < EPS {
        return Err(BuildError::DegenerateGeometry(
            "radial vector is collinear with Cα-Cα chord",
        ));
    }
    let e_rad = r_perp / r_norm;
    let e_perp = ex.cross(&e_rad);

    let tilt = tilt_deg.to_radians();
    let ey = e_rad * tilt.cos() + e_perp * tilt.sin();

    let map_point = |p: Vector2<f64>| -> Point3<f64> { ca_i + ex * p.x + ey * p.y };

    Ok(PeptidePlaneAtoms {
        c: map_point(unit_plane.c),
        o: map_point(unit_plane.o),
        n_next: map_point(unit_plane.n_next),
    })
}

fn place_cb(
    n: Point3<f64>,
    ca: Point3<f64>,
    c: Point3<f64>,
    chirality: Chirality,
) -> Result<Option<Point3<f64>>, BuildError> {
    let sign = match chirality {
        Chirality::L => 1.0,
        Chirality::D => -1.0,
        Chirality::Achiral => return Ok(None),
    };
    let u = (n - ca).normalize();
    let v = (c - ca).normalize();
    let b_sum = u + v;
    let b_norm = b_sum.norm();
    let w_cross = u.cross(&v);
    let w_norm = w_cross.norm();
    if b_norm < EPS || w_norm < EPS {
        return Err(BuildError::DegenerateGeometry(
            "collinear N-Cα-C bond vectors",
        ));
    }
    let b = b_sum / b_norm;
    let w = w_cross / w_norm;

    let cos_gamma = u.dot(&b).clamp(0.1, 0.999);
    let cos_alpha = (-ANGLE_N_CA_CB_DEG.to_radians().cos() / cos_gamma).clamp(-1.0, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
    let cb_dir = -b * cos_alpha + w * (sign * sin_alpha);

    Ok(Some(ca + cb_dir * BOND_CA_CB))
}

/// Generates a Crick-style beta-helix backbone along an arbitrary 3D centerline curve.
///
/// - `samples`: local Darboux frame `(center, tangent, radial_in, binormal)` at each residue.
/// - `twist_mode`: selects `CoupledDarboux` (constant `phi_c_alpha` relative to `radial_in`)
///   or `UncoupledLabFrame` (subtracts geometric Darboux twist `dtheta_maj_cos_alpha_steps`).
pub fn build_helix_along_curve(
    sequence: &Sequence,
    params: &HelixParams,
    samples: &[CurveSample],
    twist_mode: TwistMode,
    phi_c_alpha_rad: f64,
    dtheta_maj_cos_alpha_steps: &[f64],
    chain_id: char,
) -> Result<Chain, BuildError> {
    sequence.validate_phase1_backbone()?;
    params.validate(sequence.len())?;

    let n_res = sequence.len();
    if samples.len() != n_res {
        return Err(BuildError::LengthMismatch {
            model: samples.len(),
            reference: n_res,
        });
    }
    if dtheta_maj_cos_alpha_steps.len() != n_res - 1 {
        return Err(BuildError::LengthMismatch {
            model: dtheta_maj_cos_alpha_steps.len(),
            reference: n_res - 1,
        });
    }

    let hand_sign = params.handedness.sign();
    let mut cas = Vec::with_capacity(n_res);
    let mut psis = Vec::with_capacity(n_res);

    let mut psi = phi_c_alpha_rad;
    for (i, (res, sample)) in sequence.residues.iter().zip(samples.iter()).enumerate() {
        let r = radius_for_parity(res.backbone_parity, params);
        let offset = sample.radial_in * (r * psi.cos()) + sample.binormal * (r * psi.sin());
        cas.push(sample.center + offset);
        psis.push(psi);

        if i + 1 < n_res {
            let n_turn = params.step_residues_per_turn(i);
            let dar_lag = match twist_mode {
                TwistMode::CoupledDarboux => 0.0,
                TwistMode::UncoupledLabFrame => dtheta_maj_cos_alpha_steps[i],
            };
            psi += hand_sign * 2.0 * std::f64::consts::PI / n_turn - dar_lag;
        }
    }

    let mut ns = vec![Point3::origin(); n_res];
    let mut cs = vec![Point3::origin(); n_res];
    let mut os = vec![Point3::origin(); n_res];

    for i in 0..(n_res - 1) {
        let (_, tilt_deg) = step_params(sequence.residues[i].backbone_parity, params);
        let center_mid = Point3::from(0.5 * (samples[i].center.coords + samples[i + 1].center.coords));
        let plane = place_peptide_plane(cas[i], cas[i + 1], center_mid, tilt_deg)?;
        cs[i] = plane.c;
        os[i] = plane.o;
        ns[i + 1] = plane.n_next;
    }

    // Virtual extension for terminal N(0) and C(n-1), O(n-1).
    let prev_parity = opposite_parity(sequence.residues[0].backbone_parity);
    let (prev_rise, prev_tilt) = step_params(prev_parity, params);
    let prev_r = radius_for_parity(prev_parity, params);
    let prev_lag = match twist_mode {
        TwistMode::CoupledDarboux => 0.0,
        TwistMode::UncoupledLabFrame => dtheta_maj_cos_alpha_steps[0],
    };
    let prev_psi =
        psis[0] - (hand_sign * 2.0 * std::f64::consts::PI / params.step_residues_per_turn(0) - prev_lag);
    let center_prev = samples[0].center - samples[0].tangent * prev_rise;
    let ca_prev = center_prev
        + samples[0].radial_in * (prev_r * prev_psi.cos())
        + samples[0].binormal * (prev_r * prev_psi.sin());
    let center_mid_prev = Point3::from(0.5 * (center_prev.coords + samples[0].center.coords));
    let prev_plane = place_peptide_plane(ca_prev, cas[0], center_mid_prev, prev_tilt)?;
    ns[0] = prev_plane.n_next;
    let n_cap = match sequence.n_cap {
        NCap::None => None,
        NCap::Acetyl => {
            let ch3 = prev_plane.c + (ca_prev - prev_plane.c).normalize() * BOND_CH3_C;
            Some(AcetylCap {
                seq_id: 0,
                ch3,
                c: prev_plane.c,
                o: prev_plane.o,
            })
        }
    };

    let last_parity = sequence.residues[n_res - 1].backbone_parity;
    let next_parity = opposite_parity(last_parity);
    let (last_rise, last_tilt) = step_params(last_parity, params);
    let next_r = radius_for_parity(next_parity, params);
    let next_lag = match twist_mode {
        TwistMode::CoupledDarboux => 0.0,
        TwistMode::UncoupledLabFrame => dtheta_maj_cos_alpha_steps[n_res - 2],
    };
    let next_psi = psis[n_res - 1]
        + (hand_sign * 2.0 * std::f64::consts::PI / params.step_residues_per_turn(n_res - 2)
            - next_lag);
    let center_next = samples[n_res - 1].center + samples[n_res - 1].tangent * last_rise;
    let ca_next = center_next
        + samples[n_res - 1].radial_in * (next_r * next_psi.cos())
        + samples[n_res - 1].binormal * (next_r * next_psi.sin());
    let center_mid_next = Point3::from(0.5 * (samples[n_res - 1].center.coords + center_next.coords));
    let last_plane = place_peptide_plane(cas[n_res - 1], ca_next, center_mid_next, last_tilt)?;
    cs[n_res - 1] = last_plane.c;
    os[n_res - 1] = last_plane.o;

    let (c_cap, last_oxt) = match sequence.c_cap {
        CCap::Amide => (
            Some(AmideCap {
                seq_id: sequence.residues[n_res - 1].seq_id + 1,
                n: last_plane.n_next,
            }),
            None,
        ),
        CCap::Hydroxyl => {
            let oxt = last_plane.c + (last_plane.n_next - last_plane.c).normalize() * BOND_C_OXT;
            (None, Some(oxt))
        }
    };

    let mut residues = Vec::with_capacity(n_res);
    for i in 0..n_res {
        let spec = &sequence.residues[i];
        let cb = if spec.residue == CanonicalResidue::Gly {
            None
        } else {
            place_cb(ns[i], cas[i], cs[i], spec.chirality)?
        };
        residues.push(ResidueAtoms {
            seq_id: spec.seq_id,
            res_name: spec.pdb_name(),
            chirality: spec.chirality,
            n: ns[i],
            ca: cas[i],
            c: cs[i],
            o: os[i],
            cb,
            oxt: if i + 1 == n_res { last_oxt } else { None },
        });
    }

    let chain = Chain {
        chain_id,
        n_cap,
        residues,
        c_cap,
    };
    if !params.n_term_dihedrals.is_empty() || !params.c_term_dihedrals.is_empty() {
        apply_terminal_dihedrals(&chain, &params.n_term_dihedrals, &params.c_term_dihedrals)
    } else {
        Ok(chain)
    }
}

/// Generates a Crick-style parametric beta-helix backbone for `sequence` and `params`.
///
/// Residues are built along the +Z axis with Cα coordinates placed on alternating cylindrical
/// radii `(radius_l, radius_d)` and variable per-step twist `±2π / residues_per_turn[i]`.
pub fn build_beta_helix(
    sequence: &Sequence,
    params: &HelixParams,
    chain_id: char,
) -> Result<Chain, BuildError> {
    sequence.validate_phase1_backbone()?;
    params.validate(sequence.len())?;

    let n_res = sequence.len();
    let mut z = 0.0;
    let mut samples = Vec::with_capacity(n_res);
    for (i, res) in sequence.residues.iter().enumerate() {
        samples.push(CurveSample {
            center: Point3::new(0.0, 0.0, z),
            tangent: Vector3::z(),
            radial_in: Vector3::x(),
            binormal: Vector3::y(),
        });
        if i + 1 < n_res {
            let (rise, _) = step_params(res.backbone_parity, params);
            z += rise;
        }
    }
    let zeros = vec![0.0; n_res - 1];
    build_helix_along_curve(
        sequence,
        params,
        &samples,
        TwistMode::CoupledDarboux,
        params.phase_offset_rad,
        &zeros,
        chain_id,
    )
}

/// Computes Euclidean distance between two 3D points (Å).
pub fn bond_length(a: Point3<f64>, b: Point3<f64>) -> f64 {
    (b - a).norm()
}

/// Computes bond angle `a-b-c` in degrees.
pub fn bond_angle_deg(a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> f64 {
    let u = (a - b).normalize();
    let v = (c - b).normalize();
    u.dot(&v).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Computes signed dihedral angle `p0-p1-p2-p3` in degrees (`[-180, 180]`).
pub fn dihedral_deg(
    p0: Point3<f64>,
    p1: Point3<f64>,
    p2: Point3<f64>,
    p3: Point3<f64>,
) -> f64 {
    let b0 = p0 - p1;
    let b1 = (p2 - p1).normalize();
    let b2 = p3 - p2;
    let v = b0 - b1 * b0.dot(&b1);
    let w = b2 - b1 * b2.dot(&b1);
    let x = v.dot(&w);
    let y = b1.cross(&v).dot(&w);
    y.atan2(x).to_degrees()
}

fn nerf_place(
    p0: Point3<f64>,
    p1: Point3<f64>,
    p2: Point3<f64>,
    bond_len: f64,
    angle_deg: f64,
    dihedral_deg: f64,
) -> Result<Point3<f64>, BuildError> {
    let axis = p2 - p1;
    let axis_norm = axis.norm();
    if axis_norm < EPS {
        return Err(BuildError::DegenerateGeometry("zero-length NeRF bond axis"));
    }
    let b1 = axis / axis_norm;
    let b0 = p0 - p1;
    let v_raw = b0 - b1 * b0.dot(&b1);
    let v_norm = v_raw.norm();
    if v_norm < EPS {
        return Err(BuildError::DegenerateGeometry("collinear NeRF frame"));
    }
    let v = v_raw / v_norm;
    let u = b1.cross(&v);
    let alpha = (180.0 - angle_deg).to_radians();
    let tau = dihedral_deg.to_radians();
    let dir = b1 * alpha.cos() + (v * tau.cos() + u * tau.sin()) * alpha.sin();
    Ok(p2 + dir * bond_len)
}

/// Applies non-helical `(phi, psi)` dihedrals (deg) to the first `n_dihedrals.len()` and last
/// `c_dihedrals.len()` residues of `chain`, holding all interior core residues strictly rigid.
pub fn apply_terminal_dihedrals(
    chain: &Chain,
    n_dihedrals: &[(f64, f64)],
    c_dihedrals: &[(f64, f64)],
) -> Result<Chain, BuildError> {
    let n = chain.residues.len();
    if n < 3 || n_dihedrals.len() + c_dihedrals.len() >= n {
        return Err(BuildError::DegenerateGeometry(
            "terminal dihedral relaxation must leave at least 1 rigid core residue",
        ));
    }
    let mut out = chain.clone();

    let k_n = n_dihedrals.len();
    for i in (0..k_n).rev() {
        let (phi_i, psi_i) = n_dihedrals[i];
        let n_next = out.residues[i + 1].n;
        let c_i = out.residues[i].c;
        let ca_i = out.residues[i].ca;

        let n_i = nerf_place(n_next, c_i, ca_i, BOND_N_CA, ANGLE_N_CA_C_DEG, psi_i)?;
        let c_prev = nerf_place(c_i, ca_i, n_i, BOND_C_N, ANGLE_C_N_CA_DEG, phi_i)?;
        out.residues[i].n = n_i;
        out.residues[i].cb = if out.residues[i].res_name == "GLY" {
            None
        } else {
            place_cb(n_i, ca_i, c_i, out.residues[i].chirality)?
        };

        if i > 0 {
            let ca_prev = nerf_place(ca_i, n_i, c_prev, BOND_CA_C, ANGLE_CA_C_N_DEG, 180.0)?;
            let o_prev = nerf_place(ca_i, n_i, c_prev, BOND_C_O, ANGLE_O_C_N_DEG, 0.0)?;
            out.residues[i - 1].c = c_prev;
            out.residues[i - 1].ca = ca_prev;
            out.residues[i - 1].o = o_prev;
        } else if let Some(ace) = out.n_cap.as_mut() {
            ace.c = c_prev;
            ace.ch3 = nerf_place(ca_i, n_i, c_prev, BOND_CH3_C, ANGLE_CA_C_N_DEG, 180.0)?;
            ace.o = nerf_place(ca_i, n_i, c_prev, BOND_C_O, ANGLE_O_C_N_DEG, 0.0)?;
        }
    }

    let k_c = c_dihedrals.len();
    let start = n - k_c;
    for (idx, &(phi_i, psi_i)) in c_dihedrals.iter().enumerate() {
        let i = start + idx;
        if idx > 0 {
            let ca_i = nerf_place(
                out.residues[i - 1].ca,
                out.residues[i - 1].c,
                out.residues[i].n,
                BOND_N_CA,
                ANGLE_C_N_CA_DEG,
                180.0,
            )?;
            out.residues[i].ca = ca_i;
        }
        let prev_c = out.residues[i - 1].c;
        let n_i = out.residues[i].n;
        let ca_i = out.residues[i].ca;

        let c_i = nerf_place(prev_c, n_i, ca_i, BOND_CA_C, ANGLE_N_CA_C_DEG, phi_i)?;
        let n_next = nerf_place(n_i, ca_i, c_i, BOND_C_N, ANGLE_CA_C_N_DEG, psi_i)?;
        let o_i = nerf_place(n_i, ca_i, c_i, BOND_C_O, ANGLE_CA_C_O_DEG, psi_i + 180.0)?;

        out.residues[i].c = c_i;
        out.residues[i].o = o_i;
        out.residues[i].cb = if out.residues[i].res_name == "GLY" {
            None
        } else {
            place_cb(n_i, ca_i, c_i, out.residues[i].chirality)?
        };
        if i + 1 < n {
            out.residues[i + 1].n = n_next;
        } else {
            if let Some(nh2) = out.c_cap.as_mut() {
                nh2.n = n_next;
            }
            if out.residues[i].oxt.is_some() {
                out.residues[i].oxt = Some(c_i + (n_next - c_i).normalize() * BOND_C_OXT);
            }
        }
    }

    Ok(out)
}

/// Returns per-residue `(phi, psi, omega)` torsion angles in degrees.
pub fn backbone_dihedrals(chain: &Chain) -> Vec<(Option<f64>, Option<f64>, Option<f64>)> {
    let n = chain.residues.len();
    (0..n)
        .map(|i| {
            let cur = &chain.residues[i];
            let phi = if i > 0 {
                let prev = &chain.residues[i - 1];
                Some(dihedral_deg(prev.c, cur.n, cur.ca, cur.c))
            } else {
                None
            };
            let psi = if i + 1 < n {
                let next = &chain.residues[i + 1];
                Some(dihedral_deg(cur.n, cur.ca, cur.c, next.n))
            } else {
                None
            };
            let omega = if i > 0 {
                let prev = &chain.residues[i - 1];
                Some(dihedral_deg(prev.ca, prev.c, cur.n, cur.ca))
            } else {
                None
            };
            (phi, psi, omega)
        })
        .collect()
}

/// Computes the signed improper dihedral `(N, C, Cα, Cβ)` in degrees (~+122° L, ~-122° D).
pub fn improper_chirality_deg(res: &ResidueAtoms) -> Option<f64> {
    res.cb
        .map(|cb| dihedral_deg(res.n, res.c, res.ca, cb))
}

/// Computes optimal Kabsch root-mean-square deviation (Å) between equal-length point sets.
pub fn kabsch_rmsd(model: &[Point3<f64>], reference: &[Point3<f64>]) -> Result<f64, BuildError> {
    if model.len() != reference.len() {
        return Err(BuildError::LengthMismatch {
            model: model.len(),
            reference: reference.len(),
        });
    }
    if model.is_empty() {
        return Err(BuildError::DegenerateGeometry("empty point set for RMSD"));
    }

    let n = model.len() as f64;
    let mean_m = model
        .iter()
        .fold(Vector3::zeros(), |acc, p| acc + p.coords)
        / n;
    let mean_r = reference
        .iter()
        .fold(Vector3::zeros(), |acc, p| acc + p.coords)
        / n;

    let mut cov = Matrix3::<f64>::zeros();
    for (pm, pr) in model.iter().zip(reference.iter()) {
        let cm = pm.coords - mean_m;
        let cr = pr.coords - mean_r;
        cov += cm * cr.transpose();
    }

    let svd = cov.svd(true, true);
    let u = svd
        .u
        .ok_or(BuildError::DegenerateGeometry("SVD failed to compute U"))?;
    let v_t = svd
        .v_t
        .ok_or(BuildError::DegenerateGeometry("SVD failed to compute V^T"))?;

    let mut diag = Matrix3::identity();
    if (v_t.transpose() * u.transpose()).determinant() < 0.0 {
        diag[(2, 2)] = -1.0;
    }
    let rot = v_t.transpose() * diag * u.transpose();

    let sq_sum: f64 = model
        .iter()
        .zip(reference.iter())
        .map(|(pm, pr)| {
            let aligned = rot * (pm.coords - mean_m);
            (aligned - (pr.coords - mean_r)).norm_squared()
        })
        .sum();

    Ok((sq_sum / n).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_alternating_ld_geometry_and_chirality() {
        let seq = Sequence::parse("AaAaAaAaAaAaAaA").unwrap();
        let params = HelixParams::beta_6_3_gramicidin();
        let chain = build_beta_helix(&seq, &params, 'A').unwrap();
        assert_eq!(chain.residues.len(), 15);

        let dihedrals = backbone_dihedrals(&chain);
        for (i, res) in chain.residues.iter().enumerate() {
            let imp = improper_chirality_deg(res).expect("Ala must have CB");
            if i % 2 == 0 {
                assert_eq!(res.res_name, "ALA");
                assert!(imp > 115.0 && imp < 130.0, "expected L improper, got {imp}");
            } else {
                assert_eq!(res.res_name, "DAL");
                assert!(
                    imp < -115.0 && imp > -130.0,
                    "expected D improper, got {imp}"
                );
            }
            assert!((bond_length(res.n, res.ca) - BOND_N_CA).abs() < 1e-6);
            assert!((bond_length(res.ca, res.c) - BOND_CA_C).abs() < 1e-6);
            assert!((bond_length(res.c, res.o) - BOND_C_O).abs() < 1e-6);
            assert!((bond_length(res.ca, res.cb.unwrap()) - BOND_CA_CB).abs() < 1e-6);

            if let Some(om) = dihedrals[i].2 {
                assert!(om.abs() > 179.9, "expected trans omega, got {om}");
            }
        }
    }

    #[test]
    fn left_handed_helix_mirrors_twist_and_keeps_outward_cb() {
        let seq = Sequence::parse("AaAaAaAa").unwrap();
        let mut params = HelixParams::beta_6_3();
        params.handedness = crate::input::Handedness::Left;
        let chain = build_beta_helix(&seq, &params, 'A').unwrap();

        let p0 = chain.residues[0].ca;
        let p1 = chain.residues[1].ca;
        let th0 = p0.y.atan2(p0.x);
        let th1 = p1.y.atan2(p1.x);
        let mut dth = th1 - th0;
        if dth > std::f64::consts::PI {
            dth -= 2.0 * std::f64::consts::PI;
        }
        assert!(dth < 0.0, "left-handed helix must have negative Δθ");

        for res in &chain.residues {
            let ca_r = (res.ca.x.powi(2) + res.ca.y.powi(2)).sqrt();
            let cb = res.cb.unwrap();
            let cb_r = (cb.x.powi(2) + cb.y.powi(2)).sqrt();
            assert!(cb_r > ca_r, "Cβ must point radially outward");
        }
    }

    #[test]
    fn kabsch_rmsd_zero_under_rigid_transform() {
        let seq = Sequence::parse("AaAaAa").unwrap();
        let chain = build_beta_helix(&seq, &HelixParams::beta_6_3(), 'A').unwrap();
        let pts: Vec<_> = chain.residues.iter().map(|r| r.ca).collect();
        let rot = nalgebra::Rotation3::from_euler_angles(0.4, -0.7, 1.1);
        let shift = Vector3::new(12.0, -5.0, 3.3);
        let moved: Vec<_> = pts.iter().map(|&p| rot * p + shift).collect();
        let rmsd = kabsch_rmsd(&pts, &moved).unwrap();
        assert!(rmsd < 1e-10, "expected ~0 RMSD, got {rmsd}");
    }

    #[test]
    fn places_acetyl_amide_caps_and_uncapped_oxt_with_exact_geometry() {
        let capped_seq = Sequence::parse("Ac-AaAa-NH2").unwrap();
        let capped = build_beta_helix(&capped_seq, &HelixParams::beta_6_3(), 'A').unwrap();
        let ace = capped.n_cap.as_ref().expect("expected ACE cap");
        let nh2 = capped.c_cap.as_ref().expect("expected NH2 cap");
        assert_eq!(ace.seq_id, 0);
        assert_eq!(nh2.seq_id, 5);
        assert!(capped.residues.last().unwrap().oxt.is_none());

        assert!((bond_length(ace.ch3, ace.c) - BOND_CH3_C).abs() < 1e-6);
        assert!((bond_length(ace.c, capped.residues[0].n) - BOND_C_N).abs() < 1e-6);
        assert!((bond_length(ace.c, ace.o) - BOND_C_O).abs() < 1e-6);
        let om_n = dihedral_deg(ace.ch3, ace.c, capped.residues[0].n, capped.residues[0].ca);
        assert!(om_n.abs() > 179.9, "non-trans ACE omega: {om_n}");

        let last = capped.residues.last().unwrap();
        assert!((bond_length(last.c, nh2.n) - BOND_C_N).abs() < 1e-6);
        let om_c = dihedral_deg(last.ca, last.c, nh2.n, last.o);
        assert!(om_c.abs() > 179.9, "non-planar C-terminal amide: {om_c}");

        let uncapped_seq = Sequence::parse("AaAa").unwrap();
        let uncapped = build_beta_helix(&uncapped_seq, &HelixParams::beta_6_3(), 'A').unwrap();
        assert!(uncapped.n_cap.is_none());
        assert!(uncapped.c_cap.is_none());
        let last_u = uncapped.residues.last().unwrap();
        let oxt = last_u.oxt.expect("uncapped chain must have OXT");
        assert!((bond_length(last_u.c, oxt) - BOND_C_OXT).abs() < 1e-6);
        let planarity = dihedral_deg(last_u.ca, last_u.c, last_u.o, oxt);
        assert!(planarity.abs() > 179.9, "non-planar carboxylate: {planarity}");
    }

    #[test]
    fn apply_terminal_dihedrals_exact_angles_and_zero_core_rmsd() {
        let seq = Sequence::parse("Ac-AaAaAaAaAaAaAaAaAaAaAaAa-NH2").unwrap();
        let chain = build_beta_helix(&seq, &HelixParams::beta_6_3(), 'A').unwrap();
        let n_dihedrals = [(-63.0, 145.0), (85.0, -40.0)];
        let c_dihedrals = [(62.0, -140.0), (-90.0, 35.0)];
        let modified = apply_terminal_dihedrals(&chain, &n_dihedrals, &c_dihedrals).unwrap();

        let core_orig: Vec<_> = chain.residues[2..22].iter().map(|r| r.ca).collect();
        let core_mod: Vec<_> = modified.residues[2..22].iter().map(|r| r.ca).collect();
        let core_rmsd = kabsch_rmsd(&core_mod, &core_orig).unwrap();
        assert!(core_rmsd < 1e-10, "core moved: rmsd={core_rmsd}");
        for r in 2..22 {
            assert!((chain.residues[r].ca - modified.residues[r].ca).norm() < 1e-10);
        }

        let dh = backbone_dihedrals(&modified);
        let wrap = |a: f64, b: f64| -> f64 {
            let mut d = (a - b) % 360.0;
            if d > 180.0 {
                d -= 360.0;
            } else if d < -180.0 {
                d += 360.0;
            }
            d.abs()
        };
        assert!(wrap(dh[1].0.unwrap(), n_dihedrals[1].0) < 1e-4);
        assert!(wrap(dh[1].1.unwrap(), n_dihedrals[1].1) < 1e-4);
        assert!(wrap(dh[0].1.unwrap(), n_dihedrals[0].1) < 1e-4);
        let ace = modified.n_cap.as_ref().unwrap();
        let phi0 = dihedral_deg(
            ace.c,
            modified.residues[0].n,
            modified.residues[0].ca,
            modified.residues[0].c,
        );
        assert!(wrap(phi0, n_dihedrals[0].0) < 1e-4);

        let n_len = modified.residues.len();
        assert!(wrap(dh[n_len - 2].0.unwrap(), c_dihedrals[0].0) < 1e-4);
        assert!(wrap(dh[n_len - 2].1.unwrap(), c_dihedrals[0].1) < 1e-4);
        assert!(wrap(dh[n_len - 1].0.unwrap(), c_dihedrals[1].0) < 1e-4);
        let nh2 = modified.c_cap.as_ref().unwrap();
        let psi_last = dihedral_deg(
            modified.residues[n_len - 1].n,
            modified.residues[n_len - 1].ca,
            modified.residues[n_len - 1].c,
            nh2.n,
        );
        assert!(wrap(psi_last, c_dihedrals[1].1) < 1e-4);

        for (i, res) in modified.residues.iter().enumerate() {
            assert!((bond_length(res.n, res.ca) - BOND_N_CA).abs() < 1e-4);
            assert!((bond_length(res.ca, res.c) - BOND_CA_C).abs() < 1e-4);
            assert!((bond_length(res.c, res.o) - BOND_C_O).abs() < 1e-4);
            if let Some(om) = dh[i].2 {
                assert!(om.abs() > 179.9, "non-trans omega at {i}: {om}");
            }
        }
        assert!((bond_length(ace.ch3, ace.c) - BOND_CH3_C).abs() < 1e-4);
        assert!((bond_length(ace.c, modified.residues[0].n) - BOND_C_N).abs() < 1e-4);
        assert!((bond_length(modified.residues[n_len - 1].c, nh2.n) - BOND_C_N).abs() < 1e-4);
    }
}
