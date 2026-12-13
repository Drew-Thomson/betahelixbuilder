//! Monomeric end-capping exploration for right-handed $\beta^{6.3}$ helices.
//!
//! Evaluates `Gly`, `L-Pro`, `D-Pro`, dipeptide (`PG`/`GP`/`pG`/`Gp`/`GG`), and polar cappers
//! across both in-place terminal substitutions and `+1..+3` appended extensions using dual
//! `EvoEF2` (explicit polar H + directional H-bonds) and `BUDEFF` scoring, a local terminal
//! fraying stiffness proxy, and Tier-2 non-helical `(phi, psi)` DE relaxation.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use rayon::ThreadPoolBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::energy::{
    BudeForceField, EnergyOptions, EvoEf2Breakdown, ForceField, ScoredStructure,
    compute_terminal_sasa,
};
use crate::evoef2::EvoEf2ForceField;
use crate::geometry::{apply_terminal_dihedrals, backbone_dihedrals, build_beta_helix, dihedral_deg};
use crate::input::{CanonicalResidue, Chirality, HelixParams, InputError, Sequence};
use crate::oligomer::OligomerError;
use crate::optimization::{DeConfig, ParamDescriptor, differential_evolution};
use crate::pdb::scored_structure_to_pdb_string;
use crate::sidechain::{DasprConfig, pack_chain_to_structure, resolve_daspr_available};

/// Host monomer sequence included in the end-capping study.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndCapHost {
    pub name: String,
    pub sequence_with_caps: String,
}

/// Default 5-host benchmark panel: 4 diverse `C4` hits + neutral `poly_qa_24` control.
pub fn default_endcap_hosts() -> Vec<EndCapHost> {
    vec![
        EndCapHost {
            name: "top_003".to_string(),
            sequence_with_caps: "Ac-EwIsSqKiIwKnKaIlQqSwIwQq-NH2".to_string(),
        },
        EndCapHost {
            name: "top_005".to_string(),
            sequence_with_caps: "Ac-NyIfEnEfIiKaQeIlLeAkAiSsA-NH2".to_string(),
        },
        EndCapHost {
            name: "top_006".to_string(),
            sequence_with_caps: "Ac-NiIwKqEwIiAqSkIiWeQkWiIsQ-NH2".to_string(),
        },
        EndCapHost {
            name: "top_009".to_string(),
            sequence_with_caps: "Ac-QaFsEaQsWsKsSeAfSaSkSwSeS-NH2".to_string(),
        },
        EndCapHost {
            name: "poly_qa_24".to_string(),
            sequence_with_caps: "Ac-QaQaQaQaQaQaQaQaQaQaQaQa-NH2".to_string(),
        },
    ]
}

/// Configuration for the Tier-1 + Tier-2 monomeric end-capping screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EndCapConfig {
    pub hosts: Vec<EndCapHost>,
    pub target_params: HelixParams,
    pub run_relaxation: bool,
    pub relax_de_pop: usize,
    pub relax_de_gens: usize,
    pub seed: u64,
    pub threads: Option<usize>,
}

impl Default for EndCapConfig {
    fn default() -> Self {
        Self {
            hosts: default_endcap_hosts(),
            target_params: HelixParams::beta_6_3(),
            run_relaxation: true,
            relax_de_pop: 20,
            relax_de_gens: 20,
            seed: 42,
            threads: None,
        }
    }
}

/// Variant specification before packing and scoring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EndCapVariantSpec {
    pub host: String,
    pub label: String,
    pub category: String,
    pub end: String,
    pub cap_motif: String,
    pub sequence_with_caps: String,
    pub check_fray_n: bool,
    pub check_fray_c: bool,
}

/// Relaxation task specification for Tier 2 non-helical cap folding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EndCapRelaxSpec {
    pub host: String,
    pub label: String,
    pub end: String,
    pub n_relaxed: usize,
    pub cap_motif: String,
    pub sequence_with_caps: String,
}

/// Tier-1 parametric end-cap evaluation row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EndCapParametricRow {
    pub host: String,
    pub label: String,
    pub category: String,
    pub end: String,
    pub cap_motif: String,
    pub sequence_with_caps: String,
    pub length: usize,
    pub evo_total: f64,
    pub evo_ddg_vs_wt: f64,
    pub evo_per_res: f64,
    pub evo_vdw_att: f64,
    pub evo_vdw_rep: f64,
    pub evo_elec: f64,
    pub evo_desolv_polar: f64,
    pub evo_desolv_hydro: f64,
    pub evo_hb_bb_bb: f64,
    pub evo_hb_sc_bb: f64,
    pub evo_hb_sc_sc: f64,
    pub evo_reference: f64,
    pub evo_hand_gap: f64,
    pub bude_total: f64,
    pub bude_ddg_vs_wt: f64,
    pub bude_hand_gap: f64,
    pub n_bb_hbonds: usize,
    pub n_term_bb_hbonds: usize,
    pub term_hydro_sasa: f64,
    pub term_polar_sasa: f64,
    pub fray_barrier_n: Option<f64>,
    pub fray_barrier_c: Option<f64>,
}

/// Tier-2 non-helical terminal dihedral relaxation row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EndCapRelaxRow {
    pub host: String,
    pub label: String,
    pub end: String,
    pub n_relaxed: usize,
    pub cap_motif: String,
    pub sequence_with_caps: String,
    pub evo_helical: f64,
    pub evo_relaxed: f64,
    pub relax_gain: f64,
    pub delta_hb_bb_bb: f64,
    pub delta_hb_sc_bb: f64,
    pub delta_desolv_hydro: f64,
    pub delta_desolv_polar: f64,
    pub delta_term_hydro_sasa: f64,
    pub delta_n_bb_hbonds: i32,
    pub bude_helical: f64,
    pub bude_relaxed: f64,
    pub opt_dihedrals: String,
    #[serde(skip)]
    pub best_pdb: String,
}

/// Complete report returned by [`run_endcap_screen`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EndCapReport {
    pub parametric_rows: Vec<EndCapParametricRow>,
    pub relax_rows: Vec<EndCapRelaxRow>,
}

impl EndCapReport {
    /// Exports Tier-1 parametric scan rows as CSV.
    pub fn parametric_csv(&self) -> String {
        let mut out = String::from(
            "host,label,category,end,cap_motif,sequence_with_caps,length,evo_total,evo_ddg_vs_wt,evo_per_res,evo_vdw_att,evo_vdw_rep,evo_elec,evo_desolv_polar,evo_desolv_hydro,evo_hb_bb_bb,evo_hb_sc_bb,evo_hb_sc_sc,evo_reference,evo_hand_gap,bude_total,bude_ddg_vs_wt,bude_hand_gap,n_bb_hbonds,n_term_bb_hbonds,term_hydro_sasa,term_polar_sasa,fray_barrier_n,fray_barrier_c\n",
        );
        for r in &self.parametric_rows {
            let fn_s = r
                .fray_barrier_n
                .map_or_else(String::new, |v| format!("{v:.4}"));
            let fc_s = r
                .fray_barrier_c
                .map_or_else(String::new, |v| format!("{v:.4}"));
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{:.2},{:.2},{},{}\n",
                r.host,
                r.label,
                r.category,
                r.end,
                r.cap_motif,
                r.sequence_with_caps,
                r.length,
                r.evo_total,
                r.evo_ddg_vs_wt,
                r.evo_per_res,
                r.evo_vdw_att,
                r.evo_vdw_rep,
                r.evo_elec,
                r.evo_desolv_polar,
                r.evo_desolv_hydro,
                r.evo_hb_bb_bb,
                r.evo_hb_sc_bb,
                r.evo_hb_sc_sc,
                r.evo_reference,
                r.evo_hand_gap,
                r.bude_total,
                r.bude_ddg_vs_wt,
                r.bude_hand_gap,
                r.n_bb_hbonds,
                r.n_term_bb_hbonds,
                r.term_hydro_sasa,
                r.term_polar_sasa,
                fn_s,
                fc_s,
            ));
        }
        out
    }

    /// Exports Tier-2 non-helical terminal dihedral relaxation rows as CSV.
    pub fn relaxed_csv(&self) -> String {
        let mut out = String::from(
            "host,label,end,n_relaxed,cap_motif,sequence_with_caps,evo_helical,evo_relaxed,relax_gain,delta_hb_bb_bb,delta_hb_sc_bb,delta_desolv_hydro,delta_desolv_polar,delta_term_hydro_sasa,delta_n_bb_hbonds,bude_helical,bude_relaxed,opt_dihedrals\n",
        );
        for r in &self.relax_rows {
            out.push_str(&format!(
                "{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{},{:.4},{:.4},{}\n",
                r.host,
                r.label,
                r.end,
                r.n_relaxed,
                r.cap_motif,
                r.sequence_with_caps,
                r.evo_helical,
                r.evo_relaxed,
                r.relax_gain,
                r.delta_hb_bb_bb,
                r.delta_hb_sc_bb,
                r.delta_desolv_hydro,
                r.delta_desolv_polar,
                r.delta_term_hydro_sasa,
                r.delta_n_bb_hbonds,
                r.bude_helical,
                r.bude_relaxed,
                r.opt_dihedrals,
            ));
        }
        out
    }
}

fn strip_caps_core(seq_with_caps: &str) -> &str {
    let s = seq_with_caps.strip_prefix("Ac-").unwrap_or(seq_with_caps);
    s.strip_suffix("-NH2").unwrap_or(s)
}

fn wrap_capped(core: &str) -> Result<String, OligomerError> {
    let capped = format!("Ac-{core}-NH2");
    let seq = Sequence::parse(&capped)?;
    seq.validate_alternating()?;
    Ok(capped)
}

fn parity_char(pos_0idx: usize, upper: char, lower: char) -> char {
    if pos_0idx % 2 == 0 { upper } else { lower }
}

fn substitute_core(core: &str, subs: &[(usize, char)]) -> Result<String, OligomerError> {
    let mut chars: Vec<char> = core.chars().collect();
    for &(idx, ch) in subs {
        if idx >= chars.len() {
            return Err(OligomerError::InvalidConfig(format!(
                "endcap substitution index {idx} out of range for length {}",
                chars.len()
            )));
        }
        chars[idx] = ch;
    }
    let new_core: String = chars.into_iter().collect();
    wrap_capped(&new_core)
}

fn prepend_cap(core: &str, cap: &str) -> Result<String, OligomerError> {
    wrap_capped(&format!("{cap}{core}"))
}

fn append_cap(core: &str, cap: &str) -> Result<String, OligomerError> {
    wrap_capped(&format!("{core}{cap}"))
}

fn wrap_both(core: &str, n_cap: &str, c_cap: &str) -> Result<String, OligomerError> {
    wrap_capped(&format!("{n_cap}{core}{c_cap}"))
}

/// Generates all Tier-1 parametric variants for a host monomer (`Ac-...-NH2` fixed).
pub fn build_host_variants(host: &EndCapHost) -> Result<Vec<EndCapVariantSpec>, OligomerError> {
    let base_seq = Sequence::parse(&host.sequence_with_caps)?;
    base_seq.validate_alternating()?;
    let core = strip_caps_core(&host.sequence_with_caps);
    let len = core.chars().count();
    if len < 14 {
        return Err(OligomerError::InvalidConfig(format!(
            "host '{}' length {} < 14 too short for terminal end-capping",
            host.name, len
        )));
    }
    let ends_even = len % 2 == 0;
    let d_slots_c: [usize; 3] = if ends_even {
        [len - 5, len - 3, len - 1]
    } else {
        [len - 6, len - 4, len - 2]
    };

    let mut out = Vec::new();
    out.push(EndCapVariantSpec {
        host: host.name.clone(),
        label: "wt".to_string(),
        category: "wt".to_string(),
        end: "none".to_string(),
        cap_motif: "WT".to_string(),
        sequence_with_caps: wrap_capped(core)?,
        check_fray_n: true,
        check_fray_c: true,
    });

    // 1. In-place N-terminal single-site scans (1..=6 -> indices 0..6)
    for pos0 in 0..6 {
        let pos1 = pos0 + 1;
        let pro_ch = parity_char(pos0, 'P', 'p');
        out.push(EndCapVariantSpec {
            host: host.name.clone(),
            label: format!("in_N{pos1}_{pro_ch}"),
            category: "inplace_single".to_string(),
            end: "N".to_string(),
            cap_motif: format!("N{pos1}:{pro_ch}"),
            sequence_with_caps: substitute_core(core, &[(pos0, pro_ch)])?,
            check_fray_n: pos1 <= 2,
            check_fray_c: false,
        });
        out.push(EndCapVariantSpec {
            host: host.name.clone(),
            label: format!("in_N{pos1}_G"),
            category: "inplace_single".to_string(),
            end: "N".to_string(),
            cap_motif: format!("N{pos1}:G"),
            sequence_with_caps: substitute_core(core, &[(pos0, 'G')])?,
            check_fray_n: pos1 <= 2,
            check_fray_c: false,
        });
    }
    for pos0 in 0..2 {
        let pos1 = pos0 + 1;
        for (upper, lower) in [('N', 'n'), ('S', 's')] {
            let ch = parity_char(pos0, upper, lower);
            out.push(EndCapVariantSpec {
                host: host.name.clone(),
                label: format!("in_N{pos1}_{ch}"),
                category: "inplace_single".to_string(),
                end: "N".to_string(),
                cap_motif: format!("N{pos1}:{ch}"),
                sequence_with_caps: substitute_core(core, &[(pos0, ch)])?,
                check_fray_n: pos1 == 1,
                check_fray_c: false,
            });
        }
    }

    // 2. In-place C-terminal single-site scans (L-5..=L -> indices len-6..len)
    for offset in 0..6 {
        let pos0 = len - 6 + offset;
        let pos1 = pos0 + 1;
        let rev_idx = 6 - offset;
        let pro_ch = parity_char(pos0, 'P', 'p');
        out.push(EndCapVariantSpec {
            host: host.name.clone(),
            label: format!("in_Cm{rev_idx}_{pro_ch}"),
            category: "inplace_single".to_string(),
            end: "C".to_string(),
            cap_motif: format!("C{pos1}:{pro_ch}"),
            sequence_with_caps: substitute_core(core, &[(pos0, pro_ch)])?,
            check_fray_n: false,
            check_fray_c: rev_idx <= 2,
        });
        out.push(EndCapVariantSpec {
            host: host.name.clone(),
            label: format!("in_Cm{rev_idx}_G"),
            category: "inplace_single".to_string(),
            end: "C".to_string(),
            cap_motif: format!("C{pos1}:G"),
            sequence_with_caps: substitute_core(core, &[(pos0, 'G')])?,
            check_fray_n: false,
            check_fray_c: rev_idx <= 2,
        });
    }
    for offset in 4..6 {
        let pos0 = len - 6 + offset;
        let pos1 = pos0 + 1;
        let rev_idx = 6 - offset;
        for (upper, lower) in [('N', 'n'), ('S', 's')] {
            let ch = parity_char(pos0, upper, lower);
            out.push(EndCapVariantSpec {
                host: host.name.clone(),
                label: format!("in_Cm{rev_idx}_{ch}"),
                category: "inplace_single".to_string(),
                end: "C".to_string(),
                cap_motif: format!("C{pos1}:{ch}"),
                sequence_with_caps: substitute_core(core, &[(pos0, ch)])?,
                check_fray_n: false,
                check_fray_c: rev_idx == 1,
            });
        }
    }

    // 3. In-place multi-site parity-matched Pro / Gly combinations
    let last_d = d_slots_c[2];
    let prev_d = d_slots_c[1];
    let prev2_d = d_slots_c[0];
    let last_p_ch = parity_char(len - 1, 'P', 'p');
    let multi_specs: [(&str, &str, &str, Vec<(usize, char)>, bool, bool); 13] = [
        ("in_N_P1P3", "N", "P1+P3", vec![(0, 'P'), (2, 'P')], true, false),
        (
            "in_N_P1P3P5",
            "N",
            "P1+P3+P5",
            vec![(0, 'P'), (2, 'P'), (4, 'P')],
            true,
            false,
        ),
        (
            "in_C_p_last2",
            "C",
            "p_Dlast2",
            vec![(prev_d, 'p'), (last_d, 'p')],
            false,
            true,
        ),
        (
            "in_C_p_last3",
            "C",
            "p_Dlast3",
            vec![(prev2_d, 'p'), (prev_d, 'p'), (last_d, 'p')],
            false,
            true,
        ),
        (
            "in_NC_P1_plast",
            "NC",
            "P1+p_Dlast",
            vec![(0, 'P'), (last_d, 'p')],
            true,
            true,
        ),
        (
            "in_NC_P1P3_plast2",
            "NC",
            "P1P3+p_Dlast2",
            vec![(0, 'P'), (2, 'P'), (prev_d, 'p'), (last_d, 'p')],
            true,
            true,
        ),
        ("in_N_G1", "N", "G1", vec![(0, 'G')], true, false),
        ("in_C_Glast", "C", "Glast", vec![(len - 1, 'G')], false, true),
        (
            "in_NC_G1_Glast",
            "NC",
            "G1+Glast",
            vec![(0, 'G'), (len - 1, 'G')],
            true,
            true,
        ),
        ("in_N_P1G2", "N", "P1G2", vec![(0, 'P'), (1, 'G')], true, false),
        (
            "in_C_Gprev_plast",
            "C",
            if ends_even { "Gp_last" } else { "GP_last" },
            vec![(len - 2, 'G'), (len - 1, last_p_ch)],
            false,
            true,
        ),
        (
            "in_C_pD_Gend",
            "C",
            "p_Dlast+G_end",
            if ends_even {
                vec![(len - 3, 'p'), (len - 1, 'G')]
            } else {
                vec![(len - 2, 'p'), (len - 1, 'G')]
            },
            false,
            true,
        ),
        (
            "in_NC_PG_PG",
            "NC",
            if ends_even { "P1G2+GL-1pL" } else { "P1G2+pL-1GL" },
            if ends_even {
                vec![(0, 'P'), (1, 'G'), (len - 2, 'G'), (len - 1, 'p')]
            } else {
                vec![(0, 'P'), (1, 'G'), (len - 2, 'p'), (len - 1, 'G')]
            },
            true,
            true,
        ),
    ];
    for (label, end, motif, subs, fn_flag, fc_flag) in multi_specs {
        out.push(EndCapVariantSpec {
            host: host.name.clone(),
            label: label.to_string(),
            category: "inplace_multi".to_string(),
            end: end.to_string(),
            cap_motif: motif.to_string(),
            sequence_with_caps: substitute_core(core, &subs)?,
            check_fray_n: fn_flag,
            check_fray_c: fc_flag,
        });
    }

    // 4. Appended N-terminal extensions (+1..+3, host pos 1 is L -> N-cap ends on D slot)
    let n_appends: [(&str, bool); 15] = [
        ("G", true),
        ("p", true),
        ("n", false),
        ("s", false),
        ("PG", true),
        ("Pp", true),
        ("Gp", true),
        ("GG", true),
        ("NG", true),
        ("Np", false),
        ("SG", false),
        ("GPG", false),
        ("pPG", false),
        ("pGp", false),
        ("GGG", false),
    ];
    for &(cap, check_fray) in &n_appends {
        out.push(EndCapVariantSpec {
            host: host.name.clone(),
            label: format!("app_N_{cap}"),
            category: "append".to_string(),
            end: "N".to_string(),
            cap_motif: format!("+{cap}-"),
            sequence_with_caps: prepend_cap(core, cap)?,
            check_fray_n: check_fray,
            check_fray_c: false,
        });
    }

    // 5. Appended C-terminal extensions (+1..+3, parity-adapted to host C-terminal parity)
    let c_appends: Vec<(&str, bool)> = if ends_even {
        vec![
            ("G", true),
            ("P", true),
            ("N", false),
            ("S", false),
            ("Gp", true),
            ("Pp", true),
            ("GG", true),
            ("Np", true),
            ("Sp", false),
            ("GpG", false),
            ("PpG", false),
            ("GGG", false),
        ]
    } else {
        vec![
            ("G", true),
            ("p", true),
            ("n", false),
            ("s", false),
            ("pG", true),
            ("GP", false),
            ("pP", true),
            ("GG", true),
            ("nG", true),
            ("sG", false),
            ("pGp", false),
            ("GPG", false),
            ("GGG", false),
        ]
    };
    for &(cap, check_fray) in &c_appends {
        out.push(EndCapVariantSpec {
            host: host.name.clone(),
            label: format!("app_C_{cap}"),
            category: "append".to_string(),
            end: "C".to_string(),
            cap_motif: format!("-+{cap}"),
            sequence_with_caps: append_cap(core, cap)?,
            check_fray_n: false,
            check_fray_c: check_fray,
        });
    }

    // 6. Combined N+C appended cap pairs
    let c_dipep_pg = if ends_even { "Gp" } else { "pG" };
    let c_single_p = if ends_even { "P" } else { "p" };
    let nc_pairs: [(&str, &str); 6] = [
        ("G", "G"),
        ("GG", "GG"),
        ("PG", c_dipep_pg),
        ("p", c_single_p),
        ("PG", "GG"),
        ("GG", c_dipep_pg),
    ];
    for &(nc, cc) in &nc_pairs {
        out.push(EndCapVariantSpec {
            host: host.name.clone(),
            label: format!("app_NC_{nc}_{cc}"),
            category: "append".to_string(),
            end: "NC".to_string(),
            cap_motif: format!("+{nc}..+{cc}"),
            sequence_with_caps: wrap_both(core, nc, cc)?,
            check_fray_n: true,
            check_fray_c: true,
        });
    }

    Ok(out)
}

/// Generates Tier-2 terminal dihedral relaxation tasks for a host monomer.
pub fn build_host_relax_specs(host: &EndCapHost) -> Result<Vec<EndCapRelaxSpec>, OligomerError> {
    let base_seq = Sequence::parse(&host.sequence_with_caps)?;
    base_seq.validate_alternating()?;
    let core = strip_caps_core(&host.sequence_with_caps);
    let len = core.chars().count();
    let ends_even = len % 2 == 0;

    let mut specs = Vec::new();
    let push_spec = |specs: &mut Vec<EndCapRelaxSpec>,
                     end: &str,
                     label: &str,
                     cap: Option<&str>,
                     k_relax: usize,
                     motif: &str,
                     subs: &[(usize, char)]|
     -> Result<(), OligomerError> {
        let seq_caps = match (cap, end) {
            (Some(c), "N") => prepend_cap(core, c)?,
            (Some(c), _) => append_cap(core, c)?,
            (None, _) => substitute_core(core, subs)?,
        };
        specs.push(EndCapRelaxSpec {
            host: host.name.clone(),
            label: label.to_string(),
            end: end.to_string(),
            n_relaxed: k_relax,
            cap_motif: motif.to_string(),
            sequence_with_caps: seq_caps,
        });
        Ok(())
    };

    push_spec(&mut specs, "N", "wt_N2", None, 2, "WT_N2", &[])?;
    push_spec(&mut specs, "N", "app_N_G", Some("G"), 1, "+G-", &[])?;
    push_spec(&mut specs, "N", "app_N_p", Some("p"), 1, "+p-", &[])?;
    push_spec(&mut specs, "N", "app_N_GG", Some("GG"), 2, "+GG-", &[])?;
    push_spec(&mut specs, "N", "app_N_PG", Some("PG"), 2, "+PG-", &[])?;
    push_spec(&mut specs, "N", "app_N_Gp", Some("Gp"), 2, "+Gp-", &[])?;
    push_spec(&mut specs, "N", "app_N_NG", Some("NG"), 2, "+NG-", &[])?;
    push_spec(&mut specs, "N", "in_N_P1G2", None, 2, "P1G2", &[(0, 'P'), (1, 'G')])?;

    push_spec(&mut specs, "C", "wt_C2", None, 2, "WT_C2", &[])?;
    push_spec(&mut specs, "C", "app_C_G", Some("G"), 1, "-+G", &[])?;
    push_spec(&mut specs, "C", "app_C_GG", Some("GG"), 2, "-+GG", &[])?;
    if ends_even {
        push_spec(&mut specs, "C", "app_C_Gp", Some("Gp"), 2, "-+Gp", &[])?;
        push_spec(&mut specs, "C", "app_C_Pp", Some("Pp"), 2, "-+Pp", &[])?;
        push_spec(&mut specs, "C", "app_C_Np", Some("Np"), 2, "-+Np", &[])?;
        push_spec(
            &mut specs,
            "C",
            "in_C_Gprev_plast",
            None,
            2,
            "GL-1pL",
            &[(len - 2, 'G'), (len - 1, 'p')],
        )?;
    } else {
        push_spec(&mut specs, "C", "app_C_pG", Some("pG"), 2, "-+pG", &[])?;
        push_spec(&mut specs, "C", "app_C_pP", Some("pP"), 2, "-+pP", &[])?;
        push_spec(&mut specs, "C", "app_C_nG", Some("nG"), 2, "-+nG", &[])?;
        push_spec(
            &mut specs,
            "C",
            "in_C_Gprev_plast",
            None,
            2,
            "pL-1GL",
            &[(len - 2, 'p'), (len - 1, 'G')],
        )?;
    }

    Ok(specs)
}

/// Counts total backbone `N···O` hydrogen-bond pairs (`|j - i| >= 3`, `d <= 3.3 Å`) and
/// those involving the first `term_w` or last `term_w` residues (plus `ACE`/`NH2` caps).
pub fn count_backbone_hbonds(structure: &ScoredStructure, term_w: usize) -> (usize, usize) {
    let Some(chain) = structure.chains.first() else {
        return (0, 0);
    };
    let n_res = chain.residues.len();
    if n_res == 0 {
        return (0, 0);
    }
    let max_core_id = chain
        .residues
        .iter()
        .filter(|r| r.seq_id >= 1 && r.res_name != "ACE" && r.res_name != "NH2")
        .map(|r| r.seq_id)
        .max()
        .unwrap_or(0);
    let is_term_id = |seq_id: i32| -> bool {
        if seq_id <= 0 || seq_id > max_core_id {
            return true;
        }
        let tw = term_w as i32;
        seq_id <= tw || seq_id > max_core_id - tw
    };

    let mut n_atoms = Vec::with_capacity(n_res);
    let mut o_atoms = Vec::with_capacity(n_res);
    for (idx, res) in chain.residues.iter().enumerate() {
        let is_pro = matches!(res.res_name.as_str(), "PRO" | "DPR");
        if !is_pro && let Some(n_atom) = res.atoms.iter().find(|a| a.atom_name == "N") {
            n_atoms.push((idx, res.seq_id, n_atom.pos));
        }
        if let Some(o_atom) = res.atoms.iter().find(|a| a.atom_name == "O") {
            o_atoms.push((idx, res.seq_id, o_atom.pos));
        }
    }

    let cutoff_sq = 3.3_f64 * 3.3_f64;
    let mut total = 0usize;
    let mut term = 0usize;
    for &(ni, n_sid, n_pos) in &n_atoms {
        for &(oi, o_sid, o_pos) in &o_atoms {
            if ni.abs_diff(oi) < 3 {
                continue;
            }
            if (n_pos - o_pos).norm_squared() <= cutoff_sq {
                total += 1;
                if is_term_id(n_sid) || is_term_id(o_sid) {
                    term += 1;
                }
            }
        }
    }
    (total, term)
}

fn evo_breakdown_or_default(score: &crate::energy::EnergyScore) -> EvoEf2Breakdown {
    score.evoef2.clone().unwrap_or_default()
}

fn exact_helical_phi_psi(
    chain: &crate::geometry::Chain,
    dh: &[(Option<f64>, Option<f64>, Option<f64>)],
    seq: &Sequence,
    idx: usize,
) -> (f64, f64) {
    let n = chain.residues.len();
    let def_phi = if seq.residues[idx].backbone_parity == Chirality::L {
        -123.6
    } else {
        121.8
    };
    let def_psi = if seq.residues[idx].backbone_parity == Chirality::L {
        134.0
    } else {
        -108.4
    };
    let phi = dh[idx].0.unwrap_or_else(|| {
        if idx == 0
            && let Some(ace) = &chain.n_cap
        {
            dihedral_deg(
                ace.c,
                chain.residues[0].n,
                chain.residues[0].ca,
                chain.residues[0].c,
            )
        } else {
            def_phi
        }
    });
    let psi = dh[idx].1.unwrap_or_else(|| {
        if idx + 1 == n
            && let Some(nh2) = &chain.c_cap
        {
            dihedral_deg(
                chain.residues[idx].n,
                chain.residues[idx].ca,
                chain.residues[idx].c,
                nh2.n,
            )
        } else {
            def_psi
        }
    });
    (phi, psi)
}

fn compute_local_fray_barrier(
    base_chain: &crate::geometry::Chain,
    seq: &Sequence,
    evo_helical: f64,
    end_is_n: bool,
    evo_ff: &EvoEf2ForceField,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Option<f64> {
    let n = seq.residues.len();
    if n < 6 {
        return None;
    }
    let dh = backbone_dihedrals(base_chain);
    let (idx0, idx1) = if end_is_n { (0, 1) } else { (n - 2, n - 1) };
    let (phi0, psi0) = exact_helical_phi_psi(base_chain, &dh, seq, idx0);
    let (phi1, psi1) = exact_helical_phi_psi(base_chain, &dh, seq, idx1);
    let phi_step = |idx: usize| -> f64 {
        if seq.residues[idx].residue == CanonicalResidue::Pro {
            10.0
        } else {
            20.0
        }
    };
    let psi_step = 20.0_f64;
    let mut sum_delta = 0.0;
    let mut count = 0usize;

    for i in 0..4 {
        let pstep0 = phi_step(idx0);
        let dphi0 = if i == 0 { -pstep0 } else if i == 1 { pstep0 } else { 0.0 };
        let dpsi0 = if i == 2 { -psi_step } else if i == 3 { psi_step } else { 0.0 };
        let pair0 = (phi0 + dphi0, psi0 + dpsi0);
        let pair1 = (phi1, psi1);
        let mod_chain = if end_is_n {
            apply_terminal_dihedrals(base_chain, &[pair0, pair1], &[]).ok()
        } else {
            apply_terminal_dihedrals(base_chain, &[], &[pair0, pair1]).ok()
        };
        if let Some(ch) = mod_chain
            && let Ok(st) = pack_chain_to_structure(&ch, seq, daspr_cfg)
        {
            let e = evo_ff.internal_energy(&st, energy_opts).total;
            if e.is_finite() {
                sum_delta += e - evo_helical;
                count += 1;
            }
        }
    }
    for i in 0..4 {
        let pstep1 = phi_step(idx1);
        let dphi1 = if i == 0 { -pstep1 } else if i == 1 { pstep1 } else { 0.0 };
        let dpsi1 = if i == 2 { -psi_step } else if i == 3 { psi_step } else { 0.0 };
        let pair0 = (phi0, psi0);
        let pair1 = (phi1 + dphi1, psi1 + dpsi1);
        let mod_chain = if end_is_n {
            apply_terminal_dihedrals(base_chain, &[pair0, pair1], &[]).ok()
        } else {
            apply_terminal_dihedrals(base_chain, &[], &[pair0, pair1]).ok()
        };
        if let Some(ch) = mod_chain
            && let Ok(st) = pack_chain_to_structure(&ch, seq, daspr_cfg)
        {
            let e = evo_ff.internal_energy(&st, energy_opts).total;
            if e.is_finite() {
                sum_delta += e - evo_helical;
                count += 1;
            }
        }
    }
    if count > 0 {
        Some(sum_delta / (count as f64))
    } else {
        None
    }
}

fn eval_parametric_variant(
    spec: &EndCapVariantSpec,
    target_params: &HelixParams,
    decoy_params: &HelixParams,
    evo_ff: &EvoEf2ForceField,
    bude_ff: &BudeForceField,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<(EndCapParametricRow, String), OligomerError> {
    let seq = Sequence::parse(&spec.sequence_with_caps)?;
    let poly_ala = seq.as_poly_ala(true);
    let chain_r = build_beta_helix(&poly_ala, target_params, 'A')?;
    let chain_l = build_beta_helix(&poly_ala, decoy_params, 'A')?;

    let st_r = pack_chain_to_structure(&chain_r, &seq, daspr_cfg)?;
    let st_l = pack_chain_to_structure(&chain_l, &seq, daspr_cfg)?;

    let evo_r = evo_ff.internal_energy(&st_r, energy_opts);
    let evo_l = evo_ff.internal_energy(&st_l, energy_opts);
    let bude_r = bude_ff.internal_energy(&st_r, energy_opts);
    let bude_l = bude_ff.internal_energy(&st_l, energy_opts);
    let bd = evo_breakdown_or_default(&evo_r);
    let (n_bb_hbonds, n_term_bb_hbonds) = count_backbone_hbonds(&st_r, 6);
    let (term_hydro_sasa, term_polar_sasa) = compute_terminal_sasa(&st_r, evo_ff, 6, 1.4, 92);

    let fray_barrier_n = if spec.check_fray_n {
        compute_local_fray_barrier(&chain_r, &seq, evo_r.total, true, evo_ff, energy_opts, daspr_cfg)
    } else {
        None
    };
    let fray_barrier_c = if spec.check_fray_c {
        compute_local_fray_barrier(&chain_r, &seq, evo_r.total, false, evo_ff, energy_opts, daspr_cfg)
    } else {
        None
    };

    let len = seq.len();
    let row = EndCapParametricRow {
        host: spec.host.clone(),
        label: spec.label.clone(),
        category: spec.category.clone(),
        end: spec.end.clone(),
        cap_motif: spec.cap_motif.clone(),
        sequence_with_caps: spec.sequence_with_caps.clone(),
        length: len,
        evo_total: evo_r.total,
        evo_ddg_vs_wt: 0.0,
        evo_per_res: evo_r.total / (len as f64),
        evo_vdw_att: bd.vdw_att,
        evo_vdw_rep: bd.vdw_rep,
        evo_elec: bd.elec,
        evo_desolv_polar: bd.desolv_polar,
        evo_desolv_hydro: bd.desolv_hydro,
        evo_hb_bb_bb: bd.hb_bb_bb,
        evo_hb_sc_bb: bd.hb_sc_bb,
        evo_hb_sc_sc: bd.hb_sc_sc,
        evo_reference: bd.reference,
        evo_hand_gap: evo_l.total - evo_r.total,
        bude_total: bude_r.total,
        bude_ddg_vs_wt: 0.0,
        bude_hand_gap: bude_l.total - bude_r.total,
        n_bb_hbonds,
        n_term_bb_hbonds,
        term_hydro_sasa,
        term_polar_sasa,
        fray_barrier_n,
        fray_barrier_c,
    };
    Ok((row, spec.host.clone()))
}

fn has_backbone_clash_with_core(
    chain: &crate::geometry::Chain,
    end: &str,
    n_relaxed: usize,
) -> bool {
    let n = chain.residues.len();
    let relaxed_indices: HashSet<usize> = if end == "N" {
        (0..n_relaxed).collect()
    } else {
        (n - n_relaxed..n).collect()
    };
    let mut term_pts = Vec::new();
    let mut core_pts = Vec::new();

    if let Some(ace) = &chain.n_cap {
        let p = [ace.ch3, ace.c, ace.o];
        if end == "N" {
            for pt in p {
                term_pts.push((0isize, pt));
            }
        } else {
            for pt in p {
                core_pts.push((0isize, pt));
            }
        }
    }
    for (i, r) in chain.residues.iter().enumerate() {
        let sid = (i + 1) as isize;
        let pts = [Some(r.n), Some(r.ca), Some(r.c), Some(r.o), r.cb, r.oxt];
        let dest = if relaxed_indices.contains(&i) {
            &mut term_pts
        } else {
            &mut core_pts
        };
        for p in pts.into_iter().flatten() {
            dest.push((sid, p));
        }
    }
    if let Some(nh2) = &chain.c_cap {
        let sid = (n + 1) as isize;
        if end == "C" {
            term_pts.push((sid, nh2.n));
        } else {
            core_pts.push((sid, nh2.n));
        }
    }

    let min_sq = 2.1_f64 * 2.1_f64;
    for &(si, pi) in &term_pts {
        for &(sj, pj) in &core_pts {
            if si.abs_diff(sj) < 2 {
                continue;
            }
            if (pi - pj).norm_squared() < min_sq {
                return true;
            }
        }
    }
    false
}

fn dihedral_descriptors_for_slice(residues: &[crate::input::ResidueSpec]) -> Vec<ParamDescriptor> {
    let mut desc = Vec::with_capacity(residues.len() * 2);
    for (k, r) in residues.iter().enumerate() {
        let (phi_min, phi_max) = match (r.residue, r.chirality) {
            (CanonicalResidue::Pro, Chirality::L) => (-78.0, -48.0),
            (CanonicalResidue::Pro, Chirality::D) => (48.0, 78.0),
            (CanonicalResidue::Gly, _) => (-180.0, 180.0),
            (_, Chirality::L) => (-160.0, -30.0),
            _ => (30.0, 160.0),
        };
        desc.push(ParamDescriptor {
            label: format!("phi_{k}"),
            mean: 0.5 * (phi_min + phi_max),
            half_range: 0.5 * (phi_max - phi_min),
        });
        desc.push(ParamDescriptor {
            label: format!("psi_{k}"),
            mean: 0.0,
            half_range: 180.0,
        });
    }
    desc
}

fn eval_relax_task(
    spec: &EndCapRelaxSpec,
    task_idx: usize,
    config: &EndCapConfig,
    evo_ff: &EvoEf2ForceField,
    bude_ff: &BudeForceField,
    energy_opts: &EnergyOptions,
    daspr_cfg: &DasprConfig,
) -> Result<EndCapRelaxRow, OligomerError> {
    let seq = Sequence::parse(&spec.sequence_with_caps)?;
    let poly_ala = seq.as_poly_ala(true);
    let base_chain = build_beta_helix(&poly_ala, &config.target_params, 'A')?;
    let st_helical = pack_chain_to_structure(&base_chain, &seq, daspr_cfg)?;
    let evo_h = evo_ff.internal_energy(&st_helical, energy_opts);
    let bude_h = bude_ff.internal_energy(&st_helical, energy_opts);
    let bd_h = evo_breakdown_or_default(&evo_h);
    let (hb_h, _) = count_backbone_hbonds(&st_helical, 6);
    let (term_h_sasa, _) = compute_terminal_sasa(&st_helical, evo_ff, 6, 1.4, 92);

    let len = seq.len();
    let slice = if spec.end == "N" {
        &seq.residues[0..spec.n_relaxed]
    } else {
        &seq.residues[len - spec.n_relaxed..len]
    };
    let descriptors = dihedral_descriptors_for_slice(slice);
    let de_cfg = DeConfig {
        pop_size: config.relax_de_pop,
        generations: config.relax_de_gens,
        cxpb: 0.75,
        diff_weight: 0.55,
        neighbours: None,
        seed: config.seed ^ ((task_idx as u64 + 1) * 0x517c_c1b7),
        threads: Some(1),
        store_history: false,
        early_stop_patience: Some(6),
        ..DeConfig::default()
    };

    let build_pairs = |norm_vals: &[f64]| -> Vec<(f64, f64)> {
        (0..spec.n_relaxed)
            .map(|k| {
                let phi = descriptors[2 * k].mean
                    + descriptors[2 * k].half_range * norm_vals[2 * k].clamp(-1.0, 1.0);
                let psi = descriptors[2 * k + 1].mean
                    + descriptors[2 * k + 1].half_range * norm_vals[2 * k + 1].clamp(-1.0, 1.0);
                (phi, psi)
            })
            .collect()
    };

    let de_res = differential_evolution(descriptors.len(), &descriptors, &de_cfg, |vals| {
        let pairs = build_pairs(vals);
        let mod_chain = if spec.end == "N" {
            apply_terminal_dihedrals(&base_chain, &pairs, &[])
        } else {
            apply_terminal_dihedrals(&base_chain, &[], &pairs)
        };
        let Ok(ch) = mod_chain else {
            return 1.0e5;
        };
        if has_backbone_clash_with_core(&ch, &spec.end, spec.n_relaxed) {
            return 1.0e4;
        }
        let Ok(st) = pack_chain_to_structure(&ch, &seq, daspr_cfg) else {
            return 1.0e5;
        };
        let e = evo_ff.internal_energy(&st, energy_opts).total;
        if e.is_finite() { e } else { 1.0e5 }
    })
    .map_err(|e| OligomerError::Evaluation(e.to_string()))?;

    let opt_pairs = build_pairs(&de_res.best_norm);
    let opt_chain = if spec.end == "N" {
        apply_terminal_dihedrals(&base_chain, &opt_pairs, &[])?
    } else {
        apply_terminal_dihedrals(&base_chain, &[], &opt_pairs)?
    };
    let st_rel = pack_chain_to_structure(&opt_chain, &seq, daspr_cfg)?;
    let evo_r = evo_ff.internal_energy(&st_rel, energy_opts);

    // Keep helical reference if optimizer did not strictly improve EvoEF2 total.
    let (final_st, final_evo, final_pairs) = if evo_r.total <= evo_h.total {
        (st_rel, evo_r, opt_pairs)
    } else {
        let dh = backbone_dihedrals(&base_chain);
        let hel_pairs: Vec<(f64, f64)> = if spec.end == "N" {
            (0..spec.n_relaxed)
                .map(|k| exact_helical_phi_psi(&base_chain, &dh, &seq, k))
                .collect()
        } else {
            (len - spec.n_relaxed..len)
                .map(|k| exact_helical_phi_psi(&base_chain, &dh, &seq, k))
                .collect()
        };
        (st_helical, evo_h.clone(), hel_pairs)
    };

    let bude_r = bude_ff.internal_energy(&final_st, energy_opts);
    let bd_r = evo_breakdown_or_default(&final_evo);
    let (hb_r, _) = count_backbone_hbonds(&final_st, 6);
    let (term_r_sasa, _) = compute_terminal_sasa(&final_st, evo_ff, 6, 1.4, 92);
    let opt_dihedrals = final_pairs
        .iter()
        .map(|(p, q)| format!("({p:.1}/{q:.1})"))
        .collect::<Vec<_>>()
        .join(";");
    let best_pdb = scored_structure_to_pdb_string(&final_st);

    Ok(EndCapRelaxRow {
        host: spec.host.clone(),
        label: spec.label.clone(),
        end: spec.end.clone(),
        n_relaxed: spec.n_relaxed,
        cap_motif: spec.cap_motif.clone(),
        sequence_with_caps: spec.sequence_with_caps.clone(),
        evo_helical: evo_h.total,
        evo_relaxed: final_evo.total,
        relax_gain: final_evo.total - evo_h.total,
        delta_hb_bb_bb: bd_r.hb_bb_bb - bd_h.hb_bb_bb,
        delta_hb_sc_bb: bd_r.hb_sc_bb - bd_h.hb_sc_bb,
        delta_desolv_hydro: bd_r.desolv_hydro - bd_h.desolv_hydro,
        delta_desolv_polar: bd_r.desolv_polar - bd_h.desolv_polar,
        delta_term_hydro_sasa: term_r_sasa - term_h_sasa,
        delta_n_bb_hbonds: (hb_r as i32) - (hb_h as i32),
        bude_helical: bude_h.total,
        bude_relaxed: bude_r.total,
        opt_dihedrals,
        best_pdb,
    })
}

fn run_endcap_inner(
    config: &EndCapConfig,
    daspr_cfg: &DasprConfig,
) -> Result<EndCapReport, OligomerError> {
    let evo_ff = EvoEf2ForceField::evoef2()
        .map_err(|e| OligomerError::Evaluation(format!("EvoEF2 load failed: {e}")))?;
    let bude_ff = BudeForceField::bude_2016v1()
        .map_err(|e| OligomerError::Evaluation(format!("BUDEFF load failed: {e}")))?;
    let energy_opts = EnergyOptions::standard();
    let decoy_params = config.target_params.mirror_enantiomer();

    let mut variant_specs = Vec::new();
    let mut relax_specs = Vec::new();
    for host in &config.hosts {
        variant_specs.extend(build_host_variants(host)?);
        if config.run_relaxation {
            relax_specs.extend(build_host_relax_specs(host)?);
        }
    }

    let raw_rows: Vec<Result<(EndCapParametricRow, String), OligomerError>> = variant_specs
        .par_iter()
        .map(|spec| {
            eval_parametric_variant(
                spec,
                &config.target_params,
                &decoy_params,
                &evo_ff,
                &bude_ff,
                &energy_opts,
                daspr_cfg,
            )
        })
        .collect();

    let mut parametric_rows = Vec::with_capacity(raw_rows.len());
    let mut wt_scores: std::collections::HashMap<String, (f64, f64)> =
        std::collections::HashMap::new();
    for item in raw_rows {
        let (row, host_name) = item?;
        if row.category == "wt" {
            wt_scores.insert(host_name, (row.evo_total, row.bude_total));
        }
        parametric_rows.push(row);
    }
    for row in &mut parametric_rows {
        if let Some(&(evo_wt, bude_wt)) = wt_scores.get(&row.host) {
            row.evo_ddg_vs_wt = row.evo_total - evo_wt;
            row.bude_ddg_vs_wt = row.bude_total - bude_wt;
        }
    }

    let relax_raw: Vec<Result<EndCapRelaxRow, OligomerError>> = relax_specs
        .par_iter()
        .enumerate()
        .map(|(idx, spec)| {
            eval_relax_task(
                spec,
                idx,
                config,
                &evo_ff,
                &bude_ff,
                &energy_opts,
                daspr_cfg,
            )
        })
        .collect();
    let mut relax_rows = Vec::with_capacity(relax_raw.len());
    for item in relax_raw {
        relax_rows.push(item?);
    }

    Ok(EndCapReport {
        parametric_rows,
        relax_rows,
    })
}

/// Runs the Tier-1 + Tier-2 monomeric end-capping screen.
pub fn run_endcap_screen(
    config: &EndCapConfig,
    daspr_cfg: &DasprConfig,
) -> Result<EndCapReport, OligomerError> {
    if config.hosts.is_empty() {
        return Err(OligomerError::InvalidConfig(
            "EndCapConfig requires at least one host sequence".to_string(),
        ));
    }
    if config.run_relaxation && (config.relax_de_pop < 4 || config.relax_de_gens == 0) {
        return Err(OligomerError::InvalidConfig(
            "relax_de_pop >= 4 and relax_de_gens >= 1 required".to_string(),
        ));
    }
    resolve_daspr_available(daspr_cfg)?;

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
        pool.install(|| run_endcap_inner(config, daspr_cfg))
    } else {
        run_endcap_inner(config, daspr_cfg)
    }
}

/// Writes `endcap_parametric.csv`, `endcap_relaxed.csv`, and relaxed PDBs into `out_dir`.
pub fn write_endcap_outputs(out_dir: &Path, report: &EndCapReport) -> std::io::Result<()> {
    fs::create_dir_all(out_dir)?;
    fs::write(out_dir.join("endcap_parametric.csv"), report.parametric_csv())?;
    fs::write(out_dir.join("endcap_relaxed.csv"), report.relaxed_csv())?;
    if !report.relax_rows.is_empty() {
        let pdb_dir = out_dir.join("pdbs");
        fs::create_dir_all(&pdb_dir)?;
        for r in &report.relax_rows {
            if !r.best_pdb.trim().is_empty() {
                let fname = format!("{}_{}_relaxed.pdb", r.host, r.label);
                fs::write(pdb_dir.join(fname), &r.best_pdb)?;
            }
        }
    }
    Ok(())
}

impl From<InputError> for OligomerError {
    fn from(err: InputError) -> Self {
        Self::InvalidConfig(err.to_string())
    }
}

impl From<crate::geometry::BuildError> for OligomerError {
    fn from(err: crate::geometry::BuildError) -> Self {
        Self::Evaluation(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::Sequence;

    #[test]
    fn cap_extension_preserves_alternating_parity_and_parses_cleanly() {
        for host in default_endcap_hosts() {
            let variants = build_host_variants(&host).expect("host variants must build");
            assert!(variants.len() >= 55, "too few variants: {}", variants.len());
            for v in &variants {
                assert!(
                    !v.label.contains(',')
                        && !v.cap_motif.contains(',')
                        && !v.sequence_with_caps.contains(','),
                    "comma in CSV field: {} / {}",
                    v.label,
                    v.cap_motif
                );
                let s = Sequence::parse(&v.sequence_with_caps).unwrap();
                s.validate_alternating().unwrap();
            }
            let relaxes = build_host_relax_specs(&host).expect("relax specs must build");
            assert!(relaxes.len() >= 14);
            for r in &relaxes {
                assert!(
                    !r.label.contains(',')
                        && !r.cap_motif.contains(',')
                        && !r.sequence_with_caps.contains(','),
                    "comma in relax CSV field: {} / {}",
                    r.label,
                    r.cap_motif
                );
                let s = Sequence::parse(&r.sequence_with_caps).unwrap();
                s.validate_alternating().unwrap();
            }
        }
    }

    #[test]
    fn parity_matched_pro_preserves_bb_hbonds_while_wrong_parity_breaks_them() {
        let evo_ff = EvoEf2ForceField::evoef2().unwrap();
        let energy_opts = EnergyOptions::standard();
        let params = HelixParams::beta_6_3();

        let seq_wt = Sequence::parse("Ac-AaAaAaAaAaAaAaAaAaAaAaAa-NH2").unwrap();
        let chain_wt = build_beta_helix(&seq_wt, &params, 'A').unwrap();

        let make_pro_chain = |pro_positions_1idx: &[usize]| -> ScoredStructure {
            let mut ch = chain_wt.clone();
            for &pos1 in pro_positions_1idx {
                let r = &mut ch.residues[pos1 - 1];
                r.res_name = if pos1 % 2 == 1 { "PRO" } else { "DPR" };
            }
            ScoredStructure::from_chain(&ch)
        };

        let st_wt = ScoredStructure::from_chain(&chain_wt);
        // Parity-matched on L=24: L-Pro at N-term odd (1, 3) & D-Pro at C-term even (22, 24).
        let st_matched = make_pro_chain(&[1, 3, 22, 24]);
        // Wrong parity: D-Pro at N-term even (2, 4) & L-Pro at C-term odd (21, 23).
        let st_wrong = make_pro_chain(&[2, 4, 21, 23]);

        let bd_wt = evo_ff.internal_energy(&st_wt, &energy_opts).evoef2.unwrap();
        let bd_matched = evo_ff
            .internal_energy(&st_matched, &energy_opts)
            .evoef2
            .unwrap();
        let bd_wrong = evo_ff
            .internal_energy(&st_wrong, &energy_opts)
            .evoef2
            .unwrap();

        let (hb_wt, _) = count_backbone_hbonds(&st_wt, 6);
        let (hb_matched, _) = count_backbone_hbonds(&st_matched, 6);
        let (hb_wrong, _) = count_backbone_hbonds(&st_wrong, 6);

        assert_eq!(hb_matched, hb_wt, "parity-matched Pro should keep all N..O H-bonds");
        assert!(
            hb_wrong + 3 <= hb_wt,
            "wrong-parity Pro should lose >=3 H-bonds (wt={hb_wt}, wrong={hb_wrong})"
        );
        assert!(
            (bd_matched.hb_bb_bb - bd_wt.hb_bb_bb).abs() < 0.25,
            "matched hb_bb_bb={} vs wt={}",
            bd_matched.hb_bb_bb,
            bd_wt.hb_bb_bb
        );
        assert!(
            bd_wrong.hb_bb_bb > bd_matched.hb_bb_bb + 3.0,
            "wrong-parity hb_bb_bb={} should lose >3 kcal/mol vs matched={}",
            bd_wrong.hb_bb_bb,
            bd_matched.hb_bb_bb
        );
    }
}
