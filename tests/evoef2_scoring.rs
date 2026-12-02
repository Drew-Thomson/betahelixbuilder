//! Integration tests for native Rust EvoEF2 / EvoEF1 force-field evaluation.

use std::fs;
use std::path::PathBuf;

use betahelixbuilder::{
    AnchorParity, BundleSpec, CanonicalResidue, DasprConfig, DeConfig, DesignConfig,
    EnergyOptions, EvoEf2ForceField, EvoEf2Options, EvoEf2WeightSet, HelixParams,
    HelixPlacementParams, OptHelixSpec, OptObjective, OptimizeSpec, ParamValue, ProbeConfig,
    ScoredAtom, ScoredChain, ScoredResidue, ScoredStructure, Sequence, Symmetry, build_beta_helix,
    build_bundle, compute_buried_sasa, design_sequences, direct_residue_pair_energy,
    evaluate_bundle, interaction_energy, internal_energy, load_or_build_surrogate, optimize_bundle,
    pack_chain_to_structure, probe_pair_interactions, resolve_daspr_available, to_pdb_string,
};
use nalgebra::{Point3, Rotation3, Vector3};

fn mirror_structure_x(structure: &ScoredStructure) -> ScoredStructure {
    let mut out = structure.clone();
    for ch in &mut out.chains {
        for res in &mut ch.residues {
            res.reference_pos.x = -res.reference_pos.x;
            for atom in &mut res.atoms {
                atom.pos.x = -atom.pos.x;
            }
        }
    }
    out
}

fn rotate_and_shift(structure: &ScoredStructure) -> ScoredStructure {
    let rot = Rotation3::from_euler_angles(0.65, -1.15, 0.42);
    let shift = Vector3::new(14.5, -7.25, 21.0);
    let mut out = structure.clone();
    for ch in &mut out.chains {
        for res in &mut ch.residues {
            res.reference_pos = rot * res.reference_pos + shift;
            for atom in &mut res.atoms {
                atom.pos = rot * atom.pos + shift;
            }
        }
    }
    out
}

#[test]
fn all_canonical_l_and_d_residues_and_caps_parameterize_cleanly() {
    let ff = EvoEf2ForceField::evoef2().unwrap();
    let opts = EnergyOptions::standard();

    let all_seq = Sequence::parse("ACDEFGHIKLMNPQRSTVWYacdefhiklmnpqrstvwy").unwrap();
    let chain = build_beta_helix(&all_seq.as_poly_ala(true), &HelixParams::beta_6_3(), 'A').unwrap();
    let mut st_all = ScoredStructure::from_chain(&chain);
    for (res, spec) in st_all.chains[0].residues.iter_mut().zip(all_seq.residues.iter()) {
        res.res_name = spec.pdb_name().to_string();
    }
    let score = internal_energy(&st_all, &ff, &opts);
    assert!(
        score.unparameterized_atoms.is_empty(),
        "unexpected unparameterized atoms: {:?}",
        score.unparameterized_atoms
    );
    assert!(score.total.is_finite());

    for raw in ["Ac-AaAaAaAaAaAa-NH2", "Ac-AaAaAaAaAaAa", "AaAaAaAaAaAa-NH2", "AaAaAaAaAaAa"] {
        let seq = Sequence::parse(raw).unwrap();
        let ch = build_beta_helix(&seq, &HelixParams::beta_6_3(), 'A').unwrap();
        let mem = internal_energy(&ScoredStructure::from_chain(&ch), &ff, &opts);
        let pdb = internal_energy(
            &ScoredStructure::from_pdb_str(&to_pdb_string(&ch)).unwrap(),
            &ff,
            &opts,
        );
        assert!(mem.unparameterized_atoms.is_empty(), "mem unparam for {raw}: {:?}", mem.unparameterized_atoms);
        assert!(pdb.unparameterized_atoms.is_empty(), "pdb unparam for {raw}: {:?}", pdb.unparameterized_atoms);
        assert!((mem.total - pdb.total).abs() < 0.2, "PDB roundtrip diff for {raw}: {} vs {}", mem.total, pdb.total);
        assert!(mem.evoef2.as_ref().unwrap().vdw_rep < 20.0, "unexpected clash in {raw}: {:?}", mem.evoef2);
    }
}

#[test]
fn rigid_motion_and_mirror_enantiomer_invariance_hold_to_machine_precision() {
    let ff = EvoEf2ForceField::evoef2().unwrap();
    let opts = EnergyOptions {
        include_interactions: true,
        ..EnergyOptions::standard()
    };

    // 1. Sequence chirality inversion + helix mirror enantiomer
    let seq_r = Sequence::parse("Ac-AaAaAaAaAaAaAaAaAaAaAaAaAaAaAa-NH2").unwrap();
    let chain_r = build_beta_helix(&seq_r, &HelixParams::beta_6_3(), 'A').unwrap();
    let st_r = ScoredStructure::from_chain(&chain_r);
    let e_r = internal_energy(&st_r, &ff, &opts);

    let seq_l = Sequence::parse("Ac-aAaAaAaAaAaAaAaAaAaAaAaAaAaAaA-NH2").unwrap();
    let chain_l = build_beta_helix(&seq_l, &HelixParams::beta_6_3().mirror_enantiomer(), 'A').unwrap();
    let st_l = ScoredStructure::from_chain(&chain_l);
    let e_l = internal_energy(&st_l, &ff, &opts);

    assert!(
        (e_r.total - e_l.total).abs() < 1e-10,
        "mirror enantiomer total mismatch: right={} vs left={}",
        e_r.total,
        e_l.total
    );

    // 2. Rigid-body motion invariance
    let st_moved = rotate_and_shift(&st_r);
    let e_moved = internal_energy(&st_moved, &ff, &opts);
    assert!((e_r.total - e_moved.total).abs() < 1e-10);
    assert_eq!(e_r.interactions.len(), e_moved.interactions.len());

    // 3. Coordinate mirror reflection across ALL polar/rotatable donor & disulfide atom types
    let rich_pdb = "\
ATOM      1  N   SER A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  SER A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   SER A   1       2.000   1.400   0.000  1.00  0.00           C
ATOM      4  O   SER A   1       1.300   2.400   0.000  1.00  0.00           O
ATOM      5  CB  SER A   1       1.950  -0.750   1.250  1.00  0.00           C
ATOM      6  OG  SER A   1       1.300  -0.300   2.420  1.00  0.00           O
ATOM      7  N   DTY A   2       3.300   1.500   0.100  1.00  0.00           N
ATOM      8  CA  DTY A   2       3.950   2.800   0.100  1.00  0.00           C
ATOM      9  C   DTY A   2       5.450   2.650   0.200  1.00  0.00           C
ATOM     10  O   DTY A   2       6.000   1.600   0.500  1.00  0.00           O
ATOM     11  CB  DTY A   2       3.600   3.600  -1.150  1.00  0.00           C
ATOM     12  CG  DTY A   2       2.150   3.800  -1.400  1.00  0.00           C
ATOM     13  CD1 DTY A   2       1.300   4.600  -0.700  1.00  0.00           C
ATOM     14  CD2 DTY A   2       1.550   3.100  -2.400  1.00  0.00           C
ATOM     15  CE1 DTY A   2      -0.050   4.650  -1.000  1.00  0.00           C
ATOM     16  CE2 DTY A   2       0.200   3.150  -2.700  1.00  0.00           C
ATOM     17  CZ  DTY A   2      -0.600   3.950  -2.000  1.00  0.00           C
ATOM     18  OH  DTY A   2      -1.950   4.000  -2.300  1.00  0.00           O
ATOM     19  N   LYS A   3       6.100   3.750  -0.100  1.00  0.00           N
ATOM     20  CA  LYS A   3       7.550   3.850  -0.150  1.00  0.00           C
ATOM     21  C   LYS A   3       8.100   4.800   0.900  1.00  0.00           C
ATOM     22  O   LYS A   3       7.400   5.550   1.550  1.00  0.00           O
ATOM     23  CB  LYS A   3       8.050   4.250  -1.540  1.00  0.00           C
ATOM     24  CG  LYS A   3       9.550   4.450  -1.650  1.00  0.00           C
ATOM     25  CD  LYS A   3      10.000   4.850  -3.040  1.00  0.00           C
ATOM     26  CE  LYS A   3      11.500   5.050  -3.150  1.00  0.00           C
ATOM     27  NZ  LYS A   3      11.950   5.450  -4.500  1.00  0.00           N
ATOM     28  N   CYS A   4       9.400   4.800   1.050  1.00  0.00           N
ATOM     29  CA  CYS A   4      10.100   5.650   2.000  1.00  0.00           C
ATOM     30  C   CYS A   4      11.550   5.250   2.100  1.00  0.00           C
ATOM     31  O   CYS A   4      12.000   4.300   1.450  1.00  0.00           O
ATOM     32  CB  CYS A   4       9.950   7.100   1.550  1.00  0.00           C
ATOM     33  SG  CYS A   4       8.300   7.700   1.950  1.00  0.00           S
ATOM     34  N   CYS B   1       8.300  10.800   1.950  1.00  0.00           N
ATOM     35  CA  CYS B   1       8.300  10.000   3.150  1.00  0.00           C
ATOM     36  C   CYS B   1       9.650   9.350   3.400  1.00  0.00           C
ATOM     37  O   CYS B   1      10.450   9.850   4.180  1.00  0.00           O
ATOM     38  CB  CYS B   1       7.900  10.850   4.350  1.00  0.00           C
ATOM     39  SG  CYS B   1       8.300   9.730   2.050  1.00  0.00           S
";
    let st_rich = ScoredStructure::from_pdb_str(rich_pdb).unwrap();
    let mut st_rich_mirror = mirror_structure_x(&st_rich);
    // Invert residue stereochemistry names (SER->DSN, DTY->TYR, LYS->DLY, CYS->DCY)
    for ch in &mut st_rich_mirror.chains {
        for r in &mut ch.residues {
            r.res_name = match r.res_name.as_str() {
                "SER" => "DSN",
                "DTY" => "TYR",
                "LYS" => "DLY",
                "CYS" => "DCY",
                other => other,
            }
            .to_string();
        }
    }
    let e_rich = internal_energy(&st_rich, &ff, &opts);
    let e_rich_m = internal_energy(&st_rich_mirror, &ff, &opts);
    assert!(e_rich.unparameterized_atoms.is_empty());
    assert!(e_rich_m.unparameterized_atoms.is_empty());
    assert!(
        (e_rich.total - e_rich_m.total).abs() < 1e-10,
        "polar/rotatable/disulfide mirror mismatch: {} vs {}",
        e_rich.total,
        e_rich_m.total
    );
}

#[test]
fn directional_hbond_buried_desolvation_and_bundle_clash_behave_physically() {
    let ff = EvoEf2ForceField::evoef2().unwrap();
    let opts = EnergyOptions::standard();

    // 1. Linear vs bent backbone H-bond at identical N...O heavy-atom distance (2.90 Å)
    let make_hb_pair = |o_pos: Point3<f64>, c_pos: Point3<f64>| {
        // Res 1: ACE (C at (-1.33, 0, 0)), Res 2: ALA (N at (0, 0, 0), HN placed along +x at (1, 0, 0)),
        // Res 3: ALA on chain B (O at o_pos, C at c_pos)
        let ace = ScoredResidue {
            seq_id: 0,
            res_name: "ACE".to_string(),
            atoms: vec![
                ScoredAtom { atom_name: "CH3".into(), element: "C".into(), pos: Point3::new(-2.3, 1.0, 0.0) },
                ScoredAtom { atom_name: "C".into(), element: "C".into(), pos: Point3::new(-0.9, 0.95, 0.0) },
                ScoredAtom { atom_name: "O".into(), element: "O".into(), pos: Point3::new(-1.0, 2.1, 0.0) },
            ],
            reference_pos: Point3::new(-0.9, 0.95, 0.0),
        };
        let ala_donor = ScoredResidue {
            seq_id: 1,
            res_name: "ALA".to_string(),
            atoms: vec![
                ScoredAtom { atom_name: "N".into(), element: "N".into(), pos: Point3::new(0.0, 0.0, 0.0) },
                ScoredAtom { atom_name: "CA".into(), element: "C".into(), pos: Point3::new(-0.9, -1.1, 0.0) },
                ScoredAtom { atom_name: "C".into(), element: "C".into(), pos: Point3::new(-0.3, -2.5, 0.0) },
                ScoredAtom { atom_name: "O".into(), element: "O".into(), pos: Point3::new(-0.9, -3.5, 0.0) },
                ScoredAtom { atom_name: "CB".into(), element: "C".into(), pos: Point3::new(-2.2, -1.0, 0.8) },
            ],
            reference_pos: Point3::new(-0.9, -1.1, 0.0),
        };
        let ala_acc = ScoredResidue {
            seq_id: 1,
            res_name: "ALA".to_string(),
            atoms: vec![
                ScoredAtom { atom_name: "N".into(), element: "N".into(), pos: Point3::new(6.0, 0.0, 0.0) },
                ScoredAtom { atom_name: "CA".into(), element: "C".into(), pos: Point3::new(5.5, 1.4, 0.0) },
                ScoredAtom { atom_name: "C".into(), element: "C".into(), pos: c_pos },
                ScoredAtom { atom_name: "O".into(), element: "O".into(), pos: o_pos },
                ScoredAtom { atom_name: "CB".into(), element: "C".into(), pos: Point3::new(6.5, 2.3, 0.8) },
            ],
            reference_pos: Point3::new(5.5, 1.4, 0.0),
        };
        ScoredStructure {
            chains: vec![
                ScoredChain { chain_id: 'A', residues: vec![ace, ala_donor] },
                ScoredChain { chain_id: 'B', residues: vec![ala_acc] },
            ],
        }
    };

    // Linear: N at (0,0,0), H at (1,0,0), O at (2.9,0,0), C at (4.1,0.3,0) -> d_NO = 2.90, d_HO = 1.90, theta ~ 180
    let st_lin = make_hb_pair(Point3::new(2.9, 0.0, 0.0), Point3::new(4.1, 0.3, 0.0));
    // Bent: O at (0, 2.9, 0) (same d_NO = 2.90 Å!), C at (0, 4.1, 0) -> theta < 90, zero H-bond
    let st_bent = make_hb_pair(Point3::new(0.0, 2.9, 0.0), Point3::new(0.0, 4.1, 0.0));

    let e_lin = interaction_energy(&st_lin, &ff, &opts);
    let e_bent = interaction_energy(&st_bent, &ff, &opts);
    let hb_lin = e_lin.evoef2.as_ref().unwrap().hb_bb_bb;
    let hb_bent = e_bent.evoef2.as_ref().unwrap().hb_bb_bb;
    assert!(hb_lin < -2.0, "expected strong linear bb-bb H-bond, got {hb_lin}");
    assert!(hb_bent.abs() < 1e-6, "expected zero H-bond when perpendicular, got {hb_bent}");
    assert!(e_lin.total < e_bent.total);

    // 2. Clashing vs spaced D2 bundle + interaction_energy omits reference & intraR
    let make_d2 = |bundle_radius: f64| {
        let spec = BundleSpec {
            symmetry: Symmetry::Dn(2),
            keep_gly: false,
            pack: false,
            helices: vec![HelixPlacementParams {
                sequence: "AaAaAaAaAaAaAaA".to_string(),
                bundle_radius,
                pitch: Some(140.0),
                ..Default::default()
            }],
        };
        let b = build_bundle(&spec).unwrap();
        ScoredStructure::from_bundle(&b)
    };
    let clash_rep = evaluate_bundle(&make_d2(5.0), &ff, &opts);
    let spaced_rep = evaluate_bundle(&make_d2(8.0), &ff, &opts);
    let far_rep = evaluate_bundle(&make_d2(22.0), &ff, &opts);

    assert!(clash_rep.interaction.evoef2.as_ref().unwrap().vdw_rep > 100.0);
    assert!(spaced_rep.interaction.total < clash_rep.interaction.total);
    assert_eq!(spaced_rep.interaction.evoef2.as_ref().unwrap().reference, 0.0);
    assert!(far_rep.interaction.total.abs() < 1e-12);
    assert!(spaced_rep.internal.evoef2.as_ref().unwrap().reference != 0.0);

    // 3. Buried hydrophobic SASA works via ForceField::is_hydrophobic_atom
    let sasa_close = compute_buried_sasa(&make_d2(5.8), &ff, 1.4, 92);
    let sasa_far = compute_buried_sasa(&make_d2(22.0), &ff, 1.4, 92);
    assert!(sasa_close.buried_sc_hydro_per_chain > 40.0);
    assert!(sasa_far.buried_sc_hydro_per_chain < 1e-6);

    // 4. Buried polar atom pays positive desolv_polar penalty
    assert!(spaced_rep.internal.evoef2.as_ref().unwrap().desolv_polar > 0.0);
}

#[test]
fn direct_residue_pair_matches_filtered_internal_interactions_and_evoef1_differs() {
    let ff2 = EvoEf2ForceField::evoef2().unwrap();
    let ff1 = EvoEf2ForceField::evoef1().unwrap();
    let opts = EnergyOptions {
        include_interactions: true,
        ..EnergyOptions::standard()
    };
    let seq = Sequence::parse("Ac-AaAaAaAaAaAa-NH2").unwrap();
    let chain = build_beta_helix(&seq, &HelixParams::beta_6_3(), 'A').unwrap();
    let st = ScoredStructure::from_chain(&chain);

    let full2 = internal_energy(&st, &ff2, &opts);
    let full1 = internal_energy(&st, &ff1, &opts);
    assert!((full2.total - full1.total).abs() > 1.0);

    for &(a, b) in &[(3_i32, 9_i32), (3, 4), (4, 3)] {
        let lo = a.min(b);
        let hi = a.max(b);
        let expected: f64 = full2
            .interactions
            .iter()
            .filter(|x| x.seq_id_a == lo && x.seq_id_b == hi)
            .map(|x| x.steric + x.desolvation + x.charge)
            .sum();
        let direct = direct_residue_pair_energy(&st, &ff2, 'A', a, b, false, &opts);
        assert_eq!(direct.evoef2.as_ref().unwrap().reference, 0.0);
        assert!(
            (direct.total - expected).abs() < 1e-10,
            "pair ({a},{b}) mismatch: {} vs {expected}",
            direct.total
        );
    }

    // Custom EvoEf2Options linear_clash_ramp toggle works cleanly
    let ff2_ramp = EvoEf2ForceField::from_json_str(
        include_str!("../resources/evoef2_2020.json"),
        EvoEf2WeightSet::EvoEf2,
    )
    .unwrap()
    .with_options(EvoEf2Options {
        linear_clash_ramp: true,
        include_reference: true,
    });
    assert!(internal_energy(&st, &ff2_ramp, &opts).total.is_finite());
}

#[test]
fn workflows_and_surrogate_cache_work_with_evoef2_when_daspr_available() {
    let daspr_cfg = DasprConfig::default();
    if resolve_daspr_available(&daspr_cfg).is_err() {
        // Environment without dun2010_mirror.bin / dASPR binary: skip packing-dependent smoke test.
        return;
    }

    let ff2 = EvoEf2ForceField::evoef2().unwrap();
    let opts = EnergyOptions::standard();

    // 1. Optimize bundle smoke test
    let opt_spec = OptimizeSpec {
        symmetry: Symmetry::Dn(2),
        keep_gly: false,
        objective: OptObjective::Internal,
        de: DeConfig {
            pop_size: 8,
            generations: 3,
            seed: 42,
            ..DeConfig::default()
        },
        helices: vec![OptHelixSpec {
            sequence: "VGAlAvVvWlWlWlW".to_string(),
            bundle_radius: ParamValue::dynamic(9.5, 2.0),
            pitch: Some(ParamValue::fixed(140.0)),
            phi_c_alpha_deg: ParamValue::dynamic(0.0, 45.0),
            ..OptHelixSpec::default()
        }],
        ..OptimizeSpec::default()
    };
    let opt_res = optimize_bundle(&opt_spec, &ff2, &opts, &daspr_cfg).unwrap();
    assert!(opt_res.best_energy.internal.total.is_finite());
    assert!(opt_res.best_energy.internal.evoef2.is_some());

    // 2. Pair probing + design_sequences + separate FF cache smoke test
    let probe_cfg = ProbeConfig {
        anchor: AnchorParity::Both,
        residues: Some(vec![
            CanonicalResidue::Ala,
            CanonicalResidue::Ser,
            CanonicalResidue::Asp,
            CanonicalResidue::Lys,
        ]),
        offsets: vec![1, 6],
        ..ProbeConfig::default()
    };
    let rep = probe_pair_interactions(&probe_cfg, &ff2, &opts, &daspr_cfg).unwrap();
    assert_eq!(rep.force_field, "evoef2");
    assert!(!rep.rows.is_empty());

    let tmp_cache = std::env::temp_dir().join(format!(
        "bhb_test_evoef2_surr_{}.csv",
        std::process::id()
    ));
    let _ = fs::remove_file(&tmp_cache);
    fs::write(&tmp_cache, rep.to_csv()).unwrap();
    let surr = load_or_build_surrogate(
        &tmp_cache,
        &HelixParams::beta_6_3(),
        &ff2,
        &opts,
        &daspr_cfg,
        None,
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_cache);

    let d_cfg = DesignConfig {
        length: 18,
        sa_restarts: 2,
        sa_steps: 200,
        top_k_3d: 3,
        seed: 42,
        ..DesignConfig::default()
    };
    let d_rep = design_sequences(&d_cfg, Some(&surr), &ff2, &opts, &daspr_cfg).unwrap();
    assert_eq!(d_rep.force_field, "evoef2");
    assert!(!d_rep.candidates.is_empty());

    // Ensure unused imports in non-dASPR test configs remain used
    let _: PathBuf = PathBuf::from(".");
    let _ = pack_chain_to_structure;
}
