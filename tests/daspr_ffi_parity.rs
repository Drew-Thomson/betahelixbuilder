//! Parity, 0-variable-site safety, memory stability, and multi-thread stress tests
//! comparing Tier 2 in-process `dASPR` C++ FFI against external `dASPR` subprocess.

use std::path::PathBuf;
use std::time::Instant;

use betahelixbuilder::{
    BudeForceField, BundleSpec, DasprBackend, DasprConfig, EnergyOptions, HelixParams,
    HelixPlacementParams, Orientation, ScoredStructure, Sequence, Symmetry, TwistMode,
    build_beta_helix, build_bundle, bundle_target_sequences, evaluate_bundle, internal_energy,
    pack_bundle, pack_bundle_to_structure, pack_chain, pack_chain_to_structure,
};
use rayon::prelude::*;

fn test_configs() -> Option<(DasprConfig, DasprConfig)> {
    let rotlib = PathBuf::from("/home/drew/dASPR/dun2010_mirror.bin");
    let bin = PathBuf::from("/home/drew/dASPR/dASPR");
    if !rotlib.is_file() || !bin.is_file() {
        return None;
    }
    let ffi = DasprConfig {
        daspr_bin: None,
        rotlib_path: Some(rotlib.clone()),
        backend: DasprBackend::EmbeddedFfi,
        scratch_dir: None,
    };
    let sub = DasprConfig {
        daspr_bin: Some(bin),
        rotlib_path: Some(rotlib),
        backend: DasprBackend::Subprocess,
        scratch_dir: None,
    };
    Some((ffi, sub))
}

#[test]
#[ignore = "requires /home/drew/dASPR/dun2010_mirror.bin outside sandbox"]
fn ffi_matches_subprocess_energies_and_handles_zero_variable_sites() {
    let Some((ffi_cfg, sub_cfg)) = test_configs() else {
        panic!("expected /home/drew/dASPR/dun2010_mirror.bin and dASPR");
    };
    let ff = BudeForceField::bude_2016v1().unwrap();
    let opts = EnergyOptions::standard();

    // Variable-site sequences safe against upstream unpatched dASPR binary (no within-turn T-t or 0 variable sites)
    let seqs = [
        "Ac-QlKtWnQdIeKlSrYqVtDeNkWlQsTvKa-NH2",
        "Ac-pGlAaVvWwYyDdEeKkRrHhSsNnQq-NH2",
        "VGAlAvVvWlWlWlW", // uncapped with OXT
    ];

    for raw in seqs {
        let seq = Sequence::parse(raw).unwrap();
        let mut bb = build_beta_helix(&seq.as_poly_ala(true), &HelixParams::beta_6_3(), 'A').unwrap();
        for r in &mut bb.residues {
            for p in [&mut r.n, &mut r.ca, &mut r.c, &mut r.o] {
                p.x = (p.x * 1000.0).round() / 1000.0;
                p.y = (p.y * 1000.0).round() / 1000.0;
                p.z = (p.z * 1000.0).round() / 1000.0;
            }
        }

        let st_ffi = pack_chain_to_structure(&bb, &seq, &ffi_cfg).unwrap();
        let e_ffi = internal_energy(&st_ffi, &ff, &opts).total;

        let pdb_sub = pack_chain(&bb, &seq, &sub_cfg).unwrap();
        let st_sub = ScoredStructure::from_pdb_str(&pdb_sub).unwrap();
        let e_sub = internal_energy(&st_sub, &ff, &opts).total;

        let pdb_ffi = pack_chain(&bb, &seq, &ffi_cfg).unwrap();
        let st_ffi_roundtrip = ScoredStructure::from_pdb_str(&pdb_ffi).unwrap();
        let e_ffi_rt = internal_energy(&st_ffi_roundtrip, &ff, &opts).total;

        let diff_rt = (e_ffi_rt - e_sub).abs();
        println!(
            "  '{raw}': e_ffi={e_ffi:.6}, e_ffi_rt={e_ffi_rt:.6}, e_sub={e_sub:.6}, diff_rt={diff_rt:.6}"
        );
        assert!(
            diff_rt < 1e-3,
            "FFI vs subprocess PDB roundtrip mismatch for '{raw}': ffi_rt={e_ffi_rt:.6}, sub={e_sub:.6}, diff_rt={diff_rt:.6}"
        );
        assert!(
            (e_ffi - e_ffi_rt).abs() < 0.05,
            "FFI unrounded vs %8.3f PDB roundtrip mismatch for '{raw}': {e_ffi} vs {e_ffi_rt}"
        );
    }

    // Embedded FFI must also safely handle adjacent T-t (upstream bug fixed in vendor) and 0 variable sites
    for raw in [
        "Ac-pGlAaVvWwYyDdEeKkRrHhSsTtNnQq-NH2",
        "Ac-AaAaAaAaAaAaAaAaAaAaAaAaAaAaAa-NH2",
        "Ac-GGGGGGGGGGGGGGGGGGGGGGGGGGGGGG-NH2",
    ] {
        let seq = Sequence::parse(raw).unwrap();
        let bb = build_beta_helix(&seq.as_poly_ala(true), &HelixParams::beta_6_3(), 'A').unwrap();
        let st_ffi = pack_chain_to_structure(&bb, &seq, &ffi_cfg).unwrap();
        let e_ffi = internal_energy(&st_ffi, &ff, &opts).total;
        assert!(e_ffi.is_finite(), "expected finite FFI energy for '{raw}', got {e_ffi}");
        assert!(
            !st_ffi.chains.is_empty() && !st_ffi.chains[0].residues.is_empty(),
            "expected packed residues for '{raw}'"
        );
    }

    // Multi-chain bundle parity: D2 gramicidin + C6 hexamer
    for (sym, r, pitch, seq_s) in [
        (Symmetry::Dn(2), 9.0, -140.0, "VGAlAvVvWlWlWlW"),
        (
            Symmetry::Cn(6),
            11.5,
            -220.0,
            "Ac-AqIdQeKlWtSeAqIdQeKlWtSeAqIdQe-NH2",
        ),
    ] {
        let spec = BundleSpec {
            symmetry: sym,
            keep_gly: true,
            pack: true,
            helices: vec![HelixPlacementParams {
                sequence: seq_s.to_string(),
                bundle_radius: r,
                pitch: Some(pitch),
                phi_c_alpha_deg: 25.0,
                twist_mode: TwistMode::UncoupledLabFrame,
                orientation: Orientation::Parallel,
                minor_params: HelixParams::beta_6_3(),
                ..Default::default()
            }],
        };
        let mut bundle = build_bundle(&spec).unwrap();
        // Snap N/CA/C/O inputs to 0.001 A so both FFI and subprocess (%8.3f PDB) see identical input geometry
        for ch in &mut bundle.chains {
            for r in &mut ch.residues {
                for p in [&mut r.n, &mut r.ca, &mut r.c, &mut r.o] {
                    p.x = (p.x * 1000.0).round() / 1000.0;
                    p.y = (p.y * 1000.0).round() / 1000.0;
                    p.z = (p.z * 1000.0).round() / 1000.0;
                }
            }
        }
        let seqs = bundle_target_sequences(&spec).unwrap();

        let st_ffi = pack_bundle_to_structure(&bundle, &seqs, &ffi_cfg).unwrap();
        let e_ffi = evaluate_bundle(&st_ffi, &ff, &opts).internal.total;

        let pdb_ffi = pack_bundle(&bundle, &seqs, &ffi_cfg).unwrap();
        let st_ffi_rt = ScoredStructure::from_pdb_str(&pdb_ffi).unwrap();
        let e_ffi_rt = evaluate_bundle(&st_ffi_rt, &ff, &opts).internal.total;

        let pdb_sub = pack_bundle(&bundle, &seqs, &sub_cfg).unwrap();
        let st_sub = ScoredStructure::from_pdb_str(&pdb_sub).unwrap();
        let e_sub = evaluate_bundle(&st_sub, &ff, &opts).internal.total;

        let diff = (e_ffi - e_sub).abs();
        let diff_rt = (e_ffi_rt - e_sub).abs();
        println!("  bundle {sym:?}: e_ffi={e_ffi:.6}, e_ffi_rt={e_ffi_rt:.6}, e_sub={e_sub:.6}, diff={diff:.6}, diff_rt={diff_rt:.6}");
        assert!(
            diff_rt < 1e-3,
            "bundle {sym:?} parity mismatch: ffi_rt={e_ffi_rt:.6}, sub={e_sub:.6}, diff_rt={diff_rt:.6}"
        );
    }
}

#[test]
#[ignore = "requires /home/drew/dASPR/dun2010_mirror.bin outside sandbox"]
fn ffi_parallel_stress_and_speedup_benchmark() {
    let Some((ffi_cfg, sub_cfg)) = test_configs() else {
        panic!("expected /home/drew/dASPR/dun2010_mirror.bin and dASPR");
    };
    let ff = BudeForceField::bude_2016v1().unwrap();
    let opts = EnergyOptions::standard();

    let seq = Sequence::parse("Ac-QlKtWnQdIeKlSrYqVtDeNkWlQsTvKa-NH2").unwrap();
    let bb = build_beta_helix(&seq.as_poly_ala(true), &HelixParams::beta_6_3(), 'A').unwrap();
    let ref_e = internal_energy(&pack_chain_to_structure(&bb, &seq, &ffi_cfg).unwrap(), &ff, &opts).total;

    // 400 concurrent packs across Rayon threads must all yield identical deterministic energy.
    let t0 = Instant::now();
    let energies: Vec<f64> = (0..400)
        .into_par_iter()
        .map(|_| {
            let st = pack_chain_to_structure(&bb, &seq, &ffi_cfg).unwrap();
            internal_energy(&st, &ff, &opts).total
        })
        .collect();
    let dt_ffi = t0.elapsed().as_secs_f64();
    for e in energies {
        assert!((e - ref_e).abs() < 1e-9, "non-deterministic FFI energy: {e} vs {ref_e}");
    }

    let t1 = Instant::now();
    let _sub_e: Vec<f64> = (0..40)
        .into_par_iter()
        .map(|_| {
            let st = pack_chain_to_structure(&bb, &seq, &sub_cfg).unwrap();
            internal_energy(&st, &ff, &opts).total
        })
        .collect();
    let dt_sub = t1.elapsed().as_secs_f64();
    let per_call_ffi_ms = dt_ffi * 1000.0 / 400.0;
    let per_call_sub_ms = dt_sub * 1000.0 / 40.0;
    let speedup = per_call_sub_ms / per_call_ffi_ms;
    println!(
        "Monomer 30-mer throughput: FFI={per_call_ffi_ms:.3} ms/call, Subprocess={per_call_sub_ms:.3} ms/call, speedup={speedup:.2}x"
    );
    assert!(
        per_call_ffi_ms < per_call_sub_ms,
        "expected FFI faster than subprocess on monomer, got FFI={per_call_ffi_ms:.3}ms vs sub={per_call_sub_ms:.3}ms"
    );

    // 6-chain C6 hexamer bundle benchmark (180 residues)
    let c6_spec = BundleSpec {
        symmetry: Symmetry::Cn(6),
        keep_gly: true,
        pack: true,
        helices: vec![HelixPlacementParams {
            sequence: "Ac-AqIdQeKlWtSeAqIdQeKlWtSeAqIdQe-NH2".to_string(),
            bundle_radius: 11.5,
            pitch: Some(-220.0),
            phi_c_alpha_deg: 25.0,
            twist_mode: TwistMode::UncoupledLabFrame,
            orientation: Orientation::Parallel,
            minor_params: HelixParams::beta_6_3(),
            ..Default::default()
        }],
    };
    let c6_bundle = build_bundle(&c6_spec).unwrap();
    let c6_seqs = bundle_target_sequences(&c6_spec).unwrap();

    let t2 = Instant::now();
    let _c6_ffi: Vec<f64> = (0..60)
        .into_par_iter()
        .map(|_| {
            let st = pack_bundle_to_structure(&c6_bundle, &c6_seqs, &ffi_cfg).unwrap();
            evaluate_bundle(&st, &ff, &opts).internal.total
        })
        .collect();
    let dt_c6_ffi = t2.elapsed().as_secs_f64();

    let t3 = Instant::now();
    let _c6_sub: Vec<f64> = (0..20)
        .into_par_iter()
        .map(|_| {
            let st = pack_bundle_to_structure(&c6_bundle, &c6_seqs, &sub_cfg).unwrap();
            evaluate_bundle(&st, &ff, &opts).internal.total
        })
        .collect();
    let dt_c6_sub = t3.elapsed().as_secs_f64();
    let c6_ffi_ms = dt_c6_ffi * 1000.0 / 60.0;
    let c6_sub_ms = dt_c6_sub * 1000.0 / 20.0;
    println!(
        "C6 180-res bundle throughput: FFI={c6_ffi_ms:.3} ms/call, Subprocess={c6_sub_ms:.3} ms/call, speedup={:.2}x",
        c6_sub_ms / c6_ffi_ms
    );
    assert!(
        c6_ffi_ms < c6_sub_ms,
        "expected FFI faster than subprocess on C6 bundle, got FFI={c6_ffi_ms:.3}ms vs sub={c6_sub_ms:.3}ms"
    );
}

#[test]
#[ignore = "requires /home/drew/dASPR/dun2010_mirror.bin outside sandbox"]
fn ffi_handles_tightly_clashing_high_energy_bundles_without_crashing() {
    let rotlib = PathBuf::from("/home/drew/dASPR/dun2010_mirror.bin");
    if !rotlib.is_file() {
        panic!("expected /home/drew/dASPR/dun2010_mirror.bin");
    }
    let ffi_cfg = DasprConfig {
        daspr_bin: None,
        rotlib_path: Some(rotlib),
        backend: DasprBackend::EmbeddedFfi,
        scratch_dir: None,
    };
    let ff = BudeForceField::bude_2016v1().unwrap();
    let opts = EnergyOptions::standard();

    // Bulky polar/aromatic/charged sequences packed at tight radii so eTableSelf > 999
    // triggers DEE elimination, GraphEdgeDecomposition, and TreeDecomposition branches.
    let cases = [
        (
            Symmetry::Cn(6),
            9.0_f64,
            -140.0_f64,
            "Ac-RwKyQeHdWnKyQeHdRwKyQeHdWnKyQe-NH2",
        ),
        (
            Symmetry::Cn(7),
            10.0_f64,
            -320.0_f64,
            "Ac-WrYkDeQhNrYkDeQhWrYkDeQhNrYkDe-NH2",
        ),
        (
            Symmetry::Cn(8),
            12.0_f64,
            260.0_f64,
            "Ac-QwErTyHnKdQwErTyHnKdQwErTyHnKd-NH2",
        ),
    ];

    let jobs: Vec<_> = cases
        .iter()
        .flat_map(|&(sym, r, pitch, seq_s)| {
            [0.0_f64, 90.0_f64, 180.0_f64]
                .into_iter()
                .map(move |phi| (sym, r, pitch, phi, seq_s))
        })
        .collect();

    let results: Vec<f64> = jobs
        .into_par_iter()
        .map(|(sym, r, pitch, phi, seq_s)| {
            let spec = BundleSpec {
                symmetry: sym,
                keep_gly: true,
                pack: true,
                helices: vec![HelixPlacementParams {
                    sequence: seq_s.to_string(),
                    bundle_radius: r,
                    pitch: Some(pitch),
                    phi_c_alpha_deg: phi,
                    twist_mode: TwistMode::UncoupledLabFrame,
                    orientation: Orientation::Parallel,
                    minor_params: HelixParams::beta_6_3(),
                    ..Default::default()
                }],
            };
            let bundle = build_bundle(&spec).unwrap();
            let seqs = bundle_target_sequences(&spec).unwrap();
            let st = pack_bundle_to_structure(&bundle, &seqs, &ffi_cfg)
                .expect("clashing bundle FFI pack should not fail");
            assert_eq!(st.chains.len(), bundle.chains.len());
            for ch in &st.chains {
                assert!(!ch.residues.is_empty());
                for res in &ch.residues {
                    assert!(!res.atoms.is_empty());
                }
            }
            evaluate_bundle(&st, &ff, &opts).internal.total
        })
        .collect();

    for e in results {
        assert!(e.is_finite(), "expected finite energy for clashing bundle, got {e}");
    }
}
