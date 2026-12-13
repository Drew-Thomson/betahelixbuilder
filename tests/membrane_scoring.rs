use betahelixbuilder::{
    BudeForceField, BundleSpec, Chirality, EnergyOptions, HelixParams, HelixPlacementParams,
    MembraneParams, Orientation, ScoredStructure, Symmetry, TwistMode, build_bundle,
    canonical_residue_from_pdb_code, compute_membrane_sasa_and_solvation, core_fraction,
    evaluate_membrane_bundle, interface_weight, measure_axial_pore_profile, transfer_dg_core,
    transfer_dg_interface,
};

#[test]
fn depth_weights_and_enantiomer_transfer_scales_match_biophysics() {
    let mp = MembraneParams::default();
    let f_center = core_fraction(0.0, &mp);
    let f_edge = core_fraction(15.0, &mp);
    let f_water = core_fraction(26.0, &mp);
    assert!(f_center > 0.99, "expected core_fraction(0) > 0.99, got {f_center}");
    assert!((f_edge - 0.5).abs() < 0.05, "expected ~0.5 at edge z0, got {f_edge}");
    assert!(f_water < 0.01, "expected <0.01 in bulk water, got {f_water}");

    let w_belt = interface_weight(16.5, &mp);
    let w_center = interface_weight(0.0, &mp);
    assert!(w_belt > 0.95 && w_center < 1e-4);

    // Every L and D PDB code maps symmetrically to the same transfer free energy
    let pairs = [
        ("ALA", "DAL"),
        ("LEU", "DLE"),
        ("TRP", "DTR"),
        ("TYR", "DTY"),
        ("ASN", "DSG"),
        ("ASP", "DAS"),
        ("PHE", "DPN"),
        ("LYS", "DLY"),
    ];
    for (l_code, d_code) in pairs {
        assert_eq!(
            canonical_residue_from_pdb_code(l_code),
            canonical_residue_from_pdb_code(d_code)
        );
        assert!((transfer_dg_core(l_code) - transfer_dg_core(d_code)).abs() < 1e-12);
        assert!((transfer_dg_interface(l_code) - transfer_dg_interface(d_code)).abs() < 1e-12);
    }
    assert!(transfer_dg_core("LEU") < -1.5);
    assert!(transfer_dg_core("LYS") > 4.0);
    assert!(transfer_dg_interface("TRP") < -1.5);
    assert_eq!(Chirality::L, Chirality::L);
}

#[test]
fn radial_sasa_conserves_area_and_favors_hydrophobic_tm_pore_over_polar_exterior() {
    let ff = BudeForceField::bude_2016v1().unwrap();
    let opts = EnergyOptions::standard();
    let mp = MembraneParams::default();

    // 42-res sequences built cleanly on poly-DL-Ala-compatible template
    // Orient (b, c) pore residues inward using MembraneLayout so only (e, f) lipid face touches acyl core
    let params = HelixParams::beta_6_3();
    let phi_pore = betahelixbuilder::MembraneLayout::build(42, &params)
        .unwrap()
        .phi_pore_inward_deg(&params);
    // Turn indices: [0=belt(Trp/Tyr), 1..5=core(Phe/Leu), 6=belt(Trp/Tyr)]
    let seq_hydro = "Ac-AsSaWwAsSaFlAsSaFlAsSaFlAsSaFlAsSaFlAsSaYy-NH2";
    let seq_polar = "Ac-AsSaKkAsSaEeAsSaKkAsSaEeAsSaKkAsSaEeAsSaKk-NH2";

    let build_c6_st = |seq: &str, sym: Symmetry, r: f64| -> ScoredStructure {
        let parsed = betahelixbuilder::Sequence::parse(seq).unwrap();
        let spec = BundleSpec {
            symmetry: sym,
            keep_gly: true,
            pack: false,
            helices: vec![HelixPlacementParams {
                sequence: seq.to_string(),
                bundle_radius: r,
                pitch: Some(-220.0),
                phi_c_alpha_deg: phi_pore,
                azimuth_deg: None,
                z_offset: 0.0,
                orientation: Orientation::Parallel,
                twist_mode: TwistMode::UncoupledLabFrame,
                minor_params: params.clone(),
                chain_id: None,
            }],
        };
        let bundle = build_bundle(&spec).unwrap();
        let mut st = ScoredStructure::from_bundle(&bundle);
        // Apply target residue names so membrane transfer free energies evaluate without needing external dASPR
        for ch in &mut st.chains {
            let mut idx = 0usize;
            for res in &mut ch.residues {
                if res.seq_id <= 0 || res.res_name == "ACE" || res.res_name == "NH2" {
                    continue;
                }
                if let Some(r_spec) = parsed.residues.get(idx) {
                    res.res_name = r_spec.residue.pdb_code(r_spec.chirality).to_string();
                }
                idx += 1;
            }
        }
        st
    };

    let c6_hydro = build_c6_st(seq_hydro, Symmetry::Cn(6), 14.5);
    let c6_polar = build_c6_st(seq_polar, Symmetry::Cn(6), 14.5);
    let c2_hydro = build_c6_st(seq_hydro, Symmetry::Cn(2), 7.5);

    let (sasa, _) = compute_membrane_sasa_and_solvation(&c6_hydro, &mp);
    let sum_parts = sasa.buried_interface_sasa
        + sasa.lipid_exposed_sasa
        + sasa.lumen_exposed_sasa
        + sasa.aqueous_cap_sasa;
    let rel_err = (sum_parts - sasa.isolated_total_sasa).abs() / sasa.isolated_total_sasa.max(1.0);
    assert!(
        rel_err < 1e-6,
        "SASA partition must conserve isolated SASA: sum={sum_parts} vs iso={}",
        sasa.isolated_total_sasa
    );
    assert!(
        sasa.lumen_exposed_sasa > 50.0,
        "C6 hexamer must have hydrated central lumen SASA, got {}",
        sasa.lumen_exposed_sasa
    );

    let (sasa_c2, _) = compute_membrane_sasa_and_solvation(&c2_hydro, &mp);
    assert_eq!(sasa_c2.lumen_exposed_sasa, 0.0, "C2 dimer has no enclosed lumen");

    let (min_d6, mean_d6, slices6) = measure_axial_pore_profile(&c6_hydro, &mp);
    let (min_d2, _, _) = measure_axial_pore_profile(&c2_hydro, &mp);
    assert!(!slices6.is_empty());
    assert!(
        min_d6 > min_d2 + 8.0 && min_d6 > 10.0 && mean_d6 >= min_d6,
        "C6 pore ({min_d6:.2} Å) should far exceed C2 ({min_d2:.2} Å)"
    );

    let rep_hydro = evaluate_membrane_bundle(&c6_hydro, &ff, &opts, &mp);
    let rep_polar = evaluate_membrane_bundle(&c6_polar, &ff, &opts, &mp);
    assert!(
        rep_hydro.dg_insertion_est < rep_polar.dg_insertion_est - 10.0,
        "hydrophobic TM helix ({:.2}) must beat polar/charged exterior ({:.2})",
        rep_hydro.dg_insertion_est,
        rep_polar.dg_insertion_est
    );
}
