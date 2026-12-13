use betahelixbuilder::{
    BundleSpec, DeConfig, HelixParams, HelixPlacementParams, OptimizeSpec, Orientation,
    ParamDescriptor, Symmetry, TwistMode, build_bundle, differential_evolution,
};

#[test]
fn optimize_spec_defaults_enable_clash_gate_and_early_stopping() {
    let spec = OptimizeSpec::default();
    assert_eq!(spec.min_ca_clash_cutoff, Some(3.6));
    assert_eq!(DeConfig::default().early_stop_patience, None);

    // YAML roundtrip preserves clash cutoff and early stop patience
    let yaml = r#"
symmetry: "c6"
min_ca_clash_cutoff: 3.6
de:
  pop_size: 8
  generations: 10
  early_stop_patience: 3
helices:
  - sequence: "Ac-AaAaAaAaAaAaAaAaAaAaAaAaAaAaAa-NH2"
    bundle_radius:
      mean: 13.0
      half_range: 3.0
"#;
    let parsed: OptimizeSpec = serde_yml::from_str(yaml).unwrap();
    assert_eq!(parsed.min_ca_clash_cutoff, Some(3.6));
    assert_eq!(parsed.de.early_stop_patience, Some(3));
}

#[test]
fn min_interchain_ca_distance_detects_clashes_and_de_stops_early_on_flat_landscape() {
    let make_bundle = |r: f64| {
        let spec = BundleSpec {
            symmetry: Symmetry::Cn(6),
            keep_gly: true,
            pack: false,
            helices: vec![HelixPlacementParams {
                sequence: "Ac-AaAaAaAaAaAaAaAaAaAaAaAaAaAaAa-NH2".to_string(),
                bundle_radius: r,
                pitch: Some(-180.0),
                phi_c_alpha_deg: 0.0,
                azimuth_deg: None,
                z_offset: 0.0,
                orientation: Orientation::Parallel,
                twist_mode: TwistMode::UncoupledLabFrame,
                minor_params: HelixParams::beta_6_3(),
                chain_id: None,
            }],
        };
        build_bundle(&spec).unwrap()
    };

    let clashed = make_bundle(4.0);
    let spaced = make_bundle(14.5);
    assert!(clashed.min_interchain_ca_distance().unwrap() < 3.6);
    assert!(spaced.min_interchain_ca_distance().unwrap() > 3.6);

    // DE with early_stop_patience=2 terminates well before generation 40 on constant objective
    let params = vec![ParamDescriptor {
        label: "x".to_string(),
        mean: 0.0,
        half_range: 1.0,
    }];
    let de = DeConfig {
        pop_size: 8,
        generations: 40,
        seed: 42,
        early_stop_patience: Some(2),
        early_stop_tol: 1e-4,
        store_history: false,
        ..DeConfig::default()
    };
    let res = differential_evolution(1, &params, &de, |_| 1.0).unwrap();
    assert!(
        res.logbook.len() < 10,
        "expected early stop before 10 gens, ran {}",
        res.logbook.len()
    );
}
