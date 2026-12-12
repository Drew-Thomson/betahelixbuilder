//! Verifies that the triad stability objective rewards interface *quality*, not residue size.
//!
//! The concern this guards against: tryptophan contributes 10 side-chain heavy atoms against
//! alanine's 1, so any extensive energy term (raw `dE_assoc`, raw `E_inter`, raw buried SASA)
//! credits a Trp-rich design simply for being larger. Every ranking term is therefore divided by
//! the per-chain side-chain heavy-atom count, or expressed as a dimensionless buried fraction.

use betahelixbuilder::{
    ActiveForceField, BundleSpec, CanonicalResidue, ForceFieldKind, HelixParams,
    HelixPlacementParams, Orientation, ScoredStructure, StabilityWeights, Symmetry, TwistMode,
    build_bundle, compute_buried_sasa, sequence_sc_heavy_atoms, triad_stability_score,
};

/// Per-residue side-chain heavy-atom counts must match hand counts across the size range.
#[test]
fn sidechain_heavy_atom_counts_match_hand_counts() {
    let cases = [
        (CanonicalResidue::Gly, 0),
        (CanonicalResidue::Ala, 1),
        (CanonicalResidue::Ser, 2),
        (CanonicalResidue::Val, 3),
        (CanonicalResidue::Leu, 4),
        (CanonicalResidue::Lys, 5),
        (CanonicalResidue::His, 6),
        (CanonicalResidue::Phe, 7),
        (CanonicalResidue::Tyr, 8),
        (CanonicalResidue::Trp, 10),
    ];
    for (res, expected) in cases {
        assert_eq!(
            res.sidechain_heavy_atom_count(),
            expected,
            "{res:?} side-chain heavy atom count"
        );
    }
    // The normaliser that actually drives ranking is the per-chain sum.
    assert!(
        CanonicalResidue::Trp.sidechain_heavy_atom_count()
            == 10 * CanonicalResidue::Ala.sidechain_heavy_atom_count(),
        "Trp is a 10x size outlier against Ala; this is exactly the bias being normalised away"
    );
}

/// The structural counter from `compute_buried_sasa` must agree with the residue count on a
/// poly-alanine bundle, where every residue contributes exactly one side-chain heavy atom (CB).
#[test]
fn structural_sidechain_atom_count_matches_poly_alanine_residue_count() {
    let Ok(ff) = ActiveForceField::load(ForceFieldKind::Bude, None) else {
        eprintln!("skipping: BUDE force field unavailable");
        return;
    };
    let params = HelixParams::beta_6_3();
    let n_core = 24usize;
    let seq: String = format!("Ac-{}-NH2", "Aa".repeat(n_core / 2));

    let spec = BundleSpec {
        symmetry: Symmetry::Cn(3),
        keep_gly: true,
        pack: false,
        helices: vec![HelixPlacementParams {
            sequence: seq.clone(),
            bundle_radius: 9.5,
            pitch: Some(-220.0),
            phi_c_alpha_deg: 0.0,
            azimuth_deg: None,
            z_offset: 0.0,
            orientation: Orientation::Parallel,
            twist_mode: TwistMode::UncoupledLabFrame,
            minor_params: params,
            chain_id: None,
        }],
    };
    let bundle = build_bundle(&spec).expect("poly-Ala C3 bundle builds");
    let st = ScoredStructure::from_bundle(&bundle);
    let sasa = compute_buried_sasa(&st, &ff, 1.4, 92);

    assert_eq!(
        sasa.sc_heavy_atoms_per_chain, n_core as f64,
        "poly-Ala: one CB per non-cap residue, caps excluded"
    );
    // And the sequence-derived normaliser used for ranking agrees.
    let ala_idx = betahelixbuilder::probe::CHEM_GROUP_ORDER
        .iter()
        .position(|&r| r == CanonicalResidue::Ala)
        .unwrap();
    assert_eq!(
        sequence_sc_heavy_atoms(&vec![ala_idx; n_core]),
        n_core as f64
    );
}

/// A larger interface with a larger *raw* interaction energy must not outrank a smaller,
/// better-complemented one. Figures are taken from the observed `water_trimer_tetramer`
/// screen distributions (dE_assoc/chain spans roughly -170..+14, 63..142 side-chain atoms).
#[test]
fn raw_energy_favours_the_bulky_interface_but_the_normalised_score_does_not() {
    let w = StabilityWeights::default();

    // A 4xTrp design: ~40% more side-chain atoms, proportionally larger raw energies, but a
    // *worse* buried hydrophobic fraction - the aromatics are big, not well packed.
    let (bulky_de, bulky_inter, bulky_frac, bulky_atoms) = (-84.0, -70.0, 0.28, 140.0);
    // A compact aliphatic design: weaker raw numbers, tighter packing per atom.
    let (compact_de, compact_inter, compact_frac, compact_atoms) = (-62.0, -52.0, 0.45, 100.0);

    assert!(
        bulky_de < compact_de && bulky_inter < compact_inter,
        "precondition: on raw per-chain energies the bulky design wins on both terms"
    );

    let bulky = triad_stability_score(bulky_de, bulky_inter, bulky_frac, 12.0, bulky_atoms, &w);
    let compact = triad_stability_score(
        compact_de,
        compact_inter,
        compact_frac,
        12.0,
        compact_atoms,
        &w,
    );
    assert!(
        compact < bulky,
        "normalised score must prefer the better-packed design \
         (compact={compact:.4}, bulky={bulky:.4})"
    );
}

/// Conversely, a genuinely better-packed Trp interface *should* still win: normalisation removes
/// the size advantage, it does not penalise tryptophan.
#[test]
fn a_genuinely_well_packed_trp_interface_still_wins() {
    let w = StabilityWeights::default();
    // Same atom count as above, but now the Trp design buries its hydrophobic surface well and
    // its per-atom energy is genuinely better.
    let good_trp = triad_stability_score(-118.0, -98.0, 0.52, 12.0, 140.0, &w);
    let compact = triad_stability_score(-62.0, -52.0, 0.45, 12.0, 100.0, &w);
    assert!(
        good_trp < compact,
        "a Trp interface that is better per atom must still rank first \
         (trp={good_trp:.4}, compact={compact:.4})"
    );
}

/// Degenerate inputs must sort last rather than poison the comparator with NaN.
#[test]
fn degenerate_normalisers_sort_last_instead_of_producing_nan() {
    let w = StabilityWeights::default();
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let score = triad_stability_score(-50.0, -40.0, 0.4, 10.0, bad, &w);
        assert!(
            score.is_infinite() && score.is_sign_positive(),
            "normaliser {bad} should yield +inf, got {score}"
        );
    }
}
