use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use betahelixbuilder::{
    CampaignManifest, CheckpointStore, DiversityConfig, ShardSpec, select_diverse_top_n,
    sequence_identity,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct DummyRecord {
    id: usize,
    seq: String,
    score: f64,
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bhb_test_{tag}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn sequence_identity_and_stratified_diversity_enforce_cutoffs() {
    assert!((sequence_identity("Ac-AaLlVv-NH2", "Ac-AaLlVv-NH2") - 1.0).abs() < 1e-12);
    // D/L parity flip must reduce case-sensitive identity
    assert!(sequence_identity("Ac-AaLl-NH2", "Ac-aAlL-NH2") < 0.75);

    #[derive(Clone)]
    struct Item {
        id: usize,
        seq: String,
        iface: String,
        stratum: String,
    }

    let items = vec![
        Item { id: 1, seq: "Ac-AaLlVvWwYyKkEeQqSsTtAaLlVvWwYy-NH2".into(), iface: "ALWY".into(), stratum: "A".into() },
        // Only 1 substitution away (> 0.90 identity -> must be pruned at 0.85 cutoff)
        Item { id: 2, seq: "Ac-AaLlVvWwYyKkEeQqSsTtAaLlVvWwYf-NH2".into(), iface: "ALWF".into(), stratum: "A".into() },
        // Duplicate interface motif -> pruned when require_distinct_interface=true
        Item { id: 3, seq: "Ac-DdRrHhNnQqSsTtAaLlVvIiFfMmWwYy-NH2".into(), iface: "ALWY".into(), stratum: "B".into() },
        // Distinct sequence & stratum
        Item { id: 4, seq: "Ac-GgAaVvIiLlFfWwYySsTtNnQqDdEeKk-NH2".into(), iface: "GVIS".into(), stratum: "B".into() },
        Item { id: 5, seq: "Ac-KkRrEeDdNnQqTtSsVvIiLlAaGgWwFf-NH2".into(), iface: "KRND".into(), stratum: "C".into() },
    ];

    let cfg = DiversityConfig {
        max_seq_identity: 0.85,
        require_distinct_interface: true,
        min_per_stratum: 1,
    };
    let chosen = select_diverse_top_n(
        items,
        3,
        &cfg,
        |it| it.seq.as_str(),
        |it| it.iface.clone(),
        |it| it.stratum.clone(),
    );
    let ids: Vec<usize> = chosen.iter().map(|c| c.id).collect();
    assert_eq!(ids.len(), 3);
    assert!(ids.contains(&1));
    assert!(!ids.contains(&2), "near-identical mutant #2 should be pruned");
    assert!(!ids.contains(&3), "duplicate interface #3 should be pruned");
    assert!(ids.contains(&4));
    assert!(ids.contains(&5));
}

#[test]
fn shard_partition_and_checkpoint_store_recover_from_truncated_jsonl() {
    assert!(ShardSpec::new(0, 0).is_err());
    assert!(ShardSpec::new(4, 4).is_err());

    let shards: Vec<ShardSpec> = (0..4).map(|i| ShardSpec::new(i, 4).unwrap()).collect();
    let mut covered = HashSet::new();
    for id in 1..=25usize {
        let owners: Vec<usize> = shards
            .iter()
            .filter(|s| s.contains(id))
            .map(|s| s.index)
            .collect();
        assert_eq!(owners.len(), 1, "id {id} must belong to exactly one shard");
        covered.insert(id);
    }
    assert_eq!(covered.len(), 25);

    let dir = temp_dir("ckpt");
    let store = CheckpointStore::open(&dir).unwrap();
    let manifest = CampaignManifest::new("water_oligomer", 42, 30, 0.85, Some(shards[1]));
    store.write_manifest(&manifest).unwrap();
    assert!(dir.join("campaign_manifest.json").is_file());
    assert!(dir.join("campaign_manifest_shard_01_of_04.json").is_file());

    store
        .append_jsonl("stage3b_lumen_shard_01_of_04.jsonl", &DummyRecord { id: 1, seq: "AAA".into(), score: -10.5 })
        .unwrap();
    store
        .append_jsonl("stage3b_lumen_shard_00_of_04.jsonl", &DummyRecord { id: 2, seq: "BBB".into(), score: -12.0 })
        .unwrap();

    // Simulate abrupt kill leaving a partial/truncated JSON line
    fs::OpenOptions::new()
        .append(true)
        .open(dir.join("stage3b_lumen_shard_01_of_04.jsonl"))
        .unwrap();
    let p1 = dir.join("stage3b_lumen_shard_01_of_04.jsonl");
    let mut txt = fs::read_to_string(&p1).unwrap();
    txt.push_str("{\"id\": 99, \"seq\": \"TRUNC");
    fs::write(&p1, txt).unwrap();

    let rec1: Vec<DummyRecord> = store.read_jsonl("stage3b_lumen_shard_01_of_04.jsonl").unwrap();
    assert_eq!(rec1.len(), 1);
    assert_eq!(rec1[0].id, 1);

    let merged: Vec<DummyRecord> = store.read_jsonl_prefix("stage3b_lumen").unwrap();
    assert_eq!(merged.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}
