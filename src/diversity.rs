//! Stereochemistry-aware sequence identity metrics and stratified diversity clustering.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

/// Computes case-sensitive stereochemical sequence identity in `[0.0, 1.0]`.
///
/// Both L/D parity (case) and amino-acid identity are compared position-wise:
/// $$\mathrm{id}(a, b) = \frac{|\{i : a_i = b_i\}|}{\max(|a|, |b|)}$$
pub fn sequence_identity(a: &str, b: &str) -> f64 {
    let len_a = a.chars().count();
    let len_b = b.chars().count();
    let denom = len_a.max(len_b);
    if denom == 0 {
        return 1.0;
    }
    let matches = a.chars().zip(b.chars()).filter(|(ca, cb)| ca == cb).count();
    (matches as f64) / (denom as f64)
}

/// Configuration for stratified diversity selection over ranked candidates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiversityConfig {
    /// Maximum permitted stereochemical sequence identity between any two selected candidates.
    pub max_seq_identity: f64,
    /// When `true`, reject candidates sharing an identical non-empty interfacial motif key.
    pub require_distinct_interface: bool,
    /// Minimum target quota reserved per stratum (round-robin pass before global fill).
    pub min_per_stratum: usize,
}

impl Default for DiversityConfig {
    fn default() -> Self {
        Self {
            max_seq_identity: 0.85,
            require_distinct_interface: true,
            min_per_stratum: 0,
        }
    }
}

fn is_diverse(
    seq: &str,
    iface: &str,
    accepted_seqs: &[String],
    seen_ifaces: &HashSet<String>,
    cfg: &DiversityConfig,
) -> bool {
    if cfg.require_distinct_interface && !iface.is_empty() && seen_ifaces.contains(iface) {
        return false;
    }
    accepted_seqs
        .iter()
        .all(|existing| sequence_identity(seq, existing) <= cfg.max_seq_identity + 1e-12)
}

/// Greedily selects up to `target_n` diverse candidates from an already-ranked slice.
///
/// Pass 1 performs round-robin stratified sampling up to `cfg.min_per_stratum` per stratum;
/// Pass 2 fills remaining slots up to `target_n` in strict rank order.
pub fn select_diverse_top_n<T, FS, FI, FT>(
    ranked: Vec<T>,
    target_n: usize,
    cfg: &DiversityConfig,
    seq_fn: FS,
    iface_fn: FI,
    stratum_fn: FT,
) -> Vec<T>
where
    FS: Fn(&T) -> &str,
    FI: Fn(&T) -> String,
    FT: Fn(&T) -> String,
{
    if target_n == 0 || ranked.is_empty() {
        return Vec::new();
    }

    let n = ranked.len();
    let seqs: Vec<String> = ranked.iter().map(|item| seq_fn(item).to_string()).collect();
    let ifaces: Vec<String> = ranked.iter().map(&iface_fn).collect();
    let strata: Vec<String> = ranked.iter().map(&stratum_fn).collect();

    let mut used = vec![false; n];
    let mut selected_indices = Vec::with_capacity(target_n.min(n));
    let mut accepted_seqs: Vec<String> = Vec::with_capacity(target_n.min(n));
    let mut seen_ifaces: HashSet<String> = HashSet::new();

    if cfg.min_per_stratum > 0 {
        let mut stratum_order: Vec<String> = Vec::new();
        let mut by_stratum: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, st) in strata.iter().enumerate() {
            if !by_stratum.contains_key(st) {
                stratum_order.push(st.clone());
            }
            by_stratum.entry(st.clone()).or_default().push(idx);
        }

        let mut stratum_counts: HashMap<String, usize> = HashMap::new();
        let mut stratum_cursors: HashMap<String, usize> = HashMap::new();

        for round in 0..cfg.min_per_stratum {
            let mut progressed = false;
            for st in &stratum_order {
                if selected_indices.len() >= target_n {
                    break;
                }
                let cur_count = stratum_counts.get(st).copied().unwrap_or(0);
                if cur_count > round {
                    continue;
                }
                let list = &by_stratum[st];
                let cursor = stratum_cursors.entry(st.clone()).or_insert(0);
                while *cursor < list.len() {
                    let idx = list[*cursor];
                    *cursor += 1;
                    if used[idx] {
                        continue;
                    }
                    if is_diverse(&seqs[idx], &ifaces[idx], &accepted_seqs, &seen_ifaces, cfg) {
                        used[idx] = true;
                        selected_indices.push(idx);
                        accepted_seqs.push(seqs[idx].clone());
                        if !ifaces[idx].is_empty() {
                            seen_ifaces.insert(ifaces[idx].clone());
                        }
                        *stratum_counts.entry(st.clone()).or_insert(0) += 1;
                        progressed = true;
                        break;
                    }
                }
            }
            if !progressed || selected_indices.len() >= target_n {
                break;
            }
        }
    }

    for idx in 0..n {
        if selected_indices.len() >= target_n {
            break;
        }
        if used[idx] {
            continue;
        }
        if is_diverse(&seqs[idx], &ifaces[idx], &accepted_seqs, &seen_ifaces, cfg) {
            used[idx] = true;
            selected_indices.push(idx);
            accepted_seqs.push(seqs[idx].clone());
            if !ifaces[idx].is_empty() {
                seen_ifaces.insert(ifaces[idx].clone());
            }
        }
    }

    let mut opt_items: Vec<Option<T>> = ranked.into_iter().map(Some).collect();
    selected_indices
        .into_iter()
        .filter_map(|idx| opt_items[idx].take())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_identity_is_case_sensitive_for_chirality() {
        assert!((sequence_identity("AaAa", "AaAa") - 1.0).abs() < 1e-12);
        assert!((sequence_identity("AaAa", "aAaA") - 0.0).abs() < 1e-12);
        assert!((sequence_identity("AcDeFg", "AcDeFk") - (5.0 / 6.0)).abs() < 1e-12);
    }

    #[test]
    fn diversity_filter_enforces_identity_and_interface_uniqueness() {
        #[derive(Clone, Debug, PartialEq)]
        struct Item {
            seq: String,
            iface: String,
            stratum: String,
        }
        let items = vec![
            Item { seq: "A".repeat(20), iface: "LL".into(), stratum: "s1".into() },
            Item { seq: format!("{}K", "A".repeat(19)), iface: "LI".into(), stratum: "s1".into() }, // 95% id -> rejected
            Item { seq: format!("{}KKK", "A".repeat(17)), iface: "LL".into(), stratum: "s1".into() }, // 85% id, dup iface -> rejected
            Item { seq: format!("{}QQQQ", "A".repeat(16)), iface: "LV".into(), stratum: "s2".into() }, // 80% id, new iface -> kept
        ];
        let cfg = DiversityConfig {
            max_seq_identity: 0.85,
            require_distinct_interface: true,
            min_per_stratum: 1,
        };
        let out = select_diverse_top_n(
            items,
            10,
            &cfg,
            |x| &x.seq,
            |x| x.iface.clone(),
            |x| x.stratum.clone(),
        );
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].iface, "LL");
        assert_eq!(out[1].iface, "LV");
    }
}
