#!/usr/bin/env python3
"""Unified 3-goal campaign dashboard: Pareto landscape, stoichiometry distribution, and sequence diversity."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

np.random.seed(42)


def pairwise_identity_distribution(sequences: List[str]) -> np.ndarray:
    """Compute vectorized upper-triangular pairwise case-sensitive sequence identities.

    Parameters
    ----------
    sequences : list of str
        Candidate sequences (expected uniform or padded length ``L``), ``N = len(sequences)``.

    Returns
    -------
    np.ndarray
        1D array of upper-triangular identity values in ``[0, 1]``, shape ``(N*(N-1)//2,)``.
    """
    n = len(sequences)
    if n < 2:
        return np.empty(0, dtype=np.float64)
    max_len = max(len(s) for s in sequences)
    if max_len == 0:
        return np.ones(n * (n - 1) // 2, dtype=np.float64)

    char_mat = np.zeros((n, max_len), dtype=np.int32)
    lengths = np.zeros(n, dtype=np.int32)
    for row, seq in enumerate(sequences):
        codes = np.fromiter((ord(ch) for ch in seq), dtype=np.int32, count=len(seq))
        char_mat[row, : len(seq)] = codes
        lengths[row] = len(seq)

    valid_pos = (char_mat != 0)[:, None, :] | (char_mat != 0)[None, :, :]
    matches = (char_mat[:, None, :] == char_mat[None, :, :]) & valid_pos
    denom = np.maximum(lengths[:, None], lengths[None, :]).astype(np.float64)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    id_mat = matches.sum(axis=2, dtype=np.float64) / safe_denom

    iu, ju = np.triu_indices(n, k=1)
    return id_mat[iu, ju]


def plot_campaign_summary(csv_paths: List[Path], output_png: Path) -> None:
    """Render 3-panel summary dashboard across one or more ``topN_candidates.csv`` exports.

    Parameters
    ----------
    csv_paths : list of Path
        Input CSV files produced by ``betahelixbuilder campaign`` or ``merge-shards``.
    output_png : Path
        Output PNG image path.
    """
    frames = [pd.read_csv(p) for p in csv_paths if p.is_file()]
    if not frames:
        raise FileNotFoundError("no existing candidate CSV files supplied")
    df = pd.concat(frames, ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    goals = sorted(df["goal"].dropna().astype(str).unique().tolist())
    palette = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, max(len(goals), 1)))

    # Panel 1: Energy/Association vs Selectivity Gap
    ax0 = axes[0]
    all_x = []
    score_cols_used = set()
    for g, col in zip(goals, palette):
        sub = df[df["goal"].astype(str) == g]
        # `stability_score` replaced `target_energy_or_dg_assoc`; accept either so that
        # campaign directories written before the rename still plot.
        score_col = (
            "stability_score"
            if "stability_score" in sub.columns
            else "target_energy_or_dg_assoc"
        )
        score_cols_used.add(score_col)
        x = pd.to_numeric(sub[score_col], errors="coerce").to_numpy()
        y = pd.to_numeric(sub["selectivity_gap"], errors="coerce").to_numpy()
        mask = np.isfinite(x) & np.isfinite(y)
        if np.any(mask):
            all_x.append(x[mask])
            ax0.scatter(
                x[mask],
                y[mask],
                color=col,
                s=52,
                alpha=0.88,
                edgecolors="black",
                linewidths=0.4,
                label=f"{g} (n={int(np.sum(mask))})",
            )
    ax0.set_title("Stability vs. Specificity Selectivity")
    if (
        score_cols_used == {"stability_score"}
        and all_x
        and float(np.nanmedian(np.concatenate(all_x))) < -10.0
    ):
        xlabel = r"Stability score (kcal/mol per chain; lower is better)"
    else:
        xlabel = r"Stability score (kcal/mol per side-chain heavy atom; lower is better)"
    ax0.set_xlabel(xlabel)
    ax0.set_ylabel("Specificity / Anti-Decoy Gap (kcal/mol)")
    ax0.legend(loc="best", frameon=True)
    ax0.grid(alpha=0.25)

    # Panel 2: Best stoichiometry bar counts grouped by goal
    ax1 = axes[1]
    states = sorted(df["best_state"].dropna().astype(str).unique().tolist())
    x_pos = np.arange(len(states), dtype=np.float64)
    width = 0.8 / max(len(goals), 1)
    for gi, (g, col) in enumerate(zip(goals, palette)):
        sub = df[df["goal"].astype(str) == g]
        counts = np.array([int((sub["best_state"].astype(str) == st).sum()) for st in states])
        ax1.bar(x_pos + (gi - 0.5 * (len(goals) - 1)) * width, counts, width=width, color=col, label=g)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(states, rotation=25, ha="right")
    ax1.set_title("Selected Stoichiometry & Goal Counts")
    ax1.set_xlabel("Best Target State")
    ax1.set_ylabel("Candidate Count")
    ax1.legend(loc="best", frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 3: Pairwise stereochemical sequence identity histogram
    ax2 = axes[2]
    all_pw = []
    for g, col in zip(goals, palette):
        seqs = df.loc[df["goal"].astype(str) == g, "sequence_with_caps"].dropna().astype(str).tolist()
        pw = pairwise_identity_distribution(seqs)
        if pw.size > 0:
            all_pw.append(pw)
            ax2.hist(pw, bins=np.linspace(0.0, 1.0, 21), alpha=0.55, color=col, edgecolor="black", label=g)
    ax2.axvline(0.85, color="#440154", linestyle="--", linewidth=1.2, label="Diversity cutoff (0.85)")
    ax2.set_title("Stereochemical Sequence Diversity")
    ax2.set_xlabel("Pairwise Sequence Identity")
    ax2.set_ylabel("Pair Count")
    ax2.legend(loc="best", frameon=True)
    ax2.grid(alpha=0.25)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot betahelixbuilder campaign summary dashboard.")
    parser.add_argument("csv_paths", nargs="+", type=Path, help="One or more topN_candidates.csv paths")
    parser.add_argument("--output", type=Path, default=Path("campaign_summary.png"), help="Output PNG path")
    args = parser.parse_args()
    plot_campaign_summary(args.csv_paths, args.output)


if __name__ == "__main__":
    main()
