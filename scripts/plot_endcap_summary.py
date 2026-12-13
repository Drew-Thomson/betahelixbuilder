#!/usr/bin/env python3
"""3-panel monomer end-capping dashboard: positional Pro/Gly profile, dihedral relaxation, and fraying stiffness."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

np.random.seed(42)


def _extract_positional_ddg(param_df: pd.DataFrame) -> pd.DataFrame:
    """Extract mean ΔE_EvoEF2 and Δhb_bb_bb across N-term (1..6) and C-term (-6..-1) scans."""
    wt_hb = param_df[param_df["category"] == "wt"].set_index("host")["evo_hb_bb_bb"].to_dict()
    sub = param_df[param_df["category"] == "inplace_single"].copy()
    sub["delta_hb"] = sub["evo_hb_bb_bb"] - sub["host"].map(wt_hb)

    rows = []
    for _, r in sub.iterrows():
        lbl = str(r["label"])
        res_tok = lbl.split("_")[-1]
        kind = "Pro (P/p)" if res_tok in ("P", "p") else ("Gly (G)" if res_tok == "G" else None)
        if kind is None:
            continue
        if lbl.startswith("in_N"):
            pos = int(lbl[4:].split("_")[0])
            x_idx = pos - 1  # 0..5 -> N1..N6
        elif lbl.startswith("in_Cm"):
            rev = int(lbl[5:].split("_")[0])
            x_idx = 12 - rev  # 6..11 -> C-6..C-1
        else:
            continue
        rows.append(
            {
                "x_idx": x_idx,
                "kind": kind,
                "ddg": float(r["evo_ddg_vs_wt"]),
                "dhb": float(r["delta_hb"]),
            }
        )
    return pd.DataFrame(rows)


def plot_endcap_summary(
    parametric_csv: Path,
    relaxed_csv: Path | None,
    output_png: Path,
) -> None:
    """Render 3-panel summary figure for monomeric Gly/Pro end-capping.

    Parameters
    ----------
    parametric_csv : Path
        CSV path produced by ``betahelixbuilder cap-screen`` (``endcap_parametric.csv``).
    relaxed_csv : Path or None
        Optional Tier-2 relaxation CSV (``endcap_relaxed.csv``).
    output_png : Path
        Output PNG image path.
    """
    param_df = pd.read_csv(parametric_csv)
    rel_df = pd.read_csv(relaxed_csv) if (relaxed_csv and relaxed_csv.is_file()) else pd.DataFrame()

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0), constrained_layout=True)
    cmap = plt.get_cmap("viridis")

    # Panel 1: Positional ΔE_EvoEF2 & Δhb_bb_bb for Pro vs Gly across terminal turns
    ax0 = axes[0]
    pos_df = _extract_positional_ddg(param_df)
    x_labels = ["N1", "N2", "N3", "N4", "N5", "N6", "L-5", "L-4", "L-3", "L-2", "L-1", "L"]
    xs = np.arange(12)
    colors_p1 = {"Pro (P/p)": cmap(0.18), "Gly (G)": cmap(0.68)}
    markers_p1 = {"Pro (P/p)": "o", "Gly (G)": "s"}

    for kind in ["Pro (P/p)", "Gly (G)"]:
        sub = pos_df[pos_df["kind"] == kind].groupby("x_idx", as_index=False)[["ddg", "dhb"]].mean()
        ax0.plot(
            sub["x_idx"],
            sub["dhb"],
            marker=markers_p1[kind],
            color=colors_p1[kind],
            linewidth=2.0,
            label=f"{kind} Δhb_bb_bb",
        )
        ax0.plot(
            sub["x_idx"],
            sub["ddg"],
            marker=markers_p1[kind],
            color=colors_p1[kind],
            linestyle="--",
            alpha=0.65,
            linewidth=1.3,
            label=f"{kind} ΔE_total",
        )
    ax0.axhline(0.0, color="0.4", linestyle=":", linewidth=1.0)
    ax0.axvline(5.5, color="0.6", linestyle="-.", linewidth=1.0)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(x_labels, rotation=35, fontsize=8)
    ax0.set_xlabel("Terminal Position (N1..N6 | C-6..C-1)")
    ax0.set_ylabel("Mean ΔEnergy vs WT (kcal/mol)")
    ax0.set_title("Positional Parity Effect: Δhb_bb_bb & ΔE_EvoEF2")
    ax0.legend(fontsize=7.5, loc="upper left")
    ax0.grid(alpha=0.25)

    # Panel 2: Tier-2 Non-Helical Dihedral Relaxation Gain by Motif
    ax1 = axes[1]
    if not rel_df.empty:
        rel_df = rel_df.copy()
        rel_df["short"] = rel_df["end"] + ":" + rel_df["cap_motif"]
        grp = (
            rel_df.groupby("short", as_index=False)[["relax_gain", "delta_hb_bb_bb"]]
            .mean()
            .sort_values("relax_gain")
        )
        y_pos = np.arange(len(grp))
        bar_cols = cmap(np.linspace(0.15, 0.85, max(len(grp), 1)))
        ax1.barh(y_pos, grp["relax_gain"], color=bar_cols, edgecolor="0.2", linewidth=0.5)
        ax1.axvline(0.0, color="0.35", linestyle=":", linewidth=1.0)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(grp["short"], fontsize=8)
        ax1.set_xlabel("Mean Dihedral Relaxation Gain (EvoEF2 kcal/mol)")
        ax1.set_title("Tier-2 Cap Relaxation (Lower = Stronger Turn Closure)")
        ax1.grid(axis="x", alpha=0.25)
    else:
        ax1.text(0.5, 0.5, "No Tier-2 relaxation data", ha="center", va="center")
        ax1.set_title("Tier-2 Cap Relaxation")

    # Panel 3: Local Fraying Stiffness vs Monomer Handedness Specificity
    ax2 = axes[2]
    fray_df = param_df[
        param_df["fray_barrier_n"].notna() | param_df["fray_barrier_c"].notna()
    ].copy()
    fray_df["mean_fray"] = fray_df[["fray_barrier_n", "fray_barrier_c"]].mean(axis=1)

    def _chem_group(lbl: str) -> str:
        if lbl == "wt":
            return "WT"
        if "P" in lbl or "p" in lbl:
            return "Pro+Gly" if "G" in lbl else "Pro/D-Pro"
        if "G" in lbl:
            return "Gly"
        return "Polar"

    fray_df["chem_grp"] = fray_df["label"].map(_chem_group)
    grp_order = ["WT", "Pro/D-Pro", "Pro+Gly", "Gly", "Polar"]
    g_cols = cmap(np.linspace(0.12, 0.88, len(grp_order)))
    g_markers = {"WT": "*", "Pro/D-Pro": "o", "Pro+Gly": "D", "Gly": "s", "Polar": "^"}
    for gname, col in zip(grp_order, g_cols):
        sub = fray_df[fray_df["chem_grp"] == gname]
        if sub.empty:
            continue
        ax2.scatter(
            sub["mean_fray"],
            sub["evo_hand_gap"],
            color=col,
            marker=g_markers[gname],
            s=75 if gname == "WT" else 36,
            alpha=0.85,
            edgecolors="0.15",
            linewidths=0.4,
            label=f"{gname} (n={len(sub)})",
        )
    ax2.axvline(0.0, color="0.5", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Mean Terminal Fraying Barrier ΔE (kcal/mol)")
    ax2.set_ylabel("Monomer Handedness Gap E_left − E_right (kcal/mol)")
    ax2.set_title("Terminal Stiffness vs Handedness Specificity")
    ax2.legend(fontsize=8, loc="best")
    ax2.grid(alpha=0.25)

    fig.suptitle(
        "Beta-6.3 Monomer End-Capping: Gly, L/D-Pro & Non-Helical Dihedral Relaxation (EvoEF2)",
        fontsize=12,
        fontweight="bold",
    )
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parametric_csv", type=Path, help="Path to endcap_parametric.csv")
    parser.add_argument(
        "relaxed_csv",
        nargs="?",
        type=Path,
        default=None,
        help="Optional path to endcap_relaxed.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("endcap_summary.png"),
        help="Output PNG path",
    )
    args = parser.parse_args()
    plot_endcap_summary(args.parametric_csv, args.relaxed_csv, args.output)


if __name__ == "__main__":
    main()
