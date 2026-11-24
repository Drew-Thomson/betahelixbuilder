#!/usr/bin/env python3
"""Plot multi-state association energies, AB-vs-AA/BB dimer controls, and buried hydrophobic SASA."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


def load_hexamer_tables(
    monomer_csv: Path, hexamer_csv: Path
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Load monomer summary and full DE hexamer screening CSV tables.

    Parameters
    ----------
    monomer_csv : Path
        Path to `monomer_screen.csv`.
    hexamer_csv : Path
        Path to `hexamer_screen.csv`.

    Returns
    -------
    Tuple[List[Dict[str, str]], List[Dict[str, str]]]
        Tuple of `(promoted_monomers, hexamer_rows)`.
    """
    with monomer_csv.open(newline="", encoding="utf-8") as fh:
        all_mono = list(csv.DictReader(fh))
    promoted_mono = [
        row
        for row in all_mono
        if row.get("promoted_to_de", "true").strip().lower() == "true"
    ]
    with hexamer_csv.open(newline="", encoding="utf-8") as fh:
        hex_rows = list(csv.DictReader(fh))
    return promoted_mono, hex_rows


def build_state_matrix(
    mono_rows: List[Dict[str, str]],
    hex_rows: List[Dict[str, str]],
    dimer_rows: Optional[List[Dict[str, str]]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Build candidate-by-state energy and minimization-flag matrices.

    Parameters
    ----------
    mono_rows : List[Dict[str, str]]
        Promoted monomer metadata rows (`N` candidates).
    hex_rows : List[Dict[str, str]]
        Multi-state DE rows (`N x S` evaluations).
    dimer_rows : Optional[List[Dict[str, str]]]
        Optional Stage-3A `Ser`-masked dimer rows (`AB_het`, `AA_hom`, `BB_hom`).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, List[str], List[str]]
        `(energy_mat, minimizing_mat, y_labels, state_order)` where matrices
        have shape `(N, S_total)`.
    """
    cand_ids = [int(r["candidate_id"]) for r in mono_rows]
    dimer_states = ["AB_het", "AA_hom", "BB_hom"] if dimer_rows else []
    preferred_order = dimer_states + [
        "C2_AA",
        "C2_BB",
        "C2",
        "C3",
        "C4",
        "C5",
        "C6",
        "C7",
        "C8",
        "D1",
        "D2",
        "D3",
    ]
    present_states = list(dimer_states) + list(dict.fromkeys(str(r["state"]) for r in hex_rows))
    states = [s for s in preferred_order if s in present_states] + [
        s for s in present_states if s not in preferred_order
    ]

    lookup: Dict[Tuple[int, str], Tuple[float, bool]] = {}
    if dimer_rows:
        for row in dimer_rows:
            cid = int(row["candidate_id"])
            st = str(row["dimer_kind"])
            de = float(row["de_assoc_per_chain"])
            still = row["still_minimizing"].strip().lower() == "true"
            lookup[(cid, st)] = (de, still)

    for row in hex_rows:
        cid = int(row["candidate_id"])
        st = str(row["state"])
        de = float(row["de_assoc_per_chain"])
        still = row["still_minimizing"].strip().lower() == "true"
        lookup[(cid, st)] = (de, still)

    mat = np.full((len(cand_ids), len(states)), np.nan, dtype=float)
    flags = np.zeros((len(cand_ids), len(states)), dtype=bool)
    for i, cid in enumerate(cand_ids):
        for j, st in enumerate(states):
            if (cid, st) in lookup:
                mat[i, j], flags[i, j] = lookup[(cid, st)]

    y_labels = []
    for r in mono_rows:
        cid = int(r["candidate_id"])
        if "a_core" in r and "d_core" in r:
            y_labels.append(f"#{cid:02d} a={r['a_core']}/d={r['d_core']}")
        else:
            y_labels.append(f"#{cid:02d} {r.get('pattern', '')}/{r.get('lumen_mode', '')}")
    return mat, flags, y_labels, states


def plot_hexamer_landscape(
    mono_rows: List[Dict[str, str]],
    hex_rows: List[Dict[str, str]],
    target_state: str,
    output_path: Path,
    dimer_rows: Optional[List[Dict[str, str]]] = None,
) -> None:
    """Render two-panel heatmap and AB-vs-AA/BB SASA/pore selectivity landscape plot.

    Parameters
    ----------
    mono_rows : List[Dict[str, str]]
        Promoted monomer rows.
    hex_rows : List[Dict[str, str]]
        Multi-state DE rows.
    target_state : str
        Target parallel oligomer label (e.g., ``C6``).
    output_path : Path
        Output PNG image path.
    dimer_rows : Optional[List[Dict[str, str]]]
        Optional Stage-3A masked dimer rows (`AB_het`, `AA_hom`, `BB_hom`).
    """
    mat, flags, y_labels, states = build_state_matrix(mono_rows, hex_rows, dimer_rows)
    if mat.size == 0:
        raise ValueError("No promoted DE candidates to plot.")

    fig, (ax_heat, ax_scat) = plt.subplots(
        1,
        2,
        figsize=(17.0, max(5.4, 0.85 * len(y_labels) + 2.5)),
        gridspec_kw={"width_ratios": [1.65, 1.0]},
    )

    finite_nonclash = mat[np.isfinite(mat) & (mat < 100.0)]
    vmax = float(np.nanpercentile(finite_nonclash, 98)) if finite_nonclash.size else float(np.nanpercentile(mat, 95))
    vmin = float(np.nanmin(mat))
    im = ax_heat.imshow(mat, cmap="cividis", aspect="auto", vmin=vmin, vmax=vmax)
    cbar1 = fig.colorbar(im, ax=ax_heat, pad=0.02)
    cbar1.set_label(r"$\Delta E_{\mathrm{assoc/chain}}$ (BUDEFF)", fontsize=10)

    ax_heat.set_xticks(np.arange(len(states)))
    ax_heat.set_xticklabels(states, rotation=28, ha="right", fontsize=9, fontweight="bold")
    ax_heat.set_yticks(np.arange(len(y_labels)))
    ax_heat.set_yticklabels(y_labels, fontsize=9)
    ax_heat.set_xlabel("Masked Dimers & Unmasked Symmetry States", fontsize=10)
    ax_heat.set_ylabel("Promoted Design Candidate", fontsize=10)
    ax_heat.set_title(
        r"State Energies $\Delta E_{\mathrm{assoc/chain}}$ (* = still minimizing)",
        fontsize=11,
    )

    mid = 0.5 * (vmin + vmax)
    for i in range(mat.shape[0]):
        best_j = int(np.nanargmin(mat[i]))
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                continue
            star = "*" if flags[i, j] else ""
            txt_color = "white" if val < mid else "black"
            weight = "bold" if j == best_j or flags[i, j] else "normal"
            ax_heat.text(
                j,
                i,
                f"{val:+.0f}{star}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=7.8,
                fontweight=weight,
            )

    x_vals = np.array([float(r["ab_vs_aa_bb_gap"]) for r in mono_rows], dtype=float)
    y_vals = np.array([float(r["target_vs_competitors_gap"]) for r in mono_rows], dtype=float)
    has_sasa = "target_buried_hydro_sasa" in mono_rows[0]
    color_key = "target_buried_hydro_sasa" if has_sasa else "target_pore_diameter_a"
    color_vals = np.array([float(r[color_key]) for r in mono_rows], dtype=float)
    valid_c = np.where(np.isfinite(color_vals), color_vals, 0.0)

    # Keep scatter scale focused on realistic non-clashing points (e.g. specificity >= -80)
    real_mask = np.isfinite(y_vals) & (y_vals >= -80.0)
    x_plot = x_vals[real_mask]
    y_plot = y_vals[real_mask]
    c_plot = valid_c[real_mask]
    rows_plot = [r for r, keep in zip(mono_rows, real_mask) if keep]

    sc = ax_scat.scatter(
        x_plot,
        y_plot,
        c=c_plot,
        cmap="viridis",
        s=155,
        edgecolors="black",
        linewidths=0.9,
        zorder=3,
    )
    cbar2 = fig.colorbar(sc, ax=ax_scat, pad=0.02)
    cbar2.set_label(
        rf"{target_state} Buried Hydrophobic SASA ($\mathrm{{\AA}}^2$/chain)"
        if has_sasa
        else rf"{target_state} Min Pore Diameter ($\mathrm{{\AA}}$)",
        fontsize=10,
    )

    ax_scat.axvline(0.0, color="#555555", linestyle=":", linewidth=1.1, label="AB = AA/BB")
    ax_scat.axhline(
        0.0,
        color="#8c510a",
        linestyle="--",
        linewidth=1.1,
        label=f"{target_state} = Best Competitor",
    )

    if len(rows_plot) > 0:
        x_max = float(np.nanmax(x_plot))
        x_min = float(np.nanmin(x_plot))
        sorted_idx = np.argsort([float(r["ab_vs_aa_bb_gap"]) for r in rows_plot])
        offsets = [(6, 7), (-6, -13), (6, -13), (-6, 8), (6, 2), (-6, -4)]
        for k_rank, idx_r in enumerate(sorted_idx):
            r = rows_plot[int(idx_r)]
            xv = float(r["ab_vs_aa_bb_gap"])
            yv = float(r["target_vs_competitors_gap"])
            dx, dy = offsets[k_rank % len(offsets)]
            on_right = xv > x_min + 0.72 * (x_max - x_min) if x_max > x_min else False
            if on_right:
                dx = -abs(dx) - 2
            tag = (
                f"#{int(r['candidate_id'])} {r['best_high_oligomer_state']} ({float(r['ab_buried_hydro_sasa']):.0f}Å²)"
                if "best_high_oligomer_state" in r
                else f"#{int(r['candidate_id'])} (AB:{float(r['ab_buried_hydro_sasa']):.0f}Å²)"
                if "ab_buried_hydro_sasa" in r
                else f"#{int(r['candidate_id'])} ({r['lumen_mode'][:4]})"
            )
            ax_scat.annotate(
                tag,
                (xv, yv),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="right" if on_right else "left",
                fontsize=8.2,
                fontweight="bold",
            )
        ypad = max(4.0, 0.18 * (float(np.nanmax(y_plot)) - float(np.nanmin(y_plot))))
        ax_scat.set_ylim(min(-5.0, float(np.nanmin(y_plot)) - ypad), float(np.nanmax(y_plot)) + ypad)
        xpad = max(1.5, 0.14 * (x_max - x_min)) if x_max > x_min else 2.0
        ax_scat.set_xlim(x_min - xpad, x_max + xpad)

    ax_scat.set_xlabel(
        r"$AB$ vs $AA/BB$ Gap ($\min(\Delta E_{AA},\Delta E_{BB}) - \Delta E_{AB}$)",
        fontsize=10,
    )
    ax_scat.set_ylabel(
        rf"{target_state} Specificity ($\Delta E_{{\mathrm{{best\,other}}}} - \Delta E_{{{target_state}}}$)",
        fontsize=10,
    )
    ax_scat.set_title(rf"{target_state} Selectivity vs Heterodimer Controls & Hydrophobic Burial", fontsize=11)
    ax_scat.grid(True, linestyle=":", alpha=0.5)
    ax_scat.legend(loc="best", fontsize=8.5, frameon=True)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """CLI entry point for plotting hexamer design landscape."""
    parser = argparse.ArgumentParser(
        description="Plot two-interface hexamer association energy and SASA/pore landscape."
    )
    parser.add_argument("mono_csv", type=Path, help="Path to monomer_screen.csv")
    parser.add_argument("hex_csv", type=Path, help="Path to hexamer_screen.csv")
    parser.add_argument(
        "--dimer-csv", type=Path, default=None, help="Optional Stage-3A dimer_screen.csv"
    )
    parser.add_argument(
        "--target-state", type=str, default="C6", help="Target state label (default C6)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("hexamer_landscape.png"),
        help="Output PNG path",
    )
    args = parser.parse_args()
    mono_rows, hex_rows = load_hexamer_tables(args.mono_csv, args.hex_csv)
    dimer_rows: Optional[List[Dict[str, str]]] = None
    if args.dimer_csv is not None and args.dimer_csv.is_file():
        with args.dimer_csv.open(newline="", encoding="utf-8") as fh:
            dimer_rows = list(csv.DictReader(fh))
    plot_hexamer_landscape(mono_rows, hex_rows, args.target_state, args.output, dimer_rows)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
