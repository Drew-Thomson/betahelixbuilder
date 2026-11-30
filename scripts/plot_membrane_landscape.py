#!/usr/bin/env python3
"""Plot transmembrane beta-helix oligomer energetics, pore geometry, and bilayer depth transfer profile."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

np.random.seed(42)


def compute_axial_bilayer_profiles(
    z_coords: np.ndarray,
    z0: float = 15.0,
    z_if: float = 16.5,
    sigma_if: float = 3.0,
    k_steep: float = 0.7,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""Compute vectorized smooth bilayer core and interfacial headgroup weights.

    $$\begin{aligned}
    f_{\mathrm{core}}(z) &= \sigma(k(z + z_0))\,\sigma(k(z_0 - z)), \\
    f_{\mathrm{if}}(z) &= \min\!\left(1,\; e^{-(z-z_{\mathrm{if}})^2/(2\sigma_{\mathrm{if}}^2)} + e^{-(z+z_{\mathrm{if}})^2/(2\sigma_{\mathrm{if}}^2)}\right)
    \end{aligned}$$

    Parameters
    ----------
    z_coords : np.ndarray
        Axial coordinate grid in Angstroms, shape ``(Z,)``.
    z0 : float
        Hydrocarbon core half-thickness in Angstroms.
    z_if : float
        Interfacial headgroup center in Angstroms.
    sigma_if : float
        Gaussian interfacial width in Angstroms.
    k_steep : float
        Boundary sigmoid steepness in inverse Angstroms.

    Returns
    -------
    tuple of (np.ndarray, np.ndarray)
        ``f_core`` shape ``(Z,)`` and ``f_interface`` shape ``(Z,)``.
    """
    arg_pos = np.clip(k_steep * (z_coords + z0), -60.0, 60.0)
    arg_neg = np.clip(k_steep * (z0 - z_coords), -60.0, 60.0)
    f_core = (1.0 / (1.0 + np.exp(-arg_pos))) * (1.0 / (1.0 + np.exp(-arg_neg)))

    inv_var = 1.0 / max(2.0 * sigma_if * sigma_if, 1e-8)
    w_pos = np.exp(-np.square(z_coords - z_if) * inv_var)
    w_neg = np.exp(-np.square(z_coords + z_if) * inv_var)
    f_if = np.minimum(1.0, w_pos + w_neg) * np.maximum(0.0, 1.0 - f_core)
    return f_core, f_if


def plot_membrane_landscape(
    mono_csv: Path,
    oligo_csv: Path,
    output_png: Path,
) -> None:
    """Render 3-panel membrane oligomer landscape plot.

    Parameters
    ----------
    mono_csv : Path
        Path to ``membrane_monomers.csv``.
    oligo_csv : Path
        Path to ``membrane_oligomers.csv``.
    output_png : Path
        Destination PNG file path.
    """
    df_mono = pd.read_csv(mono_csv)
    df_oligo = pd.read_csv(oligo_csv)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel 1: dG_insert vs dG_assoc colored by oligomer stoichiometry
    ax0 = axes[0]
    if not df_oligo.empty:
        dg_assoc = pd.to_numeric(df_oligo["de_assoc_per_chain"], errors="coerce").to_numpy()
        dg_ins = pd.to_numeric(df_oligo["dg_insertion_est"], errors="coerce").to_numpy()
        n_chains = pd.to_numeric(df_oligo["num_chains"], errors="coerce").to_numpy()
        valid = np.isfinite(dg_assoc) & np.isfinite(dg_ins) & np.isfinite(n_chains)
        if np.any(valid):
            sc = ax0.scatter(
                dg_ins[valid],
                dg_assoc[valid],
                c=n_chains[valid],
                cmap="viridis",
                s=52,
                alpha=0.88,
                edgecolors="black",
                linewidths=0.4,
            )
            cbar = fig.colorbar(sc, ax=ax0)
            cbar.set_label("Oligomer Chains (M)")
    ax0.axvline(-5.0, color="#3b528b", linestyle="--", linewidth=1.2, label="dG_insert = -5 kcal/mol")
    ax0.set_title("Bilayer Insertion vs. Oligomer Association")
    ax0.set_xlabel(r"$\Delta G_{\mathrm{insert}}$ (kcal/mol per chain)")
    ax0.set_ylabel(r"$\Delta G_{\mathrm{assoc}}$ (kcal/mol per chain)")
    ax0.legend(loc="best", frameon=True)
    ax0.grid(alpha=0.25)

    # Panel 2: Pore diameter vs lipid-exposed SASA by parallel stoichiometry
    ax1 = axes[1]
    if not df_oligo.empty:
        pore = pd.to_numeric(df_oligo["min_pore_diameter_a"], errors="coerce").to_numpy()
        lip_sasa = pd.to_numeric(df_oligo["lipid_exposed_sasa_per_chain"], errors="coerce").to_numpy()
        is_par = df_oligo["is_parallel"].astype(str).str.lower().to_numpy() == "true"
        valid = np.isfinite(pore) & np.isfinite(lip_sasa) & is_par
        if np.any(valid):
            sc1 = ax1.scatter(
                lip_sasa[valid],
                pore[valid],
                c=pd.to_numeric(df_oligo["num_chains"], errors="coerce").to_numpy()[valid],
                cmap="cividis",
                s=55,
                alpha=0.9,
                edgecolors="black",
                linewidths=0.4,
            )
            fig.colorbar(sc1, ax=ax1, label="Parallel Cn Order")
    ax1.axhline(3.5, color="#440154", linestyle="--", linewidth=1.2, label="Min hydrated pore (3.5 Å)")
    ax1.set_title("Central Pore Aperture vs. Lipid Exposure")
    ax1.set_xlabel(r"Lipid-Exposed SASA ($\mathrm{\AA}^2$ / chain)")
    ax1.set_ylabel(r"Minimum Axial Pore Diameter ($\mathrm{\AA}$)")
    ax1.legend(loc="best", frameon=True)
    ax1.grid(alpha=0.25)

    # Panel 3: Implicit bilayer axial depth profiles (core vs Trp/Tyr belt vs Leu/Lys transfer)
    ax2 = axes[2]
    z_grid = np.linspace(-26.0, 26.0, 261)
    f_core, f_if = compute_axial_bilayer_profiles(z_grid)
    dg_leu = f_core * (-1.81) + f_if * (-0.56)
    dg_trp = f_core * (-0.38) + f_if * (-1.85)
    dg_lys = f_core * (5.39) + f_if * (0.99)
    ax2.plot(z_grid, dg_leu, color="#21918c", linewidth=2.0, label="Leu (core)")
    ax2.plot(z_grid, dg_trp, color="#440154", linewidth=2.0, label="Trp (belt)")
    ax2.plot(z_grid, dg_lys, color="#fde725", linewidth=2.0, label="Lys (cap barrier)")
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    n_pass = int(df_mono["passed_membrane_gates"].astype(bool).sum()) if "passed_membrane_gates" in df_mono else 0
    ax2.set_title(f"Implicit Bilayer Depth Profile ({n_pass} passed gates)")
    ax2.set_xlabel(r"Axial Bilayer Coordinate $z$ ($\mathrm{\AA}$)")
    ax2.set_ylabel(r"Transfer Free Energy $\Delta G(z)$ (kcal/mol)")
    ax2.legend(loc="best", frameon=True)
    ax2.grid(alpha=0.25)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot membrane oligomer design landscape.")
    parser.add_argument("mono_csv", type=Path, help="Path to membrane_monomers.csv")
    parser.add_argument("oligo_csv", type=Path, help="Path to membrane_oligomers.csv")
    parser.add_argument("--output", type=Path, default=Path("membrane_landscape.png"), help="Output PNG path")
    args = parser.parse_args()
    plot_membrane_landscape(args.mono_csv, args.oligo_csv, args.output)


if __name__ == "__main__":
    main()
