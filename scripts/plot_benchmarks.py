#!/usr/bin/env python3
"""Generate publication-grade RTX 5090 benchmark SVG & PNG charts for README.md and Sphinx docs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "_static" / "benchmarks"

# Clean, accessible colorblind-safe scientific palette
C_PRIMARY = "#1D4ED8"    # GenerativeMD Royal Blue
C_TEAL = "#0D9488"       # Secondary / WPE / Classical
C_AMBER = "#D97706"      # Highlight / DPA4C-Mini
C_SLATE = "#64748B"      # Native baseline gray
C_RED = "#DC2626"        # Native bloat / baseline accent
C_BG = "#FFFFFF"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": C_BG,
            "figure.facecolor": C_BG,
            "text.color": C_TEXT,
            "axes.labelcolor": C_TEXT,
            "xtick.color": C_MUTED,
            "ytick.color": C_TEXT,
            "grid.color": C_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "svg.fonttype": "none",
        }
    )


def plot_speedup_and_footprint() -> None:
    """Figure 1: RTX 5090 MLIP Speedups vs Native Baselines + Standalone Artifact Footprint."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.patch.set_facecolor(C_BG)

    # --- Panel A: Speedup over fastest native / commercial baselines ---
    models = [
        "MACE-OFF23-s\n(vs PyTorch+e3nn)",
        "DeePMD-SeA\n(vs DeePMD .pth)",
        "NEP89 Si\n(vs GPUMD)",
        "SevenNet-0\n(vs PyTorch)",
        "DPA-4.5-Mini\n(vs PyTorch)",
        "NEP89 Si\n(vs GPUMD-WPE)",
        "Orb-v3-25M\n(vs PyTorch)",
        "NEP4-3body\n(vs GPUMD-WPE)",
        "DPA4-Air\n(vs PyTorch+Triton)",
        "DPA4C-Mini fp16\n(vs deepmd/kk .pt2)",
        "DPA4C-Air fp16\n(vs deepmd/kk .pt2)",
    ][::-1]
    speedups = [30.7, 26.6, 26.1, 13.0, 12.4, 12.1, 5.2, 5.0, 4.4, 4.2, 3.6][::-1]
    colors = [
        C_PRIMARY if "deepmd/kk" in m or "WPE" in m else C_TEAL
        for m in models
    ]

    y = np.arange(len(models))
    bars = ax1.barh(y, speedups, height=0.66, color=colors, edgecolor="none", zorder=3)
    ax1.axvline(1.0, color=C_RED, linestyle=":", linewidth=1.2, zorder=2)
    ax1.text(1.25, 0.15, "1.0× Baseline", color=C_RED, fontsize=8.5, fontweight="bold")

    for bar, val in zip(bars, speedups, strict=True):
        ax1.text(
            val + 0.55,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}×",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=C_TEXT,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=8.5)
    ax1.set_xlabel("Speedup over Fastest Native / Commercial Baseline (Higher is Better)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. RTX 5090 MLIP Speedup (Zero PyTorch / Kokkos Runtime)", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax1.set_xlim(0, 36.0)
    ax1.grid(axis="x", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Legend for Panel A
    from matplotlib.patches import Patch

    ax1.legend(
        handles=[
            Patch(facecolor=C_PRIMARY, label="vs. Compiled C++/CUDA Baseline (.pt2 / WPE)"),
            Patch(facecolor=C_TEAL, label="vs. Native GPU Framework (PyTorch / GPUMD)"),
        ],
        loc="lower right",
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.0,
    )

    # --- Panel B: Standalone Binary / Model Bundle Size (Log scale MB) ---
    fp_labels = [
        "NEP89\n(89-el)",
        "DPA4C-Air\n(O,H sliced)",
        "DPA4C-Air\n(All 118 el)",
        "DPA4C-Mini\n(All 118 el)",
        "MACE-OFF23\n(E(3) GNN)",
    ]
    native_mb = [192.0, 151.0, 151.0, 32.1, 48.0]  # WPE .so, .pt2, .pt2, .pt2, MACE ckpt+runtime subset
    gmd_mb = [0.89, 2.25, 11.9, 3.0, 1.09]
    ratios = [n / g for n, g in zip(native_mb, gmd_mb, strict=True)]

    x = np.arange(len(fp_labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, native_mb, width=w, color=C_SLATE, label="Native Package (.pt2 / WPE)", zorder=3)
    b2 = ax2.bar(x + w / 2, gmd_mb, width=w, color=C_PRIMARY, label="GenerativeMD AOT Bundle", zorder=3)

    ax2.set_yscale("log")
    ax2.set_ylim(0.4, 520.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(fp_labels, fontsize=8.3)
    ax2.set_ylabel("Standalone Deployment Footprint (MB, log scale)", fontsize=9.3, fontweight="bold")
    ax2.set_title("B. Artifact Size Reduction (Lower is Better)", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax2.grid(axis="y", which="major", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for rect, val in zip(b1, native_mb, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            val * 1.15,
            f"{val:.0f}M" if val >= 10 else f"{val:.1f}M",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=C_MUTED,
        )
    for rect, val, rat in zip(b2, gmd_mb, ratios, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            val * 1.18,
            f"{val:.2f}M\n({rat:.0f}×↓)" if rat >= 10 else f"{val:.1f}M\n({rat:.1f}×↓)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=C_PRIMARY,
        )

    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.2)
    fig.suptitle(
        "GenerativeMD + GenerativeQC TensorIR — NVIDIA RTX 5090 (sm_120, CUDA 12.9, memcheck: 0 errors)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT_DIR / "rtx5090_mlip_speedup_and_footprint.svg", format="svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "rtx5090_mlip_speedup_and_footprint.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_scaling_and_classical_ff() -> None:
    """Figure 2: Multi-Scale Throughput Scaling (N=96..262k) + Classical/Many-Body FF Throughput."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.patch.set_facecolor(C_BG)

    # --- Panel A: Multi-Scale Throughput (Uniform dt = 1.0 fs across ALL models, log-log) ---
    # Every curve uses the identical reference timestep dt = 1.0 fs (ns/day = 86400 / us_per_step)
    # so DPA4C, NEP89 (Water & Si), and native baselines are compared strictly apples-to-apples.
    n_nep_si = np.array([216, 8000, 64000, 262144])
    nep_si_gmd = np.array([1629.7, 747.4, 166.1, 39.7])
    nep_si_wpe = np.array([174.8, 61.7, 22.5, 7.24])

    n_nep_w = np.array([768, 6144, 64512])
    nep_w_gmd = np.array([850.2, 421.2, 76.4])  # 101.6 / 205.1 / 1130.9 us/step

    n_dpa = np.array([96, 1536, 6144, 24576, 65535])
    dpa_mini = np.array([1040.0, 801.6, 412.8, 141.8, 62.54])  # 83.1 us/step @ N=96
    dpa_air = np.array([827.6, 597.0, 220.4, 75.4, 38.18])     # 104.4 us/step @ N=96
    dpa_kk = np.array([233.0, 181.0, 96.8, 40.6, 19.04])       # 370.8 us/step @ N=96

    ax1.loglog(n_nep_si, nep_si_gmd, "o-", color=C_TEAL, linewidth=2.3, markersize=6.2, label="NEP89 Si — GenerativeMD")
    ax1.loglog(n_nep_si, nep_si_wpe, "o--", color=C_TEAL, alpha=0.50, linewidth=1.5, markersize=4.8, label="NEP89 Si — GPUMD-WPE")
    ax1.loglog(n_nep_w, nep_w_gmd, "^-", color="#059669", linewidth=2.1, markersize=6.0, label="NEP89 Water — GenerativeMD")
    ax1.loglog(n_dpa, dpa_mini, "s-", color=C_AMBER, linewidth=2.3, markersize=6.0, label="DPA4C-Mini Water — GenerativeMD")
    ax1.loglog(n_dpa, dpa_air, "D-", color=C_PRIMARY, linewidth=2.3, markersize=5.8, label="DPA4C-Air Water — GenerativeMD")
    ax1.loglog(n_dpa, dpa_kk, "D--", color=C_SLATE, linewidth=1.5, markersize=4.8, label="DPA4C-Air Water — LAMMPS deepmd/kk .pt2")

    # Direct endpoint callouts (all at uniform dt = 1.0 fs)
    ax1.annotate("1.63 µs/d", xy=(216, 1629.7), xytext=(370, 2150), fontsize=8.2, fontweight="bold", color=C_TEAL)
    ax1.annotate("1.04 µs/d\n(83 µs/step)", xy=(96, 1040.0), xytext=(155, 1320), fontsize=7.8, fontweight="bold", color=C_AMBER)
    ax1.annotate("3.55×", xy=(96, 827.6), xytext=(55, 420), fontsize=8.3, fontweight="bold", color=C_PRIMARY)
    ax1.annotate("12.1× vs WPE", xy=(8000, 747.4), xytext=(11000, 1080), fontsize=8.2, fontweight="bold", color=C_TEAL)

    ax1.set_xlabel("System Size N (Number of Atoms, log scale)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Simulation Speed (ns/day at uniform Δt = 1.0 fs)", fontsize=9.3, fontweight="bold")
    ax1.set_title("A. Multi-Scale GPU Throughput (Uniform Δt = 1.0 fs; ÷2 for 0.5 fs)", fontsize=10.3, fontweight="bold", pad=10, loc="left")
    ax1.set_xlim(45, 450000)
    ax1.set_ylim(5.0, 4200.0)
    ax1.grid(True, which="major", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=7.5)

    # --- Panel B: Peak Million Atom-Steps/s across MLIPs + Classical/Many-Body/BioMM FFs ---
    ff_names = [
        "LJ 12-6 Ar (8.5 Å)\n(108k, CSR-Fused)",
        "NEP89 Si\n(64k, TensorIR)",
        "NEP4-3body Si\n(262k, TensorIR)",
        "Stillinger-Weber Si\n(262k, O(E) TensorIR)",
        "DPA4C-Mini Water\n(65.5k, TensorCore)",
        "SPC/E + SETTLE\n(129k, Subwarp-8 CUDA)",
    ][::-1]
    mas_vals = [266.62, 123.03, 101.88, 76.75, 47.45, 6.78][::-1]
    notes = [
        "266.6 M/s (14.8× fusion!)",
        "123.0 M/s (7.4× WPE)",
        "101.9 M/s (2.9× WPE)",
        "76.8 M/s (NVE 0.03)",
        "47.5 M/s (31.3 ns/d)",
        "6.8 M/s (9Å, 1.9B pairs/s)",
    ][::-1]
    bar_cols = [C_AMBER, C_PRIMARY, C_TEAL, C_TEAL, C_TEAL, C_PRIMARY]

    y2 = np.arange(len(ff_names))
    b_ff = ax2.barh(y2, mas_vals, height=0.62, color=bar_cols, edgecolor="none", zorder=3)
    for rect, val, note in zip(b_ff, mas_vals, notes, strict=True):
        ax2.text(
            val + 4.0,
            rect.get_y() + rect.get_height() / 2.0,
            note,
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color=C_TEXT,
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(ff_names, fontsize=8.4)
    ax2.set_xlabel("Sustained Throughput (Million atom-steps / sec)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Sustained Throughput: MLIPs & Classical / BioMM FFs", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax2.set_xlim(0, 385.0)
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.text(
        0.97,
        0.10,
        "CPU & Multi-Node Scaling:\n• 16-core OpenMP CPU: 13.2× (<1e-12 GPU parity)\n• 3D Brick DD (MPI & TCP): <1e-10 parity",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "rtx5090_scaling_and_classical_ff.svg", format="svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "rtx5090_scaling_and_classical_ff.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    plot_speedup_and_footprint()
    plot_scaling_and_classical_ff()
    print(f"Generated benchmark figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
