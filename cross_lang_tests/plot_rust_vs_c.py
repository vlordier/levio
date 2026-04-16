#!/usr/bin/env python3
"""
LEVIO Rust vs C benchmark visualisation.

Two-figure output:
  1. benchmarks_primitives.png — direct Rust vs C comparison for shared
     low-level ops (rodrigues_exp, hamming, mat3_mul, skew).
  2. benchmarks_e2e.png        — full Rust pipeline (ORB detect, BF match,
     IMU preintegrate, triangulate, SVD, solver), with the C primitive cost
     of the equivalent low-level work annotated where applicable.

All timings are from actual benchmark runs:
  C    : make bench  (cc -O2, CLOCK_MONOTONIC, 1 000 000 iters)
  Rust : cargo bench (criterion, 100 samples, median)

Usage:
    python3 plot_rust_vs_c.py
    python3 plot_rust_vs_c.py -o mydir/
"""

import argparse
import os

# ── Measured timings (ns) ─────────────────────────────────────────────────────

# Shared primitives — both languages implement these identically.
PRIMITIVES: list[dict] = [
    {"name": "rodrigues_exp",  "c": 17.5, "rust":  8.5},
    {"name": "mat3_mul",       "c":  4.4, "rust":  4.6},
    {"name": "skew",           "c":  3.9, "rust":  2.9},
    {"name": "hamming (256b)", "c":  1.0, "rust":  1.1},
]

# Rust-only pipeline benchmarks (no C equivalent in cross_lang suite).
# "c_floor_ns" is the estimated cost if only the inner primitive calls were
# done in C: e.g. imu_preintegrate calls exp_so3 × 200 steps.
E2E: list[dict] = [
    # name, rust_ns, c_floor_ns, floor_note
    {
        "name":       "orb_detect\n(160×120)",
        "rust_ns":    20_168.0,
        "c_floor_ns": None,
        "note":       "full ORB pipeline\n(Harris + BRIEF + NMS)",
    },
    {
        "name":       "bf_match\n(200×200 feats)",
        "rust_ns":    22_099.0,
        "c_floor_ns": 200 * 200 * 1.0,   # 40 000 hamming calls × 1 ns each
        "note":       "200×200 Hamming\ncross-check (C floor:\n40 k hamming = 40 µs)",
    },
    {
        "name":       "imu_preintegrate\n(200 steps)",
        "rust_ns":    4_840.0,
        "c_floor_ns": 200 * 17.5,         # 200 rodrigues_exp calls × 17.5 ns
        "note":       "200 IMU steps\n(C floor: 200×rodrigues\n= 3.5 µs)",
    },
    {
        "name":       "triangulate_point",
        "rust_ns":    446.0,
        "c_floor_ns": None,
        "note":       "AᵀA + Jacobi eigen\n(fully stack-based)",
    },
    {
        "name":       "SVD 3×3",
        "rust_ns":    164.0,
        "c_floor_ns": None,
        "note":       "Jacobi SVD\n(stack arrays)",
    },
    {
        "name":       "solver/gaussian 3×3",
        "rust_ns":    45.0,
        "c_floor_ns": None,
        "note":       "Gaussian elimination\nwith partial pivoting",
    },
]

COLORS = {
    "c":    "#e07b39",   # warm orange
    "rust": "#6b4fbb",   # purple
    "floor": "#aac4e0",  # light blue
}
BAR_ALPHA = 0.88


# ── Plot 1: primitives ─────────────────────────────────────────────────────────

def plot_primitives(output_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names  = [p["name"]    for p in PRIMITIVES]
    c_ns   = [p["c"]       for p in PRIMITIVES]
    rust_ns = [p["rust"]   for p in PRIMITIVES]

    x  = np.arange(len(names))
    w  = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5),
                             gridspec_kw={"width_ratios": [2, 1]})
    fig.suptitle("LEVIO numerical primitives — Rust vs C  (lower = faster)",
                 fontsize=13, fontweight="bold")

    # ── Panel A: grouped bar (linear scale) ───────────────────────────────────
    ax = axes[0]
    bars_c    = ax.bar(x - w/2, c_ns,    w, color=COLORS["c"],    alpha=BAR_ALPHA, label="C (-O2)")
    bars_rust = ax.bar(x + w/2, rust_ns, w, color=COLORS["rust"], alpha=BAR_ALPHA, label="Rust (--release)")

    ax.set_ylabel("ns / call")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_title("A.  Absolute timing  (ns / call)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bars in (bars_c, bars_rust):
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)

    # ── Panel B: ratio Rust/C ─────────────────────────────────────────────────
    ax2 = axes[1]
    ratios = [r / c for r, c in zip(rust_ns, c_ns)]
    colors = [COLORS["rust"] if r <= 1.0 else COLORS["c"] for r in ratios]
    bars2 = ax2.barh(x, ratios, 0.5, color=colors, alpha=BAR_ALPHA)
    ax2.axvline(1.0, color="black", linewidth=0.9, linestyle="--")
    ax2.set_xlim(0, max(ratios) * 1.35)
    ax2.set_yticks(x)
    ax2.set_yticklabels(names, fontsize=10)
    ax2.set_xlabel("Rust / C  (< 1 = Rust faster)")
    ax2.set_title("B.  Ratio Rust / C", fontsize=11)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.bar_label(bars2, fmt="%.2f×", fontsize=9, padding=3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {output_path}")


# ── Plot 2: e2e pipeline ───────────────────────────────────────────────────────

def plot_e2e(output_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np

    names    = [e["name"]       for e in E2E]
    rust_ns  = [e["rust_ns"]    for e in E2E]
    floors   = [e["c_floor_ns"] for e in E2E]

    y = np.arange(len(names))
    h = 0.45

    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.suptitle("LEVIO end-to-end pipeline — Rust  (C floor = inner primitive cost)",
                 fontsize=13, fontweight="bold")

    # Rust bars
    bars_rust = ax.barh(y, rust_ns, h, color=COLORS["rust"], alpha=BAR_ALPHA, label="Rust (measured)")

    # C floor bars (where available)
    floor_y  = [yy for yy, f in zip(y, floors) if f is not None]
    floor_ns = [f  for f in floors              if f is not None]
    if floor_y:
        ax.barh(floor_y, floor_ns, h * 0.45,
                color=COLORS["floor"], alpha=0.9,
                edgecolor=COLORS["c"], linewidth=1.5,
                label="C floor (primitive calls only)")

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: (f"{v/1000:.0f} µs" if v >= 1000 else f"{v:.0f} ns")
    ))
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel("time / call  (log scale)")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="x", which="both", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    # Annotate Rust bars with exact values
    for bar, ns in zip(bars_rust, rust_ns):
        label = f"{ns/1000:.1f} µs" if ns >= 1000 else f"{ns:.0f} ns"
        ax.text(bar.get_width() * 1.08, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=8, color=COLORS["rust"], fontweight="bold")

    # Annotate C floor bars
    for yy, ns in zip(floor_y, floor_ns):
        label = f"{ns/1000:.1f} µs" if ns >= 1000 else f"{ns:.0f} ns"
        ax.text(ns * 1.08, yy - h * 0.22,
                f"C floor: {label}", va="center", fontsize=7.5, color=COLORS["c"])

    # Side annotation for bf_match insight
    for e in E2E:
        if "bf_match" in e["name"] and e["c_floor_ns"] is not None:
            idx = E2E.index(e)
            ax.annotate(
                "Rust is 2× faster\nthan raw C hamming loop\n(cross-check overhead)",
                xy=(e["rust_ns"], y[idx]),
                xytext=(e["rust_ns"] * 3, y[idx] + 0.8),
                fontsize=7.5,
                color="#555",
                arrowprops={"arrowstyle": "->", "color": "#999", "lw": 0.8},
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {output_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("-o", "--outdir", default=".",
                        help="Output directory (default: current dir)")
    args = parser.parse_args()

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise SystemExit("matplotlib is required: pip install matplotlib")

    plot_primitives(os.path.join(outdir, "benchmarks_primitives.png"))
    plot_e2e(os.path.join(outdir, "benchmarks_e2e.png"))


if __name__ == "__main__":
    main()
