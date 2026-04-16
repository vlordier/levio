#!/usr/bin/env python3
"""
LEVIO e2e timing + heap-allocation visualisation.

Two-panel figure:
  Left  — timing (ns/call, log scale), Rust measured + C primitive floor
  Right — heap bytes per call, cold vs warm (C = 0 throughout)

Timing data : cargo bench (criterion, 100 samples, median)
Memory data : cargo run --example alloc_bench --release (counting GlobalAlloc)

Usage:
    python3 plot_e2e_memory.py
    python3 plot_e2e_memory.py -o out.png
"""

import argparse

# ── Data ──────────────────────────────────────────────────────────────────────

# Each entry:
#   name        - display label (may contain \\n for wrapping)
#   rust_ns     - measured Rust median time (ns)
#   c_floor_ns  - minimum C cost (inner primitive calls), None if not applicable
#   cold_bytes  - heap allocated on first / setup call  (Rust)
#   warm_bytes  - heap allocated on each subsequent call (Rust; C = 0 always)
ROWS: list[dict] = [
    {
        "name":        "orb_detect\n(160×120)",
        "rust_ns":     20_168.0,
        "c_floor_ns":  None,
        "cold_bytes":  77_312,
        "warm_bytes":  0,
        "cold_note":   "4 scratch Vec pre-alloc\n(candidates, blur×2, scored)",
    },
    {
        "name":        "bf_match\n(200×200 feats)",
        "rust_ns":     22_099.0,
        "c_floor_ns":  200 * 200 * 1.0,
        "cold_bytes":  3_872,
        "warm_bytes":  0,
        "cold_note":   "forward + reverse\nscratch Vec (200 feats)",
    },
    {
        "name":        "imu_preintegrate\n(200 steps)",
        "rust_ns":     4_840.0,
        "c_floor_ns":  200 * 17.5,
        "cold_bytes":  0,
        "warm_bytes":  0,
        "cold_note":   None,
    },
    {
        "name":        "triangulate_point",
        "rust_ns":     446.0,
        "c_floor_ns":  None,
        "cold_bytes":  0,
        "warm_bytes":  0,
        "cold_note":   None,
    },
    {
        "name":        "SVD 3×3",
        "rust_ns":     164.0,
        "c_floor_ns":  None,
        "cold_bytes":  72,
        "warm_bytes":  72,
        "cold_note":   "U + V Matrix\n(2 × 36 B, every call)",
    },
    {
        "name":        "solver/gaussian\n3×3",
        "rust_ns":     45.0,
        "c_floor_ns":  None,
        "cold_bytes":  0,
        "warm_bytes":  0,
        "cold_note":   None,
    },
]

COLORS = {
    "rust":   "#6b4fbb",
    "floor":  "#aac4e0",
    "cold":   "#e07b39",
    "warm":   "#3d8fd1",
    "zero":   "#d0d0d0",
}
BAR_ALPHA = 0.88


def plot(output_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np

    names     = [r["name"]       for r in ROWS]
    rust_ns   = [r["rust_ns"]    for r in ROWS]
    floors    = [r["c_floor_ns"] for r in ROWS]
    cold_b    = [r["cold_bytes"] for r in ROWS]
    warm_b    = [r["warm_bytes"] for r in ROWS]

    n = len(ROWS)
    y = np.arange(n)
    h = 0.40

    fig, (ax_t, ax_m) = plt.subplots(
        1, 2,
        figsize=(15, 6),
        gridspec_kw={"width_ratios": [1.6, 1]},
    )
    fig.suptitle(
        "LEVIO end-to-end — Rust timing + heap allocation",
        fontsize=13, fontweight="bold",
    )

    # ── Panel A: timing ───────────────────────────────────────────────────────
    ax_t.set_title("A.  Time / call  (log scale)", fontsize=11)

    bars_rust = ax_t.barh(y, rust_ns, h, color=COLORS["rust"],
                          alpha=BAR_ALPHA, label="Rust (measured)")

    floor_y  = [yy for yy, f in zip(y, floors) if f is not None]
    floor_ns = [f  for f in floors              if f is not None]
    if floor_y:
        ax_t.barh(floor_y, floor_ns, h * 0.42,
                  color=COLORS["floor"], alpha=0.95,
                  edgecolor=COLORS["cold"], linewidth=1.2,
                  label="C floor (primitives only)")

    ax_t.set_xscale("log")
    ax_t.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v/1000:.0f} µs" if v >= 1000 else f"{v:.0f} ns"
    ))
    ax_t.set_yticks(y)
    ax_t.set_yticklabels(names, fontsize=10)
    ax_t.set_xlabel("time / call")
    ax_t.legend(fontsize=9, loc="lower right")
    ax_t.grid(axis="x", which="both", linestyle="--", alpha=0.35)
    ax_t.set_axisbelow(True)

    for bar, ns in zip(bars_rust, rust_ns):
        label = f"{ns/1000:.1f} µs" if ns >= 1000 else f"{ns:.0f} ns"
        ax_t.text(bar.get_width() * 1.12, bar.get_y() + bar.get_height() / 2,
                  label, va="center", fontsize=8,
                  color=COLORS["rust"], fontweight="bold")

    for yy, ns in zip(floor_y, floor_ns):
        label = f"{ns/1000:.1f} µs" if ns >= 1000 else f"{ns:.0f} ns"
        ax_t.text(ns * 0.82, yy - h * 0.28,
                  f"C floor: {label}", va="center", fontsize=7,
                  color="#b05020")

    # ── Panel B: memory ───────────────────────────────────────────────────────
    ax_m.set_title("B.  Heap bytes / call  (C = 0 always)", fontsize=11)

    # cold bars (background)
    for i, (cb, wb) in enumerate(zip(cold_b, warm_b)):
        if cb > 0:
            ax_m.barh(y[i], cb, h, color=COLORS["cold"],
                      alpha=0.35, label="cold (one-time setup)" if i == 0 else "")

    # warm bars (foreground)
    warm_vals = [wb if wb > 0 else 0 for wb in warm_b]

    bars_warm = ax_m.barh(y, warm_vals, h * 0.65, color=COLORS["warm"],
                          alpha=BAR_ALPHA, label="warm (per-call)")

    # zero-annotation for truly-zero cold ops
    for i, (cb, wb) in enumerate(zip(cold_b, warm_b)):
        if cb == 0 and wb == 0:
            ax_m.text(80, y[i], "0 B", va="center", fontsize=8,
                      color="#888", fontstyle="italic")

    # annotate non-zero warm bars
    for bar, wb in zip(bars_warm, warm_b):
        if wb > 0:
            ax_m.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2,
                      f"{wb} B  (warm, every call)", va="center", fontsize=8,
                      color=COLORS["warm"], fontweight="bold")

    # annotate cold-only (warm=0) non-zero cold bars
    for i, (cb, wb) in enumerate(zip(cold_b, warm_b)):
        if cb > 0 and wb == 0:
            label = f"{cb:,} B" if cb < 1024 else f"{cb/1024:.1f} KB"
            note  = ROWS[i].get("cold_note", "")
            ax_m.text(cb + cb * 0.05, y[i],
                      f"cold: {label}\n{note}" if note else f"cold: {label}",
                      va="center", fontsize=7.5, color=COLORS["cold"])
        elif cb > 0 and wb > 0:
            note  = ROWS[i].get("cold_note", "")
            ax_m.text(cb + cb * 0.05, y[i] + h * 0.6,
                      note if note else "",
                      va="bottom", fontsize=7.5, color=COLORS["cold"])

    max_cold = max(cold_b) if max(cold_b) > 0 else 1000
    ax_m.set_xlim(0, max_cold * 2.2)
    ax_m.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v/1024:.0f} KB" if v >= 1024 else f"{int(v)} B"
    ))
    ax_m.set_yticks(y)
    ax_m.set_yticklabels(names, fontsize=10)
    ax_m.set_xlabel("heap bytes")
    ax_m.legend(fontsize=9, loc="upper right")
    ax_m.grid(axis="x", linestyle="--", alpha=0.35)
    ax_m.set_axisbelow(True)

    # C = 0 annotation
    ax_m.text(0.98, 0.02,
              "C: 0 B on every call\n(stack-only throughout)",
              transform=ax_m.transAxes, ha="right", va="bottom",
              fontsize=8, color=COLORS["cold"],
              bbox={"boxstyle": "round,pad=0.3", "fc": "white",
                    "ec": COLORS["cold"], "alpha": 0.85})

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("-o", "--output", default="benchmarks_e2e_memory.png")
    args = parser.parse_args()

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise SystemExit("matplotlib is required: pip install matplotlib")

    plot(args.output)


if __name__ == "__main__":
    main()
