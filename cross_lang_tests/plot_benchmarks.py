#!/usr/bin/env python3
"""
LEVIO benchmark visualisation.

Produces a 3-panel figure comparing C, Python, and Rust for:
  1. Throughput (ns / call, log scale)
  2. Speedup vs Python
  3. Heap bytes allocated per Python call (C / Rust = 0 — stack only)

Timing data
-----------
C and Rust timings come from actual benchmark runs (recorded below).
Python timings are measured live with timeit so the plot always reflects
the current machine.

Memory data
-----------
Python heap per call is measured with tracemalloc.reset_peak() (Python 3.9+).
C and Rust are stack-only (zero heap per call by design).

Usage
-----
    python3 plot_benchmarks.py              # saves benchmarks.png
    python3 plot_benchmarks.py -o out.pdf   # custom output path
"""

import argparse
import sys
import timeit
import tracemalloc

# ── Benchmark subjects (imported from sibling module) ─────────────────────────

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/python")
from test_numerics import (  # noqa: E402
    hamming_u32,
    mat3_mul,
    mat3_transpose,
    rodrigues_exp,
    skew,
)

# ── Hardcoded C and Rust timings (ns/call) from benchmark runs ────────────────
# Collected on Apple M-series (arm64), -O2 / release build.
# Re-run `make bench` and `cargo test --release -- --nocapture` to refresh.

C_NS: dict[str, float] = {
    "rodrigues_exp": 8.5,
    "hamming":       0.6,
    "mat3_mul":      2.4,
    "skew":          2.4,
}

RUST_NS: dict[str, float] = {
    "rodrigues_exp": 8.7,
    "hamming":       1.2,
    "mat3_mul":      5.1,
    "skew":          3.3,
    "mat3_transpose": 4.2,
}

# ── Function definitions used by timeit and tracemalloc ───────────────────────

OMEGA = [0.1, 0.2, 0.3]
DESC0 = [0xDEAD_BEEF] * 8
DESC1 = [0xCAFE_BABE] * 8
A9 = [float(i) for i in range(1, 10)]
B9 = [float(9 - i) for i in range(9)]
V3 = [1.0, 2.0, 3.0]

PY_SUBJECTS: dict[str, tuple] = {
    # name: (callable, args)
    "rodrigues_exp":  (rodrigues_exp,   (OMEGA,)),
    "hamming":        (hamming_u32,     (DESC0, DESC1)),
    "mat3_mul":       (mat3_mul,        (A9, B9)),
    "skew":           (skew,            (V3,)),
    "mat3_transpose": (mat3_transpose,  (A9,)),
}

REPEATS = 100_000


def _measure_python_ns(fn, args) -> float:
    """Return median ns/call over REPEATS repetitions."""
    elapsed = timeit.timeit(lambda: fn(*args), number=REPEATS)
    return elapsed / REPEATS * 1e9


def _measure_python_heap(fn, args) -> int:
    """Return peak heap bytes for a single call (tracemalloc)."""
    tracemalloc.start()
    fn(*args)           # warm up (ignore first call)
    tracemalloc.reset_peak()
    fn(*args)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


# ── Data collection ───────────────────────────────────────────────────────────

def collect() -> dict:
    print("Measuring Python timings…", flush=True)
    py_ns: dict[str, float] = {}
    py_heap: dict[str, int] = {}
    for name, (fn, args) in PY_SUBJECTS.items():
        ns = _measure_python_ns(fn, args)
        heap = _measure_python_heap(fn, args)
        py_ns[name] = ns
        py_heap[name] = heap
        print(f"  {name:<18}  {ns:8.1f} ns/call   heap {heap} B")
    return {"py_ns": py_ns, "py_heap": py_heap}


# ── Plot ──────────────────────────────────────────────────────────────────────

COLORS = {
    "C":      "#e07b39",   # warm orange
    "Rust":   "#6b4fbb",   # purple
    "Python": "#3d8fd1",   # blue
}

BAR_ALPHA = 0.88


def plot(data: dict, output_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np

    py_ns   = data["py_ns"]
    py_heap = data["py_heap"]

    # Functions that appear in all three languages
    all_three = sorted(
        set(C_NS) & set(RUST_NS) & set(py_ns),
        key=lambda k: py_ns[k],
        reverse=True,
    )
    # Functions that appear in Rust + Python only (not C)
    rust_py = sorted(
        (set(RUST_NS) & set(py_ns)) - set(C_NS),
        key=lambda k: py_ns[k],
        reverse=True,
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5.5),
        gridspec_kw={"width_ratios": [2, 1, 1]},
    )
    fig.suptitle(
        "LEVIO numerical primitives — C vs Rust vs Python",
        fontsize=14, fontweight="bold", y=1.01,
    )

    # ── Panel 1: throughput (ns/call, log scale) ──────────────────────────────
    ax = axes[0]
    ax.set_title("Throughput  (ns / call, log scale)", fontsize=11)

    groups = all_three + rust_py
    n = len(groups)
    x = np.arange(n)
    w = 0.25

    c_vals    = [C_NS.get(g, None)    for g in groups]
    rust_vals = [RUST_NS.get(g, None) for g in groups]
    py_vals   = [py_ns.get(g, None)   for g in groups]

    def _bar(ax, positions, values, color, label, offset):
        xs = [p + offset for p, v in zip(positions, values) if v is not None]
        ys = [v for v in values if v is not None]
        return ax.bar(xs, ys, w, color=color, alpha=BAR_ALPHA, label=label)

    _bar(ax, x, c_vals,    COLORS["C"],      "C",      -w)
    _bar(ax, x, rust_vals, COLORS["Rust"],   "Rust",    0)
    _bar(ax, x, py_vals,   COLORS["Python"], "Python", +w)

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v:g}" if v >= 1 else f"{v:.2g}"
    ))
    ax.set_ylabel("ns / call")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=20, ha="right", fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis="y", which="both", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    # Annotate bars with exact values
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)

    # ── Panel 2: speedup vs Python ────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_title("Speedup vs Python  (×, log scale)", fontsize=11)

    speedup_groups = all_three + rust_py
    sy_c    = [py_ns[g] / C_NS[g]    if g in C_NS    else None for g in speedup_groups]
    sy_rust = [py_ns[g] / RUST_NS[g] if g in RUST_NS else None for g in speedup_groups]

    xsp = np.arange(len(speedup_groups))
    wsp = 0.35

    def _hbar(ax, ys, values, color, label, offset):
        ys2 = [y + offset for y, v in zip(ys, values) if v is not None]
        xs2 = [v for v in values if v is not None]
        return ax.barh(ys2, xs2, wsp, color=color, alpha=BAR_ALPHA, label=label)

    _hbar(ax2, xsp, sy_c,    COLORS["C"],    "C",    +wsp/2)
    _hbar(ax2, xsp, sy_rust, COLORS["Rust"], "Rust", -wsp/2)

    ax2.set_xscale("log")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax2.set_yticks(xsp)
    ax2.set_yticklabels(speedup_groups, fontsize=9)
    ax2.axvline(1, color="grey", linestyle="--", linewidth=0.8)
    ax2.legend(fontsize=9)
    ax2.grid(axis="x", which="both", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("× faster than Python")

    for bars in ax2.containers:
        ax2.bar_label(bars, fmt="%.0f×", fontsize=7, padding=2)

    # ── Panel 3: heap bytes per Python call ───────────────────────────────────
    ax3 = axes[2]
    ax3.set_title("Heap allocated per call\n(C & Rust = 0, stack only)", fontsize=11)

    heap_groups = sorted(py_heap, key=lambda k: py_heap[k], reverse=True)
    hy = np.arange(len(heap_groups))
    hvals = [py_heap[g] for g in heap_groups]

    bars3 = ax3.barh(hy, hvals, 0.55, color=COLORS["Python"], alpha=BAR_ALPHA, label="Python")
    ax3.set_yticks(hy)
    ax3.set_yticklabels(heap_groups, fontsize=9)
    ax3.set_xlabel("bytes")
    ax3.grid(axis="x", linestyle="--", alpha=0.4)
    ax3.set_axisbelow(True)
    ax3.bar_label(bars3, fmt="%d B", fontsize=7, padding=2)

    # Zero-line annotation
    ax3.axvline(0, color="grey", linewidth=0.8)
    ax3.text(
        0.97, 0.96,
        "C / Rust:\n0 B (all stack)",
        transform=ax3.transAxes,
        ha="right", va="top",
        fontsize=8, color=COLORS["C"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": COLORS["C"], "alpha": 0.8},
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {output_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("-o", "--output", default="benchmarks.png",
                        help="Output path (PNG or PDF, default: benchmarks.png)")
    args = parser.parse_args()

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        sys.exit("matplotlib is required: pip install matplotlib")

    data = collect()
    plot(data, args.output)


if __name__ == "__main__":
    main()
