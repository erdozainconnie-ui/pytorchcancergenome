#!/usr/bin/env python3
"""Robustness analysis for the spike results.

Answers three questions the raw figure cannot:

  1. Does the pattern survive across model sizes, or is it an artefact of one
     checkpoint?
  2. Does it survive changing the random control seed?
  3. Does it survive normalising within each protein?

Question 3 is the important one. The raw plot pools controls from every gene,
mixing EGFR's 1210 largely unconstrained positions with KRAS's 189 highly
constrained ones. If the oncogene signal is really just "oncogenes in this set
happen to live in deeply conserved ancient folds", it will vanish once each
driver is scored against controls from its own protein.

Usage:
    python scripts/analyze_spike.py results/spike_*.csv
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import mannwhitneyu
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


def load(paths: list[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        if "model" not in df.columns:
            df["model"] = Path(p).stem
        if "seed" not in df.columns:
            df["seed"] = -1
        df["source_file"] = Path(p).name
        frames.append(df)
    if not frames:
        raise SystemExit("No results files matched.")
    return pd.concat(frames, ignore_index=True)


def percentile_within_gene(df: pd.DataFrame) -> pd.DataFrame:
    """For each driver, what fraction of controls IN THE SAME PROTEIN score lower?

    0   = more disruptive than every control in its own protein
    50  = indistinguishable from a random change in that protein
    100 = less disruptive than every control

    This is the protein-level normalisation. It removes the confound that some
    proteins are globally more constrained than others.
    """
    out = []
    for (model, seed, gene), block in df.groupby(["model", "seed", "gene"], sort=False):
        controls = block.loc[block["label"] == 0, "score"].to_numpy()
        drivers = block.loc[block["label"] == 1]
        if controls.size == 0:
            continue
        for _, row in drivers.iterrows():
            r = row.to_dict()
            r["pct_within_gene"] = float((controls < row["score"]).mean() * 100)
            r["n_controls"] = int(controls.size)
            out.append(r)
    return pd.DataFrame(out)


def mw(a: np.ndarray, b: np.ndarray) -> str:
    """One-sided Mann-Whitney: is `a` shifted lower than `b`?"""
    if not HAVE_SCIPY:
        return "scipy not installed"
    if len(a) < 3 or len(b) < 3:
        return "n too small"
    u, p = mannwhitneyu(a, b, alternative="less")
    # Rank-biserial correlation: an effect size that is readable at small n.
    rb = 1 - (2 * u) / (len(a) * len(b))
    return f"p={p:.4f}  effect={rb:+.2f}"


def report_raw(df: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("1. RAW SCORES  (pooled controls - the view in the original figure)")
    print("=" * 78)
    for (model, seed), block in df.groupby(["model", "seed"], sort=False):
        ctrl = block.loc[block["category"] == "Random control", "score"].to_numpy()
        print(f"\n{model}  (seed {seed}, {len(ctrl)} controls)")
        print(f"  {'category':<20}{'n':>4}{'median':>10}{'vs controls':>28}")
        for cat in ["TSG driver", "Oncogene driver", "Random control"]:
            vals = block.loc[block["category"] == cat, "score"].to_numpy()
            if vals.size == 0:
                continue
            test = "" if cat == "Random control" else mw(vals, ctrl)
            print(f"  {cat:<20}{vals.size:>4}{np.median(vals):>10.2f}{test:>28}")


def report_normalised(pct: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("2. NORMALISED WITHIN PROTEIN  (the honest comparison)")
    print("=" * 78)
    print("   Percentile of each driver against controls from its OWN protein.")
    print("   50 means indistinguishable from a random change in that protein.\n")

    for (model, seed), block in pct.groupby(["model", "seed"], sort=False):
        n_ctrl = int(block["n_controls"].median())
        print(f"{model}  (seed {seed}, ~{n_ctrl} controls per gene)")
        for role in ["TSG", "Oncogene"]:
            vals = block.loc[block["gene_role"] == role, "pct_within_gene"].to_numpy()
            if vals.size == 0:
                continue
            print(f"  {role + ' drivers':<20}{vals.size:>4}"
                  f"  median percentile {np.median(vals):>6.1f}")
        tsg = block.loc[block["gene_role"] == "TSG", "pct_within_gene"].to_numpy()
        onc = block.loc[block["gene_role"] == "Oncogene", "pct_within_gene"].to_numpy()
        if tsg.size >= 3 and onc.size >= 3:
            print(f"  oncogene lower than TSG?  {mw(onc, tsg)}")
        print()

    if n_ctrl < 30:
        print("  WARNING: with fewer than ~30 controls per gene the percentile is\n"
              "  very coarse. Rerun with --controls-per-gene 50.\n")


def aggregate_variants(pct: pd.DataFrame, model: str) -> pd.DataFrame:
    """Collapse a variant's percentile across seeds into median and range."""
    block = pct[pct["model"] == model].copy()
    block["variant"] = (block["gene"] + " " + block["wt_aa"]
                        + block["position"].astype(int).astype(str) + block["mut_aa"])
    agg = (block.groupby(["variant", "gene_role"], as_index=False)
                .agg(raw=("score", "median"),
                     pct_median=("pct_within_gene", "median"),
                     pct_min=("pct_within_gene", "min"),
                     pct_max=("pct_within_gene", "max"),
                     n_runs=("pct_within_gene", "size")))
    return agg.sort_values("pct_median")


def report_per_variant(pct: pd.DataFrame) -> None:
    print("=" * 78)
    print("3. PER-VARIANT  (largest model, median across seeds)")
    print("=" * 78)
    biggest = sorted(pct["model"].unique(), key=lambda m: len(m))[-1]
    agg = aggregate_variants(pct, biggest)
    n_runs = int(agg["n_runs"].max())
    print(f"   {biggest}   ({n_runs} run(s) aggregated)\n")
    print(f"   {'variant':<16}{'role':<10}{'raw':>8}{'median pct':>12}{'range':>14}")
    for _, r in agg.iterrows():
        rng = (f"{r['pct_min']:.0f}-{r['pct_max']:.0f}" if n_runs > 1 else "")
        print(f"   {r['variant']:<16}{r['gene_role']:<10}{r['raw']:>8.2f}"
              f"{r['pct_median']:>12.1f}{rng:>14}")
    if n_runs > 1:
        print("\n   'range' is the spread across seeds. A variant whose range straddles\n"
              "   50 is not reliably placed; one with a tight range is.")


def plot(pct: pd.DataFrame, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    models = list(dict.fromkeys(pct["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4), sharey=True)
    if len(models) == 1:
        axes = [axes]
    colors = {"Oncogene": "#d1495b", "TSG": "#2e6f95"}
    rng = np.random.default_rng(0)

    for ax, model in zip(axes, models):
        # One point per variant: the median across seeds, not one point per run.
        block = aggregate_variants(pct, model)
        for i, role in enumerate(["TSG", "Oncogene"]):
            vals = block.loc[block["gene_role"] == role, "pct_median"].to_numpy()
            if vals.size == 0:
                continue
            ax.scatter(vals, i + rng.normal(0, 0.06, vals.size), s=34, alpha=0.8,
                       color=colors[role], edgecolor="white", linewidth=0.5)
            ax.scatter([np.median(vals)], [i], marker="|", s=600, color="black", zorder=3)
        ax.axvline(50, color="#cccccc", linewidth=1, zorder=0)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["TSG", "Oncogene"])
        ax.set_xlim(-5, 105)
        ax.set_xlabel("percentile within own protein")
        ax.set_title(model.replace("esm2_", "").replace("_UR50D", ""), fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Driver scores normalised against controls from the same protein",
                 fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"\nFigure written to {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="one or more spike results CSVs (globs ok)")
    ap.add_argument("--out", type=Path, default=Path("results/normalised.png"))
    args = ap.parse_args()

    paths: list[str] = []
    for pattern in args.results:
        paths.extend(sorted(glob.glob(pattern)) or [pattern])

    df = load(paths)
    print(f"Loaded {len(df)} rows from {len(paths)} file(s)")
    if not HAVE_SCIPY:
        print("NOTE: scipy not installed, skipping significance tests. pip install scipy")

    report_raw(df)
    pct = percentile_within_gene(df)
    if pct.empty:
        print("\nNo drivers with matching controls - nothing to normalise.")
        return 1
    report_normalised(pct)
    report_per_variant(pct)
    plot(pct, args.out)

    print("\n" + "-" * 78)
    print("How to read this: with 11 TSG and 14 oncogene drivers, almost nothing\n"
          "will reach significance, and it should not. This is a smoke test, not a\n"
          "study. What you are looking for is whether the DIRECTION is stable across\n"
          "model sizes and seeds. A pattern that flips between runs is noise.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())