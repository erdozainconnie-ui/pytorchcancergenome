#!/usr/bin/env python3
"""Stage 7: does the stage 1 finding survive at scale?

Stage 1 asked, on 25 hand-picked variants: does conservation-based scoring
detect tumour-suppressor drivers but miss oncogene drivers? It said yes.

This asks the same question with 22,870 variants and real passengers instead of
random controls.

The metric is PER-GENE AUROC: within one protein, does the score rank that
protein's hotspots above its own non-hotspot somatic missense? That is the
direct generalisation of stage 1's "percentile within own protein" - it removes
the confound that some proteins are globally more conserved than others, which
pooled metrics silently absorb.

Usage:
    python scripts/analyze_predictions.py
    python scripts/analyze_predictions.py --min-pos 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from scipy.stats import mannwhitneyu
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

PRED_COLS = {
    "zero_shot_pred": "zero-shot ESM",
    "embedding_pred": "ESM embedding probe",
    "gbm_pred": "gradient boosting",
    "blosum_pred": "BLOSUM62",
}


def per_gene_metrics(df: pd.DataFrame, col: str,
                     min_pos: int, min_neg: int) -> pd.DataFrame:
    """AUROC and AUPRC computed within each gene separately."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows = []
    for gene, block in df.groupby("gene", sort=False):
        block = block.dropna(subset=[col])
        y = block["label"].to_numpy()
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        if n_pos < min_pos or n_neg < min_neg:
            continue
        s = block[col].to_numpy(dtype=float)
        rows.append({
            "gene": gene,
            "gene_role": block["gene_role"].iloc[0] if block["gene_role"].notna().any() else "",
            "n_pos": n_pos, "n_neg": n_neg,
            "auroc": roc_auc_score(y, s),
            "auprc": average_precision_score(y, s),
            "prevalence": y.mean(),
        })
    return pd.DataFrame(rows)


def mw(a: np.ndarray, b: np.ndarray) -> str:
    """One-sided Mann-Whitney: is `a` shifted HIGHER than `b`?"""
    if not HAVE_SCIPY:
        return "scipy not installed"
    if len(a) < 3 or len(b) < 3:
        return f"n too small (={len(a)},{len(b)})"
    u, p = mannwhitneyu(a, b, alternative="greater")
    rb = (2 * u) / (len(a) * len(b)) - 1
    return f"p={p:.4f}  effect={rb:+.2f}"


def report(g: pd.DataFrame, label: str) -> None:
    tsg = g.loc[g["gene_role"] == "TSG", "auroc"].to_numpy()
    onc = g.loc[g["gene_role"] == "Oncogene", "auroc"].to_numpy()
    print(f"\n{label}")
    print(f"  {'all genes':<22}{len(g):>4}  median AUROC {g['auroc'].median():.3f}")
    if tsg.size:
        print(f"  {'tumour suppressors':<22}{tsg.size:>4}  median AUROC {np.median(tsg):.3f}")
    if onc.size:
        print(f"  {'oncogenes':<22}{onc.size:>4}  median AUROC {np.median(onc):.3f}")
    if tsg.size >= 3 and onc.size >= 3:
        print(f"  TSG better than oncogene?  {mw(tsg, onc)}")


def plot(g: pd.DataFrame, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    roles = ["TSG", "Oncogene"]
    colors = {"TSG": "#2e6f95", "Oncogene": "#d1495b"}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, role in enumerate(roles):
        vals = g.loc[g["gene_role"] == role, "auroc"].to_numpy()
        if not vals.size:
            continue
        ax.scatter(vals, i + rng.normal(0, 0.07, vals.size), s=34, alpha=0.75,
                   color=colors[role], edgecolor="white", linewidth=0.5)
        ax.scatter([np.median(vals)], [i], marker="|", s=600, color="black", zorder=3)
    ax.axvline(0.5, color="#cccccc", linewidth=1, zorder=0)
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels(["Tumour suppressor", "Oncogene"])
    ax.set_xlabel("within-gene AUROC of zero-shot score (0.5 = no discrimination)")
    ax.set_title("Does conservation separate hotspots from passengers, per gene?")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"\nFigure written to {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path,
                    default=ROOT / "results" / "oof_predictions.csv")
    ap.add_argument("--min-pos", type=int, default=5,
                    help="genes need at least this many positives to be scored")
    ap.add_argument("--min-neg", type=int, default=10)
    ap.add_argument("--gene-roles", type=Path,
                    help="re-map oncogene/TSG labels from this TSV instead of "
                         "using the column baked into the predictions file")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "per_gene.csv")
    args = ap.parse_args()

    if not args.predictions.exists():
        print(f"No predictions at {args.predictions}. Run run_baselines.py first.")
        return 1

    df = pd.read_csv(args.predictions)
    df["gene_role"] = df["gene_role"].fillna("")

    if args.gene_roles:
        roles = pd.read_csv(args.gene_roles, sep="\t")
        mapping = dict(zip(roles["gene"], roles["role"]))
        before = df.loc[df["gene_role"].isin(["TSG", "Oncogene"]), "gene"].nunique()
        df["gene_role"] = df["gene"].map(mapping).fillna("")
        after = df.loc[df["gene_role"].isin(["TSG", "Oncogene"]), "gene"].nunique()
        n_both = df.loc[df["gene_role"] == "Both", "gene"].nunique()
        print(f"Re-mapped roles from {args.gene_roles.name}: "
              f"{before} -> {after} genes labelled Oncogene/TSG"
              + (f", {n_both} labelled Both (excluded from the comparison)"
                 if n_both else ""))
    available = [c for c in PRED_COLS if c in df.columns]
    print(f"{len(df):,} variants, {df['gene'].nunique():,} genes, "
          f"{len(available)} model(s): {', '.join(PRED_COLS[c] for c in available)}")

    print("\n" + "=" * 74)
    print(f"WITHIN-GENE DISCRIMINATION  (genes with >={args.min_pos} positives "
          f"and >={args.min_neg} negatives)")
    print("=" * 74)

    primary = None
    for col in available:
        g = per_gene_metrics(df, col, args.min_pos, args.min_neg)
        if g.empty:
            print(f"\n{PRED_COLS[col]}: no gene met the thresholds")
            continue
        report(g, PRED_COLS[col])
        if col == "zero_shot_pred" or primary is None:
            primary, primary_col = g, col

    if primary is None:
        print("\nNo gene had enough of both classes. Lower --min-pos.")
        return 1

    print("\n" + "=" * 74)
    print(f"PER-GENE DETAIL  ({PRED_COLS[primary_col]})")
    print("=" * 74)
    ranked = primary.sort_values("auroc", ascending=False)
    print(f"  {'gene':<10}{'role':<11}{'pos':>5}{'neg':>6}{'AUROC':>8}{'AUPRC':>8}")
    print("  " + "-" * 46)
    for _, r in ranked.head(12).iterrows():
        print(f"  {r['gene']:<10}{r['gene_role'] or '-':<11}{r['n_pos']:>5}"
              f"{r['n_neg']:>6}{r['auroc']:>8.3f}{r['auprc']:>8.3f}")
    print(f"  {'...':<10}")
    for _, r in ranked.tail(8).iterrows():
        print(f"  {r['gene']:<10}{r['gene_role'] or '-':<11}{r['n_pos']:>5}"
              f"{r['n_neg']:>6}{r['auroc']:>8.3f}{r['auprc']:>8.3f}")

    n_above = int((primary["auroc"] > 0.5).sum())
    print(f"\n  {n_above} of {len(primary)} genes score above 0.5 "
          f"(chance). Median {primary['auroc'].median():.3f}.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(args.out, index=False)
    print(f"  wrote {args.out}")
    plot(primary, args.out.with_name("per_gene_auroc.png"))

    print("\n" + "-" * 74)
    print("Compare against stage 1: that used 25 variants and random controls.\n"
          "This uses real passengers from the same genes. If the TSG/oncogene\n"
          "gap holds here, the finding replicated at ~900x the sample size.\n"
          "If it does not, say so - the stage 1 result was 11 vs 14 variants.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
