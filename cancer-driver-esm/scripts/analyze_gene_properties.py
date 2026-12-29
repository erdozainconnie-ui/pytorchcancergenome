#!/usr/bin/env python3
"""Stage 7b: what makes some genes separable and others not?

The oncogene/tumour-suppressor split explained almost nothing: role medians
differ by <0.1 AUROC while genes range from ~0.22 to ~0.96. So ask a better
question - which gene-level properties actually predict within-gene AUROC?

PRE-REGISTERED PREDICTION (written before running this):
    Hotspot concentration is the dominant factor. Genes whose drivers cluster
    at a few residues should separate well; genes whose drivers are spread
    across a domain should not. Concretely: spread_ratio (how dispersed the
    hotspots are relative to the passengers) should correlate NEGATIVELY with
    AUROC, and more strongly than n_pos, length or prevalence.

The script prints whether that held. A prediction stated in advance and then
shown to be wrong is worth more than a correlation found by looking.

Usage:
    python scripts/analyze_gene_properties.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from scipy.stats import spearmanr
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

FEATURES = {
    "n_pos": "hotspot variants in the gene",
    "n_neg": "passenger variants in the gene",
    "prevalence": "fraction of the gene's variants that are hotspots",
    "length": "protein length (aa)",
    "n_hotspot_residues": "distinct residues carrying hotspots",
    "variants_per_residue": "hotspot variants per hotspot residue",
    "hotspot_spread": "sd of hotspot positions / length",
    "passenger_spread": "sd of passenger positions / length",
    "spread_ratio": "hotspot_spread / passenger_spread  <- the prediction",
}


def build_table(pred: pd.DataFrame, per_gene: pd.DataFrame,
                lengths: dict[str, int]) -> pd.DataFrame:
    rows = []
    for gene, block in pred.groupby("gene", sort=False):
        if gene not in set(per_gene["gene"]):
            continue
        pos = block[block["label"] == 1]
        neg = block[block["label"] == 0]
        if len(pos) < 2 or len(neg) < 2:
            continue
        acc = block["uniprot"].iloc[0]
        L = lengths.get(acc, int(block["position"].max()))
        p_pos = pos["position"].to_numpy(dtype=float)
        p_neg = neg["position"].to_numpy(dtype=float)
        n_res = int(pos["position"].nunique())
        hs = float(np.std(p_pos)) / max(L, 1)
        ps = float(np.std(p_neg)) / max(L, 1)
        rows.append({
            "gene": gene,
            "n_pos": len(pos), "n_neg": len(neg),
            "prevalence": len(pos) / len(block),
            "length": L,
            "n_hotspot_residues": n_res,
            "variants_per_residue": len(pos) / max(n_res, 1),
            "hotspot_spread": hs,
            "passenger_spread": ps,
            "spread_ratio": hs / ps if ps > 0 else np.nan,
        })
    out = pd.DataFrame(rows).merge(
        per_gene[["gene", "auroc", "gene_role"]], on="gene", how="inner")
    return out.dropna(subset=["auroc"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path,
                    default=ROOT / "results" / "oof_predictions.csv")
    ap.add_argument("--per-gene", type=Path,
                    default=ROOT / "results" / "per_gene.csv")
    ap.add_argument("--sequences", type=Path,
                    default=ROOT / "data" / "raw" / "sequences.json")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "gene_properties.csv")
    args = ap.parse_args()

    for p in (args.predictions, args.per_gene):
        if not p.exists():
            print(f"Missing {p}. Run run_baselines.py then analyze_predictions.py.")
            return 1

    pred = pd.read_csv(args.predictions)
    per_gene = pd.read_csv(args.per_gene)
    lengths = {}
    if args.sequences.exists():
        lengths = {a: len(s) for a, s in json.loads(args.sequences.read_text()).items()
                   if s}

    df = build_table(pred, per_gene, lengths)
    print(f"{len(df)} genes with a within-gene AUROC and full properties\n")

    print("=" * 76)
    print("WHICH GENE PROPERTIES PREDICT SEPARABILITY?")
    print("=" * 76)
    print(f"{'property':<22}{'rho':>8}{'p':>10}   description")
    print("-" * 76)

    results = []
    for feat, desc in FEATURES.items():
        if feat not in df.columns:
            continue
        sub = df[[feat, "auroc"]].dropna()
        if len(sub) < 10:
            continue
        if HAVE_SCIPY:
            rho, p = spearmanr(sub[feat], sub["auroc"])
        else:
            rho = np.corrcoef(sub[feat].rank(), sub["auroc"].rank())[0, 1]
            p = float("nan")
        results.append({"property": feat, "rho": rho, "p": p, "n": len(sub)})
        print(f"{feat:<22}{rho:>8.3f}{p:>10.4f}   {desc}")

    res = pd.DataFrame(results).sort_values("rho", key=abs, ascending=False)
    n_tests = len(res)
    alpha = 0.05 / max(n_tests, 1)
    print("-" * 76)
    print(f"{n_tests} properties tested. Bonferroni threshold for 0.05 overall: "
          f"p < {alpha:.4f}")
    survivors = res[res["p"] < alpha]
    if len(survivors):
        print("  Survives correction: "
              + ", ".join(f"{r['property']} (rho={r['rho']:+.2f})"
                          for _, r in survivors.iterrows()))
    else:
        print("  Nothing survives correction. Treat everything below as exploratory.")

    print("\n" + "-" * 76)
    print("PRE-REGISTERED PREDICTION")
    print("-" * 76)
    print("  'spread_ratio correlates negatively with AUROC, more strongly than")
    print("   n_pos, length or prevalence.'")
    if "spread_ratio" in set(res["property"]):
        sr = res[res["property"] == "spread_ratio"].iloc[0]
        others = res[res["property"].isin(["n_pos", "length", "prevalence"])]
        stronger = (abs(sr["rho"]) > abs(others["rho"])).all() if len(others) else False
        print(f"\n  spread_ratio: rho = {sr['rho']:+.3f}, p = {sr['p']:.4f}")
        print(f"  direction negative?  {'YES' if sr['rho'] < 0 else 'NO'}")
        print(f"  stronger than n_pos / length / prevalence?  "
              f"{'YES' if stronger else 'NO'}")
        verdict = ("SUPPORTED" if (sr["rho"] < 0 and stronger and sr["p"] < 0.05)
                   else "NOT SUPPORTED")
        print(f"\n  Verdict: {verdict}")
        if verdict == "NOT SUPPORTED":
            print("  Write that down. A prediction made in advance and refuted is\n"
                  "  a result; the same correlation found by searching is not.")

    top = res.iloc[0]
    print("\n" + "-" * 76)
    print(f"Strongest association: {top['property']} (rho = {top['rho']:+.3f}, "
          f"p = {top['p']:.4f})")
    print("With 75 genes and 9 properties this is exploratory. Any claim from it\n"
          "needs stating as a hypothesis for future work, not as a finding.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sub = df[[top["property"], "auroc", "gene"]].dropna()
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.scatter(sub[top["property"]], sub["auroc"], s=38, alpha=0.75,
                   color="#2e6f95", edgecolor="white", linewidth=0.5)
        for _, r in sub.nlargest(3, "auroc").iterrows():
            ax.annotate(r["gene"], (r[top["property"]], r["auroc"]),
                        fontsize=8, xytext=(4, 2), textcoords="offset points")
        for _, r in sub.nsmallest(3, "auroc").iterrows():
            ax.annotate(r["gene"], (r[top["property"]], r["auroc"]),
                        fontsize=8, xytext=(4, 2), textcoords="offset points")
        ax.axhline(0.5, color="#cccccc", linewidth=1, zorder=0)
        ax.set_xlabel(top["property"])
        ax.set_ylabel("within-gene AUROC")
        ax.set_title(f"Separability vs {top['property']}  (rho={top['rho']:+.2f})")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(args.out.with_name("gene_properties.png"), dpi=160)
        print(f"Figure written to {args.out.with_name('gene_properties.png')}")
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
