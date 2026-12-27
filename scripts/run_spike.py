#!/usr/bin/env python3
"""Ten-protein spike: does ESM-2 zero-shot separate known drivers from random missense?

What this does, end to end:
  1. reads a small hand-curated set of well-known driver mutations
  2. fetches the canonical sequences from UniProt (cached)
  3. VALIDATES that every stated wild-type residue matches the sequence
  4. generates matched random missense variants as controls
  5. scores everything with ESM-2 masked marginals
  6. writes a CSV and a figure, and prints the breakdown that matters

What to look for in the output: tumour suppressor drivers should score clearly
more negative than random controls. Several oncogene hotspots will not. That
asymmetry is the whole point of the project - conservation-based scores detect
"this breaks the protein", and oncogene drivers are gain-of-function.

Usage:
    python scripts/run_spike.py                      # 650M model, auto device
    python scripts/run_spike.py --model esm2_t12_35M_UR50D   # fast smoke test
    python scripts/run_spike.py --device cpu         # if MPS misbehaves
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.esm_zeroshot import ESMScorer  # noqa: E402
from src.uniprot import load_sequences, validate_variants  # noqa: E402

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def read_drivers(path: Path) -> list[dict]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["position"] = int(r["position"])
        r["label"] = 1
        r["category"] = f"{r['gene_role']} driver"
    return rows


def make_random_controls(
    drivers: list[dict],
    sequences: dict[str, str],
    per_gene: int,
    seed: int,
) -> list[dict]:
    """Random missense variants in the same proteins, avoiding driver positions.

    These are deliberately naive controls. In the real pipeline your negatives
    come from observed somatic mutations in the same genes (see README), which
    is a much harder and more honest comparison.
    """
    rng = np.random.default_rng(seed)
    by_gene: dict[tuple[str, str], set[int]] = {}
    roles: dict[tuple[str, str], str] = {}
    for d in drivers:
        key = (d["gene"], d["uniprot"])
        by_gene.setdefault(key, set()).add(d["position"])
        roles[key] = d["gene_role"]

    controls: list[dict] = []
    for (gene, acc), taken in by_gene.items():
        seq = sequences[acc]
        # Only sample positions holding a standard amino acid.
        candidates = [
            p for p in range(1, len(seq) + 1)
            if p not in taken and seq[p - 1] in AMINO_ACIDS
        ]
        chosen = rng.choice(candidates, size=min(per_gene, len(candidates)), replace=False)
        for pos in sorted(int(p) for p in chosen):
            wt = seq[pos - 1]
            mut = str(rng.choice([a for a in AMINO_ACIDS if a != wt]))
            controls.append({
                "gene": gene,
                "uniprot": acc,
                "position": pos,
                "wt_aa": wt,
                "mut_aa": mut,
                "gene_role": roles[(gene, acc)],
                "note": "random control",
                "label": 0,
                "category": "Random control",
            })
    return controls


def summarise(rows: list[dict]) -> None:
    cats: dict[str, list[float]] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["score"])

    print("\n" + "=" * 62)
    print("ZERO-SHOT ESM-2 SCORES  (more negative = more disruptive)")
    print("=" * 62)
    print(f"{'category':<22}{'n':>4}{'mean':>10}{'median':>10}{'min':>10}")
    print("-" * 62)
    for cat in ["TSG driver", "Oncogene driver", "Random control"]:
        vals = cats.get(cat)
        if not vals:
            continue
        a = np.array(vals)
        print(f"{cat:<22}{len(a):>4}{a.mean():>10.2f}{np.median(a):>10.2f}{a.min():>10.2f}")

    ctrl = np.array(cats.get("Random control", []))
    print("\nPer-variant driver scores (sorted, most disruptive first):")
    drivers = sorted(
        [r for r in rows if r["label"] == 1], key=lambda r: r["score"]
    )
    for r in drivers:
        tag = ""
        if ctrl.size:
            pct = (ctrl < r["score"]).mean() * 100
            tag = f"   [{pct:5.1f}% of controls score lower]"
        variant = f"{r['wt_aa']}{r['position']}{r['mut_aa']}"
        print(
            f"  {r['gene']:<8}{variant:<9}{r['gene_role']:<10}"
            f"{r['score']:>8.2f}{tag}"
        )

    print(
        "\nRead the oncogene rows against the TSG rows. If some oncogene hotspots\n"
        "sit inside the control distribution while TSG drivers sit well below it,\n"
        "you have reproduced the central finding on day one. Put it in the README."
    )


def plot(rows: list[dict], out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping figure")
        return

    order = ["Random control", "Oncogene driver", "TSG driver"]
    colors = {"Random control": "#999999", "Oncogene driver": "#d1495b", "TSG driver": "#2e6f95"}
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, cat in enumerate(order):
        vals = [r["score"] for r in rows if r["category"] == cat]
        if not vals:
            continue
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax.scatter(np.array(vals), i + jitter, s=28, alpha=0.75,
                   color=colors[cat], edgecolor="white", linewidth=0.5)
        ax.scatter([np.median(vals)], [i], marker="|", s=600, color="black", zorder=3)

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel("ESM-2 zero-shot log-likelihood ratio  (mutant vs wild-type)")
    ax.set_title("Ten-protein spike: zero-shot separation of known drivers")
    ax.axvline(0, color="#cccccc", linewidth=1, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"\nFigure written to {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="esm2_t33_650M_UR50D",
                    help="ESM-2 checkpoint (use esm2_t12_35M_UR50D for a fast smoke test)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--controls-per-gene", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drivers", type=Path, default=ROOT / "data" / "spike_drivers.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "spike_scores.csv")
    args = ap.parse_args()

    print("Step 1/5  reading curated driver set")
    drivers = read_drivers(args.drivers)
    print(f"  {len(drivers)} drivers across {len({d['gene'] for d in drivers})} genes")

    print("\nStep 2/5  fetching sequences from UniProt")
    accessions = [d["uniprot"] for d in drivers]
    sequences = load_sequences(accessions, cache_path=ROOT / "data" / "raw" / "sequences.json")
    for acc, seq in sequences.items():
        print(f"  {acc}  {len(seq):>5} aa")

    print("\nStep 3/5  validating wild-type residues against the sequences")
    problems = validate_variants(drivers, sequences)
    if problems:
        print("\n  VALIDATION FAILED - do not trust any downstream number:")
        for p in problems:
            print(f"    - {p}")
        print(
            "\n  Usual cause: an isoform or numbering-convention mismatch.\n"
            "  EGFR is the classic trap (precursor vs mature numbering).\n"
            "  Fix the table or the accession before continuing."
        )
        return 1
    print(f"  all {len(drivers)} variants matched the reference sequence")

    print("\nStep 4/5  generating random missense controls")
    controls = make_random_controls(drivers, sequences, args.controls_per_gene, args.seed)
    print(f"  {len(controls)} controls")

    variants = drivers + controls
    print(f"\nStep 5/5  scoring {len(variants)} variants with {args.model}")
    scorer = ESMScorer(model_name=args.model, device=args.device)
    scores = scorer.score(variants, sequences)
    for v, s in zip(variants, scores):
        v["score"] = s

    # Record the run's settings in the CSV itself. Without this you cannot tell
    # two results files apart a week later, and the robustness sweep depends on it.
    for v in variants:
        v["model"] = args.model
        v["seed"] = args.seed

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["gene", "uniprot", "position", "wt_aa", "mut_aa",
              "gene_role", "category", "label", "note", "score", "model", "seed"]
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for v in variants:
            writer.writerow({k: v.get(k, "") for k in fields})
    print(f"\nScores written to {args.out}")

    summarise(variants)
    plot(variants, args.out.parent / "spike_scores.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())