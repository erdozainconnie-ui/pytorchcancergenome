#!/usr/bin/env python3
"""Stage 2: build the real variant dataset.

  positives  recurrent missense hotspots from cancerhotspots.org (+ optional CIViC)
  negatives  observed somatic missense from the PanCanAtlas MC3 MAF, in the SAME
             genes, at residues that are not hotspots

Why same-gene negatives: if positives and negatives come from different genes,
a model scores well by recognising "is this a cancer gene", which is not the
task. Every gene appearing on both sides removes that shortcut.

Usage:
    # positives only (no large download needed)
    python scripts/build_dataset.py

    # full dataset
    python scripts/build_dataset.py --mc3 data/raw/mc3.v0.2.8.PUBLIC.maf.gz

MC3 download (no registration, ~2 GB gzipped):
    https://gdc.cancer.gov/about-data/publications/pancanatlas
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import hotspots, mapping  # noqa: E402
from src.uniprot import load_sequences, validate_variants  # noqa: E402


def load_gene_roles(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open() as fh:
        return {r["gene"]: r["role"] for r in csv.DictReader(fh, delimiter="\t")}


def attach_accessions(rows: list[dict], gene_to_acc: dict[str, str]) -> list[dict]:
    out = []
    for r in rows:
        acc = gene_to_acc.get(r["gene"])
        if acc:
            out.append({**r, "uniprot": acc})
    return out


def drop_misaligned_genes(rows: list[dict], sequences: dict[str, str],
                          threshold: float) -> tuple[list[dict], dict[str, float]]:
    """Validate every row; drop whole genes whose mismatch rate is too high.

    A gene whose positions do not line up with the UniProt canonical sequence is
    almost always an isoform or numbering-convention mismatch. Keeping the rows
    that happen to match is worse than dropping the gene: those survivors are a
    biased subset, and you cannot tell which.
    """
    problems = set()
    for p in validate_variants(rows, sequences):
        problems.add(p.split(":")[0].split()[0])  # gene symbol prefix

    total: Counter = Counter()
    bad: Counter = Counter()
    for r in rows:
        total[r["gene"]] += 1
        seq = sequences.get(r["uniprot"], "")
        pos = int(r["position"])
        ok = 1 <= pos <= len(seq) and seq[pos - 1] == r["wt_aa"]
        if not ok:
            bad[r["gene"]] += 1

    rates = {g: bad[g] / total[g] for g in total}
    dropped = {g: rate for g, rate in rates.items() if rate > threshold}

    kept = []
    for r in rows:
        if r["gene"] in dropped:
            continue
        seq = sequences.get(r["uniprot"], "")
        pos = int(r["position"])
        if 1 <= pos <= len(seq) and seq[pos - 1] == r["wt_aa"]:
            kept.append(r)
    return kept, dropped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc3", type=Path, help="path to mc3.v0.2.8.PUBLIC.maf.gz")
    ap.add_argument("--civic", type=Path, help="optional CIViC release TSV")
    ap.add_argument("--gene-roles", type=Path, default=ROOT / "data" / "gene_roles.tsv")
    ap.add_argument("--min-tumor-count", type=int, default=5,
                    help="drop hotspots seen in fewer than this many tumours")
    ap.add_argument("--mismatch-threshold", type=float, default=0.2,
                    help="drop a gene if more than this fraction of its variants "
                         "fail wild-type validation")
    ap.add_argument("--mc3-filter", default=None,
                    help="keep only MAF rows whose FILTER equals this (e.g. PASS)")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data" / "processed" / "variants.csv")
    args = ap.parse_args()

    print("Step 1/6  positives from cancerhotspots.org")
    pos = hotspots.load(cache_path=ROOT / "data" / "raw" / "cancerhotspots.json",
                        min_tumor_count=args.min_tumor_count)
    print(f"  {len(pos):,} hotspot variants across "
          f"{len({r['gene'] for r in pos}):,} genes")

    if args.civic:
        extra = hotspots.load_civic_tsv(args.civic)
        known = {(r["gene"], r["position"], r["wt_aa"], r["mut_aa"]) for r in pos}
        new = [r for r in extra
               if (r["gene"], r["position"], r["wt_aa"], r["mut_aa"]) not in known]
        print(f"  +{len(new):,} additional from CIViC")
        pos += new

    genes = sorted({r["gene"] for r in pos})

    print(f"\nStep 2/6  mapping {len(genes):,} gene symbols to UniProt")
    gene_to_acc, unmapped = mapping.map_genes(
        genes, cache_path=ROOT / "data" / "raw" / "gene_to_uniprot.json")
    print(f"  mapped {len(gene_to_acc):,}, unmapped {len(unmapped):,}")
    if unmapped:
        print(f"  unmapped examples: {', '.join(unmapped[:10])}")

    print(f"\nStep 3/6  fetching {len(set(gene_to_acc.values())):,} sequences")
    print("  (first run only; cached afterwards)")
    sequences = load_sequences(sorted(set(gene_to_acc.values())),
                               cache_path=ROOT / "data" / "raw" / "sequences.json")

    print("\nStep 4/6  validating positives against sequences")
    pos = attach_accessions(pos, gene_to_acc)
    before = len(pos)
    pos, dropped = drop_misaligned_genes(pos, sequences, args.mismatch_threshold)
    print(f"  {len(pos):,} of {before:,} positives survived "
          f"({100 * len(pos) / max(before, 1):.1f}%)")
    if dropped:
        worst = sorted(dropped.items(), key=lambda kv: -kv[1])[:10]
        print(f"  dropped {len(dropped)} gene(s) for isoform mismatch, worst: "
              + ", ".join(f"{g} ({100 * r:.0f}%)" for g, r in worst))
        print("  (these are almost always transcript/numbering mismatches, not bugs)")

    hotspot_positions = defaultdict(set)
    for r in pos:
        hotspot_positions[r["gene"]].add(int(r["position"]))

    neg: list[dict] = []
    if args.mc3:
        print(f"\nStep 5/6  negatives from {args.mc3.name}")
        from src.mc3 import parse_maf
        raw_neg, filter_counts = parse_maf(
            args.mc3, genes=set(hotspot_positions), filter_value=args.mc3_filter)
        if filter_counts:
            top = filter_counts.most_common(5)
            print("  FILTER values seen: "
                  + ", ".join(f"{v or '(blank)'}={c:,}" for v, c in top))
            if args.mc3_filter is None:
                print("  no --mc3-filter applied; PASS-only is the usual choice")

        # Exclude the whole hotspot RESIDUE, not just the exact substitution:
        # another change at a driver residue is probably also a driver.
        raw_neg = [r for r in raw_neg
                   if int(r["position"]) not in hotspot_positions.get(r["gene"], ())]
        raw_neg = attach_accessions(raw_neg, gene_to_acc)
        before = len(raw_neg)
        neg, _ = drop_misaligned_genes(raw_neg, sequences, args.mismatch_threshold)
        print(f"  {len(neg):,} of {before:,} negatives survived validation")
    else:
        print("\nStep 5/6  skipped (no --mc3 given; writing positives only)")

    print("\nStep 6/6  writing dataset")
    roles = load_gene_roles(args.gene_roles)
    rows = ([{**r, "label": 1} for r in pos] + [{**r, "label": 0} for r in neg])
    for r in rows:
        r["gene_role"] = roles.get(r["gene"], "")
        r.setdefault("tumor_count", 0)
        r.setdefault("q_value", "")
        r.setdefault("transcript", "")

    fields = ["gene", "uniprot", "position", "wt_aa", "mut_aa", "label",
              "gene_role", "source", "tumor_count", "q_value", "transcript"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n_pos, n_neg = len(pos), len(neg)
    both = {r["gene"] for r in pos} & {r["gene"] for r in neg}
    print(f"\n  wrote {len(rows):,} rows to {args.out}")
    print(f"    positives {n_pos:,}   negatives {n_neg:,}", end="")
    if n_neg:
        print(f"   ratio 1:{n_neg / max(n_pos, 1):.1f}")
        print(f"    genes on BOTH sides: {len(both):,}  "
              f"(this is what removes the gene-identity shortcut)")
    else:
        print()
    roled = sum(1 for r in rows if r["gene_role"])
    print(f"    rows with an oncogene/TSG role label: {roled:,} of {len(rows):,}")
    print("\nNext: scripts/build_embeddings.py, then splits, then baselines.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
