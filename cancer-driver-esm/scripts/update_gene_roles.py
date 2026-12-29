#!/usr/bin/env python3
"""Expand data/gene_roles.tsv from an external driver-gene list.

Why: the shipped gene_roles.tsv is hand-curated and covers ~66 genes, which
labelled only about half the genes in the stage 7 analysis. More coverage means
a better measurement - not a licence to keep testing until something turns
significant. Report whatever the expanded labels give you.

Two sources, either works:

  COSMIC Cancer Gene Census  (cancer.sanger.ac.uk/census)
      Free for non-commercial use but requires registration. Broadest coverage.
      Download the CSV, then point this script at it. The relevant column is
      "Role in Cancer" with values like "oncogene", "TSG", "oncogene, TSG".

  Bailey et al. 2018, Cell  (PMC6029450)
      299 driver genes, open access, no registration. Download the supplementary
      table with the driver-gene list and its oncogene/TSG predictions.

Genes annotated as BOTH oncogene and TSG are written as "Both" and are excluded
from the binary comparison by analyze_predictions.py - which is correct, since
they belong to neither group cleanly.

Usage:
    python scripts/update_gene_roles.py --source cosmic_cgc.csv
    python scripts/update_gene_roles.py --source bailey.tsv --gene-col Gene --role-col "Tumor suppressor or oncogene prediction"
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GENE_HINTS = ["gene symbol", "gene", "hugo_symbol", "symbol", "gene_name"]
ROLE_HINTS = ["role in cancer", "role", "prediction", "tumor suppressor or oncogene",
              "tsg_or_oncogene", "classification", "type"]


def sniff(path: Path):
    """Return a DictReader for a CSV or TSV, whichever it is."""
    sample = path.open(newline="", encoding="utf-8-sig").read(4096)
    delim = "\t" if sample.count("\t") > sample.count(",") else ","
    fh = path.open(newline="", encoding="utf-8-sig")
    return csv.DictReader(fh, delimiter=delim), fh


def pick_column(fieldnames: list[str], hints: list[str], override: str | None):
    if override:
        if override not in fieldnames:
            raise SystemExit(f"Column {override!r} not in file. Columns: {fieldnames}")
        return override
    lowered = {f.lower().strip(): f for f in fieldnames}
    for hint in hints:
        for low, orig in lowered.items():
            if hint == low:
                return orig
    for hint in hints:
        for low, orig in lowered.items():
            if hint in low:
                return orig
    return None


def normalise_role(raw: str) -> str | None:
    """Map a free-text role field onto Oncogene / TSG / Both."""
    s = (raw or "").lower()
    onc = any(t in s for t in ("oncogene", "og", "oncogenic")) and "not" not in s
    tsg = any(t in s for t in ("tsg", "tumor suppressor", "tumour suppressor", "tsgene"))
    # Guard against "og" matching inside unrelated words.
    if not onc and s.strip() in {"og", "oncogene"}:
        onc = True
    if onc and tsg:
        return "Both"
    if onc:
        return "Oncogene"
    if tsg:
        return "TSG"
    return None  # fusion-only, or unclassified


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True,
                    help="COSMIC CGC csv or Bailey supplementary table")
    ap.add_argument("--gene-col", help="override the gene-symbol column name")
    ap.add_argument("--role-col", help="override the role column name")
    ap.add_argument("--existing", type=Path, default=ROOT / "data" / "gene_roles.tsv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "gene_roles.tsv")
    ap.add_argument("--prefer-existing", action="store_true",
                    help="keep the hand-curated label where the two disagree")
    args = ap.parse_args()

    if not args.source.exists():
        print(f"No such file: {args.source}")
        return 1

    reader, fh = sniff(args.source)
    fields = reader.fieldnames or []
    gene_col = pick_column(fields, GENE_HINTS, args.gene_col)
    role_col = pick_column(fields, ROLE_HINTS, args.role_col)
    if not gene_col or not role_col:
        print(f"Could not identify columns automatically.\n  columns: {fields}\n"
              f"  gene column guess: {gene_col}\n  role column guess: {role_col}\n"
              f"Pass --gene-col and --role-col explicitly.")
        return 1
    print(f"Reading {args.source.name}")
    print(f"  gene column: {gene_col!r}   role column: {role_col!r}")

    incoming: dict[str, str] = {}
    counts: Counter = Counter()
    for row in reader:
        gene = (row.get(gene_col) or "").strip()
        role = normalise_role(row.get(role_col) or "")
        counts[role or "unclassified"] += 1
        if gene and role:
            incoming[gene] = role
    fh.close()

    print(f"  {len(incoming):,} genes with a usable role "
          f"({', '.join(f'{k}={v}' for k, v in counts.most_common())})")

    existing: dict[str, str] = {}
    if args.existing.exists():
        with args.existing.open() as f:
            existing = {r["gene"]: r["role"] for r in csv.DictReader(f, delimiter="\t")}
        print(f"  {len(existing):,} genes in {args.existing.name}")

    merged = dict(incoming)
    conflicts = []
    for gene, role in existing.items():
        if gene in merged and merged[gene] != role:
            conflicts.append((gene, role, merged[gene]))
            if args.prefer_existing:
                merged[gene] = role
        elif gene not in merged:
            merged[gene] = role

    if conflicts:
        keep = "hand-curated" if args.prefer_existing else "source file"
        print(f"\n  {len(conflicts)} disagreement(s) with the hand-curated list "
              f"(keeping the {keep}):")
        for gene, mine, theirs in conflicts[:10]:
            print(f"    {gene}: hand-curated={mine}, source={theirs}")
        if len(conflicts) > 10:
            print(f"    ... and {len(conflicts) - 10} more")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["gene", "role"])
        for gene in sorted(merged):
            w.writerow([gene, merged[gene]])

    final = Counter(merged.values())
    print(f"\nWrote {len(merged):,} genes to {args.out}")
    print(f"  {', '.join(f'{k}={v}' for k, v in final.most_common())}")
    print("\nThen rerun the analysis with the new labels:")
    print(f"  python scripts/analyze_predictions.py --gene-roles {args.out}")
    print("\nReport the result either way. If the trend is still not significant,\n"
          "that is the finding - do not go looking for a third label source.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
