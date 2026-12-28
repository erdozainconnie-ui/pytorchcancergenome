"""Negatives: observed somatic missense mutations from the PanCanAtlas MC3 MAF.

Why this file and not something lighter: the negatives have to come from the
SAME mutational process as the positives. Common germline variants from gnomAD
are easier to separate, but a model can split them on signals unrelated to
driver biology, which inflates every metric. See the README.

The MAF is ~2 GB gzipped with ~100 columns, so this reads it in chunks and keeps
only the handful of columns needed.

Download (no registration):
  the PanCanAtlas supplemental file  mc3.v0.2.8.PUBLIC.maf.gz
  linked from  https://gdc.cancer.gov/about-data/publications/pancanatlas
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
HGVSP_RE = re.compile(r"^p\.([A-Z])(\d+)([A-Z])$")

WANTED_COLUMNS = ["Hugo_Symbol", "Variant_Classification", "HGVSp_Short", "FILTER"]


def parse_maf(path: Path | str,
              genes: set[str],
              chunksize: int = 500_000,
              filter_value: str | None = None,
              report_filters: bool = True) -> tuple[list[dict], Counter]:
    """Stream the MAF and return unique missense variants in `genes`.

    `filter_value`: if set (typically "PASS"), keep only rows whose FILTER
    column equals it. Default keeps everything, because MC3's FILTER vocabulary
    varies and silently dropping every row is worse than keeping too many. The
    observed FILTER distribution is returned so you can decide.
    """
    path = Path(path)
    seen: set[tuple[str, int, str, str]] = set()
    rows: list[dict] = []
    filter_counts: Counter = Counter()
    total = kept_gene = kept_missense = parsed = 0

    reader = pd.read_csv(
        path, sep="\t", comment="#", chunksize=chunksize, low_memory=False,
        usecols=lambda c: c in WANTED_COLUMNS, dtype=str,
        encoding="latin-1",
    )

    for n, chunk in enumerate(reader, start=1):
        total += len(chunk)
        if n % 5 == 0 or n == 1:
            print(f"  chunk {n}: {total:,} rows read, {len(rows):,} unique kept",
                  flush=True)

        chunk = chunk[chunk["Hugo_Symbol"].isin(genes)]
        kept_gene += len(chunk)
        if chunk.empty:
            continue

        chunk = chunk[chunk["Variant_Classification"] == "Missense_Mutation"]
        kept_missense += len(chunk)
        if chunk.empty:
            continue

        if report_filters and "FILTER" in chunk.columns:
            filter_counts.update(chunk["FILTER"].fillna("").tolist())
        if filter_value is not None and "FILTER" in chunk.columns:
            chunk = chunk[chunk["FILTER"] == filter_value]
            if chunk.empty:
                continue

        for gene, hgvsp in zip(chunk["Hugo_Symbol"], chunk["HGVSp_Short"].fillna("")):
            m = HGVSP_RE.match(hgvsp)
            if not m:
                continue
            wt, pos, mut = m.group(1), int(m.group(2)), m.group(3)
            if wt not in AMINO_ACIDS or mut not in AMINO_ACIDS or wt == mut:
                continue
            parsed += 1
            key = (gene, pos, wt, mut)
            # Dedupe to UNIQUE VARIANTS. The same mutation appears once per
            # patient carrying it, and recurrence is the positive label's
            # definition - counting it here would leak the label.
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "gene": gene, "position": pos, "wt_aa": wt, "mut_aa": mut,
                "source": "mc3",
            })

    print(f"\n  MAF summary: {total:,} rows -> {kept_gene:,} in target genes -> "
          f"{kept_missense:,} missense -> {parsed:,} parsed -> {len(rows):,} unique")
    return rows, filter_counts
