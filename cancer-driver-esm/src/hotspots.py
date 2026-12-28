"""Positives: statistically recurrent missense hotspots from cancerhotspots.org.

The site exposes a JSON API of single-residue hotspots - no registration, no
Excel parsing. Each record describes one RESIDUE (e.g. NRAS Q61) along with a
map of which mutant amino acids were observed there and how often.

We expand each residue into one row per observed mutant amino acid, because the
project works at variant level, not residue level.

IMPORTANT CAVEAT, worth a line in your README: these labels are defined by
statistical RECURRENCE. That makes recurrence count a label proxy, not a
feature. Never feed tumour counts into the model.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import requests

API_URL = "https://www.cancerhotspots.org/api/hotspots/single"
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
RESIDUE_RE = re.compile(r"^([A-Z])(\d+)$")

DEFAULT_CACHE = Path("data/raw/cancerhotspots.json")


def fetch_raw(cache_path: Path | str = DEFAULT_CACHE,
              version: str | None = None,
              refresh: bool = False,
              retries: int = 3) -> list[dict]:
    """Download the single-residue hotspot table, cached to disk.

    `version` is passed through to the API when given (the site exposes
    publication tiers). Leave it unset for the default tier.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text())

    params = {"version": version} if version else None
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(API_URL, params=params, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as err:  # noqa: BLE001
            last = err
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"Could not reach cancerhotspots.org: {last}")

    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected API response type: {type(data).__name__}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data))
    return data


class _SkipRecord(Exception):
    """Raised for hotspots that are not single-residue missense."""


def _position(record: dict, fallback: int) -> int:
    """1-indexed residue position, or _SkipRecord for multi-residue hotspots."""
    pos = record.get("aminoAcidPosition")
    if isinstance(pos, dict):
        start, end = pos.get("start"), pos.get("end")
        if start is None or end is None or start != end:
            # An in-frame indel spanning several residues: not missense.
            raise _SkipRecord
        return int(start)
    if isinstance(pos, int):
        return pos
    return fallback


def parse(records: list[dict],
          min_tumor_count: int = 0,
          max_q_value: float | None = None) -> list[dict]:
    """Expand residue-level hotspots into variant-level rows.

    Returns dicts with: gene, position, wt_aa, mut_aa, tumor_count, q_value,
    transcript, source.
    """
    out: list[dict] = []
    for rec in records:
        gene = rec.get("hugoSymbol")
        residue = rec.get("residue") or ""
        if not gene:
            continue

        m = RESIDUE_RE.match(str(residue))
        if not m:
            continue  # splice-site and other non-simple residues
        wt = m.group(1)
        if wt not in AMINO_ACIDS:
            continue
        try:
            pos = _position(rec, fallback=int(m.group(2)))
        except _SkipRecord:
            continue

        q = rec.get("qValue")
        if max_q_value is not None and (q is None or q > max_q_value):
            continue
        tumor_count = rec.get("tumorCount") or 0
        if tumor_count < min_tumor_count:
            continue

        variants = rec.get("variantAminoAcid") or {}
        if not isinstance(variants, dict):
            continue
        for mut, count in variants.items():
            if mut not in AMINO_ACIDS or mut == wt:
                continue  # drops nonsense (*), splice, and synonymous entries
            out.append({
                "gene": gene,
                "position": pos,
                "wt_aa": wt,
                "mut_aa": mut,
                "tumor_count": int(count) if isinstance(count, int) else 0,
                "q_value": q,
                "transcript": rec.get("transcriptId"),
                "source": "cancerhotspots",
            })
    return out


def load(cache_path: Path | str = DEFAULT_CACHE, **kwargs) -> list[dict]:
    """Fetch (or read cached) hotspots and return variant-level rows."""
    parse_kwargs = {k: kwargs.pop(k) for k in ("min_tumor_count", "max_q_value")
                    if k in kwargs}
    return parse(fetch_raw(cache_path, **kwargs), **parse_kwargs)


def load_civic_tsv(path: Path | str) -> list[dict]:
    """Optional extra positives from a CIViC release TSV you downloaded yourself.

    CIViC does not publish a stable direct-download URL and its data model uses
    Molecular Profiles, so this takes a local file rather than guessing an
    endpoint. Get a nightly or monthly TSV from civicdb.org/releases.

    Only rows whose variant name looks like a simple missense change (e.g.
    "V600E") are usable here; everything else is skipped.
    """
    import csv

    path = Path(path)
    simple = re.compile(r"^([A-Z])(\d+)([A-Z])$")
    out: list[dict] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        gene_col = next((c for c in (reader.fieldnames or [])
                         if c.lower() in {"gene", "gene_name", "entrez_symbol"}), None)
        var_col = next((c for c in (reader.fieldnames or [])
                        if c.lower() in {"variant", "variant_name", "name"}), None)
        if not gene_col or not var_col:
            raise ValueError(
                f"Could not find gene/variant columns in {path.name}. "
                f"Columns present: {reader.fieldnames}"
            )
        for row in reader:
            m = simple.match((row.get(var_col) or "").strip())
            if not m:
                continue
            wt, pos, mut = m.group(1), int(m.group(2)), m.group(3)
            if wt not in AMINO_ACIDS or mut not in AMINO_ACIDS or wt == mut:
                continue
            out.append({
                "gene": (row.get(gene_col) or "").strip(),
                "position": pos,
                "wt_aa": wt,
                "mut_aa": mut,
                "tumor_count": 0,
                "q_value": None,
                "transcript": None,
                "source": "civic",
            })
    return out
