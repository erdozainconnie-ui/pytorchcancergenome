"""Map HGNC gene symbols to reviewed human UniProt accessions.

Uses UniProt's public search endpoint - no API key. Results are cached, and
queries are batched so a few hundred genes cost a handful of requests.

A gene can map to more than one reviewed entry. We prefer the entry whose
primary gene name matches exactly, and record ambiguity rather than silently
picking one, because an unnoticed wrong accession means every position for that
gene is scored against the wrong sequence.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
DEFAULT_CACHE = Path("data/raw/gene_to_uniprot.json")


def _query_batch(genes: list[str], retries: int = 3) -> list[dict]:
    clause = " OR ".join(f"gene_exact:{g}" for g in genes)
    params = {
        "query": f"({clause}) AND organism_id:9606 AND reviewed:true",
        "format": "tsv",
        "fields": "accession,gene_primary,gene_names,length",
        "size": "500",
    }
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(SEARCH_URL, params=params, timeout=90)
            resp.raise_for_status()
            lines = resp.text.strip().splitlines()
            if len(lines) < 2:
                return []
            header = lines[0].split("\t")
            return [dict(zip(header, ln.split("\t"))) for ln in lines[1:]]
        except Exception as err:  # noqa: BLE001
            last = err
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"UniProt search failed for batch of {len(genes)}: {last}")


def map_genes(genes: list[str],
              cache_path: Path | str = DEFAULT_CACHE,
              batch_size: int = 60,
              refresh: bool = False) -> tuple[dict[str, str], list[str]]:
    """Return ({gene: accession}, [genes that could not be mapped])."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, str] = {}
    if cache_path.exists() and not refresh:
        cache = json.loads(cache_path.read_text())

    wanted = list(dict.fromkeys(genes))
    missing = [g for g in wanted if g not in cache]

    for i in range(0, len(missing), batch_size):
        batch = missing[i:i + batch_size]
        print(f"  UniProt lookup {i + 1}-{i + len(batch)} of {len(missing)} ...",
              flush=True)
        rows = _query_batch(batch)

        # Index returned entries by every symbol they advertise.
        by_primary: dict[str, list[dict]] = {}
        by_any: dict[str, list[dict]] = {}
        for r in rows:
            primary = (r.get("Gene Names (primary)") or "").strip()
            if primary:
                by_primary.setdefault(primary, []).append(r)
            for name in (r.get("Gene Names") or "").split():
                by_any.setdefault(name, []).append(r)

        for gene in batch:
            hits = by_primary.get(gene) or by_any.get(gene) or []
            if not hits:
                continue
            if len(hits) > 1:
                # Longest reviewed entry is the usual canonical choice, but say so.
                hits = sorted(hits, key=lambda r: int(r.get("Length") or 0), reverse=True)
                print(f"    note: {gene} matched {len(hits)} reviewed entries, "
                      f"using {hits[0].get('Entry')}")
            cache[gene] = hits[0].get("Entry", "")

    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True))
    mapping = {g: cache[g] for g in wanted if cache.get(g)}
    unmapped = [g for g in wanted if not cache.get(g)]
    return mapping, unmapped
