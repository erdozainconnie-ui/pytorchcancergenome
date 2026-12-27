"""Fetch canonical protein sequences from the UniProt REST API, with a local cache.

The cache matters more than it looks: you will rerun the spike script many times
while iterating, and there is no reason to hit UniProt every time.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

FASTA_URL = "https://rest.uniprot.org/uniprotkb/{acc}.fasta"
DEFAULT_CACHE = Path("data/raw/sequences.json")


def _parse_fasta(text: str) -> str:
    """Return the sequence body of a single-record FASTA string."""
    lines = [ln.strip() for ln in text.strip().splitlines()]
    body = [ln for ln in lines if ln and not ln.startswith(">")]
    if not body:
        raise ValueError("No sequence found in FASTA response")
    return "".join(body)


def fetch_sequence(accession: str, retries: int = 3, backoff: float = 2.0) -> str:
    """Download one canonical sequence from UniProt.

    Note this fetches the *canonical* isoform. For the real pipeline you will
    want to be far more careful about isoform choice (see README), but for the
    spike the canonical sequence matches standard clinical numbering for every
    gene in data/spike_drivers.csv.
    """
    url = FASTA_URL.format(acc=accession)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            return _parse_fasta(resp.text)
        except Exception as err:  # noqa: BLE001 - we retry on anything transient
            last_err = err
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {accession} from UniProt: {last_err}")


def load_sequences(
    accessions: list[str],
    cache_path: Path | str = DEFAULT_CACHE,
    refresh: bool = False,
) -> dict[str, str]:
    """Return {accession: sequence}, fetching only what is not already cached."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cache: dict[str, str] = {}
    if cache_path.exists() and not refresh:
        cache = json.loads(cache_path.read_text())

    missing = [a for a in dict.fromkeys(accessions) if a not in cache]
    for acc in missing:
        print(f"  fetching {acc} from UniProt ...", flush=True)
        cache[acc] = fetch_sequence(acc)

    if missing:
        cache_path.write_text(json.dumps(cache, indent=2))
        print(f"  cached {len(missing)} sequence(s) to {cache_path}")

    return {a: cache[a] for a in dict.fromkeys(accessions)}


def validate_variants(variants, sequences) -> list[str]:
    """Check that each variant's stated wild-type residue matches the sequence.

    Returns a list of human-readable problems. An empty list means every
    variant lines up with the sequence you downloaded.

    This is the single most valuable check in the whole project. If positions
    are misaligned - wrong isoform, wrong numbering convention, off-by-one -
    every downstream number is meaningless, and the failure is completely
    silent unless you look for it.
    """
    problems: list[str] = []
    for v in variants:
        seq = sequences.get(v["uniprot"])
        if seq is None:
            problems.append(f"{v['gene']}: no sequence for {v['uniprot']}")
            continue
        pos = int(v["position"])
        if pos < 1 or pos > len(seq):
            problems.append(
                f"{v['gene']} {v['wt_aa']}{pos}{v['mut_aa']}: "
                f"position out of range (protein is {len(seq)} aa)"
            )
            continue
        actual = seq[pos - 1]
        if actual != v["wt_aa"]:
            problems.append(
                f"{v['gene']} {v['wt_aa']}{pos}{v['mut_aa']}: "
                f"sequence has {actual} at position {pos}, not {v['wt_aa']}"
            )
    return problems
