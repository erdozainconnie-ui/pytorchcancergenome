"""Fetch canonical protein sequences from the UniProt REST API, with a local cache.

Design notes, learned the hard way:

* Sequences are fetched in BATCHES. One request per accession gets you rate
  limited (HTTP 429) within a few hundred proteins, and it is rude.
* The cache is written after every batch, not at the end. A crash halfway
  through a 500-protein run must not throw away the work already done.
* 429 responses are retried with exponential backoff, honouring Retry-After.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

FASTA_URL = "https://rest.uniprot.org/uniprotkb/{acc}.fasta"
STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"
DEFAULT_CACHE = Path("data/raw/sequences.json")

BATCH_SIZE = 100
POLITE_DELAY = 0.34  # seconds between batches


def _get(url: str, params: dict | None = None, retries: int = 5,
         timeout: int = 120) -> requests.Response:
    """GET with backoff that treats 429 and 5xx as retryable."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = float(resp.headers.get("Retry-After") or 0) or 2 ** (attempt + 1)
                print(f"    rate limited ({resp.status_code}); waiting {wait:.0f}s",
                      flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except requests.HTTPError:
            raise
        except Exception as err:  # noqa: BLE001 - transient network problems
            last = err
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")


def _parse_fasta_multi(text: str) -> dict[str, str]:
    """Parse a multi-record FASTA into {accession: sequence}.

    UniProt headers look like:  >sp|P04637|P53_HUMAN Cellular tumor antigen p53 ...
    """
    out: dict[str, str] = {}
    acc: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if acc:
                out[acc] = "".join(buf)
            buf = []
            parts = line[1:].split("|")
            acc = parts[1] if len(parts) >= 2 else line[1:].split()[0]
        else:
            buf.append(line)
    if acc:
        out[acc] = "".join(buf)
    return out


def fetch_sequence(accession: str) -> str:
    """Download a single canonical sequence (fallback for batch misses)."""
    resp = _get(FASTA_URL.format(acc=accession), timeout=30)
    seqs = _parse_fasta_multi(resp.text)
    if accession in seqs:
        return seqs[accession]
    if seqs:
        return next(iter(seqs.values()))
    raise RuntimeError(f"No sequence returned for {accession}")


def fetch_batch(accessions: list[str]) -> dict[str, str]:
    """Download many canonical sequences in one request."""
    query = " OR ".join(f"accession:{a}" for a in accessions)
    resp = _get(STREAM_URL, params={"query": query, "format": "fasta"})
    return _parse_fasta_multi(resp.text)


def load_sequences(
    accessions: list[str],
    cache_path: Path | str = DEFAULT_CACHE,
    refresh: bool = False,
    batch_size: int = BATCH_SIZE,
) -> dict[str, str]:
    """Return {accession: sequence}, fetching only what is not already cached.

    Progress is saved after every batch, so an interrupted run resumes instead
    of starting over.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cache: dict[str, str] = {}
    if cache_path.exists() and not refresh:
        cache = json.loads(cache_path.read_text())

    wanted = list(dict.fromkeys(accessions))
    missing = [a for a in wanted if a not in cache]
    if missing:
        print(f"  {len(cache)} cached, fetching {len(missing)} in batches of {batch_size}")

    for i in range(0, len(missing), batch_size):
        batch = missing[i:i + batch_size]
        print(f"  UniProt batch {i + 1}-{i + len(batch)} of {len(missing)} ...",
              flush=True)
        batch_ok = True
        try:
            got = fetch_batch(batch)
        except Exception as err:  # noqa: BLE001
            batch_ok = False
            print(f"    batch failed ({err}); falling back to single fetches")
            got = {}
            failures: list[str] = []
            for acc in batch:
                try:
                    got[acc] = fetch_sequence(acc)
                    time.sleep(POLITE_DELAY)
                except Exception as single_err:  # noqa: BLE001
                    if len(failures) < 3:
                        print(f"    could not fetch {acc}: {single_err}")
                    failures.append(acc)
            if len(failures) > 3:
                print(f"    ... and {len(failures) - 3} more failed in this batch")

        for acc in batch:
            if acc in got:
                cache[acc] = got[acc]
            elif batch_ok:
                # The request succeeded but UniProt returned nothing for this
                # accession: obsolete or merged. Record an empty sentinel so we
                # do not re-request it on every future run. Only do this when
                # the request itself worked - a network failure must not brand
                # a whole batch as permanently missing.
                cache[acc] = ""

        # Save after EVERY batch so a later failure cannot lose this work.
        cache_path.write_text(json.dumps(cache))
        time.sleep(POLITE_DELAY)

    still_missing = [a for a in wanted if not cache.get(a)]
    if still_missing:
        print(f"  NOTE: no sequence for {len(still_missing)} accession(s): "
              f"{', '.join(still_missing[:8])}"
              + (" ..." if len(still_missing) > 8 else ""))
        print("        Usually obsolete or merged UniProt entries. If the run also\n"
              "        reported network errors, delete data/raw/sequences.json and\n"
              "        rerun instead - those are retryable.")

    return {a: cache[a] for a in wanted if cache.get(a)}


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