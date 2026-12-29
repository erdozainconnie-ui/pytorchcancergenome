#!/usr/bin/env python3
"""Stage 4: cache ESM-2 per-residue embeddings for every protein in the dataset.

This is the step that makes everything after it fast. One forward pass per
PROTEIN (a couple of hundred) replaces one pass per VARIANT (tens of thousands).
After this runs, training a head is seconds per epoch and works fine on CPU.

The cache is resumable: proteins already present are skipped, so an interrupted
run picks up where it stopped.

Usage:
    python scripts/build_embeddings.py                       # full dataset, 650M
    python scripts/build_embeddings.py --limit 5             # smoke test
    python scripts/build_embeddings.py --model esm2_t30_150M_UR50D
    python scripts/build_embeddings.py --write-scores        # also emit zero-shot CSV
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embeddings import EmbeddingStore, extract_protein, tile_windows  # noqa: E402
from src.uniprot import load_sequences  # noqa: E402


def read_variants(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", type=Path,
                    default=ROOT / "data" / "processed" / "variants.csv")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data" / "processed" / "embeddings.h5")
    ap.add_argument("--model", default="esm2_t33_650M_UR50D")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--limit", type=int, help="only process this many proteins")
    ap.add_argument("--write-scores", action="store_true",
                    help="also write variants_scored.csv with a zero_shot column")
    args = ap.parse_args()

    if not args.variants.exists():
        print(f"No variants file at {args.variants}. Run build_dataset.py first.")
        return 1

    variants = read_variants(args.variants)
    accessions = list(dict.fromkeys(v["uniprot"] for v in variants))
    if args.limit:
        accessions = accessions[:args.limit]
    print(f"{len(variants):,} variants across {len(accessions):,} proteins")

    print("\nLoading sequences (cached)")
    sequences = load_sequences(accessions,
                               cache_path=ROOT / "data" / "raw" / "sequences.json")

    total_passes = sum(len(tile_windows(len(sequences[a]))) for a in accessions
                       if a in sequences)
    print(f"  {total_passes:,} forward passes needed "
          f"({len(accessions):,} proteins, long ones windowed)")

    import torch  # noqa: PLC0415
    import esm  # noqa: PLC0415
    from src.esm_zeroshot import pick_device  # noqa: PLC0415

    device = pick_device(args.device)
    print(f"\nLoading {args.model} on {device}")
    model, alphabet = getattr(esm.pretrained, args.model)()
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers

    store = EmbeddingStore(args.out, mode="a")
    store.set_meta(model=args.model, scoring="wt", repr_layer=repr_layer)

    todo = [a for a in accessions if a in sequences and not store.has(a)]
    skipped = len(accessions) - len(todo) - sum(1 for a in accessions
                                                if a not in sequences)
    if skipped:
        print(f"  {skipped:,} protein(s) already cached, skipping")

    t0 = time.time()
    for n, acc in enumerate(todo, start=1):
        seq = sequences[acc]
        emb, lp = extract_protein(model, alphabet, batch_converter, seq,
                                  device, repr_layer)
        store.write(acc, emb, lp)
        if n % 10 == 0 or n == 1 or n == len(todo):
            rate = (time.time() - t0) / n
            eta = rate * (len(todo) - n)
            print(f"  {n}/{len(todo)}  {acc}  {len(seq):>5} aa   "
                  f"eta {eta / 60:.1f} min", flush=True)

    dim = store._h5[store.accessions()[0]]["emb"].shape[1] if store.accessions() else 0
    print(f"\nCache: {len(store.accessions()):,} proteins, {dim}-dim embeddings")
    print(f"  {args.out}  ({args.out.stat().st_size / 1e6:.0f} MB)")

    if args.write_scores:
        print("\nComputing zero-shot scores from the cache")
        idx = {aa: alphabet.get_idx(aa) for aa in "ACDEFGHIKLMNPQRSTVWY"}
        out_path = args.variants.with_name("variants_scored.csv")
        written = missing = 0
        with out_path.open("w", newline="") as fh:
            writer = None
            for v in variants:
                acc, pos = v["uniprot"], int(v["position"])
                if not store.has(acc) or pos > store.length(acc):
                    missing += 1
                    continue
                lp = store.logprobs_at(acc, pos)
                row = {**v, "zero_shot": round(
                    float(lp[idx[v["mut_aa"]]] - lp[idx[v["wt_aa"]]]), 4)}
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                written += 1
        print(f"  wrote {written:,} rows to {out_path}"
              + (f" ({missing:,} skipped, protein not cached)" if missing else ""))

    store.close()
    print("\nNext: src/splits.py (gene-level groups), then scripts/run_baselines.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
