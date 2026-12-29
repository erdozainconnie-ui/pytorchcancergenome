"""Per-residue ESM-2 embedding cache.

The point of this module: run the model ONCE per protein, not once per variant.

Stage 1 scored 475 variants with 475 forward passes, which was fine. The real
dataset has tens of thousands of variants spread over a couple of hundred
proteins, so per-variant passes would take many hours. Here we do one pass per
protein, store every residue's embedding and output distribution, and every
variant afterwards is an array lookup.

Storage layout (HDF5):

    /{accession}/emb       (L, D)  float16   per-residue representations
    /{accession}/logprobs  (L, V)  float16   per-residue log-softmax over vocab
    root attrs: model, embed_dim, vocab, scoring

A note on scoring. Stage 1 used MASKED marginals: blank the position, ask what
belongs there. That needs one pass per position. At this scale we default to
WT marginals: one pass over the unmasked sequence, read the distribution at each
position. It is a standard and slightly weaker approximation - the model can see
the wild-type residue it is scoring - but it turns hours into minutes. The
embeddings themselves are identical either way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# ESM-2 was trained at 1024 tokens; leave room for the BOS/EOS markers.
MAX_LEN = 1022


def tile_windows(length: int, max_len: int = MAX_LEN) -> list[tuple[int, int, int, int]]:
    """Cover a protein with overlapping windows, assigning each residue to one.

    Returns (win_start, win_end, keep_start, keep_end) as 0-indexed half-open
    ranges. The window is what gets fed to the model; the keep range is the
    slice of it we actually trust and store.

    Residues are taken from the window where they sit furthest from an edge, so
    every residue gets as much surrounding context as the model can give it. The
    keep ranges tile the protein exactly: no gaps, no overlaps.
    """
    if length <= max_len:
        return [(0, length, 0, length)]

    stride = max_len // 2
    margin = max_len // 4
    windows: list[tuple[int, int, int, int]] = []

    start = 0
    while True:
        end = min(start + max_len, length)
        start = max(0, end - max_len)  # keep full-width windows at the tail
        keep_start = 0 if start == 0 else start + margin
        keep_end = length if end == length else end - margin
        # Chain the keep ranges to whatever the previous window already covered.
        if windows:
            keep_start = windows[-1][3]
        if keep_end > keep_start:
            windows.append((start, end, keep_start, keep_end))
        if end >= length:
            break
        start += stride
    return windows


class EmbeddingStore:
    """Read/write access to the HDF5 cache."""

    def __init__(self, path: Path | str, mode: str = "r"):
        import h5py
        self.path = Path(path)
        if mode in ("w", "a"):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._h5 = h5py.File(self.path, mode)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self._h5.close()

    def set_meta(self, **kwargs) -> None:
        for k, v in kwargs.items():
            self._h5.attrs[k] = v

    def meta(self) -> dict:
        return dict(self._h5.attrs)

    def has(self, accession: str) -> bool:
        return accession in self._h5

    def accessions(self) -> list[str]:
        return list(self._h5.keys())

    def write(self, accession: str, emb: np.ndarray, logprobs: np.ndarray) -> None:
        if accession in self._h5:
            del self._h5[accession]
        grp = self._h5.create_group(accession)
        grp.create_dataset("emb", data=emb.astype(np.float16), compression="gzip",
                           compression_opts=1)
        grp.create_dataset("logprobs", data=logprobs.astype(np.float16),
                           compression="gzip", compression_opts=1)

    def embedding_at(self, accession: str, position: int) -> np.ndarray:
        """Embedding for a 1-indexed residue position."""
        return np.asarray(self._h5[accession]["emb"][position - 1], dtype=np.float32)

    def logprobs_at(self, accession: str, position: int) -> np.ndarray:
        return np.asarray(self._h5[accession]["logprobs"][position - 1],
                          dtype=np.float32)

    def length(self, accession: str) -> int:
        return int(self._h5[accession]["emb"].shape[0])


def extract_protein(model, alphabet, batch_converter, sequence: str, device,
                    repr_layer: int, max_len: int = MAX_LEN):
    """One (or a few, for long proteins) forward pass; return per-residue arrays.

    Returns (emb[L, D], logprobs[L, V]) as float32 numpy arrays.
    """
    import torch

    L = len(sequence)
    emb_out: np.ndarray | None = None
    lp_out: np.ndarray | None = None

    for win_start, win_end, keep_start, keep_end in tile_windows(L, max_len):
        sub = sequence[win_start:win_end]
        _, _, tokens = batch_converter([("protein", sub)])
        tokens = tokens.to(device)
        with torch.no_grad():
            out = model(tokens, repr_layers=[repr_layer])
        # Token index 0 is BOS, so residue i of `sub` sits at token index i+1.
        reps = out["representations"][repr_layer][0, 1:len(sub) + 1].float().cpu().numpy()
        logits = out["logits"][0, 1:len(sub) + 1].float()
        lps = torch.log_softmax(logits, dim=-1).cpu().numpy()

        if emb_out is None:
            emb_out = np.zeros((L, reps.shape[1]), dtype=np.float32)
            lp_out = np.zeros((L, lps.shape[1]), dtype=np.float32)

        # Map the keep range back into window-local coordinates.
        a, b = keep_start - win_start, keep_end - win_start
        emb_out[keep_start:keep_end] = reps[a:b]
        lp_out[keep_start:keep_end] = lps[a:b]

    return emb_out, lp_out


def zero_shot_score(store: EmbeddingStore, alphabet_index: dict[str, int],
                    accession: str, position: int, wt: str, mut: str) -> float:
    """log P(mut) - log P(wt) at a position, read from the cache."""
    lp = store.logprobs_at(accession, position)
    return float(lp[alphabet_index[mut]] - lp[alphabet_index[wt]])
