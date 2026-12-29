"""Cross-validation splits that do not leak.

Written BEFORE any model exists, on purpose. Once a training loop is sitting
there, the temptation to "just try a random split and see" is strong, and the
inflated number it gives anchors your expectations for the rest of the project.

Two groupings:

  by_gene        every variant in a gene lands in the same fold. Without this,
                 TP53 appears in train and test, and the model learns gene
                 identity instead of variant effect.

  by_similarity  paralogs grouped together too. KRAS/NRAS/HRAS are ~85%
                 identical; KRAS in train and NRAS in test is still leakage,
                 just subtler. Uses k-mer containment, which is approximate -
                 MMseqs2 clustering at 30% identity is the rigorous version.

`random_folds` exists only so you can MEASURE the inflation and report it.
Never use it for a headline number.
"""

from __future__ import annotations

import numpy as np


def _kmers(seq: str, k: int) -> set[str]:
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def cluster_by_similarity(sequences: dict[str, str], k: int = 5,
                          threshold: float = 0.3) -> dict[str, int]:
    """Group accessions into clusters of similar sequences.

    Similarity is k-mer containment, |A n B| / min(|A|,|B|), which tolerates
    large length differences better than Jaccard. Clusters are connected
    components: if A is similar to B and B to C, all three share a cluster.

    Returns {accession: cluster_id}.
    """
    accs = sorted(sequences)
    kmer_sets = {a: _kmers(sequences[a], k) for a in accs}

    parent = {a: a for a in accs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i, a in enumerate(accs):
        sa = kmer_sets[a]
        if not sa:
            continue
        for b in accs[i + 1:]:
            sb = kmer_sets[b]
            if not sb:
                continue
            inter = len(sa & sb)
            if inter / min(len(sa), len(sb)) >= threshold:
                union(a, b)

    roots = {}
    out = {}
    for a in accs:
        r = find(a)
        if r not in roots:
            roots[r] = len(roots)
        out[a] = roots[r]
    return out


def group_labels(df, sequences: dict[str, str] | None = None,
                 mode: str = "gene") -> np.ndarray:
    """Return a group label per row, for GroupKFold.

    mode "gene": the gene symbol.
    mode "similarity": the sequence-similarity cluster (requires `sequences`).
    """
    if mode == "gene":
        return df["gene"].to_numpy()
    if mode == "similarity":
        if sequences is None:
            raise ValueError("mode='similarity' needs the sequences dict")
        clusters = cluster_by_similarity(sequences)
        return df["uniprot"].map(clusters).to_numpy()
    raise ValueError(f"unknown mode: {mode}")


def grouped_folds(groups: np.ndarray, n_splits: int = 5):
    """GroupKFold indices. Every member of a group stays in one fold."""
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(len(groups))
    return list(gkf.split(dummy, groups=groups))


def random_folds(n: int, n_splits: int = 5, seed: int = 0):
    """Plain KFold, ignoring genes. ONLY for measuring leakage inflation."""
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(kf.split(np.zeros(n)))


def describe(groups: np.ndarray, folds) -> str:
    """One-line summary: how many groups, and the fold size spread."""
    sizes = [len(test) for _, test in folds]
    n_groups = len(set(groups))
    return (f"{len(groups):,} rows in {n_groups:,} groups, {len(folds)} folds "
            f"(test sizes {min(sizes):,}-{max(sizes):,})")
