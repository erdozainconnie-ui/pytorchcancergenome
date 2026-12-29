"""Feature construction for the baselines.

Deliberately excluded, and the reason matters:

  tumor_count / q_value  - cancerhotspots DEFINES positives by recurrence, so
                           these are the label wearing a disguise.
  gene identity          - the gene-level split exists to kill this shortcut;
                           feeding the gene back in as a feature undoes it.
"""

from __future__ import annotations

import numpy as np

AA = "ARNDCQEGHILKMFPSTWYV"
AA_INDEX = {a: i for i, a in enumerate(AA)}

# BLOSUM62, rows/cols in AA order above.
_B62_ROWS = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""
BLOSUM62 = np.array(
    [[int(x) for x in row.split()] for row in _B62_ROWS.strip().splitlines()],
    dtype=np.float32,
)
assert BLOSUM62.shape == (20, 20)
assert np.array_equal(BLOSUM62, BLOSUM62.T), "BLOSUM62 must be symmetric"

# Kyte-Doolittle hydropathy, net charge at pH 7, and residue volume (A^3).
HYDROPATHY = dict(zip(AA, [1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2,
                           4.5, 3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9,
                           -1.3, 4.2]))
CHARGE = dict(zip(AA, [0, 1, 0, -1, 0, 0, -1, 0, 0.1, 0, 0, 1, 0, 0, 0, 0, 0,
                       0, 0, 0]))
VOLUME = dict(zip(AA, [88.6, 173.4, 114.1, 111.1, 108.5, 143.8, 138.4, 60.1,
                       153.2, 166.7, 166.7, 168.6, 162.9, 189.9, 112.7, 89.0,
                       116.1, 227.8, 193.6, 140.0]))


def blosum_score(wt: str, mut: str) -> float:
    return float(BLOSUM62[AA_INDEX[wt], AA_INDEX[mut]])


def substitution_features(df, lengths: dict[str, int]) -> np.ndarray:
    """Cheap, interpretable features: no embeddings, no gene identity.

    Columns: blosum, hydropathy delta, |hydropathy delta|, charge delta,
    |charge delta|, volume delta, |volume delta|, relative position,
    wt one-hot (20), mut one-hot (20).
    """
    rows = []
    for wt, mut, pos, acc in zip(df["wt_aa"], df["mut_aa"],
                                 df["position"].astype(int), df["uniprot"]):
        dh = HYDROPATHY[mut] - HYDROPATHY[wt]
        dc = CHARGE[mut] - CHARGE[wt]
        dv = VOLUME[mut] - VOLUME[wt]
        L = max(lengths.get(acc, 1), 1)
        wt_oh = np.zeros(20, dtype=np.float32)
        mut_oh = np.zeros(20, dtype=np.float32)
        wt_oh[AA_INDEX[wt]] = 1.0
        mut_oh[AA_INDEX[mut]] = 1.0
        rows.append(np.concatenate([
            [blosum_score(wt, mut), dh, abs(dh), dc, abs(dc), dv, abs(dv),
             pos / L],
            wt_oh, mut_oh,
        ]).astype(np.float32))
    return np.vstack(rows)


def embedding_features(store, df) -> np.ndarray:
    """Per-variant ESM embedding at the mutated residue, plus the AA identities.

    The embedding encodes the position's context; the model still needs to know
    which substitution happened, so the one-hots are concatenated.
    """
    first = store.embedding_at(df["uniprot"].iloc[0], int(df["position"].iloc[0]))
    dim = first.shape[0]
    out = np.zeros((len(df), dim + 40), dtype=np.float32)
    for i, (acc, pos, wt, mut) in enumerate(zip(
            df["uniprot"], df["position"].astype(int),
            df["wt_aa"], df["mut_aa"])):
        out[i, :dim] = store.embedding_at(acc, pos)
        out[i, dim + AA_INDEX[wt]] = 1.0
        out[i, dim + 20 + AA_INDEX[mut]] = 1.0
    return out
