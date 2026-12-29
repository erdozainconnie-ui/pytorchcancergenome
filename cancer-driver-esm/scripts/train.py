#!/usr/bin/env python3
"""Stage 6: train an MLP head over the cached ESM embeddings.

The specific question this answers, given the stage 5 baselines:

    A linear probe on the embeddings did NOT beat the untrained zero-shot
    score. Does a nonlinear head, given the zero-shot score as an explicit
    input alongside the embedding, do any better?

That combination is the one thing stage 5 left untested. If it does not help,
say so - "learned representations add nothing over the model's own likelihood
for this task" is a result, and it is consistent with everything else here.

Evaluation is identical to the baselines: GroupKFold by gene, AUROC and AUPRC
per fold. The inner validation split used for early stopping is ALSO grouped by
gene - otherwise the stopping epoch is chosen using genes the model trained on,
which leaks in exactly the way the outer split exists to prevent.

Usage:
    python scripts/train.py
    python scripts/train.py --features embedding      # ablate the zero-shot input
    python scripts/train.py --verbose
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import features as F  # noqa: E402
from src import splits as S  # noqa: E402
from src.uniprot import load_sequences  # noqa: E402


def build_features(df, store, which: str, lengths) -> np.ndarray:
    """Assemble the input matrix. Never includes tumour_count or gene identity."""
    parts = []
    if which in ("embedding", "all"):
        parts.append(F.embedding_features(store, df))
    if which in ("zeroshot", "all"):
        parts.append(df[["zero_shot"]].to_numpy(dtype=np.float32))
    if which == "properties":
        parts.append(F.substitution_features(df, lengths))
    if which == "all":
        parts.append(F.substitution_features(df, lengths))
    if not parts:
        raise ValueError(f"unknown feature set: {which}")
    return np.hstack(parts).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", type=Path,
                    default=ROOT / "data" / "processed" / "variants_scored.csv")
    ap.add_argument("--embeddings", type=Path,
                    default=ROOT / "data" / "processed" / "embeddings.h5")
    ap.add_argument("--features", default="all",
                    choices=["all", "embedding", "zeroshot", "properties"])
    ap.add_argument("--group", default="gene", choices=["gene", "similarity"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--hidden", default="256,64")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "mlp.csv")
    args = ap.parse_args()

    if not args.variants.exists():
        print(f"No {args.variants}. Run build_embeddings.py --write-scores first.")
        return 1
    if not args.embeddings.exists():
        print(f"No embedding cache at {args.embeddings}.")
        return 1

    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    from src.embeddings import EmbeddingStore
    from src.esm_zeroshot import pick_device
    from src.model import predict, train_fold

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)

    df = pd.read_csv(args.variants)
    y = df["label"].to_numpy(dtype=np.float32)
    print(f"{len(df):,} variants | {int(y.sum()):,} positives "
          f"({100 * y.mean():.1f}%) | {df['gene'].nunique():,} genes | {device}")

    sequences = load_sequences(sorted(df["uniprot"].unique()),
                               cache_path=ROOT / "data" / "raw" / "sequences.json")
    lengths = {a: len(s) for a, s in sequences.items()}

    with EmbeddingStore(args.embeddings, "r") as store:
        keep = df["uniprot"].map(store.has).to_numpy()
        if not keep.all():
            print(f"  {(~keep).sum():,} variants dropped (protein not cached)")
            df, y = df[keep].reset_index(drop=True), y[keep]
        X = build_features(df, store, args.features, lengths)
    print(f"Feature set '{args.features}': {X.shape[1]:,} dimensions")

    groups = S.group_labels(df, sequences, mode=args.group)
    folds = S.grouped_folds(groups, n_splits=args.folds)
    hidden = tuple(int(h) for h in args.hidden.split(","))

    oof = np.full(len(y), np.nan)
    per_fold = []
    t0 = time.time()

    for k, (train_idx, test_idx) in enumerate(folds, start=1):
        # Inner validation split, ALSO grouped by gene. Choosing the stopping
        # epoch on genes the model trained on would leak.
        inner_groups = groups[train_idx]
        inner = S.grouped_folds(inner_groups, n_splits=4)[0]
        tr = train_idx[inner[0]]
        val = train_idx[inner[1]]

        # Scaler fitted on TRAIN ONLY, then applied to val and test.
        scaler = StandardScaler().fit(X[tr])
        X_tr, X_val, X_te = (scaler.transform(X[tr]), scaler.transform(X[val]),
                             scaler.transform(X[test_idx]))

        model, best_val, best_epoch = train_fold(
            X_tr, y[tr], X_val, y[val], device,
            hidden=hidden, dropout=args.dropout, lr=args.lr,
            epochs=args.epochs, batch_size=args.batch_size,
            verbose=args.verbose)

        p = predict(model, X_te, device)
        oof[test_idx] = p
        yt = y[test_idx]
        if len(np.unique(yt)) > 1:
            auroc, auprc = roc_auc_score(yt, p), average_precision_score(yt, p)
            per_fold.append((auroc, auprc))
            print(f"  fold {k}: train {len(tr):,} / val {len(val):,} / "
                  f"test {len(test_idx):,}   stopped at epoch {best_epoch}   "
                  f"AUROC {auroc:.3f}  AUPRC {auprc:.3f}")

    aurocs = np.array([a for a, _ in per_fold])
    auprcs = np.array([p for _, p in per_fold])

    print("\n" + "=" * 70)
    print(f"MLP ({args.features} features, grouped by {args.group})")
    print("=" * 70)
    print(f"  AUROC {aurocs.mean():.3f} +/- {aurocs.std():.3f}")
    print(f"  AUPRC {auprcs.mean():.3f} +/- {auprcs.std():.3f}")
    print(f"  trained {len(per_fold)} folds in {(time.time() - t0) / 60:.1f} min")

    if "zero_shot" in df.columns:
        zs = -df["zero_shot"].to_numpy(dtype=float)
        zs_scores = [average_precision_score(y[t], zs[t]) for _, t in folds
                     if len(np.unique(y[t])) > 1]
        zs_auprc = float(np.mean(zs_scores))
        print(f"\n  zero-shot baseline on the same folds: AUPRC {zs_auprc:.3f}")
        delta = auprcs.mean() - zs_auprc
        print(f"  MLP minus zero-shot: {delta:+.3f} AUPRC")
        if delta <= 0.01:
            print("\n  The MLP does not beat the untrained score. Report that\n"
                  "  plainly - it is consistent with the linear probe result and\n"
                  "  it is a finding, not a failed experiment.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"fold": range(1, len(per_fold) + 1),
                  "auroc": aurocs, "auprc": auprcs}).to_csv(args.out, index=False)

    # Append predictions so analyze_predictions.py can include the MLP.
    pred_path = ROOT / "results" / "oof_predictions.csv"
    if pred_path.exists():
        pred = pd.read_csv(pred_path)
        key = ["gene", "position", "wt_aa", "mut_aa"]
        add = df[key].copy()
        add["mlp_pred"] = oof
        pred = pred.drop(columns=["mlp_pred"], errors="ignore").merge(
            add, on=key, how="left")
        pred.to_csv(pred_path, index=False)
        print(f"\n  added mlp_pred to {pred_path.name}")
    print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
