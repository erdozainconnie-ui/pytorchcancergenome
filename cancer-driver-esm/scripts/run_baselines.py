#!/usr/bin/env python3
"""Stage 5: baselines, under splits that do not leak.

Run this BEFORE training any neural network. Once a training loop exists the
temptation to skip baselines is strong, and then you have no idea whether your
model earned anything.

Five rows, cheapest first:

  prevalence          the positive rate; AUPRC floor
  zero-shot ESM       no training at all, just the log-likelihood ratio
  BLOSUM62 logistic   one feature: how chemically odd is this substitution
  gradient boosting   amino-acid properties + relative position, no embeddings
  embedding logistic  linear probe on the ESM representation

Every row is evaluated with GroupKFold by gene. The script also reruns one
model under a RANDOM split so you can see, and report, how much leakage
inflates the number.

Usage:
    python scripts/run_baselines.py
    python scripts/run_baselines.py --group similarity   # paralogs grouped too
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import features as F  # noqa: E402
from src import splits as S  # noqa: E402
from src.uniprot import load_sequences  # noqa: E402


def evaluate(scores_by_fold: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Mean and spread of AUROC/AUPRC across folds."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    aurocs, auprcs = [], []
    for y, s in scores_by_fold:
        if len(np.unique(y)) < 2:
            continue  # a fold with only one class tells us nothing
        aurocs.append(roc_auc_score(y, s))
        auprcs.append(average_precision_score(y, s))
    return {
        "auroc": float(np.mean(aurocs)), "auroc_sd": float(np.std(aurocs)),
        "auprc": float(np.mean(auprcs)), "auprc_sd": float(np.std(auprcs)),
        "n_folds": len(aurocs),
    }


def cv_model(make_model, X: np.ndarray, y: np.ndarray, folds) -> tuple[dict, np.ndarray]:
    """Fit per fold, return metrics and out-of-fold predictions."""
    oof = np.full(len(y), np.nan)
    per_fold = []
    for train, test in folds:
        if len(np.unique(y[train])) < 2:
            continue
        model = make_model()
        model.fit(X[train], y[train])
        p = model.predict_proba(X[test])[:, 1]
        oof[test] = p
        per_fold.append((y[test], p))
    return evaluate(per_fold), oof


def cv_fixed(score: np.ndarray, y: np.ndarray, folds) -> tuple[dict, np.ndarray]:
    """Evaluate a precomputed score (no fitting) on the same folds."""
    per_fold = [(y[test], score[test]) for _, test in folds]
    return evaluate(per_fold), score


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", type=Path,
                    default=ROOT / "data" / "processed" / "variants_scored.csv")
    ap.add_argument("--embeddings", type=Path,
                    default=ROOT / "data" / "processed" / "embeddings.h5")
    ap.add_argument("--group", default="gene", choices=["gene", "similarity"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "baselines.csv")
    args = ap.parse_args()

    path = args.variants
    if not path.exists():
        alt = path.with_name("variants.csv")
        if not alt.exists():
            print(f"No dataset at {path} or {alt}. Run build_dataset.py first.")
            return 1
        print(f"{path.name} not found, using {alt.name} (no zero-shot column).")
        path = alt

    df = pd.read_csv(path)
    y = df["label"].to_numpy()
    print(f"{len(df):,} variants  |  {y.sum():,} positives "
          f"({100 * y.mean():.1f}%)  |  {df['gene'].nunique():,} genes")

    sequences = load_sequences(sorted(df["uniprot"].unique()),
                               cache_path=ROOT / "data" / "raw" / "sequences.json")
    lengths = {a: len(s) for a, s in sequences.items()}

    groups = S.group_labels(df, sequences, mode=args.group)
    folds = S.grouped_folds(groups, n_splits=args.folds)
    print(f"Split by {args.group}: {S.describe(groups, folds)}")
    if args.group == "similarity":
        print(f"  (sequence clustering merged {df['gene'].nunique():,} genes "
              f"into {len(set(groups)):,} groups)")

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    results: list[dict] = []
    oof_cols: dict[str, np.ndarray] = {}

    # 1. prevalence floor
    results.append({"model": "prevalence (AUPRC floor)", "auroc": 0.5,
                    "auroc_sd": 0.0, "auprc": float(y.mean()), "auprc_sd": 0.0,
                    "n_folds": len(folds)})

    # 2. zero-shot, no training. More negative = more disruptive, so negate.
    if "zero_shot" in df.columns:
        zs = -df["zero_shot"].to_numpy(dtype=float)
        m, _ = cv_fixed(zs, y, folds)
        results.append({"model": "zero-shot ESM (untrained)", **m})
        oof_cols["zero_shot_pred"] = zs
    else:
        print("  (no zero_shot column; rerun build_embeddings.py --write-scores)")

    # 3. BLOSUM62 alone
    Xsub = F.substitution_features(df, lengths)
    Xblosum = Xsub[:, :1]
    m, oof = cv_model(
        lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        Xblosum, y, folds)
    results.append({"model": "BLOSUM62 logistic", **m})
    oof_cols["blosum_pred"] = oof

    # 4. gradient boosting on substitution + position features
    m, oof = cv_model(
        lambda: HistGradientBoostingClassifier(max_iter=300, random_state=0),
        Xsub, y, folds)
    results.append({"model": "gradient boosting (properties)", **m})
    oof_cols["gbm_pred"] = oof

    # 5. linear probe on the ESM embedding
    Xemb = None
    usable = None
    if args.embeddings.exists():
        from src.embeddings import EmbeddingStore
        with EmbeddingStore(args.embeddings, "r") as store:
            usable = df["uniprot"].map(store.has).to_numpy()
            if not usable.all():
                print(f"  {(~usable).sum():,} variants have no cached protein; "
                      f"excluded from the embedding baseline")
            Xemb = F.embedding_features(store, df[usable])
        m, oof_sub = cv_model(
            lambda: make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=2000)),
            Xemb, y[usable],
            S.grouped_folds(groups[usable], n_splits=args.folds))
        results.append({"model": "ESM embedding logistic", **m})
        oof = np.full(len(df), np.nan)
        oof[usable] = oof_sub
        oof_cols["embedding_pred"] = oof
    else:
        print(f"  (no embedding cache at {args.embeddings}; skipping linear probe)")

    # The leakage demonstration. Run it on the EMBEDDING model when available:
    # residues in one protein have highly correlated representations, so a
    # random split lets the model recognise the protein and recall its label
    # rate. Substitution features carry no gene identity, so they understate
    # the problem.
    if Xemb is not None:
        leak_name = "ESM embedding logistic"
        make = lambda: make_pipeline(StandardScaler(),  # noqa: E731
                                     LogisticRegression(max_iter=2000))
        Xleak, yleak = Xemb, y[usable]
    else:
        leak_name = "gradient boosting (properties)"
        make = lambda: HistGradientBoostingClassifier(  # noqa: E731
            max_iter=300, random_state=0)
        Xleak, yleak = Xsub, y
    grouped_auprc = next(r["auprc"] for r in results if r["model"] == leak_name)
    m_rand, _ = cv_model(make, Xleak, yleak,
                         S.random_folds(len(yleak), n_splits=args.folds))

    res = pd.DataFrame(results)
    print("\n" + "=" * 74)
    print(f"BASELINES  ({args.folds}-fold, grouped by {args.group})")
    print("=" * 74)
    print(f"{'model':<34}{'AUROC':>16}{'AUPRC':>16}")
    print("-" * 74)
    for r in results:
        print(f"{r['model']:<34}"
              f"{r['auroc']:>10.3f} ±{r['auroc_sd']:<5.3f}"
              f"{r['auprc']:>10.3f} ±{r['auprc_sd']:<5.3f}")

    print("\n" + "-" * 74)
    print(f"LEAKAGE CHECK  ({leak_name}, identical features and model)")
    print(f"  grouped by {args.group:<14} AUPRC {grouped_auprc:.3f}")
    print(f"  random split              AUPRC {m_rand['auprc']:.3f}")
    print(f"  inflation from leakage:   {m_rand['auprc'] - grouped_auprc:+.3f} AUPRC")
    print("  Report the grouped number. The random one is the mistake to avoid,\n"
          "  and the gap between them belongs in your README.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    for name, col in oof_cols.items():
        df[name] = col
    df.to_csv(args.out.with_name("oof_predictions.csv"), index=False)
    print(f"\nWrote {args.out} and {args.out.with_name('oof_predictions.csv').name}")
    print("\nNext: stage 6, an MLP head over the embeddings. If it does not beat\n"
          "the linear probe above, say so - that is a finding, not a failure.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
