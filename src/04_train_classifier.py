"""Step 4: train the variable-star classifier and test it on stars it never saw.

Reads  data/processed/features.csv         (step 3)
       data/processed/class_counts.csv      (step 1, real-sky class sizes)
Writes models/stellar_triage.joblib         (calibrated model + feature list)
       data/processed/splits.csv            (which star is train / test)
       data/processed/test_predictions.csv  (class, confidence, all probabilities)
       outputs/confusion_matrix.png, outputs/feature_importance.png,
       outputs/reliability.png, outputs/metrics.txt

Design:
  * stratified split by class: 80% train, 20% test. Test stars are never used
    for fitting, calibration or feature choices.
  * gradient boosting (sklearn HistGradientBoosting), class-balanced weights.
  * probabilities are calibrated with 5-fold isotonic calibration inside train,
    so "80% confident" should be right about 80% of the time.
  * only light-curve features go in. The catalog period and colours do NOT.

Caveat to state on the slides: the labels are the ZTF catalog's own classes
(Chen+ 2020, themselves made by a classifier + known-star cross-matches), so the
score measures agreement with that catalog, not with ground truth.

Usage (project root):
    python src/04_train_classifier.py
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, log_loss)
from sklearn.model_selection import train_test_split

QC_COLUMNS = ["SourceID", "Type", "RAdeg", "DEdeg", "gmag", "rmag_cat", "Per_cat",
              "n_raw", "n_clean", "ls_matches_cat"]


def make_model(seed):
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=20,
        l2_regularization=1.0, class_weight="balanced", random_state=seed)


def ece(y_true_idx, proba, bins=10):
    """Expected calibration error of the top-label confidence."""
    conf = proba.max(1)
    hit = (proba.argmax(1) == y_true_idx).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--counts", default="data/processed/class_counts.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--jobs", type=int, default=2, help="cores for calibration folds")
    args = ap.parse_args()
    Path("models").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.features)
    feats = [c for c in df.columns if c not in QC_COLUMNS and c != "skipped"]
    classes = sorted(df["Type"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    y = df["Type"].map(cidx).to_numpy()
    X = df[feats]
    print(f"{len(df):,} stars, {len(feats)} features, {len(classes)} classes")

    tr, te = train_test_split(np.arange(len(df)), test_size=args.test_size,
                              stratify=y, random_state=args.seed)
    pd.DataFrame({"SourceID": df["SourceID"],
                  "split": np.where(np.isin(np.arange(len(df)), te), "test", "train")}
                 ).to_csv("data/processed/splits.csv", index=False)
    print(f"train {len(tr):,} | test {len(te):,} (never touched until the final score)")

    # --- fit: raw model and calibrated model ---
    raw = make_model(args.seed).fit(X.iloc[tr], y[tr])
    cal = CalibratedClassifierCV(make_model(args.seed), method="isotonic", cv=5, n_jobs=args.jobs)
    cal.fit(X.iloc[tr], y[tr])

    p_raw = raw.predict_proba(X.iloc[te])
    p_cal = cal.predict_proba(X.iloc[te])
    pred = p_cal.argmax(1)
    yt = y[te]

    # --- headline numbers ---
    acc = accuracy_score(yt, pred)
    macro = f1_score(yt, pred, average="macro")
    rep = classification_report(yt, pred, target_names=classes, digits=3)
    cm = confusion_matrix(yt, pred)
    recall = cm.diagonal() / cm.sum(1)

    lines = [f"Held-out test stars: {len(te):,}",
             f"accuracy {acc:.3f} | macro-F1 {macro:.3f}",
             f"log-loss  raw {log_loss(yt, p_raw):.3f} -> calibrated {log_loss(yt, p_cal):.3f}",
             f"ECE       raw {ece(yt, p_raw):.3f} -> calibrated {ece(yt, p_cal):.3f}  (lower = honest confidence)",
             "", rep]

    # accuracy if the test stars appeared in their REAL sky proportions
    if Path(args.counts).exists():
        cc = pd.read_csv(args.counts).set_index("Type")["n_stars"]
        prev = np.array([cc.get(c, 0) for c in classes], float)
        prev /= prev.sum()
        lines.append(f"Expected accuracy at real sky class proportions: "
                     f"{(prev * recall).sum():.3f}  (balanced-test accuracy above is {acc:.3f})")

    conf = p_cal.max(1)
    lines.append("")
    for thr in (0.5, 0.7, 0.9):
        m = conf >= thr
        lines.append(f"confidence >= {thr:.1f}: {m.mean() * 100:4.1f}% of stars, "
                     f"{(pred[m] == yt[m]).mean() * 100:.1f}% correct")
    text = "\n".join(lines)
    print("\n" + text)
    Path("outputs/metrics.txt").write_text(text, encoding="utf-8")

    # --- predictions table (used by the triage step) ---
    out = df.loc[te, ["SourceID", "Type", "RAdeg", "DEdeg"]].copy()
    out["pred"] = [classes[i] for i in pred]
    out["confidence"] = conf
    for i, c in enumerate(classes):
        out[f"p_{c}"] = p_cal[:, i]
    out.to_csv("data/processed/test_predictions.csv", index=False)

    # --- figures ---
    fig, ax = plt.subplots(figsize=(8, 7))
    cmn = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("catalog class")
    ax.set_title(f"Held-out test set (accuracy {acc:.1%}, macro-F1 {macro:.2f})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig("outputs/confusion_matrix.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    edges = np.linspace(0, 1, 11)
    for name, p in (("raw", p_raw), ("calibrated", p_cal)):
        c, h = p.max(1), (p.argmax(1) == yt)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (c > lo) & (c <= hi)
            if m.sum() >= 10:
                xs.append(c[m].mean()); ys.append(h[m].mean())
        ax.plot(xs, ys, "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.set_xlabel("stated confidence"); ax.set_ylabel("fraction actually correct")
    ax.legend(); ax.set_title("Does 80% confident mean 80% right?")
    fig.tight_layout(); fig.savefig("outputs/reliability.png", dpi=160); plt.close(fig)

    print("\ncomputing feature importance on the test set (about a minute)...")
    pi = permutation_importance(raw, X.iloc[te], yt, n_repeats=3, random_state=args.seed,
                                scoring="f1_macro", n_jobs=args.jobs)
    order = np.argsort(pi.importances_mean)[::-1][:15][::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh([feats[i] for i in order], pi.importances_mean[order],
            xerr=pi.importances_std[order])
    ax.set_xlabel("drop in macro-F1 when the feature is shuffled")
    ax.set_title("What the classifier relies on")
    fig.tight_layout(); fig.savefig("outputs/feature_importance.png", dpi=160); plt.close(fig)

    joblib.dump({"model": cal, "features": feats, "classes": classes},
                "models/stellar_triage.joblib")
    print("\nsaved model -> models/stellar_triage.joblib; figures -> outputs/")


if __name__ == "__main__":
    main()