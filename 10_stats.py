
"""Step 10 (C10) - Statistical comparison.

Repeated runs, 95% confidence intervals,
McNemar and Wilcoxon statistical tests.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.contingency_tables import mcnemar

from common import (
    final_features,
    id_frame,
    l2_frame,
    load_dataset,
    save_json,
)
from model_zoo import MODELS, make_model


# Project paths
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"


def ci95(x):
    """Calculate mean and 95% confidence interval."""

    x = np.asarray(x, dtype=float)

    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")

    h = (
        stats.t.ppf(0.975, len(x) - 1)
        * x.std(ddof=1)
        / np.sqrt(len(x))
    )

    return (
        float(x.mean()),
        float(max(0.0, x.mean() - h)),
        float(min(1.0, x.mean() + h)),
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--out-dir",
        default=str(OUT_DIR)
    )

    ap.add_argument(
        "--runs",
        type=int,
        default=8
    )

    ap.add_argument(
        "--ref",
        default="lgbm"
    )

    a = ap.parse_args()

    out_dir = Path(a.out_dir)

    # Validate paths and arguments
    if not (out_dir / "dataset_windows.csv").exists():
        raise FileNotFoundError(
            f"Dataset not found: {out_dir / 'dataset_windows.csv'}"
        )

    if a.runs < 2:
        raise ValueError("--runs must be at least 2.")

    if a.ref not in MODELS:
        raise ValueError(
            f"Unknown reference model: {a.ref}. Available: {MODELS}"
        )

    print("=" * 50)
    print(" STEP 10 - STATISTICAL COMPARISON")
    print("=" * 50)

    print(f"Dataset directory : {out_dir}")
    print(f"Runs              : {a.runs}")
    print(f"Reference model   : {a.ref}")

    # Load dataset
    df, _ = load_dataset(out_dir)

    print(f"\nTotal windows : {len(df)}")

    # Select features
    feats = final_features(df, out_dir)

    print(f"Features      : {len(feats)}")

    results = {}

    report = ["# Statistical comparison\n"]

    if a.runs < 6:
        report.append(
            "> Warning: Fewer than 6 runs may limit "
            "the Wilcoxon test's ability to reach p < 0.05.\n"
        )

    tasks = [
        ("identity", id_frame(df), "device_name"),
        ("attack", l2_frame(df), "attack_label"),
    ]

    for task, frame, label in tasks:

        print(f"\n{'=' * 50}")
        print(f" TASK: {task.upper()}")
        print("=" * 50)

        # Train and test split
        tr = frame[frame.split == "train"].copy()
        te = frame[frame.split == "test"].copy()

        if tr.empty or te.empty:
            print(f"Skipping {task}: train or test data is empty.")
            continue

        # Encode labels
        lab = LabelEncoder().fit(frame[label])

        ytr = lab.transform(tr[label])
        yte = lab.transform(te[label])

        print(f"Train samples : {len(tr)}")
        print(f"Test samples  : {len(te)}")
        print(f"Classes       : {len(lab.classes_)}")

        f1s = {m: [] for m in MODELS}
        preds = {}

        # Repeated training
        for r in range(a.runs):

            print(f"\nRun {r + 1}/{a.runs}")

            rng = np.random.default_rng(r)

            idx = rng.choice(
                len(tr),
                int(0.8 * len(tr)),
                replace=False
            )

            X_train = tr[feats].iloc[idx]

            y_train = ytr[idx]

            X_test = te[feats]

            for m in MODELS:

                try:

                    mdl = make_model(
                        m,
                        out_dir,
                        task,
                        seed=r
                    )

                    mdl.fit(X_train, y_train)

                    p = np.asarray(
                        mdl.predict(X_test)
                    ).ravel()

                    score = f1_score(
                        yte,
                        p,
                        average="macro",
                        zero_division=0
                    )

                    f1s[m].append(float(score))

                    if r == 0:
                        preds[m] = p

                    print(f"  {m}: {score:.4f}")

                except Exception as e:

                    print(f"  {m} FAILED: {e}")

        # Statistical analysis
        rows = {}

        for m in MODELS:

            if not f1s[m]:
                continue

            mean, lo, hi = ci95(f1s[m])

            row = {
                "macro_f1_mean": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "runs": len(f1s[m]),
            }

            if (
                m != a.ref
                and a.ref in preds
                and m in preds
            ):

                # McNemar test: paired predictions
                ok_a = preds[a.ref] == yte
                ok_b = preds[m] == yte

                tab = [
                    [
                        int((ok_a & ok_b).sum()),
                        int((ok_a & ~ok_b).sum()),
                    ],
                    [
                        int((~ok_a & ok_b).sum()),
                        int((~ok_a & ~ok_b).sum()),
                    ],
                ]

                row["mcnemar_p"] = float(
                    mcnemar(tab, exact=True).pvalue
                )

            if (
                m != a.ref
                and len(f1s[m]) == len(f1s[a.ref])
                and m in f1s
                and np.any(
                    np.array(f1s[a.ref]) != np.array(f1s[m])
                )
            ):

                # Wilcoxon test: paired run scores
                row["wilcoxon_p"] = float(
                    stats.wilcoxon(
                        f1s[a.ref],
                        f1s[m]
                    ).pvalue
                )

                row["mean_diff_vs_ref"] = float(
                    np.mean(
                        np.array(f1s[a.ref])
                        - np.array(f1s[m])
                    )
                )

            rows[m] = row

        results[task] = rows

        # Markdown report
        report.append(
            f"\n## {task} "
            f"(reference: {a.ref}, test windows: {len(te)})\n"
        )

        report.append(
            "| Model | Macro-F1 (95% CI) | McNemar p | Wilcoxon p |\n"
            "|---|---|---|---|"
        )

        for m, r in rows.items():

            report.append(
                f"| {m} "
                f"| {r['macro_f1_mean']:.4f} "
                f"({r['ci95_low']:.4f}-{r['ci95_high']:.4f}) "
                f"| {r.get('mcnemar_p', float('nan')):.4f} "
                f"| {r.get('wilcoxon_p', float('nan')):.4f} |"
            )

        print("\nMean Macro-F1:")

        for m, r in rows.items():
            print(
                f"  {m}: {r['macro_f1_mean']:.4f} "
                f"(95% CI: {r['ci95_low']:.4f}-"
                f"{r['ci95_high']:.4f})"
            )

    # Save results
    save_json(
        results,
        out_dir / "stats_results.json"
    )

    report_path = out_dir / "stats_results.md"

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print(" STEP 10 FINISHED")
    print("=" * 50)

    print(f"JSON report : {out_dir / 'stats_results.json'}")
    print(f"MD report   : {report_path}")


if __name__ == "__main__":
    main()
