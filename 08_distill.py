
"""Step 8 (C11) - Knowledge Distillation.

Teacher: Tuned LightGBM
Students:
    1. Student trained with knowledge distillation
    2. Student trained with hard labels only

Baselines:
    1. Decision Tree
    2. Teacher LightGBM

Student inference uses NumPy (no PyTorch required on gateway).
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.special import softmax
from sklearn.preprocessing import LabelEncoder

from common import (
    SEED,
    clf_metrics,
    final_features,
    id_frame,
    l2_frame,
    latency_ms,
    load_dataset,
    make_lgbm,
    mlp_forward,
    mlp_to_npz,
    models_dir,
    save_json,
    standardize_fit,
)

from model_zoo import make_model


# --------------------------------------------------
# PROJECT DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"


# --------------------------------------------------
# STUDENT MODEL
# --------------------------------------------------

def train_student(
    X,
    y,
    soft,
    n_cls,
    hid=(32, 16),
    T=2.0,
    alpha=0.7,
    epochs=150,
    bs=64,
    lr=2e-3,
):

    torch.manual_seed(SEED)

    layers = []
    d = X.shape[1]

    for h in hid:
        layers += [
            nn.Linear(d, h),
            nn.ReLU()
        ]
        d = h

    net = nn.Sequential(
        *layers,
        nn.Linear(d, n_cls)
    )

    opt = torch.optim.Adam(
        net.parameters(),
        lr=lr,
        weight_decay=1e-5
    )

    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)

    St = (
        torch.tensor(soft, dtype=torch.float32)
        if soft is not None
        else None
    )

    net.train()

    for epoch in range(epochs):

        perm = torch.randperm(len(Xt))

        for i in range(0, len(Xt), bs):

            idx = perm[i:i + bs]

            opt.zero_grad()

            logits = net(Xt[idx])

            # Hard-label classification loss
            loss = F.cross_entropy(
                logits,
                yt[idx]
            )

            # Knowledge distillation loss
            if St is not None:

                kd = F.kl_div(
                    F.log_softmax(logits / T, dim=1),
                    St[idx],
                    reduction="batchmean"
                ) * (T * T)

                loss = (
                    alpha * kd
                    + (1 - alpha) * loss
                )

            loss.backward()
            opt.step()

    return net


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    ap = argparse.ArgumentParser(
        description="Knowledge distillation for lightweight IoT detection."
    )

    ap.add_argument(
        "--out-dir",
        default=str(OUT_DIR),
        help="Dataset output directory."
    )

    ap.add_argument(
        "--temperature",
        type=float,
        default=2.0
    )

    ap.add_argument(
        "--bench-only",
        action="store_true",
        help="Reserved for a separate inference benchmarking workflow."
    )

    a = ap.parse_args()

    out = Path(a.out_dir)
    md = models_dir(out)

    # Validate dataset
    dataset_file = out / "dataset_windows.csv"

    if not dataset_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_file}"
        )

    md.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print(" STEP 8 - KNOWLEDGE DISTILLATION")
    print("=" * 55)

    print(f"Dataset directory : {out}")
    print(f"Models directory  : {md}")

    if a.temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    if a.bench_only:
        raise NotImplementedError(
            "--bench-only is not implemented in this script yet. "
            "Run without this flag to train and evaluate the models."
        )

    # Load dataset
    print("\n[1/4] Loading dataset...")

    df, _ = load_dataset(out)

    print(f"Total windows: {len(df)}")

    # Feature selection
    feats = final_features(df, out)

    print(f"Selected features: {len(feats)}")

    res = {}

    tasks = [
        ("identity", id_frame(df), "device_name"),
        ("attack", l2_frame(df), "attack_label"),
    ]

    # --------------------------------------------------
    # TRAINING AND EVALUATION
    # --------------------------------------------------

    for task, fr, label in tasks:

        print("\n" + "=" * 55)
        print(f"TASK: {task.upper()}")
        print("=" * 55)

        # Train / Test split
        tr = fr[fr["split"] == "train"].copy()
        te = fr[fr["split"] == "test"].copy()

        if tr.empty or te.empty:
            print(f"Skipping {task}: empty train or test split.")
            continue

        # Label encoding
        lab = LabelEncoder()

        lab.fit(fr[label].dropna())

        tr = tr[tr[label].isin(lab.classes_)].copy()
        te = te[te[label].isin(lab.classes_)].copy()

        if tr.empty or te.empty:
            print(f"Skipping {task}: no valid train/test labels.")
            continue

        ytr = lab.transform(tr[label])
        yte = lab.transform(te[label])

        n = len(lab.classes_)

        print(f"Training samples : {len(tr)}")
        print(f"Testing samples  : {len(te)}")
        print(f"Classes          : {n}")

        # --------------------------------------------------
        # TEACHER: LIGHTGBM
        # --------------------------------------------------

        print("\n[2/4] Training LightGBM teacher...")

        teacher = make_lgbm(out, task)

        teacher.fit(
            tr[feats],
            ytr
        )

        # Teacher probabilities
        teacher_proba = teacher.predict_proba(tr[feats])

        proba = np.full(
            (len(tr), n),
            1e-6,
            dtype=np.float64
        )

        proba[:, teacher.classes_.astype(int)] = teacher_proba

        proba /= proba.sum(axis=1, keepdims=True)

        # Softened teacher targets
        soft = softmax(
            np.log(np.clip(proba, 1e-12, 1.0))
            / a.temperature,
            axis=1
        )

        # --------------------------------------------------
        # STANDARDIZATION
        # --------------------------------------------------

        mean, std = standardize_fit(
            tr[feats].values.astype("float32")
        )

        Xtr = (
            tr[feats].values.astype("float32") - mean
        ) / std

        Xte = te[feats].values.astype("float32")

        # --------------------------------------------------
        # STUDENTS
        # --------------------------------------------------

        print("\n[3/4] Training student models...")

        rows = {}

        for tag, soft_targets in [
            ("student_distilled", soft),
            ("student_hard_labels", None),
        ]:

            print(f"\nTraining: {tag}")

            net = train_student(
                Xtr,
                ytr,
                soft_targets,
                n,
                T=a.temperature
            )

            path = md / f"{tag}_{task}.npz"

            mlp_to_npz(
                net,
                path,
                mean=mean,
                std=std
            )

            # Load NumPy inference weights
            w = np.load(path)

            def predict_student(x):
                x = np.asarray(x, dtype="float32")

                x = (
                    x - w["mean"]
                ) / w["std"]

                return mlp_forward(w, x).argmax(axis=1)

            predictions = predict_student(Xte)

            rows[tag] = {
                **clf_metrics(yte, predictions),

                "params": int(
                    sum(
                        p.numel()
                        for p in net.parameters()
                    )
                ),

                "size_kb": float(
                    path.stat().st_size / 1024
                ),

                "latency_ms_numpy": float(
                    latency_ms(
                        predict_student,
                        Xte
                    )
                ),
            }

            print(f"  Saved: {path}")

        # --------------------------------------------------
        # DECISION TREE BASELINE
        # --------------------------------------------------

        print("\nTraining Decision Tree...")

        dt = make_model(
            "dt",
            out,
            task
        )

        dt.fit(
            tr[feats],
            ytr
        )

        rows["decision_tree"] = {
            **clf_metrics(
                yte,
                dt.predict(te[feats])
            ),

            "size_kb": float(
                len(pickle.dumps(dt)) / 1024
            ),

            "latency_ms": float(
                latency_ms(
                    lambda x: dt.predict(x),
                    te[feats].values
                )
            ),
        }

        # --------------------------------------------------
        # TEACHER RESULTS
        # --------------------------------------------------

        rows["teacher_lightgbm"] = {
            **clf_metrics(
                yte,
                teacher.predict(te[feats])
            ),

            "size_kb": float(
                len(
                    teacher.booster_.model_to_string()
                ) / 1024
            ),

            "latency_ms": float(
                latency_ms(
                    teacher.predict,
                    te[feats].values
                )
            ),
        }

        res[task] = rows

        # Print task results
        print(f"\n{task.upper()} RESULTS")

        for name, values in rows.items():

            print(f"\n{name}")

            for metric, value in values.items():

                if isinstance(value, (int, float)):
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value}")

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    print("\n[4/4] Saving results...")

    result_file = out / "distillation_results.json"

    save_json(
        res,
        result_file
    )

    print("\n" + "=" * 55)
    print(" STEP 8 COMPLETED")
    print("=" * 55)

    print(f"Results saved: {result_file}")


if __name__ == "__main__":
    main()
