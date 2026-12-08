
"""
Step 7 (C09) - Baselines for thesis tables.

Identity:
    RF, XGBoost, CatBoost, Decision Tree, KNN, 1D-CNN, GRU
    LightGBM = reference

Attack:
    RF, XGBoost, CatBoost, Decision Tree, KNN, 1D-CNN, LSTM
    LightGBM = reference

Anomaly:
    Isolation Forest, One-Class SVM, LOF
    Autoencoder from Step 4 = reference

Open-set:
    Max-probability rule is evaluated in 03_identity.py

Sequence models:
    Read first 32 packets of each window (sequences.npy).

Suricata:
    See 07b_suricata.py.

Tuned parameters:
    Parameters from 09_tune.py are used when present.

Run:
    python .\07_baselines.py
"""

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import OneClassSVM

from common import (
    SEED,
    clf_metrics,
    final_features,
    id_frame,
    l2_frame,
    latency_ms,
    load_dataset,
    models_dir,
    save_json,
)

from model_zoo import MODELS, make_model


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"


# ============================================================
# 1D CNN MODEL
# ============================================================

class CNN1D(nn.Module):

    def __init__(self, c_in, n):

        super().__init__()

        self.f = nn.Sequential(
            nn.Conv1d(
                c_in,
                32,
                3,
                padding=1,
            ),

            nn.ReLU(),

            nn.Conv1d(
                32,
                64,
                3,
                padding=1,
            ),

            nn.ReLU(),

            nn.AdaptiveMaxPool1d(1),
        )

        self.o = nn.Linear(64, n)

    def forward(self, x):
        # Input shape: (B, L, C)

        return self.o(
            self.f(
                x.transpose(1, 2)
            ).squeeze(-1)
        )


# ============================================================
# GRU / LSTM MODEL
# ============================================================

class RNN(nn.Module):

    def __init__(self, c_in, n, kind):

        super().__init__()

        self.r = (
            nn.GRU if kind == "gru" else nn.LSTM
        )(
            c_in,
            64,
            batch_first=True,
        )

        self.o = nn.Linear(64, n)

    def forward(self, x):

        out, _ = self.r(x)

        return self.o(
            out[:, -1]
        )


# ============================================================
# SEQUENCE MODEL TRAINING
# ============================================================

def fit_seq(
    net,
    Xtr,
    ytr,
    epochs=15,
    bs=64,
    lr=2e-3,
):

    torch.manual_seed(SEED)

    opt = torch.optim.Adam(
        net.parameters(),
        lr=lr,
    )

    Xt = torch.tensor(
        Xtr,
        dtype=torch.float32,
    )

    yt = torch.tensor(
        ytr,
        dtype=torch.long,
    )

    for _ in range(epochs):

        perm = torch.randperm(
            len(Xt)
        )

        net.train()

        for i in range(0, len(Xt), bs):

            idx = perm[i:i + bs]

            opt.zero_grad()

            loss = nn.functional.cross_entropy(
                net(Xt[idx]),
                yt[idx],
            )

            loss.backward()

            opt.step()

    return net


# ============================================================
# SEQUENCE PREDICTION
# ============================================================

def seq_predict(net, X):

    net.eval()

    with torch.no_grad():

        X_tensor = torch.tensor(
            X,
            dtype=torch.float32,
        )

        return (
            net(X_tensor)
            .argmax(1)
            .numpy()
        )


# ============================================================
# TABULAR MODEL
# ============================================================

def run_tabular(
    name,
    out,
    task,
    tr,
    te,
    ytr,
    yte,
    feats,
):

    m = make_model(
        name,
        out,
        task,
    )

    t = time.perf_counter()

    m.fit(
        tr[feats],
        ytr,
    )

    fit_s = (
        time.perf_counter() - t
    )

    pred = np.asarray(
        m.predict(te[feats])
    ).ravel()

    return {
        **clf_metrics(yte, pred),

        "train_s": fit_s,

        "latency_ms": latency_ms(
            lambda x: m.predict(x),
            te[feats].values,
        ),

        "size_kb": (
            len(pickle.dumps(m)) / 1024
        ),
    }


# ============================================================
# CLASSIFICATION EXPERIMENT
# ============================================================

def classification(
    out,
    df,
    seq,
    feats,
    task,
    fr,
    label,
    seq_models,
):

    tr = fr[
        fr.split == "train"
    ]

    te = fr[
        fr.split == "test"
    ]

    if tr.empty or te.empty:

        raise RuntimeError(
            f"{task}: training or test split is empty."
        )

    lab = LabelEncoder().fit(
        fr[label]
    )

    ytr = lab.transform(
        tr[label]
    )

    yte = lab.transform(
        te[label]
    )

    res = {}

    # --------------------------------------------------------
    # TABULAR MODELS
    # --------------------------------------------------------

    for name in MODELS:

        try:

            res[name] = run_tabular(
                name,
                out,
                task,
                tr,
                te,
                ytr,
                yte,
                feats,
            )

        except Exception as e:

            res[name] = {
                "error": str(e)
            }

        print(
            f"  {task:8s} {name:9s}",
            {
                k: round(v, 4)
                for k, v in res[name].items()
                if isinstance(v, (float, int))
            },
        )

    # --------------------------------------------------------
    # SEQUENCE MODELS
    # --------------------------------------------------------

    if seq is not None:

        Str = seq[tr.index]

        Ste = seq[te.index]

        for kind in seq_models:

            try:

                if kind == "cnn1d":

                    net = CNN1D(
                        seq.shape[2],
                        len(lab.classes_),
                    )

                else:

                    net = RNN(
                        seq.shape[2],
                        len(lab.classes_),
                        kind,
                    )

                t = time.perf_counter()

                fit_seq(
                    net,
                    Str,
                    ytr,
                )

                fit_s = (
                    time.perf_counter() - t
                )

                pred = seq_predict(
                    net,
                    Ste,
                )

                lat = latency_ms(
                    lambda x: seq_predict(net, x),
                    Ste,
                )

                res[kind] = {
                    **clf_metrics(yte, pred),

                    "train_s": fit_s,

                    "latency_ms": lat,

                    "size_kb": (
                        sum(
                            p.numel()
                            for p in net.parameters()
                        ) * 4 / 1024
                    ),
                }

            except Exception as e:

                res[kind] = {
                    "error": str(e)
                }

            print(
                f"  {task:8s} {kind:9s}",
                {
                    k: round(v, 4)
                    for k, v in res[kind].items()
                    if isinstance(v, (float, int))
                },
            )

    return res


# ============================================================
# ANOMALY DETECTION
# ============================================================

def anomaly(
    out,
    df,
    feats,
    quantile=0.99,
):

    fr = l2_frame(df)

    res = {}

    makers = {

        "isolation_forest": lambda: make_pipeline(
            StandardScaler(),
            IsolationForest(
                n_estimators=200,
                random_state=SEED,
            ),
        ),

        "one_class_svm": lambda: make_pipeline(
            StandardScaler(),
            OneClassSVM(
                nu=0.05,
                gamma="scale",
            ),
        ),

        "lof": lambda: make_pipeline(
            StandardScaler(),
            LocalOutlierFactor(
                n_neighbors=20,
                novelty=True,
            ),
        ),
    }

    types = sorted({
        t or "all"
        for t in fr.device_type
        if pd.notna(t)
    })

    for name, mk in makers.items():

        scores = []
        flags = []
        truth = []

        per_attack = {}

        t0 = time.perf_counter()

        for ty in types:

            d = (
                fr
                if ty == "all"
                else fr[fr.device_type == ty]
            )

            ben_tr = d[
                (d.split == "train")
                & (d.is_attack_capture == 0)
            ]

            ben_va = d[
                (d.split == "val")
                & (d.is_attack_capture == 0)
            ]

            te = d[
                d.split == "test"
            ]

            if (
                len(ben_tr) < 30
                or len(ben_va) == 0
                or len(te) == 0
            ):
                continue

            try:

                m = mk().fit(
                    ben_tr[feats]
                )

                sc = lambda x: -m.score_samples(
                    x[feats]
                )

                thr = np.quantile(
                    sc(ben_va),
                    quantile,
                )

                s = sc(te)

                predicted = (
                    s > thr
                )

                scores.extend(
                    list(s)
                )

                flags.extend(
                    list(predicted)
                )

                truth.extend(
                    list(
                        te.is_attack_capture.values
                    )
                )

                # Per-attack detection.
                for attack_name in te.attack_label.unique():

                    if attack_name != "benign":

                        attack_mask = (
                            te.attack_label == attack_name
                        ).values

                        per_attack.setdefault(
                            attack_name,
                            [],
                        ).extend(
                            list(
                                predicted[attack_mask]
                            )
                        )

            except Exception as e:

                print(
                    f"  Warning: {name}, "
                    f"device type {ty}: {e}"
                )

        truth = np.asarray(
            truth
        )

        flags = np.asarray(
            flags
        )

        scores = np.asarray(
            scores
        )

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        if len(truth) == 0:

            res[name] = {
                "error": "No valid anomaly test samples."
            }

            print(
                f"  anomaly  {name:17s}: no valid samples."
            )

            continue

        if len(np.unique(truth)) < 2:

            res[name] = {
                "error": (
                    "AUROC requires both benign "
                    "and attack samples."
                )
            }

            print(
                f"  anomaly  {name:17s}: "
                "only one class found."
            )

            continue

        res[name] = {

            "auroc": float(
                roc_auc_score(
                    truth,
                    scores,
                )
            ),

            "tpr": float(
                flags[truth == 1].mean()
            ),

            "fpr": float(
                flags[truth == 0].mean()
            ),

            "tpr_by_attack": {
                k: float(np.mean(v))
                for k, v in per_attack.items()
            },

            "train_s": (
                time.perf_counter() - t0
            ),
        }

        print(
            f"  anomaly  {name:17s}",
            {
                k: round(v, 3)
                for k, v in res[name].items()
                if isinstance(v, (float, int))
            },
        )

    return res


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description="Step 7 - Baseline Model Evaluation"
    )

    ap.add_argument(
        "--out-dir",
        default=str(OUT_DIR),
        help="Dataset output directory",
    )

    a = ap.parse_args()

    out = Path(a.out_dir)

    dataset_path = (
        out / "dataset_windows.csv"
    )

    if not dataset_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    print("\n========================================")
    print(" STEP 7 - BASELINE MODEL EVALUATION")
    print("========================================")

    print(
        f"Dataset directory: {out}"
    )

    print(
        "\n[1/5] Loading dataset..."
    )

    df, seq = load_dataset(out)

    print(
        f"Total windows: {len(df)}"
    )

    print(
        f"Features: {len(final_features(df, out))}"
    )

    # --------------------------------------------------------
    # LOAD FEATURES
    # --------------------------------------------------------

    print(
        "\n[2/5] Preparing features..."
    )

    feats = final_features(
        df,
        out,
    )

    print(
        f"Selected features: {len(feats)}"
    )

    # --------------------------------------------------------
    # IDENTITY BASELINES
    # --------------------------------------------------------

    print(
        "\n[3/5] Running identity baselines..."
    )

    identity_results = classification(
        out,
        df,
        seq,
        feats,
        "identity",
        id_frame(df),
        "device_name",
        ["cnn1d", "gru"],
    )

    # --------------------------------------------------------
    # ATTACK BASELINES
    # --------------------------------------------------------

    print(
        "\n[4/5] Running attack baselines..."
    )

    attack_results = classification(
        out,
        df,
        seq,
        feats,
        "attack",
        l2_frame(df),
        "attack_label",
        ["cnn1d", "lstm"],
    )

    # --------------------------------------------------------
    # ANOMALY BASELINES
    # --------------------------------------------------------

    print(
        "\n[5/5] Running anomaly baselines..."
    )

    anomaly_results = anomaly(
        out,
        df,
        feats,
    )

    # --------------------------------------------------------
    # COMBINE RESULTS
    # --------------------------------------------------------

    res = {

        "identity": identity_results,

        "attack": attack_results,

        "anomaly": anomaly_results,
    }

    # --------------------------------------------------------
    # SAVE JSON RESULTS
    # --------------------------------------------------------

    json_path = (
        out / "baselines_results.json"
    )

    save_json(
        res,
        json_path,
    )

    # --------------------------------------------------------
    # SAVE CSV RESULTS
    # --------------------------------------------------------

    rows = [

        {
            "task": task,

            "model": model,

            **{
                k: v
                for k, v in result.items()
                if isinstance(v, (int, float))
            },
        }

        for task, models in res.items()

        for model, result in models.items()

        if "error" not in result
    ]

    table_path = (
        out / "baselines_table.csv"
    )

    pd.DataFrame(
        rows
    ).to_csv(
        table_path,
        index=False,
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n========================================")
    print(" STEP 7 COMPLETED")
    print("========================================")

    print(
        f"Results JSON : {json_path}"
    )

    print(
        f"Results CSV  : {table_path}"
    )

    print(
        f"Models directory: {models_dir(out)}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()