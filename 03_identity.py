
"""
Step 3 - L1 Identity Layer

C01: LightGBM device classifier

C02: Contrastive encoder (Supervised Contrastive Loss)
     -> Fingerprint
     -> Mahalanobis open-set score
     -> Energy score
     -> Maximum probability rule
     -> Prototype enrollment

Held-out devices (is_holdout_device=1):
    Never used for known-device training.
    Validation windows tune unknown threshold.
    Test windows evaluate unknown detection.

Usage:
    python 03_identity.py

Optional:
    python 03_identity.py --epochs 80
    python 03_identity.py --enroll-windows 3 6 12 24
"""

import argparse

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.special import logsumexp

from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score
)
from sklearn.preprocessing import LabelEncoder

from pathlib import Path

from common import (
    SEED,
    clf_metrics,
    final_features,
    id_frame,
    latency_ms,
    load_dataset,
    make_lgbm,
    mlp_to_npz,
    models_dir,
    save_json,
    standardize_fit
)

from fingerprint import FingerprintModel, Registry


# ============================================================
# DIRECTORY PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"


# ============================================================
# SUPERVISED CONTRASTIVE LOSS
# ============================================================

def supcon_loss(z, y, T=0.1):

    z = F.normalize(z, dim=1)

    sim = z @ z.T / T

    eye = torch.eye(
        len(y),
        dtype=torch.bool
    )

    sim = sim.masked_fill(
        eye,
        -1e9
    )

    pos = (
        (y[:, None] == y[None, :])
        & ~eye
    )

    logp = sim - torch.logsumexp(
        sim,
        dim=1,
        keepdim=True
    )

    n_pos = pos.sum(1)

    ok = n_pos > 0

    return (
        -(logp * pos).sum(1)[ok]
        / n_pos[ok]
    ).mean()


# ============================================================
# CONTRASTIVE ENCODER TRAINING
# ============================================================

def train_encoder(
    X,
    y,
    emb=64,
    hid=128,
    epochs=80,
    bs=128,
    lr=1e-3
):

    torch.manual_seed(SEED)

    enc = nn.Sequential(
        nn.Linear(X.shape[1], hid),
        nn.ReLU(),
        nn.Linear(hid, emb)
    )

    opt = torch.optim.Adam(
        enc.parameters(),
        lr=lr,
        weight_decay=1e-5
    )

    Xt = torch.tensor(
        X,
        dtype=torch.float32
    )

    yt = torch.tensor(
        y,
        dtype=torch.long
    )

    for ep in range(epochs):

        perm = torch.randperm(
            len(Xt)
        )

        for i in range(0, len(Xt), bs):

            idx = perm[i:i + bs]

            if len(idx) < 4:
                continue

            opt.zero_grad()

            loss = supcon_loss(
                enc(Xt[idx]),
                yt[idx]
            )

            loss.backward()

            opt.step()

    return enc


# ============================================================
# OPEN-SET THRESHOLD
# ============================================================

def best_threshold(known, unknown):

    """
    Threshold on unknown-ness score.

    Known  = 0
    Unknown = 1

    Maximize balanced accuracy.
    """

    cands = np.unique(
        np.r_[known, unknown]
    )

    best = -1

    tau = cands[0]

    for t in cands:

        ba = 0.5 * (
            (known <= t).mean()
            + (unknown > t).mean()
        )

        if ba > best:

            best = ba

            tau = t

    return float(tau)


# ============================================================
# OPEN-SET EVALUATION
# ============================================================

def open_set_eval(
    score_known,
    score_unknown,
    tau
):

    y = np.r_[
        np.zeros(len(score_known)),
        np.ones(len(score_unknown))
    ]

    s = np.r_[
        score_known,
        score_unknown
    ]

    return {

        "auroc": float(
            roc_auc_score(y, s)
        ),

        "balanced_acc": float(
            balanced_accuracy_score(
                y,
                s > tau
            )
        ),

        "known_accept_rate": float(
            (score_known <= tau).mean()
        ),

        "unknown_detect_rate": float(
            (score_unknown > tau).mean()
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description="L1 Identity Layer: Device Identification and Open-Set Detection"
    )

    ap.add_argument(
        "--out-dir",
        default=str(OUT_DIR)
    )

    ap.add_argument(
        "--epochs",
        type=int,
        default=80
    )

    ap.add_argument(
        "--enroll-windows",
        type=int,
        nargs="*",
        default=[3, 6, 12, 24]
    )

    a = ap.parse_args()

    out = Path(a.out_dir)

    if not out.exists():

        raise SystemExit(
            f"Dataset directory not found: {out}"
        )

    print("=" * 60)

    print("L1 IDENTITY LAYER")

    print("=" * 60)

    print("Dataset directory:", out)

    print("Encoder epochs   :", a.epochs)

    print("Enrollment sizes :", a.enroll_windows)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\n[1/7] Loading dataset...")

    df, _ = load_dataset(str(out))

    feats = final_features(
        df,
        str(out)
    )

    idf = id_frame(df)

    tr, va, te = (
        idf[idf.split == s]
        for s in ("train", "val", "test")
    )

    if tr.empty or va.empty or te.empty:

        raise SystemExit(
            "Training, validation or test identity data is empty."
        )

    print("Training windows  :", len(tr))

    print("Validation windows:", len(va))

    print("Test windows      :", len(te))

    print("Features          :", len(feats))

    # --------------------------------------------------------
    # Encode device labels
    # --------------------------------------------------------

    enc_lab = LabelEncoder().fit(
        idf.device_name
    )

    classes = list(
        enc_lab.classes_
    )

    ytr, yva, yte = (
        enc_lab.transform(x.device_name)
        for x in (tr, va, te)
    )

    res = {
        "n_features": len(feats),
        "classes": classes
    }

    print("Known devices:", len(classes))

    # --------------------------------------------------------
    # Model directory
    # --------------------------------------------------------

    md = models_dir(str(out))

    md.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # C01: LIGHTGBM DEVICE CLASSIFIER
    # ========================================================

    print("\n[2/7] Training C01 LightGBM...")

    lgbm = make_lgbm(
        str(out),
        "identity"
    ).fit(
        tr[feats],
        ytr
    )

    res["C01_lightgbm"] = {

        "val": clf_metrics(
            yva,
            lgbm.predict(va[feats])
        ),

        "test": clf_metrics(
            yte,
            lgbm.predict(te[feats])
        ),

        "latency_ms": latency_ms(
            lgbm.predict,
            te[feats].values
        )
    }

    lgbm.booster_.save_model(
        str(md / "id_lgbm.txt")
    )

    print(
        "C01 LightGBM test:",
        res["C01_lightgbm"]["test"]
    )

    # ========================================================
    # C02: CONTRASTIVE ENCODER
    # ========================================================

    print("\n[3/7] Training C02 Contrastive Encoder...")

    Xtr = tr[feats].values.astype(
        "float32"
    )

    mean, std = standardize_fit(Xtr)

    norm = lambda d: (
        (d[feats].values.astype("float32") - mean)
        / std
    )

    enc = train_encoder(
        norm(tr),
        ytr,
        epochs=a.epochs
    )

    mlp_to_npz(
        enc,
        md / "encoder.npz",
        mean=mean,
        std=std
    )

    fp = FingerprintModel(
        md / "encoder.npz"
    )

    emb = lambda d: fp.embed(
        d[feats].values
    )

    Ztr = emb(tr)

    Zva = emb(va)

    Zte = emb(te)

    print("Fingerprint dimension:", Ztr.shape[1])

    # ========================================================
    # PROTOTYPE IDENTIFICATION
    # ========================================================

    print("\n[4/7] Building device prototypes...")

    protos = np.stack([

        Ztr[ytr == c].mean(0)

        for c in range(len(classes))

    ])

    protos /= np.linalg.norm(
        protos,
        axis=1,
        keepdims=True
    )

    cen = Ztr - protos[ytr]

    P = LedoitWolf().fit(
        cen
    ).precision_

    # --------------------------------------------------------
    # Device registry
    # --------------------------------------------------------

    devices = {}

    for c, name in enumerate(classes):

        r = tr[
            tr.device_name == name
        ].iloc[0]

        devices[name] = {

            "mac": r.device_mac,

            "type": r.device_type,

            "prototype": protos[c].tolist(),

            "n_windows": int(
                (ytr == c).sum()
            ),

            "source": "training"
        }

    registry = {

        "version": 1,

        "features": feats,

        "precision": P.tolist(),

        "devices": devices,

        "tau": {}
    }

    save_json(
        registry,
        md / "registry.json"
    )

    save_json(
        classes,
        md / "id_classes.json"
    )

    reg = Registry(
        md / "registry.json"
    )

    d_te = reg.distances(
        Zte
    )

    res["C02_prototype_identification_test"] = clf_metrics(
        yte,
        d_te.argmin(1)
    )

    print(
        "C02 Prototype ID test:",
        res["C02_prototype_identification_test"]
    )

    # ========================================================
    # OPEN-SET SCORING
    # ========================================================

    print("\n[5/7] Evaluating open-set detection...")

    unk = df[
        (df.is_holdout_device == 1)
        & (df.is_attack_capture == 0)
    ]

    uva = unk[
        unk.split == "val"
    ]

    ute = unk[
        unk.split == "test"
    ]

    known_te = te

    if len(unk) == 0:

        print(
            "No holdout devices: thresholds set at "
            "95% known-accept on validation."
        )

        print(
            "Open-set evaluation will be skipped."
        )

    # --------------------------------------------------------
    # Scoring functions
    # --------------------------------------------------------

    energy = lambda d: -logsumexp(
        lgbm.predict(
            d[feats],
            raw_score=True
        ),
        axis=1
    )

    maxp = lambda d: (
        1 - lgbm.predict_proba(
            d[feats]
        ).max(1)
    )

    maha = lambda d: reg.score(
        emb(d)
    )[0]

    scorers = {

        "mahalanobis": maha,

        "energy": energy,

        "max_probability": maxp
    }

    tau = {}

    os_res = {}

    # --------------------------------------------------------
    # Threshold tuning and evaluation
    # --------------------------------------------------------

    for name, fn in scorers.items():

        sk_va = fn(va)

        if len(unk):

            tau[name] = (

                best_threshold(
                    sk_va,
                    fn(uva)
                )

                if len(uva)

                else float(
                    np.quantile(sk_va, 0.95)
                )
            )

            os_res[name] = (

                open_set_eval(
                    fn(known_te),
                    fn(ute),
                    tau[name]
                )

                if len(ute)

                else {}
            )

        else:

            tau[name] = float(
                np.quantile(
                    sk_va,
                    0.95
                )
            )

    # --------------------------------------------------------
    # Old fixed 70% probability rule
    # --------------------------------------------------------

    if len(unk) and len(ute):

        fixed = open_set_eval(

            1 - lgbm.predict_proba(
                known_te[feats]
            ).max(1),

            1 - lgbm.predict_proba(
                ute[feats]
            ).max(1),

            0.30
        )

        os_res[
            "old_fixed_70pct_rule"
        ] = fixed

    res["open_set"] = {

        "tau": tau,

        "test": os_res,

        "tuned_on": (
            "val windows of held-out devices"
        )
    }

    registry["tau"] = tau

    save_json(
        registry,
        md / "registry.json"
    )

    print(
        "Open-set results:",
        {
            k: round(v.get("auroc", 0), 3)
            for k, v in os_res.items()
        }
    )

    # ========================================================
    # PROTOTYPE ENROLLMENT
    # ========================================================

    print("\n[6/7] Prototype enrollment...")

    enroll_res = {}

    for name in sorted(
        unk.device_name.unique()
    ):

        d = unk[
            unk.device_name == name
        ].sort_values("window_idx")

        d_tr = d[
            d.split == "train"
        ]

        d_te = d[
            d.split == "test"
        ]

        rows = []

        for n in a.enroll_windows:

            if len(d_tr) < n or not len(d_te):
                continue

            r2 = Registry(
                md / "registry.json"
            )

            r2.enroll(

                name,

                d.device_mac.iloc[0],

                d.device_type.iloc[0],

                emb(d_tr.iloc[:n])
            )

            pred_new = np.array(
                r2.names
            )[
                r2.distances(
                    emb(d_te)
                ).argmin(1)
            ]

            pred_known = np.array(
                r2.names
            )[
                r2.distances(
                    Zte
                ).argmin(1)
            ]

            rows.append({

                "enroll_windows": n,

                "minutes_of_traffic": (
                    n * 5 / 60
                ),

                "new_device_identified": float(
                    (pred_new == name).mean()
                ),

                "known_devices_still_correct": float(
                    (
                        pred_known
                        == np.array(classes)[yte]
                    ).mean()
                )
            })

        enroll_res[name] = rows

    res["prototype_enrollment"] = enroll_res

    print(
        "Enrollment:",
        {
            k: v[-1] if v else None
            for k, v in enroll_res.items()
        }
    )

    # ========================================================
    # SAVE EMBEDDINGS
    # ========================================================

    embeddings = pd.DataFrame(

        np.vstack([
            Ztr,
            Zva,
            Zte
        ]),

        columns=[
            f"e{i}"
            for i in range(Ztr.shape[1])
        ]

    ).assign(

        window_id=np.r_[
            tr.window_id,
            va.window_id,
            te.window_id
        ],

        device_name=np.r_[
            tr.device_name,
            va.device_name,
            te.device_name
        ]

    )

    embeddings.to_csv(
        out / "embeddings_dataset.csv",
        index=False
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    save_json(
        res,
        out / "identity_results.json"
    )

    print("\n" + "=" * 60)

    print("L1 IDENTITY LAYER COMPLETED")

    print("=" * 60)

    print("Results:")
    print(out / "identity_results.json")

    print("\nModels:")
    print(md)

    print("\nGenerated files:")

    print("1. identity_results.json")

    print("2. embeddings_dataset.csv")

    print("3. models/id_lgbm.txt")

    print("4. models/encoder.npz")

    print("5. models/registry.json")

    print("6. models/id_classes.json")

    print("=" * 60)


if __name__ == "__main__":

    main()