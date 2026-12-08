
"""
STEP 4 - L2 BEHAVIOUR LAYER

C03: Autoencoder per device type (benign-only training)
C04: LightGBM attack classifier
Fusion: AE OR LightGBM
C05: SHAP + Autoencoder reconstruction-error explanations

Unseen attack experiment:
    Retrain LightGBM without attack X.
    Test on attack X and benign windows.

Run:
    python .\04_behaviour.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

from ae_bank import AEBank, tkey

from common import (
    SEED,
    clf_metrics,
    final_features,
    l2_frame,
    latency_ms,
    load_dataset,
    make_lgbm,
    mlp_to_npz,
    models_dir,
    save_json,
    standardize_fit,
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"


# ============================================================
# BENIGN WINDOW IDENTIFICATION
# ============================================================

def get_benign_mask(data):
    """
    Identify benign windows using attack_label.

    Primary method:
        attack_label == benign

    Fallback:
        is_attack_capture == 0

    The fallback is used only when no recognized benign label
    exists in the supplied dataframe.
    """

    if "attack_label" not in data.columns:
        raise ValueError(
            "attack_label column is missing from dataset."
        )

    labels = (
        data["attack_label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    benign_names = {
        "benign",
        "normal",
        "normal_traffic",
        "normal traffic",
        "background",
    }

    mask = labels.isin(benign_names)

    # Use capture metadata only if no benign label is recognized.
    if not mask.any():

        if "is_attack_capture" in data.columns:

            capture_flag = pd.to_numeric(
                data["is_attack_capture"],
                errors="coerce",
            )

            mask = capture_flag.eq(0)

            if mask.any():
                print(
                    "WARNING: No explicit benign attack_label "
                    "was found. Using is_attack_capture == 0."
                )

    return mask


def print_label_distribution(data, title):
    """Print attack-label distribution."""

    print(f"\n{title}")

    counts = (
        data["attack_label"]
        .astype(str)
        .value_counts()
        .sort_index()
    )

    for label, count in counts.items():
        print(f"  {label}: {count}")


# ============================================================
# C03 - AUTOENCODER
# ============================================================

def train_ae(
    X,
    hid=32,
    bott=8,
    epochs=120,
    bs=64,
    lr=1e-3,
):
    """
    Train an autoencoder using benign training windows only.
    """

    if len(X) < 1:
        raise ValueError("Cannot train AE with an empty dataset.")

    torch.manual_seed(SEED)

    d = X.shape[1]

    ae = nn.Sequential(
        nn.Linear(d, hid),
        nn.ReLU(),

        nn.Linear(hid, bott),
        nn.ReLU(),

        nn.Linear(bott, hid),
        nn.ReLU(),

        nn.Linear(hid, d),
    )

    optimizer = torch.optim.Adam(
        ae.parameters(),
        lr=lr,
        weight_decay=1e-5,
    )

    Xt = torch.tensor(
        X,
        dtype=torch.float32,
    )

    ae.train()

    for epoch in range(epochs):

        permutation = torch.randperm(len(Xt))

        epoch_loss = []

        for i in range(0, len(Xt), bs):

            xb = Xt[permutation[i:i + bs]]

            optimizer.zero_grad()

            reconstructed = ae(xb)

            loss = (
                (reconstructed - xb) ** 2
            ).mean()

            loss.backward()

            optimizer.step()

            epoch_loss.append(loss.item())

        if (epoch + 1) % 20 == 0:

            print(
                f"    Epoch {epoch + 1}/{epochs} "
                f"- Loss: {np.mean(epoch_loss):.6f}"
            )

    ae.eval()

    return ae


# ============================================================
# C05 - SHAP
# ============================================================

def shap_values_for(model, X, cls_idx):
    """
    Calculate SHAP values for predicted classes.
    """

    import shap

    explainer = shap.TreeExplainer(model)

    values = explainer.shap_values(X)

    if isinstance(values, list):

        return np.stack([
            values[int(c)][i]
            for i, c in enumerate(cls_idx)
        ])

    values = np.asarray(values)

    # SHAP output: samples x features x classes
    if values.ndim == 3:

        return np.stack([
            values[i, :, int(c)]
            for i, c in enumerate(cls_idx)
        ])

    # Binary classifier: samples x features
    if values.ndim == 2:

        return values

    raise ValueError(
        f"Unexpected SHAP output shape: {values.shape}"
    )


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_ae_threshold(meta, device_types):
    """
    Select threshold for each device type.
    Fall back to global AE threshold when needed.
    """

    thresholds = []

    for device_type in device_types:

        key = tkey(device_type)

        if key in meta:

            threshold = meta[key].get(
                "threshold",
                np.inf,
            )

        elif "all" in meta:

            threshold = meta["all"].get(
                "threshold",
                np.inf,
            )

        else:

            threshold = np.inf

        thresholds.append(threshold)

    return np.asarray(
        thresholds,
        dtype=float,
    )


def safe_auc(y_true, scores):
    """Return AUROC when both classes are present."""

    if len(np.unique(y_true)) < 2:
        return None

    return float(
        roc_auc_score(y_true, scores)
    )


def calculate_ae_metrics(te, ae_flag, scores):

    is_attack = (
        te.attack_label != "benign"
    ).values

    tpr = (
        float(ae_flag[is_attack].mean())
        if is_attack.any()
        else None
    )

    fpr = (
        float(ae_flag[~is_attack].mean())
        if (~is_attack).any()
        else None
    )

    tpr_by_attack = {}

    for attack_name in sorted(
        te.attack_label.astype(str).unique()
    ):

        if attack_name.lower() == "benign":
            continue

        mask = (
            te.attack_label.astype(str) == attack_name
        ).values

        if mask.any():

            tpr_by_attack[attack_name] = float(
                ae_flag[mask].mean()
            )

    return {
        "auroc_attack_vs_benign": safe_auc(
            is_attack,
            scores,
        ),
        "tpr": tpr,
        "fpr": fpr,
        "tpr_by_attack": tpr_by_attack,
    }


def predict_non_benign(model, data, label_encoder):
    """
    Predict whether a window is non-benign.

    Returns True for every predicted class other than benign.
    """

    pred = model.predict(data)

    benign_index = list(
        label_encoder.classes_
    ).index("benign")

    return pred != benign_index


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Step 4 - L2 Behaviour Layer"
    )

    parser.add_argument(
        "--out-dir",
        default=str(OUT_DIR),
    )

    parser.add_argument(
        "--ae-epochs",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--ae-quantile",
        type=float,
        default=0.99,
    )

    parser.add_argument(
        "--max-explain",
        type=int,
        default=200,
    )

    args = parser.parse_args()

    if not 0 < args.ae_quantile < 1:
        raise ValueError(
            "--ae-quantile must be between 0 and 1."
        )

    out = Path(args.out_dir)

    md = Path(models_dir(out))

    dataset_file = out / "dataset_windows.csv"

    if not dataset_file.exists():

        raise FileNotFoundError(
            f"\nDataset not found: {dataset_file}\n"
            "Run Step 1 first."
        )

    md.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n========================================")
    print(" STEP 4 - L2 BEHAVIOUR LAYER")
    print("========================================")

    print(f"Dataset directory : {out}")
    print(f"Models directory  : {md}")

    # --------------------------------------------------------
    # [1/7] LOAD DATASET
    # --------------------------------------------------------

    print("\n[1/7] Loading dataset...")

    df, _ = load_dataset(out)

    feats = final_features(df, out)

    print(f"Total windows : {len(df)}")
    print(f"Features      : {len(feats)}")

    if not feats:
        raise ValueError("No model features found.")

    # --------------------------------------------------------
    # [2/7] PREPARE SPLITS
    # --------------------------------------------------------

    print(
        "\n[2/7] Preparing L2 train/validation/test splits..."
    )

    fr = l2_frame(df)

    tr = fr[fr.split == "train"].copy()
    va = fr[fr.split == "val"].copy()
    te = fr[fr.split == "test"].copy()

    if len(tr) == 0 or len(va) == 0 or len(te) == 0:

        raise ValueError(
            "Train, validation or test split is empty. "
            "Check common.py -> l2_frame()."
        )

    print(f"Train windows      : {len(tr)}")
    print(f"Validation windows : {len(va)}")
    print(f"Test windows       : {len(te)}")

    print_label_distribution(
        tr,
        "Training attack-label distribution:",
    )

    print_label_distribution(
        va,
        "Validation attack-label distribution:",
    )

    print_label_distribution(
        te,
        "Test attack-label distribution:",
    )

    res = {
        "n_features": len(feats),
        "n_train": int(len(tr)),
        "n_validation": int(len(va)),
        "n_test": int(len(te)),
    }

    # ========================================================
    # [3/7] C03 - AUTOENCODER
    # ========================================================

    print("\n[3/7] Training C03 Autoencoder...")

    # Identify benign training windows.
    benign_mask = get_benign_mask(tr)

    benign_tr = tr[benign_mask].copy()

    print(
        f"\nBenign training windows : {len(benign_tr)}"
    )

    print(
        f"Non-benign training windows : "
        f"{len(tr) - len(benign_tr)}"
    )

    if len(benign_tr) == 0:

        raise RuntimeError(
            "\nNo benign training windows were found.\n"
            "Check the attack_label values printed above.\n"
            "The Autoencoder must be trained using benign "
            "training windows only.\n"
            "Do not train it on attack windows just to avoid "
            "this error."
        )

    # Device types available in the training data.
    types = sorted({
        tkey(x)
        for x in tr.device_type.dropna().unique()
    })

    print(f"\nDevice types found: {types}")

    meta = {}

    # --------------------------------------------------------
    # Train per-device-type AE
    # --------------------------------------------------------

    for device_type in types:

        selected = benign_tr[
            benign_tr.device_type.map(tkey) == device_type
        ]

        if len(selected) < 30:

            print(
                f"Skipping AE for {device_type}: "
                f"only {len(selected)} benign windows."
            )

            continue

        print(
            f"\nTraining AE for device type: {device_type}"
        )

        X = selected[feats].values.astype(
            np.float32
        )

        mean, std = standardize_fit(X)

        X_scaled = (X - mean) / std

        ae = train_ae(
            X_scaled,
            epochs=args.ae_epochs,
        )

        model_path = md / f"ae_{device_type}.npz"

        mlp_to_npz(
            ae,
            model_path,
            mean=mean,
            std=std,
        )

        meta[device_type] = {
            "n_train": int(len(selected)),
        }

        print(f"Saved: {model_path}")

    # --------------------------------------------------------
    # Global AE
    # --------------------------------------------------------

    # IMPORTANT:
    # Always try the global AE.
    # This fixes the previous issue where all AEs could be
    # skipped because individual device types had few samples.

    if len(benign_tr) >= 30:

        print("\nTraining global AE: all")

        X_all = benign_tr[feats].values.astype(
            np.float32
        )

        mean_all, std_all = standardize_fit(X_all)

        X_all_scaled = (
            X_all - mean_all
        ) / std_all

        ae_all = train_ae(
            X_all_scaled,
            epochs=args.ae_epochs,
        )

        global_path = md / "ae_all.npz"

        mlp_to_npz(
            ae_all,
            global_path,
            mean=mean_all,
            std=std_all,
        )

        meta["all"] = {
            "n_train": int(len(benign_tr)),
        }

        print(f"Saved: {global_path}")

    else:

        print(
            "\nWARNING: Global AE skipped because "
            "fewer than 30 benign training windows exist."
        )

    if not meta:

        raise RuntimeError(
            "\nNo Autoencoder was trained.\n"
            f"Benign training windows: {len(benign_tr)}\n"
            "At least 30 benign training windows are required "
            "for the global Autoencoder."
        )

    # --------------------------------------------------------
    # Validation thresholds
    # --------------------------------------------------------

    print(
        "\nCalculating AE thresholds "
        "from benign validation windows..."
    )

    bank = AEBank(
        md,
        meta,
    )

    benign_va = va[
        get_benign_mask(va)
    ].copy()

    print(
        f"Benign validation windows: {len(benign_va)}"
    )

    for device_type in list(meta.keys()):

        if device_type == "all":

            validation = benign_va

        else:

            validation = benign_va[
                benign_va.device_type.map(tkey) == device_type
            ]

        if len(validation) > 0:

            scores, _ = bank.errors(
                validation[feats].values,
                validation.device_type.values,
            )

            threshold = float(
                np.quantile(
                    scores,
                    args.ae_quantile,
                )
            )

        else:

            threshold = float("inf")

        meta[device_type]["threshold"] = threshold

        print(
            f"  {device_type}: "
            f"threshold = {threshold:.6f}"
        )

    bank.meta = meta

    # --------------------------------------------------------
    # AE test evaluation
    # --------------------------------------------------------

    print("\nEvaluating Autoencoder on test data...")

    def ae_score(data):

        return bank.errors(
            data[feats].values,
            data.device_type.values,
        )

    s_te, perf_te = ae_score(te)

    thr = get_ae_threshold(
        meta,
        te.device_type.values,
    )

    ae_flag = s_te > thr

    is_att = (
        te.attack_label.astype(str).str.lower()
        != "benign"
    ).values

    ae_results = calculate_ae_metrics(
        te,
        ae_flag,
        s_te,
    )

    res["C03_autoencoder"] = {
        "per_type": meta,
        **ae_results,
    }

    print("\nC03 Autoencoder results:")
    print(ae_results)

    # ========================================================
    # [4/7] C04 - LIGHTGBM ATTACK CLASSIFIER
    # ========================================================

    print(
        "\n[4/7] Training C04 LightGBM attack classifier..."
    )

    # Fit the encoder on the training labels.
    lab = LabelEncoder().fit(
        tr.attack_label.astype(str)
    )

    classes = list(lab.classes_)

    if "benign" not in [
        x.lower() for x in classes
    ]:

        raise ValueError(
            "The training split does not contain a benign "
            "class. Check attack_label and l2_frame()."
        )

    # Normalize benign label lookup.
    benign_class = next(
        x for x in classes
        if x.lower() == "benign"
    )

    # LightGBM requires consecutive class IDs.
    y_train = lab.transform(
        tr.attack_label.astype(str)
    )

    clf = make_lgbm(
        out,
        "attack",
    ).fit(
        tr[feats],
        y_train,
    )

    # Test labels must be present in the training encoder.
    test_labels = te.attack_label.astype(str)

    unknown_labels = (
        set(test_labels.unique()) - set(classes)
    )

    if unknown_labels:

        raise ValueError(
            "Test contains attack labels absent from "
            f"training data: {sorted(unknown_labels)}"
        )

    y_test = lab.transform(test_labels)

    pred = clf.predict(
        te[feats]
    )

    classifier_metrics = clf_metrics(
        y_test,
        pred,
    )

    res["C04_attack_classifier"] = {
        "test": classifier_metrics,
        "classes": classes,
        "latency_ms": latency_ms(
            clf.predict,
            te[feats].values,
        ),
    }

    clf.booster_.save_model(
        str(md / "att_lgbm.txt")
    )

    print("\nC04 classifier results:")
    print(classifier_metrics)

    benign_id = classes.index(benign_class)

    clf_flag = pred != benign_id

    # ========================================================
    # FUSION - OR RULE
    # ========================================================

    print("\nApplying AE OR Classifier fusion...")

    fused = ae_flag | clf_flag

    fusion_results = {
        "tpr": (
            float(fused[is_att].mean())
            if is_att.any()
            else None
        ),
        "fpr": (
            float(fused[~is_att].mean())
            if (~is_att).any()
            else None
        ),
    }

    res["fusion_OR"] = fusion_results

    print("Fusion results:")
    print(fusion_results)

    # ========================================================
    # [5/7] UNSEEN-ATTACK EXPERIMENT
    # ========================================================

    print("\n[5/7] Running unseen-attack experiment...")

    unseen = {}

    attack_types = [
        c for c in classes
        if c.lower() != "benign"
    ]

    for attack_name in attack_types:

        print(
            f"\nTesting unseen attack: {attack_name}"
        )

        # Remove attack X from classifier training.
        keep = (
            tr.attack_label.astype(str) != attack_name
        )

        train_without_x = tr[keep].copy()

        remaining_labels = sorted(
            train_without_x.attack_label.astype(str).unique()
        )

        if len(remaining_labels) < 2:

            print(
                f"Skipping {attack_name}: "
                "not enough training classes remain."
            )

            continue

        if benign_class not in remaining_labels:

            print(
                f"Skipping {attack_name}: "
                "benign class is missing from training."
            )

            continue

        encoder2 = LabelEncoder().fit(
            train_without_x.attack_label.astype(str)
        )

        model2 = make_lgbm(
            out,
            "attack",
        ).fit(
            train_without_x[feats],
            encoder2.transform(
                train_without_x.attack_label.astype(str)
            ),
        )

        # Test only attack X and benign windows.
        test_sub = te[
            (
                te.attack_label.astype(str)
                == attack_name
            )
            |
            (
                te.attack_label.astype(str)
                == benign_class
            )
        ].copy()

        if len(test_sub) == 0:

            print(
                f"No test samples for {attack_name}."
            )

            continue

        y = (
            test_sub.attack_label.astype(str)
            == attack_name
        ).values

        # Classifier prediction.
        p2 = predict_non_benign(
            model2,
            test_sub[feats],
            encoder2,
        )

        # Autoencoder prediction.
        s2, _ = ae_score(test_sub)

        th2 = get_ae_threshold(
            meta,
            test_sub.device_type.values,
        )

        a2 = s2 > th2

        fusion2 = p2 | a2

        unseen[attack_name] = {
            "n_attack_test": int(y.sum()),
            "n_benign_test": int((~y).sum()),

            "lightgbm_tpr": (
                float(p2[y].mean())
                if y.any()
                else None
            ),

            "autoencoder_tpr": (
                float(a2[y].mean())
                if y.any()
                else None
            ),

            "fusion_tpr": (
                float(fusion2[y].mean())
                if y.any()
                else None
            ),

            "fusion_fpr": (
                float(fusion2[~y].mean())
                if (~y).any()
                else None
            ),
        }

    res["unseen_attack_experiment"] = unseen

    print("\nUnseen attack results:")

    for name, result in unseen.items():
        print(f"  {name}: {result}")

    # ========================================================
    # [6/7] C05 - EXPLANATIONS
    # ========================================================

    print("\n[6/7] Generating C05 explanations...")

    alerts = np.where(fused)[0][
        :args.max_explain
    ]

    explanations = {}

    if len(alerts):

        Xa = te.iloc[alerts][feats]

        # Identify alerts where classifier fired.
        cls_fired = np.where(
            clf_flag[alerts]
        )[0]

        sv = np.zeros(
            (len(alerts), len(feats)),
            dtype=float,
        )

        if len(cls_fired):

            sv[cls_fired] = shap_values_for(
                clf,
                Xa.iloc[cls_fired],
                pred[alerts][cls_fired],
            )

        for k, i in enumerate(alerts):

            row = te.iloc[i]

            if clf_flag[i]:

                # SHAP explanation for classifier alert.
                top = np.argsort(
                    -np.abs(sv[k])
                )[:5]

                contributions = [
                    {
                        "feature": feats[j],
                        "value": float(row[feats[j]]),
                        "shap": float(sv[k][j]),
                    }
                    for j in top
                ]

                method = "shap_treeexplainer"

                label = classes[int(pred[i])]

            else:

                # Per-feature reconstruction error for AE-only alert.
                top = np.argsort(
                    -perf_te[i]
                )[:5]

                contributions = [
                    {
                        "feature": feats[j],
                        "value": float(row[feats[j]]),
                        "recon_error": float(perf_te[i][j]),
                    }
                    for j in top
                ]

                method = (
                    "autoencoder_reconstruction_error"
                )

                label = "anomaly"

            explanations[str(row.window_id)] = {
                "label": label,
                "method": method,
                "ae_score": float(s_te[i]),
                "top_features": contributions,
            }

    # ========================================================
    # [7/7] SAVE RESULTS
    # ========================================================

    print("\n[7/7] Saving results...")

    save_json(
        explanations,
        out / "explanations_test.json",
    )

    save_json(
        {
            "classes": classes,
            "ae": meta,
        },
        md / "behaviour_meta.json",
    )

    save_json(
        res,
        out / "behaviour_results.json",
    )

    print("\n========================================")
    print(" STEP 4 COMPLETED")
    print("========================================")

    print(f"Dataset directory : {out}")
    print(f"Models directory  : {md}")

    print(
        f"Behaviour results : "
        f"{out / 'behaviour_results.json'}"
    )

    print(
        f"Explanations      : "
        f"{out / 'explanations_test.json'}"
    )

    print(
        f"Explained alerts  : {len(explanations)}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
