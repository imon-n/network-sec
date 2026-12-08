
"""
Step 9 (C10) - Optuna Hyperparameter Tuning

Same trial budget for every model.
Uses training and validation splits only.
Never uses test data for tuning.

Outputs:
    dataset_output/models/best_params.json
    dataset_output/search_spaces.json
    dataset_output/tuning_log.csv
"""

import argparse
import inspect
import json
import traceback
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

from common import (
    SEED,
    final_features,
    id_frame,
    l2_frame,
    load_dataset,
    models_dir,
    save_json,
)

from model_zoo import MODELS, make_model, suggest
import model_zoo


# --------------------------------------------------
# PROJECT DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"


# --------------------------------------------------
# OPTUNA CONFIGURATION
# --------------------------------------------------

optuna.logging.set_verbosity(
    optuna.logging.WARNING
)


# --------------------------------------------------
# HELPER: MODEL EVALUATION
# --------------------------------------------------

def evaluate_model(
    name,
    task,
    params,
    tr,
    va,
    feats,
    ytr,
    yva,
    out_dir,
):
    """
    Train a model on training data
    and evaluate it on validation data.
    """

    model = make_model(
        name,
        out_dir,
        task,
        use_tuned=False
    )

    # KNN uses a pipeline parameter prefix
    if name == "knn":

        params = {
            f"knn__{key}": value
            for key, value in params.items()
        }

    if params:
        model.set_params(**params)

    model.fit(
        tr[feats],
        ytr
    )

    predictions = model.predict(
        va[feats]
    )

    score = f1_score(
        yva,
        predictions,
        average="macro",
        zero_division=0
    )

    return float(score)


# --------------------------------------------------
# HELPER: SEARCH SPACE DESCRIPTION
# --------------------------------------------------

def get_search_spaces(model_names):

    source = inspect.getsource(
        model_zoo.suggest
    )

    spaces = {}

    for name in model_names:

        marker = f'if name == "{name}":'

        if marker not in source:
            spaces[name] = (
                "Search space not found in model_zoo.suggest."
            )
            continue

        start = source.find(marker) + len(marker)

        next_pos = source.find(
            "    if name ==",
            start
        )

        if next_pos == -1:
            next_pos = source.find(
                "\ndef ",
                start
            )

        if next_pos == -1:
            next_pos = len(source)

        spaces[name] = source[start:next_pos].strip()

    return spaces


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    ap = argparse.ArgumentParser(
        description="Optuna hyperparameter tuning."
    )

    ap.add_argument(
        "--out-dir",
        default=str(OUT_DIR),
        help="Dataset output directory."
    )

    ap.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Number of Optuna trials per model."
    )

    ap.add_argument(
        "--models",
        nargs="*",
        default=MODELS,
        help="Models to tune."
    )

    a = ap.parse_args()

    # Convert directory to Path
    out = Path(a.out_dir)

    md = models_dir(out)
    md.mkdir(parents=True, exist_ok=True)

    # Validate arguments
    if a.trials < 1:
        ap.error("--trials must be at least 1.")

    if not a.models:
        ap.error("No models specified.")

    unknown = set(a.models) - set(MODELS)

    if unknown:
        ap.error(
            f"Unknown models: {sorted(unknown)}. "
            f"Available models: {MODELS}"
        )

    # --------------------------------------------------
    # CHECK DATASET
    # --------------------------------------------------

    dataset_file = out / "dataset_windows.csv"

    if not dataset_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_file}"
        )

    print("=" * 60)
    print(" STEP 9 - OPTUNA HYPERPARAMETER TUNING")
    print("=" * 60)

    print(f"Dataset directory : {out}")
    print(f"Models directory  : {md}")
    print(f"Trials per model  : {a.trials}")
    print(f"Models            : {a.models}")

    # --------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------

    print("\n[1/5] Loading dataset...")

    df, _ = load_dataset(out)

    feats = final_features(
        df,
        out
    )

    print(f"Total windows : {len(df)}")
    print(f"Features      : {len(feats)}")

    # --------------------------------------------------
    # TASK CONFIGURATION
    # --------------------------------------------------

    tasks = {
        "identity": (
            id_frame(df),
            "device_name"
        ),

        "attack": (
            l2_frame(df),
            "attack_label"
        ),
    }

    best = {}
    log = []

    # Remove previous tuning results
    old = md / "best_params.json"

    if old.exists():
        old.unlink()

    # --------------------------------------------------
    # TASK LOOP
    # --------------------------------------------------

    for task, (fr, label) in tasks.items():

        print("\n" + "=" * 60)
        print(f"TASK: {task.upper()}")
        print("=" * 60)

        # Train / Validation split only
        tr = fr[fr["split"] == "train"].copy()
        va = fr[fr["split"] == "val"].copy()

        if tr.empty or va.empty:

            print(
                f"Skipping {task}: "
                "train or validation split is empty."
            )

            continue

        # Remove missing labels
        tr = tr.dropna(subset=[label]).copy()
        va = va.dropna(subset=[label]).copy()

        if tr.empty or va.empty:

            print(
                f"Skipping {task}: "
                "no valid labels available."
            )

            continue

        # Fit encoder using training labels only
        lab = LabelEncoder()

        lab.fit(tr[label])

        # Validation labels must be known to encoder
        known = va[label].isin(lab.classes_)

        if not known.all():

            unknown_count = int((~known).sum())

            print(
                f"WARNING: {unknown_count} validation rows "
                "contain labels absent from training. "
                "They will be excluded from evaluation."
            )

            va = va.loc[known].copy()

        if va.empty:
            print(f"Skipping {task}: no known validation labels.")
            continue

        ytr = lab.transform(tr[label])
        yva = lab.transform(va[label])

        print(f"Train samples      : {len(tr)}")
        print(f"Validation samples : {len(va)}")
        print(f"Classes            : {len(lab.classes_)}")

        # --------------------------------------------------
        # MODEL LOOP
        # --------------------------------------------------

        for name in a.models:

            print("\n" + "-" * 50)
            print(f"Model: {name}")
            print("-" * 50)

            base = None
            tuned = None
            status = "success"
            error_message = ""

            try:

                # ------------------------------------------
                # DEFAULT MODEL
                # ------------------------------------------

                print("Evaluating default parameters...")

                base = evaluate_model(
                    name,
                    task,
                    {},
                    tr,
                    va,
                    feats,
                    ytr,
                    yva,
                    out
                )

                print(
                    f"Default validation macro-F1: {base:.4f}"
                )

                # ------------------------------------------
                # OPTUNA STUDY
                # ------------------------------------------

                study = optuna.create_study(
                    direction="maximize",
                    sampler=optuna.samplers.TPESampler(
                        seed=SEED
                    )
                )

                def objective(trial):

                    params = suggest(
                        name,
                        trial
                    )

                    return evaluate_model(
                        name,
                        task,
                        params,
                        tr,
                        va,
                        feats,
                        ytr,
                        yva,
                        out
                    )

                study.optimize(
                    objective,
                    n_trials=a.trials,
                    show_progress_bar=False
                )

                tuned = float(
                    study.best_value
                )

                # ------------------------------------------
                # SELECT BEST PARAMETERS
                # ------------------------------------------

                if tuned >= base:

                    best[f"{name}_{task}"] = (
                        study.best_params
                    )

                    selected = tuned
                    selected_params = study.best_params

                else:

                    selected = base
                    selected_params = {}

                print(
                    f"Tuned validation macro-F1: {tuned:.4f}"
                )

                print(
                    f"Selected validation macro-F1: {selected:.4f}"
                )

                print(
                    f"Selected parameters: {selected_params}"
                )

                log.append({
                    "task": task,
                    "model": name,
                    "val_f1_default": base,
                    "val_f1_tuned": tuned,
                    "val_f1_selected": selected,
                    "trials": a.trials,
                    "completed_trials": len(study.trials),
                    "best_params": json.dumps(
                        selected_params
                    ),
                    "status": status,
                    "error": error_message,
                })

            except Exception as e:

                status = "failed"
                error_message = str(e)

                print(
                    f"ERROR while tuning {name} ({task}):"
                )

                print(error_message)

                log.append({
                    "task": task,
                    "model": name,
                    "val_f1_default": base,
                    "val_f1_tuned": tuned,
                    "val_f1_selected": base,
                    "trials": a.trials,
                    "completed_trials": 0,
                    "best_params": "{}",
                    "status": status,
                    "error": error_message,
                })

                traceback.print_exc()

                print(
                    "Continuing with the next model..."
                )

    # --------------------------------------------------
    # SAVE BEST PARAMETERS
    # --------------------------------------------------

    print("\n[2/5] Saving best parameters...")

    best_file = md / "best_params.json"

    save_json(
        best,
        best_file
    )

    # --------------------------------------------------
    # SAVE SEARCH SPACES
    # --------------------------------------------------

    print("[3/5] Saving search spaces...")

    spaces = get_search_spaces(
        a.models
    )

    search_file = out / "search_spaces.json"

    save_json(
        {
            "trials_per_model": a.trials,
            "objective": "macro-F1 on validation split",
            "sampler": "TPE",
            "random_seed": SEED,
            "training_split": "train",
            "validation_split": "val",
            "test_split_used_for_tuning": False,
            "spaces": spaces,
        },
        search_file
    )

    # --------------------------------------------------
    # SAVE TUNING LOG
    # --------------------------------------------------

    print("[4/5] Saving tuning log...")

    log_file = out / "tuning_log.csv"

    pd.DataFrame(log).to_csv(
        log_file,
        index=False
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("[5/5] Tuning completed.")

    print("\n" + "=" * 60)
    print(" STEP 9 - SUMMARY")
    print("=" * 60)

    print(f"Models requested : {len(a.models)}")
    print(f"Tasks            : {len(tasks)}")
    print(f"Best params      : {len(best)}")

    print(f"\nSaved files:")

    print(f"  {best_file}")
    print(f"  {search_file}")
    print(f"  {log_file}")

    print("\nTuning log:")

    if log:

        for row in log:

            print(
                f"{row['task']:8s} "
                f"{row['model']:12s} "
                f"default={row['val_f1_default']} "
                f"tuned={row['val_f1_tuned']} "
                f"status={row['status']}"
            )

    print("\nSTEP 9 FINISHED.")


if __name__ == "__main__":
    main()
