"""Step 2 (C00): own feature selection = Mutual Information + SHAP ranking + group ablation.

Tasks used for ranking: device identity (L1) and attack-vs-benign (L2). Only train/val windows are
used, the test split is never touched. Outputs (output/):
  feature_ranking.csv, ablation.csv, final_features.json
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from common import (SEED, all_feature_cols, group_of, id_frame, l2_frame, load_dataset, make_lgbm, save_json)


def task_frames(df):
    return {"identity": (id_frame(df), "device_name"), "attack": (l2_frame(df), "attack_label")}


def shap_importance(model, X):
    import shap
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = np.stack(sv, -1) if isinstance(sv, list) else sv          # (n, f, classes) or (n, f)
    return np.abs(sv).reshape(len(X), X.shape[1], -1).mean(axis=(0, 2))


def rank01(v):
    """0 = least important, 1 = most important."""
    return pd.Series(v).rank(method="average").values / len(v)


def val_f1(out, task, tr, va, cols, label):
    enc = LabelEncoder().fit(pd.concat([tr, va])[label])
    m = make_lgbm(out, task).fit(tr[cols], enc.transform(tr[label]))
    return f1_score(enc.transform(va[label]), m.predict(va[cols]), average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--tol", type=float, default=0.005, help="keep the smallest k within tol of best val F1")
    a = ap.parse_args()
    df, _ = load_dataset(a.out_dir)
    cols = all_feature_cols(df)
    # drop constant columns (e.g. mqtt fields absent in the capture)
    cols = [c for c in cols if df[c].nunique() > 1]
    scores = {}
    for task, (fr, label) in task_frames(df).items():
        tr = fr[fr.split == "train"]
        enc = LabelEncoder().fit(tr[label])
        y = enc.transform(tr[label])
        scores[f"mi_{task}"] = rank01(mutual_info_classif(tr[cols], y, random_state=SEED))
        model = make_lgbm(a.out_dir, task).fit(tr[cols], y)
        sample = tr[cols].sample(min(1000, len(tr)), random_state=SEED)
        scores[f"shap_{task}"] = rank01(shap_importance(model, sample))
        print(f"{task}: ranked with {len(tr)} train windows, {len(enc.classes_)} classes")
    rk = pd.DataFrame(scores, index=cols)
    rk["combined"] = rk.mean(axis=1)
    rk["group"] = [group_of(c) for c in rk.index]
    rk = rk.sort_values("combined", ascending=False)
    rk.to_csv(f"{a.out_dir}/feature_ranking.csv", index_label="feature")

    # ---- choose k: smallest top-k whose mean val F1 (both tasks) is within tol of the best k
    order = list(rk.index)
    grid = sorted({k for k in [5, 10, 15, 20, 30, 40, 50, 60, len(order)] if k <= len(order)})
    curve = {}
    for k in grid:
        f = []
        for task, (fr, label) in task_frames(df).items():
            f.append(val_f1(a.out_dir, task, fr[fr.split == "train"], fr[fr.split == "val"], order[:k], label))
        curve[k] = float(np.mean(f))
        print(f"top-{k:<3d} mean val macro-F1 = {curve[k]:.4f}")
    best = max(curve.values())
    k_final = min(k for k, v in curve.items() if v >= best - a.tol)
    final = order[:k_final]

    # ---- ablation: remove one feature group from the final set
    rows = []
    for task, (fr, label) in task_frames(df).items():
        tr, va = fr[fr.split == "train"], fr[fr.split == "val"]
        base = val_f1(a.out_dir, task, tr, va, final, label)
        rows.append({"task": task, "removed_group": "(none)", "n_features": len(final), "val_macro_f1": base, "drop": 0.0})
        for g in sorted({group_of(c) for c in final}):
            keep = [c for c in final if group_of(c) != g]
            if not keep:
                continue
            f1 = val_f1(a.out_dir, task, tr, va, keep, label)
            rows.append({"task": task, "removed_group": g, "n_features": len(keep), "val_macro_f1": f1, "drop": base - f1})
    ab = pd.DataFrame(rows)
    ab.to_csv(f"{a.out_dir}/ablation.csv", index=False)
    save_json({"features": final, "k": k_final, "curve": curve}, f"{a.out_dir}/final_features.json")
    print(f"\nfinal feature set: {k_final} of {len(cols)} features -> final_features.json")
    print(ab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
