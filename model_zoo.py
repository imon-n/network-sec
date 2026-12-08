"""Tabular models used for baselines (C09), tuning (C10) and statistics: one factory, one search space each.
Tuned values from 09_tune.py (output/models/best_params.json) are applied automatically."""
import json
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from common import SEED, lgbm_params

MODELS = ["lgbm", "rf", "xgb", "catboost", "dt", "knn"]


def tuned(out_dir, key):
    f = Path(out_dir) / "models" / "best_params.json"
    return json.loads(f.read_text()).get(key, {}) if f.exists() else {}


def make_model(name, out_dir, task, seed=SEED, use_tuned=True):
    p = tuned(out_dir, f"{name}_{task}") if use_tuned else {}
    if name == "lgbm":
        import lightgbm as lgb
        q = lgbm_params(out_dir, task, seed) if use_tuned else dict(lgbm_params("/nonexistent", task, seed))
        return lgb.LGBMClassifier(**q)
    if name == "rf":
        return RandomForestClassifier(**{"n_estimators": 200, "n_jobs": 1, **p, "random_state": seed})
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**{"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1, **p, "n_jobs": 1, "random_state": seed, "verbosity": 0})
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**{"iterations": 200, "depth": 6, "learning_rate": 0.1, **p, "verbose": 0, "thread_count": 1, "random_seed": seed})
    if name == "dt":
        return DecisionTreeClassifier(**{**p, "random_state": seed})
    if name == "knn":
        return Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier(**{"n_neighbors": 5, **p}))])
    raise ValueError(name)


def suggest(name, t):
    """Optuna search space. Same trial budget for every model (fair tuning)."""
    if name == "lgbm":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 400), "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
                "num_leaves": t.suggest_int("num_leaves", 7, 63), "min_child_samples": t.suggest_int("min_child_samples", 3, 30),
                "subsample": t.suggest_float("subsample", 0.6, 1.0), "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "rf":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 400), "max_depth": t.suggest_int("max_depth", 4, 30),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 5), "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 0.5])}
    if name == "xgb":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 400), "max_depth": t.suggest_int("max_depth", 3, 9),
                "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True), "subsample": t.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0)}
    if name == "catboost":
        return {"iterations": t.suggest_int("iterations", 100, 400), "depth": t.suggest_int("depth", 4, 8),
                "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True), "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 10, log=True)}
    if name == "dt":
        return {"max_depth": t.suggest_int("max_depth", 3, 30), "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
                "criterion": t.suggest_categorical("criterion", ["gini", "entropy"])}
    if name == "knn":
        return {"n_neighbors": t.suggest_int("n_neighbors", 1, 15), "weights": t.suggest_categorical("weights", ["uniform", "distance"])}
    raise ValueError(name)
