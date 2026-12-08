"""
Gateway inference pipeline for recorded windows and raw-PCAP inference.

Layers:
  L1: LightGBM identity prediction + learned fingerprint/Mahalanobis registry
  L2: per-device-type autoencoder + attack LightGBM
  L3: structured alerts, unknown-device probation, optional MUD checks

This module performs inference only. It does not train models or modify the
dataset/model artifacts.

Public API used by hh.py:
    alerts, summary, predictions = analyze(
        windows, out_dir, runtime_dir,
        probation_windows=24, cooldown_s=60.0
    )

Required model files in <out_dir>/models:
    id_lgbm.txt, att_lgbm.txt, encoder.npz, registry.json,
    id_classes.json, behaviour_meta.json, ae_*.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ae_bank import AEBank, tkey
from common import load_dataset
from fingerprint import FingerprintModel, Registry


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _read_json(path: Path, default=None):
    if not path.exists():
        return {} if default is None else default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, default=_json_default)
    tmp.replace(path)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (Path,)):
        return str(value)
    if pd.isna(value):
        return None
    return str(value)


def _mac(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().lower()


def _as_2d_probabilities(pred, n_rows: int, n_classes: int):
    """Normalize LightGBM output to (rows, classes)."""
    p = np.asarray(pred)
    if p.ndim == 1:
        if n_classes == 2 and len(p) == n_rows:
            p = np.column_stack([1.0 - p, p])
        elif len(p) == n_rows:
            p = p.reshape(n_rows, 1)
        else:
            raise ValueError(f"Unexpected prediction shape: {p.shape}")
    if p.shape != (n_rows, n_classes):
        if p.size == n_rows * n_classes:
            p = p.reshape(n_rows, n_classes)
        else:
            raise ValueError(
                f"Model returned shape {p.shape}; expected "
                f"({n_rows}, {n_classes}). Check class metadata/model files."
            )
    return p


def _nearest_names(nearest, device_names):
    """Convert Registry.score() nearest output to readable registry names."""
    arr = np.asarray(nearest)
    names = list(device_names)
    out = []
    for item in arr.reshape(-1):
        if isinstance(item, (str, np.str_)):
            out.append(str(item))
            continue
        try:
            idx = int(item)
            out.append(names[idx] if 0 <= idx < len(names) else "")
        except (TypeError, ValueError):
            out.append("")
    return np.asarray(out, dtype=object)


def _safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _top_features(values, feature_names, limit=5):
    values = np.asarray(values).reshape(-1)
    if len(values) != len(feature_names):
        return []
    idx = np.argsort(np.abs(values))[::-1][:limit]
    return [
        {"feature": str(feature_names[i]), "contribution": float(values[i])}
        for i in idx
    ]


def _lightgbm_contributions(model, X, class_indices, n_features):
    """
    Return class-specific feature contributions for multiclass LightGBM.
    LightGBM may return (n, classes * (features + bias)) for multiclass.
    """
    try:
        raw = np.asarray(model.predict(X, pred_contrib=True))
        n = len(X)
        if raw.ndim == 3:
            shaped = raw
        elif raw.ndim == 2 and raw.shape[1] % (n_features + 1) == 0:
            shaped = raw.reshape(n, -1, n_features + 1)
        elif raw.ndim == 2 and raw.shape[1] == n_features + 1:
            shaped = raw[:, None, :]
        else:
            return None

        result = np.zeros((n, n_features), dtype=np.float64)
        for i, cls_idx in enumerate(class_indices):
            k = int(cls_idx)
            if 0 <= k < shaped.shape[1]:
                result[i] = shaped[i, k, :n_features]
        return result
    except Exception:
        # SHAP-style explanations are supplementary; inference must continue.
        return None


# ---------------------------------------------------------------------------
# Optional MUD support
# ---------------------------------------------------------------------------

def _load_mud_context(out_dir: Path):
    """
    Load the optional MUD index and public key. MUD is skipped cleanly if the
    project has no MUD assets or the mud helper module is unavailable.
    """
    mud_dir = out_dir / "mud"
    index_path = mud_dir / "index.json"
    pub_path = mud_dir / "vendor_pub.pem"
    if not index_path.exists() or not pub_path.exists():
        return None

    try:
        import mud as mudlib
    except Exception:
        return None

    try:
        index = _read_json(index_path, {})
        public_key = pub_path.read_bytes()
        return {
            "module": mudlib,
            "index": index,
            "public_key": public_key,
            "directory": mud_dir,
        }
    except Exception:
        return None


def _mud_entry(index, mac):
    """Accept common index layouts without assuming one specific vendor schema."""
    if not isinstance(index, dict):
        return None
    for key in ("devices", "mud", "entries"):
        value = index.get(key)
        if isinstance(value, dict) and mac in value:
            return value[mac]
    return index.get(mac)


def _mud_file(mud_dir: Path, entry, key):
    if not isinstance(entry, dict):
        return None
    value = entry.get(key)
    if not value:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = mud_dir / path
    return path if path.exists() else None


def _perform_mud_check(context, mac, window_rows):
    """
    Run the project's MUD helper using the API used by the original gateway:
      verify(raw_document, signature, public_key)
      check_traffic(mac, window_dataframe)
      decide(signature_ok, violation_rate)

    Missing/incompatible MUD data is reported as unavailable, not as a pass.
    """
    if context is None:
        return {"mac": mac, "status": "unavailable",
                "reason": "MUD index/public key/helper not available"}

    mudlib = context["module"]
    entry = _mud_entry(context["index"], mac)
    if not isinstance(entry, dict):
        return {"mac": mac, "status": "unavailable",
                "reason": "No MUD entry for this device"}

    # Support the common index key names used by local MUD registries.
    doc_path = (
        _mud_file(context["directory"], entry, "file")
        or _mud_file(context["directory"], entry, "mud_file")
        or _mud_file(context["directory"], entry, "document")
        or _mud_file(context["directory"], entry, "path")
    )
    sig_path = (
        _mud_file(context["directory"], entry, "signature")
        or _mud_file(context["directory"], entry, "sig")
        or _mud_file(context["directory"], entry, "signature_file")
    )
    if doc_path is None or sig_path is None:
        return {"mac": mac, "status": "unavailable",
                "reason": "MUD document/signature path missing from index"}

    try:
        raw = doc_path.read_bytes()
        signature = sig_path.read_bytes()
        signature_ok = bool(
            mudlib.verify(raw, signature, context["public_key"])
        )
        violation_rate = mudlib.check_traffic(mac, window_rows)
        decision = mudlib.decide(signature_ok, violation_rate)
        return {
            "mac": mac,
            "status": "checked",
            "signature_valid": signature_ok,
            "violation_rate": _safe_float(violation_rate),
            "decision": str(decision),
            "document": str(doc_path),
        }
    except Exception as exc:
        return {"mac": mac, "status": "error",
                "reason": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Main inference API
# ---------------------------------------------------------------------------

def analyze(
    w: pd.DataFrame,
    out_dir,
    runtime_dir,
    probation_windows: int = 24,
    cooldown_s: float = 60.0,
):
    """
    Infer the supplied per-device time windows.

    Returns:
        alerts: list[dict]
        summary: dict
        predictions: pandas.DataFrame

    The returned predictions preserve the input row order and contain all
    columns required by hh.py.
    """
    started = time.perf_counter()
    out_dir = Path(out_dir)
    runtime_dir = Path(runtime_dir)
    md = out_dir / "models"

    if not isinstance(w, pd.DataFrame):
        raise TypeError("w must be a pandas DataFrame")
    if w.empty:
        empty = w.copy()
        for col in (
            "device_mac", "status", "l2_alert", "attack_label",
            "lightgbm_identity", "registry_name_for_mac",
            "attack_clf_flag", "nearest_fingerprint", "window_start",
        ):
            if col not in empty.columns:
                empty[col] = pd.Series(dtype="object")
        summary = {
            "windows": 0, "devices": 0, "alerts": 0,
            "runtime_ms": 0.0, "message": "No windows supplied",
        }
        return [], summary, empty

    required = [
        "id_lgbm.txt", "att_lgbm.txt", "encoder.npz", "registry.json",
        "id_classes.json", "behaviour_meta.json",
    ]
    missing = [name for name in required if not (md / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifact(s) in {md}: {', '.join(missing)}"
        )

    # Metadata: AE model files are keyed by the nested "ae" object.
    behaviour_meta = _read_json(md / "behaviour_meta.json", {})
    id_classes = _read_json(md / "id_classes.json", [])
    att_classes = behaviour_meta.get("classes", [])
    ae_meta = behaviour_meta.get("ae", {})

    if not id_classes or not att_classes:
        raise ValueError("Identity/attack class metadata is empty or malformed")
    if "benign" not in att_classes:
        raise ValueError(
            f"'benign' class not found in behaviour_meta.json: {att_classes}"
        )

    # Load all trained artifacts in inference-only mode.
    reg = Registry(md / "registry.json")
    feats = list(reg.meta["features"])
    missing_features = [f for f in feats if f not in w.columns]
    if missing_features:
        raise ValueError(
            "Input windows are missing model features: "
            + ", ".join(missing_features[:20])
        )

    fp = FingerprintModel(md / "encoder.npz")
    id_model = lgb.Booster(model_file=str(md / "id_lgbm.txt"))
    att_model = lgb.Booster(model_file=str(md / "att_lgbm.txt"))
    bank = AEBank(md, ae_meta)

    # Copy input; do not modify the caller's DataFrame.
    predictions = w.copy().reset_index(drop=True)
    n = len(predictions)
    X = predictions[feats].to_numpy(dtype=np.float32, copy=True)

    # ------------------------------ L1 -------------------------------------
    Z = fp.embed(X)
    maha, nearest = reg.score(Z)
    maha = np.asarray(maha).reshape(-1)
    nearest_names = _nearest_names(nearest, reg.devices.keys())

    tau = reg.tau.get("mahalanobis", np.inf)
    far = maha > float(tau)

    macs = (
        predictions["device_mac"].map(_mac).to_numpy()
        if "device_mac" in predictions.columns
        else np.full(n, "", dtype=object)
    )
    mac_to_name = {
        _mac(device.get("mac")): name
        for name, device in reg.devices.items()
        if _mac(device.get("mac"))
    }
    registry_names = np.asarray(
        [mac_to_name.get(mac, "") for mac in macs], dtype=object
    )
    is_claimed = registry_names != ""

    # A registered MAC whose embedding is far from its prototype is a
    # possible identity mismatch. An unregistered MAC outside the registry
    # boundary is treated as an unknown device.
    unknown = far & ~is_claimed
    identity_mismatch = far & is_claimed

    id_prob = _as_2d_probabilities(
        id_model.predict(X), n, len(id_classes)
    )
    id_idx = id_prob.argmax(axis=1)
    predicted_identity = np.asarray(id_classes, dtype=object)[id_idx]

    # Use registry MAC mapping for known devices; use classifier output for
    # unregistered devices. Unknown devices are excluded from L2 alerting.
    effective_device = np.where(is_claimed, registry_names, predicted_identity)
    device_types = []
    for name, is_unknown in zip(effective_device, unknown):
        if is_unknown or name not in reg.devices:
            device_types.append("")
        else:
            device_types.append(reg.devices[name].get("type", ""))
    device_types = np.asarray(device_types, dtype=object)

    # ------------------------------ L2 -------------------------------------
    ae_score, ae_feature_error = bank.errors(X, device_types)
    ae_thresholds = np.asarray([
        ae_meta.get(
            tkey(device_type),
            ae_meta.get("all", {"threshold": np.inf})
        ).get("threshold", np.inf)
        for device_type in device_types
    ], dtype=float)
    ae_flag = ae_score > ae_thresholds

    att_prob = _as_2d_probabilities(
        att_model.predict(X), n, len(att_classes)
    )
    att_idx = att_prob.argmax(axis=1)
    attack_labels = np.asarray(att_classes, dtype=object)[att_idx]
    benign_idx = att_classes.index("benign")
    attack_clf_flag = att_idx != benign_idx

    # Unknown devices are not evaluated by L2. This avoids reporting an
    # untrusted device's behaviour as a known-device attack classification.
    l2_alert = (ae_flag | attack_clf_flag) & ~unknown

    # Explanations: classifier contributions for classifier-positive rows.
    shap_values = np.full((n, len(feats)), np.nan, dtype=float)
    explain_idx = np.flatnonzero((~unknown) & attack_clf_flag)
    if len(explain_idx):
        contributions = _lightgbm_contributions(
            att_model, X[explain_idx], att_idx[explain_idx], len(feats)
        )
        if contributions is not None:
            shap_values[explain_idx] = contributions

    # ------------------------- Predictions table --------------------------
    predictions["device_mac"] = macs
    predictions["status"] = np.where(
        unknown, "unknown_device",
        np.where(identity_mismatch, "identity_mismatch", "known")
    )
    predictions["l2_alert"] = l2_alert.astype(bool)
    predictions["attack_label"] = attack_labels
    predictions["lightgbm_identity"] = predicted_identity
    predictions["registry_name_for_mac"] = registry_names
    predictions["attack_clf_flag"] = attack_clf_flag.astype(bool)
    predictions["nearest_fingerprint"] = nearest_names
    predictions["window_start"] = (
        predictions["window_start"]
        if "window_start" in predictions.columns
        else np.arange(n)
    )
    predictions["mahalanobis_score"] = maha
    predictions["mahalanobis_threshold"] = float(tau)
    predictions["ae_score"] = ae_score
    predictions["ae_threshold"] = ae_thresholds
    predictions["ae_flag"] = ae_flag.astype(bool)
    predictions["identity_mismatch"] = identity_mismatch.astype(bool)
    predictions["unknown_device"] = unknown.astype(bool)
    predictions["attack_probability"] = att_prob.max(axis=1)
    predictions["identity_probability"] = id_prob.max(axis=1)

    # --------------------- Alerts / probation / MUD ------------------------
    runtime_dir.mkdir(parents=True, exist_ok=True)
    probation_dir = runtime_dir / "probation"
    probation_dir.mkdir(parents=True, exist_ok=True)

    mud_context = _load_mud_context(out_dir)
    mud_checks = []
    alerts = []
    last_alert = {}
    probation = defaultdict(list)
    probation_done = set()
    now = time.time()

    def emit_alert(mac, kind, label, row_index, details):
        key = (mac, kind, label)
        ts = now
        if "window_start" in predictions.columns:
            try:
                ts = float(predictions.iloc[row_index]["window_start"])
            except (TypeError, ValueError):
                pass
        previous = last_alert.get(key)
        if previous is not None and (ts - previous) < cooldown_s:
            return
        last_alert[key] = ts

        row = predictions.iloc[row_index]
        record = {
            "timestamp": ts,
            "device_mac": mac,
            "device": str(effective_device[row_index]),
            "kind": kind,
            "label": label,
            "window_index": int(row_index),
            "status": str(row["status"]),
            "details": details,
        }
        alerts.append(record)

    for i in range(n):
        mac = str(macs[i])
        if not mac:
            mac = f"row-{i}"

        # Unknown-device probation stores only embeddings in runtime.
        if unknown[i]:
            probation[mac].append(Z[i].astype(np.float32))
            if (
                len(probation[mac]) >= max(1, int(probation_windows))
                and mac not in probation_done
            ):
                safe_mac = mac.replace(":", "").replace("-", "")
                buffer_path = probation_dir / f"{safe_mac}.npy"
                np.save(buffer_path, np.stack(probation[mac]))
                mud_result = _perform_mud_check(
                    mud_context, mac, predictions.iloc[
                        [j for j in range(n) if macs[j] == mac]
                    ]
                )
                mud_checks.append(mud_result)
                probation_done.add(mac)
                emit_alert(
                    mac, "unknown_device",
                    "probation_completed",
                    i,
                    {
                        "probation_windows": len(probation[mac]),
                        "embedding_file": str(buffer_path),
                        "mud": mud_result,
                    },
                )
            elif len(probation[mac]) == 1:
                emit_alert(
                    mac, "unknown_device", "new_device_observed", i,
                    {
                        "mahalanobis_score": _safe_float(maha[i]),
                        "threshold": float(tau),
                    },
                )
            continue

        if identity_mismatch[i]:
            emit_alert(
                mac, "identity_mismatch", "fingerprint_mismatch", i,
                {
                    "registry_name": str(registry_names[i]),
                    "classifier_identity": str(predicted_identity[i]),
                    "nearest_fingerprint": str(nearest_names[i]),
                    "mahalanobis_score": _safe_float(maha[i]),
                    "threshold": float(tau),
                },
            )

        if l2_alert[i]:
            reasons = []
            if ae_flag[i]:
                reasons.append("autoencoder_anomaly")
            if attack_clf_flag[i]:
                reasons.append("attack_classifier")
            top_shap = (
                _top_features(shap_values[i], feats)
                if np.isfinite(shap_values[i]).any()
                else []
            )
            top_reconstruction = _top_features(
                ae_feature_error[i], feats
            )
            emit_alert(
                mac, "behaviour", str(attack_labels[i]), i,
                {
                    "reasons": reasons,
                    "ae_score": _safe_float(ae_score[i]),
                    "ae_threshold": _safe_float(ae_thresholds[i]),
                    "attack_probability": _safe_float(
                        att_prob[i, att_idx[i]]
                    ),
                    "top_shap_features": top_shap,
                    "top_reconstruction_error_features": top_reconstruction,
                },
            )

    # Persist runtime outputs only; trained artifacts and dataset are untouched.
    _write_json(runtime_dir / "alerts.json", alerts)
    _write_json(runtime_dir / "mud_checks.json", mud_checks)

    n_unknown = int(unknown.sum())
    n_mismatch = int(identity_mismatch.sum())
    n_l2 = int(l2_alert.sum())
    n_attack_clf = int(attack_clf_flag.sum())
    n_ae = int(ae_flag.sum())
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    summary = {
        "windows": int(n),
        "devices": int(pd.Series(macs).replace("", np.nan).nunique()),
        "known_windows": int((~unknown).sum()),
        "unknown_windows": n_unknown,
        "identity_mismatch_windows": n_mismatch,
        "ae_flagged_windows": n_ae,
        "attack_classifier_flagged_windows": n_attack_clf,
        "l2_alert_windows": n_l2,
        "alerts": int(len(alerts)),
        "probation_devices": int(len(probation)),
        "probation_windows_required": int(probation_windows),
        "mahalanobis_threshold": float(tau),
        "runtime_ms": round(elapsed_ms, 3),
        "runtime_ms_per_window": round(elapsed_ms / max(1, n), 3),
        "mud_checks": int(len(mud_checks)),
        "note": (
            "Inference only. Metrics such as TPR/FPR are not calculated "
            "because raw PCAP windows do not contain verified ground-truth labels."
        ),
    }
    _write_json(runtime_dir / "gateway_summary.json", summary)
    return alerts, summary, predictions


# ---------------------------------------------------------------------------
# Dataset replay CLI (optional; hh.py calls analyze() directly)
# --------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Replay the trained IoT gateway on a labelled window dataset"
    )
    parser.add_argument(
        "--out-dir", default=r"E:\iot-fp\ThesisData\dataset_output"
    )
    parser.add_argument("--runtime", default=r"E:\iot-fp\runtime")
    parser.add_argument("--split", default="test")
    parser.add_argument("--probation-windows", type=int, default=24)
    parser.add_argument("--cooldown", type=float, default=60.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    runtime_dir = Path(args.runtime)
    if args.reset and runtime_dir.exists():
        shutil.rmtree(runtime_dir)

    loaded = load_dataset(out_dir)

    # load_dataset() may return a tuple containing a DataFrame.
    if isinstance(loaded, tuple):
        windows = next(
            (item for item in loaded if isinstance(item, pd.DataFrame)),
            None
        )
    else:
        windows = loaded

    if windows is None or not isinstance(windows, pd.DataFrame):
        raise TypeError(
            f"load_dataset() did not return a DataFrame. "
            f"Returned type: {type(loaded).__name__}"
        )

    if "split" in windows.columns and args.split:
        windows = windows[windows["split"].astype(str) == args.split].copy()
        
    if args.limit > 0:
        windows = windows.head(args.limit).copy()

    alerts, summary, predictions = analyze(
        windows,
        out_dir,
        runtime_dir,
        probation_windows=args.probation_windows,
        cooldown_s=args.cooldown,
    )

    predictions.to_csv(runtime_dir / "predictions.csv", index=False)
    print("\n========== GATEWAY REPLAY SUMMARY ==========")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nAlerts       : {len(alerts)}")
    print(f"Predictions  : {runtime_dir / 'predictions.csv'}")
    print(f"Alert file   : {runtime_dir / 'alerts.json'}")


if __name__ == "__main__":
    main()
