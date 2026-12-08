"""Shared constants for the MQTT device-fingerprinting pipeline."""

# Every field exported by tshark (00_export_pcap.py). Order = CSV column order.
TSHARK_FIELDS = [
    "frame.time_epoch", "frame.len",
    "eth.src", "eth.dst",
    "ip.src", "ip.dst", "ip.proto", "ip.ttl",
    "ipv6.src", "ipv6.dst", "ipv6.hlim",
    "tcp.srcport", "tcp.dstport", "udp.srcport", "udp.dstport",
    "tcp.flags", "tcp.len", "tcp.time_delta", "tcp.window_size_value",
    # --- MQTT fields requested for the new dataset ---
    "mqtt.msgtype", "mqtt.hdrflags", "mqtt.len", "mqtt.msg", "mqtt.msgid",
    "mqtt.qos", "mqtt.dupflag", "mqtt.retain",
    "mqtt.conack.flags", "mqtt.conack.val",
    "mqtt.topic",
]

MQTT_TYPES = {
    1: "connect", 2: "connack", 3: "publish", 4: "puback", 5: "pubrec",
    6: "pubrel", 7: "pubcomp", 8: "subscribe", 9: "suback", 10: "unsubscribe",
    11: "unsuback", 12: "pingreq", 13: "pingresp", 14: "disconnect",
}

PORTS_OF_INTEREST = [80, 443, 53, 1883, 8883, 123]

# Columns that are never model features (labels / bookkeeping / leakage risk).
META_COLS = [
    "window_id", "capture_file", "device_mac", "device_name", "device_type",
    "window_start", "window_idx", "split", "is_holdout_device",
    "is_attack_capture", "attack_label", "label_source", "use_for_id",
]


# ======================================================================
# Shared helpers for steps 02+  (dataset loading, feature groups, models)
# ======================================================================
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def load_dataset(out_dir="output"):
    """Returns (df, sequences). Sequences are row-aligned with df."""
    out = Path(out_dir)
    df = pd.read_csv(out / "dataset_windows.csv")
    df["device_type"] = df["device_type"].fillna("").astype(str)
    seq = np.load(out / "sequences.npy") if (out / "sequences.npy").exists() else None
    return df, seq


def all_feature_cols(df):
    return [c for c in df.columns if c not in META_COLS]


def final_features(df, out_dir="output"):
    p = Path(out_dir) / "final_features.json"
    if p.exists():
        feats = json.loads(p.read_text())["features"]
        return [f for f in feats if f in df.columns]
    return all_feature_cols(df)


def group_of(col):
    """Feature group (used by ablation in 02_feature_selection)."""
    if col.startswith("port_"):
        return "ports"
    if col.startswith(("tcpflag_", "tcp_len", "tcp_td")):
        return "tcp_flags_len_delta"
    if col.startswith(("qos", "dup_", "retain_", "hdrflags", "conack", "msgid", "topic")):
        return "mqtt_flags_ids"
    if col.startswith(("mqtt_len", "msg_")):
        return "mqtt_len_payload"
    if col.startswith("mqtt_"):
        return "mqtt_type_counters"
    return "general_traffic"


def id_frame(df):
    """Benign windows of known (non-holdout) devices eligible for identification."""
    m = (df.is_attack_capture == 0) & (df.is_holdout_device == 0) & (df.use_for_id == 1)
    return df[m]


def l2_frame(df):
    """Windows used by the behaviour layer: known devices only (benign + attack)."""
    return df[df.is_holdout_device == 0]


def models_dir(out_dir="output"):
    p = Path(out_dir) / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- hyper-parameters
DEFAULT_LGBM = dict(n_estimators=200, learning_rate=0.08, num_leaves=15, min_child_samples=5,
                    subsample=0.9, subsample_freq=1, colsample_bytree=0.9, verbose=-1, n_jobs=1)


def lgbm_params(out_dir, task, seed=SEED):
    """task = 'identity' | 'attack'. Uses Optuna result (09_tune.py) when present."""
    p = dict(DEFAULT_LGBM)
    f = Path(out_dir) / "models" / "best_params.json"
    if f.exists():
        p.update(json.loads(f.read_text()).get(f"lgbm_{task}", {}))
    p.update(random_state=seed, verbose=-1, n_jobs=1)
    return p


def make_lgbm(out_dir, task, seed=SEED):
    import lightgbm as lgb
    return lgb.LGBMClassifier(**lgbm_params(out_dir, task, seed))


# ---------------------------------------------------------------- metrics
def clf_metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}


def latency_ms(fn, x, repeat=20):
    """Average latency per single window, ms."""
    fn(x[:1])
    t = time.perf_counter()
    for i in range(repeat):
        fn(x[i % len(x): i % len(x) + 1])
    return (time.perf_counter() - t) / repeat * 1000


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


# ---------------------------------------------------------------- tiny MLPs <-> numpy (edge inference without torch)
def mlp_to_npz(seq_model, path, **extra):
    import torch.nn as nn
    ws = {}
    k = 0
    for layer in seq_model:
        if isinstance(layer, nn.Linear):
            ws[f"W{k}"] = layer.weight.detach().cpu().numpy().astype("float32")
            ws[f"b{k}"] = layer.bias.detach().cpu().numpy().astype("float32")
            k += 1
    np.savez(path, n_layers=k, **ws, **{k2: np.asarray(v) for k2, v in extra.items()})


def mlp_forward(npz, x):
    """ReLU between linear layers, none after the last one. x: (n, d) float."""
    n = int(npz["n_layers"])
    h = np.asarray(x, dtype="float32")
    for i in range(n):
        h = h @ npz[f"W{i}"].T + npz[f"b{i}"]
        if i < n - 1:
            h = np.maximum(h, 0)
    return h


def standardize_fit(x):
    mu, sd = x.mean(0), x.std(0)
    return mu.astype("float32"), np.where(sd < 1e-6, 1.0, sd).astype("float32")
