"""
test_pcap.py
Inference-only PCAP testing for the MQTT IoT fingerprinting project.

- Discovers unique Ethernet MAC addresses from eth.src and eth.dst.
- Creates generated device labels from MAC addresses (not verified hardware names).
- Builds 5-second windows using source MAC addresses.
- Uses existing LightGBM and fingerprint model artifacts.
- Does NOT train/retrain or modify models/training data.

IMPORTANT:
The basic feature extractor below is intentionally retained from the supplied
script. It is NOT guaranteed to reproduce the original 88 training features.
The script stops if feature_list.txt does not match the generated columns.
For valid inference, reuse the exact window_features() from 01_make_dataset.py.
"""

import sys
import json
import re
import subprocess
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

ROOT = Path(r"E:\iot-fp")

PCAP = ROOT / "ThesisData" / "attacksplug.pcap"

DATASET_DIR = ROOT / "ThesisData" / "dataset_output"
MODEL_DIR = DATASET_DIR / "models"

OUTPUT_DIR = ROOT / "ThesisData" / "pcap_test_results"

PACKET_CSV = OUTPUT_DIR / "packets.csv"
WINDOW_CSV = OUTPUT_DIR / "windows.csv"
DEVICE_CSV = OUTPUT_DIR / "device_inventory.csv"

IDENTITY_CSV = OUTPUT_DIR / "identity_predictions.csv"
ATTACK_CSV = OUTPUT_DIR / "attack_predictions.csv"
FINAL_CSV = OUTPUT_DIR / "final_predictions.csv"

SUMMARY_JSON = OUTPUT_DIR / "summary.json"

PYTHON = sys.executable
WINDOW_SECONDS = 5


# ---------------------------------------------------------
# REQUIRED FILES
# ---------------------------------------------------------

REQUIRED_FILES = [
    PCAP,
    MODEL_DIR / "id_lgbm.txt",
    MODEL_DIR / "encoder.npz",
    MODEL_DIR / "registry.json",
    MODEL_DIR / "id_classes.json",
    MODEL_DIR / "att_lgbm.txt",
    MODEL_DIR / "ae_all.npz",
    MODEL_DIR / "behaviour_meta.json",
    DATASET_DIR / "feature_list.txt",
]


def check_files():
    missing = [str(p) for p in REQUIRED_FILES if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Required files missing:\n" + "\n".join(missing)
        )


# ---------------------------------------------------------
# TSHARK
# ---------------------------------------------------------

def find_tshark():
    candidates = [
        Path(r"C:\Program Files\Wireshark\tshark.exe"),
        Path(r"C:\Program Files (x86)\Wireshark\tshark.exe"),
    ]

    for path in candidates:
        if path.exists():
            return str(path)

    result = subprocess.run(
        ["where.exe", "tshark"],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip().splitlines()[0]

    raise RuntimeError(
        "tshark.exe পাওয়া যায়নি। Wireshark install অথবা "
        "tshark.exe-এর path configure করতে হবে।"
    )


def export_packets():
    """Export packet fields using the field names defined in common.py."""

    fields = [
        "frame.time_epoch",
        "frame.len",
        "eth.src",
        "eth.dst",
        "ip.src",
        "ip.dst",
        "ip.proto",
        "ip.ttl",
        "ipv6.src",
        "ipv6.dst",
        "ipv6.hlim",
        "tcp.srcport",
        "tcp.dstport",
        "udp.srcport",
        "udp.dstport",
        "tcp.flags",
        "tcp.len",
        "tcp.time_delta",
        "tcp.window_size_value",
        "mqtt.msgtype",
        "mqtt.hdrflags",
        "mqtt.len",
        "mqtt.msg",
        "mqtt.msgid",
        "mqtt.qos",
        "mqtt.dupflag",
        "mqtt.retain",
        "mqtt.conack.flags",
        "mqtt.conack.val",
        "mqtt.topic",
    ]

    tshark = find_tshark()

    command = [
        tshark,
        "-r", str(PCAP),
        "-T", "fields",
        "-E", "header=y",
        "-E", "separator=,",
        "-E", "quote=d",
        "-E", "occurrence=f",
    ]

    for field in fields:
        command.extend(["-e", field])

    print("\n[1/7] Exporting PCAP packets...")

    with PACKET_CSV.open("w", encoding="utf-8", newline="") as f:
        result = subprocess.run(
            command,
            stdout=f,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

    if result.returncode != 0:
        raise RuntimeError("tshark export failed:\n" + result.stderr)

    if not PACKET_CSV.exists() or PACKET_CSV.stat().st_size == 0:
        raise RuntimeError("No packet data exported.")

    packets = pd.read_csv(PACKET_CSV)

    if packets.empty:
        raise RuntimeError("PCAP contains no readable packets.")

    print("Packets exported:", len(packets))
    return packets


# ---------------------------------------------------------
# DEVICE DISCOVERY FROM MAC ADDRESSES
# ---------------------------------------------------------

def normalize_mac(value):
    """Return a normalized MAC address, or empty string if invalid."""

    if pd.isna(value):
        return ""

    mac = str(value).strip().lower()

    if mac in ("", "nan", "none", "00:00:00:00:00:00"):
        return ""

    if not re.fullmatch(r"(?:[0-9a-f]{2}:){5}[0-9a-f]{2}", mac):
        return ""

    return mac


def extract_devices(packets):
    """
    Discover MAC addresses from both eth.src and eth.dst.

    device_name is a generated label derived from the MAC suffix.
    It is NOT a verified manufacturer/model/device hostname.
    """

    devices = {}

    for _, packet in packets.iterrows():
        src = normalize_mac(packet.get("eth.src"))
        dst = normalize_mac(packet.get("eth.dst"))

        if src:
            if src not in devices:
                devices[src] = {
                    "source_packets": 0,
                    "destination_packets": 0,
                }
            devices[src]["source_packets"] += 1

        if dst:
            if dst not in devices:
                devices[dst] = {
                    "source_packets": 0,
                    "destination_packets": 0,
                }
            devices[dst]["destination_packets"] += 1

    rows = []

    for index, mac in enumerate(sorted(devices), start=1):
        info = devices[mac]

        rows.append({
            "device_id": f"DEVICE_{index:03d}",
            "device_name": f"Device-{mac.replace(':', '')[-6:].upper()}",
            "mac_address": mac,
            "source_packets": info["source_packets"],
            "destination_packets": info["destination_packets"],
            "total_packet_occurrences": (
                info["source_packets"] + info["destination_packets"]
            ),
        })

    inventory = pd.DataFrame(
        rows,
        columns=[
            "device_id",
            "device_name",
            "mac_address",
            "source_packets",
            "destination_packets",
            "total_packet_occurrences",
        ],
    )

    inventory.to_csv(DEVICE_CSV, index=False)

    print("\nUnique MAC addresses discovered:", len(inventory))
    print("Device inventory saved:", DEVICE_CSV)

    if not inventory.empty:
        print("\nDiscovered devices:")
        print(inventory[
            ["device_id", "device_name", "mac_address"]
        ].to_string(index=False))

    return inventory


# ---------------------------------------------------------
# WINDOW GENERATION
# ---------------------------------------------------------

def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def safe_mean(series):
    values = numeric(series).dropna()
    return float(values.mean()) if len(values) else 0.0


def safe_std(series):
    values = numeric(series).dropna()
    return float(values.std()) if len(values) > 1 else 0.0


def safe_min(series):
    values = numeric(series).dropna()
    return float(values.min()) if len(values) else 0.0


def safe_max(series):
    values = numeric(series).dropna()
    return float(values.max()) if len(values) else 0.0


def entropy(values):
    counts = pd.Series(values).value_counts(normalize=True)

    if counts.empty:
        return 0.0

    return float(-(counts * np.log2(counts)).sum())


def make_basic_window_features(group):
    """
    Basic traffic features.

    WARNING:
    This is not a replacement for 01_make_dataset.py's original
    window_features(). It may not reproduce all training features.
    """

    f = {}

    f["pkt_count"] = len(group)
    f["pkt_rate"] = len(group) / WINDOW_SECONDS

    lengths = numeric(group["frame.len"])

    f["size_mean"] = safe_mean(lengths)
    f["size_std"] = safe_std(lengths)
    f["size_min"] = safe_min(lengths)
    f["size_max"] = safe_max(lengths)

    times = numeric(group["frame.time_epoch"]).dropna().sort_values()
    iat = times.diff().dropna()

    f["iat_mean"] = safe_mean(iat)
    f["iat_std"] = safe_std(iat)
    f["iat_min"] = safe_min(iat)
    f["iat_max"] = safe_max(iat)

    proto = numeric(group["ip.proto"])

    f["tcp_ratio"] = float((proto == 6).mean())
    f["udp_ratio"] = float((proto == 17).mean())
    f["nonip_ratio"] = float(proto.isna().mean())

    f["bcast_ratio"] = float(
        group["eth.dst"].astype(str).str.lower()
        .str.endswith("ff:ff:ff:ff:ff:ff").mean()
    )

    f["uniq_dst_ip"] = group["ip.dst"].nunique()
    f["uniq_dst_port"] = pd.concat([
        numeric(group["tcp.dstport"]),
        numeric(group["udp.dstport"]),
    ]).nunique()

    f["uniq_dst_mac"] = group["eth.dst"].nunique()

    f["ttl_mean"] = safe_mean(group["ip.ttl"])
    f["ttl_std"] = safe_std(group["ip.ttl"])

    f["win_mean"] = safe_mean(group["tcp.window_size_value"])
    f["win_std"] = safe_std(group["tcp.window_size_value"])

    ports = pd.concat([
        numeric(group["tcp.dstport"]),
        numeric(group["udp.dstport"]),
    ])

    for port in [80, 443, 53, 1883, 8883, 123]:
        f[f"port_{port}_ratio"] = float(
            (ports == port).sum() / max(len(group), 1)
        )

    f["in_ratio"] = 0.0

    flags = numeric(group["tcp.flags"]).fillna(0).astype(int)

    for name, bit in [
        ("fin", 0x01),
        ("syn", 0x02),
        ("rst", 0x04),
        ("psh", 0x08),
        ("ack", 0x10),
        ("urg", 0x20),
    ]:
        count = int(((flags & bit) != 0).sum())
        f[f"tcpflag_{name}_cnt"] = count
        f[f"tcpflag_{name}_ratio"] = count / max(len(group), 1)

    f["tcpflag_unique"] = flags.nunique()

    tcp_len = numeric(group["tcp.len"])

    f["tcp_len_mean"] = safe_mean(tcp_len)
    f["tcp_len_std"] = safe_std(tcp_len)
    f["tcp_len_max"] = safe_max(tcp_len)
    f["tcp_len_zero_ratio"] = float(
        (tcp_len.fillna(-1) == 0).mean()
    )

    tcp_delta = numeric(group["tcp.time_delta"])

    f["tcp_td_mean"] = safe_mean(tcp_delta)
    f["tcp_td_std"] = safe_std(tcp_delta)
    f["tcp_td_max"] = safe_max(tcp_delta)

    mqtt_type = numeric(group["mqtt.msgtype"]).dropna()

    f["mqtt_pkt_count"] = len(mqtt_type)
    f["mqtt_msg_count"] = len(mqtt_type)
    f["mqtt_pkt_ratio"] = len(mqtt_type) / max(len(group), 1)

    for i, name in [
        (1, "connect"), (2, "connack"), (3, "publish"),
        (4, "puback"), (5, "pubrec"), (6, "pubrel"),
        (7, "pubcomp"), (8, "subscribe"), (9, "suback"),
        (10, "unsubscribe"), (11, "unsuback"),
        (12, "pingreq"), (13, "pingresp"), (14, "disconnect"),
    ]:
        f[f"mqtt_{name}_cnt"] = int((mqtt_type == i).sum())

    f["mqtt_type_entropy"] = entropy(mqtt_type)
    f["mqtt_type_unique"] = mqtt_type.nunique()

    mqtt_len = numeric(group["mqtt.len"])

    f["mqtt_len_mean"] = safe_mean(mqtt_len)
    f["mqtt_len_std"] = safe_std(mqtt_len)
    f["mqtt_len_min"] = safe_min(mqtt_len)
    f["mqtt_len_max"] = safe_max(mqtt_len)

    msg_len = numeric(group["tcp.len"])

    f["msg_len_mean"] = safe_mean(msg_len)
    f["msg_len_std"] = safe_std(msg_len)
    f["msg_len_min"] = safe_min(msg_len)
    f["msg_len_max"] = safe_max(msg_len)

    messages = group["mqtt.msg"].dropna().astype(str)

    f["msg_unique_ratio"] = (
        messages.nunique() / max(len(messages), 1)
    )
    f["msg_entropy_mean"] = 0.0

    msgid = numeric(group["mqtt.msgid"]).dropna()

    f["msgid_unique"] = msgid.nunique()
    f["msgid_repeat_ratio"] = (
        1 - msgid.nunique() / max(len(msgid), 1)
    )

    qos = numeric(group["mqtt.qos"])

    for q in [0, 1, 2]:
        f[f"qos{q}_ratio"] = float(
            (qos == q).sum() / max(qos.notna().sum(), 1)
        )

    f["dup_ratio"] = float(
        numeric(group["mqtt.dupflag"]).fillna(0).mean()
    )

    f["retain_ratio"] = float(
        numeric(group["mqtt.retain"]).fillna(0).mean()
    )

    f["hdrflags_unique"] = group["mqtt.hdrflags"].nunique()

    f["conack_session_present_cnt"] = 0
    f["conack_refused_cnt"] = int(
        (numeric(group["mqtt.conack.val"]).fillna(0) != 0).sum()
    )

    f["topic_unique"] = group["mqtt.topic"].nunique()

    return f


def create_windows(packets, inventory):
    print("\n[2/7] Creating 5-second source-MAC windows...")

    packets = packets.copy()

    packets["frame.time_epoch"] = numeric(
        packets["frame.time_epoch"]
    )

    packets = packets.dropna(
        subset=["frame.time_epoch"]
    ).copy()

    packets["device_mac"] = packets["eth.src"].apply(
        normalize_mac
    )

    # Device-wise windows are grouped by source MAC.
    packets = packets[
        packets["device_mac"] != ""
    ].copy()

    if packets.empty:
        raise RuntimeError(
            "No usable Ethernet source MAC addresses found."
        )

    mac_to_name = dict(zip(
        inventory["mac_address"],
        inventory["device_name"],
    ))

    mac_to_id = dict(zip(
        inventory["mac_address"],
        inventory["device_id"],
    ))

    packets["device_name"] = packets["device_mac"].map(mac_to_name)
    packets["device_id"] = packets["device_mac"].map(mac_to_id)

    packets["window_start"] = (
        np.floor(
            packets["frame.time_epoch"] / WINDOW_SECONDS
        ) * WINDOW_SECONDS
    )

    rows = []

    for (mac, start), group in packets.groupby(
        ["device_mac", "window_start"],
        sort=True,
    ):
        features = make_basic_window_features(group)

        features["device_id"] = mac_to_id.get(mac, "UNKNOWN_DEVICE")
        features["device_name"] = mac_to_name.get(mac, "Unknown Device")
        features["device_mac"] = mac
        features["window_start"] = start
        features["packet_count"] = len(group)

        rows.append(features)

    windows = pd.DataFrame(rows)

    if windows.empty:
        raise RuntimeError("No traffic windows could be generated.")

    windows.to_csv(WINDOW_CSV, index=False)

    print("Source-MAC devices:", windows["device_mac"].nunique())
    print("Windows:", len(windows))
    print("Saved:", WINDOW_CSV)

    return windows


# ---------------------------------------------------------
# MODEL VALIDATION
# ---------------------------------------------------------

def load_feature_order():
    path = DATASET_DIR / "feature_list.txt"

    features = [
        x.strip()
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    if not features:
        raise RuntimeError("feature_list.txt is empty.")

    return features


def prepare_model_input(windows):
    features = load_feature_order()

    missing = [f for f in features if f not in windows.columns]

    if missing:
        raise RuntimeError(
            "Inference feature mismatch.\n"
            "The current window extractor does not reproduce "
            "all training features.\nMissing features:\n"
            + ", ".join(missing)
            + "\n\nUse the original 01_make_dataset.py "
              "window_features() implementation."
        )

    X = windows[features].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    return X.astype("float32"), features


# ---------------------------------------------------------
# IDENTITY MODEL
# ---------------------------------------------------------

def predict_identity(X, windows):
    print("\n[3/7] Loading identity model...")

    import lightgbm as lgb

    model = lgb.Booster(
        model_file=str(MODEL_DIR / "id_lgbm.txt")
    )

    if model.num_feature() != X.shape[1]:
        raise RuntimeError(
            f"Identity model expects {model.num_feature()} features, "
            f"but input has {X.shape[1]}."
        )

    predictions = model.predict(X)

    classes = json.loads(
        (MODEL_DIR / "id_classes.json").read_text(encoding="utf-8")
    )

    if predictions.ndim == 2:
        indexes = predictions.argmax(axis=1)

        if len(classes) != predictions.shape[1]:
            raise RuntimeError(
                "id_classes.json class count does not match "
                "identity model output. Cannot safely map labels."
            )

        predicted_labels = [classes[i] for i in indexes]
        confidence = predictions.max(axis=1)

    else:
        raise RuntimeError(
            "Identity model returned a 1D prediction. "
            "Original class mapping is required to decode it safely."
        )

    result = windows[
        ["device_id", "device_name", "device_mac", "window_start"]
    ].copy()

    result["predicted_identity"] = predicted_labels
    result["identity_confidence"] = confidence

    result.to_csv(IDENTITY_CSV, index=False)

    return result


# ---------------------------------------------------------
# FINGERPRINT REGISTRY
# ---------------------------------------------------------

def predict_registry(X, windows):
    print("\n[4/7] Loading fingerprint encoder and registry...")

    from fingerprint import FingerprintModel, Registry

    fp = FingerprintModel(str(MODEL_DIR / "encoder.npz"))
    Z = fp.embed(X.to_numpy(dtype="float32"))

    registry = Registry(str(MODEL_DIR / "registry.json"))
    distances = registry.distances(Z)

    if isinstance(distances, tuple):
        distances = distances[0]

    distances = np.asarray(distances)

    registry_json = json.loads(
        (MODEL_DIR / "registry.json").read_text(encoding="utf-8")
    )

    tau = registry_json.get("tau", {})

    if distances.ndim != 2:
        raise RuntimeError(
            "Unexpected Registry.distances() output shape."
        )

    names = list(getattr(registry, "names", []))

    if not names:
        names = list(registry_json.get("devices", {}).keys())

    if distances.shape[1] != len(names):
        raise RuntimeError(
            "Registry distance columns do not match device names."
        )

    best_index = distances.argmin(axis=1)
    best_distance = distances.min(axis=1)

    threshold = tau.get("mahalanobis")

    if threshold is None:
        raise RuntimeError(
            "registry.json has no tau.mahalanobis threshold. "
            "Cannot safely determine Known/Unknown."
        )

    known = best_distance <= float(threshold)

    result = windows[
        ["device_id", "device_name", "device_mac", "window_start"]
    ].copy()

    result["registry_identity"] = [
        names[i] for i in best_index
    ]

    result["registry_distance"] = best_distance
    result["device_status"] = np.where(
        known, "Known", "Unknown"
    )

    return result


# ---------------------------------------------------------
# ATTACK MODEL
# ---------------------------------------------------------

def predict_attack(X, windows):
    print("\n[5/7] Loading attack classifier...")

    import lightgbm as lgb

    model = lgb.Booster(
        model_file=str(MODEL_DIR / "att_lgbm.txt")
    )

    if model.num_feature() != X.shape[1]:
        raise RuntimeError(
            f"Attack model expects {model.num_feature()} features, "
            f"but input has {X.shape[1]}."
        )

    metadata = json.loads(
        (MODEL_DIR / "behaviour_meta.json").read_text(encoding="utf-8")
    )

    classes = metadata.get("classes", [])
    prediction = model.predict(X)

    if prediction.ndim == 2:
        indexes = prediction.argmax(axis=1)

        if len(classes) != prediction.shape[1]:
            raise RuntimeError(
                "Attack model output class count does not match "
                "behaviour_meta.json."
            )

        labels = [classes[i] for i in indexes]
        confidence = prediction.max(axis=1)

    else:
        if len(classes) != 2:
            raise RuntimeError(
                "Cannot decode binary attack model output."
            )

        positive_probability = prediction
        positive_index = 1

        labels = [
            classes[positive_index if p >= 0.5 else 0]
            for p in positive_probability
        ]

        confidence = np.maximum(
            positive_probability,
            1 - positive_probability,
        )

    result = windows[
        ["device_id", "device_name", "device_mac", "window_start"]
    ].copy()

    result["attack_prediction"] = labels
    result["attack_confidence"] = confidence

    result.to_csv(ATTACK_CSV, index=False)

    return result


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(" MQTT IoT PCAP INFERENCE TEST")
    print("=" * 65)

    check_files()

    packets = export_packets()

    # Discover every unique source/destination MAC in this PCAP.
    inventory = extract_devices(packets)

    if inventory.empty:
        raise RuntimeError(
            "No valid Ethernet MAC addresses found in this PCAP."
        )

    # Create traffic windows by source MAC.
    windows = create_windows(packets, inventory)

    X, features = prepare_model_input(windows)

    identity = predict_identity(X, windows)
    registry = predict_registry(X, windows)
    attack = predict_attack(X, windows)

    final = windows[
        [
            "device_id",
            "device_name",
            "device_mac",
            "window_start",
            "packet_count",
        ]
    ].copy()

    merge_keys = ["device_id", "device_name", "device_mac", "window_start"]

    final = final.merge(
        identity,
        on=merge_keys,
        how="left",
        suffixes=("", "_identity"),
    )

    final = final.merge(
        registry,
        on=merge_keys,
        how="left",
        suffixes=("", "_registry"),
    )

    final = final.merge(
        attack,
        on=merge_keys,
        how="left",
        suffixes=("", "_attack"),
    )

    # An arbitrary PCAP has no ground-truth labels by default.
    # Therefore, no accuracy/precision/recall/F1 is calculated.
    final.to_csv(FINAL_CSV, index=False)

    attack_labels = final["attack_prediction"].astype(str).str.lower()

    summary = {
        "pcap": str(PCAP),
        "total_packets": int(len(packets)),
        "unique_mac_addresses": int(len(inventory)),
        "source_mac_devices": int(windows["device_mac"].nunique()),
        "total_windows": int(len(windows)),
        "features_used": int(len(features)),
        "known_windows": int(
            (final["device_status"] == "Known").sum()
        ),
        "unknown_windows": int(
            (final["device_status"] == "Unknown").sum()
        ),
        "attack_predictions": int(
            (attack_labels != "benign").sum()
        ),
        "benign_predictions": int(
            (attack_labels == "benign").sum()
        ),
        "ground_truth_available": False,
        "training_performed": False,
        "metrics_calculated": False,
        "device_inventory": str(DEVICE_CSV),
        "results": str(OUTPUT_DIR),
    }

    SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("INFERENCE COMPLETED")
    print("=" * 65)

    print(json.dumps(summary, indent=2))

    print("\nDevice inventory:", DEVICE_CSV)
    print("Window data:", WINDOW_CSV)
    print("Identity predictions:", IDENTITY_CSV)
    print("Attack predictions:", ATTACK_CSV)
    print("Final results:", FINAL_CSV)
    print("Summary:", SUMMARY_JSON)


if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print("\n" + "=" * 65)
        print("INFERENCE STOPPED")
        print("=" * 65)

        print(type(exc).__name__ + ":", exc)
        print("\nNo training or retraining was performed.")

        traceback.print_exc()
        sys.exit(1)
