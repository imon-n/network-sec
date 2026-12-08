
"""
test_pcap.py

Run one PCAP through the trained IoT gateway pipeline.

Inference only:
- No model training
- No retraining
- No modification of trained models or dataset

Default run:
    python test_pcap.py

Custom run:
    python test_pcap.py --pcap "E:\\iot-fp\\ThesisData\\attacksplug.pcap"

Required existing files:
    00_export_pcap.py
    01_make_dataset.py
    gateway_replay.py
    actions.py
    fingerprint.py

Required trained models:
    models/id_lgbm.txt
    models/encoder.npz
    models/registry.json
    models/id_classes.json
    models/att_lgbm.txt
    models/behaviour_meta.json
"""

import argparse
import importlib
import json
import re
import shutil
import subprocess
import sys

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

HERE = Path(__file__).resolve().parent

DEFAULT_PCAP = Path(
    r"E:\iot-fp\ThesisData\attacksplug.pcap"
)

DEFAULT_OUT = Path(
    r"E:\iot-fp\ThesisData\dataset_output"
)

DEFAULT_RESULTS = Path(
    r"E:\iot-fp\ThesisData\pcap_test_results"
)

DEFAULT_TSHARK = (
    shutil.which("tshark")
    or r"C:\Program Files\Wireshark\tshark.exe"
)

sys.path.insert(0, str(HERE))


# ============================================================
# 2. IMPORT TRAINING PIPELINE MODULES
# ============================================================

try:
    exporter = importlib.import_module("00_export_pcap")
    maker = importlib.import_module("01_make_dataset")

    import gateway_replay

    from actions import jsave
    from fingerprint import Registry

except Exception as exc:
    raise SystemExit(
        f"Could not import project modules: {exc}"
    )


# ============================================================
# 3. REQUIRED MODEL FILES
# ============================================================

NEEDED = [
    "id_lgbm.txt",
    "encoder.npz",
    "registry.json",
    "id_classes.json",
    "att_lgbm.txt",
    "behaviour_meta.json",
]


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def is_unicast(mac):
    """Check whether a MAC address is unicast."""

    try:
        return (
            int(mac.split(":")[0], 16) & 1
        ) == 0

    except (ValueError, IndexError):
        return False


def detect_broker(csv, ports):
    """
    Detect a likely MQTT broker/gateway MAC.

    The MAC receiving most MQTT-port traffic
    may represent a broker rather than an IoT device.
    """

    d = pd.read_csv(
        csv,
        usecols=["eth.dst", "tcp.dstport"],
        dtype=str,
        keep_default_na=False
    )

    m = d[
        d["tcp.dstport"].isin(
            [str(p) for p in ports]
        )
    ]

    if len(m) < 5:
        return None

    top = (
        m["eth.dst"]
        .str.lower()
        .value_counts()
    )

    if top.empty:
        return None

    if top.iloc[0] / len(m) >= 0.5:
        return top.index[0]

    return None


def training_direction(out_dir):
    """
    Detect the packet direction used during training.

    If incoming packets existed in training windows:
        both

    Otherwise:
        out
    """

    f = Path(out_dir) / "dataset_windows.csv"

    if not f.exists():
        return None

    h = pd.read_csv(
        f,
        usecols=lambda c: c == "in_ratio"
    )

    if "in_ratio" in h.columns:
        return (
            "both"
            if h["in_ratio"].max() > 0
            else "out"
        )

    return None


def safe_float(value):
    """Convert values to JSON-safe floats."""

    try:
        value = float(value)

        if np.isfinite(value):
            return value

        return None

    except (ValueError, TypeError):
        return None


# ============================================================
# 5. MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description="Run one PCAP through the trained IoT gateway"
    )

    # Default PCAP
    ap.add_argument(
        "--pcap",
        default=str(DEFAULT_PCAP)
    )

    # Dataset and model directory
    ap.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT)
    )

    # Results directory
    ap.add_argument(
        "--results-dir",
        default=str(DEFAULT_RESULTS)
    )

    # Tshark executable
    ap.add_argument(
        "--tshark",
        default=DEFAULT_TSHARK
    )

    # MQTT ports
    ap.add_argument(
        "--mqtt-ports",
        type=int,
        nargs="*",
        default=[1883]
    )

    # Window size
    ap.add_argument(
        "--window",
        type=float,
        default=5.0
    )

    # Packet direction
    ap.add_argument(
        "--direction",
        choices=["auto", "both", "out"],
        default="auto"
    )

    # Unknown device probation
    ap.add_argument(
        "--probation-windows",
        type=int,
        default=24
    )

    # Ignore MAC addresses
    ap.add_argument(
        "--ignore-mac",
        nargs="*",
        default=[]
    )

    # Keep detected broker
    ap.add_argument(
        "--keep-broker",
        action="store_true"
    )

    # Optional ground truth
    ap.add_argument(
        "--label",
        choices=["attack", "benign"]
    )

    ap.add_argument(
        "--device"
    )

    # Optional L3 agent
    ap.add_argument(
        "--with-agent",
        action="store_true"
    )

    a = ap.parse_args()

    pcap = Path(a.pcap)
    out = Path(a.out_dir)
    models = out / "models"
    res = Path(a.results_dir)

    # --------------------------------------------------------
    # Validate paths
    # --------------------------------------------------------

    print("=" * 65)
    print("IOT GATEWAY - PCAP INFERENCE")
    print("=" * 65)

    if not pcap.exists():
        sys.exit(f"PCAP not found: {pcap}")

    if not out.exists():
        sys.exit(f"Dataset directory not found: {out}")

    if not models.exists():
        sys.exit(f"Models directory not found: {models}")

    missing = [
        f for f in NEEDED
        if not (models / f).exists()
    ]

    if missing:
        sys.exit(
            "Missing model files:\n"
            + "\n".join(missing)
        )

    tshark_path = Path(a.tshark)

    if not (
        tshark_path.exists()
        or shutil.which(a.tshark)
    ):
        sys.exit(
            f"tshark not found: {a.tshark}"
        )

    # Create result directory
    res.mkdir(
        parents=True,
        exist_ok=True
    )

    print("PCAP    :", pcap)
    print("Models  :", models)
    print("Results :", res)

    # --------------------------------------------------------
    # 1. PCAP -> Packets
    # --------------------------------------------------------

    print("\n[1/5] Exporting packets using tshark...")

    pkt_csv = res / "packets.csv"

    exporter.export_one(
        a.tshark,
        pcap,
        pkt_csv,
        a.mqtt_ports
    )

    if not pkt_csv.exists():
        sys.exit("Packet CSV was not created.")

    pk = pd.read_csv(
        pkt_csv,
        dtype=str,
        keep_default_na=False
    )

    if pk.empty:
        sys.exit("No packets exported from PCAP.")

    required_packet_cols = [
        "eth.src",
        "eth.dst",
        "tcp.dstport",
        "mqtt.msgtype"
    ]

    missing_packet_cols = [
        c for c in required_packet_cols
        if c not in pk.columns
    ]

    if missing_packet_cols:
        sys.exit(
            "Packet CSV is missing columns: "
            + ", ".join(missing_packet_cols)
        )

    n_mqtt = int(
        (pk["mqtt.msgtype"] != "").sum()
    )

    print("Packets       :", len(pk))
    print("MQTT packets  :", n_mqtt)

    if n_mqtt == 0:
        print(
            "WARNING: No MQTT packets decoded. "
            "Check TLS, MQTT port and tshark decoding."
        )

    # --------------------------------------------------------
    # 2. Device discovery
    # --------------------------------------------------------

    print("\n[2/5] Discovering devices...")

    reg = Registry(
        models / "registry.json"
    )

    direction = (
        a.direction
        if a.direction != "auto"
        else (training_direction(out) or "out")
    )

    print("Direction mode:", direction)

    # Registered devices
    dev = {
        d["mac"].lower(): (name, d["type"])
        for name, d in reg.devices.items()
    }

    ignore = {
        m.lower()
        for m in a.ignore_mac
    }

    # Detect broker
    broker = (
        None
        if a.keep_broker
        else detect_broker(
            pkt_csv,
            a.mqtt_ports
        )
    )

    if broker and broker not in dev:
        ignore.add(broker)

        print(
            "Broker excluded:",
            broker
        )

    # Add unregistered unicast senders
    for m in pk["eth.src"].str.lower().unique():

        if (
            m
            and is_unicast(m)
            and m not in dev
            and m not in ignore
        ):
            dev[m] = (m, "")

    if not dev:
        sys.exit("No candidate devices found.")

    dev_map = pd.DataFrame([
        {
            "mac": mac,
            "name": name,
            "type": device_type
        }
        for mac, (name, device_type) in dev.items()
    ]).set_index("mac")

    print("Candidate devices:", len(dev_map))

    # --------------------------------------------------------
    # 3. Generate training-compatible windows
    # --------------------------------------------------------

    print("\n[3/5] Generating 5-second windows...")

    rows, pay, seqs = maker.process_capture(
        Path(pkt_csv),
        a.window,
        dev_map,
        {},
        1
    )

    if not rows:
        sys.exit(
            "No windows generated. "
            "No candidate device sent packets."
        )

    w = pd.DataFrame(rows).fillna(0)

    if "device_mac" not in w.columns:
        sys.exit("Generated windows have no device_mac column.")

    if "window_start" not in w.columns:
        sys.exit("Generated windows have no window_start column.")

    if "pkt_count" not in w.columns:
        sys.exit("Generated windows have no pkt_count column.")

    # Validate model features
    missing_features = [
        f for f in reg.meta["features"]
        if f not in w.columns
    ]

    if missing_features:
        sys.exit(
            "Feature mismatch. Missing model features:\n"
            + ", ".join(missing_features)
        )

    # Save generated windows
    w.drop(
        columns=[
            "is_attack_capture",
            "attack_label",
            "label_source",
            "split",
            "use_for_id"
        ],
        errors="ignore"
    ).to_csv(
        res / "windows.csv",
        index=False
    )

    pd.DataFrame(pay).to_csv(
        res / "payload_samples.csv",
        index=False
    )

    print("Windows :", len(w))
    print("Devices :", w.device_mac.nunique())

    # --------------------------------------------------------
    # 4. L1 + L2 gateway inference
    # --------------------------------------------------------

    print("\n[4/5] Running gateway inference...")

    if not hasattr(gateway_replay, "analyze"):
        sys.exit(
            "gateway_replay.py does not contain analyze(). "
            "Restore the original gateway_replay.py "
            "with its analyze() function."
        )

    rt = res / "runtime"

    # This is only the PCAP test runtime folder.
    # It does not delete trained models or dataset.
    if rt.exists():
        shutil.rmtree(rt)

    w_in = w.drop(
        columns=[
            "is_attack_capture",
            "is_holdout_device"
        ],
        errors="ignore"
    )

    alerts, summary, pw = gateway_replay.analyze(
        w_in,
        str(out),
        rt,
        a.probation_windows,
        60.0
    )

    if not isinstance(pw, pd.DataFrame):
        pw = pd.DataFrame(pw)

    if len(pw) != len(w):
        sys.exit(
            "Gateway prediction count does not match "
            "the number of generated windows."
        )

    # Attach packet counts using the same row order
    ordered_w = w.sort_values(
        "window_start"
    ).reset_index(drop=True)

    ordered_pw = pw.sort_values(
        "window_start"
    ).reset_index(drop=True)

    ordered_pw["packets"] = (
        ordered_w["pkt_count"].values
    )

    pw = ordered_pw

    pw.to_csv(
        res / "predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # 5. Per-device summary
    # --------------------------------------------------------

    print("\n[5/5] Creating summaries...")

    train_file = out / "dataset_windows.csv"

    train_ref = (
        pd.read_csv(train_file)
        if train_file.exists()
        else None
    )

    feats_used = reg.meta["features"]

    def drift(mac):
        """
        Compare current PCAP features with training features.

        Returns the five features with the largest
        absolute z-score difference.
        """

        if train_ref is None:
            return []

        required = [
            "device_mac",
            "is_attack_capture",
            "split"
        ]

        if not all(c in train_ref.columns for c in required):
            return []

        r = train_ref[
            (train_ref.device_mac.str.lower() == mac.lower())
            & (train_ref.is_attack_capture == 0)
            & (train_ref.split == "train")
        ]

        if len(r) < 10:
            return []

        mu = r[feats_used].mean()

        sd = r[feats_used].std().replace(
            0,
            np.nan
        )

        cur = w[
            w.device_mac.str.lower() == mac.lower()
        ][feats_used].mean()

        z = (
            (cur - mu) / sd
        ).abs()

        z = (
            z.replace(
                [np.inf, -np.inf],
                np.nan
            )
            .dropna()
            .sort_values(ascending=False)
            .head(5)
        )

        return [
            {
                "feature": k,
                "z": round(float(v), 1),
                "train_mean": round(float(mu[k]), 3),
                "pcap_mean": round(float(cur[k]), 3)
            }
            for k, v in z.items()
        ]

    devs = []

    required_prediction_cols = [
        "device_mac",
        "status",
        "l2_alert",
        "attack_label",
        "lightgbm_identity",
        "registry_name_for_mac",
        "attack_clf_flag",
        "nearest_fingerprint",
        "window_start"
    ]

    missing_prediction_cols = [
        c for c in required_prediction_cols
        if c not in pw.columns
    ]

    if missing_prediction_cols:
        sys.exit(
            "gateway_replay.analyze() returned an unexpected "
            "prediction schema. Missing columns: "
            + ", ".join(missing_prediction_cols)
        )

    for mac, g in pw.groupby("device_mac"):

        fl = g[g.l2_alert.astype(bool)]

        top_lbl = (
            fl.attack_label
            .value_counts()
            .to_dict()
        )

        timeline = "".join(
            "U" if st == "unknown_device"
            else (
                "X" if cf
                else ("a" if al else ".")
            )
            for st, cf, al in zip(
                g.sort_values("window_start").status,
                g.sort_values("window_start").attack_clf_flag,
                g.sort_values("window_start").l2_alert
            )
        )

        registry_name = (
            g.registry_name_for_mac.iloc[0]
            or "(not in registry)"
        )

        devs.append({

            "device_mac": mac,

            "registry_name": registry_name,

            "windows": len(g),

            "packets": int(g.packets.sum()),

            "status": g.status.value_counts().to_dict(),

            "top_lightgbm_identity": (
                g.lightgbm_identity.value_counts().index[0]
            ),

            "identity_consistent_with_mac": (
                float(
                    (
                        g.lightgbm_identity
                        == g.registry_name_for_mac
                    ).mean()
                )
                if g.registry_name_for_mac.iloc[0]
                else None
            ),

            "l2_alert_rate": float(
                g.l2_alert.astype(bool).mean()
            ),

            "l2_alert_labels": top_lbl,

            "timeline": timeline,

            "drift_vs_training": drift(mac),

            "unknown_windows": int(
                (g.status == "unknown_device").sum()
            ),

            "probation_ready": bool(
                (g.status == "unknown_device").sum()
                >= a.probation_windows
            )
        })

    pd.DataFrame(devs).to_csv(
        res / "device_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Overall summary
    # --------------------------------------------------------

    summary.update({

        "pcap": str(pcap),

        "packets": int(len(pk)),

        "mqtt_packets": n_mqtt,

        "devices": devs,

        "direction_mode": direction,

        "training_performed": False,

        "ground_truth_given": {
            "label": a.label,
            "device": a.device
        }
    })

    # --------------------------------------------------------
    # Optional ground-truth checks
    # --------------------------------------------------------

    primary = (
        pw.groupby("device_mac")
        .packets.sum()
        .idxmax()
    )

    g = pw[
        pw.device_mac == primary
    ]

    gt = {}

    if a.label:

        known = g[
            g.status != "unknown_device"
        ]

        if len(known):

            rate = float(
                known.l2_alert.astype(bool).mean()
            )

            gt["label_check"] = {

                "main_device": primary,

                "windows_checked": len(known),

                (
                    "detection_rate"
                    if a.label == "attack"
                    else "false_alarm_rate"
                ): rate,

                "note": (
                    "Unknown-device windows are excluded "
                    "because L2 does not judge them."
                )
            }

    if a.device:

        if a.device in reg.devices:

            gt["identity_check"] = {

                "expected": a.device,

                "main_device": primary,

                "lightgbm_accuracy": float(
                    (
                        g.lightgbm_identity == a.device
                    ).mean()
                ),

                "nearest_fingerprint_accuracy": float(
                    (
                        g.nearest_fingerprint == a.device
                    ).mean()
                ),

                "flagged_unknown_rate": float(
                    (
                        g.status == "unknown_device"
                    ).mean()
                )
            }

        else:

            gt["identity_check"] = {

                "expected": (
                    f"{a.device} (NOT enrolled)"
                ),

                "main_device": primary,

                "flagged_unknown_rate": float(
                    (
                        g.status == "unknown_device"
                    ).mean()
                )
            }

    summary["ground_truth_checks"] = gt

    jsave(
        res / "summary.json",
        summary
    )

    # --------------------------------------------------------
    # Optional L3 agent in sandbox
    # --------------------------------------------------------

    if a.with_agent:

        print("\nRunning optional L3 agent in sandbox...")

        sb = res / "sandbox"

        (sb / "models").mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy(
            models / "registry.json",
            sb / "models" / "registry.json"
        )

        guard = models / "guard.joblib"

        if guard.exists():
            shutil.copy(
                guard,
                sb / "models" / "guard.joblib"
            )

        mud_dir = out / "mud"

        if mud_dir.exists():
            shutil.copytree(
                mud_dir,
                sb / "mud",
                dirs_exist_ok=True
            )

        shutil.copy(
            res / "payload_samples.csv",
            sb / "payload_samples.csv"
        )

        subprocess.run(
            [
                sys.executable,
                str(HERE / "06_agent.py"),
                "--out-dir",
                str(sb),
                "--runtime",
                str(rt),
                "--backend",
                "rules"
            ],
            check=False
        )

    # --------------------------------------------------------
    # Generate Markdown report
    # --------------------------------------------------------

    lines = [

        f"# PCAP test: {pcap.name}",

        "",

        (
            f"{len(pk)} packets ({n_mqtt} MQTT), "
            f"{len(w)} windows of {a.window:g}s, "
            f"{w.device_mac.nunique()} device(s)."
        ),

        "",

        "| Device MAC | Registry name | Windows | Status | L2 alert rate | Labels |",

        "|---|---|---:|---|---:|---|"
    ]

    for d in devs:

        lines.append(
            f"| {d['device_mac']} "
            f"| {d['registry_name']} "
            f"| {d['windows']} "
            f"| {d['status']} "
            f"| {d['l2_alert_rate']:.0%} "
            f"| {d['l2_alert_labels']} |"
        )

    lines += [

        "",

        "## Timeline",

        ". = normal, X = attack classifier, "
        "a = autoencoder-only anomaly, U = unknown device",

        ""
    ]

    for d in devs:

        lines.append(
            f"{d['device_mac']}  {d['timeline']}"
        )

    lines += [

        "",

        "## Alerts",

        json.dumps(
            summary.get("alerts", len(alerts)),
            indent=2
        ),

        "",

        "## Ground truth checks",

        json.dumps(
            gt,
            indent=2
        ),

        "",

        "A raw PCAP does not contain ground-truth labels. "
        "Detection rate / false-alarm rate is meaningful "
        "only when the supplied label is correct."
    ]

    (res / "report.md").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PCAP INFERENCE COMPLETED")
    print("=" * 65)

    print(
        json.dumps(
            {
                "pcap": str(pcap),
                "packets": len(pk),
                "mqtt_packets": n_mqtt,
                "windows": len(w),
                "devices": w.device_mac.nunique(),
                "training_performed": False,
                "results_directory": str(res)
            },
            indent=4
        )
    )

    print("\nGenerated files:")

    for filename in [
        "packets.csv",
        "windows.csv",
        "payload_samples.csv",
        "predictions.csv",
        "device_summary.csv",
        "summary.json",
        "report.md"
    ]:

        print(" -", res / filename)

    print(" -", rt / "alerts.json")


if __name__ == "__main__":
    main()
