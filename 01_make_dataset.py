
"""
Step 1: Packet-level CSV -> Window-level dataset.

Input:
    ThesisData/csv_mqtt_tcp_files/

Output:
    ThesisData/dataset_output/

Each row = one 5-second window of one device.

Features:
    General traffic features
    MQTT features
    TCP features

IP / MAC / checksum are NOT used as model features (leakage).

Usage:
    python 01_make_dataset.py

Optional:
    python 01_make_dataset.py --window 5 --min-packets 1
    python 01_make_dataset.py --holdout "Smart Plug,Camera"
"""

import argparse
import math
import re

from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd

from common import MQTT_TYPES, PORTS_OF_INTEREST


# ============================================================
# DIRECTORY PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "ThesisData" / "csv_mqtt_tcp_files"

OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"


# ============================================================
# CONFIGURATION
# ============================================================

ATTACK_RE = re.compile(
    r"attack|attck|flood|bruteforce|replay|spoof",
    re.I
)

SEQ_LEN = 32


# ============================================================
# HELPERS
# ============================================================

def first_num(s):
    return pd.to_numeric(
        s.str.split(";").str[0],
        errors="coerce"
    )


def to_int_list(cell, base=10):

    out = []

    for v in str(cell).split(";"):

        v = v.strip()

        if not v:
            continue

        if v.lower() in ("true", "false"):

            out.append(
                1 if v.lower() == "true" else 0
            )

            continue

        try:

            out.append(
                int(v, 16)
                if base == 16 or v.lower().startswith("0x")
                else int(float(v))
            )

        except ValueError:
            pass

    return out


def stats4(x):

    if len(x) == 0:
        return 0.0, 0.0, 0.0, 0.0

    a = np.asarray(x, dtype=float)

    return (
        float(a.mean()),
        float(a.std()),
        float(a.min()),
        float(a.max())
    )


def entropy_from_counts(counts):

    n = sum(counts)

    return (
        -sum(
            c / n * math.log2(c / n)
            for c in counts if c
        )
        if n else 0.0
    )


def byte_entropy(hexstr):

    try:

        b = bytes.fromhex(
            hexstr.replace(":", "")
        )

    except ValueError:

        return None, 0

    if not b:
        return 0.0, 0

    return (
        entropy_from_counts(
            list(Counter(b).values())
        ),
        len(b)
    )


def is_unicast(mac):

    try:

        return (
            int(mac.split(":")[0], 16) & 1
        ) == 0

    except (ValueError, IndexError):
        return False


# ============================================================
# LOADING PACKETS
# ============================================================

def load_packets(path):

    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    df.columns = [
        c.strip() for c in df.columns
    ]

    p = pd.DataFrame(index=df.index)

    p["t"] = first_num(df["frame.time_epoch"])

    p["size"] = first_num(df["frame.len"])

    p["eth_src"] = df["eth.src"].str.lower()

    p["eth_dst"] = df["eth.dst"].str.lower()

    has_ip = (
        (df["ip.src"] != "")
        | (df["ipv6.src"] != "")
    )

    p["nonip"] = (~has_ip).astype(int)

    p["dst_ip"] = np.where(
        df["ip.dst"] != "",
        df["ip.dst"],
        df["ipv6.dst"]
    )

    p["ttl"] = first_num(
        df["ip.ttl"]
    ).fillna(
        first_num(df["ipv6.hlim"])
    )

    p["is_tcp"] = (
        df["tcp.srcport"] != ""
    ).astype(int)

    p["is_udp"] = (
        df["udp.srcport"] != ""
    ).astype(int)

    p["dport"] = first_num(
        df["tcp.dstport"]
    ).fillna(
        first_num(df["udp.dstport"])
    )

    p["bcast"] = (
        df["eth.dst"].str.lower()
        == "ff:ff:ff:ff:ff:ff"
    ).astype(int)

    p["tcp_flags"] = df["tcp.flags"].str.split(";").str[0].map(
        lambda v: (
            int(v, 16)
            if v.lower().startswith("0x")
            else (int(float(v)) if v else -1)
        )
    )

    p["tcp_len"] = first_num(df["tcp.len"])

    p["tcp_td"] = first_num(df["tcp.time_delta"])

    p["tcp_win"] = first_num(
        df["tcp.window_size_value"]
    )

    # MQTT multi-valued fields

    p["mq_type"] = df["mqtt.msgtype"].map(
        to_int_list
    )

    p["mq_hdr"] = df["mqtt.hdrflags"].map(
        lambda v: to_int_list(v, 16)
    )

    p["mq_len"] = df["mqtt.len"].map(
        to_int_list
    )

    p["mq_msg"] = df["mqtt.msg"].map(
        lambda v: [
            x for x in str(v).split(";") if x
        ]
    )

    p["mq_msgid"] = df["mqtt.msgid"].map(
        to_int_list
    )

    p["mq_qos"] = df["mqtt.qos"].map(
        to_int_list
    )

    p["mq_dup"] = df["mqtt.dupflag"].map(
        to_int_list
    )

    p["mq_retain"] = df["mqtt.retain"].map(
        to_int_list
    )

    p["mq_conflags"] = df["mqtt.conack.flags"].map(
        lambda v: to_int_list(v, 16)
    )

    p["mq_conval"] = df["mqtt.conack.val"].map(
        to_int_list
    )

    p["mq_topic"] = df["mqtt.topic"].map(
        lambda v: [
            x for x in str(v).split(";") if x
        ]
    )

    return (
        p.dropna(subset=["t"])
        .sort_values("t")
        .reset_index(drop=True)
    )


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def window_features(g, width):

    n = len(g)

    f = {}

    # --------------------------------------------------------
    # General traffic features
    # --------------------------------------------------------

    f["pkt_count"] = n

    f["pkt_rate"] = n / width

    (
        f["size_mean"],
        f["size_std"],
        f["size_min"],
        f["size_max"]
    ) = stats4(g["size"].dropna())

    iat = np.diff(g["t"].values)

    (
        f["iat_mean"],
        f["iat_std"],
        f["iat_min"],
        f["iat_max"]
    ) = stats4(iat)

    f["tcp_ratio"] = g["is_tcp"].mean()

    f["udp_ratio"] = g["is_udp"].mean()

    f["nonip_ratio"] = g["nonip"].mean()

    f["bcast_ratio"] = g["bcast"].mean()

    f["uniq_dst_ip"] = (
        g["dst_ip"]
        .replace("", np.nan)
        .nunique()
    )

    f["uniq_dst_port"] = g["dport"].nunique()

    f["uniq_dst_mac"] = g["eth_dst"].nunique()

    (
        f["ttl_mean"],
        f["ttl_std"],
        _,
        _
    ) = stats4(g["ttl"].dropna())

    (
        f["win_mean"],
        f["win_std"],
        _,
        _
    ) = stats4(g["tcp_win"].dropna())

    for port in PORTS_OF_INTEREST:

        f[f"port_{port}_ratio"] = float(
            (g["dport"] == port).mean()
        )

    if "direction" in g:

        f["in_ratio"] = float(
            (g["direction"] == "in").mean()
        )

    # --------------------------------------------------------
    # TCP features
    # --------------------------------------------------------

    fl = g.loc[
        g["tcp_flags"] >= 0,
        "tcp_flags"
    ].values

    nt = max(len(fl), 1)

    for name, bit in [
        ("fin", 0x01),
        ("syn", 0x02),
        ("rst", 0x04),
        ("psh", 0x08),
        ("ack", 0x10),
        ("urg", 0x20)
    ]:

        f[f"tcpflag_{name}_cnt"] = int(
            ((fl & bit) > 0).sum()
        )

        f[f"tcpflag_{name}_ratio"] = float(
            ((fl & bit) > 0).sum() / nt
        )

    f["tcpflag_unique"] = len(
        set(fl.tolist())
    )

    (
        f["tcp_len_mean"],
        f["tcp_len_std"],
        _,
        f["tcp_len_max"]
    ) = stats4(g["tcp_len"].dropna())

    f["tcp_len_zero_ratio"] = (
        float(
            (g["tcp_len"].dropna() == 0).mean()
        )
        if g["tcp_len"].notna().any()
        else 0.0
    )

    (
        f["tcp_td_mean"],
        f["tcp_td_std"],
        _,
        f["tcp_td_max"]
    ) = stats4(g["tcp_td"].dropna())

    # --------------------------------------------------------
    # MQTT features
    # --------------------------------------------------------

    types = list(
        chain.from_iterable(g["mq_type"])
    )

    f["mqtt_pkt_count"] = int(
        sum(1 for x in g["mq_type"] if x)
    )

    f["mqtt_msg_count"] = len(types)

    f["mqtt_pkt_ratio"] = (
        f["mqtt_pkt_count"] / n
    )

    tc = Counter(types)

    for k, name in MQTT_TYPES.items():

        f[f"mqtt_{name}_cnt"] = tc.get(k, 0)

    f["mqtt_type_entropy"] = entropy_from_counts(
        list(tc.values())
    )

    f["mqtt_type_unique"] = len(tc)

    mlen = list(
        chain.from_iterable(g["mq_len"])
    )

    (
        f["mqtt_len_mean"],
        f["mqtt_len_std"],
        f["mqtt_len_min"],
        f["mqtt_len_max"]
    ) = stats4(mlen)

    msgs = list(
        chain.from_iterable(g["mq_msg"])
    )

    ents = []

    lens = []

    for h in msgs:

        e, ln = byte_entropy(h)

        lens.append(ln)

        if e is not None:
            ents.append(e)

    (
        f["msg_len_mean"],
        f["msg_len_std"],
        f["msg_len_min"],
        f["msg_len_max"]
    ) = stats4(lens)

    f["msg_unique_ratio"] = (
        len(set(msgs)) / len(msgs)
        if msgs else 0.0
    )

    f["msg_entropy_mean"] = (
        float(np.mean(ents))
        if ents else 0.0
    )

    ids = list(
        chain.from_iterable(g["mq_msgid"])
    )

    f["msgid_unique"] = len(set(ids))

    f["msgid_repeat_ratio"] = (
        1 - len(set(ids)) / len(ids)
        if ids else 0.0
    )

    qos = list(
        chain.from_iterable(g["mq_qos"])
    )

    for q in (0, 1, 2):

        f[f"qos{q}_ratio"] = (
            qos.count(q) / len(qos)
            if qos else 0.0
        )

    dup = list(
        chain.from_iterable(g["mq_dup"])
    )

    f["dup_ratio"] = (
        float(np.mean(dup))
        if dup else 0.0
    )

    ret = list(
        chain.from_iterable(g["mq_retain"])
    )

    f["retain_ratio"] = (
        float(np.mean(ret))
        if ret else 0.0
    )

    hdr = list(
        chain.from_iterable(g["mq_hdr"])
    )

    f["hdrflags_unique"] = len(set(hdr))

    cf = list(
        chain.from_iterable(g["mq_conflags"])
    )

    f["conack_session_present_cnt"] = sum(
        1 for v in cf if v & 1
    )

    cv = list(
        chain.from_iterable(g["mq_conval"])
    )

    f["conack_refused_cnt"] = sum(
        1 for v in cv if v != 0
    )

    topics = list(
        chain.from_iterable(g["mq_topic"])
    )

    f["topic_unique"] = len(set(topics))

    # --------------------------------------------------------
    # Payload samples
    # --------------------------------------------------------

    samples = [
        (
            tp,
            bytes.fromhex(
                m.replace(":", "")
            ).decode("utf-8", "replace")[:200]
        )

        for tp, m in zip(
            topics + [""] * len(msgs),
            msgs[:20]
        )

        if _valid_hex(m)
    ]

    return f, samples


def _valid_hex(h):

    try:

        bytes.fromhex(
            h.replace(":", "")
        )

        return True

    except ValueError:
        return False


# ============================================================
# PACKET SEQUENCE
# ============================================================

def packet_seq(g):

    """
    First 32 packets of a window.

    Output shape:
        (32, 6)

    For 1D-CNN / GRU / LSTM baselines.
    """

    g = g.iloc[:SEQ_LEN]

    arr = np.zeros(
        (SEQ_LEN, 6),
        dtype="float32"
    )

    k = len(g)

    iat = np.r_[
        0.0,
        np.diff(g["t"].values)
    ]

    arr[:k, 0] = np.log1p(
        g["size"].fillna(0).values
    )

    arr[:k, 1] = np.log1p(
        iat * 1000
    )

    arr[:k, 2] = np.log1p(
        g["tcp_len"].fillna(0).values
    )

    arr[:k, 3] = np.clip(
        g["tcp_flags"].values,
        0,
        255
    ) / 255.0

    arr[:k, 4] = [
        (x[0] if x else 0) / 14.0
        for x in g["mq_type"]
    ]

    arr[:k, 5] = (
        (g["direction"].values == "out")
        .astype("float32")
        if "direction" in g
        else 1.0
    )

    return arr


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def split_labels(k):

    """
    Chronological 60/20/20 split.

    One window dropped at each boundary.
    """

    a = int(k * 0.6)

    b = int(k * 0.8)

    s = np.full(
        k,
        "train",
        dtype=object
    )

    s[a:b] = "val"

    s[b:] = "test"

    drop = (
        {a - 1, a, b - 1, b}
        if k >= 10
        else set()
    )

    return s, drop


# ============================================================
# PER CAPTURE PROCESSING
# ============================================================

def process_capture(
    path,
    width,
    dev_map,
    attack_map,
    min_pkts
):

    p = load_packets(path)

    stem = path.stem

    parts = []

    # --------------------------------------------------------
    # Device identification
    # --------------------------------------------------------

    if dev_map is not None:

        for mac in dev_map.index:

            o = p[
                p.eth_src == mac
            ].assign(direction="out")

            i = p[
                p.eth_dst == mac
            ].assign(direction="in")

            d = pd.concat(
                [o, i]
            ).sort_values("t")

            if len(d):
                parts.append((mac, d))

    else:

        for mac in p.eth_src.unique():

            if is_unicast(mac):

                parts.append(
                    (
                        mac,
                        p[
                            p.eth_src == mac
                        ].assign(direction="out")
                    )
                )

    # --------------------------------------------------------
    # Attack labeling
    # --------------------------------------------------------

    if stem in attack_map:

        att = 1

        att_label = attack_map[stem]

        src = "attack_labels.csv"

    elif ATTACK_RE.search(stem):

        att = 1

        att_label = "unknown_attack"

        src = "filename (inferred)"

    else:

        att = 0

        att_label = "benign"

        src = "default"

    # --------------------------------------------------------
    # Window generation
    # --------------------------------------------------------

    rows = []

    payload_rows = []

    seqs = []

    for mac, d in parts:

        d = d.reset_index(drop=True)

        if d.empty:
            continue

        t0 = d.t.iloc[0]

        d["w"] = (
            (d.t - t0) // width
        ).astype(int)

        wins = [
            (w, g)
            for w, g in d.groupby("w")
            if len(g) >= min_pkts
        ]

        if not wins:
            continue

        split, drop = split_labels(
            len(wins)
        )

        for idx, (w, g) in enumerate(wins):

            if idx in drop:
                continue

            g = g.reset_index(drop=True)

            feats, samples = window_features(
                g,
                width
            )

            seqs.append(
                packet_seq(g)
            )

            wid = f"{stem}|{mac}|{w}"

            row = {

                "window_id": wid,

                "capture_file": stem,

                "device_mac": mac,

                "device_name": (
                    dev_map.loc[mac, "name"]
                    if dev_map is not None
                    else mac
                ),

                "device_type": (
                    dev_map.loc[mac, "type"]
                    if dev_map is not None
                    else ""
                ),

                "window_start": t0 + w * width,

                "window_idx": idx,

                "split": split[idx],

                "is_attack_capture": att,

                "attack_label": att_label,

                "label_source": src
            }

            row.update(feats)

            rows.append(row)

            payload_rows += [

                {
                    "window_id": wid,
                    "topic": tp,
                    "payload": m
                }

                for tp, m in samples
            ]

    return rows, payload_rows, seqs


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description="Generate window-level IoT dataset from packet CSVs."
    )

    # Default paths added

    ap.add_argument(
        "--raw-dir",
        default=str(RAW_DIR)
    )

    ap.add_argument(
        "--out-dir",
        default=str(OUT_DIR)
    )

    ap.add_argument(
        "--window",
        type=float,
        default=5.0
    )

    ap.add_argument(
        "--min-packets",
        type=int,
        default=1
    )

    ap.add_argument(
        "--device-map"
    )

    ap.add_argument(
        "--attack-map"
    )

    ap.add_argument(
        "--holdout",
        default="",
        help="Comma list of device names or MACs used as unknown devices"
    )

    ap.add_argument(
        "--min-id-windows",
        type=int,
        default=50
    )

    a = ap.parse_args()

    raw_dir = Path(a.raw_dir)

    out_dir = Path(a.out_dir)

    # --------------------------------------------------------
    # Validate input directory
    # --------------------------------------------------------

    if not raw_dir.exists():

        raise SystemExit(
            f"Input directory not found: {raw_dir}"
        )

    files = sorted(
        raw_dir.glob("*.csv")
    )

    if not files:

        raise SystemExit(
            f"No CSV files found in: {raw_dir}"
        )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)

    print("IoT Dataset Generation")

    print("=" * 60)

    print("Input directory :", raw_dir)

    print("Output directory:", out_dir)

    print("CSV files       :", len(files))

    print("Window size     :", a.window, "seconds")

    print("Minimum packets :", a.min_packets)

    print("=" * 60)

    # --------------------------------------------------------
    # Device map
    # --------------------------------------------------------

    dev_map = None

    if a.device_map:

        dev_map = pd.read_csv(
            a.device_map,
            dtype=str
        ).fillna("")

        dev_map["mac"] = (
            dev_map["mac"].str.lower()
        )

        dev_map = dev_map.set_index("mac")

        if "type" not in dev_map:

            dev_map["type"] = ""

    # --------------------------------------------------------
    # Attack map
    # --------------------------------------------------------

    attack_map = {}

    if a.attack_map:

        am = pd.read_csv(
            a.attack_map,
            dtype=str
        )

        attack_map = dict(
            zip(
                am["file"].str.replace(
                    r"\.csv$",
                    "",
                    regex=True
                ),
                am["attack_type"]
            )
        )

    # --------------------------------------------------------
    # Process all CSV files
    # --------------------------------------------------------

    rows = []

    pay = []

    seq_all = []

    for idx, f in enumerate(files, start=1):

        print(
            f"[{idx}/{len(files)}] Processing: {f.name}"
        )

        try:

            r, p, sq = process_capture(
                f,
                a.window,
                dev_map,
                attack_map,
                a.min_packets
            )

            rows += r

            pay += p

            seq_all += sq

            print(
                f"    Windows generated: {len(r)}"
            )

        except Exception as e:

            raise RuntimeError(
                f"Failed processing {f.name}: {e}"
            ) from e

    # --------------------------------------------------------
    # Validate generated dataset
    # --------------------------------------------------------

    if not rows:

        raise SystemExit(
            "No windows produced. Check CSV fields and packet data."
        )

    ds = pd.DataFrame(
        rows
    ).fillna(0)

    # --------------------------------------------------------
    # Holdout devices
    # --------------------------------------------------------

    hold = {
        h.strip().lower()
        for h in a.holdout.split(",")
        if h.strip()
    }

    ds["is_holdout_device"] = ds.apply(

        lambda r: int(
            r.device_mac.lower() in hold
            or str(r.device_name).lower() in hold
        ),

        axis=1
    )

    # --------------------------------------------------------
    # Device identification eligibility
    # --------------------------------------------------------

    normal_counts = (
        ds[
            ds.is_attack_capture == 0
        ]
        .groupby("device_mac")
        .size()
    )

    ok = set(
        normal_counts[
            normal_counts >= a.min_id_windows
        ].index
    )

    ds["use_for_id"] = (
        ds.device_mac.isin(ok)
    ).astype(int)

    # --------------------------------------------------------
    # Save dataset files
    # --------------------------------------------------------

    ds.to_csv(
        out_dir / "dataset_windows.csv",
        index=False
    )

    pd.DataFrame(pay).to_csv(
        out_dir / "payload_samples.csv",
        index=False
    )

    np.save(
        out_dir / "sequences.npy",
        np.stack(seq_all)
    )

    from common import META_COLS

    feat_cols = [
        c for c in ds.columns
        if c not in META_COLS
    ]

    (
        out_dir / "feature_list.txt"
    ).write_text(
        "\n".join(feat_cols),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Dataset summary
    # --------------------------------------------------------

    summ = (
        ds.groupby(
            ["device_name", "split"]
        )
        .size()
        .unstack(fill_value=0)
    )

    summary = (

        f"windows: {len(ds)}  "
        f"features: {len(feat_cols)}\n"

        f"label sources: "
        f"{ds.label_source.value_counts().to_dict()}\n\n"

        f"{summ.to_string()}\n"
    )

    (
        out_dir / "dataset_summary.txt"
    ).write_text(
        summary,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print("DATASET GENERATION COMPLETED")

    print("=" * 60)

    print("Total windows :", len(ds))

    print("Total features:", len(feat_cols))

    print("Device count  :", ds.device_mac.nunique())

    print("Attack windows:", int(ds.is_attack_capture.sum()))

    print("Benign windows:", int((ds.is_attack_capture == 0).sum()))

    print("Output folder :", out_dir)

    print("\nGenerated files:")

    print("1. dataset_windows.csv")

    print("2. payload_samples.csv")

    print("3. sequences.npy")

    print("4. feature_list.txt")

    print("5. dataset_summary.txt")

    print("=" * 60)

    if (
        ds.label_source == "filename (inferred)"
    ).any():

        print(
            "\nWARNING: Some attack labels come only from filenames."
        )

        print(
            "Use --attack-map for reliable attack labels."
        )


if __name__ == "__main__":

    main()
