# """Step 0: pcap -> packet-level CSV using tshark (fresh export).

# Usage:
#   python 00_export_pcap.py --pcap-dir path/to/pcaps --out-dir raw_csv
#   python 00_export_pcap.py --pcap-dir pcaps --out-dir raw_csv --mqtt-ports 1883 8883 1884
# Note: port 8883 is TLS, so MQTT fields stay empty there unless you have decrypted traffic.
# """
# import argparse, shutil, subprocess, sys
# from pathlib import Path
# from common import TSHARK_FIELDS


# def export_one(tshark, pcap, out_csv, mqtt_ports):
#     cmd = [tshark, "-r", str(pcap), "-2",                  # two-pass: reliable tcp.time_delta
#            "-o", "tcp.calculate_timestamps:TRUE",               # needed for tcp.time_delta (pref name in Wireshark 4.x)
#            "-T", "fields",
#            "-E", "header=y", "-E", "separator=,", "-E", "quote=d",
#            "-E", "occurrence=a", "-E", "aggregator=;"]     # several MQTT msgs per TCP segment
#     for p in mqtt_ports:
#         cmd += ["-d", f"tcp.port=={p},mqtt"]
#     for f in TSHARK_FIELDS:
#         cmd += ["-e", f]
#     with open(out_csv, "w", encoding="utf-8", newline="") as fh:
#         r = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, text=True)
#     if r.returncode != 0:
#         print(f"  tshark warning/error on {pcap.name}: {r.stderr.strip()[:300]}")
#     return r.returncode


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--pcap-dir", required=True)
#     ap.add_argument("--out-dir", default="raw_csv")
#     ap.add_argument("--tshark", default=shutil.which("tshark") or "tshark")
#     ap.add_argument("--mqtt-ports", type=int, nargs="*", default=[1883])
#     a = ap.parse_args()

#     if not shutil.which(a.tshark):
#         sys.exit("tshark not found. Install Wireshark (Windows: tick 'TShark') and add it to PATH, "
#                  "or pass --tshark \"C:\\Program Files\\Wireshark\\tshark.exe\"")
#     out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
#     pcaps = sorted([*Path(a.pcap_dir).rglob("*.pcap"), *Path(a.pcap_dir).rglob("*.pcapng")])
#     if not pcaps:
#         sys.exit("no .pcap/.pcapng files found")
#     for p in pcaps:
#         dst = out / (p.stem + ".csv")
#         print(f"exporting {p.name} -> {dst.name}")
#         export_one(a.tshark, p, dst, a.mqtt_ports)
#     print("done:", len(pcaps), "files")


# if __name__ == "__main__":
#     main()






"""Step 0: PCAP -> packet-level CSV using tshark (fresh export)."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from common import TSHARK_FIELDS


# ================= DIRECTORY PATHS =================

BASE_DIR = Path(__file__).resolve().parent

PCAP_DIR = BASE_DIR / "ThesisData" / "indiv_pcap_dir"
OUT_DIR = BASE_DIR / "ThesisData" / "csv_mqtt_tcp_files"


def export_one(tshark, pcap, out_csv, mqtt_ports):

    cmd = [
        tshark,
        "-r", str(pcap),
        "-2",
        "-o", "tcp.calculate_timestamps:TRUE",
        "-T", "fields",
        "-E", "header=y",
        "-E", "separator=,",
        "-E", "quote=d",
        "-E", "occurrence=a",
        "-E", "aggregator=;"
    ]

    # Decode specified TCP ports as MQTT
    for p in mqtt_ports:
        cmd += ["-d", f"tcp.port=={p},mqtt"]

    # Export required fields
    for f in TSHARK_FIELDS:
        cmd += ["-e", f]

    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        r = subprocess.run(
            cmd,
            stdout=fh,
            stderr=subprocess.PIPE,
            text=True
        )

    if r.returncode != 0:
        print(f"  tshark warning/error on {pcap.name}: {r.stderr.strip()[:300]}")

    return r.returncode


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--pcap-dir", default=str(PCAP_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument(
        "--tshark",
        default=shutil.which("tshark") or "tshark"
    )
    ap.add_argument(
        "--mqtt-ports",
        type=int,
        nargs="*",
        default=[1883]
    )

    a = ap.parse_args()

    if not shutil.which(a.tshark):
        sys.exit(
            "tshark not found. Install Wireshark (Windows: tick 'TShark') "
            "and add it to PATH, or pass --tshark "
            '"C:\\Program Files\\Wireshark\\tshark.exe"'
        )

    pcap_dir = Path(a.pcap_dir)
    out_dir = Path(a.out_dir)

    if not pcap_dir.exists():
        sys.exit(f"PCAP directory not found: {pcap_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    pcaps = sorted([
        *pcap_dir.rglob("*.pcap"),
        *pcap_dir.rglob("*.pcapng")
    ])

    if not pcaps:
        sys.exit("No .pcap/.pcapng files found")

    print(f"Input directory : {pcap_dir}")
    print(f"Output directory: {out_dir}")
    print(f"Total PCAP files: {len(pcaps)}")
    print("-" * 50)

    for p in pcaps:

        dst = out_dir / (p.stem + ".csv")

        print(f"Exporting {p.name} -> {dst.name}")

        export_one(
            a.tshark,
            p,
            dst,
            a.mqtt_ports
        )

    print("-" * 50)
    print("Done:", len(pcaps), "files")


if __name__ == "__main__":
    main()
