
"""
STEP 5 (C08) - MUD PROFILE + SIGNATURE VERIFICATION

Simulates a device vendor:

1. Builds a MUD profile from benign training windows.
2. Signs each MUD profile using vendor private key.
3. Verifies signatures during probation.
4. Tests five scenarios:

   Scenario 1: Genuine package + own traffic
   Scenario 2: Tampered package
   Scenario 3: Forged signature
   Scenario 4: Genuine package + wrong device traffic
   Scenario 5: Held-out device enrollment

Run:
    python .\05_mud_verify.py
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

import mud
from common import load_dataset, save_json


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "ThesisData" / "dataset_output"


# ============================================================
# WINDOWS-SAFE FILENAME
# ============================================================

def safe_filename(name):
    """
    Convert device name or MAC address into a Windows-safe filename.

    Example:
        00:02:75:f6:e3:cb
        becomes
        00_02_75_f6_e3_cb
    """

    name = str(name).strip()

    # Replace Windows-invalid filename characters.
    name = re.sub(r'[<>:"/\\|?*]', "_", name)

    # Remove trailing spaces and dots.
    name = name.rstrip(" .")

    if not name:
        name = "unknown_device"

    return name


# ============================================================
# BENIGN WINDOW SELECTION
# ============================================================

def get_benign_mask(data):
    """
    Identify benign windows using attack_label first.
    Fallback to is_attack_capture only if necessary.
    """

    if "attack_label" in data.columns:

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

        if mask.any():
            return mask

    if "is_attack_capture" in data.columns:

        flag = pd.to_numeric(
            data["is_attack_capture"],
            errors="coerce",
        )

        mask = flag.eq(0)

        if mask.any():
            return mask

    raise RuntimeError(
        "No benign windows found. "
        "Check attack_label and is_attack_capture."
    )


# ============================================================
# MUD PROFILE BUILDER
# ============================================================

def build_for(name, typ, data):
    """
    Build a MUD profile using benign training windows.
    """

    required = [
        "pkt_rate",
        "uniq_dst_port",
    ]

    for col in required:

        if col not in data.columns:
            raise ValueError(
                f"Required feature missing: {col}"
            )

    if data.empty:
        raise ValueError(
            f"Cannot build MUD profile for {name}: "
            "training data is empty."
        )

    ports = []

    for port in [80, 443, 53, 1883, 8883, 123]:

        col = f"port_{port}_ratio"

        if col not in data.columns:
            continue

        if pd.to_numeric(
            data[col],
            errors="coerce"
        ).mean() > 0.02:

            ports.append(port)

    max_pkt_rate = float(
        data["pkt_rate"].quantile(0.99) * 1.5 + 0.1
    )

    max_dst_ports = int(
        data["uniq_dst_port"].quantile(0.99) * 1.5 + 1
    )

    return mud.build_mud(
        str(name),
        str(typ) if pd.notna(typ) else "device",
        ports,
        max_pkt_rate,
        max_dst_ports,
    )


# ============================================================
# SCENARIO RUNNER
# ============================================================

def run_scenario(case, name, raw, sig, traffic, public_key):
    """
    Verify package signature and check traffic.
    """

    signature_valid = mud.verify(
        raw,
        sig,
        public_key,
    )

    if signature_valid:

        profile = json.loads(raw)

        check = mud.check_traffic(
            profile,
            traffic,
        )

    else:

        check = {
            "violation_rate": None,
            "reasons": {},
            "n_windows": len(traffic),
        }

    violation_rate = (
        check["violation_rate"]
        if check["violation_rate"] is not None
        else 1.0
    )

    decision = mud.decide(
        signature_valid,
        violation_rate,
    )

    return {
        "case": case,
        "device": str(name),
        "signature_valid": bool(signature_valid),
        **check,
        "decision": decision,
    }


# ============================================================
# SAVE PROFILE AND SIGNATURE
# ============================================================

def save_profile_files(
    mud_dir,
    name,
    raw,
    signature,
):
    """
    Save profile and signature using a Windows-safe filename.

    Original device name is not modified.
    """

    file_stem = safe_filename(name)

    profile_path = mud_dir / f"{file_stem}.json"
    signature_path = mud_dir / f"{file_stem}.sig"

    profile_path.write_bytes(raw)
    signature_path.write_bytes(signature)

    return {
        "profile": profile_path,
        "signature": signature_path,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Step 5 - MUD Verification"
    )

    parser.add_argument(
        "--out-dir",
        default=str(OUT_DIR),
        help="Dataset output directory",
    )

    parser.add_argument(
        "--probation-windows",
        type=int,
        default=24,
        help="Number of windows used for probation",
    )

    args = parser.parse_args()

    out = Path(args.out_dir)

    dataset_path = out / "dataset_windows.csv"

    if not dataset_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    if args.probation_windows < 1:

        raise ValueError(
            "--probation-windows must be at least 1."
        )

    md = out / "mud"

    md.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n========================================")
    print(" STEP 5 - C08 MUD VERIFICATION")
    print("========================================")

    print(f"Dataset directory : {out}")
    print(f"MUD directory     : {md}")

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    print("\n[1/6] Loading dataset...")

    df, _ = load_dataset(out)

    print(f"Total windows: {len(df)}")

    # Check required metadata columns.
    required_columns = [
        "device_name",
        "device_type",
        "device_mac",
        "split",
        "window_idx",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required dataset columns: {missing}"
        )

    # --------------------------------------------------------
    # IDENTIFY BENIGN WINDOWS
    # --------------------------------------------------------

    print("\n[2/6] Selecting benign windows...")

    benign_mask = get_benign_mask(df)

    benign = df[benign_mask].copy()

    print(f"Benign windows: {len(benign)}")

    if benign.empty:

        raise RuntimeError(
            "No benign windows available."
        )

    # --------------------------------------------------------
    # GENERATE CRYPTOGRAPHIC KEYS
    # --------------------------------------------------------

    print("\n[3/6] Generating vendor and attacker keys...")

    vendor = mud.make_key()

    attacker = mud.make_key()

    public_key = mud.public_pem(vendor)

    (md / "vendor_pub.pem").write_bytes(
        public_key
    )

    print("Vendor public key saved.")

    # --------------------------------------------------------
    # BUILD PROFILES FROM KNOWN DEVICES
    # --------------------------------------------------------

    print("\n[4/6] Building MUD profiles...")

    profiles = {}

    profile_files = {}

    index = {}

    for name, device_data in benign.groupby("device_name"):

        train_data = device_data[
            device_data["split"] == "train"
        ].copy()

        if len(train_data) < 5:

            print(
                f"Skipping {name}: "
                f"only {len(train_data)} training windows."
            )

            continue

        device_type = device_data["device_type"].iloc[0]

        profile = build_for(
            name,
            device_type,
            train_data,
        )

        raw = mud.dumps(profile)

        signature = mud.sign(
            raw,
            vendor,
        )

        # Save using Windows-safe filename.
        saved_files = save_profile_files(
            md,
            name,
            raw,
            signature,
        )

        profile_files[name] = saved_files

        profiles[name] = (
            profile,
            raw,
        )

        # Keep original MAC address in the index.
        mac = device_data["device_mac"].iloc[0]

        index[str(mac)] = str(name)

        print(
            f"Created profile: {name} "
            f"({len(train_data)} training windows)"
        )

        print(
            f"  File: {saved_files['profile'].name}"
        )

    if not profiles:

        raise RuntimeError(
            "No known-device MUD profiles were created. "
            "Check device_name, split and benign training data."
        )

    # --------------------------------------------------------
    # RUN SCENARIOS 1-4
    # --------------------------------------------------------

    print("\n[5/6] Running verification scenarios...")

    rows = []

    names = list(profiles)

    n = args.probation_windows

    for name in names:

        profile, raw = profiles[name]

        # Read the signature using the saved safe filename.
        signature = profile_files[name]["signature"].read_bytes()

        # Own device probation traffic.
        own = benign[
            (benign["device_name"] == name)
            & (benign["split"] != "train")
        ].sort_values(
            "window_idx"
        ).head(n)

        # Scenario 1: Genuine package + own traffic.
        rows.append(
            run_scenario(
                "1 genuine package + own traffic",
                name,
                raw,
                signature,
                own,
                public_key,
            )
        )

        # Scenario 2: Tampered package.
        tampered = raw + b" "

        rows.append(
            run_scenario(
                "2 tampered package",
                name,
                tampered,
                signature,
                own,
                public_key,
            )
        )

        # Scenario 3: Forged signature.
        forged_signature = mud.sign(
            raw,
            attacker,
        )

        rows.append(
            run_scenario(
                "3 forged signature",
                name,
                raw,
                forged_signature,
                own,
                public_key,
            )
        )

        # Scenario 4: Genuine package + another device's traffic.
        other_devices = [
            x for x in names
            if x != name
            and profiles[x][0]["x-limits"]
            != profile["x-limits"]
        ]

        if other_devices:

            other_name = other_devices[0]

            wrong = benign[
                (benign["device_name"] == other_name)
                & (benign["split"] != "train")
            ].sort_values(
                "window_idx"
            ).head(n)

            rows.append(
                run_scenario(
                    f"4 genuine package + traffic of {other_name}",
                    name,
                    raw,
                    signature,
                    wrong,
                    public_key,
                )
            )

    # --------------------------------------------------------
    # SCENARIO 5: HELD-OUT DEVICE ENROLLMENT
    # --------------------------------------------------------

    print("\nRunning held-out device enrollment...")

    if "is_holdout_device" in df.columns:

        holdout_flag = pd.to_numeric(
            df["is_holdout_device"],
            errors="coerce",
        ).eq(1)

        holdout = df[
            holdout_flag
            & get_benign_mask(df)
        ].copy()

    else:

        holdout = df.iloc[0:0].copy()

    for name, device_data in holdout.groupby("device_name"):

        device_data = device_data.sort_values(
            "window_idx"
        )

        train_data = device_data[
            device_data["split"] == "train"
        ].copy()

        if len(train_data) < 5:

            print(
                f"Skipping held-out {name}: "
                f"only {len(train_data)} enrollment windows."
            )

            continue

        device_type = device_data["device_type"].iloc[0]

        profile = build_for(
            name,
            device_type,
            train_data,
        )

        raw = mud.dumps(profile)

        signature = mud.sign(
            raw,
            vendor,
        )

        # Save using Windows-safe filename.
        saved_files = save_profile_files(
            md,
            name,
            raw,
            signature,
        )

        profile_files[name] = saved_files

        mac = device_data["device_mac"].iloc[0]

        index[str(mac)] = str(name)

        # Probation windows are selected separately from enrollment.
        probation = device_data[
            device_data["split"] != "train"
        ].head(n)

        rows.append(
            run_scenario(
                "5 held-out device enrollment (probation traffic)",
                name,
                raw,
                signature,
                probation,
                public_key,
            )
        )

        print(
            f"Enrolled held-out device: {name}"
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    print("\n[6/6] Saving results...")

    save_json(
        index,
        md / "index.json",
    )

    results_df = pd.DataFrame(rows)

    results_df.to_csv(
        out / "mud_results.csv",
        index=False,
    )

    save_json(
        rows,
        out / "mud_results.json",
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n========================================")
    print(" STEP 5 COMPLETED")
    print("========================================")

    print(f"MUD directory : {md}")

    print(
        f"CSV results   : "
        f"{out / 'mud_results.csv'}"
    )

    print(
        f"JSON results  : "
        f"{out / 'mud_results.json'}"
    )

    print("\nDecision summary:")

    if not results_df.empty:

        print(
            results_df.groupby(
                "case"
            )["decision"].value_counts().unstack(
                fill_value=0
            )
        )

    else:

        print("No verification scenarios were generated.")

    print("\nMUD profile files:")

    for name, files in profile_files.items():

        print(
            f"  {name} -> "
            f"{files['profile'].name}"
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
