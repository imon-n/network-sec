"""Run the whole pipeline:  python run_all.py --raw-dir raw_csv --device-map devices.csv --attack-map attack_labels.csv --holdout "thermo"
Smoke test on fake data:   python run_all.py --synthetic
Steps: 01 dataset -> 02 feature selection -> 09 Optuna -> 03 identity -> 04 behaviour -> 05 MUD -> 07 baselines
       -> 08 distillation -> 10 statistics -> gateway replay -> 06 agent.   (pcap export 00 and Suricata 07b are run separately)"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)}")
    r = subprocess.run([sys.executable, str(HERE / script), *args])
    if r.returncode:
        sys.exit(f"{script} failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir")
    ap.add_argument("--device-map")
    ap.add_argument("--attack-map")
    ap.add_argument("--holdout", default="")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--runtime", default="runtime")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--stat-runs", type=int, default=8)
    ap.add_argument("--probation-windows", type=int, default=24)
    ap.add_argument("--synthetic", action="store_true", help="generate fake tshark-style data and run everything on it")
    ap.add_argument("--agent-backend", default="rules", choices=["rules", "openai"])
    a, extra = ap.parse_known_args()
    if a.synthetic:
        syn = Path("synthetic_data")
        run("tools/make_synthetic.py", "--out", str(syn / "raw"))
        (syn / "raw" / "devices.csv").replace(syn / "devices.csv")
        (syn / "raw" / "attack_labels.csv").replace(syn / "attack_labels.csv")
        a.raw_dir, a.device_map, a.attack_map, a.holdout = str(syn / "raw"), str(syn / "devices.csv"), str(syn / "attack_labels.csv"), "thermo"
        a.trials, a.stat_runs, a.probation_windows = 4, 6, 12
    if not a.raw_dir:
        sys.exit("--raw-dir is required (or use --synthetic)")
    o = a.out_dir
    ds = ["--raw-dir", a.raw_dir, "--out-dir", o]
    for flag, v in [("--device-map", a.device_map), ("--attack-map", a.attack_map), ("--holdout", a.holdout)]:
        if v:
            ds += [flag, v]
    run("01_make_dataset.py", *ds)
    run("02_feature_selection.py", "--out-dir", o)
    run("09_tune.py", "--out-dir", o, "--trials", str(a.trials))
    run("03_identity.py", "--out-dir", o)
    run("04_behaviour.py", "--out-dir", o)
    run("05_mud_verify.py", "--out-dir", o)
    run("07_baselines.py", "--out-dir", o)
    run("08_distill.py", "--out-dir", o)
    run("10_stats.py", "--out-dir", o, "--runs", str(a.stat_runs))
    run("gateway_replay.py", "--out-dir", o, "--runtime", a.runtime, "--reset", "--probation-windows", str(a.probation_windows))
    run("06_agent.py", "--out-dir", o, "--runtime", a.runtime, "--backend", a.agent_backend)
    print(f"\nAll done. Results in {o}/, runtime state in {a.runtime}/.\nStart the admin panel:  python admin_panel.py --out-dir {o} --runtime {a.runtime}")


if __name__ == "__main__":
    main()
