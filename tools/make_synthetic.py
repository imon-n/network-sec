"""SYNTHETIC test traffic in the exact tshark column layout. Only for smoke-testing the code,
never for thesis results. Usage: python tools/make_synthetic.py --out raw_syn"""
import argparse, csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import TSHARK_FIELDS

SRV = "aa:bb:cc:00:00:99"
# name, mac, type, mean gap (s), payload bytes, qos, tcp window, topic
DEVICES = [
    ("plug1", "aa:bb:cc:00:00:01", "plug", 2.0, 14, 0, 512, "home/plug1"),
    ("plug2", "aa:bb:cc:00:00:02", "plug", 2.3, 18, 0, 640, "home/plug2"),
    ("cam1", "aa:bb:cc:00:00:03", "camera", 0.35, 300, 1, 2048, "home/cam1"),
    ("sensor1", "aa:bb:cc:00:00:04", "sensor", 5.0, 8, 1, 1024, "home/sensor1"),
    ("sensor2", "aa:bb:cc:00:00:05", "sensor", 4.0, 10, 1, 1100, "home/sensor2"),
    ("thermo", "aa:bb:cc:00:00:06", "sensor", 6.5, 22, 1, 900, "home/thermo"),   # used as holdout
]
ATTACKS = {"plug1": "flood", "sensor1": "bruteforce", "cam1": "replay"}


def row(t, src, dst, win, size, tcplen, flags="0x00000018", m=None):
    r = dict.fromkeys(TSHARK_FIELDS, "")
    r.update({"frame.time_epoch": f"{t:.6f}", "frame.len": str(size), "eth.src": src, "eth.dst": dst,
              "ip.src": "10.0.0.5", "ip.dst": "10.0.0.1", "ip.proto": "6", "ip.ttl": "64",
              "tcp.srcport": "50000", "tcp.dstport": "1883", "tcp.flags": flags, "tcp.len": str(tcplen),
              "tcp.time_delta": "0.01", "tcp.window_size_value": str(win)})
    if m:
        r.update(m)
    return r


def pub(topic, n, qos, rng, dup=0, msgid=None):
    payload = bytes(rng.integers(32, 120, n).tolist()).hex()
    d = {"mqtt.msgtype": "3", "mqtt.hdrflags": "0x%02x" % (0x30 | (qos << 1) | (dup << 3)), "mqtt.len": str(n + len(topic) + 4),
         "mqtt.msg": payload, "mqtt.qos": str(qos), "mqtt.dupflag": "True" if dup else "False", "mqtt.retain": "False", "mqtt.topic": topic}
    if msgid is not None:
        d["mqtt.msgid"] = str(msgid)
    return d


def gen_normal(rng, spec, dur, t0):
    name, mac, typ, gap, pl, qos, win, topic = spec
    rows, t, mid = [], t0, 1
    rows.append(row(t, mac, SRV, win, 90, 40, m={"mqtt.msgtype": "1", "mqtt.hdrflags": "0x10", "mqtt.len": "30"}))
    rows.append(row(t + .02, SRV, mac, win, 70, 4, m={"mqtt.msgtype": "2", "mqtt.hdrflags": "0x20", "mqtt.len": "2", "mqtt.conack.flags": "0x00", "mqtt.conack.val": "0"}))
    while t < t0 + dur:
        t += rng.exponential(gap)
        n = max(1, int(rng.normal(pl, pl * 0.1)))
        rows.append(row(t, mac, SRV, win, 66 + n + 20, n + 20, m=pub(topic, n, qos, rng, msgid=mid if qos else None)))
        if qos:
            rows.append(row(t + .01, SRV, mac, win, 70, 4, m={"mqtt.msgtype": "4", "mqtt.hdrflags": "0x40", "mqtt.len": "2", "mqtt.msgid": str(mid)}))
            mid += 1
        if rng.random() < 0.1:
            rows.append(row(t + .5, mac, SRV, win, 66, 2, m={"mqtt.msgtype": "12", "mqtt.hdrflags": "0xc0", "mqtt.len": "0"}))
    return rows


def gen_attack(rng, spec, kind, dur, t0):
    name, mac, typ, gap, pl, qos, win, topic = spec
    rows, t = [], t0
    while t < t0 + dur:
        if kind == "flood":
            t += rng.exponential(gap / 25)
            n = max(1, int(rng.normal(pl, 3)))
            rows.append(row(t, mac, SRV, win, 66 + n + 20, n + 20, m=pub(topic, n, 0, rng)))
        elif kind == "bruteforce":
            t += rng.exponential(0.15)
            rows.append(row(t, mac, SRV, win, 100, 46, flags="0x00000002", m={"mqtt.msgtype": "1", "mqtt.hdrflags": "0x10", "mqtt.len": "40"}))
            rows.append(row(t + .01, SRV, mac, win, 70, 4, m={"mqtt.msgtype": "2", "mqtt.hdrflags": "0x20", "mqtt.len": "2", "mqtt.conack.flags": "0x00", "mqtt.conack.val": "5"}))
        else:  # replay: same msgid, dup flag, same payload
            t += rng.exponential(gap / 4)
            rows.append(row(t, mac, SRV, win, 66 + pl + 20, pl + 20, m={**pub(topic, pl, 1, rng, dup=1, msgid=int(rng.integers(1, 4))), "mqtt.msg": "ab" * pl}))
    return rows


def write(path, rows):
    rows.sort(key=lambda r: float(r["frame.time_epoch"]))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, TSHARK_FIELDS, quoting=csv.QUOTE_ALL)
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="raw_syn"); ap.add_argument("--dur", type=float, default=900)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(7)
    t0 = 1.7e9
    for k, spec in enumerate(DEVICES):
        write(f"{a.out}/{spec[0]}_normal.csv", gen_normal(rng, spec, a.dur, t0 + k * 5000))
        if spec[0] in ATTACKS:
            write(f"{a.out}/{spec[0]}_attack_{ATTACKS[spec[0]]}.csv", gen_attack(rng, spec, ATTACKS[spec[0]], a.dur / 2, t0 + k * 5000 + 2000))
    with open(f"{a.out}/devices.csv", "w") as f:
        f.write("mac,name,type\n" + "\n".join(f"{d[1]},{d[0]},{d[2]}" for d in DEVICES) + "\n")
    with open(f"{a.out}/attack_labels.csv", "w") as f:
        f.write("file,attack_type\n" + "\n".join(f"{k}_attack_{v},{v}" for k, v in ATTACKS.items()) + "\n")
    print("synthetic data in", a.out)
