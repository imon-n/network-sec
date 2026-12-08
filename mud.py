"""Manufacturer Usage Description (RFC 8520) helpers - simplified.

Real MUD files are signed with CMS/PKCS#7 (detached .p7s) by the manufacturer. Here the signature is a
detached RSA-PSS/SHA-256 signature over the exact file bytes, which tests the same logic (genuine /
tampered / forged) with the `cryptography` package. For production use `openssl cms -verify`.
`x-limits` is NOT part of RFC 8520; it is a project extension for rate / fan-out limits.
"""
import json
import time
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from common import PORTS_OF_INTEREST


def make_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def public_pem(key):
    return key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)


def build_mud(name, dev_type, ports, max_pkt_rate, max_dst_ports, vendor="vendor.example"):
    aces = [{"name": f"tcp-{p}", "matches": {"ipv4": {"protocol": 6}, "tcp": {"destination-port": {"operator": "eq", "port": p}}},
             "actions": {"forwarding": "accept"}} for p in sorted(ports)]
    return {"ietf-mud:mud": {"mud-version": 1, "mud-url": f"https://{vendor}/mud/{name}.json", "last-update": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(0)),
                              "cache-validity": 48, "is-supported": True, "systeminfo": f"{name} ({dev_type})",
                              "from-device-policy": {"access-lists": {"access-list": [{"name": f"{name}-from"}]}}},
            "ietf-access-control-list:acls": {"acl": [{"name": f"{name}-from", "type": "ipv4-acl-type", "aces": {"ace": aces}}]},
            "x-limits": {"max_pkt_rate": max_pkt_rate, "max_unique_dst_ports": max_dst_ports}}


def dumps(mud):
    return json.dumps(mud, sort_keys=True, indent=1).encode()


def sign(data: bytes, key):
    return key.sign(data, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH), hashes.SHA256())


def verify(data: bytes, sig: bytes, pub_pem: bytes):
    try:
        serialization.load_pem_public_key(pub_pem).verify(
            sig, data, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH), hashes.SHA256())
        return True
    except (InvalidSignature, ValueError):
        return False


def allowed_ports(mud):
    ports = set()
    for acl in mud["ietf-access-control-list:acls"]["acl"]:
        for ace in acl["aces"]["ace"]:
            p = ace["matches"].get("tcp", {}).get("destination-port", {}).get("port")
            if p is not None:
                ports.add(int(p))
    return ports


def check_traffic(mud, win, port_tol=0.02):
    """win: DataFrame of probation windows. Returns violation rate + reasons (outbound ports only judged
    for the six monitored ports, plus rate and fan-out limits)."""
    allowed, lim = allowed_ports(mud), mud["x-limits"]
    viol, reasons = [], {}
    for _, r in win.iterrows():
        why = [f"port {p}" for p in PORTS_OF_INTEREST if p not in allowed and r.get(f"port_{p}_ratio", 0) > port_tol]
        if r["pkt_rate"] > lim["max_pkt_rate"]:
            why.append("rate")
        if r["uniq_dst_port"] > lim["max_unique_dst_ports"]:
            why.append("fan-out")
        viol.append(bool(why))
        for w in why:
            reasons[w] = reasons.get(w, 0) + 1
    return {"violation_rate": float(sum(viol) / max(len(viol), 1)), "reasons": reasons, "n_windows": len(win)}


def decide(sig_ok, violation_rate, accept_below=0.10, reject_above=0.50):
    if not sig_ok:
        return "reject"
    if violation_rate <= accept_below:
        return "accept"
    return "reject" if violation_rate >= reject_above else "ask_admin"
