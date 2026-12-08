"""Action policy + (simulated) enforcement + runtime JSON store.
Policy from the model overview: rate_limit runs automatically; quarantine / revoke / enroll need admin approval.
Enforcement on the gateway is SIMULATED here (commands are logged, not executed): see ENFORCE_HINTS."""
import json
import os
import threading
import time
from pathlib import Path
import numpy as np

POLICY = {"monitor": "auto", "rate_limit": "auto", "quarantine": "approval", "revoke": "approval", "enroll": "approval"}
ENFORCE_HINTS = {
    "rate_limit": "nft add rule inet iot ratelimit ether saddr {mac} limit rate over {rate}/second drop",
    "quarantine": "nft add rule inet iot forward ether saddr {mac} drop   # or move port to quarantine VLAN",
    "revoke": "remove {mac} from registry + mosquitto ACL/credentials",
    "enroll": "add prototype of {mac} to registry.json",
    "monitor": "increase logging for {mac}",
}
_lock = threading.RLock()


def jload(path, default):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def jsave(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, p)


def propose(incident, runtime, out_dir):
    """Create an action record from an incident; execute immediately when policy is 'auto'."""
    act = incident["proposed_action"]
    typ = act.get("type", "monitor")
    if typ not in POLICY:                           # never trust the LLM to invent powers
        typ = "monitor"
    with _lock:
        acts = jload(f"{runtime}/actions.json", [])
        rec = {"id": f"ACT{len(acts) + 1:04d}", "alert_id": incident["alert_id"], "type": typ, "target_mac": act.get("target_mac", ""),
               "params": act.get("params", {}), "policy": POLICY[typ], "status": "pending", "created": time.time(),
               "rationale": incident.get("rationale", "")}
        acts.append(rec)
        jsave(f"{runtime}/actions.json", acts)
    if POLICY[typ] == "auto":
        rec = decide(rec["id"], True, runtime, out_dir, who="auto-policy") or rec
    return rec


def decide(action_id, approve, runtime, out_dir, who="admin", note="", params_update=None):
    with _lock:
        acts = jload(f"{runtime}/actions.json", [])
        rec = next((a for a in acts if a["id"] == action_id), None)
        if rec is None or rec["status"] != "pending":
            return None
        rec.update(decided=time.time(), decided_by=who, note=note)
        if params_update:
            rec["params"] = {**rec["params"], **params_update}
        if not approve:
            rec["status"] = "rejected"
        else:
            rec["result"] = execute(rec, runtime, out_dir)
            rec["status"] = "executed"
        jsave(f"{runtime}/actions.json", acts)
        return rec


def execute(rec, runtime, out_dir):
    typ, mac = rec["type"], rec["target_mac"]
    hint = ENFORCE_HINTS[typ].format(mac=mac, rate=rec["params"].get("rate", 5))
    result = {"simulated_command": hint}
    reg_path = Path(out_dir) / "models" / "registry.json"
    if typ == "revoke" and reg_path.exists():
        reg = json.loads(reg_path.read_text())
        gone = [n for n, d in reg["devices"].items() if d["mac"] == mac]
        for n in gone:
            reg["devices"].pop(n)
        reg_path.write_text(json.dumps(reg))
        result["removed_from_registry"] = gone
    if typ == "enroll":
        prob = Path(runtime) / "probation" / f"{mac.replace(':', '')}.npy"
        if prob.exists():
            from fingerprint import Registry
            reg = Registry(reg_path)
            name = rec["params"].get("name") or f"new-{mac[-5:].replace(':', '')}"
            reg.enroll(name, mac, rec["params"].get("type", ""), np.load(prob), source="admin-approved probation")
            reg.save()
            result["enrolled_as"] = name
        else:
            result["warning"] = "no probation embeddings found"
    return result
