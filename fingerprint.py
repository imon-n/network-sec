"""Numpy-only L1 helpers used by 03_identity.py and the gateway (no torch needed on the Raspberry Pi)."""
import json
from pathlib import Path
import numpy as np
from common import mlp_forward


class FingerprintModel:
    """Contrastive encoder (small MLP) exported as npz: features -> L2-normalised fingerprint."""

    def __init__(self, path):
        self.w = np.load(path)
        self.mean, self.std = self.w["mean"], self.w["std"]

    def embed(self, X):
        z = mlp_forward(self.w, (np.asarray(X, dtype="float32") - self.mean) / self.std)
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)


class Registry:
    """Device registry: prototype (mean fingerprint) per device + shared precision matrix for Mahalanobis."""

    def __init__(self, path):
        self.path = Path(path)
        d = json.loads(self.path.read_text())
        self.meta = d
        self.P = np.array(d["precision"], dtype="float64")
        self.devices = d["devices"]
        self.names = list(self.devices)
        self.protos = np.array([self.devices[n]["prototype"] for n in self.names], dtype="float64")
        self.tau = d["tau"]

    def distances(self, Z):
        """(n, n_devices) Mahalanobis distances."""
        Z = np.asarray(Z, dtype="float64")
        out = np.empty((len(Z), len(self.names)))
        for j, mu in enumerate(self.protos):
            diff = Z - mu
            out[:, j] = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, self.P, diff), 0))
        return out

    def score(self, Z):
        D = self.distances(Z)
        j = D.argmin(1)
        return D.min(1), [self.names[i] for i in j]

    def enroll(self, name, mac, dev_type, Z, source="probation"):
        proto = np.asarray(Z, dtype="float64").mean(0)
        proto /= max(np.linalg.norm(proto), 1e-9)
        self.devices[name] = {"mac": mac, "type": dev_type, "prototype": proto.tolist(),
                              "n_windows": int(len(Z)), "source": source}
        self.names = list(self.devices)
        self.protos = np.array([self.devices[n]["prototype"] for n in self.names])

    def save(self, path=None):
        self.meta["devices"] = self.devices
        Path(path or self.path).write_text(json.dumps(self.meta))
