"""Per-device-type autoencoder bank, numpy inference (shared by 04_behaviour.py and the gateway)."""
import numpy as np
from common import mlp_forward


def tkey(t):
    return t if t else "all"


class AEBank:
    """One autoencoder per device type, numpy inference."""

    def __init__(self, md, meta):
        self.meta = meta
        self.w = {t: np.load(md / f"ae_{t}.npz") for t in meta}

    def errors(self, X, types):
        """returns (score, per_feature_error) per row; score = mean squared error in standardized space."""
        X = np.asarray(X, dtype="float32")
        score = np.zeros(len(X))
        perf = np.zeros_like(X)
        types = np.array([tkey(t) if tkey(t) in self.w else "all" for t in types])
        for t in np.unique(types):
            m = types == t
            w = self.w[t]
            z = (X[m] - w["mean"]) / w["std"]
            e = (mlp_forward(w, z) - z) ** 2
            perf[m], score[m] = e, e.mean(1)
        return score, perf
