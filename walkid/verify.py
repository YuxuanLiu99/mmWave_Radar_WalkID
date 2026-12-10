"""Verification (slides 7 and 9).

Enroll: the prototype of person P is the mean signature of P's k enrollment walks.
Verify:  a query walk claiming to be P is scored by the cosine similarity of its windows to P's prototype
         (mean over the walk's windows) and accepted if the score reaches the threshold.
Errors:  FRR = share of genuine walks rejected, FAR = share of impostor walks accepted;
         EER = the error rate where FAR = FRR (lower is better, 0.5 is guessing).

Both methods have the same interface, so they are scored on exactly the same walks:
    features(X) -> per-window features;  enroll(F) -> identity model;  score(models, F) -> (n, identities).
"""
import numpy as np

from .encoder import embed


class PrototypeMatcher:
    """WalkID: frozen encoder; prototype = mean of the enrollment signatures (re-normalised); cosine score."""

    def __init__(self, encoder):
        self.encoder = encoder

    def features(self, X):
        return embed(self.encoder, X)

    def enroll(self, F):
        p = F.mean(axis=0)
        return p / (np.linalg.norm(p) + 1e-12)

    def score(self, models, F):
        return F @ np.stack(models).T


class TemplateMatcher:
    """Baseline without learning: normalised cross-correlation between hand-crafted micro-Doppler templates.

    Template of a window (adjacent velocity bins pooled in pairs) = [mean Doppler (speed) profile] +
    [log cadence-velocity diagram (stepping rhythm, 0.4-5 Hz)]; each part is z-normalised.
    Identity score = max over that identity's enrollment templates."""

    def __init__(self, dt_s, max_cadence_hz=5.0):
        self.dt, self.fmax = dt_s, max_cadence_hz

    def features(self, X):
        X = np.asarray(X, np.float32)
        N, V, L = X.shape
        X = X[:, :V // 2 * 2].reshape(N, V // 2, 2, L).mean(axis=2)
        prof = X.mean(axis=2)                                              # (N, V/2)
        spec = np.abs(np.fft.rfft(X - X.mean(axis=2, keepdims=True), axis=2))
        f = np.fft.rfftfreq(L, d=self.dt)
        cvd = np.log1p(spec[:, :, (f > 0) & (f <= self.fmax)]).reshape(N, -1)
        # each part scaled to unit norm, so the dot product = mean of the two parts' NCC (in [-1, 1])
        return np.concatenate([_z(prof) / np.sqrt(prof.shape[1]), _z(cvd) / np.sqrt(cvd.shape[1])],
                              axis=1) / np.sqrt(2.0)

    def enroll(self, F):
        return F

    def score(self, models, F):
        return np.stack([(F @ m.T).max(axis=1) for m in models], axis=1)


def _z(a):
    a = a - a.mean(axis=1, keepdims=True)
    return a / (a.std(axis=1, keepdims=True) + 1e-8)


def roc(genuine, impostor):
    """Thresholds (descending), FAR and FRR at every distinct score."""
    g, i = np.asarray(genuine, float), np.asarray(impostor, float)
    thr = np.unique(np.concatenate([g, i, [np.inf]]))[::-1]
    far = 1.0 - np.searchsorted(np.sort(i), thr, side="left") / len(i)  # impostor >= threshold: accepted
    frr = np.searchsorted(np.sort(g), thr, side="left") / len(g)        # genuine < threshold: rejected
    return thr, far, frr


def eer(genuine, impostor):
    """Equal error rate and the threshold where FAR and FRR cross."""
    thr, far, frr = roc(genuine, impostor)
    j = int(np.argmin(np.abs(far - frr)))
    t = thr[j] if np.isfinite(thr[j]) else thr[j + 1]
    return float((far[j] + frr[j]) / 2), float(t)
