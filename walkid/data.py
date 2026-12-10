"""Motion check and stride windows for training and evaluation (slide 6).

Our radar: the archive of scripts/1_preprocess_ours.py holds each recording's spectrogram and a small range-time
map. A 40-ms frame counts as walking when the walking-band power is > 10 dB above the noise AND the range-time map
shows a return there; 1.28-s windows are kept where the walker is present for >= 90 % of the window.
Public radar: one spectrogram per walk (scripts/2_preprocess_public.py), the same motion check on the spectrogram;
every window keeps the walk it came from (its class for the self-supervised pretraining).
"""
import json
from pathlib import Path

import numpy as np

from . import signal_processing as sp


def rtm_presence(rtm_db, n_frames, common, step):
    """Range-time-map check per frame: max over range > median of the map + rtm_threshold_db."""
    r = rtm_db.astype(np.float32)
    ok = r.max(axis=1) - np.median(r) > float(common["presence"]["rtm_threshold_db"])
    return np.repeat(ok, step)[:n_frames]


def recording_presence(z, i, common):
    """(spectrogram (T, V) linear power, walker-present mask (T,)) of recording i of the archive z."""
    so, ro = z["spec_offsets"], z["rtm_offsets"]
    spec = 10 ** (z["spec_db"][so[i]:so[i + 1]].astype(np.float32) / 10)
    step = int(round(float(z["rtm_dt_s"]) / float(z["dt_s"])))
    rmask = rtm_presence(z["rtm_db"][ro[i]:ro[i + 1]], len(spec), common, step)
    return spec, sp.presence_mask(spec, common, extra_mask=rmask)


def load_our_windows(path, common):
    """Stride windows of all our recordings (recordings without a whole window are left out).
    Returns dict X (n, V, L) float32, and rec, subject, speed, direction, trial per window."""
    z = np.load(path)
    out = {k: [] for k in ("X", "rec", "subject", "speed", "direction", "trial")}
    for i, m in enumerate(json.loads(str(z["meta_json"]))):
        spec, pres = recording_presence(z, i, common)
        wins, _ = sp.make_windows(spec, common, presence=pres)
        if len(wins) == 0:
            continue
        out["X"].append(wins.astype(np.float32))
        for k, v in (("rec", m["rec_id"]), ("subject", m["subject"]), ("speed", m["speed"]),
                     ("direction", m["direction"]), ("trial", m["trial"])):
            out[k] += [v] * len(wins)
    return {k: (np.concatenate(v) if k == "X" else np.array(v)) for k, v in out.items()}


def public_walk_windows(public_dir, common):
    """Stride windows of every public walk. Returns (X (n, V, L) float32, walk id of each window)."""
    X, walks = [], []
    for f in sorted(Path(public_dir).glob("*.npz")):
        spec = 10 ** (np.load(f)["spec_db"].astype(np.float32) / 10)
        wins, _ = sp.make_windows(spec, common, presence=sp.presence_mask(spec, common))
        if len(wins):
            X.append(wins)
            walks += [f.stem] * len(wins)
    return np.concatenate(X).astype(np.float32), np.asarray(walks)
