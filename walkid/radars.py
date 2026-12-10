"""Readers for the two radars' raw recordings (slide 5, "Raw Response"); both return a cube
(frames, rx, chirps, samples).

Our radar (Infineon BGT60TR13C): MATLAB v7.3 (HDF5) files; raw_data has h5py shape (frames, samples, chirps, rx),
real ADC values. File names: walk_<Name>_<speed><NN>_<away|toward>_<YYYYMMDD>_<HHMMSS>.mat (a few are misspelt,
e.g. 'nomral', 'towatd').
Public radar (TI AWR1642, Gambi et al. 2020): adc_Data.mat holds one MATLAB table with 4 complex columns, one per
RX, one row per ADC sample (samples fastest, then chirps, then frames); decoded with mat-io.
"""
import difflib
import re
from pathlib import PurePosixPath

import h5py
import numpy as np

SPEEDS = ("slow", "normal", "fast")
DIRECTIONS = ("away", "toward")
NAME_RE = re.compile(r"walk_(?P<subject>[A-Za-z]+)_(?P<speed>[A-Za-z]+)(?P<trial>\d+)_(?P<direction>[A-Za-z]+)_"
                     r"(?P<date>\d{8})_(?P<time>\d{6})\.mat$")


def parse_team_name(name):
    """File name -> dict(rec_id, subject, speed, trial, direction); misspelt words map to the closest one."""
    g = NAME_RE.search(PurePosixPath(name).name).groupdict()
    subject, trial = g["subject"].capitalize(), int(g["trial"])
    speed = difflib.get_close_matches(g["speed"].lower(), SPEEDS, n=1, cutoff=0.5)[0]
    direction = difflib.get_close_matches(g["direction"].lower(), DIRECTIONS, n=1, cutoff=0.5)[0]
    return dict(rec_id=f"{subject}_{speed}{trial:02d}_{direction}_{g['date']}_{g['time']}", subject=subject,
                speed=speed, trial=trial, direction=direction)


def load_our_cube(path):
    """Our radar's recording -> float32 cube (frames, rx, chirps, samples)."""
    with h5py.File(path, "r") as f:
        raw = f["raw_data"][()]
    return np.ascontiguousarray(raw.astype(np.float32).transpose(0, 3, 2, 1))


def load_public_cube(path, rp):
    """Public radar's adc_Data.mat -> complex64 cube (frames, rx, chirps, samples)."""
    from matio import load_from_mat   # pip install mat-io (needed only for the public data)
    table = next(v for v in load_from_mat(str(path)).values() if hasattr(v, "columns"))
    adc = np.stack([np.asarray(table[c]).reshape(-1) for c in table.columns], axis=1).astype(np.complex64)
    S, C = rp.samples_per_chirp, rp.chirps_per_frame
    F = len(adc) // (S * C)
    return adc[:F * S * C].reshape(F, C, S, -1).transpose(0, 3, 1, 2)
