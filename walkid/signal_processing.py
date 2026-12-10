"""Signal processing (slides 5-6): radar cube -> micro-Doppler spectrogram on a common physical grid
-> motion check (walker present?) -> one-stride windows.

Chain: range FFT -> clutter removal -> walker range tracking + range gate -> Doppler FFT over the chirps of each
       frame -> velocity in m/s with the radar's own wavelength -> sum over RX and gated range bins
       -> resample to the common (time, velocity) grid -> motion check -> 1.28-s windows in [0, 1].
Because Doppler is converted to m/s with each radar's wavelength and both are resampled onto one grid, the
60 GHz and 77 GHz radars produce windows on the same axes (slide 11).
"""
import numpy as np
from scipy.signal import medfilt

from .config import common_grid, window_frames

EPS = 1e-12


# ---------------------------------------------------------------- radar cube -> spectrogram
def range_fft(cube, rp):
    """FFT over the samples of each chirp (DC removed, Hann window). Returns complex64 (F, RX, C, R)."""
    x = np.asarray(cube)
    if rp.complex_samples:
        x = x.astype(np.complex64, copy=False)
        if rp.conjugate_iq:
            x = np.conj(x)
    x = x - x.mean(axis=-1, keepdims=True)
    w = np.hanning(x.shape[-1]).astype(np.float32)
    fft = np.fft.fft if rp.complex_samples else np.fft.rfft
    return fft(x * w, axis=-1).astype(np.complex64)


def track_walker(X, rp, proc):
    """Walker range bin per frame (strongest bin inside the search window, median-filtered) and the range-time
    power (F, R)."""
    power = (np.abs(X) ** 2).sum(axis=(1, 2))
    r = rp.range_axis_m[:power.shape[1]]
    valid = (r >= proc["range_min_m"]) & (r <= proc["range_max_m"])
    track = np.where(valid[None, :], power, -np.inf).argmax(axis=1).astype(float)
    track = medfilt(track, proc["track_median_frames"])
    return track.round().astype(int), power


def doppler_spectrogram(X, track_bins, rp, proc):
    """Doppler power per frame, summed over RX and the range bins within +-gate of the walker.
    Returns (spec (F, C) linear power, velocity axis (C,) m/s), velocity ascending."""
    F, RX, C, R = X.shape
    half = int(round(proc["gate_half_width_m"] / rp.range_bin_m))
    win = np.hanning(C).astype(np.float32)[None, :, None]  # over chirps
    spec = np.zeros((F, C), np.float32)
    for f in range(F):
        lo, hi = max(0, track_bins[f] - half), min(R, track_bins[f] + half + 1)
        d = np.fft.fftshift(np.fft.fft(X[f, :, :, lo:hi] * win, axis=1), axes=1)  # (RX, C, gate)
        spec[f] = (np.abs(d) ** 2).sum(axis=(0, 2))
    v = rp.velocity_axis_mps
    order = np.argsort(v)
    v, spec = v[order], spec[:, order]
    spec[:, np.abs(v) < proc["notch_mps"]] = 0.0           # residual static clutter
    return spec, v


def resample_to_grid(spec, v_axis, frame_period, common):
    """(F, C) on the radar's own axes -> (T, V) on the common grid (velocity first, then time)."""
    v_grid, dt = common_grid(common)
    t_src = np.arange(spec.shape[0]) * frame_period
    t_dst = np.arange(0.0, t_src[-1] + 1e-9, dt)
    sv = np.stack([np.interp(v_grid, v_axis, row, left=0.0, right=0.0) for row in spec])
    return np.stack([np.interp(t_dst, t_src, sv[:, j]) for j in range(sv.shape[1])], axis=1).astype(np.float32)


def cube_to_spectrogram(cube, rp, common, block=50):
    """Full chain for one recording. Returns (spectrogram (T, V) linear power on the common grid,
    walker range per frame (m), range-time power (F, R))."""
    proc = common["processing"]
    # keep only the range bins up to the search window + gate
    n_keep = min(rp.n_range_bins,
                 int(np.ceil((proc["range_max_m"] + proc["gate_half_width_m"] + rp.range_bin_m) / rp.range_bin_m)) + 1)
    X = np.concatenate([range_fft(cube[i:i + block], rp)[..., :n_keep] for i in range(0, len(cube), block)])
    X = X - X.mean(axis=2, keepdims=True)                   # clutter removal: mean over the chirps of each frame
    track_bins, power = track_walker(X, rp, proc)
    spec, v_axis = doppler_spectrogram(X, track_bins, rp, proc)
    return resample_to_grid(spec, v_axis, rp.frame_period_s, common), track_bins * rp.range_bin_m, power


# ---------------------------------------------------------------- motion check and windows
def _runs(mask):
    """[(start, stop)] of consecutive True runs."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.flatnonzero(np.diff(m.astype(int)))
    return list(zip(d[::2], d[1::2]))


def presence_snr_db(spec_lin, v_grid, common):
    """Per-frame walking-band SNR in dB: power at |v| >= band_mps relative to what noise alone would give.
    Noise level per velocity bin = median over frames of the per-frame median over bins (the walker occupies a
    minority of bins, so this estimates noise even while the walker is in view)."""
    band = np.abs(v_grid) >= float(common["presence"]["band_mps"])
    valid = np.abs(v_grid) >= float(common["processing"]["notch_mps"])
    noise_bin = np.median(np.median(spec_lin[:, valid], axis=1)) + EPS
    return 10 * np.log10(spec_lin[:, band].sum(axis=1) / (band.sum() * noise_bin) + EPS)


def clean_mask(mask, min_run, max_gap):
    """Fill gaps shorter than max_gap frames, then drop runs shorter than min_run frames."""
    m = np.asarray(mask, bool).copy()
    for a, b in _runs(~m):
        if 0 < a and b < len(m) and b - a <= max_gap:
            m[a:b] = True
    for a, b in _runs(m):
        if b - a < min_run:
            m[a:b] = False
    return m


def presence_mask(spec_lin, common, extra_mask=None):
    """Motion check: per-frame walker-present mask on the common time grid. extra_mask is AND-ed in
    (our radar: the range-time-map check)."""
    v_grid, dt = common_grid(common)
    pr = common["presence"]
    m = presence_snr_db(spec_lin, v_grid, common) > float(pr["threshold_db"])
    if extra_mask is not None:
        m &= extra_mask
    return clean_mask(m, int(round(pr["min_run_s"] / dt)), int(round(pr["max_gap_s"] / dt)))


def make_windows(spec_lin, common, presence):
    """Cut the (T, V) spectrogram into 1.28-s windows (hop 0.16 s) where the walker is present in >= 90 % of the
    frames. Walks toward the radar are mirrored in velocity; each window is in dB relative to its maximum,
    clipped at -40 dB and scaled to [0, 1]. Returns (windows (n, V, L) float16, start frame of each window)."""
    L, H = window_frames(common)
    floor = float(common["spectrogram"]["db_floor"])
    v_grid, _ = common_grid(common)
    starts, wins = [], []
    for s in range(0, spec_lin.shape[0] - L + 1, H):
        if presence[s:s + L].mean() < float(common["window"]["min_present_fraction"]):
            continue
        seg = spec_lin[s:s + L]
        if (seg * v_grid[None, :]).sum() < 0:              # walking toward the radar: mirror v -> -v
            seg = seg[:, ::-1]
        db = 10 * np.log10(seg + EPS)
        db = np.clip(db - db.max(), floor, 0.0)
        wins.append(((db - floor) / -floor).T)             # (V, L)
        starts.append(s)
    if not wins:                                           # walker never in view for a whole window
        return np.zeros((0, spec_lin.shape[1], L), np.float16), np.zeros(0, int)
    return np.stack(wins).astype(np.float16), np.array(starts)
