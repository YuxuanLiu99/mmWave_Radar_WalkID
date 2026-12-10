"""Configs and radar parameters: range and velocity axes in physical units for each radar (slides 5, 11)."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

C = 299_792_458.0
ROOT = Path(__file__).resolve().parents[1]


def load_configs(radar_cfg_path):
    """(radar config, common config with the radar's processing overrides applied)."""
    with open(radar_cfg_path) as f:
        radar = yaml.safe_load(f)
    with open(ROOT / "configs" / "common.yaml") as f:
        common = yaml.safe_load(f)
    common["processing"].update(radar.get("processing", {}))
    return radar, common


@dataclass
class RadarParams:
    sample_rate_hz: float
    samples_per_chirp: int
    chirps_per_frame: int
    chirp_repetition_time_s: float
    frame_period_s: float
    num_rx: int
    complex_samples: bool
    bandwidth_hz: float         # bandwidth swept during the ADC sampling window
    center_frequency_hz: float  # carrier at the middle of the sampling window
    conjugate_iq: bool

    @property
    def wavelength_m(self):
        return C / self.center_frequency_hz

    @property
    def range_bin_m(self):
        return C / (2.0 * self.bandwidth_hz)

    @property
    def n_range_bins(self):
        n = self.samples_per_chirp
        return n if self.complex_samples else n // 2 + 1

    @property
    def range_axis_m(self):
        return np.arange(self.n_range_bins) * self.range_bin_m

    @property
    def velocity_axis_mps(self):
        """Doppler bins -> radial velocity with this radar's own wavelength (positive = moving away)."""
        fd = np.fft.fftshift(np.fft.fftfreq(self.chirps_per_frame, d=self.chirp_repetition_time_s))
        return fd * self.wavelength_m / 2.0


def radar_params(r):
    """RadarParams from the `radar:` section of a config."""
    fs = float(r["sample_rate_hz"])
    n = int(r["samples_per_chirp"])
    t_sample = n / fs
    if "end_frequency_hz" in r:    # our radar: the sweep spans the ADC sampling window
        f0, f1 = float(r["start_frequency_hz"]), float(r["end_frequency_hz"])
        bw = abs(f1 - f0)
        fc = 0.5 * (f0 + f1)
    else:                          # public radar (TI): start frequency + slope + ADC start time
        slope = float(r["slope_hz_per_s"])
        f0 = float(r["start_frequency_hz"])
        bw = slope * t_sample
        fc = f0 + slope * (float(r["adc_start_time_s"]) + 0.5 * t_sample)
    return RadarParams(
        sample_rate_hz=fs,
        samples_per_chirp=n,
        chirps_per_frame=int(r["chirps_per_frame"]),
        chirp_repetition_time_s=float(r["chirp_repetition_time_s"]),
        frame_period_s=float(r["frame_period_s"]),
        num_rx=int(r["num_rx"]),
        complex_samples=bool(r["complex_samples"]),
        bandwidth_hz=bw,
        center_frequency_hz=fc,
        conjugate_iq=bool(r["conjugate_iq"]),
    )


def common_grid(common):
    """Common velocity axis (m/s) and time step (s)."""
    g = common["grid"]
    v = np.linspace(-g["v_max_mps"], g["v_max_mps"], int(g["n_velocity"]))
    return v, float(g["dt_s"])


def window_frames(common):
    """Window length and hop in frames of the common grid."""
    dt = float(common["grid"]["dt_s"])
    w = common["window"]
    return int(round(w["length_s"] / dt)), int(round(w["hop_s"] / dt))
