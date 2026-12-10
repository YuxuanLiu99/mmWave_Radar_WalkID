"""Step 1 (slide 5) - our radar: raw recordings -> one spectrogram archive.

  python scripts/1_preprocess_ours.py --zip walk_pilot_data.zip --out data/ours/team_spectrograms.npz

The zip holds the team's BGT60TR13C recordings (collected by our teammates, not included). Per recording:
range FFT -> clutter removal -> walker tracking + range gate -> Doppler FFT per 40-ms frame -> m/s with this
radar's wavelength on the common grid (-5..+5 m/s, 128 bins). The archive keeps each recording's spectrogram (dB)
and a small range-time map (for the motion check); stride windows are cut from it at load time (walkid/data.py).
"""
import argparse
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from walkid import signal_processing as sp  # noqa: E402
from walkid.config import ROOT, common_grid, load_configs, radar_params  # noqa: E402
from walkid.radars import load_our_cube, parse_team_name  # noqa: E402

RTM_T_DOWN, RTM_R_DOWN = 4, 2   # range-time map: averaged over 4 frames (160 ms) x 2 range bins


def range_time_map_db(power):
    F = (power.shape[0] // RTM_T_DOWN) * RTM_T_DOWN
    R = (power.shape[1] // RTM_R_DOWN) * RTM_R_DOWN
    rtm = power[:F, :R].reshape(F // RTM_T_DOWN, RTM_T_DOWN, R // RTM_R_DOWN, RTM_R_DOWN).mean(axis=(1, 3))
    return (10 * np.log10(rtm + sp.EPS)).astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    radar_cfg, common = load_configs(ROOT / "configs" / "our_radar.yaml")
    rp = radar_params(radar_cfg["radar"])
    recs = []
    with zipfile.ZipFile(a.zip) as zf, tempfile.TemporaryDirectory() as tmp:
        for member in sorted(n for n in zf.namelist() if n.endswith(".mat")):
            path = zf.extract(member, tmp)
            spec, _, power = sp.cube_to_spectrogram(load_our_cube(path), rp, common)
            os.remove(path)
            meta = parse_team_name(member)
            recs.append((meta, (10 * np.log10(spec + sp.EPS)).astype(np.float16), range_time_map_db(power)))
            print("[ok]", meta["rec_id"], flush=True)
    recs.sort(key=lambda r: r[0]["rec_id"])
    offsets = lambda arrs: np.concatenate([[0], np.cumsum([len(x) for x in arrs])])  # noqa: E731
    specs, rtms = [r[1] for r in recs], [r[2] for r in recs]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, spec_db=np.concatenate(specs), spec_offsets=offsets(specs),
                        rtm_db=np.concatenate(rtms), rtm_offsets=offsets(rtms),
                        dt_s=np.float32(common_grid(common)[1]), rtm_dt_s=np.float32(rp.frame_period_s * RTM_T_DOWN),
                        meta_json=np.array(json.dumps([r[0] for r in recs])))
    print(f"wrote {a.out}: {len(recs)} recordings")


if __name__ == "__main__":
    main()
