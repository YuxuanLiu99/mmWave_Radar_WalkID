"""Step 2 (slides 5, 11) - public radar: raw recordings -> one spectrogram per walk, on the same grid as ours.

  python scripts/2_preprocess_public.py --raw_dir <gambi2020> --out data/public

Public dataset: Gambi et al., "Millimeter wave radar data of people walking", Data in Brief 31 (2020) 105996
(TI AWR1642, 77 GHz; not included), laid out as <raw_dir>/<Activity>/<n>/adc_Data.mat, one walk each.
The same processing as for our radar, with this radar's own parameters (configs/public_radar.yaml): Doppler is
converted to m/s with the 77-GHz wavelength and resampled onto the same -5..+5 m/s x 40 ms grid, so both radars
end up on one physical scale. Output: <out>/<Activity>__<n>.npz with the spectrogram (dB).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from walkid import signal_processing as sp  # noqa: E402
from walkid.config import ROOT, load_configs, radar_params  # noqa: E402
from walkid.radars import load_public_cube  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    radar_cfg, common = load_configs(ROOT / "configs" / "public_radar.yaml")
    rp = radar_params(radar_cfg["radar"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(a.raw_dir).glob("*/*/adc_Data.mat")):
        walk_id = f"{path.parent.parent.name}__{path.parent.name}"
        spec, _, _ = sp.cube_to_spectrogram(load_public_cube(path, rp), rp, common)
        np.savez_compressed(out / f"{walk_id}.npz", spec_db=(10 * np.log10(spec + sp.EPS)).astype(np.float16))
        print("[ok]", walk_id, flush=True)


if __name__ == "__main__":
    main()
