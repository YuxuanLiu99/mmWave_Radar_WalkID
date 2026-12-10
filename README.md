# mmWave_Radar_WalkID

WalkID is a millimeter-wave radar prototype for hands-free identity verification at shared indoor entrances. It
tracks walking motion, suppresses stationary clutter, and converts radar reflections into time–velocity
spectrograms. A ResNet-18 encoder maps 1.28-second stride windows to 128-dimensional gait signatures. The
encoder is pretrained on a public radar gait dataset and fine-tuned on labeled local recordings. For verification,
WalkID compares a new walk with the claimed person's prototype, which is built from a few enrollment walks,
and accepts the claim when the cosine similarity reaches a threshold. The prototype was evaluated offline on
prerecorded walks.

The [MATLAB scripts](data_collection/) handle radar acquisition and diagnostic plots. The [Python pipeline](scripts/)
handles signal processing, model training, and offline verification.

## Hardware and recording setup

The pilot used a fixed Infineon BGT60TR13C radar along an 8 m indoor walking path. Recordings cover
walking toward and away from the radar at slow, normal, and fast speeds.

| Acquisition parameter | WalkID pilot |
|---|---|
| Radar | Infineon BGT60TR13C |
| Frequency | 60 GHz class, 59.0–62.6 GHz sweep |
| Nominal sweep bandwidth | 3.6 GHz |
| Channels | 1 TX, 3 RX |
| ADC sample rate | 2 MS/s |
| Samples per chirp | 256 |
| Chirp repetition time | 200 µs |
| Chirps per frame | 128 |
| Frame period | 40 ms |
| Nominal recording length | 400 frames (16 s) |

The preprocessing pipeline uses a velocity grid from −5 to +5 m/s with 128 bins and a 40 ms time step.
[WalkID radar configuration](configs/our_radar.yaml)

The MATLAB scripts in [`data_collection/`](data_collection/) collect recordings and visualize range–time and
time–velocity maps. The collection script uses the Windows MATLAB interface of the Infineon Radar SDK.
Set the `INFINEON_RADAR_SDK_ROOT` environment variable to the SDK directory before running it.
Recordings are written to `data/raw/` by default. Set `WALKID_RECORDINGS_DIR` to use a different output directory.

## Pipeline

| Step | Code | What it does |
|---|---|---|
| 1 | `scripts/1_preprocess_ours.py` | Range FFT → clutter removal → walker tracking with a ±0.6 m range gate → Doppler FFT → velocity on the common grid |
| 2 | `scripts/2_preprocess_public.py` | Process public recordings with their radar's own wavelength and align them to the same velocity grid |
| Shared | `walkid/data.py` | Check walking-band power and create 1.28-second windows with the walker present in at least 90% of frames |
| Shared | `walkid/encoder.py` | Map one-channel input through ResNet-18 to a 128-dimensional, L2-normalized gait signature |
| 3 | `scripts/3_pretrain_public.py` | Pretrain on public recordings for 30 epochs, treating each walk as its own class |
| 4 | `scripts/4_evaluate.py` | Fine-tune for 20 epochs. Evaluate verification error, enrollment size, pretraining, and decision time against a template-matching baseline |
| 5 | `scripts/5_make_figures.py` | Plot detected walking segments, example decisions, and windows from both radars |

Shared modules: `walkid/signal_processing.py` (radar processing), `walkid/radars.py` (reading both radars' files),
`walkid/config.py` + `configs/*.yaml` (radar parameters and the common grid), `walkid/training.py` (training
recipe), `walkid/verify.py` (prototype matching, template matching, EER).

## Data inputs

- **WalkID pilot** — four participants, three walking speeds, and both walking directions. With authorized
  recordings, put the MATLAB files into `data/raw/walk_pilot_data.zip`. The reader expects names in the form
  `walk_PERSON_normal01_toward_YYYYMMDD_HHMMSS.mat`.
- **Public radar gait dataset** — Gambi et al. (2020), *Millimeter wave radar data of people walking*.
  Download [part 1](https://zenodo.org/records/3824534) and [part 2](https://zenodo.org/records/3897234) from
  Zenodo and extract the files under `data/raw/gambi2020/<Activity>/<n>/adc_Data.mat`.

## Run the offline pipeline

The Python pipeline runs on a CPU. These commands use the dataset locations above and write results locally.

```bash
python -m pip install -r requirements.txt
python scripts/1_preprocess_ours.py --zip data/raw/walk_pilot_data.zip --out data/ours/team_spectrograms.npz
python scripts/2_preprocess_public.py --raw_dir data/raw/gambi2020 --out data/public
python scripts/3_pretrain_public.py --public data/public --out results/public_pretrain
python scripts/4_evaluate.py --archive data/ours/team_spectrograms.npz \
    --public_encoders results/public_pretrain --out results/evaluation
python scripts/5_make_figures.py --archive data/ours/team_spectrograms.npz --public data/public \
    --evaluation results/evaluation --out results/figures
```

## Pilot evaluation

In an offline pilot with four participants and three enrollment walks per identity, WalkID achieved a mean
equal error rate (EER) of **19.3%** for enrolled participants, compared with **46.1%** for template matching.

## License

The code is released under the [MIT License](LICENSE).
