"""Step 4 (slides 7, 9, 10, 11) - fine-tuning on the members, enrollment and verification.

  python scripts/4_evaluate.py --archive data/ours/team_spectrograms.npz \\
      --public_encoders results/public_pretrain --out results/evaluation --seeds 0   # then seeds 1 and 2
  python scripts/4_evaluate.py --out results/evaluation --summarize_only

Protocol:
  - our recordings are split into 2 folds (balanced over person x speed x direction); encoders are trained on one
    fold and evaluated on the other, then the folds swap;
  - per evaluation fold, 8 random draws: per person 2 test walks and k = 1, 3 or 5 enrollment walks (slide 10);
  - for target person P every test walk claims "I am P": genuine = P's test walks, impostors = the others';
    one decision = one walk (mean of its window scores, slide 7); the scores of the 8 draws are pooled and one
    EER is computed per (seed, fold, target, method, k); reported: mean over folds and targets, then over seeds.
Methods (names as in the result files):
  known_pubfull   WalkID, enrolled member: public pretraining -> identity training on all 4 people (slide 9)
  template        template matching on hand-crafted Doppler + cadence features, no training (slide 9)
  frozen_pubfull  newcomer: public pretraining -> identity training on the 3 other people (slide 10)
  known, frozen   the same two without public pretraining (slide 11)
Also: EER from one 1.28-s window per walk (slide 9) and the time per decision (slide 9).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from walkid.config import ROOT, common_grid, load_configs  # noqa: E402
from walkid.data import load_our_windows  # noqa: E402
from walkid.training import train_encoder  # noqa: E402
from walkid.verify import PrototypeMatcher, TemplateMatcher, eer  # noqa: E402

EPOCHS = 20
FOLDS = (0, 1)
DRAWS = 8
N_TEST = 2
KS = (1, 3, 5)
ARMS = ("template", "known", "known_pubfull", "frozen", "frozen_pubfull")
DURATIONS = {"1 window (1.28 s)": 1, "whole pass": None}


def make_folds(d, seed):
    """Recording -> fold 0/1, alternating within each person x speed x direction cell (random order)."""
    rng = np.random.default_rng(seed)
    recs = sorted(set(d["rec"]))
    info = {r: (d["subject"][d["rec"] == r][0], d["speed"][d["rec"] == r][0], d["direction"][d["rec"] == r][0])
            for r in recs}
    cells = {}
    for r, c in info.items():
        cells.setdefault(c, []).append(r)
    fold, start = {}, 0
    for c in sorted(cells):
        rs = [cells[c][i] for i in rng.permutation(len(cells[c]))]
        for i, r in enumerate(rs):
            fold[r] = (i + start) % 2
        start += len(rs)
    return np.array([fold[r] for r in d["rec"]])


def window_scores(matcher, feats, d, enroll_recs, probe_recs, subjects):
    """Enroll every person from their enrollment walks; list over probe walks of (n_windows, n_people) scores."""
    models = [matcher.enroll(feats[np.isin(d["rec"], enroll_recs[s])]) for s in subjects]
    return [matcher.score(models, feats[d["rec"] == r]) for r in probe_recs]


def rec_scores(wscores, m=None):
    """One score per walk and person: mean over the walk's windows (or over its first m windows)."""
    return np.stack([(w if m is None else w[:m]).mean(axis=0) for w in wscores])


def ms_per_decision(enc, d):
    """Median time to embed one walk's windows and score them against 4 prototypes (CPU)."""
    mt = PrototypeMatcher(enc)
    protos = [np.ones(enc.proj.out_features, np.float32) / np.sqrt(enc.proj.out_features)] * 4
    times = []
    for r in sorted(set(d["rec"])):
        t0 = time.perf_counter()
        mt.score(protos, mt.features(d["X"][d["rec"] == r])).mean(axis=0)
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))


def run_seed(d, subjects, seed, public_encoders, out, dt):
    tmpl = TemplateMatcher(dt)
    tmpl_feats = tmpl.features(d["X"])
    pub_state = torch.load(Path(public_encoders) / f"public_encoder_seed{seed}.pt", map_location="cpu",
                           weights_only=True)
    fold = make_folds(d, seed)
    rows, dur_rows, pooled_k3, latency = [], [], {}, None
    for f in FOLDS:
        ev, tr = fold == f, fold != f
        enc = {}
        for arm, init in (("known", None), ("known_pubfull", pub_state)):           # enrolled members
            enc[(arm, None)] = train_encoder(d["X"][tr], d["subject"][tr], epochs=EPOCHS, seed=seed + f,
                                             init_state=init)
        for h in subjects:                                                          # newcomer h: never seen
            m = tr & (d["subject"] != h)
            for arm, init in (("frozen", None), ("frozen_pubfull", pub_state)):
                enc[(arm, h)] = train_encoder(d["X"][m], d["subject"][m], epochs=EPOCHS, seed=seed + f,
                                              init_state=init)
        print(f"seed {seed} fold {f}: encoders trained", flush=True)
        if latency is None:
            latency = ms_per_decision(enc[("known_pubfull", None)], d)
        feats = {key: PrototypeMatcher(e).features(d["X"]) for key, e in enc.items()}
        recs = {s: sorted(set(d["rec"][ev & (d["subject"] == s)])) for s in subjects}
        rng = np.random.default_rng(1000 * seed + 10 * f + 7)
        pooled = {}
        for draw in range(DRAWS):
            test, order = {}, {}
            for s in subjects:
                p = [recs[s][i] for i in rng.permutation(len(recs[s]))]
                test[s], order[s] = p[:N_TEST], p[N_TEST:]
            probe = [r for s in subjects for r in test[s]]
            truth = np.array([s for s in subjects for _ in test[s]])
            for k in KS:
                enr = {s: order[s][:k] for s in subjects}          # nested: the k = 1 walk is in k = 3 and 5
                cache = {}
                for j, h in enumerate(subjects):                   # claims "I am h"
                    for arm in ARMS:
                        key = (arm, None if arm in ("template", "known", "known_pubfull") else h)
                        if key not in cache:
                            if arm == "template":
                                cache[key] = window_scores(tmpl, tmpl_feats, d, enr, probe, subjects)
                            else:
                                cache[key] = window_scores(PrototypeMatcher(enc[key]), feats[key], d, enr, probe,
                                                           subjects)
                        for dname, mwin in (DURATIONS.items() if k == 3 else [("whole pass", None)]):
                            S = rec_scores(cache[key], mwin)
                            g = pooled.setdefault((arm, h, k, dname), dict(gen=[], imp=[]))
                            g["gen"] += list(S[truth == h, j])
                            g["imp"] += list(S[truth != h, j])
        for (arm, h, k, dname), g in pooled.items():
            row = dict(seed=seed, fold=f, method=arm, target=h, k=k, eer=eer(g["gen"], g["imp"])[0])
            if dname == "whole pass":
                rows.append(row)
            if k == 3:
                dur_rows.append(dict(row, duration=dname))
                if dname == "whole pass":
                    pk = pooled_k3.setdefault(arm, dict(gen=[], imp=[]))
                    pk["gen"] += g["gen"]
                    pk["imp"] += g["imp"]
    pd.DataFrame(rows).to_csv(out / f"groups_seed{seed}.csv", index=False)
    pd.DataFrame(dur_rows).to_csv(out / f"duration_seed{seed}.csv", index=False)
    # k = 3 scores for slide 7: per method, fold-major and target-minor, 16 genuine / 48 impostor per group
    np.savez(out / f"scores_k3_seed{seed}.npz",
             **{f"{arm}_{kind}": np.asarray(v[kind], np.float32) for arm, v in pooled_k3.items() for kind in v})
    (out / f"latency_seed{seed}.json").write_text(json.dumps(dict(ms_per_decision=latency), indent=2))


def summarize(out):
    groups = pd.concat([pd.read_csv(p) for p in sorted(out.glob("groups_seed*.csv"))])
    per_seed = groups.groupby(["method", "k", "seed"]).eer.mean().reset_index()
    summary = per_seed.groupby(["method", "k"]).eer.agg(eer="mean", eer_sd="std").reset_index()
    k3 = per_seed[per_seed.k == 3].pivot(index="seed", columns="method", values="eer")
    gain = pd.DataFrame({"member": k3.known - k3.known_pubfull, "newcomer": k3.frozen - k3.frozen_pubfull})
    dur = pd.concat([pd.read_csv(p) for p in sorted(out.glob("duration_seed*.csv"))])
    dur = dur.groupby(["method", "duration", "seed"]).eer.mean().reset_index()
    dur = dur.groupby(["method", "duration"]).eer.agg(eer="mean", eer_sd="std").reset_index()
    ms = [json.loads(p.read_text())["ms_per_decision"] for p in sorted(out.glob("latency_seed*.json"))]
    summary.to_csv(out / "summary.csv", index=False)
    gain.to_csv(out / "public_gain.csv")
    dur.to_csv(out / "duration.csv", index=False)
    md = ["# WalkID evaluation", "", "## EER (lower is better; mean and sd over seeds 0-2)", "",
          summary.to_markdown(index=False, floatfmt=".3f"), "",
          "## Gain from public pretraining at k = 3 (EER without - with, per seed)", "",
          gain.to_markdown(floatfmt=".3f"), "", "## One window vs the whole pass (k = 3)", "",
          dur.to_markdown(index=False, floatfmt=".3f"), "",
          "## Time per decision (median, per seed): " + ", ".join(f"{x:.1f} ms" for x in ms), ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", help="team_spectrograms.npz from step 1")
    ap.add_argument("--public_encoders", help="output folder of step 3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--summarize_only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.summarize_only:
        _, common = load_configs(ROOT / "configs" / "our_radar.yaml")
        d = load_our_windows(a.archive, common)
        subjects = sorted(set(d["subject"]))
        for seed in a.seeds:
            run_seed(d, subjects, seed, a.public_encoders, out, common_grid(common)[1])
    summarize(out)


if __name__ == "__main__":
    main()
