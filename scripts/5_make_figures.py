"""Step 5 - the figures in the slides (the charts on slides 9-11 are drawn in PowerPoint from
results/evaluation/summary.csv).

  python scripts/5_make_figures.py --archive data/ours/team_spectrograms.npz --public data/public \\
      --evaluation results/evaluation --out results/figures

  slide6_segment.png     the walking segment kept by the motion check, and one 1.28-s window (the model input)
  slide6_signatures.png  a typical stride of each person: the window closest to that person's mean window
  slide7_example.png     one real decision (WalkID, k = 3): the (seed, fold, target) whose EER is closest to the
                         mean EER; scores of the genuine and impostor walks and the EER threshold
  slide11_aligned.png    both radars after alignment to one m/s x time grid: three typical windows per radar
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from walkid import signal_processing as sp  # noqa: E402
from walkid.config import ROOT, load_configs, window_frames  # noqa: E402
from walkid.data import load_our_windows, public_walk_windows, recording_presence  # noqa: E402
from walkid.verify import eer  # noqa: E402

plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE, GREY = "#213367", "#EA7725", "#6B6B6B"
N_GEN, N_IMP = 16, 48       # per (fold, target) at k = 3: 8 draws x 2 genuine / 6 impostor walks


def segment_figure(archive, common, out, subject=None):
    v, dt = sp.common_grid(common)
    L, _ = window_frames(common)
    z = np.load(archive)
    metas = json.loads(str(z["meta_json"]))
    candidates = [
        i for i, meta in enumerate(metas)
        if meta["speed"] == "normal" and meta["direction"] == "away"
        and (subject is None or meta["subject"] == subject)
    ]
    if not candidates:
        raise ValueError("The archive has no matching normal-speed walk away from the radar.")
    pick = min(candidates, key=lambda i: (metas[i]["subject"], metas[i]["trial"]))
    spec, pres = recording_presence(z, pick, common)
    wins, starts = sp.make_windows(spec, common, presence=pres)
    noise_db = 10 * np.log10(np.median(np.median(spec[:, np.abs(v) >= 0.15], axis=1)) + 1e-12)
    db = 10 * np.log10(spec + 1e-12) - noise_db
    idx = np.flatnonzero(pres)
    t0, t1 = max(0, idx[0] - 8), min(len(db), idx[-1] + 9)
    w_i = len(wins) // 2
    w0 = (starts[w_i] - t0) * dt
    fig = plt.figure(figsize=(7.6, 2.75))
    ax = fig.add_axes([0.08, 0.2, 0.55, 0.66])
    ax.imshow(db[t0:t1].T, origin="lower", aspect="auto", extent=[0, (t1 - t0) * dt, v[0], v[-1]], cmap="magma",
              vmin=0, vmax=35)
    ax.add_patch(Rectangle((w0, -4.9), L * dt, 9.8, fill=False, ec=ORANGE, lw=2.4))
    ax.set_ylim(-5, 5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("velocity (m/s)")
    ax.set_title("Walking segment (after motion check)", fontsize=13, loc="left", color=NAVY)
    ax2 = fig.add_axes([0.72, 0.2, 0.25, 0.66])
    ax2.imshow(wins[w_i].astype(np.float32), origin="lower", aspect="auto", extent=[0, L * dt, v[0], v[-1]],
               cmap="magma", vmin=0, vmax=1)
    for s_ in ax2.spines.values():
        s_.set_visible(True)
        s_.set_edgecolor(ORANGE)
        s_.set_linewidth(2.4)
    ax2.set_xlabel("time (s)")
    ax2.set_yticks([-4, 0, 4])
    ax2.set_title("Model input: one stride", fontsize=13, loc="center", color=NAVY)
    fig.savefig(out / "slide6_segment.png", dpi=250)
    plt.close(fig)


def typical(W, groups, n):
    """The n windows closest to the mean window, at most one per group."""
    dist = ((W - W.mean(axis=0)) ** 2).sum(axis=(1, 2))
    chosen, used = [], set()
    for i in np.argsort(dist):
        if groups[i] not in used:
            chosen.append(i)
            used.add(groups[i])
        if len(chosen) == n:
            break
    return [W[i] for i in chosen]


def window_grid(rows, common, path, figsize, labels=None):
    v, dt = sp.common_grid(common)
    L, _ = window_frames(common)
    fig, axs = plt.subplots(len(rows), len(rows[0]), figsize=figsize, squeeze=False)
    for r, row in enumerate(rows):
        for c, w in enumerate(row):
            ax = axs[r, c]
            ax.imshow(w, origin="lower", aspect="auto", extent=[0, L * dt, v[0], v[-1]], cmap="magma", vmin=0,
                      vmax=1)
            ax.set_ylim(-0.3, 5)
            ax.set_xticks([])
            ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if labels:
                ax.text(0.03, 0.93, labels[r][c], transform=ax.transAxes, ha="left", va="top", fontsize=12,
                        color="white", fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.05, hspace=0.07)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def example_figure(evaluation, out, arm="known_pubfull"):
    """Split the pooled k = 3 scores of scores_k3_seed*.npz back into their (seed, fold, target) groups."""
    groups = []
    for p in sorted(evaluation.glob("scores_k3_seed*.npz")):
        seed = int(p.stem.rsplit("seed", 1)[1])
        z = np.load(p)
        people = sorted(set(pd.read_csv(evaluation / f"groups_seed{seed}.csv").target))
        G, I = z[f"{arm}_gen"], z[f"{arm}_imp"]
        for c in range(len(G) // N_GEN):
            f, h = divmod(c, len(people))
            groups.append((seed, f, people[h], G[N_GEN * c:N_GEN * (c + 1)], I[N_IMP * c:N_IMP * (c + 1)]))
    mean_eer = float(np.mean([eer(g, i)[0] for *_, g, i in groups]))
    seed, fold, target, g, i = min(groups, key=lambda t: abs(eer(t[3], t[4])[0] - mean_eer))
    e, thr = eer(g, i)
    rng = np.random.default_rng(0)
    plt.rcParams.update({"font.size": 14, "axes.linewidth": 1.0})
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    ax.scatter(i, 0 + rng.uniform(-0.18, 0.18, len(i)), s=34, color=GREY, alpha=0.75, edgecolor="none")
    ax.scatter(g, 1 + rng.uniform(-0.18, 0.18, len(g)), s=46, color=ORANGE, edgecolor="none")
    ax.axvline(thr, color=NAVY, lw=2.2, ls="--")
    lo, hi = min(g.min(), i.min()), max(g.max(), i.max())
    pad = 0.06 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.text(thr + pad * 0.3, 1.55, "accept →", color=NAVY, fontsize=14, va="center")
    ax.text(thr - pad * 0.3, 1.55, "← reject", color=NAVY, fontsize=14, va="center", ha="right")
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"Impostor\nwalks ({len(i)})", f"Genuine\nwalks ({len(g)})"], fontsize=14)
    ax.set_ylim(-0.5, 1.8)
    ax.set_xlabel("Similarity to the claimed person's prototype", fontsize=14)
    ax.tick_params(axis="x", labelsize=13)
    fig.tight_layout()
    fig.savefig(out / "slide7_example.png", dpi=250)
    plt.close(fig)
    info = dict(method=arm, k=3, seed=int(seed), fold=int(fold), target=target, eer=float(e), threshold=float(thr),
                n_genuine=int(len(g)), n_impostor=int(len(i)), genuine_rejected=int(np.sum(g < thr)),
                impostor_accepted=int(np.sum(i >= thr)))
    (out / "slide7_example.json").write_text(json.dumps(info, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--evaluation", required=True, help="output folder of step 4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subject", help="optional local subject label for the walking-segment figure")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, common = load_configs(ROOT / "configs" / "our_radar.yaml")
    _, common_pub = load_configs(ROOT / "configs" / "public_radar.yaml")
    segment_figure(a.archive, common, out, a.subject)
    d = load_our_windows(a.archive, common)
    people = sorted(set(d["subject"]))
    strides = []
    for p in people:                      # one typical stride per person (the window closest to their mean)
        W = d["X"][d["subject"] == p]
        strides += typical(W, np.arange(len(W)), 1)
    window_grid([strides[:2], strides[2:4]], common, out / "slide6_signatures.png", (3.9, 2.35),
                labels=[people[:2], people[2:4]])
    Wp, walks = public_walk_windows(a.public, common_pub)
    window_grid([typical(d["X"], d["rec"], 3), typical(Wp, walks, 3)], common, out / "slide11_aligned.png",
                (4.6, 2.9))
    example_figure(Path(a.evaluation), out)


if __name__ == "__main__":
    main()
