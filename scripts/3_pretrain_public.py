"""Step 3 (slides 6, 11) - self-supervised pretraining of the gait encoder on the public radar walks.

  python scripts/3_pretrain_public.py --public data/public --out results/public_pretrain

The public dataset has no identity labels, so every public walk is its own class (walk-instance discrimination):
the encoder learns what makes one walk different from another without knowing who walked. Whole walks after the
motion check (57 walks, 3767 stride windows), random initialisation, 30 epochs (recipe in walkid/training.py).
One encoder per seed (0, 1, 2): public_encoder_seed<s>.pt, used by step 4.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from walkid.config import ROOT, load_configs  # noqa: E402
from walkid.data import public_walk_windows  # noqa: E402
from walkid.training import train_encoder  # noqa: E402

EPOCHS = 30
SEEDS = (0, 1, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--public", required=True, help="output folder of step 2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, common = load_configs(ROOT / "configs" / "public_radar.yaml")
    X, walks = public_walk_windows(a.public, common)
    print(f"public windows: {len(X)} from {len(set(walks))} walks", flush=True)
    for seed in SEEDS:
        torch.save(train_encoder(X, walks, epochs=EPOCHS, seed=seed).state_dict(),
                   out / f"public_encoder_seed{seed}.pt")
        print(f"seed {seed} done", flush=True)


if __name__ == "__main__":
    main()
