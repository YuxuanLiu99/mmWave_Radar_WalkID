"""Training (slide 6), two steps with one recipe:

  1. self-supervised pretraining on the public radar dataset: every public walk is its own class
     (the dataset has no identity labels), 30 epochs;
  2. identity-supervised fine-tuning on the enrolled members' walks, starting from step 1, 20 epochs.

Both train an IdentityClassifier (encoder + cosine classifier) with cross-entropy (label smoothing 0.1),
AdamW (lr 3e-4, weight decay 1e-4), a cosine learning-rate schedule, batch 32 and time-shift / masking
augmentation. Only the encoder is kept.
"""
import numpy as np
import torch
import torch.nn as nn

from .encoder import IdentityClassifier


def augment(x, rng):
    """x: (B, V, L) tensor. Random circular time shift + one time mask + one velocity mask."""
    B, V, L = x.shape
    x = x.clone()
    for b in range(B):
        x[b] = torch.roll(x[b], int(rng.integers(L)), dims=1)
        t0, tw = int(rng.integers(L)), int(rng.integers(0, L // 8 + 1))
        x[b, :, t0:t0 + tw] = 0
        v0, vw = int(rng.integers(V)), int(rng.integers(0, V // 16 + 1))
        x[b, v0:v0 + vw, :] = 0
    return x


def train_encoder(X, y, *, epochs, seed, init_state=None, batch_size=32, lr=3e-4, weight_decay=1e-4):
    """Train on windows X with string labels y; return the encoder (eval mode).
    init_state: an encoder state_dict to start from (step 2 starts from the public-pretrained encoder)."""
    classes = sorted(set(y))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = {c: i for i, c in enumerate(classes)}
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(np.array([idx[c] for c in y]))
    model = IdentityClassifier(len(classes))
    if init_state is not None:
        model.encoder.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            if len(b) < 2:          # a last batch of one window is skipped (batch norm)
                continue
            loss = loss_fn(model(augment(Xt[b], rng)), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model.encoder.eval()
