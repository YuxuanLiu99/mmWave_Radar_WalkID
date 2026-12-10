"""Gait encoder (slide 6): one stride window (128 velocity bins x 32 frames) -> 128-d gait signature."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def build_resnet18():
    """ResNet-18 trunk with a 1-channel input and no classification layer (512-d output), random init."""
    net = torchvision.models.resnet18(weights=None)
    w = net.conv1.weight.data.mean(dim=1, keepdim=True)   # 1-channel input: average the RGB filters of conv1
    net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    net.conv1.weight.data.copy_(w)
    net.fc = nn.Identity()
    return net


class Encoder(nn.Module):
    """ResNet-18 trunk -> 512-d -> linear projection -> L2-normalised gait signature."""

    def __init__(self, emb_dim=128):
        super().__init__()
        self.trunk = build_resnet18()
        self.proj = nn.Linear(512, emb_dim)
        self.register_buffer("mean", torch.tensor(0.45))   # input in [0, 1], centred roughly like ImageNet grey
        self.register_buffer("std", torch.tensor(0.225))

    def forward(self, x):  # x: (B, V, L)
        x = (x.unsqueeze(1) - self.mean) / self.std
        return F.normalize(self.proj(self.trunk(x)), dim=-1)


class IdentityClassifier(nn.Module):
    """Encoder + cosine classifier over the training classes (scaled cosine logits); used only for training."""

    def __init__(self, n_classes, emb_dim=128, scale=16.0):
        super().__init__()
        self.encoder = Encoder(emb_dim)
        self.weight = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.01)
        self.scale = scale

    def forward(self, x):
        z = self.encoder(x)
        return self.scale * z @ F.normalize(self.weight, dim=-1).t()


@torch.no_grad()
def embed(encoder, X, batch_size=256):
    """Gait signatures of the windows X (n, V, L)."""
    encoder.eval()
    out = [encoder(torch.as_tensor(X[i:i + batch_size], dtype=torch.float32)) for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy()
