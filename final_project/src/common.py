"""Shared building blocks: paths, backbone, GPU augmentation, image caching.

All three models (face embedding, emotion, liveness) use the same idea:
an ImageNet-pretrained ResNet-18 that is *fine-tuned* on our own data
(transfer learning with further training, as the brief allows). The stem is
adapted to small inputs (64x64 faces, 48x48 FER images) by setting the first
convolution's stride to 1, so the network keeps enough spatial resolution.
"""
from __future__ import annotations

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CACHE = DATA / "cache"
for _p in (MODELS, RESULTS, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


# --------------------------------------------------------------------------- #
# Backbone
# --------------------------------------------------------------------------- #
class ResNetBackbone(nn.Module):
    """ResNet-18 trunk returning a 512-d globally pooled feature."""

    def __init__(self, pretrained: bool = True, small_input: bool = True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        if small_input:
            net.conv1.stride = (1, 1)  # keep resolution for 48-64 px inputs
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = 512

    def forward(self, x):
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return torch.flatten(self.pool(x), 1)


class EmbeddingNet(nn.Module):
    """Backbone + projection to a compact face embedding (BN-neck)."""

    def __init__(self, emb_dim: int = 256, pretrained: bool = True):
        super().__init__()
        self.backbone = ResNetBackbone(pretrained)
        self.proj = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.backbone.out_dim, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )
        self.emb_dim = emb_dim

    def forward(self, x):
        return self.proj(self.backbone(x))


class Classifier(nn.Module):
    """Backbone + linear head (used for emotion and liveness)."""

    def __init__(self, n_classes: int, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = ResNetBackbone(pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, n_classes))

    def forward(self, x):
        return self.head(self.backbone(x))


# --------------------------------------------------------------------------- #
# Image cache: decode every image once into a uint8 array (fast training)
# --------------------------------------------------------------------------- #
def _read(path: str, size: int, gray: bool) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(path)
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if gray:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def load_images(paths, size: int, gray: bool = False, cache_name: str | None = None,
                workers: int = 16) -> np.ndarray:
    """Return an (N, H, W, 3) uint8 array, cached as .npy when cache_name is set."""
    if cache_name:
        f = CACHE / f"{cache_name}_{size}.npy"
        if f.exists():
            arr = np.load(f, mmap_mode="r")
            if len(arr) == len(paths):
                return np.ascontiguousarray(arr)
    out = np.empty((len(paths), size, size, 3), dtype=np.uint8)

    def job(i):
        out[i] = _read(str(paths[i]), size, gray)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, range(len(paths)), chunksize=512))
    if cache_name:
        np.save(CACHE / f"{cache_name}_{size}.npy", out)
    return out


def list_image_folder(root: Path, exts=(".jpg", ".jpeg", ".png", ".bmp")):
    """ImageFolder-style listing: returns (paths, labels, class_names)."""
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    paths, labels = [], []
    for ci, c in enumerate(classes):
        for f in sorted((root / c).iterdir()):
            if f.suffix.lower() in exts:
                paths.append(f)
                labels.append(ci)
    return paths, np.array(labels, dtype=np.int64), classes


# --------------------------------------------------------------------------- #
# GPU-side batching and augmentation
# --------------------------------------------------------------------------- #
def to_tensor(batch_u8: np.ndarray | torch.Tensor) -> torch.Tensor:
    """uint8 NHWC (numpy or tensor) -> normalised float NCHW on DEVICE."""
    t = torch.as_tensor(batch_u8).to(DEVICE, non_blocking=True)
    t = t.permute(0, 3, 1, 2).float().div_(255.0)
    return (t - MEAN.to(DEVICE)) / STD.to(DEVICE)


def gpu_augment(x: torch.Tensor, pad: int = 4, flip: bool = True, jitter: float = 0.0,
                rotate: float = 0.0, erase: float = 0.0, scale: tuple | None = None) -> torch.Tensor:
    """Cheap batch augmentation done on the GPU (x is normalised NCHW)."""
    n, _, h, w = x.shape
    if flip:
        m = torch.rand(n, device=x.device) < 0.5
        x = torch.where(m.view(-1, 1, 1, 1), x.flip(3), x)
    if rotate > 0 or scale is not None:
        ang = (torch.rand(n, device=x.device) * 2 - 1) * rotate * np.pi / 180
        s = torch.ones(n, device=x.device)
        if scale is not None:
            s = torch.empty(n, device=x.device).uniform_(*scale)
        cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
        theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(cos)], 1),
                             torch.stack([sin, cos, torch.zeros_like(cos)], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    if pad > 0:
        xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        ix = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
        iy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
        ar = torch.arange(h, device=x.device)
        rows = (iy.view(-1, 1) + ar.view(1, -1))  # n,h
        cols = (ix.view(-1, 1) + ar.view(1, -1))  # n,w
        x = xp[torch.arange(n, device=x.device).view(-1, 1, 1, 1),
               torch.arange(3, device=x.device).view(1, -1, 1, 1),
               rows.view(n, 1, h, 1), cols.view(n, 1, 1, w)]
    if jitter > 0:
        b = (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * jitter
        c = 1 + (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * jitter
        x = x * c + b
    if erase > 0:
        m = torch.rand(n, device=x.device) < erase
        eh, ew = h // 3, w // 3
        y0 = torch.randint(0, h - eh, (n,), device=x.device)
        x0 = torch.randint(0, w - ew, (n,), device=x.device)
        yy = torch.arange(h, device=x.device).view(1, h, 1)
        xx = torch.arange(w, device=x.device).view(1, 1, w)
        box = ((yy >= y0.view(-1, 1, 1)) & (yy < (y0 + eh).view(-1, 1, 1)) &
               (xx >= x0.view(-1, 1, 1)) & (xx < (x0 + ew).view(-1, 1, 1)))
        box = box & m.view(-1, 1, 1)
        x = x.masked_fill(box.unsqueeze(1), 0.0)
    return x


def preprocess_face(bgr_crop: np.ndarray, size: int, gray: bool = False) -> torch.Tensor:
    """Single face crop (BGR, from OpenCV) -> model input tensor (1,3,size,size)."""
    img = cv2.resize(bgr_crop, (size, size), interpolation=cv2.INTER_AREA)
    if gray:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return to_tensor(img[None])


def cosine_lr(optimizer, base_lr, total_steps, warmup=500):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + np.cos(np.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def env_info() -> dict:
    return {"torch": torch.__version__, "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cpus": os.cpu_count()}
