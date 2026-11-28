import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EOTConfig:
    scale_min: float = 0.25        # średnica patcha jako ułamek boku obrazu
    scale_max: float = 0.45
    aspect_jitter: float = 0.10    # niezależne skalowanie osi x/y (przybliżenie lekkiej perspektywy)
    # wygląd samego patcha (druk: mniejsze nasycenie, przesunięcie kolorów)
    saturation: tuple[float, float] = (0.7, 1.1)
    color_shift: float = 0.04
    # cała klatka (kamera i oświetlenie)
    brightness: float = 0.15
    contrast: tuple[float, float] = (0.75, 1.25)
    noise_max: float = 0.04
    blur_prob: float = 0.5
    blur_sigma_max: float = 1.2


class Patch(nn.Module):
    """Parametry patcha w postaci logitów; sigmoid gwarantuje piksele w zakresie [0, 1]."""

    def __init__(self, size: int = 100):
        super().__init__()
        self.logits = nn.Parameter(torch.randn(3, size, size) * 0.5)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
        self.register_buffer("mask", ((xx ** 2 + yy ** 2) <= 1.0).float()[None])

    def forward(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)


def _uniform(lo, hi, shape, generator, device):
    return torch.rand(shape, generator=generator, device=device) * (hi - lo) + lo


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = 2
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    c = x.shape[1]
    x = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, kernel.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, kernel.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def apply_patch(images: torch.Tensor, patch_rgb: torch.Tensor, mask: torch.Tensor, cfg: EOTConfig,
                scale: float | None = None, generator: torch.Generator | None = None,
                photometric: bool = True) -> torch.Tensor:
    """Nakleja patch na każdy obraz batcha w losowym miejscu.

    images: [B, 3, H, W] w [0, 1]; patch_rgb: [3, S, S]; mask: [1, S, S].
    scale: stała średnica patcha (ułamek boku obrazu) zamiast losowej, np. przy ewaluacji.
    """
    b, _, h, w = images.shape
    dev = images.device

    def u(lo, hi, shape=(b,)):
        return _uniform(lo, hi, shape, generator, dev)

    s = torch.full((b,), scale, device=dev) if scale is not None else u(cfg.scale_min, cfg.scale_max)
    angle = u(0.0, 2 * math.pi)
    ax = 1 + u(-cfg.aspect_jitter, cfg.aspect_jitter)
    ay = 1 + u(-cfg.aspect_jitter, cfg.aspect_jitter)
    radius = s * torch.maximum(ax, ay)              # promień w znormalizowanych współrzędnych [-1, 1]
    cx = u(-1.0, 1.0) * (1 - radius).clamp(min=0)   # patch w całości wewnątrz kadru
    cy = u(-1.0, 1.0) * (1 - radius).clamp(min=0)

    # odwzorowanie: punkt obrazu p -> punkt patcha q = D^-1 R(-angle) (p - c)
    cos, sin = torch.cos(angle), torch.sin(angle)
    a11, a12 = cos / (s * ax), sin / (s * ax)
    a21, a22 = -sin / (s * ay), cos / (s * ay)
    theta = torch.stack([
        torch.stack([a11, a12, -(a11 * cx + a12 * cy)], dim=1),
        torch.stack([a21, a22, -(a21 * cx + a22 * cy)], dim=1),
    ], dim=1)

    rgb = patch_rgb.expand(b, -1, -1, -1)
    if photometric:
        gray = rgb.mean(1, keepdim=True)
        rgb = gray + u(*cfg.saturation, (b, 1, 1, 1)) * (rgb - gray)
        rgb = (rgb + u(-cfg.color_shift, cfg.color_shift, (b, 3, 1, 1))).clamp(0, 1)
    source = torch.cat([rgb, mask.expand(b, -1, -1, -1)], dim=1)
    grid = F.affine_grid(theta, [b, 4, h, w], align_corners=False)
    warped = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    alpha = warped[:, 3:]
    out = images * (1 - alpha) + warped[:, :3] * alpha

    if photometric:
        mean = out.mean(dim=(1, 2, 3), keepdim=True)
        out = (out - mean) * u(*cfg.contrast, (b, 1, 1, 1)) + mean + u(-cfg.brightness, cfg.brightness, (b, 1, 1, 1))
        if torch.rand((), generator=generator, device=dev) < cfg.blur_prob:
            out = _gaussian_blur(out, float(u(0.3, cfg.blur_sigma_max, ())))
        out = out + torch.randn(out.shape, generator=generator, device=dev) * u(0, cfg.noise_max, (b, 1, 1, 1))
    return out.clamp(0, 1)
