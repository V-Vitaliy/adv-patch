from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


def patch_rgba(patch_rgb: torch.Tensor, mask: torch.Tensor) -> Image.Image:
    rgba = torch.cat([patch_rgb, mask], 0).detach().clamp(0, 1).cpu()
    return Image.fromarray((rgba.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), "RGBA")


def save_print_version(patch_rgb: torch.Tensor, path: str | Path, diameter_cm: float = 10.0, dpi: int = 300) -> None:
    """Patch powiększony (bicubic) do średnicy `diameter_cm` przy `dpi`, białe tło i cienka linia do wycięcia.

    Drukować w skali 100 % (bez "dopasuj do strony"), w kolorze, najlepiej na papierze matowym.
    """
    size = round(diameter_cm / 2.54 * dpi)
    big = F.interpolate(patch_rgb.detach()[None].float().cpu(), size=(size, size), mode="bicubic",
                        align_corners=False)[0].clamp(0, 1)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    inside = (xx ** 2 + yy ** 2) <= 1.0
    big = torch.where(inside, big, torch.ones_like(big))
    margin = round(0.5 / 2.54 * dpi)  # 5 mm marginesu
    canvas = Image.new("RGB", (size + 2 * margin, size + 2 * margin), "white")
    canvas.paste(Image.fromarray((big.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)), (margin, margin))
    ImageDraw.Draw(canvas).ellipse([margin - 2, margin - 2, margin + size + 1, margin + size + 1],
                                   outline=(170, 170, 170), width=2)
    canvas.save(path, dpi=(dpi, dpi))
