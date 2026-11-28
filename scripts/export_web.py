"""Przygotowuje pliki strony (katalog web/): model ONNX, patch, etykiety klas i kod QR.

1. Eksportuje ResNet-18 z normalizacją w środku (wejście [N, 3, 224, 224], piksele [0, 1]) do web/model.onnx.
2. Sprawdza, że ONNX daje to samo co PyTorch, i liczy skuteczność patcha na walidacji przez onnxruntime
   (patch wklejany tak jak na stronie: bez losowych zmian oświetlenia).
3. Kopiuje patch do web/patch.png, nazwy klas do web/labels.json, a kod QR do figures/qr.png.

Użycie: uv run --group export scripts/export_web.py --patch runs/v1/patch_best.pt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import qrcode
import torch
from torch.utils.data import DataLoader

from advpatch.data import validation_sets
from advpatch.export import patch_rgba
from advpatch.model import TOASTER, load_classifier
from advpatch.patch import EOTConfig, Patch, apply_patch

WEB = Path("web")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patch", default="runs/v1/patch_best.pt")
    parser.add_argument("--data", default="data/backgrounds")
    parser.add_argument("--url", default="https://v-vitaliy.github.io/adv-patch/", help="adres strony dla kodu QR")
    args = parser.parse_args()

    WEB.mkdir(exist_ok=True)
    model, classes = load_classifier("cpu")
    model_path = WEB / "model.onnx"
    torch.onnx.export(model, (torch.rand(1, 3, 224, 224),), model_path, input_names=["image"],
                      output_names=["logits"], dynamic_shapes={"x": {0: torch.export.Dim("batch", max=16)}},
                      opset_version=18, dynamo=True, external_data=False)
    print(f"model: {model_path} ({model_path.stat().st_size / 1e6:.1f} MB)")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    x = torch.rand(4, 3, 224, 224)
    with torch.no_grad():
        diff = np.abs(session.run(None, {"image": x.numpy()})[0] - model(x).numpy()).max()
    print(f"maks. różnica logitów ONNX vs PyTorch: {diff:.2e}")
    assert diff < 1e-3, "ONNX daje inne wyniki niż PyTorch"

    patch = Patch(100)
    patch.logits.data.copy_(torch.load(args.patch, map_location="cpu")["logits"])
    patch_rgb = patch().detach()
    patch_rgba(patch_rgb, patch.mask).save(WEB / "patch.png")
    (WEB / "labels.json").write_text(json.dumps(classes))

    # skuteczność przez ONNX, patch wklejany "cyfrowo" (bez zmian oświetlenia), jak na stronie
    cfg = EOTConfig()
    for name, dataset in validation_sets(args.data).items():
        generator = torch.Generator().manual_seed(1234)
        stats = {0.25: 0, 0.35: 0, 0.45: 0}
        clean_hits = count = 0
        for images in DataLoader(dataset, batch_size=16, num_workers=4):
            clean_hits += (session.run(None, {"image": images.numpy()})[0].argmax(1) == TOASTER).sum()
            for scale in stats:
                patched = apply_patch(images, patch_rgb, patch.mask, cfg, scale=scale, generator=generator,
                                      photometric=False)
                stats[scale] += (session.run(None, {"image": patched.numpy()})[0].argmax(1) == TOASTER).sum()
            count += len(images)
        sizes = "  ".join(f"{s:.2f}: {hits / count:.1%}" for s, hits in stats.items())
        print(f"{name} ({count} zdjęć): toaster bez patcha {clean_hits / count:.1%}, z patchem [{sizes}]")

    Path("figures").mkdir(exist_ok=True)
    qrcode.make(args.url, box_size=20, border=2).save("figures/qr.png")
    print(f"QR -> {args.url}: figures/qr.png")


if __name__ == "__main__":
    main()
