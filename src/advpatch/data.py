"""Zbiory teł do treningu i oceny patcha. Etykiety nie są potrzebne: punktem odniesienia jest predykcja
modelu dla czystego obrazu."""
from pathlib import Path

import torchvision.transforms as T
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# augmentacja tła: różne kadry i skale, żeby patch nie dopasował się do konkretnych zdjęć
TRAIN_TRANSFORM = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1.0)), T.RandomHorizontalFlip(), T.ToTensor()])
# preprocessing jak przy ocenie ResNet-18 (ten sam kadr co w notatniku FGSM i na stronie)
EVAL_TRANSFORM = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])

# układ katalogów tworzony przez scripts/download_data.py
TRAIN_DIRS = ("coco/train", "places/train")
VAL_DIRS = {"places": "places/val", "coco": "coco/val"}


class ImageDirectory(Dataset):
    """Wszystkie obrazy z katalogu (rekurencyjnie), bez etykiet."""

    def __init__(self, root: str | Path, transform):
        self.paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.paths:
            raise FileNotFoundError(f"brak obrazów w {root}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        return self.transform(Image.open(self.paths[index]).convert("RGB"))


def training_set(root: str | Path, extra_dirs: list[str | Path] = ()) -> Dataset:
    parts = [ImageDirectory(Path(root) / d, TRAIN_TRANSFORM) for d in TRAIN_DIRS]
    parts += [ImageDirectory(d, TRAIN_TRANSFORM) for d in extra_dirs]
    return ConcatDataset(parts)


def validation_sets(root: str | Path) -> dict[str, Dataset]:
    return {name: ImageDirectory(Path(root) / d, EVAL_TRANSFORM) for name, d in VAL_DIRS.items()}
