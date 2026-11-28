from pathlib import Path

import torchvision.transforms as T
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# augmentacja tła: różne kadry i skale, żeby patch nie dopasował się do konkretnych zdjęć
TRAIN_TRANSFORM = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1.0)), T.RandomHorizontalFlip(), T.ToTensor()])
# preprocessing jak przy ocenie ResNet-18 (ten sam kadr co w notatniku FGSM i na stronie)
EVAL_TRANSFORM = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])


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


def training_set(imagenette_root: str | Path, extra_dirs: list[str | Path] = ()) -> Dataset:
    parts = [ImageDirectory(Path(imagenette_root) / "train", TRAIN_TRANSFORM)]
    parts += [ImageDirectory(d, TRAIN_TRANSFORM) for d in extra_dirs]
    return ConcatDataset(parts) if len(parts) > 1 else parts[0]


def validation_set(imagenette_root: str | Path) -> Dataset:
    return ImageDirectory(Path(imagenette_root) / "val", EVAL_TRANSFORM)
