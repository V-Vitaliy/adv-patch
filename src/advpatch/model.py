import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TOASTER = 859  # indeks klasy "toaster" w ImageNet-1k


class NormalizedClassifier(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def load_classifier(device: torch.device | str = "cpu") -> tuple[NormalizedClassifier, list[str]]:
    """Zamrożony ResNet-18 w trybie eval oraz lista nazw 1000 klas."""
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = NormalizedClassifier(resnet18(weights=weights)).to(device).eval()
    model.requires_grad_(False)
    return model, list(weights.meta["categories"])
