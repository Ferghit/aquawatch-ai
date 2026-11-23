"""Modelo EfficientNet-B0 (preentrenado en ImageNet) para las 4 clases del Bloque B."""
import numpy as np
import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet
from PIL import Image

from .config import CLASSES, IMG_SIZE, MEAN, STD

_MEAN = torch.tensor(MEAN).view(3, 1, 1)
_STD = torch.tensor(STD).view(3, 1, 1)


def build_model(pretrained: bool = True) -> nn.Module:
    net = EfficientNet.from_pretrained("efficientnet-b0") if pretrained \
        else EfficientNet.from_name("efficientnet-b0")
    net._fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net._fc.in_features, len(CLASSES)))
    return net


def to_tensor(im: Image.Image) -> torch.Tensor:
    """PIL -> tensor normalizado 3x224x224 (mismo preproceso en entrenamiento e inferencia)."""
    im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
    return (x - _MEAN) / _STD


@torch.no_grad()
def predict_proba(model: nn.Module, images, batch: int = 16) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = torch.stack([to_tensor(im) for im in images[i:i + batch]])
        out.append(torch.softmax(model(x), 1).numpy())
    return np.concatenate(out)
