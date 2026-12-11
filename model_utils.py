"""Shared model code: rebuilds the network saved by CoverSense_Genre_Classifier_Grouped.ipynb."""
import torch
import torch.nn as nn
from torchvision import models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    backbone = ckpt.get("backbone", "resnet50")
    n = len(class_to_idx)
    if backbone == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, n))
    elif backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, n)
    else:
        raise ValueError(f"Unknown backbone {backbone}")
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    size = ckpt.get("img_size", 224)
    tfm = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return model, backbone, idx_to_class, tfm


def embed_fn(model, backbone):
    """Return a callable giving the penultimate-layer feature vector (2048-d for ResNet50)."""
    if backbone == "resnet50":
        body = nn.Sequential(*list(model.children())[:-1])  # everything except fc
        def f(x):
            return torch.flatten(body(x), 1)
    else:
        def f(x):
            return torch.flatten(model.avgpool(model.features(x)), 1)
    return f
