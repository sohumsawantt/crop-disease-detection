"""Model definitions: MobileNetV2 and ResNet-18 linear probes on frozen ImageNet backbones."""
import torch.nn as nn
from torchvision import models


def build_mobilenetv2(num_classes: int) -> nn.Module:
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def build_resnet18(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def trainable_parameters(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]


MODEL_BUILDERS = {
    "mobilenet_v2": build_mobilenetv2,
    "resnet18": build_resnet18,
}


def get_last_conv_layer(model: nn.Module, model_name: str):
    """Return the target layer for Grad-CAM (last conv block) for each architecture."""
    if model_name == "mobilenet_v2":
        return model.features[-1]
    if model_name == "resnet18":
        return model.layer4[-1]
    raise ValueError(f"Unknown model_name: {model_name}")
