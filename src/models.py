"""Model factory wrapping segmentation-models-pytorch and timm encoders."""

import segmentation_models_pytorch as smp
import torch.nn as nn

from src.constants import NUM_CLASSES


def build_model(arch: str, encoder: str, encoder_weights: str = "imagenet", num_classes: int = NUM_CLASSES) -> nn.Module:
    """Create a segmentation model by architecture & encoder name."""
    arch_l = arch.lower()
    kwargs = dict(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
    )

    if arch_l == "unet":
        model = smp.Unet(**kwargs)
    elif arch_l in ("unet++", "unetplusplus"):
        model = smp.UnetPlusPlus(**kwargs)
    elif arch_l in ("deeplabv3+", "deeplabv3plus"):
        model = smp.DeepLabV3Plus(**kwargs)
    elif arch_l == "fpn":
        model = smp.FPN(**kwargs)
    elif arch_l == "upernet":
        model = smp.UPerNet(**kwargs)
    elif arch_l == "segformer":
        model = smp.Segformer(**kwargs)
    elif arch_l == "manet":
        model = smp.MAnet(**kwargs)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    return model


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
