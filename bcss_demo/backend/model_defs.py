"""Model builders for the demo (segmentation_models_pytorch architectures)."""
from __future__ import annotations

import torch.nn as nn


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------
def build_b_model(arch: str, encoder: str, num_classes: int = 5) -> nn.Module:
    import segmentation_models_pytorch as smp
    arch_l = arch.lower()
    kwargs = dict(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=num_classes)
    if arch_l == "unet":
        return smp.Unet(**kwargs)
    if arch_l in ("unet++", "unetplusplus"):
        return smp.UnetPlusPlus(**kwargs)
    if arch_l in ("deeplabv3+", "deeplabv3plus"):
        return smp.DeepLabV3Plus(**kwargs)
    if arch_l == "upernet":
        return smp.UPerNet(**kwargs)
    if arch_l == "segformer":
        return smp.Segformer(**kwargs)
    raise ValueError(arch)
