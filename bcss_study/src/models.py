"""Model zoo: U-Net, SegFormer, and frozen-PFM + decoder variants (E1-E4)."""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- building blocks
class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(
            nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
        )


class UpBlock(nn.Module):
    """bilinear upsample x2 -> (optional skip concat) -> 2x conv."""

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(ConvBN(cin + cskip, cout), ConvBN(cout, cout))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], 1)
        return self.conv(x)


class TokenDecoder(nn.Module):
    """Progressive upsampling conv decoder over patch tokens (E1/E3 decoder)."""

    def __init__(self, embed_dim: int, n_classes: int, patch_size: int = 16, widths=(256, 256, 128, 64)):
        super().__init__()
        self.stem = nn.Sequential(ConvBN(embed_dim, widths[0]), ConvBN(widths[0], widths[0]))
        self.ups = nn.ModuleList()
        cin = widths[0]
        for i in range(int(math.log2(patch_size))):
            cout = widths[min(i + 1, len(widths) - 1)]
            self.ups.append(UpBlock(cin, 0, cout))
            cin = cout
        self.head = nn.Conv2d(cin, n_classes, 1)

    def forward(self, tokens: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        b, n, d = tokens.shape
        h, w = hw
        x = tokens.transpose(1, 2).reshape(b, d, h, w)
        x = self.stem(x)
        for up in self.ups:
            x = up(x)
        return self.head(x)


class FusedDecoder(nn.Module):
    """E2/E4 decoder: PFM tokens + parallel CNN features at 1/8, 1/4, 1/2."""

    def __init__(self, embed_dim: int, cnn_ch=(64, 64, 128), n_classes: int = 22, patch_size: int = 16):
        super().__init__()
        self.stem = nn.Sequential(ConvBN(embed_dim, 256), ConvBN(256, 256))
        self.up8 = UpBlock(256, cnn_ch[2], 128)     # /16 -> /8  + adapter /8
        self.up4 = UpBlock(128, cnn_ch[1], 96)      # /8  -> /4  + adapter /4
        self.up2 = UpBlock(96, cnn_ch[0], 64)       # /4  -> /2  + adapter /2
        self.up1 = UpBlock(64, 0, 64)               # /2  -> /1
        self.head = nn.Conv2d(64, n_classes, 1)

    def forward(self, tokens, hw, feats):
        b, n, d = tokens.shape
        h, w = hw
        x = self.stem(tokens.transpose(1, 2).reshape(b, d, h, w))
        x = self.up8(x, feats["s8"])
        x = self.up4(x, feats["s4"])
        x = self.up2(x, feats["s2"])
        x = self.up1(x)
        return self.head(x)


class CNNBranch(nn.Module):
    """ResNet18-style branch, random init, returns /2, /4, /8 feature maps."""

    def __init__(self, width: int = 64):
        super().__init__()
        from torchvision.models.resnet import BasicBlock
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 7, 2, 3, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True)
        )                                                        # /2
        self.layer1 = self._make(BasicBlock, width, width, 2)     # /4
        self.layer2 = self._make(BasicBlock, width, width * 2, 2)  # /8
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make(block, cin, cout, stride):
        ds = None
        if stride != 1 or cin != cout:
            ds = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        return nn.Sequential(block(cin, cout, stride, ds), block(cout, cout))

    def forward(self, x):
        s2 = self.stem(x)
        s4 = self.layer1(s2)
        s8 = self.layer2(s4)
        return {"s2": s2, "s4": s4, "s8": s8}


# ---------------------------------------------------------------- PFM wrappers
def _load_hf_backbone(name: str, hf_token: str | None):
    from transformers import AutoModel
    kw = {}
    if hf_token:
        kw["token"] = hf_token
    model = AutoModel.from_pretrained(name, **kw)
    return model


class PFMEncoder(nn.Module):
    """Frozen HF ViT used as a dense feature extractor."""

    def __init__(self, name: str, hf_token: str | None = None, lora: dict | None = None,
                 grad_checkpoint: bool = False):
        super().__init__()
        self.backbone = _load_hf_backbone(name, hf_token)
        if grad_checkpoint and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.patch_size = int(getattr(self.backbone.config, "patch_size", 16) or 16)
        self.embed_dim = int(getattr(self.backbone.config, "hidden_size"))
        self.lora_applied = False
        if lora:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(
                r=int(lora["rank"]), lora_alpha=float(lora.get("alpha", 2 * lora["rank"])),
                lora_dropout=float(lora.get("dropout", 0.05)), bias="none",
                target_modules=list(lora["targets"]),
            )
            self.backbone = get_peft_model(self.backbone, cfg)
            self.lora_applied = True
        self.backbone.train()

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        h, w = pixel_values.shape[-2] // self.patch_size, pixel_values.shape[-1] // self.patch_size
        out = None
        try:
            out = self.backbone(pixel_values=pixel_values, interpolate_pos_encoding=True)
        except TypeError:
            out = self.backbone(pixel_values=pixel_values)
        tokens = out.last_hidden_state
        if tokens.shape[1] == h * w + 1:  # drop CLS
            tokens = tokens[:, 1:]
        elif tokens.shape[1] != h * w:
            raise RuntimeError(f"unexpected token count {tokens.shape[1]} vs {h*w}")
        return tokens, (h, w)


# ---------------------------------------------------------------- top-level models
class HFWrap(nn.Module):
    """Wraps HF segmentation models so logits always match the input resolution."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(pixel_values=x)
        logits = out.logits
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits


class PFMModel(nn.Module):
    """E1/E2/E3/E4: frozen PFM (+ optional LoRA) + decoder (+ optional CNN adapter)."""

    def __init__(self, backbone: str, n_classes: int, hf_token: str | None = None,
                 lora: dict | None = None, cnn_adapter: bool = False,
                 grad_checkpoint: bool = False):
        super().__init__()
        self.encoder = PFMEncoder(backbone, hf_token, lora, grad_checkpoint)
        p = self.encoder.patch_size
        if cnn_adapter:
            self.cnn = CNNBranch()
            self.decoder = FusedDecoder(self.encoder.embed_dim, n_classes=n_classes, patch_size=p)
        else:
            self.cnn = None
            self.decoder = TokenDecoder(self.encoder.embed_dim, n_classes, patch_size=p)

    def forward(self, x):
        tokens, hw = self.encoder(x)
        if self.cnn is not None:
            return self.decoder(tokens, hw, self.cnn(x))
        return self.decoder(tokens, hw)


def build_model(cfg: dict, n_classes: int, hf_token: str | None = None) -> nn.Module:
    m = cfg["model"]
    arch = m["arch"]
    if arch == "unet_r34":
        import segmentation_models_pytorch as smp
        return smp.Unet(encoder_name=m.get("encoder", "resnet34"), encoder_weights=m.get("weights", "imagenet"),
                        in_channels=3, classes=n_classes, decoder_channels=m.get("decoder_channels", (256, 128, 64, 32, 16)))
    if arch == "segformer":
        from transformers import SegformerForSemanticSegmentation
        model = SegformerForSemanticSegmentation.from_pretrained(
            m["backbone"], num_labels=n_classes, ignore_mismatched_sizes=True)
        return HFWrap(model)
    if arch == "pfm":
        return PFMModel(m["backbone"], n_classes, hf_token=hf_token, lora=m.get("lora"),
                        cnn_adapter=bool(m.get("cnn_adapter", False)),
                        grad_checkpoint=bool(m.get("grad_checkpoint", False)))
    raise ValueError(f"unknown arch {arch}")


def param_groups(model: nn.Module, lr_backbone: float, lr_head: float,
                 head_prefixes: tuple[str, ...] = ("decoder", "cnn", "model.decode_head", "decode_head", "segmentation_head")) -> list[dict]:
    head, backbone = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if any(name.startswith(pref) for pref in head_prefixes) else backbone).append(p)
    groups = []
    if head:
        groups.append({"params": head, "lr": lr_head, "name": "head"})
    if backbone:
        groups.append({"params": backbone, "lr": lr_backbone, "name": "backbone"})
    return groups
