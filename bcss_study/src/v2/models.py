"""v2 arms: UNet-R34, SegFormer-B2, and frozen-ViT variants (decoder / CNN adapter / LoRA).

ViT encoders are wrapped in `ViTFusion`, which captures hidden states of layers [3,6,9,12] with
forward hooks, reshapes patch tokens to 2-D grids and fuses them with a 1x1 conv. This works for
both HuggingFace models (Phikon, DINOv2) and timm models (ImageNet ViT-B/16).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class Up(nn.Module):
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


class Decoder(nn.Module):
    """Progressive upsampling decoder; optional skips from a parallel CNN branch."""

    def __init__(self, dim: int, n_cls: int, skips: tuple[int, ...] = ()):
        super().__init__()
        self.stem = nn.Sequential(ConvBN(dim, 256), ConvBN(256, 256))
        widths = [128, 96, 64, 64]
        ch = [128, 64, 32, 0]
        self.ups = nn.ModuleList()
        cin = 256
        for i, w in enumerate(widths):
            skip = skips[i] if i < len(skips) else 0
            self.ups.append(Up(cin, skip, w))
            cin = w
        self.head = nn.Conv2d(cin, n_cls, 1)

    def forward(self, x: torch.Tensor, out_hw: tuple[int, int], feats: dict | None = None) -> torch.Tensor:
        x = self.stem(x)
        for i, up in enumerate(self.ups):
            skip = None
            if feats is not None and i < 3:
                skip = feats[f"s{8 >> i}"]  # 1/8, 1/4, 1/2
            x = up(x, skip)
        if x.shape[-2:] != out_hw:
            x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        return self.head(x)


class CNNBranch(nn.Module):
    """ResNet18-sized branch, random init, returns /2, /4, /8 features."""

    def __init__(self, width: int = 64):
        super().__init__()
        from torchvision.models.resnet import BasicBlock
        self.stem = nn.Sequential(nn.Conv2d(3, width, 7, 2, 3, bias=False), nn.BatchNorm2d(width), nn.ReLU(True))
        self.layer1 = self._make(BasicBlock, width, width, 2)
        self.layer2 = self._make(BasicBlock, width, width * 2, 2)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    @staticmethod
    def _make(block, cin, cout, stride):
        ds = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        return nn.Sequential(block(cin, cout, stride, ds), block(cout, cout))

    def forward(self, x):
        s2 = self.stem(x)
        s4 = self.layer1(s2)
        s8 = self.layer2(s4)
        return {"s2": s2, "s4": s4, "s8": s8}


class ViTFusion(nn.Module):
    """Frozen (or LoRA-patched) ViT -> fused 1/p-resolution feature map."""

    def __init__(self, backbone: nn.Module, kind: str, layers=(2, 5, 8, 11), dim: int | None = None,
                 patch_size: int = 16):
        # layers are 0-based block indices: blocks 3, 6, 9, 12 = 1-based layer ids [3,6,9,12]
        super().__init__()
        self.backbone = backbone
        self.kind = kind
        self.patch_size = patch_size
        core = backbone.base_model.model if hasattr(backbone, "peft_config") else backbone
        cfg = getattr(core, "config", None)
        dim = dim or int(cfg.hidden_size if cfg is not None and hasattr(cfg, "hidden_size") else core.embed_dim)
        self.dim = dim
        if hasattr(core, "layers"):
            blocks = core.layers
        elif hasattr(core, "encoder") and hasattr(core.encoder, "layer"):
            blocks = core.encoder.layer
        else:
            blocks = core.blocks
        self._buf: dict[int, torch.Tensor] = {}
        for li in layers:
            blocks[li].register_forward_hook(self._hook(li))
        self.layers = list(layers)
        self.fuse = nn.Sequential(nn.Conv2d(dim * len(self.layers), dim, 1),
                                  nn.BatchNorm2d(dim), nn.GELU())
        for p in backbone.parameters():
            p.requires_grad = False

    def _hook(self, li):
        def fn(_m, _i, out):
            self._buf[li] = out[0] if isinstance(out, tuple) else out
        return fn

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        _, _, H, W = x.shape
        h, w = H // self.patch_size, W // self.patch_size
        self._buf.clear()
        if self.kind == "hf":
            self.backbone(pixel_values=x, interpolate_pos_encoding=True)
        else:
            self.backbone.forward_features(x)
        feats = []
        for li in self.layers:
            t = self._buf[li]
            if t.shape[1] == h * w + 1:
                t = t[:, 1:]
            if t.shape[1] != h * w:
                raise RuntimeError(f"layer {li}: {t.shape[1]} tokens vs {h}x{w}")
            feats.append(t.transpose(1, 2).reshape(t.shape[0], self.dim, h, w))
        return self.fuse(torch.cat(feats, 1)), (H, W)


class SegFormerWrap(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(pixel_values=x).logits
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return out


class Arm(nn.Module):
    def __init__(self, encoder: ViTFusion | None, decoder: Decoder, cnn: CNNBranch | None = None):
        super().__init__()
        self.encoder, self.decoder, self.cnn = encoder, decoder, cnn

    def forward(self, x):
        feats = self.cnn(x) if self.cnn is not None else None
        tokens, (h, w) = self.encoder(x)
        return self.decoder(tokens, (h, w), feats)


def _lora(backbone, rank=16, alpha=32, dropout=0.05):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                     target_modules=["query", "key", "value", "dense"])
    return get_peft_model(backbone, cfg)


def build(arch: str, n_classes: int, cfg: dict | None = None):
    cfg = cfg or {}
    if arch == "unet_r34":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=n_classes)
    if arch == "segformer_b2":
        from transformers import SegformerForSemanticSegmentation
        m = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/mit-b2", num_labels=n_classes, ignore_mismatched_sizes=True)
        return SegFormerWrap(m)
    if arch in ("pfm_dec", "pfm_adapter", "pfm_lora"):
        from transformers import AutoModel
        bb = AutoModel.from_pretrained("owkin/phikon")
        kind, patch = "hf", 16
        if arch == "pfm_lora":
            bb = _lora(bb, cfg.get("rank", 16), cfg.get("alpha", 32))
        enc = ViTFusion(bb, kind, patch_size=patch)
        dec = Decoder(enc.dim, n_classes, skips=(128, 64, 64) if arch == "pfm_adapter" else ())
        return Arm(enc, dec, CNNBranch() if arch == "pfm_adapter" else None)
    if arch == "vitin_adapter":
        import timm
        bb = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0, dynamic_img_size=True)
        enc = ViTFusion(bb, "timm", patch_size=16)
        return Arm(enc, Decoder(enc.dim, n_classes, skips=(128, 64, 64)), CNNBranch())
    if arch == "dinov2_adapter":
        from transformers import AutoModel
        bb = AutoModel.from_pretrained("facebook/dinov2-base")
        enc = ViTFusion(bb, "hf", patch_size=14)
        return Arm(enc, Decoder(enc.dim, n_classes, skips=(128, 64, 64)), CNNBranch())
    raise ValueError(arch)


def head_prefixes(arch: str) -> tuple[str, ...]:
    return ("decoder", "cnn", "model.decode_head")
