"""Self-contained model builders for both workstreams (avoids conflicting `src` packages)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Workstream A (bcss_study v2)
# ---------------------------------------------------------------------------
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
    def __init__(self, dim: int, n_cls: int, skips: tuple[int, ...] = ()):
        super().__init__()
        self.stem = nn.Sequential(ConvBN(dim, 256), ConvBN(256, 256))
        widths = [128, 96, 64, 64]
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
                skip = feats[f"s{8 >> i}"]
            x = up(x, skip)
        if x.shape[-2:] != out_hw:
            x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        return self.head(x)


class CNNBranch(nn.Module):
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
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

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
    def __init__(self, backbone: nn.Module, kind: str, layers=(2, 5, 8, 11), dim: int | None = None,
                 patch_size: int = 16):
        super().__init__()
        self.backbone = backbone
        self.kind = kind
        self.patch_size = patch_size
        core = backbone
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
    def __init__(self, encoder: ViTFusion, decoder: Decoder, cnn: CNNBranch | None = None):
        super().__init__()
        self.encoder, self.decoder, self.cnn = encoder, decoder, cnn

    def forward(self, x):
        feats = self.cnn(x) if self.cnn is not None else None
        tokens, (h, w) = self.encoder(x)
        return self.decoder(tokens, (h, w), feats)


def build_a_model(arch: str, n_classes: int = 20) -> nn.Module:
    if arch == "unet_r34":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=n_classes)
    if arch == "segformer_b2":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        cfg = SegformerConfig.from_pretrained("nvidia/mit-b2")
        cfg.num_labels = n_classes
        cfg.num_encoder_blocks = 4
        cfg.num_decoder_blocks = 1
        return SegFormerWrap(SegformerForSemanticSegmentation(cfg))
    if arch in ("pfm_dec", "pfm_adapter"):
        from transformers import AutoConfig, AutoModel
        abc = AutoConfig.from_pretrained("owkin/phikon")
        bb = AutoModel.from_config(abc)
        enc = ViTFusion(bb, "hf", patch_size=16)
        dec = Decoder(enc.dim, n_classes, skips=(128, 64, 64) if arch == "pfm_adapter" else ())
        return Arm(enc, dec, CNNBranch() if arch == "pfm_adapter" else None)
    raise ValueError(arch)


# ---------------------------------------------------------------------------
# Workstream B (BCSS-Histopathology-Segmentation)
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
