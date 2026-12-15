"""Probe which pathology foundation backbones are actually usable on this machine."""
from __future__ import annotations

import json
import os
import traceback

import torch

RESULTS = {}


def probe_vit_hf(name: str, trust: bool = False):
    from transformers import AutoModel
    kw = {"trust_remote_code": trust}
    if os.environ.get("HF_TOKEN"):
        kw["token"] = os.environ["HF_TOKEN"]
    m = AutoModel.from_pretrained(name, **kw).eval()
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        try:
            out = m(pixel_values=x, interpolate_pos_encoding=True)
            interp = True
        except TypeError:
            out = m(pixel_values=x)
            interp = False
    tok = out.last_hidden_state.shape
    cfg = m.config
    return {
        "ok": True, "class": type(m).__name__, "patch_size": getattr(cfg, "patch_size", None),
        "hidden": getattr(cfg, "hidden_size", None), "tokens_at_512": list(tok),
        "pos_emb_interp": interp, "params_M": sum(p.numel() for p in m.parameters()) / 1e6,
    }


def probe(name, fn):
    try:
        RESULTS[name] = fn()
    except Exception as e:
        RESULTS[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
    print(name, "->", json.dumps(RESULTS[name])[:300], flush=True)


def _uni():
    import timm
    m = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, init_values=1e-5, dynamic_img_size=True)
    return f"{type(m).__name__} {sum(p.numel() for p in m.parameters())/1e6:.1f}M"


if __name__ == "__main__":
    probe("phikon", lambda: probe_vit_hf("owkin/phikon"))
    probe("phikon_trust", lambda: probe_vit_hf("owkin/phikon", trust=True))
    probe("vit_b_imagenet", lambda: probe_vit_hf("google/vit-base-patch16-224-in21k"))
    probe("conch", lambda: probe_vit_hf("MahmoodLab/CONCH", trust=True))
    probe("uni_timm", lambda: {
        "ok": True,
        "model": _uni(),
    })
    with __import__("pathlib").Path("outputs/cache/backbone_probe.json").open("w") as f:
        json.dump(RESULTS, f, indent=1)
