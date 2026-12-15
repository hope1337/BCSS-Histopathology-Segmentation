"""Inference, metrics and visual layer rendering for the BCSS interactive demo."""
from __future__ import annotations

import io
import json
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model_defs import build_a_model, build_b_model

DEMO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_archive_root() -> Path:
    """Works both for archive/bcss_demo and archive/BCSS-Histopathology-Segmentation/bcss_demo."""
    candidates = []
    env_root = os.environ.get("BCSS_ARCHIVE_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend([DEMO_ROOT, DEMO_ROOT.parent])
    for cand in candidates:
        if (cand / "BCSS_512").exists() and (cand / "bcss_study").exists():
            return cand
    return DEMO_ROOT


ROOT = _resolve_archive_root()
A_RUNS = ROOT / "bcss_study" / "outputs" / "v2" / "runs"
B_REPO = ROOT / "BCSS-Histopathology-Segmentation"
if not (B_REPO / "runs").exists() and (ROOT / "runs").exists() and (ROOT / "src").exists():
    B_REPO = ROOT
B_RUNS = B_REPO / "runs"
VAL_IMG = ROOT / "BCSS_512" / "val_512"
VAL_MASK = ROOT / "BCSS_512" / "val_mask_512"
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
SAMPLES_JSON = DATA_DIR / "demo_samples.json"

CLASS_KEYS = ["tumor", "stroma", "inflammatory", "necrosis", "other"]
CLASS_LABELS = {
    "tumor": "Tumor",
    "stroma": "Stroma",
    "inflammatory": "Inflammatory",
    "necrosis": "Necrosis",
    "other": "Other",
}
CLASS_COLORS = {
    0: (220, 38, 38),     # Tumor
    1: (16, 185, 129),    # Stroma
    2: (37, 99, 235),     # Inflammatory
    3: (245, 158, 11),    # Necrosis
    4: (236, 72, 153),    # Other tissue
    5: (107, 114, 128),   # Void / undetermined prediction (WS-A only)
}
ERROR_COLOR = (255, 214, 10)
BOUNDARY_COLOR = (255, 255, 255)
IGNORE = 255

# Raw BCSS code -> 5-class map (Workstream B label convention, ignore = 255)
LUT_5CLS = np.array(
    [255, 0, 1, 2, 3, 4, 4, 255, 4, 4, 2, 2, 4, 4, 4, 255, 4, 4, 4, 0, 0, 4],
    dtype=np.uint8,
)

# Workstream A 20-class index -> Workstream B 5-class map.
# 255 means the fully-ignored tradeoff class (undetermined -> ignore in GT, counted as FN).
A_20_TO_5 = np.array(
    [
        0,  # tumor
        1,  # stroma
        2,  # lymphocytic_infiltrate
        3,  # necrosis_or_debris
        4,  # glandular_secretions
        4,  # blood
        4,  # metaplasia_NOS
        4,  # fat
        2,  # plasma_cells
        2,  # other_immune_infiltrate
        4,  # mucoid_material
        4,  # normal_acinus_or_duct
        4,  # lymphatics
        5,  # undetermined  (void prediction -> FN for the GT class)
        4,  # nerve
        4,  # skin_adnexa
        4,  # blood_vessel
        0,  # angioinvasion
        0,  # dcis
        4,  # other
    ],
    dtype=np.uint8,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------
MODELS = {
    "unet_r34_a": {
        "id": "unet_r34_a",
        "name": "U-Net R34",
        "label_short": "U-Net R34",
        "workstream": "A",
        "role": "Baseline",
        "role_detail": "Baseline · Workstream A",
        "description": "U-Net + ResNet34 encoder, fully fine-tuned. The controlled baseline of Workstream A (weighted CE + Dice, 384 crops, 2,500 steps).",
        "params_m": 24.44,
        "context": "512 x 512",
        "reference": {
            "miou": 0.1683,
            "mdice": 0.2550,
            "std_miou": 0.076,
            "per_class_iou": {"tumor": 0.183, "stroma": 0.463, "inflammatory": 0.038, "necrosis": 0.083, "other": 0.074},
            "scope": "Official test, S2, 3-seed mean (demo checkpoint: seed 0)",
            "protocol": "Scored in the harmonised 5-class map on 2,280 patches",
        },
    },
    "segformer_b2": {
        "id": "segformer_b2",
        "name": "SegFormer-B2",
        "label_short": "SegFormer-B2",
        "workstream": "A",
        "role": "Best model · Workstream A",
        "role_detail": "Best model · Workstream A",
        "description": "SegFormer MiT-B2 fully fine-tuned on 20 classes (1,500 steps, 384 crops). Best arm of Workstream A under cross-site and official evaluation.",
        "params_m": 27.36,
        "context": "512 x 512",
        "reference": {
            "miou": 0.6222,
            "mdice": 0.7613,
            "std_miou": 0.025,
            "per_class_iou": {"tumor": 0.735, "stroma": 0.681, "inflammatory": 0.638, "necrosis": 0.627, "other": 0.431},
            "scope": "Official test, S2, 3-seed mean (demo checkpoint: seed 0)",
            "protocol": "Scored in the harmonised 5-class map on 2,280 patches",
        },
    },
    "pfm_adapter": {
        "id": "pfm_adapter",
        "name": "PFM-Adapter",
        "label_short": "PFM-Adapter",
        "workstream": "A",
        "role": "Foundation model adaptation",
        "role_detail": "Foundation model adaptation · Workstream A",
        "description": "Frozen Phikon ViT-B/16 pathology foundation model with a trainable CNN adapter branch and progressive decoder (only 6.45 M trainable params).",
        "params_m": 92.84,
        "context": "512 x 512",
        "reference": {
            "miou": 0.3280,
            "mdice": 0.4460,
            "std_miou": 0.068,
            "per_class_iou": {"tumor": 0.570, "stroma": 0.573, "inflammatory": 0.034, "necrosis": 0.181, "other": 0.283},
            "scope": "Official test, S2, 3-seed mean (demo checkpoint: seed 0)",
            "protocol": "Scored in the harmonised 5-class map on 2,280 patches",
        },
    },
    "unet_r34_b": {
        "id": "unet_r34_b",
        "name": "U-Net R34",
        "label_short": "U-Net R34",
        "workstream": "B",
        "role": "Baseline",
        "role_detail": "Baseline · Workstream B",
        "description": "U-Net + ResNet34 baseline (Exp 1: plain CE + D4 flips, 256 context, 24.4 M params) on the leak-free BCSS_256 benchmark.",
        "params_m": 24.44,
        "context": "256 tiles",
        "reference": {
            "miou": 0.6553,
            "mdice": 0.7874,
            "std_miou": None,
            "per_class_iou": {"tumor": 0.801, "stroma": 0.703, "inflammatory": 0.617, "necrosis": 0.656, "other": 0.499},
            "scope": "Official 6-hospital test, single model (Exp 1)",
            "protocol": "Native 5-class BCSS_256 pipeline, 8,455 tiles",
        },
    },
    "segformer_b3": {
        "id": "segformer_b3",
        "name": "SegFormer MiT-B3",
        "label_short": "SegFormer MiT-B3",
        "workstream": "B",
        "role": "Best single model · Workstream B",
        "role_detail": "Best single model · Workstream B",
        "description": "SegFormer MiT-B3 @ 512 context with weighted CE + Batch Dice + Lovasz-Softmax, EMA and HED stain jitter (Exp 9: 44.6 M params).",
        "params_m": 44.6,
        "context": "512 context",
        "reference": {
            "miou": 0.6909,
            "mdice": 0.8125,
            "std_miou": None,
            "per_class_iou": {"tumor": 0.833, "stroma": 0.725, "inflammatory": 0.666, "necrosis": 0.719, "other": 0.512},
            "scope": "Official 6-hospital test, single model (Exp 9)",
            "protocol": "Native 5-class BCSS_256 pipeline, 8,455 tiles",
        },
    },
    "ensemble_c": {
        "id": "ensemble_c",
        "name": "Ensemble C",
        "label_short": "Ensemble C",
        "workstream": "B",
        "role": "Best overall · Workstream B",
        "role_detail": "Best overall result · Workstream B",
        "description": "Five-model, multi-scale ensemble (256 + 512): SegFormer-B4, SegFormer-B3 + Lovasz, UPerNet ConvNeXt-B + Lovasz, SegFormer-B3 @256 and U-Net++ ConvNeXt-S @256. Probability averaging.",
        "params_m": 284.9,
        "context": "256 + 512",
        "reference": {
            "miou": 0.7004,
            "mdice": 0.8195,
            "std_miou": None,
            "per_class_iou": {"tumor": 0.840, "stroma": 0.735, "inflammatory": 0.671, "necrosis": 0.726, "other": 0.531},
            "scope": "Official 6-hospital test, 5-model ensemble (TTA = 1)",
            "protocol": "Native 5-class BCSS_256 pipeline, 8,455 tiles",
        },
    },
}
MODEL_ORDER = ["unet_r34_a", "segformer_b2", "pfm_adapter", "unet_r34_b", "segformer_b3", "ensemble_c"]

ENSEMBLE_C_SPEC = [
    ("exp10_ctx512_segformer_b4", 0.30, 512, "segformer", "mit_b4"),
    ("exp9_ctx512_segformer_b3_lovasz", 0.25, 512, "segformer", "mit_b3"),
    ("exp11_ctx512_upernet_convnext_b_lovasz", 0.20, 512, "upernet", "tu-convnext_base.fb_in22k_ft_in1k"),
    ("exp6_segformer_mit_b3", 0.125, 256, "segformer", "mit_b3"),
    ("exp5_unetpp_convnext_s", 0.125, 256, "unetplusplus", "tu-convnext_small.fb_in22k_ft_in1k"),
]


# ---------------------------------------------------------------------------
# Tensor helpers
# ---------------------------------------------------------------------------
def to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    arr = img_uint8.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


def prob_to_mask(prob: torch.Tensor) -> np.ndarray:
    return prob.argmax(dim=1).to(torch.uint8).cpu().numpy()


def load_gt5(filename: str) -> np.ndarray:
    raw = np.asarray(Image.open(VAL_MASK / filename).convert("L"), dtype=np.int64)
    return LUT_5CLS[raw].astype(np.uint8)


def load_image(filename: str) -> np.ndarray:
    return np.asarray(Image.open(VAL_IMG / filename).convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(gt5: np.ndarray, pred5: np.ndarray) -> dict:
    """Per-image 5-class IoU/Dice with a void column for WS-A 'undetermined' predictions."""
    valid = gt5 != IGNORE
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise ValueError("Patch has no valid ground-truth pixels")
    t = gt5[valid].astype(np.int64)
    p = pred5[valid].astype(np.int64)
    p = np.clip(p, 0, 5)
    conf = np.bincount(t * 6 + p, minlength=5 * 6).reshape(5, 6).astype(np.float64)

    per_class = {}
    present_ious, present_dices = [], []
    for c in range(5):
        tp = conf[c, c]
        fp = conf[:, c].sum() - tp
        fn = conf[c, :].sum() - tp  # includes void column (undetermined prediction)
        support = conf[c, :].sum()
        present = support > 0
        if present:
            iou = float(tp / max(tp + fp + fn, 1.0))
            dice = float(2 * tp / max(2 * tp + fp + fn, 1.0))
            prec = float(tp / max(tp + fp, 1.0)) if (tp + fp) > 0 else None
            rec = float(tp / max(tp + fn, 1.0))
            present_ious.append(iou)
            present_dices.append(dice)
        else:
            iou = dice = prec = rec = None
        per_class[CLASS_KEYS[c]] = {
            "label": CLASS_LABELS[CLASS_KEYS[c]],
            "iou": iou,
            "dice": dice,
            "precision": prec,
            "recall": rec,
            "present": bool(present),
            "support_px": int(support),
            "support_pct": float(support / n_valid * 100.0),
        }

    pixel_acc = float(np.trace(conf[:, :5]) / n_valid)
    void_pct = float(conf[:, 5].sum() / n_valid * 100.0)

    # Top confusions (ground truth -> predicted) excluding correct pixels
    confusions = []
    for i in range(5):
        for j in range(6):
            if i == j:
                continue
            cnt = float(conf[i, j])
            if cnt > 0:
                pred_name = "Undetermined (void)" if j == 5 else CLASS_LABELS[CLASS_KEYS[j]]
                confusions.append({
                    "gt": CLASS_LABELS[CLASS_KEYS[i]],
                    "pred": pred_name,
                    "pct": float(cnt / n_valid * 100.0),
                    "void": j == 5,
                })
    confusions.sort(key=lambda x: -x["pct"])

    return {
        "miou": float(np.mean(present_ious)) if present_ious else None,
        "mdice": float(np.mean(present_dices)) if present_dices else None,
        "pixel_acc": pixel_acc,
        "error_rate": 1.0 - pixel_acc,
        "void_pct": void_pct,
        "valid_px": n_valid,
        "ignored_px": int(gt5.size - n_valid),
        "n_present_classes": len(present_ious),
        "per_class": per_class,
        "top_confusions": confusions[:5],
    }


def update_confusion(conf: np.ndarray, gt5: np.ndarray, pred5: np.ndarray) -> np.ndarray:
    valid = gt5 != IGNORE
    if not valid.any():
        return conf
    t = gt5[valid].astype(np.int64)
    p = np.clip(pred5[valid].astype(np.int64), 0, 5)
    conf += np.bincount(t * 6 + p, minlength=5 * 6).reshape(5, 6)
    return conf


def metrics_from_confusion(conf: np.ndarray) -> dict:
    conf = conf.astype(np.float64)
    n = conf.sum()
    per = {}
    ious, dices = [], []
    for c in range(5):
        tp = conf[c, c]
        fp = conf[:, c].sum() - tp
        fn = conf[c, :].sum() - tp
        support = conf[c, :].sum()
        if support > 0:
            iou = tp / max(tp + fp + fn, 1.0)
            dice = 2 * tp / max(2 * tp + fp + fn, 1.0)
            ious.append(iou); dices.append(dice)
        else:
            iou = dice = None
        per[CLASS_KEYS[c]] = {
            "iou": None if iou is None else float(iou),
            "dice": None if dice is None else float(dice),
            "support_px": int(support),
        }
    return {
        "miou": float(np.mean(ious)) if ious else None,
        "mdice": float(np.mean(dices)) if dices else None,
        "pixel_acc": float(np.trace(conf[:, :5]) / max(n, 1.0)),
        "valid_px": int(n),
        "per_class": per,
        "confusion": conf.astype(int).tolist(),
    }


# ---------------------------------------------------------------------------
# Model manager
# ---------------------------------------------------------------------------
class ModelManager:
    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self._lock = threading.Lock()
        self._models: dict[str, torch.nn.Module] = {}
        self._local = threading.local()
        self.loaded = False
        self.load_seconds = None

    def _load_ckpt(self, path: Path) -> dict:
        return torch.load(path, map_location="cpu", weights_only=False)

    def _add(self, key: str, model: torch.nn.Module):
        model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._models[key] = model

    def load_all(self, verbose: bool = True):
        if self.loaded:
            return
        t0 = time.perf_counter()
        if verbose:
            print("[demo] Loading Workstream A checkpoints...", flush=True)
        for key, arm, run in [
            ("a_unet", "unet_r34", "T0.2_unet_r34_S2f0_s0"),
            ("a_segformer", "segformer_b2", "T0.2_segformer_b2_S2f0_s0"),
            ("a_pfm", "pfm_adapter", "T0.2_pfm_adapter_S2f0_s0"),
        ]:
            ck = self._load_ckpt(A_RUNS / run / "final.pt")
            model = build_a_model(arm, 20)
            model.load_state_dict(ck["model"], strict=True)
            self._add(key, model)

        if verbose:
            print("[demo] Loading Workstream B checkpoints...", flush=True)
        b_specs = [
            ("b_unet", "exp1_baseline_unet_r34_ce", "unet", "resnet34"),
            ("b_exp9", "exp9_ctx512_segformer_b3_lovasz", "segformer", "mit_b3"),
            ("b_exp10", "exp10_ctx512_segformer_b4", "segformer", "mit_b4"),
            ("b_exp11", "exp11_ctx512_upernet_convnext_b_lovasz", "upernet", "tu-convnext_base.fb_in22k_ft_in1k"),
            ("b_exp6", "exp6_segformer_mit_b3", "segformer", "mit_b3"),
            ("b_exp5", "exp5_unetpp_convnext_s", "unetplusplus", "tu-convnext_small.fb_in22k_ft_in1k"),
        ]
        for key, exp, arch, encoder in b_specs:
            ck = self._load_ckpt(B_RUNS / exp / "best.pt")
            model = build_b_model(arch, encoder, 5)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            self._add(key, model)

        self.loaded = True
        self.load_seconds = time.perf_counter() - t0
        if verbose:
            print(f"[demo] All models loaded in {self.load_seconds:.1f}s on {self.device}", flush=True)

    # -- low-level forward helpers (batch capable) --------------------------
    @torch.inference_mode()
    def _fwd_a_logits(self, key: str, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
            return self._models[key](x)

    @torch.inference_mode()
    def fwd_b_logits(self, key: str, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
            out = self._models[key](x)
            if out.shape[-2:] != x.shape[-2:]:
                out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return out

    def a_mask(self, key: str, x: torch.Tensor) -> np.ndarray:
        logits = self._fwd_a_logits(key, x).float()
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        idx20 = logits.argmax(1).cpu().numpy()
        return A_20_TO_5[idx20]

    def b_256_probs(self, key: str, tiles: torch.Tensor) -> torch.Tensor:
        """tiles: (B*4, 3, 256, 256) -> probabilities (B, 5, 256, 256, 4) before folding."""
        logits = self.fwd_b_logits(key, tiles).float()
        return F.softmax(logits, dim=1)

    @staticmethod
    def fold_tiles(tiles_probs: torch.Tensor) -> torch.Tensor:
        """(B*4, C, 256, 256) with order TL, TR, BL, BR -> (B, C, 512, 512)."""
        n, c, h, w = tiles_probs.shape
        b = n // 4
        p = tiles_probs.view(b, 2, 2, c, h, w)
        out = torch.empty((b, c, h * 2, w * 2), dtype=tiles_probs.dtype, device=tiles_probs.device)
        out[:, :, :h, :w] = p[:, 0, 0]
        out[:, :, :h, w:] = p[:, 0, 1]
        out[:, :, h:, :w] = p[:, 1, 0]
        out[:, :, h:, w:] = p[:, 1, 1]
        return out

    @staticmethod
    def make_tiles(x: torch.Tensor) -> torch.Tensor:
        """(B, 3, 512, 512) -> (B*4, 3, 256, 256) in TL, TR, BL, BR order."""
        b, c, h, w = x.shape
        t = torch.empty((b, 2, 2, c, h // 2, w // 2), dtype=x.dtype, device=x.device)
        t[:, 0, 0] = x[:, :, : h // 2, : w // 2]
        t[:, 0, 1] = x[:, :, : h // 2, w // 2 :]
        t[:, 1, 0] = x[:, :, h // 2 :, : w // 2]
        t[:, 1, 1] = x[:, :, h // 2 :, w // 2 :]
        return t.reshape(b * 4, c, h // 2, w // 2)

    @torch.inference_mode()
    def ensemble_c_prob(self, x: torch.Tensor, tiles: torch.Tensor) -> torch.Tensor:
        p = None
        for key, w, ds, _, _ in [
            ("b_exp10", 0.30, 512, None, None),
            ("b_exp9", 0.25, 512, None, None),
            ("b_exp11", 0.20, 512, None, None),
        ]:
            prob = F.softmax(self.fwd_b_logits(key, x).float(), dim=1)
            p = prob * w if p is None else p + prob * w
        for key, w in [("b_exp6", 0.125), ("b_exp5", 0.125)]:
            tiles_prob = F.softmax(self.fwd_b_logits(key, tiles).float(), dim=1)
            p = p + self.fold_tiles(tiles_prob) * w
        return p

    def predict_batch(self, model_id: str, x: torch.Tensor) -> np.ndarray:
        """Return uint8 predicted 5-class mask(s) (B, 512, 512) for one model id."""
        if model_id == "unet_r34_a":
            return self.a_mask("a_unet", x)
        if model_id == "segformer_b2":
            return self.a_mask("a_segformer", x)
        if model_id == "pfm_adapter":
            return self.a_mask("a_pfm", x)
        if model_id == "unet_r34_b":
            tiles = self.make_tiles(x)
            prob = F.softmax(self.fwd_b_logits("b_unet", tiles).float(), dim=1)
            return prob_to_mask(self.fold_tiles(prob))
        if model_id == "segformer_b3":
            prob = F.softmax(self.fwd_b_logits("b_exp9", x).float(), dim=1)
            return prob_to_mask(prob)
        if model_id == "ensemble_c":
            tiles = self.make_tiles(x)
            prob = self.ensemble_c_prob(x, tiles)
            return prob_to_mask(prob)
        raise KeyError(model_id)

    def predict_single(self, model_id: str, img_uint8: np.ndarray) -> tuple[np.ndarray, float]:
        with self._lock:
            if not self.loaded:
                self.load_all()
            x = to_tensor(img_uint8).unsqueeze(0).to(self.device)
            # First call of a model on each worker thread may pay lazy cuDNN/cuBLAS init;
            # run one unmeasured pass so the reported time is the steady-state latency.
            warmed = getattr(self._local, "warmed", None)
            if warmed is None:
                warmed = set()
                self._local.warmed = warmed
            if model_id not in warmed:
                self.predict_batch(model_id, x)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                warmed.add(model_id)
            torch.cuda.synchronize() if self.device.type == "cuda" else None
            t0 = time.perf_counter()
            pred = self.predict_batch(model_id, x)[0]
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            return pred, ms

    def warmup(self):
        if not self.loaded:
            self.load_all()
        with self._lock:
            dummy = torch.zeros((1, 3, 512, 512), dtype=torch.float32, device=self.device)
            for mid in MODEL_ORDER:
                t0 = time.perf_counter()
                self.predict_batch(mid, dummy)
                torch.cuda.synchronize() if self.device.type == "cuda" else None
                print(f"[demo] warmup {mid}: {(time.perf_counter()-t0)*1000:.0f} ms", flush=True)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=4)
    return buf.getvalue()


def render_layer(mask: np.ndarray, mode: str) -> bytes:
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if mode == "gt":
        valid = mask != IGNORE
        for k, col in CLASS_COLORS.items():
            rgba[valid & (mask == k), :3] = col
            rgba[valid & (mask == k), 3] = 255
    elif mode == "pred":
        for k, col in CLASS_COLORS.items():
            sel = mask == k
            rgba[sel, :3] = col
            rgba[sel, 3] = 255
    else:
        raise ValueError(mode)
    return _png_bytes(rgba)


def render_error(gt5: np.ndarray, pred5: np.ndarray) -> bytes:
    err = (gt5 != IGNORE) & (pred5 != gt5)
    h, w = gt5.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[err, :3] = ERROR_COLOR
    rgba[err, 3] = 235
    return _png_bytes(rgba)


def render_boundary(pred5: np.ndarray) -> bytes:
    b = np.zeros(pred5.shape, dtype=bool)
    b[:, 1:] |= pred5[:, 1:] != pred5[:, :-1]
    b[1:, :] |= pred5[1:, :] != pred5[:-1, :]
    # 2-pixel thick boundary for visibility
    b[:, :-1] |= b[:, 1:].copy()
    b[:-1, :] |= b[1:, :].copy()
    h, w = pred5.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[b, :3] = 20
    rgba[b, 3] = 240
    return _png_bytes(rgba)


# ---------------------------------------------------------------------------
# Result store
# ---------------------------------------------------------------------------
class ResultStore:
    def __init__(self, max_items: int = 240):
        self.max_items = max_items
        self._data: OrderedDict[str, dict[str, bytes]] = OrderedDict()
        self._order = deque()
        self._lock = threading.Lock()

    def put(self, blobs: dict[str, bytes]) -> str:
        rid = uuid.uuid4().hex[:16]
        with self._lock:
            self._data[rid] = blobs
            self._order.append(rid)
            while len(self._order) > self.max_items:
                old = self._order.popleft()
                self._data.pop(old, None)
        return rid

    def get(self, rid: str, name: str) -> bytes | None:
        with self._lock:
            item = self._data.get(rid)
            return None if item is None else item.get(name)


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------
def load_samples() -> list[dict]:
    if not SAMPLES_JSON.exists():
        return []
    return json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))


def get_sample(sample_id: str) -> dict:
    for s in load_samples():
        if s["id"] == sample_id:
            return s
    raise KeyError(sample_id)
