"""Select the 50 demo samples (45 good + 5 hard) from the full test evaluation.

Ranking metric: per-image mIoU of Ensemble C (best overall Workstream B model).
Selection is stratified so good examples cover all 6 hospitals and all tissue classes,
then sorted by score. The 5 worst informative patches are placed at the end.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from inference import CLASS_KEYS, DATA_DIR, VAL_MASK, load_gt5

PER_IMAGE = DATA_DIR / "eval_per_image.json"
OUT = DATA_DIR / "demo_samples.json"

CLASS_LABELS = {"tumor": "Tumor", "stroma": "Stroma", "inflammatory": "Inflammatory", "necrosis": "Necrosis", "other": "Other"}
RARE = ["inflammatory", "necrosis", "other"]


def parse_filename(fn: str) -> dict:
    base = fn.replace(".png", "")
    m = re.match(r"^(TCGA-([A-Z0-9]{2})-([A-Z0-9]{4})-[^_]+)_xmin(\d+)_ymin(\d+)_MPP-([^_]+)_(\d+)_(\d+)_size512$", fn)
    if not m:
        return {"slide_id": base, "patient_id": "", "institute": fn[5:7], "coords": ""}
    slide, inst, pat, x, y, mpp, hh, ww = m.groups()
    return {
        "slide_id": slide,
        "patient_id": f"TCGA-{inst}-{pat}",
        "institute": inst,
        "coords": f"x{x} y{y} ({hh}, {ww})",
    }


def tissue_tag(pcts: dict) -> str:
    ordered = sorted(((k, pcts.get(k, 0.0)) for k in CLASS_KEYS), key=lambda kv: -kv[1])
    top_k, top_v = ordered[0]
    second_k, second_v = ordered[1]
    n_sig = sum(1 for _, v in ordered if v >= 0.10)
    if n_sig >= 3:
        return "Mixed histology"
    if top_v >= 0.60:
        return f"{CLASS_LABELS[top_k]}-dominant"
    if pcts.get("other", 0.0) >= 0.05:
        return "Other-rich"
    if pcts.get("necrosis", 0.0) >= 0.10:
        return "Necrosis focus"
    return f"{CLASS_LABELS[top_k]} + {CLASS_LABELS[second_k]}"


def main():
    rows = json.loads(PER_IMAGE.read_text(encoding="utf-8"))
    print(f"Loaded {len(rows)} evaluated patches")

    for r in rows:
        r["ens"] = r["models"]["ensemble_c"]["miou"]
        r["scores"] = {k: r["models"][k]["miou"] for k in r["models"]}

    def rich(r, min_valid=0.35, min_classes=3, min_share=0.01):
        if r["valid_ratio"] < min_valid:
            return False
        pcts = sorted(r["gt_pcts"].values(), reverse=True)
        return sum(1 for v in pcts if v >= min_share) >= min_classes and pcts[0] >= 0.12

    candidates = [r for r in rows if rich(r)]
    candidates.sort(key=lambda r: -r["ens"])
    print(f"Rich candidates: {len(candidates)}")
    scores = np.array([r["ens"] for r in candidates])
    print("Score quantiles:", {q: round(float(np.quantile(scores, q)) * 100, 2) for q in (0.1, 0.25, 0.5, 0.75, 0.9)})

    good_pool = [r for r in candidates if r["ens"] >= np.quantile(scores, 0.55)]
    print(f"Good pool size: {len(good_pool)}")

    chosen = []
    chosen_set = set()

    def add(r):
        if r["filename"] in chosen_set or len(chosen) >= 45:
            return
        chosen.append(r)
        chosen_set.add(r["filename"])

    # 1) hospital coverage: up to 5 per institute
    for inst in ["E2", "EW", "GM", "LL", "OL", "S3"]:
        count = sum(1 for r in chosen if r["institute"] == inst)
        for r in good_pool:
            if count >= 5:
                break
            if r["institute"] == inst and r["filename"] not in chosen_set:
                add(r)
                count += 1

    # 2) rare-class coverage
    for key in RARE:
        need = max(0, 5 - sum(1 for r in chosen if r["gt_pcts"].get(key, 0.0) >= 0.03))
        picked = 0
        for r in good_pool:
            if picked >= need:
                break
            if r["filename"] in chosen_set:
                continue
            if r["gt_pcts"].get(key, 0.0) >= 0.04:
                add(r)
                picked += 1

    # 3) fill with highest-scoring remaining
    for r in good_pool:
        if len(chosen) >= 45:
            break
        add(r)

    # Fallback if a quota could not be met
    if len(chosen) < 45:
        for r in candidates:
            if len(chosen) >= 45:
                break
            add(r)

    chosen.sort(key=lambda r: -r["ens"])

    # Hard cases: worst Ensemble C mIoU among informative patches
    hard_candidates = [r for r in candidates if r["valid_ratio"] >= 0.30]
    # remove any accidental overlap (none expected because hard score is much lower)
    hard_candidates = [r for r in hard_candidates if r["filename"] not in chosen_set]
    hard_candidates.sort(key=lambda r: r["ens"])
    hard = hard_candidates[:5]
    hard.sort(key=lambda r: r["ens"])

    print("\nGood selected:", len(chosen), "| score range", f"{chosen[-1]['ens']*100:.1f}% - {chosen[0]['ens']*100:.1f}%")
    print("Institutes in good:", {i: sum(1 for r in chosen if r['institute'] == i) for i in sorted({r['institute'] for r in chosen})})
    for key in RARE:
        print(f"  good with {key} >= 4%:", sum(1 for r in chosen if r['gt_pcts'].get(key, 0.0) >= 0.04))
    print("Hard selected:")
    for r in hard:
        print(f"  {r['filename']} | inst {r['institute']} | ens mIoU {r['ens']*100:.1f}% | valid {r['valid_ratio']*100:.0f}% | pcts", {k: round(v * 100, 1) for k, v in r["gt_pcts"].items()})

    out = []
    for gi, r in enumerate(chosen):
        meta = parse_filename(r["filename"])
        ordered = sorted(((k, r["gt_pcts"].get(k, 0.0)) for k in CLASS_KEYS), key=lambda kv: -kv[1])
        tag = tissue_tag(r["gt_pcts"])
        reason = (
            f"Ensemble C reaches {r['ens']*100:.1f}% mIoU on this patch; "
            f"{CLASS_LABELS[ordered[0][0]]} {ordered[0][1]*100:.0f}%"
            + (f", {CLASS_LABELS[ordered[1][0]]} {ordered[1][1]*100:.0f}%." if ordered[1][1] >= 0.05 else ".")
        )
        out.append({
            "id": f"s{len(out)+1:02d}",
            "order": len(out),
            "group": "good",
            "good_index": gi + 1,
            "hard_index": None,
            "label": f"Good example {gi+1:02d}",
            "filename": r["filename"],
            "institute": meta["institute"],
            "slide_id": meta["slide_id"],
            "patient_id": meta["patient_id"],
            "coords": meta["coords"],
            "valid_ratio": round(r["valid_ratio"], 4),
            "gt_pcts": {k: round(float(r["gt_pcts"].get(k, 0.0)), 4) for k in CLASS_KEYS},
            "tissue_tag": tag,
            "reason": reason,
            "selection_score_ens_c_miou": round(float(r["ens"]), 4),
        })

    for hi, r in enumerate(hard):
        meta = parse_filename(r["filename"])
        ordered = sorted(((k, r["gt_pcts"].get(k, 0.0)) for k in CLASS_KEYS), key=lambda kv: -kv[1])
        tag = tissue_tag(r["gt_pcts"])
        reason = (
            f"Hard case: Ensemble C reaches only {r['ens']*100:.1f}% mIoU; "
            f"{CLASS_LABELS[ordered[0][0]]} {ordered[0][1]*100:.0f}%"
            + (f" and {CLASS_LABELS[ordered[1][0]]} {ordered[1][1]*100:.0f}% are easily confused." if ordered[1][1] >= 0.05 else ".")
        )
        out.append({
            "id": f"s{len(out)+1:02d}",
            "order": len(out),
            "group": "hard",
            "good_index": None,
            "hard_index": hi + 1,
            "label": f"Hard case {hi+1} / 5",
            "filename": r["filename"],
            "institute": meta["institute"],
            "slide_id": meta["slide_id"],
            "patient_id": meta["patient_id"],
            "coords": meta["coords"],
            "valid_ratio": round(r["valid_ratio"], 4),
            "gt_pcts": {k: round(float(r["gt_pcts"].get(k, 0.0)), 4) for k in CLASS_KEYS},
            "tissue_tag": tag,
            "reason": reason,
            "selection_score_ens_c_miou": round(float(r["ens"]), 4),
        })

    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {OUT} with {len(out)} samples ({sum(1 for s in out if s['group']=='good')} good + {sum(1 for s in out if s['group']=='hard')} hard)")


if __name__ == "__main__":
    main()
