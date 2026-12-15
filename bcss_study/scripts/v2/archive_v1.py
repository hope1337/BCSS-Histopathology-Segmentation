"""Archive v1 artefacts read-only into outputs/v1/ (copies; .pt checkpoints stay in outputs/runs
because the per-image confusion .npz files carry every number used downstream)."""
from __future__ import annotations

import shutil
import stat
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "outputs"
DST = SRC / "v1"
KEEP = ["metrics.json", "metrics_test.json", "test_confusions.npz", "config.yaml", "train.log"]


def main() -> None:
    if DST.exists():
        print("outputs/v1 already exists; making it read-only")
    else:
        (DST / "runs").mkdir(parents=True, exist_ok=True)
        for run in sorted((SRC / "runs").iterdir()):
            if not run.is_dir():
                continue
            for f in KEEP:
                p = run / f
                if p.exists():
                    shutil.copy2(p, DST / "runs" / run.name / f) if (DST / "runs" / run.name).exists() else (
                        (DST / "runs" / run.name).mkdir(parents=True, exist_ok=True),
                        shutil.copy2(p, DST / "runs" / run.name / f))
        for d in ["tables", "figures"]:
            if (SRC / d).exists():
                shutil.copytree(SRC / d, DST / d)
        for f in ["diagnosis.md", "data_report.md", "deviations.md"]:
            if (SRC / f).exists():
                shutil.copy2(SRC / f, DST / f)
        if (REPO / "SUMMARY.md").exists():
            shutil.copy2(REPO / "SUMMARY.md", DST / "SUMMARY_v1.md")
        (DST / "README_ARCHIVE.md").write_text(
            "# v1 archive (read-only)\n\n"
            "Copied from outputs/ on 2026-12-14 before the v2 study started.\n"
            "Included per run: metrics.json, metrics_test.json, test_confusions.npz, config.yaml, train.log.\n"
            "Model weight files (*.pt, 8.2 GB) are NOT duplicated: every reported number is derived from\n"
            "test_confusions.npz, so nothing in this archive needs the weights.\n"
            "Also included: tables/, figures/, diagnosis.md, data_report.md, deviations.md, SUMMARY_v1.md.\n",
            encoding="utf-8")
    # make read-only
    n = 0
    for p in DST.rglob("*"):
        if p.is_file():
            p.chmod(p.stat().st_mode & ~stat.S_IWRITE)
            n += 1
    print(f"archived {n} files read-only in {DST}")


if __name__ == "__main__":
    main()
