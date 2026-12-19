#!/usr/bin/env python3
"""Build enhanced gate images + YOLO detection and pose(keypoint) label sets.

- data/gate_dataset_enhanced : CLAHE-enhanced copies of all gate images (same labels)
- data/gate_pose_dataset     : enhanced images + 4-corner YOLO-pose labels
Metadata with 4 projected corners: data/meta_gate/frames.jsonl
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from underwater_enhance import enhance_underwater  # noqa: E402

W, H = 1280, 720
SRC = ROOT / "data" / "gate_dataset"
ENH = ROOT / "data" / "gate_dataset_enhanced"
POSE = ROOT / "data" / "gate_pose_dataset"
META = ROOT / "data" / "meta_gate" / "frames.jsonl"


def main():
    meta = {}
    for line in META.read_text().splitlines():
        m = json.loads(line)
        meta[Path(m["image"]).stem] = m
    for base in (ENH, POSE):
        for sp in ("train", "val", "test"):
            (base / "images" / sp).mkdir(parents=True, exist_ok=True)
            (base / "labels" / sp).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    errs = []
    examples = []
    for sp in ("train", "val", "test"):
        paths = sorted((SRC / "images" / sp).glob("*.jpg"))
        for i, p in enumerate(paths):
            img = cv2.imread(str(p))
            enh = enhance_underwater(img)
            ep = ENH / "images" / sp / p.name
            cv2.imwrite(str(ep), enh, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            lp = SRC / "labels" / sp / (p.stem + ".txt")
            shutil.copyfile(lp, ENH / "labels" / sp / (p.stem + ".txt"))
            # pose image (hardlink if possible to save disk)
            pp = POSE / "images" / sp / p.name
            if pp.exists():
                pp.unlink()
            try:
                os.link(ep, pp)
            except Exception:
                shutil.copyfile(ep, pp)
            m = meta.get(p.stem)
            if m is None:
                errs.append(f"no meta for {p.name}")
                continue
            gts = []
            for line in lp.read_text().strip().splitlines():
                if line.strip():
                    q = line.split()
                    gts.append((float(q[1]), float(q[2]), float(q[3]), float(q[4])))
            if len(gts) != len(m["boxes"]):
                errs.append(f"label/meta count mismatch {p.name}: {len(gts)} vs {len(m['boxes'])}")
                continue
            pose_lines = []
            for g, b in zip(gts, m["boxes"]):
                cx, cy, bw, bh = g
                pts = b.get("pts", [])
                if len(pts) != 4:
                    errs.append(f"missing corners {p.name}")
                    continue
                # sanity: label box should match meta xyxy
                x1, y1, x2, y2 = b["xyxy"]
                if abs((x1 + x2) / 2 / W - cx) > 0.002 or abs((y1 + y2) / 2 / H - cy) > 0.002:
                    errs.append(f"label/meta box mismatch {p.name}")
                vals = [f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
                for (kx, ky) in pts:
                    vals += [f"{kx / W:.6f}", f"{ky / H:.6f}", "2"]
                pose_lines.append("0 " + " ".join(vals))
            (POSE / "labels" / sp / (p.stem + ".txt")).write_text(
                ("\n".join(pose_lines) + "\n") if pose_lines else "", encoding="utf-8")
            n += 1
            if sp in ("val", "test") and i in (15, 40) and p.name.startswith(
                    ("val_04", "test_04", "val_01", "test_01")):
                ex = np.hstack([cv2.resize(img, (640, 360)), cv2.resize(enh, (640, 360))])
                cv2.putText(ex, f"{p.name}  original | CLAHE-enhanced", (10, 350),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                examples.append(ex)
    # data yaml files
    (ENH / "data.yaml").write_text(
        "path: data/gate_dataset_enhanced\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: gate\n",
        encoding="utf-8")
    (ROOT / "optional_gate" / "data_enhanced.yaml").write_text(
        (ENH / "data.yaml").read_text(), encoding="utf-8")
    (POSE / "data.yaml").write_text(
        "path: data/gate_pose_dataset\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: gate\n"
        "kpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\n", encoding="utf-8")
    (ROOT / "optional_gate" / "data_pose.yaml").write_text(
        (POSE / "data.yaml").read_text(), encoding="utf-8")
    if examples:
        out = ROOT / "optional_gate" / "results" / "enhancement_examples.jpg"
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), np.vstack(examples))
    print(f"done: {n} images enhanced in {time.time()-t0:.1f}s; errors={len(errs)}; "
          f"examples={len(examples)}")
    if errs:
        print("ERRORS:", errs[:10])


if __name__ == "__main__":
    main()
