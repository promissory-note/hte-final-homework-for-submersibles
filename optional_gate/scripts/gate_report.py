#!/usr/bin/env python3
"""Gate dataset statistics, sanity checks and label-example sheets."""
import glob
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data" / "gate_dataset"
OUT = ROOT / "optional_gate" / "results"
EX = OUT / "label_examples"


def read_label(path):
    out = []
    for line in Path(path).read_text().strip().splitlines():
        if not line.strip():
            continue
        p = line.split()
        c = int(p[0])
        cx, cy, w, h = map(float, p[1:])
        out.append((c, cx, cy, w, h))
    return out


def box_xyxy(b, W=1280, H=720):
    c, cx, cy, w, h = b
    return c, int(round((cx - w / 2) * W)), int(round((cy - h / 2) * H)), \
        int(round((cx + w / 2) * W)), int(round((cy + h / 2) * H))


def main():
    OUT.mkdir(exist_ok=True)
    EX.mkdir(parents=True, exist_ok=True)
    meta = {}
    for line in (ROOT / "data/meta_gate/frames.jsonl").read_text().splitlines():
        m = json.loads(line)
        meta[Path(m["image"]).stem] = m
    stats = {"splits": {}, "errors": [], "exact_duplicates": 0, "per_source": []}
    md5s = defaultdict(list)
    records = []
    gate_depths = []
    frontal_depths = []
    for sp in ("train", "val", "test"):
        imgs = sorted(glob.glob(str(DS / "images" / sp / "*.jpg")))
        n_boxes = 0
        n_neg = 0
        n_multi = 0
        box_w = []
        for p in imgs:
            md5s[hashlib.md5(Path(p).read_bytes()).hexdigest()].append(p)
            lp = p.replace("/images/", "/labels/").replace(".jpg", ".txt")
            boxes = read_label(lp)
            if len(boxes) == 0:
                n_neg += 1
            if len(boxes) >= 2:
                n_multi += 1
            n_boxes += len(boxes)
            for b in boxes:
                c, x1, y1, x2, y2 = box_xyxy(b)
                if c != 0 or x1 < 0 or y1 < 0 or x2 > 1280 or y2 > 720 or (x2 - x1) <= 0 or (y2 - y1) <= 0:
                    stats["errors"].append({"image": p, "box": b})
                box_w.append(x2 - x1)
            records.append((sp, p, boxes, meta.get(Path(p).stem, {})))
            fm = meta.get(Path(p).stem, {})
            for bm in fm.get("boxes", []):
                gate_depths.append(bm["depth_z"])
                if bm["frontal_deg"] <= 8:
                    frontal_depths.append(bm["depth_z"])
        stats["splits"][sp] = {
            "images": len(imgs), "boxes": n_boxes, "negative_images": n_neg,
            "multi_gate_images": n_multi, "boxes_per_image": round(n_boxes / max(1, len(imgs)), 3),
            "box_width_px": [round(min(box_w), 1), round(max(box_w), 1)] if box_w else None,
        }
    stats["exact_duplicates"] = sum(1 for v in md5s.values() if len(v) > 1)
    stats["gate_depth_range_m"] = [round(min(gate_depths), 2), round(max(gate_depths), 2)]
    stats["near_frontal_8deg_boxes"] = len(frontal_depths)
    stats["total"] = {k: sum(stats["splits"][sp][k] for sp in ("train", "val", "test"))
                      for k in ("images", "boxes", "negative_images", "multi_gate_images")}
    src = json.loads((ROOT / "data/meta_gate/sources.json").read_text())
    stats["per_source"] = [{k: s[k] for k in ("id", "split", "style", "gate", "water", "images",
                                              "boxes", "multi_gate_images", "negative_images")}
                           for s in src["sources"]]
    stats["fx"] = src["fx"]; stats["fy"] = src["fy"]; stats["cx"] = src["cx"]; stats["cy"] = src["cy"]
    (OUT / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 门框数据集统计", "",
             "| split | 图片数 | 标注框数 | 负样本(无门框) | 多门框同框 | 来源数 |", "|---|---:|---:|---:|---:|---:|"]
    for sp in ("train", "val", "test"):
        s = stats["splits"][sp]
        ns = sum(1 for x in stats["per_source"] if x["split"] == sp)
        lines.append(f"| {sp} | {s['images']} | {s['boxes']} | {s['negative_images']} | {s['multi_gate_images']} | {ns} |")
    t = stats["total"]
    lines += [f"| 合计 | {t['images']} | {t['boxes']} | {t['negative_images']} | {t['multi_gate_images']} | {len(stats['per_source'])} |", "",
              f"- 标签错误：{len(stats['errors'])}；MD5 完全相同重复图：{stats['exact_duplicates']}",
              f"- 门框光轴深度范围（由 3D 真值计算）：{stats['gate_depth_range_m'][0]}–{stats['gate_depth_range_m'][1]} m",
              f"- 近似正对（frontal_deg ≤ 8°）标注框数量：{stats['near_frontal_8deg_boxes']}（用于深度/角度误差评估）",
              "- 标注框定义：门框四根红色横/竖管轴线交点（局部坐标 x=±0.75 m，y=0.6/1.8 m，z=0），与 1.5 m×1.2 m 的门框净尺寸一致。", "",
              "## 来源明细", "",
              "| 来源 | split | 轨迹 | 门 | 水况 | 图片 | 框 | 多门框 | 负样本 |", "|---|---|---|---:|---|---:|---:|---:|---:|"]
    for s in stats["per_source"]:
        lines.append(f"| {s['id']} | {s['split']} | {s['style']} | {s['gate']} | {s['water']} | "
                     f"{s['images']} | {s['boxes']} | {s['multi_gate_images']} | {s['negative_images']} |")
    (OUT / "dataset_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # example sheets
    def draw(sp, p, boxes, fm, canvas_w=640, canvas_h=360):
        img = cv2.imread(p)
        for b in boxes:
            c, x1, y1, x2, y2 = box_xyxy(b)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(img, "gate", (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)
        # annotate GT depth/theta from metadata
        if fm.get("boxes"):
            txt = " | ".join(f"Z={b['depth_z']:.2f}m th={b['theta_deg']:+.1f}deg" for b in fm["boxes"])
            cv2.putText(img, txt, (10, 712), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return cv2.resize(img, (canvas_w, canvas_h))

    def save_sheet(items, cols, name):
        tiles = []
        for sp, p, boxes, fm in items:
            t = draw(sp, p, boxes, fm)
            cv2.putText(t, f"{sp}/{Path(p).name}", (8, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        rows = []
        for i in range(0, len(tiles), cols):
            row = tiles[i:i + cols]
            while len(row) < cols:
                row.append(np.zeros((360, 640, 3), np.uint8))
            rows.append(np.hstack(row))
        cv2.imwrite(str(EX / name), np.vstack(rows))

    rng = random.Random(0)
    def pick(pred, k, key=None):
        cands = [r for r in records if pred(r)]
        if key:
            cands.sort(key=key)
        rng.shuffle(cands[: max(k * 4, 40)])
        return cands[:k]

    save_sheet(pick(lambda r: r[0] == "test" and r[3].get("style") == "A" and len(r[2]) >= 1, 4,
                    key=lambda r: -r[3]["boxes"][0]["depth_z"] if r[3].get("boxes") else 0),
               4, "frontal_depth_examples.jpg")
    save_sheet(pick(lambda r: len(r[2]) >= 2, 4), 4, "multi_gate_examples.jpg")
    save_sheet(pick(lambda r: r[3].get("style") == "C" and len(r[2]) >= 1, 4), 4, "oblique_examples.jpg")
    save_sheet(pick(lambda r: len(r[2]) == 0, 4), 4, "negative_examples.jpg")
    print(json.dumps({"splits": stats["splits"], "total": stats["total"],
                      "errors": len(stats["errors"]), "exact_duplicates": stats["exact_duplicates"],
                      "gate_depth_range_m": stats["gate_depth_range_m"],
                      "near_frontal_8deg_boxes": stats["near_frontal_8deg_boxes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
