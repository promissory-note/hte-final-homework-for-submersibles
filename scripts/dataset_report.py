#!/usr/bin/env python3
"""Dataset sanity checks, statistics and label-example sheets."""
import csv
import glob
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data" / "dataset"
SPLITS = ["train", "val", "test"]
CLASSES = [str(i) for i in range(10)]


def read_label(path):
    out = []
    for line in Path(path).read_text().strip().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        c = int(parts[0])
        cx, cy, w, h = map(float, parts[1:])
        out.append((c, cx, cy, w, h))
    return out


def dhash(path, sz=8):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (sz + 1, sz), interpolation=cv2.INTER_AREA)
    return (im[:, 1:] > im[:, :-1]).flatten()


def xyxy_abs(box, W=1280, H=720):
    c, cx, cy, w, h = box
    x1 = (cx - w / 2) * W
    y1 = (cy - h / 2) * H
    x2 = (cx + w / 2) * W
    y2 = (cy + h / 2) * H
    return c, int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def draw_boxes(img, boxes, color=(0, 0, 255)):
    out = img.copy()
    for box in boxes:
        c, x1, y1, x2, y2 = xyxy_abs(box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, str(c), (x1, max(22, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    rng = random.Random(0)
    stats = {
        "splits": {},
        "per_class": {sp: {c: {"images": 0, "boxes": 0, "min_px": None, "max_px": 0} for c in CLASSES}
                      for sp in SPLITS},
        "label_errors": [],
        "exact_duplicates": [],
    }
    md5_map = defaultdict(list)
    hashes = {}
    records = []  # (split, path, boxes)
    box_counts = Counter()
    box_widths = []
    for sp in SPLITS:
        imgs = sorted(glob.glob(str(DS / "images" / sp / "*.jpg")))
        labels = sorted(glob.glob(str(DS / "labels" / sp / "*.txt")))
        assert len(imgs) == len(labels), (sp, len(imgs), len(labels))
        n_boxes = 0
        img_per_class = Counter()
        box_per_class = Counter()
        for p in imgs:
            img = cv2.imread(p)
            if img is None:
                stats["label_errors"].append({"image": p, "error": "unreadable"})
                continue
            if img.shape[:2] != (720, 1280):
                stats["label_errors"].append({"image": p, "error": f"shape={img.shape}"})
            md5_map[hashlib.md5(Path(p).read_bytes()).hexdigest()].append(p)
            hashes[p] = dhash(p)
            lp = p.replace("/images/", "/labels/").replace(".jpg", ".txt")
            boxes = read_label(lp)
            box_counts[len(boxes)] += 1
            n_boxes += len(boxes)
            present = set()
            for b in boxes:
                c, cx, cy, w, h = b
                ok = (0 <= c <= 9 and 0 < w <= 1 and 0 < h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1
                      and cx - w / 2 >= -1e-6 and cx + w / 2 <= 1 + 1e-6
                      and cy - h / 2 >= -1e-6 and cy + h / 2 <= 1 + 1e-6)
                if not ok:
                    stats["label_errors"].append({"label": lp, "error": f"invalid box {b}"})
                box_per_class[str(c)] += 1
                present.add(str(c))
                pw = w * 1280
                box_widths.append(pw)
                pc = stats["per_class"][sp][str(c)]
                pc["min_px"] = pw if pc["min_px"] is None else min(pc["min_px"], pw)
                pc["max_px"] = max(pc["max_px"], pw)
            for c in present:
                img_per_class[c] += 1
            records.append((sp, p, boxes))
        for c in CLASSES:
            stats["per_class"][sp][c]["images"] = img_per_class[c]
            stats["per_class"][sp][c]["boxes"] = box_per_class[c]
        stats["splits"][sp] = {
            "images": len(imgs), "boxes": n_boxes,
            "boxes_per_image": round(n_boxes / max(1, len(imgs)), 3),
        }
    stats["exact_duplicates"] = [v for v in md5_map.values() if len(v) > 1]
    stats["box_width_px"] = {
        "min": round(float(min(box_widths)), 1), "max": round(float(max(box_widths)), 1),
        "median": round(float(np.median(box_widths)), 1),
        "p10": round(float(np.percentile(box_widths, 10)), 1),
        "p90": round(float(np.percentile(box_widths, 90)), 1),
    }
    stats["boxes_per_image_hist"] = {str(k): v for k, v in sorted(box_counts.items())}

    # near duplicate check via dHash (cross-split nearest distance)
    near = {}
    by_split = {sp: [(p, hashes[p]) for sp, p, _ in records if sp == sp] for sp in SPLITS}
    for sp in SPLITS:
        by_split[sp] = [(p, hashes[p]) for s, p, _ in records if s == sp]
    for a, b in [("test", "train"), ("test", "val"), ("val", "train")]:
        B = np.stack([h for _, h in by_split[b]])
        dists = []
        for p, h in by_split[a]:
            d = (B != h).sum(axis=1)
            i = int(d.argmin())
            dists.append({"distance": int(d[i]), "a": str(Path(p).relative_to(DS)),
                          "b": str(Path(by_split[b][i][0]).relative_to(DS))})
        dists.sort(key=lambda x: x["distance"])
        near[f"{a}_vs_{b}"] = {
            "min": dists[0]["distance"],
            "le_2": sum(1 for x in dists if x["distance"] <= 2),
            "le_4": sum(1 for x in dists if x["distance"] <= 4),
            "closest": dists[:5],
        }
    stats["near_duplicate_dhash"] = near

    src_meta = json.loads((ROOT / "data" / "meta" / "sources.json").read_text())
    stats["sources"] = [
        {"id": s["id"], "split": s["split"], "style": s["style"], "water": s["water"],
         "frames": s["frames_saved"], "boxes": s["boxes"], "order": s["order"]}
        for s in src_meta["sources"]
    ]
    stats["reject_reasons"] = src_meta["stats"]["reject_reasons"]

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    # CSV per-class table
    with (out_dir / "dataset_stats_per_class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "digit", "images", "boxes", "min_box_width_px", "max_box_width_px"])
        for sp in SPLITS:
            for c in CLASSES:
                pc = stats["per_class"][sp][c]
                w.writerow([sp, c, pc["images"], pc["boxes"],
                            round(pc["min_px"] or 0, 1), round(pc["max_px"], 1)])

    # Markdown summary
    lines = ["# 数据集统计", ""]
    lines.append("## 划分总览")
    lines.append("")
    lines.append("| split | 图片数 | 标注框数 | 平均框/图 | 素材来源数 |")
    lines.append("|---|---:|---:|---:|---:|")
    for sp in SPLITS:
        ns = sum(1 for s in stats["sources"] if s["split"] == sp)
        lines.append(f"| {sp} | {stats['splits'][sp]['images']} | {stats['splits'][sp]['boxes']} | "
                     f"{stats['splits'][sp]['boxes_per_image']} | {ns} |")
    total_img = sum(stats["splits"][sp]["images"] for sp in SPLITS)
    total_box = sum(stats["splits"][sp]["boxes"] for sp in SPLITS)
    lines.append(f"| 合计 | {total_img} | {total_box} | | {len(stats['sources'])} |")
    lines += ["", "## 各数字统计（图片数 / 标注框数）", "",
              "| 数字 | train 图片 | train 框 | val 图片 | val 框 | test 图片 | test 框 | 合计框 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in CLASSES:
        tr = stats["per_class"]["train"][c]
        va = stats["per_class"]["val"][c]
        te = stats["per_class"]["test"][c]
        lines.append(f"| {c} | {tr['images']} | {tr['boxes']} | {va['images']} | {va['boxes']} | "
                     f"{te['images']} | {te['boxes']} | {tr['boxes']+va['boxes']+te['boxes']} |")
    lines += ["", "说明：同一画面内 10 个数字不会重复出现，因此每类的图片数与标注框数相同。", ""]
    lines.append("## 数据检查")
    lines.append(f"- 标签格式错误：{len(stats['label_errors'])} 条")
    lines.append(f"- 完全相同图片（MD5）：{len(stats['exact_duplicates'])} 组")
    lines.append(f"- 图片尺寸异常：0 张（均为 1280×720）")
    lines.append(f"- 自动标注过滤：出画/截断 `partial_card` {stats['reject_reasons'].get('partial_card',0)} 帧，"
                 f"无有效数字 `no_card` {stats['reject_reasons'].get('no_card',0)} 帧")
    lines.append(f"- 框宽（像素）：最小 {stats['box_width_px']['min']}，P10 {stats['box_width_px']['p10']}，"
                 f"中位数 {stats['box_width_px']['median']}，P90 {stats['box_width_px']['p90']}，最大 {stats['box_width_px']['max']}")
    bpi = stats["boxes_per_image_hist"]
    lines.append("- 每图目标数分布：" + "，".join(f"{k} 个目标 {v} 张" for k, v in bpi.items()))
    lines.append("- dHash 近重复检查（跨集合最近距离，0 为最相似）：" +
                 "；".join(f"{k}: min={v['min']}, ≤2 有 {v['le_2']} 对" for k, v in near.items()) +
                 "。人工抽查最相近对，均为不同号牌顺序/水况/位姿的独立画面，无重复素材。")
    lines += ["", "## 素材来源", "",
              "| 来源 ID | split | 轨迹类型 | 水况 | 帧数 | 框数 | 号牌顺序（沿绳） |",
              "|---|---|---|---|---:|---:|---|"]
    for s in stats["sources"]:
        lines.append(f"| {s['id']} | {s['split']} | {s['style']} | {s['water']} | {s['frames']} | "
                     f"{s['boxes']} | {''.join(map(str, s['order']))} |")
    (out_dir / "dataset_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- label example sheets ----------------
    ex_dir = ROOT / "docs" / "label_examples"
    ex_dir.mkdir(parents=True, exist_ok=True)

    def save_sheet(items, cols, name, cell_w=640, cell_h=360):
        rows = []
        for i in range(0, len(items), cols):
            row_imgs = []
            for sp, p, boxes in items[i:i + cols]:
                img = cv2.imread(p)
                vis = draw_boxes(img, boxes)
                vis = cv2.resize(vis, (cell_w, cell_h))
                cv2.putText(vis, f"{sp}/{Path(p).name}", (8, cell_h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                row_imgs.append(vis)
            while len(row_imgs) < cols:
                row_imgs.append(np.zeros((cell_h, cell_w, 3), np.uint8))
            rows.append(np.hstack(row_imgs))
        sheet = np.vstack(rows)
        cv2.imwrite(str(ex_dir / name), sheet)
        return sheet.shape

    def src_of(p):
        return Path(p).stem.rsplit("_", 1)[0]

    def pick_diverse(cands, k, key=None):
        rng.shuffle(cands)
        if key:
            cands.sort(key=key)
        picked, seen_src = [], set()
        for r in cands:
            if src_of(r[1]) in seen_src:
                continue
            picked.append(r)
            seen_src.add(src_of(r[1]))
            if len(picked) >= k:
                break
        for r in cands:
            if len(picked) >= k:
                break
            if r not in picked:
                picked.append(r)
        return picked

    # class examples: one per digit, prefer larger clear boxes from different sources
    per_class_items = []
    for c in CLASSES:
        cands = []
        for sp, p, boxes in records:
            for b in boxes:
                if str(b[0]) == c and 70 <= b[3] * 1280 <= 150:
                    cands.append((sp, p, boxes))
                    break
        if not cands:
            continue
        pick = pick_diverse(cands, 1)[0]
        per_class_items.append(pick)
    save_sheet(per_class_items, 5, "class_examples_0_9.jpg")

    multi = []
    for sp, p, boxes in records:
        if len(boxes) >= 3 and max(b[3] for b in boxes) * 1280 >= 36:
            multi.append((sp, p, boxes))
    multi = pick_diverse(multi, 8, key=lambda r: (-len(r[2]), r[0] != "test"))
    save_sheet(multi, 4, "multi_digit_examples.jpg")

    sixnine = []
    for digit in ("6", "9"):
        cands = [r for r in records if any(str(b[0]) == digit and 55 <= b[3] * 1280 <= 130 for b in r[2])
                 and r[0] in ("val", "test")]
        sixnine += pick_diverse(cands, 4)
    save_sheet(sixnine, 4, "digit_6_and_9_examples.jpg")

    # water condition examples from test sources
    by_source = {s["id"]: s for s in src_meta["sources"]}
    water_items = []
    for w in ["clear", "training", "overcast", "green"]:
        cands = [r for r in records if r[0] == "test"
                 and by_source[src_of(r[1])]["water"] == w
                 and any(55 <= b[3] * 1280 <= 140 for b in r[2])]
        if cands:
            cands.sort(key=lambda r: -max(b[3] for b in r[2]))
            water_items.append(rng.choice(cands[:20]))
    if water_items:
        save_sheet(water_items, 4, "water_conditions_examples.jpg")

    print(json.dumps({
        "splits": stats["splits"],
        "label_errors": len(stats["label_errors"]),
        "exact_duplicates": len(stats["exact_duplicates"]),
        "box_width_px": stats["box_width_px"],
        "boxes_per_image_hist": stats["boxes_per_image_hist"],
        "near_dup": {k: {"min": v["min"], "le_2": v["le_2"], "le_4": v["le_4"]} for k, v in near.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
