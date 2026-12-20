#!/usr/bin/env python3
"""Detailed per-class evaluation of a YOLO detector with explicit conf/IoU thresholds.

Outputs:
  - overall + per-class correct / misclassified / missed / false-positive counts
  - 10(+background) confusion matrix CSV and PNG
  - optional confidence-threshold sweep
  - annotated error-case images, catalog JSON and a contact sheet
"""
import argparse
import csv
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [str(i) for i in range(10)]
W, H = 1280, 720


def iou_mat(a, b):
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0).astype(np.float32)


def greedy_match(preds, gts, iou_thr):
    """Return list of (pi, gi, iou); unmatched remain unmatched."""
    if not preds or not gts:
        return []
    P = np.array([p["xyxy"] for p in preds], np.float32)
    G = np.array([g["xyxy"] for g in gts], np.float32)
    M = iou_mat(P, G)
    order = np.dstack(np.unravel_index(np.argsort(-M, axis=None), M.shape))[0]
    mp, mg, res = set(), set(), []
    for pi, gi in order:
        if M[pi, gi] < iou_thr:
            break
        pi, gi = int(pi), int(gi)
        if pi in mp or gi in mg:
            continue
        mp.add(pi)
        mg.add(gi)
        res.append((pi, gi, float(M[pi, gi])))
    return res


def load_gt(label_path):
    out = []
    for line in Path(label_path).read_text().strip().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        c = int(parts[0])
        cx, cy, w, h = map(float, parts[1:])
        out.append({
            "cls": c,
            "xyxy": [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H],
        })
    return out


def get_preds(model, paths, imgsz, conf, nms_iou, device, chunk=64, half=False):
    out = {}
    for start in range(0, len(paths), chunk):
        part = paths[start:start + chunk]
        res = model.predict(source=part, imgsz=imgsz, conf=conf, iou=nms_iou,
                            device=device, verbose=False, batch=8, max_det=100,
                            agnostic_nms=True, half=half)
        for p, r in zip(part, res):
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                out[p] = []
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            cf = boxes.conf.cpu().numpy()
            cl = boxes.cls.cpu().numpy().astype(int)
            out[p] = [{"xyxy": xyxy[i].tolist(), "conf": float(cf[i]), "cls": int(cl[i])}
                      for i in range(len(cf))]
    return out


def annotate_error(img, gts, match, preds, err_type, highlight_gt=None, highlight_pred=None):
    vis = img.copy()
    for gi, g in enumerate(gts):
        x1, y1, x2, y2 = map(int, g["xyxy"])
        col = (0, 200, 0) if g["cls"] != 6 and g["cls"] != 9 else (255, 200, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(vis, f"GT {g['cls']}", (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    for pi, p in enumerate(preds):
        x1, y1, x2, y2 = map(int, p["xyxy"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis, f"{p['cls']} {p['conf']:.2f}", (x1, min(H - 8, y2 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, err_type, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2,
                cv2.LINE_AA)
    return vis


def evaluate(model_path, split, conf, iou_thr, nms_iou, imgsz, device, out_dir,
             save_errors=True, max_sheet=12, sweep=None, limit=0, half=False):
    from ultralytics import YOLO
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = ROOT / "data" / "dataset"
    image_paths = sorted(glob.glob(str(ds / "images" / split / "*.jpg")))
    if limit:
        image_paths = image_paths[:limit]
    frame_meta = {}
    meta_file = ROOT / "data" / "meta" / "frames.jsonl"
    if meta_file.exists():
        for line in meta_file.read_text().splitlines():
            m = json.loads(line)
            frame_meta[Path(m["image"]).stem] = m
    src_meta = {}
    src_file = ROOT / "data" / "meta" / "sources.json"
    if src_file.exists():
        for s in json.loads(src_file.read_text())["sources"]:
            src_meta[s["id"]] = s

    gt_by_path = {}
    for p in image_paths:
        lp = p.replace("/images/", "/labels/").replace(".jpg", ".txt")
        gt_by_path[p] = load_gt(lp)

    model = YOLO(str(model_path))
    preds_by_path = get_preds(model, image_paths, imgsz, conf, nms_iou, device, half=half)

    # ---- sweep mode ----
    if sweep is not None:
        rows = []
        for t in sweep:
            tp = fp = fn = mis = 0
            for p in image_paths:
                pr = [q for q in preds_by_path[p] if q["conf"] >= t]
                gts = gt_by_path[p]
                mt = greedy_match(pr, gts, iou_thr)
                mp = {pi for pi, _, _ in mt}
                mg = {gi for _, gi, _ in mt}
                for pi, gi, _ in mt:
                    if pr[pi]["cls"] == gts[gi]["cls"]:
                        tp += 1
                    else:
                        mis += 1
                        fp += 1
                        fn += 1
                fp += len(pr) - len(mp)
                fn += len(gts) - len(mg)
            prec = tp / (tp + fp) if tp + fp else 0
            rec = tp / (tp + fn) if tp + fn else 0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
            rows.append({"conf": t, "tp": tp, "fp": fp, "fn": fn, "misclassified": mis,
                         "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)})
        (out_dir / "conf_sweep.json").write_text(json.dumps(
            {"split": split, "iou_match": iou_thr, "nms_iou": nms_iou,
             "imgsz": imgsz, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        md = [f"# 置信度阈值扫描（{split}, IoU≥{iou_thr}）", "",
              "| conf | TP | 错分 | 漏检 | FP | Precision | Recall | F1 |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            md.append(f"| {r['conf']:.2f} | {r['tp']} | {r['misclassified']} | {r['fn']} | {r['fp']} | "
                      f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |")
        (out_dir / "conf_sweep.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        return {"sweep": rows}

    # ---- detailed evaluation at one operating point ----
    per_class = {c: {"gt": 0, "tp": 0, "misclassified": 0, "missed": 0,
                     "fp": 0, "fp_background": 0, "fp_wrong_class": 0,
                     "mis_as": defaultdict(int), "fp_from": defaultdict(int)}
                 for c in CLASSES}
    conf_mat = np.zeros((11, 11), dtype=int)  # rows true 0-9,10=bg; cols pred 0-9,10=miss
    errors = {"misclassified": [], "missed": [], "false_positive": []}
    n_pred_total = 0
    by_source = defaultdict(lambda: {"gt": 0, "tp": 0, "err": 0})
    by_water = defaultdict(lambda: {"gt": 0, "tp": 0, "err": 0})
    by_style = defaultdict(lambda: {"gt": 0, "tp": 0, "err": 0})
    multi_stats = {"multi_images": 0, "multi_tp": 0, "multi_gt": 0}

    for p in image_paths:
        gts = gt_by_path[p]
        pr = preds_by_path[p]
        n_pred_total += len(pr)
        mt = greedy_match(pr, gts, iou_thr)
        matched_p = {pi: (gi, iou) for pi, gi, iou in mt}
        matched_g = {gi: (pi, iou) for pi, gi, iou in mt}
        stem = Path(p).stem
        fm = frame_meta.get(stem, {})
        src = fm.get("source", stem.rsplit("_", 1)[0])
        sm = src_meta.get(src, {})
        water = sm.get("water", "?")
        style = sm.get("style", "?")
        is_multi = len(gts) >= 2
        if is_multi:
            multi_stats["multi_images"] += 1
            multi_stats["multi_gt"] += len(gts)

        for gi, g in enumerate(gts):
            c = str(g["cls"])
            per_class[c]["gt"] += 1
            by_source[src]["gt"] += 1
            by_water[water]["gt"] += 1
            by_style[style]["gt"] += 1
            if gi in matched_g:
                pi, iou_v = matched_g[gi]
                prd = pr[pi]
                if prd["cls"] == g["cls"]:
                    per_class[c]["tp"] += 1
                    conf_mat[g["cls"], prd["cls"]] += 1
                    by_source[src]["tp"] += 1
                    by_water[water]["tp"] += 1
                    by_style[style]["tp"] += 1
                    if is_multi:
                        multi_stats["multi_tp"] += 1
                else:
                    pc = str(prd["cls"])
                    per_class[c]["misclassified"] += 1
                    per_class[c]["mis_as"][pc] += 1
                    per_class[pc]["fp"] += 1
                    per_class[pc]["fp_wrong_class"] += 1
                    per_class[pc]["fp_from"][c] += 1
                    conf_mat[g["cls"], prd["cls"]] += 1
                    by_source[src]["err"] += 1
                    by_water[water]["err"] += 1
                    by_style[style]["err"] += 1
                    errors["misclassified"].append({
                        "image": str(Path(p).relative_to(ROOT)),
                        "source": src, "water": water, "style": style,
                        "gt_cls": g["cls"], "pred_cls": prd["cls"],
                        "conf": round(prd["conf"], 4), "iou": round(iou_v, 4),
                        "gt_xyxy": [round(v, 1) for v in g["xyxy"]],
                        "pred_xyxy": [round(v, 1) for v in prd["xyxy"]],
                        "gt_w": round(g["xyxy"][2] - g["xyxy"][0], 1),
                    })
            else:
                per_class[c]["missed"] += 1
                conf_mat[g["cls"], 10] += 1
                by_source[src]["err"] += 1
                by_water[water]["err"] += 1
                by_style[style]["err"] += 1
                errors["missed"].append({
                    "image": str(Path(p).relative_to(ROOT)),
                    "source": src, "water": water, "style": style,
                    "gt_cls": g["cls"],
                    "gt_xyxy": [round(v, 1) for v in g["xyxy"]],
                    "gt_w": round(g["xyxy"][2] - g["xyxy"][0], 1),
                })
        # unmatched predictions -> background FP
        for pi, prd in enumerate(pr):
            if pi not in matched_p:
                pc = str(prd["cls"])
                per_class[pc]["fp"] += 1
                per_class[pc]["fp_background"] += 1
                conf_mat[10, prd["cls"]] += 1
                errors["false_positive"].append({
                    "image": str(Path(p).relative_to(ROOT)),
                    "source": src, "water": water, "style": style,
                    "pred_cls": prd["cls"], "conf": round(prd["conf"], 4),
                    "pred_xyxy": [round(v, 1) for v in prd["xyxy"]],
                    "pred_w": round(prd["xyxy"][2] - prd["xyxy"][0], 1),
                })
        # save annotated errors for this image
        if save_errors:
            for etype in ("misclassified", "missed", "false_positive"):
                if any(e["image"] == str(Path(p).relative_to(ROOT)) for e in errors[etype]):
                    img = cv2.imread(p)
                    vis = annotate_error(img, gts, mt, pr, etype.upper())
                    ep = out_dir / "error_cases" / f"{etype}_{stem}.jpg"
                    ep.parent.mkdir(exist_ok=True)
                    cv2.imwrite(str(ep), vis)

    # ---------------- summaries ----------------
    total_gt = sum(per_class[c]["gt"] for c in CLASSES)
    total_tp = sum(per_class[c]["tp"] for c in CLASSES)
    total_mis = sum(per_class[c]["misclassified"] for c in CLASSES)
    total_miss = sum(per_class[c]["missed"] for c in CLASSES)
    total_fp = sum(per_class[c]["fp"] for c in CLASSES)
    prec = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0
    rec = total_tp / total_gt if total_gt else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    # localisation-only check at IoU threshold (class-agnostic matched GT)
    loc_matched = total_tp + total_mis
    summary = {
        "model": str(model_path), "split": split,
        "conf_threshold": conf, "iou_match_threshold": iou_thr,
        "nms_iou": nms_iou, "agnostic_nms": True, "imgsz": imgsz, "half": bool(half),
        "images": len(image_paths), "gt_boxes": total_gt,
        "predictions": n_pred_total,
        "tp_correct": total_tp, "misclassified": total_mis, "missed": total_miss,
        "false_positives": total_fp,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "localization_recall": round(loc_matched / total_gt, 4) if total_gt else 0,
        "per_class": {},
        "confusion_matrix": conf_mat.tolist(),
    }
    for c in CLASSES:
        d = per_class[c]
        p_c = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else 0.0
        r_c = d["tp"] / d["gt"] if d["gt"] else 0.0
        f_c = 2 * p_c * r_c / (p_c + r_c) if p_c + r_c else 0.0
        summary["per_class"][c] = {
            "gt": d["gt"], "correct": d["tp"], "misclassified": d["misclassified"],
            "missed": d["missed"], "false_positive": d["fp"],
            "fp_background": d["fp_background"], "fp_wrong_class": d["fp_wrong_class"],
            "misclassified_as": dict(d["mis_as"]), "fp_from_true": dict(d["fp_from"]),
            "precision": round(p_c, 4), "recall": round(r_c, 4), "f1": round(f_c, 4),
        }
    summary["error_breakdown"] = {
        "by_source": {k: dict(v) for k, v in sorted(by_source.items())},
        "by_water": {k: dict(v) for k, v in by_water.items()},
        "by_style": {k: dict(v) for k, v in by_style.items()},
        "multi_digit": multi_stats,
        "pair_confusions": {f"{k[0]}->{k[1]}": v for k, v in Counter(
            (e["gt_cls"], e["pred_cls"]) for e in errors["misclassified"]).most_common()},
        "error_counts": {k: len(v) for k, v in errors.items()},
    }
    (out_dir / "eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    (out_dir / "error_catalog.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    # confusion matrix CSV
    labels = CLASSES + ["background"]
    with (out_dir / "confusion_matrix_counts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + labels)
        for i, r in enumerate(labels):
            w.writerow([r] + conf_mat[i].tolist())

    # confusion matrix PNG
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(conf_mat, cmap="Blues")
    ax.set_xticks(range(11))
    ax.set_yticks(range(11))
    ax.set_xticklabels(CLASSES + ["bg(pred)"])
    ax.set_yticklabels(CLASSES + ["bg(true)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"Confusion matrix ({split}, conf={conf}, IoU>={iou_thr})")
    for i in range(11):
        for j in range(11):
            if conf_mat[i, j]:
                ax.text(j, i, str(conf_mat[i, j]), ha="center", va="center",
                        color="white" if conf_mat[i, j] > conf_mat.max() * 0.55 else "black",
                        fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # markdown
    md = [f"# 评估结果（{split}，最终方案）" if split == "test" else f"# 评估结果（{split}）", "",
          f"- 模型：`{model_path}`",
          f"- 置信度阈值：{conf}",
          f"- IoU 匹配阈值：{iou_thr}",
          f"- NMS IoU：{nms_iou}（class-agnostic NMS）",
          f"- 输入尺寸：{imgsz}" + ("（FP16）" if half else ""),
          f"- 图片数：{len(image_paths)}，GT 框：{total_gt}，预测框：{n_pred_total}", "",
          "## 总体指标（按上述操作阈值统计）", "",
          "| 指标 | 值 |", "|---|---:|",
          f"| Precision | {prec:.4f} |", f"| Recall | {rec:.4f} |",
          f"| F1 | {f1:.4f} |",
          f"| TP（正确识别） | {total_tp} |", f"| 错分类 | {total_mis} |",
          f"| 漏检 | {total_miss} |", f"| 误检（预测框） | {total_fp} |",
          f"| 定位召回（类别无关 IoU≥{iou_thr}） | {loc_matched}/{total_gt} = {loc_matched/total_gt:.4f} |", "",
          "## 逐类统计", "",
          "| 数字 | GT | 正确 | 错分类 | 漏检 | 误检(FP) | 其中背景误检 | 其中他类误检 | Precision | Recall | F1 |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in CLASSES:
        d = summary["per_class"][c]
        md.append(f"| {c} | {d['gt']} | {d['correct']} | {d['misclassified']} | {d['missed']} | "
                  f"{d['false_positive']} | {d['fp_background']} | {d['fp_wrong_class']} | "
                  f"{d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} |")
    md += ["", "说明：GT = 正确 + 错分类 + 漏检；FP = 背景误检（无对应 GT 或重复框）+ 他类误检（该预测类别不是附近 GT 的类别，按预测类别计）。", ""]
    md += ["## 易混淆对（真值→预测）", ""]
    pairs = summary["error_breakdown"]["pair_confusions"]
    md.append(", ".join(f"{k}: {v}" for k, v in pairs.items()) if pairs else "无错分。")
    md += ["", "## 按水况 / 轨迹类型 / 来源的分解", "",
           "| 维度 | 值 | GT | 正确 | 准确率 | 错误数 |", "|---|---|---:|---:|---:|---:|"]
    for name, table in [("水况", by_water), ("轨迹", by_style), ("来源", by_source)]:
        for k, v in sorted(table.items()):
            acc = v["tp"] / v["gt"] if v["gt"] else 0
            md.append(f"| {name} | {k} | {v['gt']} | {v['tp']} | {acc:.4f} | {v['err']} |")
    md += ["", f"多数字同框图片：{multi_stats['multi_images']} 张，GT {multi_stats['multi_gt']} 个，正确 {multi_stats['multi_tp']} 个。", ""]
    md += ["## 错误案例数量", ""]
    for k, v in errors.items():
        md.append(f"- {k}: {len(v)}（已保存标注图至 `{out_dir.name}/error_cases/`）")
    (out_dir / "eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # contact sheet of representative errors
    if save_errors:
        sheet_items = []
        # prioritize misclassified, then missed, then FP; prefer high-confidence and small boxes
        mis = sorted(errors["misclassified"], key=lambda e: (-e["conf"], e.get("gt_w", 99)))
        miss = sorted(errors["missed"], key=lambda e: e.get("gt_w", 99))
        fps = sorted(errors["false_positive"], key=lambda e: -e["conf"])
        picks = ([("misclassified", e) for e in mis[:max_sheet // 2]] +
                 [("missed", e) for e in miss[:max_sheet // 2]] +
                 [("false_positive", e) for e in fps[:max_sheet // 2]])[:max_sheet]
        for etype, e in picks:
            stem = Path(e["image"]).stem
            ep = out_dir / "error_cases" / f"{etype}_{stem}.jpg"
            if ep.exists():
                im = cv2.imread(str(ep))
                im = cv2.resize(im, (640, 360))
                cv2.putText(im, f"{etype} | {stem}", (8, 352), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)
                sheet_items.append(im)
        if sheet_items:
            cols = 3
            rows = []
            for i in range(0, len(sheet_items), cols):
                row = sheet_items[i:i + cols]
                while len(row) < cols:
                    row.append(np.zeros((360, 640, 3), np.uint8))
                rows.append(np.hstack(row))
            cv2.imwrite(str(out_dir / "error_cases_sheet.jpg"), np.vstack(rows))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--conf", type=float, default=0.25, help="prediction conf; for --sweep use low base")
    ap.add_argument("--iou-match", type=float, default=0.5)
    ap.add_argument("--nms-iou", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--no-errors", action="store_true")
    ap.add_argument("--half", action="store_true", help="FP16 inference on CUDA")
    ap.add_argument("--sweep", default="", help="comma separated confidence thresholds")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out_dir = args.out_dir or f"results/eval_{args.split}"
    sweep = [float(x) for x in args.sweep.split(",")] if args.sweep else None
    res = evaluate(args.model, args.split, args.conf, args.iou_match, args.nms_iou, args.imgsz,
                   args.device, out_dir, save_errors=not args.no_errors, sweep=sweep,
                   limit=args.limit, half=args.half)
    if sweep:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({k: res[k] for k in
                          ("images", "gt_boxes", "predictions", "tp_correct", "misclassified",
                           "missed", "false_positives", "precision", "recall", "f1",
                           "localization_recall")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
