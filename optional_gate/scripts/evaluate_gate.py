#!/usr/bin/env python3
"""Evaluate gate detector + depth (Z) and horizontal angle (theta) on a dataset split.

Z = fx * 1.5 / w_px,  Z_h = fy * 1.2 / h_px,  theta = atan((u - cx) / fx).
Ground truth Z/theta come from simulator camera-space geometry.  Depth/angle
error statistics are reported for near-frontal gates (frontal_deg <= 8 deg) and
also for all matched gates (to illustrate the oblique-view bias).
"""
import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_detection import get_preds, greedy_match  # noqa: E402

W, H = 1280, 720
FX = FY = 640.0 / math.tan(math.radians(40.0))
CX, CY = 640.0, 360.0
GATE_W, GATE_H = 1.5, 1.2


def load_gt(label_path):
    out = []
    for line in Path(label_path).read_text().strip().splitlines():
        if not line.strip():
            continue
        p = line.split()
        cx, cy, w, h = map(float, p[1:])
        out.append({"cls": 0, "xyxy": [(cx - w / 2) * W, (cy - h / 2) * H,
                                       (cx + w / 2) * W, (cy + h / 2) * H]})
    return out


def stats(vals):
    if not vals:
        return None
    a = np.asarray(vals, dtype=float)
    return {"n": int(len(a)), "mean_abs": round(float(np.mean(np.abs(a))), 4),
            "median_abs": round(float(np.median(np.abs(a))), 4),
            "p90_abs": round(float(np.percentile(np.abs(a), 90)), 4),
            "max_abs": round(float(np.max(np.abs(a))), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "optional_gate/weights/best_gate.pt"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--dataset-dir", default="data/gate_dataset_enhanced")
    ap.add_argument("--conf", type=float, default=0.55)
    ap.add_argument("--iou-match", type=float, default=0.5)
    ap.add_argument("--nms-iou", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--frontal-max", type=float, default=8.0)
    ap.add_argument("--out-dir", default=str(ROOT / "optional_gate/results/eval_test"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    ds = ROOT / args.dataset_dir
    image_paths = sorted(glob.glob(str(ds / "images" / args.split / "*.jpg")))
    meta = {}
    for line in (ROOT / "data/meta_gate/frames.jsonl").read_text().splitlines():
        m = json.loads(line)
        meta[Path(m["image"]).stem] = m
    gt_by_path = {p: load_gt(p.replace("/images/", "/labels/").replace(".jpg", ".txt"))
                  for p in image_paths}
    model = YOLO(args.model)
    preds_by_path = get_preds(model, image_paths, args.imgsz, args.conf, args.nms_iou, args.device)

    tp = fp = missed = 0
    partial_filtered = 0
    by_source = defaultdict(lambda: {"images": 0, "gt": 0, "tp": 0, "fp": 0, "missed": 0})
    neat = {"depth_w": [], "depth_h": [], "theta": [], "depth_w_gtbox": [], "depth_h_gtbox": [],
            "theta_gtbox": [], "rel_w": [], "rel_h": [], "rel_w_gtbox": [], "rel_h_gtbox": []}
    allm = {"depth_w": [], "theta": [], "rel_w": []}
    rows = []
    errors = {"missed": [], "false_positive": []}
    sample_frames = []
    for idx, p in enumerate(image_paths):
        gts = gt_by_path[p]
        # Dataset does not label partial gates touching the frame border; drop
        # such detections (their width is also unusable for depth estimation).
        pr_all = preds_by_path[p]
        pr = []
        for q in pr_all:
            bx1, by1, bx2, by2 = q["xyxy"]
            if bx1 <= 0.5 or by1 <= 0.5 or bx2 >= W - 1.5 or by2 >= H - 1.5:
                partial_filtered += 1
                continue
            pr.append(q)
        mt = greedy_match(pr, gts, args.iou_match)
        mp = {pi for pi, _, _ in mt}
        mg = {gi for _, gi, _ in mt}
        stem = Path(p).stem
        fm = meta.get(stem, {})
        src = fm.get("source", stem.rsplit("_", 1)[0])
        by_source[src]["images"] += 1
        by_source[src]["gt"] += len(gts)
        by_source[src]["tp"] += len(mt)
        by_source[src]["fp"] += len(pr) - len(mt)
        by_source[src]["missed"] += len(gts) - len(mg)
        tp += len(mt)
        fp += len(pr) - len(mt)
        missed += len(gts) - len(mg)
        for pi, prd in enumerate(pr):
            if pi not in mp:
                errors["false_positive"].append({
                    "image": str(Path(p).relative_to(ROOT)), "conf": round(prd["conf"], 4),
                    "xyxy": [round(v, 1) for v in prd["xyxy"]]})
        for gi, gt in enumerate(gts):
            if gi not in mg:
                errors["missed"].append({
                    "image": str(Path(p).relative_to(ROOT)),
                    "xyxy": [round(v, 1) for v in gt["xyxy"]],
                    "depth_z": fm["boxes"][gi]["depth_z"] if gi < len(fm.get("boxes", [])) else None,
                    "frontal_deg": fm["boxes"][gi]["frontal_deg"] if gi < len(fm.get("boxes", [])) else None})
        saved_this = False
        for pi, gi, iou_v in mt:
            prd = pr[pi]
            gt_box = gts[gi]["xyxy"]
            gbm = fm["boxes"][gi] if gi < len(fm.get("boxes", [])) else None
            if gbm is None:
                continue
            x1, y1, x2, y2 = prd["xyxy"]
            w_px, h_px = x2 - x1, y2 - y1
            u = (x1 + x2) / 2
            z_w = FX * GATE_W / w_px
            z_h = FY * GATE_H / h_px
            th = math.degrees(math.atan((u - CX) / FX))
            gw, gh = gt_box[2] - gt_box[0], gt_box[3] - gt_box[1]
            gu = (gt_box[0] + gt_box[2]) / 2
            z_w_gtb = FX * GATE_W / gw
            z_h_gtb = FY * GATE_H / gh
            th_gtb = math.degrees(math.atan((gu - CX) / FX))
            true_z = gbm["depth_z"]
            true_th = gbm["theta_deg"]
            frontal = gbm["frontal_deg"]
            row = {
                "image": str(Path(p).relative_to(ROOT)), "source": src,
                "style": fm.get("style"), "water": fm.get("water"),
                "gate": gbm["gate"], "conf": round(prd["conf"], 4), "iou": round(iou_v, 4),
                "frontal_deg": frontal, "gt_w_px": round(gw, 1), "pred_w_px": round(w_px, 1),
                "pred_h_px": round(h_px, 1), "true_z": round(true_z, 4), "true_theta": round(true_th, 4),
                "z_w": round(z_w, 4), "z_h": round(z_h, 4), "theta": round(th, 4),
                "abs_err_z_w": round(abs(z_w - true_z), 4), "rel_err_z_w": round(abs(z_w - true_z) / true_z, 5),
            }
            rows.append(row)
            allm["depth_w"].append(z_w - true_z)
            allm["theta"].append(th - true_th)
            allm["rel_w"].append(abs(z_w - true_z) / true_z)
            if frontal <= args.frontal_max:
                neat["depth_w"].append(z_w - true_z)
                neat["depth_h"].append(z_h - true_z)
                neat["theta"].append(th - true_th)
                neat["depth_w_gtbox"].append(z_w_gtb - true_z)
                neat["depth_h_gtbox"].append(z_h_gtb - true_z)
                neat["theta_gtbox"].append(th_gtb - true_th)
                neat["rel_w"].append(abs(z_w - true_z) / true_z)
                neat["rel_h"].append(abs(z_h - true_z) / true_z)
                neat["rel_w_gtbox"].append(abs(z_w_gtb - true_z) / true_z)
                neat["rel_h_gtbox"].append(abs(z_h_gtb - true_z) / true_z)
                if not saved_this and (idx % 20 == 0):
                    sample_frames.append({"image": str(Path(p).relative_to(ROOT)),
                                          "pred_xyxy": [round(v, 1) for v in prd["xyxy"]],
                                          "true_z": true_z, "true_theta": true_th,
                                          "z_w": round(z_w, 3), "z_h": round(z_h, 3),
                                          "theta": round(th, 2), "conf": round(prd["conf"], 3)})
                    saved_this = True

    n_gt = tp + missed
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / n_gt if n_gt else 0.0
    res = {
        "model": args.model, "split": args.split, "conf_threshold": args.conf,
        "iou_match_threshold": args.iou_match, "nms_iou": args.nms_iou,
        "agnostic_nms": True, "imgsz": args.imgsz,
        "images": len(image_paths), "gt_boxes": n_gt, "predictions": tp + fp,
        "tp": tp, "fp": fp, "missed": missed,
        "partial_border_predictions_filtered": partial_filtered,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "by_source": {k: dict(v) for k, v in sorted(by_source.items())},
        "depth_angle_near_frontal": {
            "condition": f"frontal_deg <= {args.frontal_max}",
            "n_matched": len(neat["depth_w"]),
            "depth_width_formula": {
                "error_m": stats(neat["depth_w"]),
                "relative_error": stats(neat["rel_w"]),
            },
            "depth_height_formula": {
                "error_m": stats(neat["depth_h"]),
                "relative_error": stats(neat["rel_h"]),
            },
            "theta_deg": stats(neat["theta"]),
            "gt_box_only_sanity": {
                "depth_w_rel_error": stats(neat["rel_w_gtbox"]),
                "depth_h_rel_error": stats(neat["rel_h_gtbox"]),
                "theta_deg": stats(neat["theta_gtbox"]),
            },
        },
        "depth_angle_all_matched": {
            "n_matched": len(allm["depth_w"]),
            "depth_w_error_m": stats(allm["depth_w"]),
            "depth_w_rel_error": stats(allm["rel_w"]),
            "theta_deg": stats(allm["theta"]),
        },
        "errors": {k: len(v) for k, v in errors.items()},
        "cameras": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
    }
    (out_dir / "gate_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "measurements.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "error_catalog.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")

    # annotated sample frames + missed/FP cases
    sm_dir = out_dir / "error_cases"
    sm_dir.mkdir(exist_ok=True)
    for e in errors["missed"]:
        img = cv2.imread(str(ROOT / e["image"]))
        x1, y1, x2, y2 = map(int, e["xyxy"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(img, "MISSED gate", (max(4, x1), max(24, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 200, 0), 2)
        cv2.imwrite(str(sm_dir / ("missed_" + Path(e["image"]).stem + ".jpg")), img)
    for e in errors["false_positive"]:
        img = cv2.imread(str(ROOT / e["image"]))
        x1, y1, x2, y2 = map(int, e["xyxy"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img, f"FP {e['conf']:.2f}", (max(4, x1), max(24, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(str(sm_dir / ("fp_" + Path(e["image"]).stem + ".jpg")), img)

    # plot depth/theta accuracy for near-frontal matched detections
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nf = [r for r in rows if r["frontal_deg"] <= args.frontal_max]
    if nf:
        tz = np.array([r["true_z"] for r in nf])
        pz = np.array([r["z_w"] for r in nf])
        pzh = np.array([r["z_h"] for r in nf])
        tt = np.array([r["true_theta"] for r in nf])
        pt = np.array([r["theta"] for r in nf])
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        lim = [0, max(tz.max(), pz.max()) * 1.05]
        axes[0].scatter(tz, pz, s=10, alpha=.6, label="Z_w = fx*1.5/w")
        axes[0].scatter(tz, pzh, s=10, alpha=.4, label="Z_h = fy*1.2/h")
        axes[0].plot(lim, lim, "k--", lw=1)
        axes[0].set_xlabel("True optical-axis depth (m)")
        axes[0].set_ylabel("Estimated depth (m)")
        axes[0].set_title(f"Near-frontal depth (n={len(nf)})")
        axes[0].legend()
        axes[0].grid(alpha=.3)
        axes[1].scatter(tt, pt, s=10, alpha=.6, color="tab:green")
        lim2 = [min(tt.min(), pt.min()) - 1, max(tt.max(), pt.max()) + 1]
        axes[1].plot(lim2, lim2, "k--", lw=1)
        axes[1].set_xlabel("True horizontal angle (deg)")
        axes[1].set_ylabel("Estimated theta (deg)")
        axes[1].set_title("Near-frontal horizontal angle")
        axes[1].grid(alpha=.3)
        relw = np.abs(pz - tz) / tz * 100
        axes[2].hist(relw, bins=30)
        axes[2].set_xlabel("Depth relative error (%)")
        axes[2].set_ylabel("Count")
        axes[2].set_title("Depth relative error (Z_w)")
        axes[2].grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(out_dir / "depth_theta_accuracy.png", dpi=140)
        plt.close(fig)

    # markdown report
    nfstats = res["depth_angle_near_frontal"]
    allstats = res["depth_angle_all_matched"]
    md = [f"# 门框检测、测距与方位角评估（{args.split}）", "",
          f"- 模型：`{args.model}`",
          f"- 数据集目录：`{args.dataset_dir}`" + ("（CLAHE 增强图像）" if "enhanced" in args.dataset_dir else ""),
          f"- 置信度阈值：{args.conf}；IoU 匹配阈值：{args.iou_match}；NMS IoU：{args.nms_iou}（class-agnostic NMS）；输入尺寸：{args.imgsz}",
          f"- 贴边截断门框预测过滤：{partial_filtered} 个（与数据标注口径一致：截断门框不参与检测/测距）",
          f"- 相机内参：fx={FX:.2f}, fy={FY:.2f}, cx={CX:.1f}, cy={CY:.1f}",
          f"- 图片数：{len(image_paths)}，GT 门框：{n_gt}，预测框：{tp+fp}", "",
          "## 检测结果", "",
          "| TP | FP(误检) | 漏检 | Precision | Recall |", "|---:|---:|---:|---:|---:|",
          f"| {tp} | {fp} | {missed} | {prec:.4f} | {rec:.4f} |", "",
          "## 测距与方位角（近似正对门框，%s）" % nfstats["condition"], "",
          f"匹配成功的近似正对门框：{nfstats['n_matched']} 个", "",
          "| 量 | 平均绝对误差 | 中位绝对误差 | P90 绝对误差 | 最大绝对误差 |", "|---|---:|---:|---:|---:|"]
    def statrow(name, s):
        if not s:
            return f"| {name} | - | - | - | - |"
        return f"| {name} | {s['mean_abs']:.4f} | {s['median_abs']:.4f} | {s['p90_abs']:.4f} | {s['max_abs']:.4f} |"
    dw = nfstats["depth_width_formula"]; dh = nfstats["depth_height_formula"]
    md.append(statrow("深度 Z_w = fx×1.5/w (m)", dw["error_m"]))
    md.append(statrow("深度 Z_h = fy×1.2/h (m)", dh["error_m"]))
    md.append(statrow("深度相对误差 Z_w (%)", {k: v * 100 for k, v in dw["relative_error"].items() if k != "n"} | {"n": dw["relative_error"]["n"]} if dw["relative_error"] else None))
    md.append(statrow("深度相对误差 Z_h (%)", {k: v * 100 for k, v in dh["relative_error"].items() if k != "n"} | {"n": dh["relative_error"]["n"]} if dh["relative_error"] else None))
    md.append(statrow("水平角 θ (°)", nfstats["theta_deg"]))
    md.append("")
    md.append("GT 框公式自检（不含检测框误差）：" + json.dumps(nfstats["gt_box_only_sanity"], ensure_ascii=False))
    md += ["", "## 所有匹配门框（含斜视，用于说明近似假设偏差）", "",
           f"匹配数：{allstats['n_matched']}；深度 Z_w 误差：{json.dumps(allstats['depth_w_error_m'], ensure_ascii=False)}；"
           f"相对误差：{json.dumps(allstats['depth_w_rel_error'], ensure_ascii=False)}；"
           f"θ误差：{json.dumps(allstats['theta_deg'], ensure_ascii=False)}", "",
           "斜视时门框宽度被 cos(偏角) 压缩，`Z = fx×1.5/w` 会高估深度；因此测距只对近似正对（法线与光轴夹角 ≤ %.1f°）的门框给出可靠结果。" % args.frontal_max, "",
           "## 按来源分解", "", "| 来源 | 图片 | GT | TP | FP | 漏检 |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in sorted(by_source.items()):
        md.append(f"| {k} | {v['images']} | {v['gt']} | {v['tp']} | {v['fp']} | {v['missed']} |")
    md += ["", f"错误案例：漏检 {len(errors['missed'])}，误检 {len(errors['false_positive'])}，已保存到 `{out_dir.relative_to(ROOT)}/error_cases/`。"]
    (out_dir / "gate_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("images", "gt_boxes", "tp", "fp", "missed", "precision", "recall")}, indent=2))
    print("near-frontal:", json.dumps(nfstats, ensure_ascii=False, indent=1)[:1500])


if __name__ == "__main__":
    main()
