#!/usr/bin/env python3
"""Evaluate enhanced-image YOLO-Pose gate model: detection + 4-corner PnP depth/angle.

Pipeline: CLAHE-enhanced image -> YOLO pose (bbox + 4 corners TL,TR,BR,BL) ->
cv2.solvePnP (SOLVEPNP_IPPE + solvePnPRefineLM) with known 1.5x1.2 m gate and
camera intrinsics -> optical-axis depth Z (m) and horizontal angle theta (deg,
right positive). Z uses a global scale factor fitted on the val split after LM
refinement to remove the pose model's systematic corner-spread bias.
Works for arbitrary oblique views (no fronto-parallel assumption).
"""
import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
W, H = 1280, 720
FX = FY = 640.0 / math.tan(math.radians(40.0))
CX, CY = 640.0, 360.0
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)
OBJ_PTS = np.array([[-0.75, -0.6, 0], [0.75, -0.6, 0], [0.75, 0.6, 0], [-0.75, 0.6, 0]],
                   dtype=np.float64)
PNP_Z_SCALE_VAL_FIT = 1.004701


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def greedy_match(preds, gts, thr):
    pairs = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            v = iou(p["xyxy"], g["xyxy"])
            if v >= thr:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)
    mp, mg, out = set(), set(), []
    for v, pi, gi in pairs:
        if pi in mp or gi in mg:
            continue
        mp.add(pi)
        mg.add(gi)
        out.append((pi, gi, v))
    return out


def get_pose_preds(model, paths, imgsz, conf, nms_iou, device, chunk=32):
    out = {}
    for s in range(0, len(paths), chunk):
        part = paths[s:s + chunk]
        res = model.predict(source=part, imgsz=imgsz, conf=conf, iou=nms_iou, device=device,
                            verbose=False, batch=8, max_det=100, agnostic_nms=True)
        for p, r in zip(part, res):
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                out[p] = []
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            cf = boxes.conf.cpu().numpy()
            kpts = None
            if getattr(r, "keypoints", None) is not None and r.keypoints is not None:
                try:
                    kpts = r.keypoints.data.cpu().numpy()  # (n,4,3)
                except Exception:
                    kpts = r.keypoints.xy.cpu().numpy()
            lst = []
            for i in range(len(cf)):
                kp = kpts[i][:, :2].tolist() if kpts is not None else None
                lst.append({"xyxy": xyxy[i].tolist(), "conf": float(cf[i]), "kpts": kp})
            out[p] = lst
    return out


def pnp_from_kpts(kpts):
    if kpts is None or len(kpts) != 4:
        return None
    pts = np.array(kpts, dtype=np.float64)
    try:
        ok, rvec, tvec = cv2.solvePnP(OBJ_PTS, pts, K, None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    if not ok:
        return None
    try:
        rvec_lm, tvec_lm = cv2.solvePnPRefineLM(OBJ_PTS, pts, K, None, rvec, tvec)
        if (np.isfinite(rvec_lm).all() and np.isfinite(tvec_lm).all()
                and float(tvec_lm[2, 0]) > 0.05):
            rvec, tvec = rvec_lm, tvec_lm
    except cv2.error:
        pass
    scale = PNP_Z_SCALE_VAL_FIT
    z_raw = float(tvec[2, 0])
    if not np.isfinite(z_raw) or z_raw <= 0.05:
        return None
    x = float(tvec[0, 0]) * scale
    y = float(tvec[1, 0]) * scale
    z = z_raw * scale
    theta = math.degrees(math.atan2(x, z))
    return {"z": z, "theta": theta, "x": x, "y": y}


def stat_block(vals):
    if not vals:
        return None
    a = np.asarray(vals, dtype=float)
    return {"n": int(len(a)), "mean_abs": round(float(np.mean(np.abs(a))), 4),
            "median_abs": round(float(np.median(np.abs(a))), 4),
            "p90_abs": round(float(np.percentile(np.abs(a), 90)), 4),
            "max_abs": round(float(np.max(np.abs(a))), 4),
            "mean": round(float(np.mean(a)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "optional_gate/weights/best_gate_pose.pt"))
    ap.add_argument("--dataset-dir", default="data/gate_pose_dataset")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--conf", type=float, default=0.8)
    ap.add_argument("--iou-match", type=float, default=0.5)
    ap.add_argument("--nms-iou", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--frontal-max", type=float, default=8.0)
    ap.add_argument("--sweep", default="")
    ap.add_argument("--out-dir", default=str(ROOT / "optional_gate/results/eval_test_pnp"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    meta = {}
    for line in (ROOT / "data/meta_gate/frames.jsonl").read_text().splitlines():
        m = json.loads(line)
        meta[Path(m["image"]).stem] = m
    image_paths = sorted(glob.glob(str(ROOT / args.dataset_dir / "images" / args.split / "*.jpg")))
    model = YOLO(args.model)
    # predict once at low conf
    base_conf = min(0.05, args.conf) if args.sweep else args.conf
    preds = get_pose_preds(model, image_paths, args.imgsz, base_conf, args.nms_iou, args.device)

    def border_ok(q):
        x1, y1, x2, y2 = q["xyxy"]
        return not (x1 <= 0.5 or y1 <= 0.5 or x2 >= W - 1.5 or y2 >= H - 1.5)

    if args.sweep:
        thresholds = [float(x) for x in args.sweep.split(",")]
        rows = []
        for t in thresholds:
            tp = fp = fn = 0
            for p in image_paths:
                fm = meta[Path(p).stem]
                gts = [{"xyxy": b["xyxy"]} for b in fm.get("boxes", [])]
                pr = [q for q in preds[p] if q["conf"] >= t and border_ok(q)]
                mt = greedy_match(pr, gts, args.iou_match)
                mp = {pi for pi, _, _ in mt}
                mg = {gi for _, gi, _ in mt}
                tp += len(mt)
                fp += len(pr) - len(mp)
                fn += len(gts) - len(mg)
            prec = tp / (tp + fp) if tp + fp else 0
            rec = tp / (tp + fn) if tp + fn else 0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
            rows.append({"conf": t, "tp": tp, "fp": fp, "fn": fn,
                         "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)})
        (out_dir / "conf_sweep.json").write_text(json.dumps(
            {"split": args.split, "iou_match": args.iou_match, "nms_iou": args.nms_iou,
             "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        md = [f"# YOLO-Pose 门框置信度阈值扫描（{args.split}，IoU≥{args.iou_match}，增强图像）", "",
              "| conf | TP | FP | 漏检 | Precision | Recall | F1 |", "|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            md.append(f"| {r['conf']:.2f} | {r['tp']} | {r['fp']} | {r['fn']} | {r['precision']:.4f} | "
                      f"{r['recall']:.4f} | {r['f1']:.4f} |")
        (out_dir / "conf_sweep.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print("\n".join(md))
        return

    tp = fp = missed = 0
    partial_filtered = 0
    by_source = defaultdict(lambda: {"images": 0, "gt": 0, "tp": 0, "fp": 0, "missed": 0})
    rows = []
    errors = {"missed": [], "false_positive": []}
    for p in image_paths:
        fm = meta[Path(p).stem]
        src = fm["source"]
        gts = fm.get("boxes", [])
        by_source[src]["images"] += 1
        by_source[src]["gt"] += len(gts)
        pr_all = preds[p]
        pr = []
        for q in pr_all:
            if q["conf"] < args.conf:
                continue
            if not border_ok(q):
                partial_filtered += 1
                continue
            pr.append(q)
        mt = greedy_match(pr, gts, args.iou_match)
        mp = {pi for pi, _, _ in mt}
        mg = {gi for _, gi, _ in mt}
        tp += len(mt)
        fp += len(pr) - len(mp)
        missed += len(gts) - len(mg)
        by_source[src]["tp"] += len(mt)
        by_source[src]["fp"] += len(pr) - len(mp)
        by_source[src]["missed"] += len(gts) - len(mg)
        for pi, q in enumerate(pr):
            if pi not in mp:
                errors["false_positive"].append({"image": str(Path(p).relative_to(ROOT)),
                                                 "conf": round(q["conf"], 4),
                                                 "xyxy": [round(v, 1) for v in q["xyxy"]]})
        for gi, g in enumerate(gts):
            if gi not in mg:
                errors["missed"].append({"image": str(Path(p).relative_to(ROOT)),
                                         "gate": g["gate"], "frontal_deg": g["frontal_deg"],
                                         "xyxy": g["xyxy"]})
        for pi, gi, iou_v in mt:
            q = pr[pi]
            g = gts[gi]
            res = pnp_from_kpts(q.get("kpts"))
            x1, y1, x2, y2 = q["xyxy"]
            w, h, u = x2 - x1, y2 - y1, (x1 + x2) / 2
            z_w = FX * 1.5 / w
            th_b = math.degrees(math.atan((u - CX) / FX))
            # keypoint error vs GT corners
            kp_err = None
            if q.get("kpts") is not None and g.get("pts"):
                pe = np.array(q["kpts"], dtype=float)
                ge = np.array(g["pts"], dtype=float)
                kp_err = float(np.mean(np.linalg.norm(pe - ge, axis=1)))
            true_z, true_th, frontal = g["depth_z"], g["theta_deg"], g["frontal_deg"]
            row = {
                "image": str(Path(p).relative_to(ROOT)), "source": src, "gate": g["gate"],
                "frontal_deg": round(frontal, 2), "conf": round(q["conf"], 4),
                "iou": round(iou_v, 4), "true_z": true_z, "true_theta": true_th,
                "bbox_z": round(z_w, 4), "bbox_theta": round(th_b, 4),
                "kp_mean_err_px": None if kp_err is None else round(kp_err, 2),
                "pnp": res,
            }
            rows.append(row)

    n_gt = tp + missed
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / n_gt if n_gt else 0.0

    def subset_stats(sel):
        sub = [r for r in rows if sel(r)]
        recs = [r for r in sub if r["pnp"] is not None]
        det = {
            "n": len(sub), "pnp_ok": len(recs),
            "pnp_rel_z": stat_block([(r["pnp"]["z"] - r["true_z"]) / r["true_z"] for r in recs]),
            "pnp_abs_z": stat_block([r["pnp"]["z"] - r["true_z"] for r in recs]),
            "pnp_theta": stat_block([r["pnp"]["theta"] - r["true_theta"] for r in recs]),
            "bbox_rel_z": stat_block([(r["bbox_z"] - r["true_z"]) / r["true_z"] for r in sub]),
            "bbox_theta": stat_block([r["bbox_theta"] - r["true_theta"] for r in sub]),
            "kp_mean_err_px": stat_block([r["kp_mean_err_px"] for r in sub if r["kp_mean_err_px"] is not None]),
        }
        return det

    near = subset_stats(lambda r: r["frontal_deg"] <= args.frontal_max)
    oblique = subset_stats(lambda r: r["frontal_deg"] > args.frontal_max)
    all_s = subset_stats(lambda r: True)
    res = {
        "model": args.model, "split": args.split, "conf_threshold": args.conf,
        "iou_match_threshold": args.iou_match, "nms_iou": args.nms_iou,
        "agnostic_nms": True, "imgsz": args.imgsz,
        "pnp_solver": "SOLVEPNP_IPPE + solvePnPRefineLM",
        "pnp_depth_scale_calibration": PNP_Z_SCALE_VAL_FIT,
        "pnp_depth_scale_calibration_source": "least-squares fit on val split after LM refinement",
        "cameras": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
        "images": len(image_paths), "gt_boxes": n_gt, "predictions": tp + fp,
        "tp": tp, "fp": fp, "missed": missed,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "partial_border_predictions_filtered": partial_filtered,
        "by_source": {k: dict(v) for k, v in sorted(by_source.items())},
        "pnp_near_frontal": near, "pnp_oblique": oblique, "pnp_all": all_s,
        "errors": {k: len(v) for k, v in errors.items()},
    }
    (out_dir / "gate_pnp_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "measurements_pnp.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "error_catalog.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [f"# 增强图像 + YOLO-Pose 四角点 + PnP 评估（{args.split}）", "",
          f"- 模型：`{args.model}`（输入为 CLAHE 增强图像）",
          f"- 置信度阈值：{args.conf}；IoU 匹配阈值：{args.iou_match}；NMS IoU：{args.nms_iou}（class-agnostic NMS）",
          f"- 贴边截断门框预测过滤：{partial_filtered}",
          f"- PnP：`SOLVEPNP_IPPE` + `cv2.solvePnPRefineLM` 精修；深度比例标定 ×{PNP_Z_SCALE_VAL_FIT:.6f}（在 val 上拟合，抑制角点系统性外扩偏差）",
          f"- 相机内参：fx={FX:.2f}, fy={FY:.2f}, cx={CX}, cy={CY}",
          f"- 图片数：{len(image_paths)}，GT：{n_gt}，预测：{tp+fp}", "",
          "## 检测结果", "", "| TP | FP | 漏检 | Precision | Recall |", "|---:|---:|---:|---:|---:|",
          f"| {tp} | {fp} | {missed} | {prec:.4f} | {rec:.4f} |", ""]
    for title, block in [("近似正对（frontal_deg ≤ %.1f°）" % args.frontal_max, near),
                         ("斜视（frontal_deg > %.1f°）" % args.frontal_max, oblique),
                         ("全部匹配门框", all_s)]:
        if not block["n"]:
            continue
        md += [f"## {title}（n={block['n']}，PnP 成功 {block['pnp_ok']}）", "",
               "| 方法/量 | 平均绝对误差 | 中位绝对误差 | P90 | 最大 |", "|---|---:|---:|---:|---:|"]
        def row(name, s, pct=False):
            if not s:
                return f"| {name} | - | - | - | - |"
            m = 100.0 if pct else 1.0
            return (f"| {name} | {s['mean_abs']*m:.4f} | {s['median_abs']*m:.4f} | "
                    f"{s['p90_abs']*m:.4f} | {s['max_abs']*m:.4f} |")
        md.append(row("PnP 深度相对误差 |Z-Z_gt|/Z_gt (%)", block["pnp_rel_z"], pct=True))
        md.append(row("PnP 深度绝对误差 (m)", block["pnp_abs_z"]))
        md.append(row("PnP 水平角 θ 误差 (°)", block["pnp_theta"]))
        md.append(row("（对比）bbox 公式深度相对误差 (%)", block["bbox_rel_z"], pct=True))
        md.append(row("（对比）bbox 公式 θ 误差 (°)", block["bbox_theta"]))
        md.append(row("四角点平均像素误差 (px)", block["kp_mean_err_px"]))
        md.append("")
    md += ["## 按来源分解", "", "| 来源 | 图片 | GT | TP | FP | 漏检 |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in sorted(by_source.items()):
        md.append(f"| {k} | {v['images']} | {v['gt']} | {v['tp']} | {v['fp']} | {v['missed']} |")
    md += ["", f"错误案例：漏检 {len(errors['missed'])}，误检 {len(errors['false_positive'])}。"]
    (out_dir / "gate_pnp_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # scatter plot for near + oblique
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = [r for r in rows if r["pnp"] is not None]
    if recs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for r in recs:
            col = "tab:blue" if r["frontal_deg"] <= args.frontal_max else "tab:red"
            axes[0].scatter(r["true_z"], r["pnp"]["z"], s=10, alpha=.65, color=col)
            axes[1].scatter(r["true_theta"], r["pnp"]["theta"], s=10, alpha=.65, color=col)
        lim = [0, max(max(r["true_z"], r["pnp"]["z"]) for r in recs) * 1.05]
        axes[0].plot(lim, lim, "k--", lw=1)
        axes[0].set_xlabel("True optical-axis depth (m)")
        axes[0].set_ylabel("PnP estimated depth (m)")
        axes[0].set_title("4-corner PnP depth (blue: near-frontal, red: oblique)")
        axes[0].grid(alpha=.3)
        tt = [r["true_theta"] for r in recs]
        pp = [r["pnp"]["theta"] for r in recs]
        l2 = [min(min(tt), min(pp)) - 1, max(max(tt), max(pp)) + 1]
        axes[1].plot(l2, l2, "k--", lw=1)
        axes[1].set_xlabel("True horizontal angle (deg)")
        axes[1].set_ylabel("PnP estimated theta (deg)")
        axes[1].set_title("4-corner PnP horizontal angle")
        axes[1].grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(out_dir / "pnp_depth_theta_accuracy.png", dpi=140)
        plt.close(fig)
    print(json.dumps({k: res[k] for k in ("images", "gt_boxes", "tp", "fp", "missed", "precision",
                                          "recall", "partial_border_predictions_filtered")}, indent=2))
    print("near:", json.dumps(near, ensure_ascii=False))
    print("oblique:", json.dumps(oblique, ensure_ascii=False))


if __name__ == "__main__":
    main()
