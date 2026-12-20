#!/usr/bin/env python3
"""Run the final YOLO detector on unseen simulator clips and write an H.264 video.

Also produces a coverage report proving that every digit 0-9 appears in at least
three distinct appearances (different tracks / scenes / positions / sizes) and
that multi-digit frames are present.
"""
import argparse
import glob
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [str(i) for i in range(10)]


def class_colors():
    cols = []
    for i in range(10):
        hue = int(i * 179 / 10)
        hsv = np.uint8([[[hue, 230, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        cols.append(tuple(int(v) for v in bgr))
    return cols


COLORS = class_colors()


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def draw_frame(frame, dets, title):
    vis = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["xyxy"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(vis.shape[1] - 1, x2), min(vis.shape[0] - 1, y2)
        col = COLORS[d["cls"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        label = f"{d['cls']} {d['conf']:.2f}"
        fs = 0.62
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        ly = y1 - 6
        if ly - th - 2 < 0:
            ly = min(vis.shape[0] - 4, y2 + th + 6)
        tx = min(max(0, x1), vis.shape[1] - tw - 6)
        cv2.rectangle(vis, (tx, ly - th - 3), (tx + tw + 5, ly + 4), col, -1)
        cv2.putText(vis, label, (tx + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 2,
                    cv2.LINE_AA)
    # top-left clip banner
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(vis, (8, 8), (18 + tw + 8, 16 + th + 8), (0, 0, 0), -1)
    cv2.putText(vis, title, (14, 14 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def size_bin(w):
    if w < 55:
        return "small"
    if w <= 95:
        return "medium"
    return "large"


def pos_bin(cx):
    if cx < 427:
        return "left"
    if cx <= 853:
        return "center"
    return "right"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "weights/best.pt"))
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--out", default=str(ROOT / "results/inference_video.mp4"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--half", action=argparse.BooleanOptionalAction, default=True,
                    help="FP16 inference on CUDA (default: on)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--fps", type=int, default=22)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--report", default=str(ROOT / "results/inference_video_report.json"))
    ap.add_argument("--samples-dir", default=str(ROOT / "results/inference_samples"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--border-margin", type=int, default=3,
                    help="filter low-confidence boxes touching the frame border (partial cards)")
    ap.add_argument("--border-conf", type=float, default=1.01, help="drop border-touching boxes with conf below this (default drops all)")
    ap.add_argument("--crf", type=int, default=22)
    args = ap.parse_args()

    from ultralytics import YOLO
    import imageio_ffmpeg

    inputs = args.inputs or sorted(glob.glob(str(ROOT / "data/raw_videos/demo_*.webm")))
    if not inputs:
        raise SystemExit("no input videos")
    samples_dir = Path(args.samples_dir).resolve()
    samples_dir.mkdir(parents=True, exist_ok=True)

    demo_meta = {}
    dr = ROOT / "data/meta/demo_recordings.json"
    ds = ROOT / "data/meta/demo_sources.json"
    if dr.exists():
        for r in json.loads(dr.read_text()):
            demo_meta[r["id"]] = r["cfg"]
    if ds.exists():
        for c in json.loads(ds.read_text())["sources"]:
            demo_meta.setdefault(c["id"], c)

    model = YOLO(str(args.model))

    writer = None
    if not args.no_video:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
               "-pix_fmt", "bgr24", "-s", "1280x720", "-r", str(args.fps), "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out]
        writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    report = {
        "model": str(args.model), "out_video": str(args.out), "fps": args.fps,
        "conf_threshold": args.conf, "nms_iou": args.iou, "agnostic_nms": True, "imgsz": args.imgsz,
        "half": bool(args.half), "batch": args.batch,
        "border_margin_px": args.border_margin, "border_conf": args.border_conf,
        "border_filtered_detections": 0,
        "clips": [], "overall": {},
    }
    overall_frames = defaultdict(lambda: {"clips_present": 0, "total_tracks": 0, "frames": 0,
                                          "conf_max": 0.0, "widths": [], "size_bins": set(),
                                          "pos_bins": set()})
    total_frames = 0
    total_multi = 0
    total_dets = 0

    for inp in inputs:
        clip_id = Path(inp).stem
        cfg = demo_meta.get(clip_id, {})
        water = cfg.get("water", "?")
        order = cfg.get("order", list(range(10)))
        cap = cv2.VideoCapture(inp)
        if not cap.isOpened():
            print("WARN cannot open", inp)
            continue
        # first pass frame count for title only (cheap seek estimate is unreliable on webm)
        clip = {"id": clip_id, "water": water, "style": cfg.get("style", "?"),
                "order": order, "frames": 0,
                "per_class": {c: {"frames": 0, "tracks": 0, "tracks_detail": [],
                                  "conf_max": 0.0, "width_min": None, "width_max": None,
                                  "size_bins": set(), "pos_bins": set()} for c in CLASSES},
                "multi_frames": 0, "max_simultaneous": 0, "missing_digits": [],
                "tracks_total": 0}
        tracks = []  # active tracks
        closed = []
        fidx = 0
        frame_buf = []

        def process_batch(frames, start_idx):
            nonlocal total_frames, total_multi, total_dets
            results = model.predict(frames, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                    device=args.device, verbose=False, batch=len(frames),
                                    agnostic_nms=True, half=args.half)
            for k, r in enumerate(results):
                fi = start_idx + k
                frame = frames[k]
                boxes = r.boxes
                dets = []
                if boxes is not None and len(boxes):
                    xyxy = boxes.xyxy.cpu().numpy()
                    cf = boxes.conf.cpu().numpy()
                    cl = boxes.cls.cpu().numpy().astype(int)
                    for j in range(len(cf)):
                        dets.append({"xyxy": xyxy[j].tolist(), "conf": float(cf[j]),
                                     "cls": int(cl[j])})
                if args.border_margin > 0 and dets:
                    m = args.border_margin
                    kept = []
                    for d in dets:
                        bx1, by1, bx2, by2 = d["xyxy"]
                        touches = (bx1 <= m or by1 <= m or bx2 >= 1280 - 1 - m or by2 >= 720 - 1 - m)
                        if touches and d["conf"] < args.border_conf:
                            report["border_filtered_detections"] += 1
                        else:
                            kept.append(d)
                    dets = kept
                total_frames += 1
                total_dets += len(dets)
                clip["frames"] += 1
                if len(dets) >= 2:
                    clip["multi_frames"] += 1
                    total_multi += 1
                clip["max_simultaneous"] = max(clip["max_simultaneous"], len(dets))

                # ---- tracking (same class, IoU >= 0.3) ----
                used = set()
                for t in tracks:
                    best, bi = 0.0, None
                    for j, d in enumerate(dets):
                        if j in used or d["cls"] != t["cls"]:
                            continue
                        v = iou(t["box"], d["xyxy"])
                        if v > best:
                            best, bi = v, j
                    if bi is not None and best >= 0.3:
                        used.add(bi)
                        t["box"] = dets[bi]["xyxy"]
                        t["last"] = fi
                        t["count"] += 1
                        t["conf_max"] = max(t["conf_max"], dets[bi]["conf"])
                        t["widths"].append(dets[bi]["xyxy"][2] - dets[bi]["xyxy"][0])
                        cx = (dets[bi]["xyxy"][0] + dets[bi]["xyxy"][2]) / 2
                        t["pos"].add(pos_bin(cx))
                        if t["count"] == 5 and not t["saved"]:
                            t["saved"] = True
                            vis_dbg = draw_frame(frame, dets, f"{clip_id} | {fi}")
                            fn = samples_dir / (
                                f"{clip_id}_{fi:05d}_digit{t['cls']}_"
                                f"{int(dets[bi]['conf']*100):02d}.jpg")
                            cv2.imwrite(str(fn), vis_dbg)
                            t["sample"] = str(fn.relative_to(ROOT)) if str(fn.resolve()).startswith(str(ROOT.resolve())) else str(fn)
                for j, d in enumerate(dets):
                    if j in used:
                        continue
                    w = d["xyxy"][2] - d["xyxy"][0]
                    cx = (d["xyxy"][0] + d["xyxy"][2]) / 2
                    tracks.append({"cls": d["cls"], "box": d["xyxy"], "first": fi, "last": fi,
                                   "count": 1, "conf_max": d["conf"], "widths": [w],
                                   "pos": {pos_bin(cx)}, "saved": False})
                # close stale tracks
                still = []
                for t in tracks:
                    if fi - t["last"] > 12:
                        closed.append(t)
                    else:
                        still.append(t)
                tracks[:] = still

                # per-frame class presence
                seen = set()
                for d in dets:
                    c = str(d["cls"])
                    pc = clip["per_class"][c]
                    pc["frames"] += 1
                    pc["conf_max"] = max(pc["conf_max"], d["conf"])
                    w = d["xyxy"][2] - d["xyxy"][0]
                    pc["width_min"] = w if pc["width_min"] is None else min(pc["width_min"], w)
                    pc["width_max"] = w if pc["width_max"] is None else max(pc["width_max"], w)
                    pc["size_bins"].add(size_bin(w))
                    seen.add(c)

                title = (f"{clip_id} | water={water} | frame {fi + 1} | det={len(dets)}")
                vis = draw_frame(frame, dets, title)
                if writer is not None:
                    writer.stdin.write(vis.tobytes())
            return

        # streaming batches
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != 1280 or frame.shape[0] != 720:
                frame = cv2.resize(frame, (1280, 720))
            frame_buf.append(frame)
            if len(frame_buf) >= args.batch:
                process_batch(frame_buf, fidx)
                fidx += len(frame_buf)
                frame_buf = []
                if args.max_frames and fidx >= args.max_frames:
                    break
            if args.max_frames and fidx >= args.max_frames:
                break
        if frame_buf and not (args.max_frames and fidx >= args.max_frames):
            process_batch(frame_buf, fidx)
            fidx += len(frame_buf)
        cap.release()
        # close all remaining tracks
        closed.extend(tracks)
        tracks.clear()
        # merge per-class track stats
        for t in closed:
            c = str(t["cls"])
            if t["count"] < 5:
                continue
            pc = clip["per_class"][c]
            pc["tracks"] += 1
            pc["tracks_detail"].append({
                "frames": t["count"], "first_frame": t["first"], "last_frame": t["last"],
                "conf_max": round(t["conf_max"], 3),
                "width_min": round(min(t["widths"]), 1),
                "width_max": round(max(t["widths"]), 1),
                "size_bins": sorted({size_bin(w) for w in t["widths"]}),
                "pos_bins": sorted(t["pos"]), "sample": t.get("sample"),
            })
            pc["size_bins"].update(size_bin(w) for w in t["widths"])
            pc["pos_bins"].update(t["pos"])
        clip["tracks_total"] = sum(clip["per_class"][c]["tracks"] for c in CLASSES)
        for c in CLASSES:
            pc = clip["per_class"][c]
            pc["size_bins"] = sorted(pc["size_bins"])
            pc["pos_bins"] = sorted(pc["pos_bins"])
            pc["conf_max"] = round(pc["conf_max"], 4)
            if pc["width_min"] is not None:
                pc["width_min"] = round(pc["width_min"], 1)
                pc["width_max"] = round(pc["width_max"], 1)
            if pc["frames"] == 0:
                clip["missing_digits"].append(c)
            ov = overall_frames[c]
            ov["frames"] += pc["frames"]
            ov["total_tracks"] += pc["tracks"]
            if pc["frames"] > 0:
                ov["clips_present"] += 1
            ov["conf_max"] = max(ov["conf_max"], pc["conf_max"])
            if pc["width_min"] is not None:
                ov["widths"] += [pc["width_min"], pc["width_max"]]
            ov["size_bins"].update(pc["size_bins"])
            ov["pos_bins"].update(pc["pos_bins"])
        report["clips"].append(clip)
        print(f"[{clip_id}] frames={clip['frames']} tracks={clip['tracks_total']} "
              f"multi={clip['multi_frames']} missing={clip['missing_digits']}", flush=True)

    if writer is not None:
        writer.stdin.close()
        writer.wait()
        print("video saved:", args.out, f"{Path(args.out).stat().st_size/1e6:.1f} MB")

    overall = {}
    all_ok = True
    for c in CLASSES:
        ov = overall_frames[c]
        appearances = ov["total_tracks"]
        ok = appearances >= 3 and ov["clips_present"] >= 3
        all_ok = all_ok and ok
        overall[c] = {
            "clips_present": ov["clips_present"], "distinct_tracks": appearances,
            "frames_detected": ov["frames"], "conf_max": round(ov["conf_max"], 4),
            "width_range_px": [min(ov["widths"]), max(ov["widths"])] if ov["widths"] else [0, 0],
            "size_bins": sorted(ov["size_bins"]), "pos_bins": sorted(ov["pos_bins"]),
            "ge3_distinct_appearances": ok,
        }
    report["overall"] = {
        "frames": total_frames, "total_detections": total_dets,
        "multi_digit_frames": total_multi, "per_digit": overall,
        "all_digits_ge3_distinct_appearances": all_ok,
        "missing_digits_any_clip": sorted({d for cl in report["clips"] for d in cl["missing_digits"]}),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print(json.dumps({k: v for k, v in report["overall"].items() if k != "per_digit"},
                     ensure_ascii=False, indent=2))
    for c in CLASSES:
        o = overall[c]
        print(f"digit {c}: clips={o['clips_present']} tracks={o['distinct_tracks']} "
              f"frames={o['frames_detected']} conf_max={o['conf_max']} "
              f"width={o['width_range_px']} bins={o['size_bins']} ok={o['ge3_distinct_appearances']}")


if __name__ == "__main__":
    main()
