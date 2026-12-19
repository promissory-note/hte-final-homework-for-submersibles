#!/usr/bin/env python3
"""Infer the gate detector on unseen clips and render boxes + depth + azimuth.

Z = fx * 1.5 / w_px ;  theta = atan((u - cx) / fx)  (degrees, right positive)
Camera intrinsics: fx = fy = 640 / tan(40 deg) = 762.72 px, cx = 640, cy = 360.
"""
import argparse
import glob
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FX = FY = 640.0 / math.tan(math.radians(40.0))
CX, CY = 640.0, 360.0
GATE_W, GATE_H = 1.5, 1.2


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def draw_gate(frame, dets, title):
    vis = frame.copy()
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = [int(round(v)) for v in d["xyxy"]]
        col = (0, 220, 255) if i % 2 == 0 else (255, 160, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        u = d["u"]
        v = (y1 + y2) // 2
        cv2.circle(vis, (int(round(u)), v), 4, col, -1, cv2.LINE_AA)
        label = f"gate {d['conf']:.2f}  Z={d['z_w']:.2f}m  th={d['theta']:+.1f}deg"
        fs = 0.62
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        ty = y1 - 8
        if ty - th - 4 < 0:
            ty = min(vis.shape[0] - 6, y2 + th + 10)
        tx = min(max(0, x1), vis.shape[1] - tw - 8)
        cv2.rectangle(vis, (tx, ty - th - 5), (tx + tw + 7, ty + 5), (0, 0, 0), -1)
        cv2.putText(vis, label, (tx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(vis, (8, 8), (18 + tw + 8, 16 + th + 8), (0, 0, 0), -1)
    cv2.putText(vis, title, (14, 14 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "optional_gate/weights/best_gate.pt"))
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--out", default=str(ROOT / "optional_gate/results/inference_video_gate.mp4"))
    ap.add_argument("--conf", type=float, default=0.55)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--fps", type=int, default=22)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--border-margin", type=int, default=2)
    ap.add_argument("--report", default=str(ROOT / "optional_gate/results/inference_video_gate_report.json"))
    ap.add_argument("--samples-dir", default=str(ROOT / "optional_gate/results/inference_samples"))
    args = ap.parse_args()

    inputs = args.inputs or sorted(glob.glob(str(ROOT / "data/raw_videos_gate/demo_gate_*.webm")))
    if not inputs:
        raise SystemExit("no input videos")
    samples_dir = Path(args.samples_dir).resolve()
    samples_dir.mkdir(parents=True, exist_ok=True)
    demo_meta = {}
    for p in (ROOT / "data/meta_gate/demo_sources.json",):
        if p.exists():
            for c in json.loads(p.read_text())["sources"]:
                demo_meta[c["id"]] = c

    from ultralytics import YOLO
    import imageio_ffmpeg
    model = YOLO(args.model)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
           "-pix_fmt", "bgr24", "-s", "1280x720", "-r", str(args.fps), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    report = {
        "model": str(args.model), "out_video": str(out_path.relative_to(ROOT)),
        "conf_threshold": args.conf, "nms_iou": args.iou, "agnostic_nms": True,
        "imgsz": args.imgsz, "fps": args.fps, "border_margin_px": args.border_margin,
        "cameras": {"fx": FX, "fy": FY, "cx": CX, "cy": CY, "width": 1280, "height": 720},
        "formulas": {"Z": "fx * 1.5 / w_px", "theta_deg": "atan((u - cx) / fx)"},
        "clips": [], "border_filtered_detections": 0,
    }
    total_frames = total_dets = total_multi = total_tracks = 0
    for inp in inputs:
        clip_id = Path(inp).stem
        cfg = demo_meta.get(clip_id, {})
        cap = cv2.VideoCapture(inp)
        if not cap.isOpened():
            print("WARN cannot open", inp)
            continue
        clip = {"id": clip_id, "style": cfg.get("style"), "water": cfg.get("water"),
                "frames": 0, "detections": 0, "multi_gate_frames": 0,
                "max_simultaneous": 0, "tracks": 0, "conf_median": 0.0,
                "z_range_m": None, "theta_range_deg": None,
                "tracks_detail": [], "samples": []}
        confs = []
        zs = []
        ths = []
        tracks = []
        closed = []
        fidx = 0

        def process_batch(frames, start_idx):
            nonlocal total_frames, total_dets, total_multi, total_tracks
            res = model.predict(frames, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                device=args.device, verbose=False, batch=len(frames),
                                agnostic_nms=True, max_det=100)
            for k, r in enumerate(res):
                fi = start_idx + k
                frame = frames[k]
                dets = []
                boxes = r.boxes
                if boxes is not None and len(boxes):
                    xyxy = boxes.xyxy.cpu().numpy()
                    cf = boxes.conf.cpu().numpy()
                    for j in range(len(cf)):
                        x1, y1, x2, y2 = xyxy[j].tolist()
                        m = args.border_margin
                        if x1 <= m or y1 <= m or x2 >= 1280 - 1 - m or y2 >= 720 - 1 - m:
                            report["border_filtered_detections"] += 1
                            continue
                        w = x2 - x1
                        h = y2 - y1
                        if w < 8 or h < 8:
                            continue
                        u = (x1 + x2) / 2
                        z_w = FX * GATE_W / w
                        z_h = FY * GATE_H / h
                        th = math.degrees(math.atan((u - CX) / FX))
                        dets.append({"xyxy": [x1, y1, x2, y2], "conf": float(cf[j]),
                                     "u": u, "w": w, "h": h, "z_w": z_w, "z_h": z_h,
                                     "theta": th})
                total_frames += 1
                clip["frames"] += 1
                clip["detections"] += len(dets)
                total_dets += len(dets)
                if len(dets) >= 2:
                    clip["multi_gate_frames"] += 1
                    total_multi += 1
                clip["max_simultaneous"] = max(clip["max_simultaneous"], len(dets))
                for d in dets:
                    confs.append(d["conf"])
                    zs.append(d["z_w"])
                    ths.append(d["theta"])
                # simple IoU tracker
                used = set()
                for t in tracks:
                    best, bi = 0.0, None
                    for j, dd in enumerate(dets):
                        if j in used:
                            continue
                        v = iou(t["box"], dd["xyxy"])
                        if v > best:
                            best, bi = v, j
                    if bi is not None and best >= 0.3:
                        used.add(bi)
                        t["box"] = dets[bi]["xyxy"]
                        t["last"] = fi
                        t["count"] += 1
                        t["z"].append(dets[bi]["z_w"])
                        t["th"].append(dets[bi]["theta"])
                        t["conf"].append(dets[bi]["conf"])
                        if t["count"] == 5 and not t["saved"]:
                            t["saved"] = True
                            vis = draw_gate(frame, dets,
                                            f"{clip_id} | water={cfg.get('water')} | frame {fi}")
                            fn = samples_dir / f"{clip_id}_{fi:05d}_gate.jpg"
                            cv2.imwrite(str(fn), vis)
                            t["sample"] = str(fn.relative_to(ROOT))
                            clip["samples"].append(t["sample"])
                for j, dd in enumerate(dets):
                    if j in used:
                        continue
                    tracks.append({"box": dd["xyxy"], "first": fi, "last": fi, "count": 1,
                                   "z": [dd["z_w"]], "th": [dd["theta"]], "conf": [dd["conf"]],
                                   "saved": False})
                still = []
                for t in tracks:
                    if fi - t["last"] > 12:
                        closed.append(t)
                    else:
                        still.append(t)
                tracks[:] = still
                title = f"{clip_id} | water={cfg.get('water')} | frame {fi + 1} | det={len(dets)}"
                vis = draw_gate(frame, dets, title)
                writer.stdin.write(vis.tobytes())

        buf = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[1] != 1280 or fr.shape[0] != 720:
                fr = cv2.resize(fr, (1280, 720))
            buf.append(fr)
            if len(buf) >= args.batch:
                process_batch(buf, fidx)
                fidx += len(buf)
                buf = []
        if buf:
            process_batch(buf, fidx)
            fidx += len(buf)
        cap.release()
        closed.extend(tracks)
        tracks.clear()
        for t in closed:
            if t["count"] < 5:
                continue
            clip["tracks"] += 1
            total_tracks += 1
            clip["tracks_detail"].append({
                "first_frame": t["first"], "last_frame": t["last"], "frames": t["count"],
                "conf_median": round(float(np.median(t["conf"])), 3),
                "z_median_m": round(float(np.median(t["z"])), 2),
                "z_min_m": round(float(np.min(t["z"])), 2), "z_max_m": round(float(np.max(t["z"])), 2),
                "theta_median_deg": round(float(np.median(t["th"])), 2),
                "sample": t.get("sample"),
            })
        clip["tracks_detail"].sort(key=lambda x: x["first_frame"])
        if confs:
            clip["conf_median"] = round(float(np.median(confs)), 3)
            clip["z_range_m"] = [round(float(min(zs)), 2), round(float(max(zs)), 2)]
            clip["theta_range_deg"] = [round(float(min(ths)), 1), round(float(max(ths)), 1)]
        report["clips"].append(clip)
        print(f"[{clip_id}] frames={clip['frames']} dets={clip['detections']} "
              f"tracks={clip['tracks']} multi={clip['multi_gate_frames']} "
              f"Z={clip['z_range_m']} theta={clip['theta_range_deg']}", flush=True)

    writer.stdin.close()
    writer.wait()
    report["overall"] = {
        "frames": total_frames, "detections": total_dets, "multi_gate_frames": total_multi,
        "distinct_tracks": total_tracks, "border_filtered_detections": report["border_filtered_detections"],
        "video_size_mb": round(out_path.stat().st_size / 1e6, 2),
        "video_duration_s": round(total_frames / args.fps, 1),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("video saved:", out_path.relative_to(ROOT), f"{out_path.stat().st_size/1e6:.1f} MB")
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
