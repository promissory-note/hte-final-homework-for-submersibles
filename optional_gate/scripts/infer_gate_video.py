#!/usr/bin/env python3
"""Final gate inference: CLAHE enhancement + YOLO-Pose 4 corners + PnP measurement.

For every frame:
  1) CLAHE contrast enhancement (same transform as training)
  2) YOLO-Pose predicts gate bbox + 4 corners (TL,TR,BR,BL) + confidence
  3) cv2.solvePnP (SOLVEPNP_IPPE + solvePnPRefineLM) with known gate size
     (1.5 x 1.2 m) and intrinsics gives optical-axis depth Z and horizontal
     angle theta for ANY oblique view. Z uses a global scale factor fitted on
     the val split after LM refinement.
Overlay: box, 4 corner keypoints, centre point, confidence, Z (m), theta (deg).
"""
import argparse
import glob
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from underwater_enhance import enhance_underwater  # noqa: E402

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


def pnp_from_kpts(kpts, max_reproj=15.0):
    if kpts is None or len(kpts) != 4:
        return None
    pts = np.asarray(kpts, dtype=np.float64)
    try:
        ok, rvec, tvec = cv2.solvePnP(OBJ_PTS, pts, K, None, flags=cv2.SOLVEPNP_IPPE)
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
        proj, _ = cv2.projectPoints(OBJ_PTS, rvec, tvec, K, None)
        reproj = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, axis=1))))
        x = float(tvec[0, 0]) * scale
        y = float(tvec[1, 0]) * scale
        z = z_raw * scale
    except cv2.error:
        return None
    if not np.isfinite(reproj) or reproj > max_reproj:
        return None
    return {"z": z, "theta": math.degrees(math.atan2(x, z)),
            "x": x, "y": y, "reproj": reproj}


def draw_gate(frame, dets, title):
    vis = frame.copy()
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = [int(round(v)) for v in d["xyxy"]]
        col = (0, 220, 255) if i % 2 == 0 else (255, 160, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        for kp in d["kpts"]:
            cv2.circle(vis, (int(round(kp[0])), int(round(kp[1]))), 3, (0, 0, 255), -1, cv2.LINE_AA)
        u, v = int(round(d["cx_px"])), int(round(d["cy_px"]))
        cv2.drawMarker(vis, (u, v), col, cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
        label = f"gate {d['conf']:.2f}  Z={d['z']:.2f}m  th={d['theta']:+.1f}deg"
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
    ap.add_argument("--model", default=str(ROOT / "optional_gate/weights/best_gate_pose.pt"))
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--out", default=str(ROOT / "optional_gate/results/inference_video_gate.mp4"))
    ap.add_argument("--conf", type=float, default=0.8, help="high-confidence immediate threshold")
    ap.add_argument("--low-conf", type=float, default=0.10, help="candidate threshold fed to tracker")
    ap.add_argument("--confirm-frames", type=int, default=8)
    ap.add_argument("--track-mean-conf", type=float, default=0.5)
    ap.add_argument("--track-iou", type=float, default=0.3)
    ap.add_argument("--smooth-window", type=int, default=5)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--fps", type=int, default=22)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--border-margin", type=float, default=0.5)
    ap.add_argument("--report", default=str(ROOT / "optional_gate/results/inference_video_gate_report.json"))
    ap.add_argument("--samples-dir", default=str(ROOT / "optional_gate/results/inference_samples"))
    args = ap.parse_args()

    inputs = args.inputs or sorted(glob.glob(str(ROOT / "data/raw_videos_gate/demo_gate_*.webm")))
    if not inputs:
        raise SystemExit("no input videos")
    samples_dir = Path(args.samples_dir).resolve()
    samples_dir.mkdir(parents=True, exist_ok=True)
    demo_meta = {}
    for c in json.loads((ROOT / "data/meta_gate/demo_sources.json").read_text())["sources"]:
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
        "preprocessing": "CLAHE on LAB L channel, clipLimit=2.0, tile 8x8",
        "measurement": f"4-corner solvePnP (SOLVEPNP_IPPE + solvePnPRefineLM, Z scale {PNP_Z_SCALE_VAL_FIT:.6f}), gate 1.5m x 1.2m",
        "pnp_solver": "SOLVEPNP_IPPE + solvePnPRefineLM",
        "pnp_depth_scale_calibration": PNP_Z_SCALE_VAL_FIT,
        "pnp_depth_scale_calibration_source": "least-squares fit on val split after LM refinement",
        "conf_threshold": args.conf, "low_conf_threshold": args.low_conf,
        "tracker": {"confirm_frames": args.confirm_frames, "track_mean_conf": args.track_mean_conf,
                    "track_iou": args.track_iou, "smooth_window": args.smooth_window},
        "tracker_recovered_tracks": 0, "low_conf_candidates": 0,
        "nms_iou": args.iou, "agnostic_nms": True,
        "imgsz": args.imgsz, "fps": args.fps, "border_margin_px": args.border_margin,
        "cameras": {"fx": FX, "fy": FY, "cx": CX, "cy": CY, "width": 1280, "height": 720},
        "clips": [], "border_filtered_detections": 0, "pnp_failures": 0,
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
                "frames": 0, "detections": 0, "multi_gate_frames": 0, "max_simultaneous": 0,
                "tracks": 0, "conf_median": 0.0, "z_range_m": None, "theta_range_deg": None,
                "tracks_detail": [], "samples": [], "pnp_ok": 0, "pnp_fail": 0}
        confs, zs, ths, tracks, closed = [], [], [], [], []
        clip["tracker_recovered_tracks"] = 0
        fidx = 0

        def process_batch(frames, start_idx):
            nonlocal total_frames, total_dets, total_multi, total_tracks
            enh = [enhance_underwater(f) for f in frames]
            res = model.predict(enh, imgsz=args.imgsz, conf=args.low_conf, iou=args.iou,
                                device=args.device, verbose=False, batch=len(enh),
                                agnostic_nms=True, max_det=100)
            for k, r in enumerate(res):
                fi = start_idx + k
                frame = enh[k]
                dets = []
                boxes = r.boxes
                kdata = None
                if getattr(r, "keypoints", None) is not None and r.keypoints is not None:
                    try:
                        kdata = r.keypoints.data.cpu().numpy()
                    except Exception:
                        kdata = None
                if boxes is not None and len(boxes):
                    xyxy = boxes.xyxy.cpu().numpy()
                    cf = boxes.conf.cpu().numpy()
                    for j in range(len(cf)):
                        x1, y1, x2, y2 = xyxy[j].tolist()
                        m = args.border_margin
                        if x1 <= m or y1 <= m or x2 >= 1280 - 1 - m or y2 >= 720 - 1 - m:
                            report["border_filtered_detections"] += 1
                            continue
                        kpts = kdata[j][:, :2].tolist() if kdata is not None else None
                        pnp = pnp_from_kpts(kpts)
                        if pnp is None:
                            clip["pnp_fail"] += 1
                            report["pnp_failures"] += 1
                            # fallback to bbox width formula (near-frontal only)
                            w = max(1.0, x2 - x1)
                            u = (x1 + x2) / 2
                            pnp = {"z": FX * 1.5 / w,
                                   "theta": math.degrees(math.atan((u - CX) / FX))}
                            kpts = kpts or [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                        else:
                            clip["pnp_ok"] += 1
                        dets.append({"xyxy": [x1, y1, x2, y2], "conf": float(cf[j]),
                                     "kpts": kpts, "z": pnp["z"], "theta": pnp["theta"],
                                     "cx_px": (x1 + x2) / 2, "cy_px": (y1 + y2) / 2})
                # ---------------- tracker-level recovery (Plan 2) ----------------
                n_low = sum(1 for d in dets if d["conf"] < args.conf)
                report["low_conf_candidates"] += n_low
                used = set()
                for t in tracks:
                    best, bi = 0.0, None
                    for j, dd in enumerate(dets):
                        if j in used:
                            continue
                        v = iou(t["box"], dd["xyxy"])
                        if v > best:
                            best, bi = v, j
                    if bi is not None and best >= args.track_iou:
                        used.add(bi)
                        t["box"] = dets[bi]["xyxy"]
                        t["last"] = fi
                        t["count"] += 1
                        t["z"].append(dets[bi]["z"])
                        t["th"].append(dets[bi]["theta"])
                        t["conf"].append(dets[bi]["conf"])
                        dets[bi]["track"] = t
                for j, dd in enumerate(dets):
                    if j in used:
                        continue
                    tr = {"box": dd["xyxy"], "first": fi, "last": fi, "count": 1,
                          "z": [dd["z"]], "th": [dd["theta"]], "conf": [dd["conf"]],
                          "confirmed": False, "recovered": False, "saved": False}
                    tracks.append(tr)
                    dd["track"] = tr
                for tr in tracks:
                    if tr.get("confirmed"):
                        # demote tracks whose recent confidence collapses (suppress
                        # long low-confidence false-positive tails)
                        if tr["count"] >= 10:
                            last = tr["conf"][-10:]
                            if float(np.mean(last)) < 0.40 and max(last) < args.conf:
                                tr["confirmed"] = False
                        continue
                    high = (tr["count"] >= 3 and max(tr["conf"]) >= args.conf and
                            float(np.mean(tr["conf"])) >= 0.5)
                    # Conservative low-confidence track confirmation: needs many
                    # matches, high mean confidence and at least one moderately
                    # confident frame, so background noise never gets confirmed.
                    low_ok = (tr["count"] >= args.confirm_frames and
                              float(np.mean(tr["conf"])) >= args.track_mean_conf and
                              float(np.median(tr["conf"])) >= 0.45 and
                              max(tr["conf"]) >= 0.55)
                    if high or low_ok:
                        tr["confirmed"] = True
                        if not high and not tr.get("recovered"):
                            tr["recovered"] = True
                            clip["tracker_recovered_tracks"] += 1
                            report["tracker_recovered_tracks"] += 1
                # keep only detections belonging to confirmed tracks
                dets = [d for d in dets if d.get("track", {}).get("confirmed", False)]
                # temporal median smoothing of Z/theta for display
                for d in dets:
                    tr = d["track"]
                    if len(tr["z"]) >= 2:
                        win = args.smooth_window
                        d["z_raw"] = d["z"]
                        d["theta_raw"] = d["theta"]
                        d["z"] = float(np.median(tr["z"][-win:]))
                        d["theta"] = float(np.median(tr["th"][-win:]))
                still = []
                for tr in tracks:
                    if fi - tr["last"] > 12:
                        closed.append(tr)
                    else:
                        still.append(tr)
                tracks[:] = still
                total_frames += 1
                clip["frames"] += 1
                clip["detections"] += len(dets)
                total_dets += len(dets)
                if len(dets) >= 2:
                    clip["multi_gate_frames"] += 1
                    total_multi += 1
                clip["max_simultaneous"] = max(clip["max_simultaneous"], len(dets))
                # sample snapshot when a confirmed track reaches 5 frames
                for d in dets:
                    tr = d["track"]
                    if tr["count"] >= 5 and not tr["saved"]:
                        tr["saved"] = True
                        vis_s = draw_gate(frame, dets,
                                          f"{clip_id} | water={cfg.get('water')} | frame {fi}")
                        fn = samples_dir / f"{clip_id}_{fi:05d}_gate_pnp.jpg"
                        cv2.imwrite(str(fn), vis_s)
                        tr["sample"] = str(fn.relative_to(ROOT))
                        clip["samples"].append(tr["sample"])
                for d in dets:
                    confs.append(d["conf"])
                    zs.append(d["z"])
                    ths.append(d["theta"])
                title = (f"{clip_id} | water={cfg.get('water')} | frame {fi + 1} | det={len(dets)} "
                         f"| PnP")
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
            if t["count"] < 5 or not t.get("confirmed", False):
                continue
            clip["tracks"] += 1
            total_tracks += 1
            clip["tracks_detail"].append({
                "first_frame": t["first"], "last_frame": t["last"], "frames": t["count"],
                "conf_median": round(float(np.median(t["conf"])), 3),
                "z_median_m": round(float(np.median(t["z"])), 2),
                "z_min_m": round(float(np.min(t["z"])), 2), "z_max_m": round(float(np.max(t["z"])), 2),
                "theta_median_deg": round(float(np.median(t["th"])), 2),
                "recovered_by_tracker": bool(t.get("recovered", False)),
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
              f"Z={clip['z_range_m']} theta={clip['theta_range_deg']} "
              f"pnp_ok={clip['pnp_ok']} fail={clip['pnp_fail']}", flush=True)

    writer.stdin.close()
    writer.wait()
    report["overall"] = {
        "frames": total_frames, "detections": total_dets, "multi_gate_frames": total_multi,
        "distinct_tracks": total_tracks,
        "border_filtered_detections": report["border_filtered_detections"],
        "pnp_failures": report["pnp_failures"],
        "tracker_recovered_tracks": report["tracker_recovered_tracks"],
        "low_conf_candidates": report["low_conf_candidates"],
        "video_size_mb": round(out_path.stat().st_size / 1e6, 2),
        "video_duration_s": round(total_frames / args.fps, 1),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("video saved:", out_path.relative_to(ROOT), f"{out_path.stat().st_size/1e6:.1f} MB")
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
