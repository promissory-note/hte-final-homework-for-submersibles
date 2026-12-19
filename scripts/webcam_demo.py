#!/usr/bin/env python3
"""Live webcam test for the trained digit detector.

Usage:
  source ~/yolo-env/bin/activate
  cd ~/vision_assessment
  python scripts/webcam_demo.py --source 0

Keys in the preview window: q/ESC quit, s save annotated snapshot.
Press s to save snapshots to results/webcam_snapshots/.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from infer_video import draw_frame  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index (0) or video path")
    ap.add_argument("--model", default=str(ROOT / "weights/best.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--hflip", action="store_true", help="horizontally flip frames before inference/display")
    ap.add_argument("--snapshot-dir", default=str(ROOT / "results/webcam_snapshots"))
    ap.add_argument("--no-show", action="store_true", help="run without preview window")
    ap.add_argument("--max-seconds", type=float, default=0, help="auto exit after N seconds (0=never)")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    snap_dir = Path(args.snapshot_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)

    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera/source: {args.source}")
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    win = "Digit Detection - webcam (q quit, s snapshot)"
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 960, 540)

    t_start = time.time()
    t_prev = t_start
    fps = 0.0
    n_frames = 0
    saved = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera read failed / stream ended")
                break
            if args.hflip:
                frame = cv2.flip(frame, 1)
            t0 = time.time()
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                device=args.device, verbose=False, agnostic_nms=True,
                                max_det=100)[0]
            dets = []
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                cf = res.boxes.conf.cpu().numpy()
                cl = res.boxes.cls.cpu().numpy().astype(int)
                for j in range(len(cf)):
                    dets.append({"xyxy": xyxy[j].tolist(), "conf": float(cf[j]), "cls": int(cl[j])})
            now = time.time()
            dt = now - t_prev
            t_prev = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
            title = f"webcam | conf={args.conf:.2f} | {fps:4.1f} FPS | det={len(dets)}"
            vis = draw_frame(frame, dets, title)
            n_frames += 1
            if not args.no_show:
                cv2.imshow(win, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    saved += 1
                    out = snap_dir / f"webcam_{int(time.time())}_{saved}.jpg"
                    cv2.imwrite(str(out), vis)
                    print("saved", out, flush=True)
            else:
                time.sleep(max(0.0, 1 / 30 - (time.time() - t0)))
            if args.max_seconds and time.time() - t_start >= args.max_seconds:
                break
    finally:
        cap.release()
        if not args.no_show:
            cv2.destroyAllWindows()
    print(f"done: frames={n_frames}, time={time.time()-t_start:.1f}s, last_fps={fps:.1f}, "
          f"snapshots_saved={saved}")


if __name__ == "__main__":
    main()
