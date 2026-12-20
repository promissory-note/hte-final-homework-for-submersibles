#!/usr/bin/env python3
"""Run standardized Ultralytics validation and save metrics to JSON."""
import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU used by Ultralytics val")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--half", action="store_true", help="FP16 validation on CUDA")
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = YOLO(args.model)
    metrics = model.val(data=args.data, split=args.split, imgsz=args.imgsz, conf=args.conf,
                        iou=args.iou, batch=args.batch, device=args.device, half=args.half,
                        project=args.project, name=args.name, plots=True, verbose=True,
                        workers=8, save_json=False, exist_ok=True)
    names = metrics.names
    per_class = {}
    box = metrics.box
    all_ap = getattr(box, "all_ap", None)
    for i, cls_idx in enumerate(box.ap_class_index):
        c = str(cls_idx)
        pc = {}
        if all_ap is not None:
            arr = all_ap[i]
            try:
                arr = np.asarray(arr, dtype=float)
                pc["ap50_95"] = float(arr.mean())
                pc["ap50"] = float(arr[0])
            except Exception:
                pass
        for key, attr in [("precision", "p"), ("recall", "r"), ("f1", "f1"), ("ap", "ap"), ("ap50", "ap50")]:
            arr = getattr(box, attr, None)
            if arr is not None and key not in pc:
                try:
                    v = np.asarray(arr[i], dtype=float)
                    pc[key] = float(v.mean()) if v.ndim else float(v)
                except Exception:
                    pass
        per_class[c] = pc
    if "maps" in box.__dict__ and len(per_class) == len(box.maps):
        for i, cls_idx in enumerate(box.ap_class_index):
            per_class[str(cls_idx)]["map50_95"] = float(box.maps[i])
    out = {
        "model": args.model, "split": args.split, "imgsz": args.imgsz,
        "val_conf": args.conf, "val_nms_iou": args.iou, "half": bool(args.half),
        "results_dict": {k: float(v) for k, v in metrics.results_dict.items()},
        "speed_ms_per_image": {k: float(v) for k, v in metrics.speed.items()},
        "per_class": per_class,
        "class_names": {int(k): v for k, v in names.items()},
    }
    if hasattr(metrics, "confusion_matrix") and metrics.confusion_matrix is not None:
        try:
            cm = metrics.confusion_matrix.matrix
            out["confusion_matrix_raw"] = cm.tolist()
        except Exception:
            pass
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["results_dict"], indent=2))
    print("speed", out["speed_ms_per_image"])
    print("per_class", json.dumps(per_class, indent=2))


if __name__ == "__main__":
    main()
