#!/usr/bin/env python3
"""Measure model size and inference latency on the validation images."""
import argparse
import glob
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="label=path pairs")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="results/benchmark.json")
    args = ap.parse_args()

    paths = sorted(glob.glob(str(ROOT / "data/dataset/images/val/*.jpg")))[:args.n]
    rows = []
    for spec in args.models:
        label, model_path = spec.split("=", 1)
        model = YOLO(model_path)
        n_params = sum(p.numel() for p in model.model.parameters())
        size_mb = Path(model_path).stat().st_size / 1e6
        # warmup
        model.predict(paths[:8], imgsz=args.imgsz, conf=args.conf, device=args.device,
                      verbose=False, batch=8)
        torch.cuda.synchronize() if str(args.device) != "cpu" else None
        # single-image latency (sequential calls)
        t0 = time.perf_counter()
        for p in paths:
            model.predict(p, imgsz=args.imgsz, conf=args.conf, device=args.device,
                          verbose=False)
        if str(args.device) != "cpu":
            torch.cuda.synchronize()
        ms_b1 = (time.perf_counter() - t0) * 1000 / len(paths)
        # batched throughput
        t0 = time.perf_counter()
        model.predict(paths, imgsz=args.imgsz, conf=args.conf, device=args.device,
                      verbose=False, batch=16)
        if str(args.device) != "cpu":
            torch.cuda.synchronize()
        ms_b16 = (time.perf_counter() - t0) * 1000 / len(paths)
        # raw forward time (torch, after preprocessing)
        dev = torch.device("cpu") if str(args.device) == "cpu" else torch.device(f"cuda:{args.device}")
        x = torch.rand(1, 3, args.imgsz, args.imgsz, device=dev)
        model.model.to(dev).eval()
        with torch.no_grad():
            for _ in range(10):
                model.model(x)
            if str(args.device) != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                model.model(x)
            if str(args.device) != "cpu":
                torch.cuda.synchronize()
            raw_ms = (time.perf_counter() - t0) * 1000 / 50
        rows.append({"name": label, "model": model_path, "params": int(n_params),
                     "size_mb": round(size_mb, 2), "latency_b1_ms_per_img": round(ms_b1, 2),
                     "latency_b16_ms_per_img": round(ms_b16, 2),
                     "raw_forward_ms": round(raw_ms, 2), "imgsz": args.imgsz,
                     "conf": args.conf, "device": str(args.device)})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
