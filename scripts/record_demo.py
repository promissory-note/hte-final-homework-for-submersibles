#!/usr/bin/env python3
"""Record fresh (never trained on) simulator clips for the inference video."""
import argparse
import glob
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
import capture_dataset as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO_SEED = 778899


def make_demo_sources(dataset_orders):
    rng = random.Random(DEMO_SEED)
    used = set(dataset_orders)
    specs = [
        ("demo_01", "A", "training", 46.0, False),
        ("demo_02", "A", "overcast", 46.0, True),   # travel backwards along the rope
        ("demo_03", "B", "clear", 42.0, False),     # high altitude, multi-digit
        ("demo_04", "C", "green", 38.0, False),     # low close-ups, murky water
    ]
    out = []
    for i, (sid, style, water, dur, reverse) in enumerate(specs, 1):
        cfg = C.make_source_cfg("demo", i, style, water, used, rng)
        cfg["id"] = sid
        cfg["duration"] = dur
        if reverse:
            cfg["z_start"], cfg["z_end"] = cfg["z_end"], cfg["z_start"]
        cfg.pop("target_frames", None)
        out.append(cfg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--only", default="", help="comma separated ids")
    args = ap.parse_args()
    raw = ROOT / "data" / "raw_videos"
    raw.mkdir(parents=True, exist_ok=True)
    meta_dir = ROOT / "data" / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    # purge old downloads
    for f in glob.glob(str(raw / "digits-*.webm")):
        os.remove(f)
    src_meta = json.loads((meta_dir / "sources.json").read_text())
    dataset_orders = {tuple(s["order"]) for s in src_meta["sources"]}
    demos = make_demo_sources(dataset_orders)
    only = [x for x in args.only.split(",") if x]
    if only:
        demos = [c for c in demos if c["id"] in only]
    (meta_dir / "demo_sources.json").write_text(
        json.dumps({"seed": DEMO_SEED, "sources": demos}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    driver = C.setup_driver(download_dir=raw)
    results = []
    try:
        if not C.load_page(driver):
            raise RuntimeError("page load failed")
        for cfg in demos:
            sid = cfg["id"]
            before = set(glob.glob(str(raw / "digits-*.webm")))
            driver.execute_script("window.__h.setupSource(arguments[0]);", cfg)
            driver.execute_script(
                "const p=window.__h.poseFromCfg(arguments[0], 0); window.__h.drawPose(p);", cfg)
            time.sleep(0.6)
            driver.execute_script("window.__h.startRec();")
            time.sleep(0.7)
            print(f"[{sid}] recording {cfg['duration']}s virtual, style={cfg['style']} "
                  f"water={cfg['water']} order={''.join(map(str,cfg['order']))}", flush=True)
            t_wall = time.time()
            driver.execute_script("window.__h.startAnim(arguments[0], arguments[1]);",
                                  cfg, args.speed)
            while True:
                time.sleep(1.0)
                alive = driver.execute_script("return window.__h.animAlive();")
                if not alive:
                    break
                if time.time() - t_wall > cfg["duration"] / args.speed + 30:
                    raise RuntimeError(f"anim timeout for {sid}")
            time.sleep(0.6)
            driver.execute_script("window.__h.stopRec();")
            # wait for clip to be finalized and downloaded
            new_file = None
            for _ in range(60):
                time.sleep(0.5)
                info = driver.execute_script("return window.__h.clipInfo();")
                if not info["hidden"]:
                    files = set(glob.glob(str(raw / "digits-*.webm"))) - before
                    if files:
                        f = sorted(files)[-1]
                        s1 = os.path.getsize(f)
                        time.sleep(0.4)
                        if os.path.getsize(f) == s1 and s1 > 10000:
                            new_file = f
                            break
            if new_file is None:
                driver.find_element("id", "latest").click()
                for _ in range(40):
                    time.sleep(0.5)
                    files = set(glob.glob(str(raw / "digits-*.webm"))) - before
                    if files:
                        f = sorted(files)[-1]
                        s1 = os.path.getsize(f)
                        time.sleep(0.4)
                        if os.path.getsize(f) == s1 and s1 > 10000:
                            new_file = f
                            break
            if new_file is None:
                raise RuntimeError(f"download failed for {sid}")
            dest = raw / f"{sid}.webm"
            shutil.move(new_file, dest)
            cap = cv2.VideoCapture(str(dest))
            n = 0
            while cap.read()[0]:
                n += 1
            cap.release()
            size_mb = dest.stat().st_size / 1e6
            print(f"[{sid}] saved {dest.name}: {size_mb:.1f} MB, {n} frames", flush=True)
            results.append({"id": sid, "file": f"data/raw_videos/{sid}.webm",
                            "frames": n, "size_mb": round(size_mb, 2), "cfg": cfg})
            time.sleep(0.5)
    finally:
        driver.quit()
    (meta_dir / "demo_recordings.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE", [(r["id"], r["frames"], r["size_mb"]) for r in results])


if __name__ == "__main__":
    main()
