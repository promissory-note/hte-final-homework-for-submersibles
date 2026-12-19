#!/usr/bin/env python3
"""Record fresh unseen gate clips for the optional gate inference video."""
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
import capture_dataset as C  # noqa: E402
import capture_gate_dataset as G  # noqa: E402

TWO_PI = 6.283185307179586


def P(**kw):
    kw.setdefault("tilt_seed", 1)
    kw.setdefault("gate", None)
    return kw


DEMOS = [
    P(id="demo_gate_01", style="A", gate=0, water="training", duration=24.0,
      d_start=6.4, d_end=2.2, lat_base=0.05, lat_a=0.10, lat_f=0.7, lat_p=0.3,
      y_amp=0.10, y_f=1.1, y_p=0.5, h_amp=0.03, h_f=0.9, h_p=0.2,
      p_base=0.0, p_amp=0.02, p_f=1.0, p_p=0.0),
    P(id="demo_gate_02", style="A", gate=1, water="clear", duration=24.0,
      d_start=2.3, d_end=6.2, lat_base=-0.05, lat_a=0.10, lat_f=0.8, lat_p=1.0,
      y_amp=0.12, y_f=0.9, y_p=1.4, h_amp=0.035, h_f=1.0, h_p=0.6,
      p_base=0.0, p_amp=0.02, p_f=1.2, p_p=0.2),
    P(id="demo_gate_03", style="B", gate=None, water="overcast", duration=26.0,
      x0=-0.5, x1=0.7, x_amp=0.20, x_f=1.1, x_p=0.4,
      z0=5.8, z1=-2.4, z_amp=0.12, z_f=1.3, z_p=0.2,
      y0=1.30, y_amp=0.10, y_f=1.2, y_p=0.0,
      h0=0.0, h_amp=0.18, h_f=1.2, h_p=0.3,
      p_base=0.0, p_amp=0.02, p_f=1.0, p_p=0.0),
    P(id="demo_gate_04", style="C", gate=2, water="green", duration=20.0,
      d=4.3, d_amp=0.4, d_f=1.0, d_p=0.0,
      az_base=0.55, az_amp=0.15, az_f=1.0, az_p=0.5,
      y_amp=0.10, y_f=1.2, y_p=0.0,
      h_amp=0.04, h_f=1.0, h_p=0.0,
      p_base=0.0, p_amp=0.02, p_f=1.0, p_p=0.0),
    # Hard green oblique orbit around gate 1 (same failure geometry as val_04):
    # gate 0 is close/oblique/partially clipped and gate 2 is far behind in fog.
    # Used to showcase the tracker-level low-confidence recovery in the video.
    P(id="demo_gate_05", style="C", gate=1, water="green", duration=26.0,
      d=4.0, d_amp=0.55, d_f=1.2, d_p=1.7,
      az_base=-0.58, az_amp=0.21, az_f=1.35, az_p=0.9,
      y_amp=0.09, y_f=1.5, y_p=0.7,
      h_amp=0.03, h_f=1.1, h_p=2.0,
      p_base=0.0, p_amp=0.035, p_f=0.9, p_p=0.4),
]


def main():
    raw = ROOT / "data" / "raw_videos_gate"
    raw.mkdir(parents=True, exist_ok=True)
    meta_dir = ROOT / "data" / "meta_gate"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(raw / "gates-*.webm")):
        os.remove(f)
    (meta_dir / "demo_sources.json").write_text(
        json.dumps({"sources": DEMOS}, ensure_ascii=False, indent=2), encoding="utf-8")

    driver = C.setup_driver(download_dir=raw)
    results = []
    try:
        info = G.load_gate_page(driver)
        print("gate scene ready:", info, flush=True)
        for cfg in DEMOS:
            sid = cfg["id"]
            before = set(glob.glob(str(raw / "gates-*.webm")))
            driver.execute_script("window.__g.setWater(arguments[0]);", cfg["water"])
            driver.execute_script(
                "const p=window.__g.poseFromCfg(arguments[0], 0); window.__g.drawPose(p);", cfg)
            time.sleep(0.6)
            driver.execute_script("window.__g.startRec();")
            time.sleep(0.7)
            print(f"[{sid}] recording {cfg['duration']}s style={cfg['style']} "
                  f"water={cfg['water']} gate={cfg['gate']}", flush=True)
            t_wall = time.time()
            driver.execute_script("window.__g.startAnim(arguments[0], 1.0);", cfg)
            while True:
                time.sleep(1.0)
                if not driver.execute_script("return window.__g.animAlive();"):
                    break
                if time.time() - t_wall > cfg["duration"] + 30:
                    raise RuntimeError(f"anim timeout {sid}")
            time.sleep(0.6)
            driver.execute_script("window.__g.stopRec();")
            new_file = None
            for _ in range(60):
                time.sleep(0.5)
                dinfo = driver.execute_script("return window.__g.clipInfo();")
                if not dinfo["hidden"]:
                    files = set(glob.glob(str(raw / "gates-*.webm"))) - before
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
                    files = set(glob.glob(str(raw / "gates-*.webm"))) - before
                    if files:
                        f = sorted(files)[-1]
                        s1 = os.path.getsize(f)
                        time.sleep(0.4)
                        if os.path.getsize(f) == s1 and s1 > 10000:
                            new_file = f
                            break
            if new_file is None:
                raise RuntimeError(f"download failed {sid}")
            dest = raw / f"{sid}.webm"
            shutil.move(new_file, dest)
            cap = cv2.VideoCapture(str(dest))
            n = 0
            while cap.read()[0]:
                n += 1
            cap.release()
            size_mb = dest.stat().st_size / 1e6
            print(f"[{sid}] saved {dest.name}: {size_mb:.1f} MB, {n} frames", flush=True)
            results.append({"id": sid, "file": f"data/raw_videos_gate/{sid}.webm",
                            "frames": n, "size_mb": round(size_mb, 2), "cfg": cfg})
            time.sleep(0.5)
    finally:
        driver.quit()
    (meta_dir / "demo_recordings.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE", [(r["id"], r["frames"], r["size_mb"]) for r in results])


if __name__ == "__main__":
    main()
