#!/usr/bin/env python3
"""Collect gate frames from the simulator with exact boxes + GT depth/azimuth."""
import argparse
import base64
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import capture_dataset as C  # noqa: E402

GATE_SEED = 20261220
IMG_W, IMG_H = 1280, 720
HELPER_JS = (Path(__file__).parent / "gate_helper.js").read_text()
FX = FY = 640.0 / math.tan(math.radians(40.0))
CX, CY = 640.0, 360.0

PLAN = {
    "train": {
        "items": [("A", 0), ("A", 1), ("A", 2), ("A", 0), ("A", 1), ("A", 2), ("A", 0), ("A", 1),
                  ("B", None), ("B", None), ("B", None), ("B", None),
                  ("C", 0), ("C", 1), ("C", 2),
                  ("D", None), ("D", None), ("D", None)],
        "waters": ["training", "clear", "overcast", "green"],
        "frames": 80, "neg_frames": 40,
    },
    "val": {
        "items": [("A", 0), ("A", 2), ("B", None), ("C", 1)],
        "waters": ["clear", "training", "overcast", "green"],
        "frames": 60, "neg_frames": 40,
    },
    "test": {
        "items": [("A", 0), ("A", 1), ("B", None), ("C", 2), ("D", None)],
        "waters": ["clear", "training", "overcast", "green", "overcast"],
        "frames": 60, "neg_frames": 40,
    },
}


def make_cfg(split, idx, style, gi, water, rng):
    cfg = {"id": f"{split}_{idx:02d}", "split": split, "style": style, "gate": gi,
           "water": water, "tilt_seed": rng.randrange(1, 2**31 - 1)}
    if style == "A":
        if idx % 2 == 0:
            cfg["d_start"], cfg["d_end"] = rng.uniform(6.4, 6.9), rng.uniform(2.1, 2.6)
        else:
            cfg["d_start"], cfg["d_end"] = rng.uniform(2.1, 2.6), rng.uniform(6.4, 6.9)
        cfg.update({
            "duration": rng.uniform(26, 34),
            "lat_base": rng.uniform(-0.12, 0.12), "lat_a": rng.uniform(0.06, 0.18),
            "lat_f": rng.uniform(0.6, 1.4), "lat_p": rng.uniform(0, 2 * math.pi),
            "y_amp": rng.uniform(0.08, 0.22), "y_f": rng.uniform(0.7, 1.8),
            "y_p": rng.uniform(0, 2 * math.pi),
            "h_amp": rng.uniform(0.02, 0.05), "h_f": rng.uniform(0.8, 2.0),
            "h_p": rng.uniform(0, 2 * math.pi),
            "p_base": rng.uniform(-0.015, 0.015), "p_amp": rng.uniform(0.01, 0.03),
            "p_f": rng.uniform(0.8, 1.8), "p_p": rng.uniform(0, 2 * math.pi),
        })
    elif style == "C":
        sign = 1 if idx % 2 else -1
        cfg.update({
            "duration": rng.uniform(24, 32),
            "d": rng.uniform(3.8, 4.8), "d_amp": rng.uniform(0.3, 0.7),
            "d_f": rng.uniform(0.7, 1.4), "d_p": rng.uniform(0, 2 * math.pi),
            "az_base": sign * rng.uniform(0.42, 0.60), "az_amp": rng.uniform(0.12, 0.22),
            "az_f": rng.uniform(0.8, 1.6), "az_p": rng.uniform(0, 2 * math.pi),
            "y_amp": rng.uniform(0.08, 0.20), "y_f": rng.uniform(0.8, 1.8),
            "y_p": rng.uniform(0, 2 * math.pi),
            "h_amp": rng.uniform(0.03, 0.06), "h_f": rng.uniform(0.8, 1.8),
            "h_p": rng.uniform(0, 2 * math.pi),
            "p_base": rng.uniform(-0.02, 0.02), "p_amp": rng.uniform(0.015, 0.04),
            "p_f": rng.uniform(0.8, 1.8), "p_p": rng.uniform(0, 2 * math.pi),
        })
    elif style == "B":
        cfg.update({
            "duration": rng.uniform(24, 30),
            "x0": rng.uniform(-0.8, 0.3), "x1": rng.uniform(-0.2, 1.0),
            "x_amp": rng.uniform(0.15, 0.35), "x_f": rng.uniform(0.8, 1.6),
            "x_p": rng.uniform(0, 2 * math.pi),
            "z0": rng.uniform(5.4, 6.0), "z1": rng.uniform(-2.8, -2.2),
            "z_amp": rng.uniform(0.08, 0.20), "z_f": rng.uniform(0.8, 1.6),
            "z_p": rng.uniform(0, 2 * math.pi),
            "y0": rng.uniform(1.20, 1.35), "y_amp": rng.uniform(0.08, 0.16),
            "y_f": rng.uniform(0.8, 1.8), "y_p": rng.uniform(0, 2 * math.pi),
            "h0": rng.uniform(-0.10, 0.10), "h_amp": rng.uniform(0.12, 0.25),
            "h_f": rng.uniform(0.8, 1.6), "h_p": rng.uniform(0, 2 * math.pi),
            "p_base": rng.uniform(-0.02, 0.02), "p_amp": rng.uniform(0.015, 0.03),
            "p_f": rng.uniform(0.8, 1.8), "p_p": rng.uniform(0, 2 * math.pi),
        })
    else:  # D negative: look away from gates (+z)
        cfg.update({
            "duration": rng.uniform(20, 26),
            "x0": rng.uniform(-1.5, 1.5), "x1": rng.uniform(-1.5, 1.5),
            "z0": rng.uniform(4.8, 5.8), "z1": rng.uniform(7.5, 8.8),
            "y0": rng.uniform(1.0, 1.45), "y_amp": rng.uniform(0.05, 0.12),
            "y_f": rng.uniform(0.8, 1.8), "y_p": rng.uniform(0, 2 * math.pi),
            "h0": math.pi + rng.uniform(-0.2, 0.2), "h_amp": rng.uniform(0.05, 0.12),
            "h_f": rng.uniform(0.8, 1.6), "h_p": rng.uniform(0, 2 * math.pi),
            "p_base": rng.uniform(-0.04, 0.04), "p_amp": rng.uniform(0.01, 0.04),
            "p_f": rng.uniform(0.8, 1.8), "p_p": rng.uniform(0, 2 * math.pi),
        })
    return cfg


def build_sources():
    rng = random.Random(GATE_SEED)
    out = []
    for split, plan in PLAN.items():
        for i, (style, gi) in enumerate(plan["items"], 1):
            water = plan["waters"][(i - 1) % len(plan["waters"])]
            cfg = make_cfg(split, i, style, gi, water, rng)
            cfg["target_frames"] = plan["neg_frames"] if style == "D" else plan["frames"]
            out.append(cfg)
    # Extra training-only sources: green (murky) water across frontal / corridor /
    # oblique views, including closer orbits (more occlusion by other gates).
    extra_train = [("A", 0), ("A", 1), ("A", 2), ("B", None), ("B", None), ("B", None),
                   ("C", 0), ("C", 1), ("C", 2), ("C", 0), ("C", 1), ("C", 2)]
    for j, (style, gi) in enumerate(extra_train, start=19):
        cfg = make_cfg("train", j, style, gi, "green", rng)
        if style == "C":
            cfg["d"] = rng.uniform(2.8, 4.3)
        cfg["target_frames"] = PLAN["train"]["frames"]
        out.append(cfg)
    # Extra stage-2 hard training sources: replicate the val_04 failure pattern
    # (green water, orbit around gate 1 with gate 0 close/oblique and gate 2 far
    # behind/occluded) plus symmetric gate 0/2 orbits.
    hard_gates = [1, 1, 1, 1, 1, 1, 0, 0, 2, 2]
    for j, gi in enumerate(hard_gates, start=31):
        cfg = make_cfg("train", j, "C", gi, "green", rng)
        if gi == 1:
            cfg["d"] = rng.uniform(3.7, 4.4)
            cfg["az_base"] = -rng.uniform(0.50, 0.68)
        else:
            cfg["d"] = rng.uniform(3.2, 4.2)
            sign = 1 if (j % 2 == 0) else -1
            cfg["az_base"] = sign * rng.uniform(0.48, 0.65)
        cfg["az_amp"] = rng.uniform(0.15, 0.25)
        cfg["d_amp"] = rng.uniform(0.30, 0.60)
        cfg["duration"] = rng.uniform(24, 32)
        cfg["target_frames"] = PLAN["train"]["frames"]
        out.append(cfg)
    return out


def sample_times(cfg, n_request, rng):
    dur = cfg["duration"]
    times = []
    for k in range(n_request):
        base = dur * (k + 0.5) / n_request
        jitter = (rng.random() - 0.5) * (dur / n_request) * 0.8
        times.append(max(0.0, min(dur, base + jitter)))
    return sorted(times)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def filter_frame(boxes, negative):
    valid = []
    for b in boxes:
        if not b.get("allFront", False):
            continue
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        ix1, iy1 = max(0.0, x1), max(0.0, y1)
        ix2, iy2 = min(float(IMG_W), x2), min(float(IMG_H), y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area = max(1e-6, (x2 - x1) * (y2 - y1))
        frac = inter / area
        if negative:
            if frac > 0.02:
                return [], "visible_in_negative"
            continue
        inside = x1 >= 0 and y1 >= 0 and x2 <= IMG_W and y2 <= IMG_H
        if not inside:
            # Partial/edge gates are simply not labelled; other complete gates in
            # the same frame are still usable.
            continue
        if (x2 - x1) < 24 or (y2 - y1) < 20:
            return [], "tiny_gate"
        valid.append(b)
    if negative:
        return [], None
    if not valid:
        return [], "no_gate"
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            a, b = valid[i], valid[j]
            if iou((a["x1"], a["y1"], a["x2"], a["y2"]),
                   (b["x1"], b["y1"], b["x2"], b["y2"])) > 0.55:
                return [], "overlap"
    return valid, None


def load_gate_page(d):
    d.get(C.URL)
    for _ in range(80):
        time.sleep(0.5)
        ready = d.execute_script(
            "return !!(document.getElementById('rec') && !document.getElementById('rec').disabled)")
        if ready:
            break
    else:
        raise RuntimeError("page not ready")
    d.execute_script(
        "const s=document.createElement('script'); s.textContent=arguments[0];"
        "document.documentElement.appendChild(s); s.remove();", HELPER_JS)
    info = d.execute_script("return window.__g.setup();")
    time.sleep(0.5)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "gate_dataset"))
    args = ap.parse_args()
    ds = Path(args.out)
    for sp in ("train", "val", "test"):
        (ds / "images" / sp).mkdir(parents=True, exist_ok=True)
        (ds / "labels" / sp).mkdir(parents=True, exist_ok=True)
    meta_dir = ROOT / "data" / "meta_gate"
    meta_dir.mkdir(parents=True, exist_ok=True)

    all_sources = build_sources()
    driver = C.setup_driver()
    rng = random.Random(GATE_SEED + 11)
    summary_sources = []
    meta_fh = (meta_dir / "frames.jsonl").open("w", encoding="utf-8")
    stats = {"saved": 0, "boxes": 0, "negative_images": 0, "multi_gate_images": 0,
             "rejected": 0, "reject_reasons": {}}
    t_start = time.time()
    try:
        info = load_gate_page(driver)
        print("gate scene ready:", info, flush=True)
        for si, cfg in enumerate(all_sources):
            split = cfg["split"]
            negative = cfg["style"] == "D"
            target = cfg["target_frames"]
            times = sample_times(cfg, int(math.ceil(target * 1.5)), rng)
            driver.execute_script("window.__g.setWater(arguments[0]);", cfg["water"])
            time.sleep(0.15)
            saved = 0
            rejected = 0
            reasons = {}
            box_count = 0
            multi_imgs = 0
            neg_saved = 0
            save_idx = 0
            pos = 0
            while pos < len(times) and saved < target:
                batch = times[pos:pos + 6]
                pos += 6
                res = driver.execute_async_script(
                    "const cb=arguments[arguments.length-1];"
                    "window.__g.captureBatch(arguments[0], arguments[1])"
                    ".then(r=>cb(r)).catch(e=>cb({error:String(e)}));", cfg, batch)
                if isinstance(res, dict) and res.get("error"):
                    raise RuntimeError(f"capture error {cfg['id']}: {res['error']}")
                for item in res:
                    if saved >= target:
                        break
                    valid, reason = filter_frame(item["boxes"], negative)
                    if reason is not None:
                        rejected += 1
                        reasons[reason] = reasons.get(reason, 0) + 1
                        continue
                    stem = f"{cfg['id']}_{save_idx:04d}"
                    img_path = ds / "images" / split / f"{stem}.jpg"
                    lbl_path = ds / "labels" / split / f"{stem}.txt"
                    img_path.write_bytes(base64.b64decode(item["b64"]))
                    lines = []
                    boxes_meta = []
                    present = set()
                    for b in valid:
                        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
                        cx = (x1 + x2) / 2 / IMG_W
                        cy = (y1 + y2) / 2 / IMG_H
                        bw = (x2 - x1) / IMG_W
                        bh = (y2 - y1) / IMG_H
                        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                        present.add(b["gi"])
                        box_count += 1
                        boxes_meta.append({
                            "gate": int(b["gi"]),
                            "xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                            "pts": [[round(pt[0], 2), round(pt[1], 2)] for pt in b.get("pts", [])],
                            "depth_z": round(b["depthZ"], 4),
                            "theta_deg": round(b["thetaDeg"], 4),
                            "frontal_deg": round(b["frontalDeg"], 3),
                            "center_u": round(b["centerU"], 2), "center_v": round(b["centerV"], 2),
                        })
                    lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
                    if not lines:
                        neg_saved += 1
                    if len(valid) >= 2:
                        multi_imgs += 1
                    meta_fh.write(json.dumps({
                        "image": f"images/{split}/{stem}.jpg", "split": split,
                        "source": cfg["id"], "style": cfg["style"], "gate": cfg["gate"],
                        "water": cfg["water"], "t": round(item["t"], 3),
                        "pose": item["pose"], "boxes": boxes_meta,
                    }, ensure_ascii=False) + "\n")
                    saved += 1
                    save_idx += 1
            stats["saved"] += saved
            stats["boxes"] += box_count
            stats["negative_images"] += neg_saved
            stats["multi_gate_images"] += multi_imgs
            stats["rejected"] += rejected
            for k, v in reasons.items():
                stats["reject_reasons"][k] = stats["reject_reasons"].get(k, 0) + v
            summary_sources.append({
                "id": cfg["id"], "split": split, "style": cfg["style"], "gate": cfg["gate"],
                "water": cfg["water"], "images": saved, "boxes": box_count,
                "multi_gate_images": multi_imgs, "negative_images": neg_saved,
                "rejected": rejected, "cfg": cfg,
            })
            print(f"[{si+1}/{len(all_sources)}] {cfg['id']} {cfg['style']} gate={cfg['gate']} "
                  f"{cfg['water']} imgs={saved} boxes={box_count} multi={multi_imgs} "
                  f"neg={neg_saved} rej={rejected} elapsed={time.time()-t_start:.1f}s", flush=True)
    finally:
        meta_fh.close()
        driver.quit()

    (meta_dir / "sources.json").write_text(json.dumps({
        "seed": GATE_SEED, "fx": FX, "fy": FY, "cx": CX, "cy": CY,
        "sources": summary_sources, "stats": stats,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    yaml_txt = ("path: data/gate_dataset\n"
                "train: images/train\n"
                "val: images/val\n"
                "test: images/test\n"
                "names:\n"
                "  0: gate\n")
    (ds / "data.yaml").write_text(yaml_txt, encoding="utf-8")
    (ROOT / "optional_gate" / "data.yaml").write_text(yaml_txt, encoding="utf-8")
    print("DONE", json.dumps(stats, ensure_ascii=False), f"time={time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
