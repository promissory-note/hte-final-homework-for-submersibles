#!/usr/bin/env python3
"""Collect digit-card frames from the AquaVision simulator with exact YOLO labels.

The page renders a Three.js scene and exposes camera/projector state.  For every
source session we deterministically set the water preset, digit order, card
tilts and ROV trajectory, then grab canvas snapshots and project the 3D card
corners into image coordinates.  This yields pixel-exact, repeatable boxes.

Sources are split train/val/test as whole sessions so frames from one scene
configuration never leak across splits.
"""
import argparse
import base64
import json
import math
import random
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service

URL = "https://green-leaf-55cb.ovo-wxy07.workers.dev/"
IMG_W, IMG_H = 1280, 720
BASE_SEED = 20261219
HELPER_JS = (Path(__file__).parent / "browser_helper.js").read_text()

# (split, number of sources, frames per source, variants per source)
SPLIT_PLAN = {
    "train": {
        "sources": 30,
        "frames": 150,
        "waters": ["training", "clear", "overcast", "green",
                   "training", "overcast", "clear", "green",
                   "training", "overcast", "training", "green",
                   "clear", "overcast", "training", "clear",
                   "green", "overcast", "training", "clear",
                   "overcast", "green", "training", "clear",
                   "training", "overcast", "green", "clear",
                   "training", "green"],
        "styles": ["A", "A", "B", "C", "A", "A", "B", "C",
                   "A", "B", "A", "C", "A", "A", "B", "C",
                   "A", "B", "A", "C", "A", "A", "B", "C",
                   "A", "B", "A", "C", "A", "A"],
    },
    "val": {
        "sources": 6,
        "frames": 120,
        "waters": ["clear", "training", "overcast", "green", "training", "overcast"],
        "styles": ["A", "B", "A", "C", "B", "C"],
    },
    "test": {
        "sources": 6,
        "frames": 130,
        "waters": ["clear", "training", "overcast", "green", "training", "overcast"],
        "styles": ["A", "B", "A", "C", "B", "C"],
    },
}

WATER_LABEL = {"clear": "清水", "training": "青绿", "overcast": "弱光", "green": "浑浊"}


def make_source_cfg(split, idx, style, water, used_orders, rng):
    order = list(range(10))
    while True:
        rng.shuffle(order)
        if tuple(order) not in used_orders:
            used_orders.add(tuple(order))
            break
    cfg = {
        "id": f"{split}_{idx:02d}",
        "split": split,
        "style": style,
        "water": water,
        "water_name": WATER_LABEL[water],
        "order": order,
        "tilt_seed": rng.randrange(1, 2**31 - 1),
        "z_start": rng.uniform(4.95, 5.6),
        "z_end": rng.uniform(-3.6, -3.1),
        "h_base": rng.uniform(-0.12, 0.12),
        "h_amp": rng.uniform(0.06, 0.16),
        "hf": rng.uniform(0.6, 1.8),
        "hp": rng.uniform(0, 2 * math.pi),
        "p_base": rng.uniform(-0.04, 0.04),
        "p_amp": rng.uniform(0.03, 0.09),
        "pf": rng.uniform(0.8, 2.2),
        "pp": rng.uniform(0, 2 * math.pi),
    }
    if style == "A":  # full sweep: near/large -> high/multi-digit
        cfg.update({
            "duration": rng.uniform(34, 46),
            "y_base": rng.uniform(1.35, 1.55),
            "y_a1": rng.uniform(0.65, 0.85),
            "y_a2": rng.uniform(0.15, 0.30),
            "f1": rng.uniform(0.8, 1.6),
            "f2": rng.uniform(2.2, 3.8),
            "lat_base": rng.uniform(-0.10, 0.10),
            "lat_a1": rng.uniform(0.15, 0.30),
            "lat_a2": rng.uniform(0.05, 0.12),
            "lf1": rng.uniform(0.6, 1.4),
            "lf2": rng.uniform(2.0, 3.4),
        })
    elif style == "B":  # high altitude: multi-digit, small
        cfg.update({
            "duration": rng.uniform(34, 46),
            "y_base": rng.uniform(1.95, 2.15),
            "y_a1": rng.uniform(0.22, 0.42),
            "y_a2": rng.uniform(0.06, 0.16),
            "f1": rng.uniform(1.0, 2.0),
            "f2": rng.uniform(2.4, 4.0),
            "lat_base": rng.uniform(-0.18, 0.18),
            "lat_a1": rng.uniform(0.18, 0.36),
            "lat_a2": rng.uniform(0.05, 0.12),
            "lf1": rng.uniform(0.6, 1.4),
            "lf2": rng.uniform(2.0, 3.4),
        })
    else:  # C: low altitude close-ups, large single digits
        cfg.update({
            "duration": rng.uniform(34, 46),
            "y_base": rng.uniform(0.76, 0.92),
            "y_a1": rng.uniform(0.07, 0.16),
            "y_a2": rng.uniform(0.03, 0.08),
            "f1": rng.uniform(0.8, 1.8),
            "f2": rng.uniform(2.4, 4.0),
            "lat_base": rng.uniform(-0.04, 0.04),
            "lat_a1": rng.uniform(0.07, 0.16),
            "lat_a2": rng.uniform(0.03, 0.08),
            "lf1": rng.uniform(0.6, 1.4),
            "lf2": rng.uniform(2.0, 3.4),
        })
    cfg.update({
        "p1": rng.uniform(0, 2 * math.pi),
        "p2": rng.uniform(0, 2 * math.pi),
        "lp1": rng.uniform(0, 2 * math.pi),
        "lp2": rng.uniform(0, 2 * math.pi),
    })
    return cfg


EXTRA_EDGE_WATERS = ["clear", "clear", "clear", "training", "training",
                     "overcast", "green", "clear"]


def build_extra_edge_sources(rng, used_orders, start_idx=31):
    """Targeted train-only sources for the edge/close-up/high-tilt failure mode:
    low-altitude close-ups with large lateral offsets and heading rotation so
    cards are often fully visible but close to the left/right image border."""
    out = []
    for k, water in enumerate(EXTRA_EDGE_WATERS):
        idx = start_idx + k
        cfg = make_source_cfg("train", idx, "C", water, used_orders, rng)
        sign = -1 if (k % 2 == 0) else 1
        cfg.update({
            "y_base": rng.uniform(0.78, 0.96), "y_a1": rng.uniform(0.04, 0.10),
            "y_a2": rng.uniform(0.02, 0.05), "f1": rng.uniform(0.8, 1.6),
            "f2": rng.uniform(2.2, 3.8),
            "lat_base": sign * rng.uniform(0.10, 0.26),
            "lat_a1": rng.uniform(0.22, 0.42), "lat_a2": rng.uniform(0.04, 0.10),
            "lf1": rng.uniform(0.7, 1.6), "lf2": rng.uniform(2.0, 3.5),
            "h_base": rng.uniform(-0.05, 0.05), "h_amp": rng.uniform(0.08, 0.18),
            "hf": rng.uniform(0.8, 2.0),
            "p_base": rng.uniform(-0.04, 0.04), "p_amp": rng.uniform(0.02, 0.06),
            "pf": rng.uniform(0.8, 2.0),
            "duration": rng.uniform(34, 44),
            "z_start": rng.uniform(4.95, 5.5), "z_end": rng.uniform(-3.55, -3.1),
            "target_frames": 150, "request_factor": 2.6,
        })
        out.append(cfg)
    return out


def build_sources():
    rng = random.Random(BASE_SEED)
    used_orders = set()
    sources = []
    for split, plan in SPLIT_PLAN.items():
        for i in range(plan["sources"]):
            cfg = make_source_cfg(
                split, i + 1, plan["styles"][i], plan["waters"][i], used_orders, rng
            )
            cfg["target_frames"] = plan["frames"]
            sources.append(cfg)
    sources.extend(build_extra_edge_sources(rng, used_orders))
    return sources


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
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def filter_frame(boxes):
    """Return (valid boxes, reject reason). Guarantees no partial/unlabeled cards."""
    valid = []
    for b in boxes:
        if not b.get("allFront", False):
            continue
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        ix1, iy1 = max(0.0, x1), max(0.0, y1)
        ix2, iy2 = min(float(IMG_W), x2), min(float(IMG_H), y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area = max(1e-6, (x2 - x1) * (y2 - y1))
        inside = x1 >= 0 and y1 >= 0 and x2 <= IMG_W and y2 <= IMG_H
        if not inside:
            if inter / area > 0.08:
                return [], "partial_card"
            continue
        w, h = x2 - x1, y2 - y1
        if w < 14 or h < 10:
            return [], "tiny_card"
        valid.append(b)
    if not valid:
        return [], "no_card"
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            a, b = valid[i], valid[j]
            if iou((a["x1"], a["y1"], a["x2"], a["y2"]),
                   (b["x1"], b["y1"], b["x2"], b["y2"])) > 0.15:
                return [], "overlap"
    return valid, None


def setup_driver(download_dir=None):
    opts = Options()
    opts.add_argument("-headless")
    opts.set_preference("webgl.force-enabled", True)
    opts.set_preference("webgl.disabled", False)
    opts.set_preference("media.autoplay.default", 0)
    if download_dir:
        opts.set_preference("browser.download.folderList", 2)
        opts.set_preference("browser.download.dir", str(download_dir))
        opts.set_preference("browser.download.useDownloadDir", True)
        opts.set_preference("browser.helperApps.neverAsk.saveToDisk", "video/webm")
    svc = Service(executable_path="/snap/bin/geckodriver",
                  log_output="/tmp/geckodriver_capture.log")
    d = webdriver.Firefox(options=opts, service=svc)
    d.set_script_timeout(300)
    return d


def load_page(d):
    d.get(URL)
    for _ in range(80):
        time.sleep(0.5)
        ready = d.execute_script(
            "return !!(document.getElementById('rec') && !document.getElementById('rec').disabled)"
        )
        if ready:
            break
    else:
        raise RuntimeError("page did not become ready")
    d.execute_script(
        "const s=document.createElement('script'); s.textContent=arguments[0];"
        "document.documentElement.appendChild(s); s.remove();", HELPER_JS)
    return d.execute_script("return !!window.__h")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--sources", type=int, default=0, help="debug: only first N sources")
    ap.add_argument("--append-extra", action="store_true", help="capture only train_31+ edge sources and append to existing dataset")
    args = ap.parse_args()
    root = Path(args.root)
    ds = root / "data" / "dataset"
    for split in ("train", "val", "test"):
        (ds / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
    meta_dir = root / "data" / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    all_sources = build_sources()
    if args.sources:
        all_sources = all_sources[:args.sources]
    if args.append_extra:
        all_sources = [c for c in all_sources
                       if c["id"].startswith("train_") and int(c["id"].split("_")[1]) >= 31]

    driver = setup_driver()
    rng_sampling = random.Random(BASE_SEED + 7)
    if args.append_extra:
        prev = json.loads((meta_dir / "sources.json").read_text())
        summary_sources = prev["sources"]
        stats = prev["stats"]
        stats.setdefault("reject_reasons", {})
        class_counts = prev["class_counts"]
        meta_mode = "a"
    else:
        summary_sources = []
        stats = {"saved": 0, "rejected": 0, "reject_reasons": {}}
        class_counts = {s: {str(k): {"images": 0, "boxes": 0} for k in range(10)}
                        for s in ("train", "val", "test")}
        meta_mode = "w"
    meta_fh = (meta_dir / "frames.jsonl").open(meta_mode, encoding="utf-8")
    t_start = time.time()
    try:
        if not load_page(driver):
            raise RuntimeError("helper injection failed")
        for si, cfg in enumerate(all_sources):
            split = cfg["split"]
            target = cfg["target_frames"]
            n_request = int(math.ceil(target * cfg.get("request_factor", 1.45)))
            times = sample_times(cfg, n_request, rng_sampling)
            driver.execute_script("window.__h.setupSource(arguments[0])", cfg)
            time.sleep(0.15)
            saved = 0
            rejected = 0
            reject_reasons = {}
            box_count = 0
            source_class = {str(k): {"images": 0, "boxes": 0} for k in range(10)}
            batch_size = 6
            pos = 0
            save_idx = 0
            while pos < len(times) and saved < target:
                batch = times[pos:pos + batch_size]
                pos += batch_size
                res = driver.execute_async_script(
                    "const cb=arguments[arguments.length-1];"
                    "window.__h.captureBatch(arguments[0], arguments[1])"
                    ".then(r=>cb(r)).catch(e=>cb({error:String(e)}));",
                    cfg, batch,
                )
                if isinstance(res, dict) and res.get("error"):
                    raise RuntimeError(f"capture error in {cfg['id']}: {res['error']}")
                for item in res:
                    if saved >= target:
                        break
                    valid, reason = filter_frame(item["boxes"])
                    if reason is not None:
                        rejected += 1
                        reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
                        continue
                    stem = f"{cfg['id']}_{save_idx:04d}"
                    img_path = ds / "images" / split / f"{stem}.jpg"
                    lbl_path = ds / "labels" / split / f"{stem}.txt"
                    img_path.write_bytes(base64.b64decode(item["b64"]))
                    lines = []
                    present = set()
                    for b in valid:
                        x1 = max(0.0, min(IMG_W, b["x1"]))
                        y1 = max(0.0, min(IMG_H, b["y1"]))
                        x2 = max(0.0, min(IMG_W, b["x2"]))
                        y2 = max(0.0, min(IMG_H, b["y2"]))
                        cx = (x1 + x2) / 2 / IMG_W
                        cy = (y1 + y2) / 2 / IMG_H
                        bw = (x2 - x1) / IMG_W
                        bh = (y2 - y1) / IMG_H
                        digit = int(b["digit"])
                        lines.append(f"{digit} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                        present.add(str(digit))
                        source_class[str(digit)]["boxes"] += 1
                    lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    for dgt in present:
                        source_class[dgt]["images"] += 1
                    meta_fh.write(json.dumps({
                        "image": f"images/{split}/{stem}.jpg",
                        "split": split, "source": cfg["id"], "t": round(item["t"], 3),
                        "pose": item["pose"],
                        "boxes": [{"digit": int(b["digit"]),
                                   "xyxy": [round(b["x1"], 2), round(b["y1"], 2),
                                            round(b["x2"], 2), round(b["y2"], 2)]}
                                  for b in valid],
                    }, ensure_ascii=False) + "\n")
                    saved += 1
                    save_idx += 1
                    box_count += len(valid)
            for dgt in range(10):
                k = str(dgt)
                class_counts[split][k]["images"] += source_class[k]["images"]
                class_counts[split][k]["boxes"] += source_class[k]["boxes"]
            stats["saved"] += saved
            stats["rejected"] += rejected
            for k, v in reject_reasons.items():
                stats["reject_reasons"][k] = stats["reject_reasons"].get(k, 0) + v
            src_summary = {
                "id": cfg["id"], "split": split, "style": cfg["style"],
                "water": cfg["water"], "water_name": cfg["water_name"],
                "order": cfg["order"], "duration": cfg["duration"],
                "frames_saved": saved, "frames_rejected": rejected,
                "boxes": box_count, "per_class": source_class,
                "cfg": cfg,
            }
            summary_sources.append(src_summary)
            print(f"[{si+1}/{len(all_sources)}] {cfg['id']} {cfg['style']} {cfg['water']} "
                  f"order={''.join(map(str,cfg['order']))} saved={saved} rej={rejected} "
                  f"boxes={box_count} elapsed={time.time()-t_start:.1f}s", flush=True)
    finally:
        meta_fh.close()
        driver.quit()

    (meta_dir / "sources.json").write_text(json.dumps({
        "base_seed": BASE_SEED, "url": URL, "sources": summary_sources,
        "stats": stats,
        "class_counts": class_counts,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    yaml_txt = (
        "path: data/dataset\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n" + "".join(f"  {i}: '{i}'\n" for i in range(10))
    )
    (ds / "data.yaml").write_text(yaml_txt, encoding="utf-8")
    (root / "data.yaml").write_text(yaml_txt, encoding="utf-8")
    print("DONE", json.dumps({k: v for k, v in stats.items() if k != 'reject_reasons'},
                             ensure_ascii=False), f"time={time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
