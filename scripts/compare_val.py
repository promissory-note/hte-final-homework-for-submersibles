#!/usr/bin/env python3
"""Build the validation comparison table (single-variable: model scale n vs s)."""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [str(i) for i in range(10)]


def load_run(tag, run_dir):
    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    val_files = sorted(run_dir.glob("val_result*.json"))
    if not val_files:
        raise FileNotFoundError(f"no val_result json in {run_dir}")
    val = json.loads(val_files[-1].read_text())
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    args_yaml = (run_dir / "args.yaml").read_text() if (run_dir / "args.yaml").exists() else ""
    def arg(name, default="?"):
        for line in args_yaml.splitlines():
            if line.startswith(name + ":"):
                return line.split(":", 1)[1].strip()
        return default
    return {
        "tag": tag, "run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "epochs_configured": int(arg("epochs", 0) or 0),
        "epochs_run": int(len(df)), "best_epoch": int(best["epoch"]),
        "train_time_min": round(float(df["time"].iloc[-1]) / 60, 1),
        "imgsz": int(arg("imgsz", 0) or 0), "batch": int(arg("batch", 0) or 0),
        "results_dict": val["results_dict"], "per_class": val["per_class"],
        "speed_ms_per_image": val.get("speed_ms_per_image", {}),
        "model": val.get("model"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="tag=run_dir")
    ap.add_argument("--benchmark", default="results/benchmark.json")
    ap.add_argument("--out", default="results/comparison_val.md")
    args = ap.parse_args()
    bench = {}
    bp = ROOT / args.benchmark
    if bp.exists():
        for row in json.loads(bp.read_text()):
            bench[row["name"]] = row
    runs = []
    for spec in args.runs:
        tag, d = spec.split("=", 1)
        runs.append(load_run(tag, d))

    def g(d, *keys):
        for k in keys:
            if k in d:
                return d[k]
        return None

    lines = ["# 验证集单变量对比实验（模型规模：yolo26n vs yolo26s）", "",
             "控制变量：同一数据集与划分、相同输入尺寸 640、相同 epochs/batch、相同随机种子与增强设置，仅改变模型规模。", "",
             "| 指标 | " + " | ".join(r["tag"] for r in runs) + " |",
             "|---|" + "---:|" * len(runs)]
    def add(label, fn):
        lines.append(f"| {label} | " + " | ".join(str(fn(r)) for r in runs) + " |")
    add("参数量 (M)", lambda r: f"{bench[r['tag']]['params']/1e6:.2f}" if r['tag'] in bench else "?")
    add("权重大小 (MB)", lambda r: f"{bench[r['tag']]['size_mb']:.1f}" if r['tag'] in bench else "?")
    add("输入尺寸 imgsz", lambda r: r["imgsz"])
    add("batch", lambda r: r["batch"])
    add("配置 epochs / 实际运行 / best epoch", lambda r: f"{r['epochs_configured']} / {r['epochs_run']} / {r['best_epoch']}")
    add("训练耗时 (min)", lambda r: r["train_time_min"])
    add("Val Precision", lambda r: f"{g(r['results_dict'], 'metrics/precision(B)') or 0:.4f}")
    add("Val Recall", lambda r: f"{g(r['results_dict'], 'metrics/recall(B)') or 0:.4f}")
    add("Val mAP50", lambda r: f"{g(r['results_dict'], 'metrics/mAP50(B)') or 0:.4f}")
    add("Val mAP50-95", lambda r: f"{g(r['results_dict'], 'metrics/mAP50-95(B)') or 0:.4f}")
    add("Val 推理耗时 (ms/图, Ultralytics val)", lambda r: f"{r['speed_ms_per_image'].get('inference', 0):.2f}")
    if bench:
        add("单张端到端耗时 (ms/图)", lambda r: f"{bench[r['tag']]['latency_b1_ms_per_img']:.2f}" if r['tag'] in bench else "?")
        add("批量端到端耗时 (ms/图, batch16)", lambda r: f"{bench[r['tag']]['latency_b16_ms_per_img']:.2f}" if r['tag'] in bench else "?")
        add("纯前向耗时 (ms/图, batch1)", lambda r: f"{bench[r['tag']]['raw_forward_ms']:.2f}" if r['tag'] in bench else "?")
    lines += ["", "## 逐类 mAP50-95 对比", "",
              "| 数字 | " + " | ".join(r["tag"] for r in runs) + " |",
              "|---:|" + "---:|" * len(runs)]
    for c in CLASSES:
        vals = []
        for r in runs:
            pc = r["per_class"].get(c, {})
            v = pc.get("ap50_95", pc.get("ap", None))
            vals.append(f"{v:.4f}" if isinstance(v, (int, float)) else "?")
        lines.append(f"| {c} | " + " | ".join(vals) + " |")
    lines += ["", "注：Ultralytics 验证使用 conf=0.001、NMS IoU=0.7 计算 mAP；操作阈值下的逐类 P/R 与混淆矩阵另见最终测试评估。",
              "注：表中 yolo26s_640 为贴边难例微调前的权重（与 yolo26n 使用同一 30 来源训练集、相同输入尺寸/batch/轮次/随机种子/增强，用于严格单变量对比）；最终微调后部署权重（追加 8 个难例训练来源 + 两阶段微调）的 val 指标见 README 4.2 节。"]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
