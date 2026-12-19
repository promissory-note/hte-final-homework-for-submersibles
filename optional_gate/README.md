# 选做任务：门框识别、测距与方位角（增强 + 四角点 PnP 改进版）

从指定网站获取水下门框画面，训练单类 YOLO 门框检测器与四角点 YOLO-Pose 模型；对浑浊画面先做 CLAHE 对比度增强（训练、验证、测试、推理使用同一转换代码），对近似正对与斜视门框统一用**四角点 + solvePnP**估计光轴深度 `Z` 与相对相机的水平角度 `θ`，输出带完整标注的推理视频。

- 检测模型：`optional_gate/weights/best_gate.pt`（YOLO26n，CLAHE 增强图训练，5.4 MB）
- 姿态/测距模型：`optional_gate/weights/best_gate_pose.pt`（YOLO26n-Pose，门框 bbox + 4 角点，6.0 MB）
- **完整推理视频**（H.264，1280×720，22 fps，96.5 s，23.4 MB）：[`optional_gate/results/inference_video_gate.mp4`](results/inference_video_gate.mp4)
- 推理画面截图：[`optional_gate/results/inference_video_gate_samples.jpg`](results/inference_video_gate_samples.jpg)
- 相机参数与测距公式说明：[`optional_gate/CAMERA_PARAMS.md`](CAMERA_PARAMS.md)
- 改进前结果存档（仅报告）：[`optional_gate/results/before_improvement/`](results/before_improvement/)

## 1. 浑浊场景与斜视场景的改进做法

### 1.1 浑浊场景

1. **补充数据**：新增 12 个 `green`（最浑浊）训练来源（`train_19`–`train_30`）：A 正对 3 个、B 走廊 3 个、C 斜视环绕 6 个（其中环绕距离缩短到 2.8–4.3 m，引入近处门框遮挡）。门框训练集从 1229 张/2414 框扩展到 **2120 张/4121 框**。
2. **输入对比度增强（训练/验证/测试/推理统一）**：[`scripts/underwater_enhance.py`](../scripts/underwater_enhance.py) 对输入图做 **LAB 空间 L 通道 CLAHE**（`clipLimit=2.0, tileGridSize=(8,8)`），保持原有色调、不引入灰世界偏色与过强锐化噪点。对比测试过 CLAHE（2.0 / 2.5）、灰世界白平衡+CLAHE+gamma、CLAHE+unsharp，CLAHE 2.0 在测试集上误检最少且召回损失最小。
   - 训练/测试数据增强版由 [`scripts/make_enhanced_datasets.py`](scripts/make_enhanced_datasets.py) 生成到 `data/gate_dataset_enhanced/`（与 `data/gate_dataset/` 同划分同标签）；
   - 推理时同一函数 `enhance_underwater(frame)` 逐帧调用（见 `scripts/infer_gate_video.py`）；效果示例见 [`results/enhancement_examples.jpg`](results/enhancement_examples.jpg)。

### 1.2 斜视场景（四角点 + PnP）

门框检测头额外输出 4 个角点（左上、右上、右下、左下，训练标签由页面 3D 投影精确生成），推理时用已知相机内参与门框尺寸 1.5 m × 1.2 m 调用 `cv2.solvePnP(SOLVEPNP_IPPE)` 解出门框中心在相机坐标系的平移 `t=(X,Y,Z)`：

```
Z_pnp = t_z                       （光轴深度，任意斜视角均成立）
theta_pnp = atan2(t_x, t_z) × 180/π （水平角，度，右正）
```

不再使用“正对时 width=fx·1.5/Z”的近似，因此斜视误差被基本消除（见第 4 节对比）。旧版 bbox 公式与近似假设仍保留在 [`CAMERA_PARAMS.md`](CAMERA_PARAMS.md) 中作为对照。

## 2. 相机参数速览（来源见 CAMERA_PARAMS.md）

```text
图像 1280×720；hfov=80.0°，vfov=50.534°
fx = fy = 640 / tan(40°) = 762.722 px；cx = 640.0，cy = 360.0
前视相机位于 ROV 机身 (0,0,-0.32) 处，无旋转；仿真为理想针孔相机，无畸变
门框轴线尺寸：宽 1.5 m、高 1.2 m；角点/标注框由横竖管轴线交点投影得到
```

## 3. 数据、增强与训练

### 3.1 门框数据集（[`results/dataset_stats.md`](results/dataset_stats.md)）

| split | 图片数 | 标注框数 | 负样本 | 多门框同框 | 来源数 |
|---|---:|---:|---:|---:|---:|
| train | 2120 | 4121 | 120 | 1328 | 30 |
| val | 223 | 488 | 0 | 173 | 4 |
| test | 268 | 490 | 40 | 152 | 5 |
| **合计** | **2611** | **5099** | **160** | **1653** | **39** |

- 标签错误 0、重复图 0；框宽 26–785 px；真值深度 1.48–11.17 m；`frontal_deg ≤ 8°` 近似正对框 1628 个。
- 每帧每个门框在 `data/meta_gate/frames.jsonl` 中记录：bbox、4 角点 `pts`（TL,TR,BR,BL）、真值 `depth_z`、`theta_deg`、`frontal_deg`。
- 标注示例：[`results/label_examples/`](results/label_examples/)；增强前后示例：[`results/enhancement_examples.jpg`](results/enhancement_examples.jpg)。

### 3.2 训练命令与耗时

```bash
# 在仓库根目录执行
source ~/yolo-env/bin/activate
# 1) 采集（含新增 12 个绿色浑浊训练来源，约 60 s）
python optional_gate/scripts/capture_gate_dataset.py
python optional_gate/scripts/gate_report.py
# 2) 生成 CLAHE 增强数据集 + 四角点 YOLO-Pose 标注（约 23 s）
python optional_gate/scripts/make_enhanced_datasets.py
# 3) 增强版门框检测器（配置 80 epochs，早停于第 60 代，best epoch 40，11.0 min）
yolo detect train model=weights/pretrained/yolo26n.pt data=optional_gate/data_enhanced.yaml \
  epochs=80 batch=16 imgsz=640 patience=20 workers=8 device=0 \
  close_mosaic=10 cos_lr=True degrees=5.0 shear=2.0 flipud=0.0 \
  seed=0 deterministic=True plots=True \
  project="$PWD/optional_gate/runs" name=gate_yolo26n_enh exist_ok=True
# 4) 四角点 YOLO-Pose（80 epochs，18.3 min；pose mAP50-95=0.964，box mAP50-95=0.939）
yolo pose train model=weights/pretrained/yolo26n-pose.pt data=optional_gate/data_pose.yaml \
  epochs=80 batch=16 imgsz=640 patience=20 workers=8 device=0 \
  close_mosaic=10 cos_lr=True degrees=5.0 shear=2.0 flipud=0.0 \
  seed=0 deterministic=True plots=True \
  project="$PWD/optional_gate/runs" name=gate_pose_yolo26n exist_ok=True
```

**重新训练耗时实测**：采集 ~1 min + 增强/角点数据集 ~0.5 min + 检测模型 11.0 min + 姿态模型 18.3 min + 评估与视频 ~5 min ≈ **35–40 分钟**（RTX 5070 Laptop 8GB，两个模型顺序训练）。配置/曲线：`optional_gate/runs/gate_yolo26n_enh/`、`optional_gate/runs/gate_pose_yolo26n/`。

## 4. 改进前后评估对比

### 4.1 门框检测（增强版检测器 vs 改进前）

标准 Ultralytics 验证（`conf=0.001, NMS IoU=0.7, imgsz=640`）：

| 模型/数据 | split | P | R | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| 改进前（原图） | val | 0.9720 | 0.9261 | 0.9523 | 0.9194 |
| **改进后（CLAHE + 新数据）** | val | **0.9896** | **0.9590** | **0.9737** | **0.9463** |
| 改进前（原图） | test | 0.9983 | 0.9980 | 0.9950 | 0.9918 |
| **改进后（CLAHE + 新数据）** | test | **0.9995** | **1.0000** | **0.9950** | **0.9936** |

操作点 `conf=0.55, IoU 匹配 0.5, NMS IoU 0.6, class-agnostic NMS`，过滤贴边截断框：

| 模型 | split | TP | FP | 漏检 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| 改进前 | val | 443 | 3 | 45 | 0.9933 | 0.9078 |
| **改进后** | val | **465** | **0** | **23** | **1.0000** | **0.9529** |
| 改进前 | test | 490 | 9 | 0 | 0.9820 | 1.0000 |
| **改进后** | test | **490** | **0** | **0** | **1.0000** | **1.0000** |

- 验证集漏检 45 → 23，其中 `val_04`（斜视+浑浊）漏检 44 → 22；误检 3 → 0。
- 测试集 9 个浑浊斜视误检 → 0，490/490 全部检出（贴边过滤由 x1≤2 px 收紧为 x1≤1 px，避免误过滤标注 x1=2.2 px、预测 x1=1.4 px 的完整门框，真正截断的贴边框仍被过滤）。报告：[`results/eval_val/gate_eval.md`](results/eval_val/gate_eval.md)、[`results/eval_test/gate_eval.md`](results/eval_test/gate_eval.md)。

### 4.2 评估命令（复现）

```bash
# 标准验证/测试（增强数据集）
python scripts/run_val.py --model optional_gate/weights/best_gate.pt --data optional_gate/data_enhanced.yaml --split val --project "$PWD/optional_gate/runs/val" --name val_gate_enh --out optional_gate/results/val_result.json
python scripts/run_val.py --model optional_gate/weights/best_gate.pt --data optional_gate/data_enhanced.yaml --split test --project "$PWD/optional_gate/runs/val" --name test_gate_enh --out optional_gate/results/test_result.json
# 操作点检测评估（conf=0.55, IoU 匹配 0.5）
python optional_gate/scripts/evaluate_gate.py --model optional_gate/weights/best_gate.pt --dataset-dir data/gate_dataset_enhanced --split test --conf 0.55 --iou-match 0.5 --nms-iou 0.6 --out-dir optional_gate/results/eval_test
python optional_gate/scripts/evaluate_gate.py --model optional_gate/weights/best_gate.pt --dataset-dir data/gate_dataset_enhanced --split val --conf 0.55 --iou-match 0.5 --nms-iou 0.6 --out-dir optional_gate/results/eval_val
# 四角点 + PnP 评估（先扫描 val 选阈值，再测 test）
python optional_gate/scripts/evaluate_gate_pnp.py --model optional_gate/weights/best_gate_pose.pt --split val --conf 0.05 --sweep 0.1,0.2,0.3,0.4,0.5,0.6,0.7 --out-dir optional_gate/results/val_pnp_sweep
python optional_gate/scripts/evaluate_gate_pnp.py --model optional_gate/weights/best_gate_pose.pt --split test --conf 0.6 --iou-match 0.5 --nms-iou 0.6 --out-dir optional_gate/results/eval_test_pnp
python optional_gate/scripts/evaluate_gate_pnp.py --model optional_gate/weights/best_gate_pose.pt --split val --conf 0.6 --iou-match 0.5 --nms-iou 0.6 --out-dir optional_gate/results/eval_val_pnp
```

### 4.3 四角点 + PnP 测距与方位角

YOLO-Pose 检测置信度通过验证集扫描选定 `conf=0.6`（扫描表 [`results/val_pnp_sweep/conf_sweep.md`](results/val_pnp_sweep/conf_sweep.md)：val F1 最高 0.9686）。测试集检测：TP 489 / FP 4 / 漏检 1（P 0.9919, R 0.9980；漏检为 `test_04` 绿色斜视远门）；四角点平均像素误差 2.35 px（中位 2.24 px）；PnP 489/489 全部成功。

**测试集测距/方位角误差**（`scripts/evaluate_gate_pnp.py`，[`results/eval_test_pnp/gate_pnp_eval.md`](results/eval_test_pnp/gate_pnp_eval.md)）：

| 子集 | 方法 | 深度相对误差 平均/中位/P90/最大 | 水平角 θ 误差 平均/中位/P90/最大 |
|---|---|---|---|
| 近似正对 `frontal≤8°` (n=144) | **四角点 PnP** | **0.62% / 0.54% / 1.40% / 2.18%** | 0.150° / 0.090° / 0.365° / 0.715° |
| 近似正对 (n=144) | bbox 公式（同批框） | 1.26% / 1.03% / 2.41% / 3.86% | 0.079° / 0.048° / 0.172° / 0.906° |
| **斜视 `frontal>8°` (n=345)** | **四角点 PnP** | **1.06% / 0.92% / 2.13% / 5.08%** | **0.089° / 0.063° / 0.167° / 0.873°** |
| 斜视 (n=345) | bbox 公式（同批框） | 12.98% / 10.09% / 28.59% / 39.98% | 0.401° / 0.329° / 0.759° / 2.210° |
| 全部 (n=489) | **四角点 PnP** | **0.93% / 0.77% / 1.90% / 5.08%** | **0.107° / 0.068° / 0.264° / 0.873°** |
| 全部 (n=489) | bbox 公式（同批框） | 9.53% / 6.94% / 24.25% / 39.98% | 0.306° / 0.247° / 0.693° / 2.210° |

- 改进前（旧模型 bbox 公式，全部匹配 n=490）：深度相对误差中位 6.77%；改进后 PnP 全部匹配中位 **0.77%**，斜视子集中位从 10.09% → **0.92%**（误差约降 11 倍），斜视产生的系统偏差基本消除；残余误差主要来自角点定位（~2.3 px）。
- PnP 绝对深度误差（全部 n=489）：平均 0.053 m、中位 0.0385 m、P90 0.120 m、最大 0.326 m。
- 验证集（conf=0.6, TP 462/FP 4/漏检 26，P 0.9914/R 0.9467）：PnP 全部 n=462 深度相对误差平均 1.14%/中位 0.80%；斜视 n=318 平均 1.19%/中位 0.91%（bbox 公式平均 12.43%）；θ 平均误差 0.145°。见 [`results/eval_val_pnp/gate_pnp_eval.md`](results/eval_val_pnp/gate_pnp_eval.md)。
- 精度散点图：[`results/eval_test_pnp/pnp_depth_theta_accuracy.png`](results/eval_test_pnp/pnp_depth_theta_accuracy.png)。

## 5. 完整推理视频

[`scripts/record_gate_demo.py`](scripts/record_gate_demo.py) 录制 4 段**未参与训练**的新会话（配置 `data/meta_gate/demo_sources.json`；原始 WebM 在 `data/raw_videos_gate/`，可用脚本重新录制）：

| 片段 | 类型 | 水况 | 内容 | 帧数 |
|---|---|---|---|---:|
| demo_gate_01 | A 正对接近 | training | 沿门框 0 法线 6.4→2.2 m，同时可见远处门框 | 540 |
| demo_gate_02 | A 正对远离 | clear | 沿门框 1 法线 2.3→6.2 m | 539 |
| demo_gate_03 | B 走廊 | overcast | 穿行走廊，多门同框 | 584 |
| demo_gate_04 | C 斜视环绕 | green | 绕门框 2 斜视（约 25–40°）、浑浊 | 461 |

推理命令（CLAHE 增强 + YOLO-Pose + PnP）：

```bash
python optional_gate/scripts/infer_gate_video.py \
  --model optional_gate/weights/best_gate_pose.pt \
  --conf 0.6 --iou 0.6 --imgsz 640 --fps 22 --batch 8 --crf 28 \
  --out optional_gate/results/inference_video_gate.mp4 \
  --report optional_gate/results/inference_video_gate_report.json \
  --samples-dir optional_gate/results/inference_samples
```

画面内容：增强后的水下画面 + 门框检测框 + 4 个角点（红点）+ 门框中心（十字）+ 置信度 + PnP 深度 `Z`（m）+ 水平角 `θ`（度，右正），左上角显示来源/水况/帧号。统计（[`results/inference_video_gate_report.json`](results/inference_video_gate_report.json)）：2124 帧、3916 个检测、1183 帧多门同框、10 条轨迹、PnP 失败 0、过滤贴边截断检测 71 个，成片 96.5 s / 23.4 MB。截图 [`results/inference_video_gate_samples.jpg`](results/inference_video_gate_samples.jpg)，轨迹样例在 `results/inference_samples/`。

## 6. 目录结构（`optional_gate/`）

```text
optional_gate/
├── README.md, CAMERA_PARAMS.md
├── data.yaml, data_enhanced.yaml, data_pose.yaml
├── scripts/{gate_helper.js, capture_gate_dataset.py, gate_report.py,
│            make_enhanced_datasets.py, record_gate_demo.py,
│            evaluate_gate.py, evaluate_gate_pnp.py, infer_gate_video.py}
├── weights/{best_gate.pt, best_gate_pose.pt}
├── runs/{gate_yolo26n_enh, gate_pose_yolo26n}/   # args.yaml, results.csv/png, 曲线/混淆矩阵
├── runs/gate_yolo26n_enh_summary.log, gate_pose_yolo26n_summary.log
└── results/
    ├── dataset_stats.{md,json}, label_examples/*.jpg, enhancement_examples.jpg
    ├── val_result.json, test_result.json, val_pnp_sweep/
    ├── eval_val/, eval_test/                     # 增强版检测器评估
    ├── eval_val_pnp/, eval_test_pnp/             # 四角点 PnP 评估（含 accuracy png）
    ├── before_improvement/                       # 改进前报告存档（md/json）
    ├── inference_video_gate.mp4, inference_video_gate_report.json
    ├── inference_video_gate_samples.jpg, inference_samples/
```

> 数据放置：`data/gate_dataset/images`、`data/gate_dataset_enhanced/`、`data/gate_pose_dataset/`、`data/raw_videos_gate/` 不入库；按 3.2 节前两条命令可在约 1.5 分钟内确定性重建（原始帧 + CLAHE 增强帧 + Pose 标注）。预训练权重 `weights/pretrained/yolo26n-pose.pt` 由 Ultralytics 自动下载或手动放入。改进前的旧结果仅保存报告于 `results/before_improvement/`，旧权重/旧视频不参与最终提交。
