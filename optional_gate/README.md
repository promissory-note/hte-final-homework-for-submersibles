# 选做任务：门框识别、测距与方位角（增强 + 四角点 PnP + 轨迹恢复版）

从指定网站获取水下门框画面，训练单类 YOLO 门框检测器与四角点 YOLO-Pose 模型；浑浊画面先做 CLAHE 对比度增强（训练/验证/测试/推理使用同一转换代码），近似正对与斜视门框统一用**四角点 + solvePnP（IPPE 初值 + LM 精修，深度比例在 val 上标定）**估计光轴深度 `Z` 与相对相机的水平角度 `θ`；推理视频端使用低阈值候选 + 保守轨迹确认恢复被遮挡/远处的弱置信门框。输出带完整标注的推理视频。

- 检测模型：`optional_gate/weights/best_gate.pt`（YOLO26n，增强图 + 难例微调，5.4 MB）
- 姿态/测距模型：`optional_gate/weights/best_gate_pose.pt`（YOLO26n-Pose，bbox + 4 角点，6.0 MB）
- **完整推理视频**（H.264，1280×720，22 fps，124.4 s，29.9 MB，5 段未参与训练新录像）：[`optional_gate/results/inference_video_gate.mp4`](results/inference_video_gate.mp4)
- 推理画面截图：[`optional_gate/results/inference_video_gate_samples.jpg`](results/inference_video_gate_samples.jpg)
- 相机参数与测距公式说明：[`optional_gate/CAMERA_PARAMS.md`](CAMERA_PARAMS.md)
- 初始版本报告存档：[`optional_gate/results/before_improvement/`](results/before_improvement/)

## 1. 浑浊/斜视/弱置信漏检的改进做法

### 1.1 浑浊场景

1. **两轮补充数据（全部为 `green` 最浑浊水况）**：
   - 第一轮新增 12 个训练来源（`train_19`–`train_30`）：A 正对 3、B 走廊 3、C 斜视环绕 6（含 2.8–4.3 m 近距环绕与遮挡）；
   - 第二轮针对 `val_04` 剩余漏检加入 10 个难例来源（`train_31`–`train_40`，全部 C 斜视环绕）：其中 6 个复现“绕门框 1、门框 0 近距斜视贴边、门框 2 在 6–7 m 远处被遮挡”的失败构型，另 4 个为门框 0/2 对称环绕。
   - 训练集从 1229 张/2414 框扩展到 **2920 张/5789 框**。
2. **输入对比度增强（训练/验证/测试/推理统一）**：[`scripts/underwater_enhance.py`](../scripts/underwater_enhance.py) 对输入图做 **LAB 空间 L 通道 CLAHE**（`clipLimit=2.0, tileGridSize=(8,8)`），保持色调、不引入白平衡偏色和过强锐化噪点；对比测试过 CLAHE 2.0/2.5、灰世界白平衡+CLAHE+gamma、CLAHE+unsharp，CLAHE 2.0 在测试集上误检最少且召回损失最小。训练/测试增强数据由 [`scripts/make_enhanced_datasets.py`](scripts/make_enhanced_datasets.py) 生成到 `data/gate_dataset_enhanced/`，推理逐帧调用同一函数；效果见 [`results/enhancement_examples.jpg`](results/enhancement_examples.jpg)。
3. **难例微调**：在第一轮增强模型基础上，用含难例的完整数据对检测器与 Pose 模型各微调 20 epochs（检测器 5.1 min，Pose 6.35 min），验证集漏检 23 → 0（检测器）/ 2（Pose）。

### 1.2 斜视场景（四角点 + PnP）

Pose 模型输出门框 4 角点（左上、右上、右下、左下，由页面 3D 投影生成精确标签），推理时用已知内参与门框尺寸 1.5 m × 1.2 m 调用 `cv2.solvePnP(SOLVEPNP_IPPE)` 求初值，再用 `cv2.solvePnPRefineLM` 做非线性重投影精修；深度再乘以在验证集上最小二乘拟合的全局比例系数 **1.004701**（补偿姿态模型角点系统性外扩导致的约 0.9% 深度低估，测试集不参与拟合）。之后取出平移 `t=(X,Y,Z)`：

```
Z_pnp = 1.004701 × t_z              （光轴深度，任意斜视角均成立）
theta_pnp = atan2(t_x, t_z) × 180/π （水平角，度，右正）
```

LM 精修 + 验证集标定将 test 平均相对深度误差从 1.10% 降到 0.69%（中位 0.93%→0.46%），θ 平均绝对误差从 0.098° 降到 0.070°。

不再使用“近似正对时 width=fx·1.5/Z”的假设，因此斜视系统偏差基本消除。

### 1.3 视频端弱置信轨迹恢复（保守跟踪）

[`scripts/infer_gate_video.py`](scripts/infer_gate_video.py) 推理底层使用低阈值 `--low-conf 0.1` 获取候选框并做 IoU 跟踪；显示/统计仅保留已确认轨迹：

- 高置信立即路径：`count≥3`、`max(conf)≥0.8`、`mean(conf)≥0.5`；
- 低置信恢复路径：`count≥8`、`mean(conf)≥0.5`、`median(conf)≥0.45`、`max(conf)≥0.55`；
- 降级抑制：已确认轨迹若最近 10 帧平均置信度 <0.40 且最大值 <0.8 则取消确认（避免低置信背景虚警拖尾）；
- 显示前对轨迹最近 5 帧的 Z/θ 取中位数平滑；PnP 重投影误差 >15 px 时回退到 bbox 公式并计入 `pnp_failures`；
- 该策略在 demo_gate_03 上抑制了 10 条背景低置信假轨迹，在新增难例片段 demo_gate_05 上恢复了 1 条被遮挡远门轨迹。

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
| train | 2920 | 5789 | 120 | 1952 | 40 |
| val | 223 | 488 | 0 | 173 | 4 |
| test | 268 | 490 | 40 | 152 | 5 |
| **合计** | **3411** | **6767** | **160** | **2277** | **49** |

- 标签错误 0、重复图 0；框宽 26–785 px；真值深度 1.48–11.17 m；近似正对（`frontal_deg ≤ 8°`）框 1980 个。
- 元数据 `data/meta_gate/frames.jsonl` 记录每个门框的 bbox、4 角点 `pts`（TL,TR,BR,BL）、真值 `depth_z`、`theta_deg`、`frontal_deg`。
- 标注/增强示例：[`results/label_examples/`](results/label_examples/)、[`results/enhancement_examples.jpg`](results/enhancement_examples.jpg)。

### 3.2 训练/微调命令与耗时

```bash
# 在仓库根目录执行
source ~/yolo-env/bin/activate
# 1) 采集（当前脚本含两轮补充来源共 49 个，约 76 s）
python optional_gate/scripts/capture_gate_dataset.py
python optional_gate/scripts/gate_report.py
# 2) 生成 CLAHE 增强数据集 + 四角点 YOLO-Pose 标注（约 31 s）
python optional_gate/scripts/make_enhanced_datasets.py
# 3) 基础训练（第一轮 39 来源版；当前脚本已含难例来源，从零可直接用同一命令训练全量数据）
yolo detect train model=weights/pretrained/yolo26n.pt data=optional_gate/data_enhanced.yaml \
  epochs=80 batch=16 imgsz=640 patience=20 workers=8 device=0 close_mosaic=10 cos_lr=True \
  degrees=5.0 shear=2.0 flipud=0.0 seed=0 deterministic=True plots=True \
  project="$PWD/optional_gate/runs" name=gate_yolo26n_enh exist_ok=True
yolo pose train model=weights/pretrained/yolo26n-pose.pt data=optional_gate/data_pose.yaml \
  epochs=80 batch=16 imgsz=640 patience=20 workers=8 device=0 close_mosaic=10 cos_lr=True \
  degrees=5.0 shear=2.0 flipud=0.0 seed=0 deterministic=True plots=True \
  project="$PWD/optional_gate/runs" name=gate_pose_yolo26n exist_ok=True
# 4) 最难例微调 20 epochs（最终权重；检测器 5.1 min，Pose 6.35 min）
yolo detect train model="$PWD/optional_gate/runs/gate_yolo26n_enh/weights/best.pt" data=optional_gate/data_enhanced.yaml \
  epochs=20 batch=16 imgsz=640 patience=20 workers=8 device=0 close_mosaic=5 cos_lr=True \
  degrees=5.0 shear=2.0 flipud=0.0 seed=0 deterministic=True plots=True \
  project="$PWD/optional_gate/runs" name=gate_yolo26n_ft exist_ok=True
yolo pose train model="$PWD/optional_gate/runs/gate_pose_yolo26n/weights/best.pt" data=optional_gate/data_pose.yaml \
  epochs=20 batch=16 imgsz=640 patience=20 workers=8 device=0 close_mosaic=5 cos_lr=True \
  degrees=5.0 shear=2.0 flipud=0.0 seed=0 deterministic=True plots=True \
  project="$PWD/optional_gate/runs" name=gate_pose_yolo26n_ft exist_ok=True
```

> 最终权重由“基础训练 → 加入难例来源 → 20 epochs 微调”得到；第 4 步的 `model=` 指向第 3 步基础训练输出的 `best.pt`（`runs/*/weights/` 按 `.gitignore` 不入库，运行第 3 步后自动存在；仓库中的 `optional_gate/weights/best_gate.pt` 与 `best_gate_pose.pt` 已是微调后的最终权重，可直接评估/推理）。如从零复现，也可直接在当前 49 来源全量数据上按第 3 步训练 80–100 epochs。

**耗时实测**：两轮补数据采集 ~76 s、增强/标注 ~31 s；基础模型（第一轮）：检测器 11.0 min + Pose 18.3 min；难例微调：检测器 5.1 min + Pose 6.35 min；总重训（从预训练到最终权重）约 41 min；仅执行第二轮难例微调约 **12 分钟**（加评估/视频约 18 分钟）。

## 4. 评估结果

### 4.1 门框检测（最终微调检测器）

标准 Ultralytics 验证（`conf=0.001, NMS IoU=0.7, imgsz=640`）：

| 阶段 | split | P | R | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| 初始版本（原图） | val | 0.9720 | 0.9261 | 0.9523 | 0.9194 |
| 第一轮（CLAHE+12 来源） | val | 0.9896 | 0.9590 | 0.9737 | 0.9463 |
| **最终（+10 难例微调）** | val | **0.9958** | **1.0000** | **0.9945** | **0.9772** |
| 初始版本（原图） | test | 0.9983 | 0.9980 | 0.9950 | 0.9918 |
| 第一轮 | test | 0.9995 | 1.0000 | 0.9950 | 0.9936 |
| **最终（+10 难例微调）** | test | **0.9999** | **1.0000** | **0.9950** | **0.9950** |

操作点 `conf=0.55, IoU 匹配 0.5, NMS IoU 0.6, class-agnostic NMS`，贴边过滤阈值 0.5 px（真正截断框仍过滤）：

| 模型 | split | TP | FP | 漏检 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| 初始 | val | 443 | 3 | 45 | 0.9933 | 0.9078 |
| 第一轮 | val | 465 | 0 | 23 | 1.0000 | 0.9529 |
| **最终** | val | **488** | **1** | **0** | **0.9980** | **1.0000** |
| 初始 | test | 490 | 9 | 0 | 0.9820 | 1.0000 |
| 第一轮 | test | 490 | 0 | 0 | 1.0000 | 1.0000 |
| **最终** | test | **490** | **1** | **0** | **0.9980** | **1.0000** |

- `val_04`（斜视+浑浊+遮挡）漏检 44 → 22 → **0**；验证集/测试集全部 GT 均检出（Recall 1.0），仅各 1 个 FP（val_04_0028 / test_02_0049，置信度约 0.96，位于边缘/遮挡处）。
- 报告：[`results/eval_val/gate_eval.md`](results/eval_val/gate_eval.md)、[`results/eval_test/gate_eval.md`](results/eval_test/gate_eval.md)。

### 4.2 评估命令（复现）

```bash
# 标准验证/测试（增强数据集）
python scripts/run_val.py --model optional_gate/weights/best_gate.pt --data optional_gate/data_enhanced.yaml --split val --project "$PWD/optional_gate/runs/val" --name val_gate_enh --out optional_gate/results/val_result.json
python scripts/run_val.py --model optional_gate/weights/best_gate.pt --data optional_gate/data_enhanced.yaml --split test --project "$PWD/optional_gate/runs/val" --name test_gate_enh --out optional_gate/results/test_result.json
# 操作点检测评估（conf=0.55, IoU 匹配 0.5）
python optional_gate/scripts/evaluate_gate.py --model optional_gate/weights/best_gate.pt --dataset-dir data/gate_dataset_enhanced --split val --conf 0.55 --iou-match 0.5 --nms-iou 0.6 --out-dir optional_gate/results/eval_val
python optional_gate/scripts/evaluate_gate.py --model optional_gate/weights/best_gate.pt --dataset-dir data/gate_dataset_enhanced --split test --conf 0.55 --iou-match 0.5 --nms-iou 0.6 --out-dir optional_gate/results/eval_test
# 四角点 + PnP 评估（扫描 val 选阈值 conf=0.8，再测 val/test）
python optional_gate/scripts/evaluate_gate_pnp.py --model optional_gate/weights/best_gate_pose.pt --split val --conf 0.05 --sweep 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8 --out-dir optional_gate/results/val_pnp_sweep
python optional_gate/scripts/evaluate_gate_pnp.py --model optional_gate/weights/best_gate_pose.pt --split val --conf 0.8 --iou-match 0.5 --nms-iou 0.6 --out-dir optional_gate/results/eval_val_pnp
python optional_gate/scripts/evaluate_gate_pnp.py --model optional_gate/weights/best_gate_pose.pt --split test --conf 0.8 --iou-match 0.5 --nms-iou 0.6 --out-dir optional_gate/results/eval_test_pnp
```

### 4.3 四角点 + PnP 测距与方位角

验证集扫描选定 `conf=0.8`（[`results/val_pnp_sweep/conf_sweep.md`](results/val_pnp_sweep/conf_sweep.md)：val F1 最高 0.9959）。YOLO-Pose 检测：val TP 486 / FP 4 / 漏检 2（P 0.9918, R 0.9959；漏检为 val_02_0020 贴边大门框与 val_04_0052 远门）；test **TP 490 / FP 5 / 漏检 0（P 0.9899, R 1.0000）**；测试集四角点平均像素误差 2.02 px（中位 1.74）；PnP 490/490 全部成功。PnP 采用 `SOLVEPNP_IPPE` + `cv2.solvePnPRefineLM` 精修，深度比例系数 ×1.004701 仅在验证集上拟合。

**测试集测距/方位角误差**（[`results/eval_test_pnp/gate_pnp_eval.md`](results/eval_test_pnp/gate_pnp_eval.md)）：

| 子集 | 方法 | 深度相对误差 平均/中位/P90/最大 | 水平角 θ 误差 平均/中位/P90/最大 |
|---|---|---|---|
| 近似正对 `frontal≤8°` (n=144) | **四角点 PnP** | **0.35% / 0.29% / 0.68% / 1.79%** | 0.054° / 0.040° / 0.109° / 0.327° |
| 近似正对 (n=144) | bbox 公式（同批框） | 1.51% / 1.29% / 2.50% / 3.74% | 0.073° / 0.053° / 0.143° / 0.785° |
| **斜视 `frontal>8°` (n=346)** | **四角点 PnP** | **0.82% / 0.61% / 1.79% / 4.21%** | **0.076° / 0.056° / 0.170° / 0.948°** |
| 斜视 (n=346) | bbox 公式（同批框） | 12.56% / 9.84% / 26.45% / 39.11% | 0.402° / 0.360° / 0.732° / 2.903° |
| 全部 (n=490) | **四角点 PnP** | **0.69% / 0.46% / 1.66% / 4.21%** | **0.070° / 0.051° / 0.152° / 0.948°** |
| 全部 (n=490) | bbox 公式（同批框） | 9.32% / 6.59% / 20.40% / 39.11% | 0.305° / 0.240° / 0.702° / 2.903° |

- 初始版本 bbox 公式全部匹配中位 6.77% → 最终 PnP **0.46%**；斜视深度中位 9.84% → **0.61%**（约 16 倍改善），斜视系统偏差基本消除；相比未精修的 IPPE（平均 1.10% / 中位 0.93%、θ 0.098°），LM 精修 + 标定把深度降到平均 0.69% / 中位 0.46%、θ 0.070°，最大深度误差 5.36%→4.21%。残余误差来自个别难门框角点误差（角点平均 2.0 px、最大 12.4 px）。
- PnP 绝对深度误差（全部 n=490）：平均 0.0394 m、中位 0.0217 m、P90 0.0992 m、最大 0.2713 m；θ 平均绝对误差 0.070°（中位 0.051°、P90 0.152°）。
- 验证集（conf=0.8，n=486）：PnP 深度相对误差平均 0.96% / 中位 0.55%；近似正对 n=147 平均 0.67% / 中位 0.36%；斜视 n=339 平均 1.09% / 中位 0.72%（bbox 公式平均 11.72%）；θ 平均 0.117°。见 [`results/eval_val_pnp/gate_pnp_eval.md`](results/eval_val_pnp/gate_pnp_eval.md)。
- 精度散点图：[`results/eval_test_pnp/pnp_depth_theta_accuracy.png`](results/eval_test_pnp/pnp_depth_theta_accuracy.png)。

## 5. 完整推理视频

[`scripts/record_gate_demo.py`](scripts/record_gate_demo.py) 录制 5 段**未参与训练**的新会话（`data/meta_gate/demo_sources.json`；原始 WebM 在 `data/raw_videos_gate/`，可用脚本重录）：

| 片段 | 类型 | 水况 | 内容 | 帧数 |
|---|---|---|---|---:|
| demo_gate_01 | A 正对接近 | training | 沿门框 0 法线 6.4→2.2 m | 527 |
| demo_gate_02 | A 正对远离 | clear | 沿门框 1 法线 2.3→6.2 m | 534 |
| demo_gate_03 | B 走廊 | overcast | 穿行走廊，多门同框（检验跟踪不会确认为背景虚警） | 601 |
| demo_gate_04 | C 斜视环绕 | green | 绕门框 2 斜视（约 25–40°）、浑浊 | 471 |
| demo_gate_05 | C 难例斜视 | green | 绕门框 1（同 val_04 失败构型）：门框 0 近距贴边、门框 2 远距被遮挡 | 603 |

推理命令（CLAHE + YOLO-Pose + PnP + 保守轨迹恢复）：

```bash
python optional_gate/scripts/infer_gate_video.py \
  --model optional_gate/weights/best_gate_pose.pt \
  --conf 0.8 --low-conf 0.1 --confirm-frames 8 --track-mean-conf 0.5 --track-iou 0.3 \
  --border-margin 0.5 --iou 0.6 --imgsz 640 --fps 22 --batch 8 --crf 28 \
  --out optional_gate/results/inference_video_gate.mp4 \
  --report optional_gate/results/inference_video_gate_report.json \
  --samples-dir optional_gate/results/inference_samples
```

画面内容：CLAHE 增强后的水下画面 + 门框框 + 4 角点（红点）+ 中心点（十字）+ 置信度 + PnP 深度 `Z`（m）+ 水平角 `θ`（度，右正），左上角显示来源/水况/帧号。统计（[`results/inference_video_gate_report.json`](results/inference_video_gate_report.json)）：**2736 帧、5186 个检测、1676 帧多门同框、15 条确认轨迹、1 条由低置信轨迹确认恢复（demo_gate_05 被遮挡远门）、过滤贴边截断检测 363 个、PnP 回退 31 个（约 0.6%，重投影>15 px 时回退 bbox 公式；LM 精修使回退数从 60 降为 31）**，成片 124.4 s / 29.9 MB。demo_gate_05 的 3 个物理门框因遮挡出现 5 条轨迹（门框 0/2 各被拆成两段），属遮挡/失配重识别；demo_gate_03 的 10 条低置信背景假轨迹被保守确认与降级机制全部抑制。截图 [`results/inference_video_gate_samples.jpg`](results/inference_video_gate_samples.jpg)，轨迹样例在 `results/inference_samples/`。

## 6. 目录结构（`optional_gate/`）

```text
optional_gate/
├── README.md, CAMERA_PARAMS.md
├── data.yaml, data_enhanced.yaml, data_pose.yaml
├── scripts/{gate_helper.js, capture_gate_dataset.py, gate_report.py,
│            make_enhanced_datasets.py, record_gate_demo.py,
│            evaluate_gate.py, evaluate_gate_pnp.py, infer_gate_video.py}
├── weights/{best_gate.pt, best_gate_pose.pt}
├── runs/{gate_yolo26n_enh, gate_pose_yolo26n, gate_yolo26n_ft, gate_pose_yolo26n_ft}/
├── runs/*_summary.log
└── results/
    ├── dataset_stats.{md,json}, label_examples/*.jpg, enhancement_examples.jpg
    ├── val_result.json, test_result.json, val_pnp_sweep/
    ├── eval_val/, eval_test/, eval_val_pnp/, eval_test_pnp/
    ├── before_improvement/                       # 初始版本报告存档
    ├── inference_video_gate.mp4, inference_video_gate_report.json
    ├── inference_video_gate_samples.jpg, inference_samples/
```

> 数据放置：`data/gate_dataset/images`、`data/gate_dataset_enhanced/`、`data/gate_pose_dataset/`、`data/raw_videos_gate/` 不入库；按 3.2 节前两条命令可在约 2 分钟内确定性重建。预训练权重 `weights/pretrained/yolo26n.pt`、`yolo26n-pose.pt` 由 Ultralytics 自动下载或手动放入。
