# 选做任务：门框识别、测距与方位角

从指定网站获取水下门框画面，训练单类 YOLO 门框检测器，并在近似正对假设下用相机内参估计光轴深度 `Z` 与相对相机的水平角度 `θ`，输出带完整标注的推理视频。

- 最终模型：`optional_gate/weights/best_gate.pt`（YOLO26n，单类 `gate`，5.4 MB）
- **完整推理视频**（H.264，1280×720，22 fps，96.5 s，22.7 MB）：[`optional_gate/results/inference_video_gate.mp4`](results/inference_video_gate.mp4)
- 推理画面截图：[`optional_gate/results/inference_video_gate_samples.jpg`](results/inference_video_gate_samples.jpg)
- 相机参数来源与近似假设：[`optional_gate/CAMERA_PARAMS.md`](CAMERA_PARAMS.md)

## 1. 相机参数速览

来自网站源码（详见 [CAMERA_PARAMS.md](CAMERA_PARAMS.md)）：

```text
图像 1280×720；hfov=80.0°，vfov=50.534°
fx = fy = 640 / tan(40°) = 762.722 px
cx = 640.0，cy = 360.0
前视相机位于 ROV 机身 (0, 0, -0.32) 处，无旋转；仿真为理想针孔相机，无畸变
门框尺寸：横/竖管轴线间宽 1.5 m、高 1.2 m；标注框为四个轴线交点投影的外接矩形
```

测距与方位角（近似正对门框）：

```text
Z = fx × 1.5 / w_px                光轴深度（米）
Z_h = fy × 1.2 / h_px              高度公式（交叉验证）
theta = atan((u - cx) / fx) × 180/π  水平角（度，向右为正）
u = (x1 + x2) / 2
```

假设与限制：门框平面与像平面近似平行（门框法线与光轴夹角 `frontal_deg ≤ 8°`）、门框尺寸 1.5×1.2 m 已知、无畸变/折射、bbox 不截断；斜视时宽度按 `cos(偏角)` 缩小，公式会高估深度（测试集全部匹配框中位相对误差 6.8%，仅近似正对子集为 0.6%）。

## 2. 门框数据获取与标注

[`scripts/capture_gate_dataset.py`](scripts/capture_gate_dataset.py) + [`scripts/gate_helper.js`](scripts/gate_helper.js) 通过 Selenium 驱动 Firefox，切换到网站 `scene=gates` 门框场景（前视相机）：

- 每个素材来源固定水况与确定性 ROV 轨迹，共 27 个来源，三种主要轨迹：
  - **A 正对接近/远离**（沿门框法线朝向门框，距离 2.1–6.9 m，略有横向/俯仰扰动）：用于训练与测距/方位角评估（近似正对）；
  - **B 多门框走廊**：相机穿行于走廊，画面中同时出现 1–3 个门框；
  - **C 斜视环绕**：绕门框 ±0.2–0.8 rad 方位角、不同距离，提升检测鲁棒性并展示近似假设偏差；
  - **D 负样本**：背对门框观察空场景，label 为空文件，减少误检。
- 标注：页面内将每个门框四根横/竖管轴线交点（局部 `(±0.75, 0.6/1.8, 0)`）投影到像素，取外接矩形得到 YOLO 框；同时计算每个门框的相机坐标真值：光轴深度 `depth_z`、水平角 `theta_deg`、法线与光轴夹角 `frontal_deg`，写入 `data/meta_gate/frames.jsonl`。
- 过滤：截断/贴边门框不标注（同帧其他完整门框仍保留）；无任何完整门框的帧丢弃；负样本来源只保留完全看不到门框的帧。

### 数据集统计（[`results/dataset_stats.md`](results/dataset_stats.md)）

| split | 图片数 | 标注框数 | 负样本 | 多门框同框 | 来源数 |
|---|---:|---:|---:|---:|---:|
| train | 1229 | 2414 | 120 | 776 | 18 |
| val | 223 | 488 | 0 | 173 | 4 |
| test | 268 | 490 | 40 | 152 | 5 |
| **合计** | **1720** | **3392** | **160** | **1101** | **27** |

- 标签错误 0，MD5 完全相同重复图 0；门框真值深度范围 1.57–11.17 m；`frontal_deg ≤ 8°` 的近似正对框 1160 个；框宽范围 106–735 px。
- 标注示例：[`results/label_examples/frontal_depth_examples.jpg`](results/label_examples/frontal_depth_examples.jpg)、[`multi_gate_examples.jpg`](results/label_examples/multi_gate_examples.jpg)、[`oblique_examples.jpg`](results/label_examples/oblique_examples.jpg)、[`negative_examples.jpg`](results/label_examples/negative_examples.jpg)。

数据放置：`data/gate_dataset/images`（约 478 MB）、`data/raw_videos_gate` 不入库，可按第 5 节命令重新生成（约 40 秒），或把打包文件放到相同路径；标签、`data.yaml` 与 `data/meta_gate/*.json(l)` 已随仓库提交。

## 3. 模型训练

单类门框检测，选择轻量 YOLO26n（2.37 M 参数，5.3 GFLOPs），80 epochs、batch=16、imgsz=640（8GB 显存峰值约 2.6 GB），`patience=20`、`close_mosaic=10`、`cos_lr=True`、`degrees=5.0`、`shear=2.0`、`flipud=0.0`（门框无数字语义，允许默认水平翻转 `fliplr=0.5`）、`seed=0 deterministic=True`。

```bash
# 在仓库根目录执行
source ~/yolo-env/bin/activate
python optional_gate/scripts/capture_gate_dataset.py
python optional_gate/scripts/gate_report.py
yolo detect train model=weights/pretrained/yolo26n.pt data=optional_gate/data.yaml \
  epochs=80 batch=16 imgsz=640 patience=20 workers=8 device=0 \
  close_mosaic=10 cos_lr=True degrees=5.0 shear=2.0 flipud=0.0 \
  seed=0 deterministic=True plots=True \
  project="$PWD/optional_gate/runs" name=gate_yolo26n exist_ok=True
```

训练耗时 8.8 min（80 epochs），best epoch 67。产物：`optional_gate/runs/gate_yolo26n/`（`args.yaml`、`results.csv/png`、PR/F1 曲线、混淆矩阵等）与 `optional_gate/runs/gate_yolo26n_summary.log`。

## 4. 评估结果

标准 Ultralytics 验证（`conf=0.001, NMS IoU=0.7, imgsz=640`，`scripts/run_val.py --data optional_gate/data.yaml`）：

| split | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| val | 0.9720 | 0.9261 | 0.9523 | 0.9194 |
| test | 0.9983 | 0.9980 | 0.9950 | 0.9918 |

操作点评估（`scripts/evaluate_gate.py`：`conf=0.55, IoU 匹配阈值=0.5, NMS IoU=0.6, class-agnostic NMS, imgsz=640`；过滤触及画面边缘的截断框，与标注口径一致；0.55 在验证集上取得最高 F1 并消除大量低分误检）：

| split | GT | TP | FP | 漏检 | Precision | Recall | 过滤的贴边框 |
|---|---:|---:|---:|---:|---:|---:|---:|
| val | 488 | 443 | 3 | 45 | 0.9933 | 0.9078 | 3 |
| test | 490 | 490 | 9 | 0 | 0.9820 | 1.0000 | 6 |

- 验证集 45 个漏检中 44 个来自 `val_04`（C 斜视 + 浑浊水况 + 近处其它门框遮挡的绿色场景，模型在该域样本上偏弱）；其余三个来源 351 个 GT 中仅漏 1 个。测试集中 `test_04`（C 斜视浑浊）60 个框全部检出。改进方向：增加斜视 + 浑浊 + 遮挡场景的训练来源，或对检测-only 模式降低置信度阈值。
- 测试集 9 个 FP 全部在 `test_04`（绿色浑浊斜视下、真实门框旁边的虚警框，置信度 0.58–0.78）；边界截断框已过滤。

### 测距与方位角精度（测试集，近似正对 `frontal_deg ≤ 8°`，匹配成功 n=144）

| 量 | 平均绝对误差 | 中位数 | P90 | 最大 |
|---|---:|---:|---:|---:|
| 深度 Z_w = fx×1.5/w (m) | 0.0443 | 0.0277 | 0.1309 | 0.2516 |
| 深度相对误差 Z_w | 0.84% | 0.60% | 1.98% | 4.09% |
| 深度 Z_h = fy×1.2/h (m) | 0.0705 | 0.0585 | 0.1257 | 0.2207 |
| 深度相对误差 Z_h | 1.52% | 1.37% | 2.40% | 6.03% |
| 水平角 θ (°) | 0.0693 | 0.0500 | 0.1329 | 0.8697 |

验证集近似正对 n=133：Z_w 平均绝对误差 0.049 m（平均相对误差 0.99%），θ 平均绝对误差 0.132°。真值框公式自检误差（不含检测误差）：Z_w 平均相对误差 0.46%、θ 0.063°，证明公式与相机内参一致，检测框误差是测距误差主要来源。含斜视全部匹配框（n=490）深度相对误差中位数 6.77%，验证了“仅近似正对门框可可靠测距”的假设边界。精度散点图：[`results/eval_test/depth_theta_accuracy.png`](results/eval_test/depth_theta_accuracy.png)；完整报告：[`results/eval_test/gate_eval.md`](results/eval_test/gate_eval.md)、[`results/eval_val/gate_eval.md`](results/eval_val/gate_eval.md)。

## 5. 完整推理视频

[`scripts/record_gate_demo.py`](scripts/record_gate_demo.py) 录制 4 段**未参与训练**的新会话（`data/meta_gate/demo_sources.json`；原始 WebM 在 `data/raw_videos_gate/`，可通过脚本重新录制）：

| 片段 | 类型 | 水况 | 内容 | 帧数 |
|---|---|---|---|---:|
| demo_gate_01 | A 正对接近 | training | 沿门框 0 法线 6.4 m → 2.2 m，测量深度连续减小，同时可见远处 2 个门 | 540 |
| demo_gate_02 | A 正对远离 | clear | 沿门框 1 法线 2.3 m → 6.2 m，左右两侧门框产生 θ≈-24°/+30° | 539 |
| demo_gate_03 | B 走廊 | overcast | 穿行走廊，多门同框 | 584 |
| demo_gate_04 | C 斜视环绕 | green | 绕门框 2 斜视，展示浑浊+斜视下检测与近似偏差 | 461 |

推理命令：

```bash
python optional_gate/scripts/infer_gate_video.py \
  --model optional_gate/weights/best_gate.pt \
  --conf 0.55 --iou 0.6 --imgsz 640 --fps 22 --batch 8 --crf 23 \
  --out optional_gate/results/inference_video_gate.mp4 \
  --report optional_gate/results/inference_video_gate_report.json \
  --samples-dir optional_gate/results/inference_samples
```

视频画面显示：门框检测框、置信度、光轴深度 `Z`（米）和水平角 `θ`（度，右正），左上角显示来源/水况/帧号；截断贴边低质量框被过滤。统计（[`results/inference_video_gate_report.json`](results/inference_video_gate_report.json)）：共 2124 帧、3888 个门框检测、1183 帧多门同框、10 条门框轨迹、过滤贴边检测 62 个，成片 96.5 s、22.7 MB。示例截图见 [`results/inference_video_gate_samples.jpg`](results/inference_video_gate_samples.jpg)，轨迹跟踪过程中保存的 8 张样例图在 `results/inference_samples/`。

> 视频中切换片段时会有 0 检测帧（如 demo_gate_03 相机转向空场景），属于完整保留的原始推理过程；所有门框均未被剪辑。

## 6. 目录结构（`optional_gate/`）

```text
optional_gate/
├── README.md, CAMERA_PARAMS.md, data.yaml
├── scripts/{gate_helper.js, capture_gate_dataset.py, gate_report.py,
│            record_gate_demo.py, evaluate_gate.py, infer_gate_video.py}
├── weights/best_gate.pt
├── runs/gate_yolo26n/            # args.yaml, results.csv/png, PR 曲线, 混淆矩阵
├── runs/val/{val_gate,test_gate} # Ultralytics 标准验证图
├── runs/gate_yolo26n_summary.log
└── results/
    ├── dataset_stats.{md,json}, label_examples/*.jpg
    ├── val_result.json, test_result.json
    ├── eval_val/, eval_test/     # gate_eval.{md,json}, measurements.json,
    │                             # depth_theta_accuracy.png, error_cases/
    ├── inference_video_gate.mp4, inference_video_gate_report.json
    ├── inference_video_gate_samples.jpg, inference_samples/
```
