# 水下视觉数字检测（AquaVision · 0–9 数字识别）

从指定网站 <https://green-leaf-55cb.ovo-wxy07.workers.dev/> 采集水下仿真画面，自动生成精确 YOLO 标注，训练并评估 0–9 共 10 类数字检测模型，并输出完整推理视频。

**GitHub 仓库**：<https://github.com/promissory-note/hte-final-homework-for-submersibles>

**选做任务（门框识别、测距与方位角）也已完成**，全部成果在 [`optional_gate/`](optional_gate/README.md)，推理视频：[`optional_gate/results/inference_video_gate.mp4`](optional_gate/results/inference_video_gate.mp4)，相机参数说明：[`optional_gate/CAMERA_PARAMS.md`](optional_gate/CAMERA_PARAMS.md)。

- 最终模型：`weights/best.pt`（YOLO26s，训练 imgsz=640，最终推理 imgsz=800 + FP16，20.3 MB）
- 对比模型：`weights/yolo26n_best.pt`（YOLO26n，5.4 MB）
- 完整推理视频（H.264 MP4，1280×720，22fps，172s，39.4 MB，800 + FP16 推理）：[`results/inference_video.mp4`](results/inference_video.mp4)（[GitHub 页面](https://github.com/promissory-note/hte-final-homework-for-submersibles/blob/main/results/inference_video.mp4)）
- 推理视频截图汇总：[`docs/inference_video_samples.jpg`](docs/inference_video_samples.jpg)
- 选做门框推理视频（29.9 MB，124.4 s，CLAHE 增强 + 四角点 PnP + 轨迹恢复）：[`optional_gate/results/inference_video_gate.mp4`](optional_gate/results/inference_video_gate.mp4)（[GitHub 页面](https://github.com/promissory-note/hte-final-homework-for-submersibles/blob/main/optional_gate/results/inference_video_gate.mp4)）
- 选做门框模型：`optional_gate/weights/best_gate.pt`（增强版检测器）、`optional_gate/weights/best_gate_pose.pt`（四角点/PnP 姿态模型）

---

## 1. 环境安装

本机环境：Ubuntu（Linux）、Python 3.10.12、NVIDIA GeForce RTX 5070 Laptop 8GB、CUDA 12.8 版 PyTorch、Ultralytics 8.4.157。

```bash
# 本项目实际使用已有的 ~/yolo-env 虚拟环境
source ~/yolo-env/bin/activate

# 如在其他机器复现：
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# 采集脚本依赖 Firefox + geckodriver（本项目为 /usr/bin/firefox 与 /snap/bin/geckodriver）
```

依赖见 [`requirements.txt`](requirements.txt)。所有命令均在仓库根目录执行（`data.yaml` 使用相对路径 `data/dataset`）。

---

## 2. 素材获取与数据集制作

### 2.1 采集方法

网站是 Three.js 水下仿真（1280×720，WebGL 画布，水况四档：清水 `clear`、青绿 `training`、弱光 `overcast`、浑浊 `green`；10 块数字牌沿 8m 黄绳排列，`6` 和 `9` 的号牌带下划线）。

[`scripts/capture_dataset.py`](scripts/capture_dataset.py) 通过 Selenium 驱动 Firefox，向页面注入 [`scripts/browser_helper.js`](scripts/browser_helper.js)：

- 每个“素材来源”（一次独立录制会话）固定一种水况、一组随机号牌顺序/倾角（`setDigits` 随机倾角 4.6°–40°）和一条确定性 ROV 轨迹（三种：A 全程低→高扫过、B 高空多数字、C 低空大特写），并沿绳覆盖全部 10 块号牌；
- 逐帧直接从网页 canvas 取图（JPEG 质量 94），同时在页面内用 `THREE.Vector3.project(eye)` 将号牌三维四角点投影到像素坐标，得到**精确、可复现**的 YOLO 边界框（完整号牌，含 6/9 下划线）；
- 自动过滤出画/截断帧（`partial_card`，2556 帧）、无有效数字帧（`no_card`，1344 帧）和标注重叠帧（0 帧），保证标注框完整、无漏标；
- 全部随机种子与配置固定在 `data/meta/sources.json`，重新运行脚本可复现同一数据集。

> 说明：这是基于仿真器 3D 真值的自动标注，不是人工手画；已通过叠加预览人工抽查（见 2.4 节示例图）以及训练后的模型-标签一致性检查：最终模型在验证集 992/992、测试集 1092/1092 个 GT 上定位召回均为 1.0000，验证集 0 误检、测试集 0 背景误检，未发现漏标或错标。

### 2.2 按素材来源划分

按**整段素材来源**划分，避免同一号牌顺序/倾角/水况/轨迹的相似画面跨集合：

| split | 素材来源数 | 图片数 | 标注框数 | 平均框/图 |
|---|---:|---:|---:|---:|
| train | 38 | 5430 | 7565 | 1.39 |
| val | 6 | 632 | 992 | 1.57 |
| test | 6 | 718 | 1092 | 1.52 |
| **合计** | **50** | **6780** | **9649** | — |

每个 split 均覆盖 4 种水况与 A/B/C 三种轨迹；`data/meta/sources.json` 记录了每个来源的水况、号牌顺序、倾角种子与轨迹参数，`results/dataset_stats.md` 列出 50 个来源明细（含后期针对贴边大倾角 5→1 问题追加的 8 个训练来源 `train_31`–`train_38`）。`data.yaml`：

```yaml
path: data/dataset
train: images/train
val: images/val
test: images/test
names: {0: '0', ..., 9: '9'}
```

### 2.3 各数字统计与数据检查

| 数字 | train 图片/框 | val 图片/框 | test 图片/框 | 合计框 |
|---:|---:|---:|---:|---:|
| 0 | 759 | 96 | 105 | 960 |
| 1 | 718 | 111 | 125 | 954 |
| 2 | 845 | 119 | 130 | 1094 |
| 3 | 703 | 130 | 103 | 936 |
| 4 | 775 | 106 | 105 | 986 |
| 5 | 791 | 63 | 95 | 949 |
| 6 | 786 | 95 | 114 | 995 |
| 7 | 748 | 82 | 107 | 937 |
| 8 | 766 | 77 | 110 | 953 |
| 9 | 674 | 113 | 98 | 885 |

（同一画面中 10 个数字不重复出现，所以每类图片数 = 标注框数。）

检查结果（完整数据见 [`results/dataset_stats.md`](results/dataset_stats.md)、[`results/dataset_stats.json`](results/dataset_stats.json)、[`results/dataset_stats_per_class.csv`](results/dataset_stats_per_class.csv)）：

- 标签格式错误：0 条；图片均为 1280×720；MD5 完全相同重复图片：0 组；
- 框宽（像素）min 29.8 / P10 39.2 / 中位数 57.4 / P90 145.1 / max 269.9，覆盖小、中、大目标；
- 每图目标数：1 个 4146 张、2 个 2399 张、3 个 235 张，**多数字同框 2634 张（38.8%）**；
- dHash 近重复检查（跨集合最近距离≤2 的粗哈希碰撞对）已逐对查看，均为不同号牌顺序/水况/位姿的独立画面（如 `test/test_05_0001.jpg` 与 `val/val_01_0029.jpg`），无重复素材；来源级划分保证无场景泄漏。

### 2.4 标注示例

- 0–9 各类标注示例：[`docs/label_examples/class_examples_0_9.jpg`](docs/label_examples/class_examples_0_9.jpg)
- 多数字同框示例：[`docs/label_examples/multi_digit_examples.jpg`](docs/label_examples/multi_digit_examples.jpg)
- 6 / 9（含下划线）示例：[`docs/label_examples/digit_6_and_9_examples.jpg`](docs/label_examples/digit_6_and_9_examples.jpg)
- 四种水况示例：[`docs/label_examples/water_conditions_examples.jpg`](docs/label_examples/water_conditions_examples.jpg)

### 2.5 数据与视频放置说明

仓库不提交大文件（见 `.gitignore`），已提交 `data/dataset/labels/`（标签，<1 MB 压缩后）、`data.yaml`、`data/meta/*.json` 与全部代码。

- **数据集图片**（约 1.8 GB）：仓库不直接托管图片，**推荐运行 `python scripts/capture_dataset.py` 重新生成**（约 3 分钟，完全确定性，得到与实验一致的 6780 张图片；全部标签已随仓库提交。注意当前脚本已包含 8 个贴边难例来源；对已有旧 42 来源数据也可用 `python scripts/capture_dataset.py --append-extra` 只追加这 8 个来源），或把自行打包的图片解压到 `data/dataset/images/{train,val,test}/`（文件名需与 `data/dataset/labels/` 同名对应）。
- **演示原始录像**（约 146 MB，`data/raw_videos/demo_01..04.webm`）：运行 `python scripts/record_demo.py` 重新录制（约 4 分钟），或放到 `data/raw_videos/`。
- **预训练权重**（`weights/pretrained/yolo26n.pt`、`yolo26s.pt`）：Ultralytics 会自动下载，或手动放入该目录。
- **最终推理视频已随仓库提交**，无需任何额外交互即可播放。

---

## 3. 模型训练

### 3.1 模型与参数选择理由

- **模型**：Ultralytics `yolo26n.pt` 与 `yolo26s.pt` COCO 预训练权重迁移到 10 类（单阶段检测，适合本项目 30–300 px 小目标与实时视频需求）。n/s 本身构成“模型规模”单变量对比。
- **epochs=100，patience=25**：数据为合成域，收敛快；带早停防止过拟合。n 跑满 100 代（best epoch 77）；s 在第 71 代取得最优后指标趋于平稳，训练到第 80 代手动结束（best.pt 为第 71 代），节省时间。
- **batch=16**：8GB 显存下 yolo26n 训练峰值 2.66 GB、yolo26s 4.79 GB；Ultralytics 默认 `nbs=64` 做梯度累积，等效 batch 更大；`cache=False` 节省内存。
- **imgsz=640（训练）→ 800（最终推理）**：号牌中位宽约 54 px，训练用 640 兼顾精度与速度并与 n/s 单变量对比保持一致；640 推理在测试集仅残留 1 个左边缘大倾角 `5→2`，将最终推理输入提高到 **800**（不改权重）后操作点 test/val 全部正确，配合 FP16 后模型推理吞吐仍满足视频实时处理（详见 4.5、5.2）。
- **增强**：`mosaic=1.0`、`hsv` 默认、`scale=0.5`、`translate=0.1`，另加 `degrees=8.0`、`shear=2.0` 提升倾角/视角鲁棒性；**`fliplr=0.0`、`flipud=0.0` 必须关闭**——镜像会把 2/3/5 等数字变成无效字形并破坏 6/9 语义，这是数字类检测与通用目标检测的重要区别。
- **学习率**：`optimizer=auto`（AdamW，lr≈7.14e-4）、`cos_lr=True`、`close_mosaic=15`（最后 15 代用干净拼接图精修定位框），`seed=0 deterministic=True`。
- **调参过程**：最初只用 14 个训练来源（1937 张图）且 `patience=30`，第 15 代后验证指标波动、继续训练明显过拟合（val cls loss 上升），best val mAP50-95 仅 0.794，8/9 类偏差（8: 0.508 / 9: 0.556 mAP50）。随后把训练来源扩充到 30 个（4257 张/6392 框）并加入旋转/剪切增强，同样参数下 yolo26n 验证 mAP50-95 提升到 0.982；yolo26s 微调前（同数据同轮次）达到 0.993（表 4.2，FP32 独立验证；训练期 FP16 曲线为 0.988）。旧失败实验归档在 `runs/archive/`（未提交）。
- **贴边难例微调（解决 5→1 错分）**：初版最终测试发现 3 个错分全部是 `test_01_0084–0086` 同一张左边缘、大倾角、低空近距离的 5 被误判为 1。不改动 val/test，追加 8 个同类训练来源 `train_31`–`train_38`（低空近距离 + 大横向偏移 + 朝向/俯仰扰动，新增 1173 张训练图，其中 235 个框距图像边缘 <120 px、660 个框宽 >120 px、覆盖 5/1 的贴边样本）。两阶段微调：先以强几何增强微调 20 epochs（`degrees=12, shear=3, perspective=0.0005, translate=0.15, scale=0.6, mosaic=1`；18.2 min，验证 mAP50-95 暂时降至 0.956，不采用），再从该权重用 `mosaic=0` + 温和增强 + `AdamW lr0=0.0003` 精修 12 epochs（10.8 min，best epoch 11，val mAP50-95 恢复至 0.9894）。最终模型：5→1 错分完全消失，测试集仅剩 1 个 `5→2`（conf 0.568）；正确数 1089→1091，错分 3→1，P/R 提升，mAP50-95 0.9883（与之前 0.9909 基本持平）。以上为 640 推理结果；随后针对 640 下残留的 `test_01_0085 5→2`，将最终推理输入尺寸提高到 800（不改权重、不重新训练），操作点下该错分消除（见 4.5）。

> **评估口径说明（重要）**：该微调使用了初版最终测试暴露的 3 个 5→1 错例的形态信息（只追加同类训练来源，不使用测试图片/标签），因此最终权重在同一测试集上的结果是**迭代再评估**，不再是严格的一次性独立测试。未受测试信息影响的独立基线是改进前权重：标准指标 **P 0.9986 / R 0.9969 / mAP50 0.9940 / mAP50-95 0.9909**，操作点 **TP 1089 / 错分 3 / 漏检 0 / FP 3**（全部为 5→1，存档于 `results/before_digit_edge_fix/`）。此外最终推理尺寸 640→800 的选择也来自对该测试错例 `test_01_0085` 的复检（同时 val mAP50-95 由 0.9894 提升至 0.9910），属于第二次测试反馈迭代；因此严格独立基线仍只有改进前的 640 模型结果。各阶段结果均完整保留、对照报告如下。

### 3.2 训练命令

```bash
source ~/yolo-env/bin/activate
# yolo26n 对比模型（100 epochs，34.1 min，best epoch 77）
yolo detect train model=weights/pretrained/yolo26n.pt data=data.yaml \
  epochs=100 batch=16 imgsz=640 patience=25 workers=8 device=0 \
  close_mosaic=15 cos_lr=True degrees=8.0 shear=2.0 fliplr=0.0 flipud=0.0 \
  seed=0 deterministic=True plots=True \
  project="$PWD/runs/compare" name=yolo26n_640 exist_ok=True

# yolo26s 最终模型（配置 100 epochs；best epoch 71，运行到第 80 代结束，52.8 min）
yolo detect train model=weights/pretrained/yolo26s.pt data=data.yaml \
  epochs=100 batch=16 imgsz=640 patience=25 workers=8 device=0 \
  close_mosaic=15 cos_lr=True degrees=8.0 shear=2.0 fliplr=0.0 flipud=0.0 \
  seed=0 deterministic=True plots=True \
  project="$PWD/runs/compare" name=yolo26s_640 exist_ok=True

# 追加 8 个贴边难例训练来源（若按当前 capture_dataset.py 全量采集已自动包含，可跳过）
python scripts/capture_dataset.py --append-extra
python scripts/dataset_report.py

# 贴边难例微调阶段 1：从初始 yolo26s 权重开始，强几何增强 20 epochs（18.2 min）
# 注意：必须用第 2 步初始训练输出 runs/compare/yolo26s_640/weights/best.pt；
#       不要用仓库中已是最终微调权重的 weights/best.pt。
yolo detect train model="$PWD/runs/compare/yolo26s_640/weights/best.pt" data=data.yaml \
  epochs=20 batch=16 imgsz=640 patience=20 workers=8 device=0 \
  mosaic=1.0 close_mosaic=8 cos_lr=True degrees=12.0 shear=3.0 \
  perspective=0.0005 translate=0.15 scale=0.6 fliplr=0.0 flipud=0.0 \
  seed=0 deterministic=True plots=True \
  project="$PWD/runs/compare" name=yolo26s_640_ft exist_ok=True

# 贴边难例微调阶段 2：干净图像 + 温和增强精修 12 epochs（10.8 min，最终 best.pt 来源）
# 注：当时 args.yaml 记录的 model=weights/best_ft_candidate.pt 是复制到该临时路径的同一阶段 1 权重。
yolo detect train model="$PWD/runs/compare/yolo26s_640_ft/weights/best.pt" data=data.yaml \
  epochs=12 batch=16 imgsz=640 patience=12 workers=8 device=0 \
  mosaic=0.0 close_mosaic=0 optimizer=AdamW lr0=0.0003 cos_lr=True \
  degrees=8.0 shear=2.0 translate=0.1 scale=0.5 fliplr=0.0 flipud=0.0 \
  seed=0 deterministic=True plots=True \
  project="$PWD/runs/compare" name=yolo26s_640_ft_refine exist_ok=True
```

保存物（仓库内）：

- 训练配置：`runs/compare/yolo26n_640/args.yaml`、`runs/compare/yolo26s_640/args.yaml`、`runs/compare/yolo26s_640_ft/args.yaml`、`runs/compare/yolo26s_640_ft_refine/args.yaml`
- 逐 epoch 曲线数据：`runs/compare/*/results.csv`；训练摘要日志：`runs/logs/yolo26n_640_summary.log`、`yolo26s_640_summary.log`、`yolo26s_640_ft_summary.log`、`yolo26s_640_ft_refine_summary.log`
- 训练曲线图：`runs/compare/yolo26n_640/results.png`、`runs/compare/yolo26s_640/results.png`、`runs/compare/yolo26s_640_ft/results.png`、`runs/compare/yolo26s_640_ft_refine/results.png`
- 混淆矩阵 / PR / P / R / F1 曲线：`runs/compare/yolo26n_640/confusion_matrix*.png`、`BoxPR_curve.png` 等；最终测试见 `runs/val/final_test/` 与 `results/eval_test/`
- 权重：`weights/best.pt`（yolo26s 贴边难例微调后最终权重，已去除优化器，20.3 MB）、`weights/yolo26n_best.pt`（对比用 yolo26n，5.4 MB）

训练情况简述：初始 yolo26s 训练 80 代（手动结束），训练期 FP16 曲线 mAP50-95 达 0.988（FP32 独立验证 0.9930，见表 4.2）；贴边难例两阶段微调后最终 best（第 2 阶段 epoch 11）val mAP50-95=0.9894、P=0.9993、R=1.0000（FP32 独立评估 @640）；最终配置 800 推理下 val mAP50-95=0.9910、P=0.9993、R=1.0000，n 与 s 均无 6/9 混淆（见第 4 节）。

---

## 4. 评估与对比

### 4.1 指标与阈值定义

1. **Ultralytics 标准验证（mAP）**：`conf=0.001, NMS IoU=0.7, batch=16`（`scripts/run_val.py`）。4.2 节的模型规模单变量对比使用 `imgsz=640`；4.5 节最终部署评估使用 `imgsz=800`。用于 Precision、Recall、mAP50、mAP50-95 与逐类 AP。
2. **部署操作点逐类统计**（`scripts/evaluate_detection.py`）：`conf=0.25, NMS IoU=0.6, class-agnostic NMS, IoU 匹配阈值=0.5, max_det=100`；最终评估与推理使用 **`imgsz=800`**（4.2 对比与训练为 640），同时额外做了 `IoU≥0.75` 的定位检查。统计口径：
   - GT = 正确识别 + 错分类（定位匹配但类别错误）+ 漏检（未匹配任何预测）；
   - FP = 背景误检（无对应 GT/重复框）+ 他类误检（错误类别框，按预测类别计）；
   - 定位召回 = 类别无关 IoU 匹配到的 GT / 全部 GT。
3. **曲线/表格/FP16 口径**：`runs/compare/*/results.csv` 与 `results.png` 是训练期内置验证（`half=True`，FP16）的逐 epoch 曲线；4.2/4.5 节标准指标表由 `scripts/run_val.py` 以 FP32 对 `best.pt` 单独评估。两者 mAP50/P/R 基本一致，mAP50-95 存在约 0.005–0.007 的精度差异（如最终 refine 模型 640 曲线峰值 0.9823 vs 独立评估 0.9894；已用同一权重 `half=True/False` 对照复核：0.9822 vs 0.9894）。最终推理视频为提速使用 `imgsz=800 + FP16 (--half)`；已用 `evaluate_detection.py --imgsz 800 --half` 复核操作点：val **992/992**、test **1092/1092** 均 0 错分/0 漏检/0 FP（与 FP32 操作点一致）；下文表格中的标准指标仍为 FP32 结果，以保持与对比实验一致。

### 4.2 验证集单变量对比：模型规模（n vs s）

**严格单变量对比**（前两列）：同一 30 来源训练集与划分、相同输入尺寸 640、相同 epochs/batch、相同随机种子与增强，仅改变模型规模（yolo26n vs yolo26s 微调前）。第三列为**最终部署权重**（额外追加 8 个难例训练来源 + 两阶段微调），仅作对照、不用于单变量归因。完整表见 [`results/comparison_val.md`](results/comparison_val.md)、延时测量见 [`results/benchmark.json`](results/benchmark.json)。

| 指标 | yolo26n_640 | yolo26s_640（微调前，单变量对比） | yolo26s_640（最终微调，部署） |
|---|---:|---:|---:|
| 参数量 (M) | 2.51 | 9.96 | 9.96 |
| 权重大小 (MB, 去除优化器后) | 5.4 | 20.3 | 20.3 |
| 训练数据来源数 | 30 | 30 | 38（+8 难例） |
| 配置/实际 epochs / best epoch | 100 / 100 / 77 | 100 / 80 / 71 | 100+20+12 / 80+20+12 / 71+19+11 |
| 训练耗时 (min) | 34.1 | 52.8 | 52.8 + 18.2 + 10.8 = 81.8 |
| Val Precision | 0.9809 | 0.9989 | **0.9993** |
| Val Recall | 0.9882 | 0.9997 | **1.0000** |
| Val mAP50 | 0.9938 | 0.9950 | **0.9950** |
| Val mAP50-95 | 0.9823 | **0.9930** | 0.9894 |
| Val 逐类最低 mAP50-95（数字 3） | 0.9611 | **0.9847** | 0.9829 |
| Val 推理耗时 (ms/图, Ultralytics val) | 1.16 | 2.79 | 2.46 |
| 端到端单张 (ms/图) | 6.74 | 6.70 | 6.70 |
| 端到端 batch16 (ms/图) | 7.25 | 7.96 | 7.96 |
| 纯前向 (ms/图) | 3.44 | 4.84 | 4.84 |

逐类 val mAP50-95（0–9 顺序）：yolo26n 为 `[0.9856, 0.9863, 0.9878, 0.9611, 0.9808, 0.9827, 0.9852, 0.9903, 0.9747, 0.9889]`；yolo26s 微调前为 `[0.9930, 0.9949, 0.9939, 0.9847, 0.9947, 0.9950, 0.9939, 0.9950, 0.9905, 0.9949]`（来源 [`results/comparison_val.md`](results/comparison_val.md)、预训练 val JSON 存档 [`results/before_digit_edge_fix/yolo26s_val_result.json`](results/before_digit_edge_fix/yolo26s_val_result.json)）；yolo26s 最终微调后为 `[0.9921, 0.9950, 0.9846, 0.9829, 0.9916, 0.9937, 0.9938, 0.9835, 0.9908, 0.9859]`（来源 `runs/compare/yolo26s_640_ft_refine/val_result.json`）。

> 注：端到端延时为同一 yolo26s 架构（最终权重）的 640 benchmark 测量；预训练权重与最终权重的 Val 推理耗时分别取自各自 640 `run_val.py` 记录（2.79 / 2.46 ms/图）。难例微调阶段 1 的 FP32 val mAP50-95 为 0.9557（未采用），曲线 FP16 为 0.9494。最终部署推理尺寸 800 下用 FP32 评估的 val 标准指标为 P 0.9993 / R 1.0000 / mAP50 0.9950 / mAP50-95 **0.9910**（[`results/val_val_result.json`](results/val_val_result.json)）；800 FP16 实测（batch=8，1280×720 帧）模型推理约 3.82 ms/图，640 FP32 约 3.38 ms/图。

**最终选择 yolo26s**：严格单变量对比中，yolo26s 微调前相比 yolo26n：P/R 0.9989/0.9997 vs 0.9809/0.9882、mAP50-95 0.9930 vs 0.9823、逐类最低 AP 0.9847 vs 0.9611。参数量约 4 倍但仍轻量（20.3 MB），端到端单张耗时与 n 基本持平（预处理/后处理占主导），纯前向 4.84 ms vs 3.44 ms，仍满足实时处理。之后针对贴边 5→1 的难例微调使测试集正确数从 1089 提升到 1091/1092（640 推理，错分 3→1），P/R 从 0.9986/0.9969 变为 0.9994/0.9980、mAP50-95 从 0.9909 略降至 0.9883；最终推理尺寸改为 800 后操作点达到 1092/1092（0 错分/0 漏检/0 FP，见 4.5）。注：这两轮改进均属于使用测试错例信息后的迭代再评估，详见 3.1 评估口径说明与 4.4/4.5。

### 4.3 置信度阈值扫描（验证集，imgsz=800，IoU≥0.5，class-agnostic NMS）

见 [`results/val_threshold_sweep/conf_sweep.md`](results/val_threshold_sweep/conf_sweep.md)：

| conf | TP | 错分 | 漏检 | FP | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 992 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 0.10 | 992 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 0.15 | 992 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 0.20 | 992 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| **0.25** | **992** | **0** | **0** | **0** | **1.0000** | **1.0000** | **1.0000** |
| 0.30 | 992 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 0.35 | 992 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 0.40 | 992 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 0.50 | 992 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

扫描显示 0.05–0.50 区间稳定完美，取中低值 **conf=0.25** 作为操作阈值，对未知场景的低置信目标更宽容。

### 4.4 典型错误案例与改进（验证集改进 + 测试集暴露问题后的迭代修正）

> **评估口径与局限**：验证集阶段（agnostic NMS、数据扩充与增强）完成后进行了初版最终测试，得到未受测试信息影响的**独立基线**（存档 [`results/before_digit_edge_fix/`](results/before_digit_edge_fix/)）：标准指标 **P 0.9986 / R 0.9969 / mAP50 0.9940 / mAP50-95 0.9909**，操作点 **TP 1089 / 错分 3 / 漏检 0 / FP 3**（3 个错分均为 5→1）。随后根据该测试暴露的 5→1 错例形态，追加 8 个同类训练来源并做两阶段微调，再在同一测试集复评；之后又针对 640 推理残留的 5→2 错例将最终推理输入尺寸提高到 800（不改权重），操作点错误也消除（见 4.5 节）。因此 4.5 节结果属于**经过两轮测试集反馈的迭代结果**，严格性低于初版独立基线；两者均完整保留。引用独立测试效果时建议以初版基线为准，改进后结果作为工程迭代效果说明。

**验证集（方案锁定前）**：在未开启 class-agnostic NMS 时，632 张图/992 GT 仅 1 个 FP：`val_02_0033.jpg`（training 水况，B 轨迹）中数字 9 号牌除正确的 `9 0.80` 外还产生重叠的 `3 0.63` 同类框（类别感知 NMS 允许跨类重叠框）；其余 992/992 正确、0 漏检、0 错分。案例图见 [`results/val_error_case_before_fix/false_positive_val_02_0033.jpg`](results/val_error_case_before_fix/false_positive_val_02_0033.jpg)。**改进**：推理启用 `agnostic_nms=True`（同类位置只保留最高分框），验证集变为 992 TP / 0 错分 / 0 漏检 / 0 FP（最终 800 配置下同样 992/992、0 FP，IoU≥0.5 与 ≥0.75 均如此，见 [`results/eval_val/eval.md`](results/eval_val/eval.md)、[`results/eval_val_iou75/eval.md`](results/eval_val_iou75/eval.md)）；同时扩充数据与旋转增强已把早期 8/9 类混淆问题解决（验证集 6: 95/95、9: 113/113，测试集 6: 114/114、9: 98/98）。

**数字贴边 5→1 错分的改进（训练集定向补充 + 两阶段微调）**：初版最终测试的 3 个错分全部是 `test_01_0084–0086` 同一张左边缘大倾角 5→1（旧报告与案例图存档于 [`results/before_digit_edge_fix/`](results/before_digit_edge_fix/)）。不改动 val/test，追加 8 个同类训练来源（`train_31–train_38`）并微调后：`0084`、`0086` 已正确，**5→1 错分完全消失**；仅剩 1 个 `test_01_0085` 的 `5→2`（置信度 0.568，定位 IoU 0.9312）；测试集正确数 1089→1091（共 1092 GT），错分 3→1、漏检保持 0，标准指标 P 0.9986→0.9994、R 0.9969→0.9980，mAP50-95 0.9909→0.9883（略降 0.0026，仍 >0.988）。**以上均为 640 推理结果**；640 下残留 1 个 `5→2` 错例（历史案例图存档 [`results/before_imgsz800/eval_test/error_cases/misclassified_test_01_0085.jpg`](results/before_imgsz800/eval_test/error_cases/misclassified_test_01_0085.jpg)），将最终推理输入提高到 800 后该错例被正确识别为 5（见 4.5），保留了真实错误记录与修复前后对照。

### 4.5 最终测试集结果（最终推理配置 imgsz=800 + FP16 视频；迭代改进后；独立基线见 4.4）

> 注意：本节是使用测试错例信息做定向难例微调（640 权重）并将推理输入提高到 800 后的**迭代再评估**；严格的一次性独立测试基线为 4.4 节给出的改进前 640 结果（P 0.9986 / R 0.9969 / mAP50 0.9940 / mAP50-95 0.9909；操作点 1089/1092、3 个 5→1 错分、3 FP，存档 `results/before_digit_edge_fix/`）。640 最终权重测试结果（P 0.9994 / R 0.9980 / mAP50-95 0.9883，1091/1092、1 个 5→2 错分 + 1 FP）存档于 [`results/before_imgsz800/`](results/before_imgsz800/)。各阶段结果均真实保留。

测试命令（最终推理配置 800；标准指标为 FP32）：

```bash
python scripts/run_val.py --model weights/best.pt --split test --imgsz 800 \
  --project "$PWD/runs/val" --name final_test --out results/test_val_result.json
python scripts/evaluate_detection.py --model weights/best.pt --split test --imgsz 800 \
  --conf 0.25 --iou-match 0.5 --nms-iou 0.6 --out-dir results/eval_test
```

**标准指标**（Ultralytics FP32，imgsz=800，conf=0.001，NMS IoU=0.7，718 张图/1092 框）：

| Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|
| 0.9992 | 0.9991 | 0.9950 | 0.9870 |

逐类 mAP50-95（0–9）：`0.9909, 0.9789, 0.9825, 0.9943, 0.9894, 0.9851, 0.9841, 0.9907, 0.9922, 0.9818`；完整结果 [`results/test_val_result.json`](results/test_val_result.json)，PR/混淆矩阵图在 `runs/val/final_test/`。

**操作点逐类统计**（imgsz=800，conf=0.25，IoU 匹配≥0.5，NMS IoU=0.6，class-agnostic NMS）：

| 数字 | GT | 正确 | 错分类 | 漏检 | 误检(FP) | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 105 | 105 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 1 | 125 | 125 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 2 | 130 | 130 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 3 | 103 | 103 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 4 | 105 | 105 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 5 | 95 | 95 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 6 | 114 | 114 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 7 | 107 | 107 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 8 | 110 | 110 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| 9 | 98 | 98 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| **合计** | **1092** | **1092** | **0** | **0** | **0** | **1.0000** | **1.0000** | **1.0000** |

- 定位召回（类别无关 IoU≥0.5）：1092/1092 = 1.0000；
- 易混淆分析：**0–9 全部 100% 正确，无错分、无漏检、无误检；6 与 9 无混淆**；
- 多数字同框：351 张图、725 个 GT，正确 725/725；
- 按水况：clear 201/201、training 518/518、overcast 277/277、green 96/96 全部正确；
- **FP16 复核**：`evaluate_detection.py --imgsz 800 --half`（推理视频实际使用配置）在 val 992/992、test 1092/1092 同样 0 错分/0 漏检/0 FP，与 FP32 操作点一致；标准指标表仍按 FP32 报告；
- 与 640 最终权重对比：val mAP50-95 0.9894→**0.9910**；test 标准指标 P 0.9994→0.9992、R 0.9980→**0.9991**、mAP50-95 0.9883→0.9870，操作点 1091/1092（1 个 `5→2` + 1 FP）→**1092/1092（0 错分/0 漏检/0 FP）**；640 配置完整报告与错误案例存档 [`results/before_imgsz800/`](results/before_imgsz800/)；
- 混淆矩阵：[`results/eval_test/confusion_matrix.png`](results/eval_test/confusion_matrix.png)、计数 [`confusion_matrix_counts.csv`](results/eval_test/confusion_matrix_counts.csv)；完整报告 [`results/eval_test/eval.md`](results/eval_test/eval.md)，错误目录 [`results/eval_test/error_catalog.json`](results/eval_test/error_catalog.json)（三类均为空）。

**测试集典型错误案例与历史记录**：最终 800 配置下 test 无错分/漏检/误检；历史 640 配置唯一错分 `test_01_0085.jpg`（GT=5 被预测为 2，conf 0.5681，IoU 0.9312，框宽 71.4 px）在 800 下被正确识别为 5，其案例图存档于 [`results/before_imgsz800/eval_test/error_cases/misclassified_test_01_0085.jpg`](results/before_imgsz800/eval_test/error_cases/misclassified_test_01_0085.jpg)；更早初版 3 个 `5→1` 错误（`test_01_0084–0086`）及报告存档于 [`results/before_digit_edge_fix/`](results/before_digit_edge_fix/)。所有真实错误记录均保留，未删除。

---

## 5. 完整推理视频

### 5.1 未参与训练的新素材

[`scripts/record_demo.py`](scripts/record_demo.py) 从网站重新录制 4 段独立会话（号牌顺序与数据集中 50 个来源均不同，配置见 `data/meta/demo_sources.json`），保存为 `data/raw_videos/demo_01..04.webm`：

| 片段 | 水况 | 轨迹 | 号牌顺序（沿绳） | 帧数 |
|---|---|---|---|---:|
| demo_01 | training 青绿 | A 全程扫过 | 1378450962 | 1004 |
| demo_02 | overcast 弱光 | A 反向扫过 | 8740216953 | 1009 |
| demo_03 | clear 清水 | B 高空多数字 | 6320179845 | 930 |
| demo_04 | green 浑浊 | C 低空大特写 | 1436985702 | 844 |

### 5.2 推理命令

```bash
python scripts/infer_video.py --model weights/best.pt \
  --conf 0.25 --iou 0.6 --imgsz 800 --half --fps 22 --batch 8 \
  --border-margin 2 --border-conf 1.01 --crf 23 \
  --out results/inference_video.mp4 \
  --report results/inference_video_report.json \
  --samples-dir results/inference_samples
```

- 输出：`results/inference_video.mp4`（1280×720，H.264/yuv420p，22fps，3787 帧，172.1 s，39.4 MB，浏览器可直接播放）；画面显示检测框、数字类别与置信度，并在左上角显示来源/水况/帧号。
- 推理使用与 4.5 节最终测试相同的 `conf=0.25, NMS IoU=0.6, imgsz=800, agnostic_nms=True`，并开启 FP16（`--half`、batch=8）加速：模型推理实测约 3.82 ms/图（640 FP32 为 3.38 ms/图），全视频端到端处理实测约 41 s，远快于 172 s 的成片时长。
- 推理阶段边界过滤触边截断框 578 个（`--border-margin 2 --border-conf 1.01`），完整素材全部帧均参与推理输出，未剪辑/跳帧；报告 [`results/inference_video_report.json`](results/inference_video_report.json) 记录 `imgsz=800, half=true, batch=8`。

### 5.3 检查、改进与覆盖统计

**检查发现与改进**：
1. 首版推理视频（无边缘过滤）发现 4 处短暂错检/误检，全部发生在号牌刚进入/离开画面、被边界截断的帧（demo_02 数字 5 被短暂判为 6/4、边缘框判为 2；demo_03 末尾数字 5 被截断时判为 7）。随后加入**边界过滤**：凡检测框触及画面边缘即不绘制（`--border-margin 2 --border-conf 1.01`），接受完整号牌在画面中时的检测，截断号牌留给下一帧完整时展示。
2. 换用贴边难例微调后的最终权重并重新生成视频后，检查发现 demo_02 左边缘被截断卡片出现高置信短暂 `5`/`2` 轨迹；收紧为“触边框全部过滤”后移除。最终 4 段视频（800 + FP16 重新生成后）按时间排序的轨迹与预期号牌顺序一致（仅 2 处同一号牌被 IoU 跟踪阈值拆成两条：demo_01 的 1、demo_02 的 3，不是错检）：

- demo_01 轨迹：`1,1,3,7,8,4,5,0,9,6,2`（预期 `1,3,7,8,4,5,0,9,6,2`）
- demo_02 轨迹：`3,3,5,6,1,2,0,4,7,8`（预期反向 `3,5,9,6,1,2,0,4,7,8`；数字 9 在该段拍摄时紧贴左边缘，按边界规则被过滤，未计入该段轨迹）
- demo_03 轨迹：`6,3,2,0,1,7,9,8,4,5`（预期 `6,3,2,0,1,7,9,8,4,5`）
- demo_04 轨迹：`1,4,3,6,9,8,5,7,0,2`（预期 `1,4,3,6,9,8,5,7,0,2`）

**覆盖统计**（[`results/inference_video_report.json`](results/inference_video_report.json)，800 + FP16 最终视频）：总 3787 帧、**4329 个检测**、**1325 帧多数字同框（35.0%）**；`all_digits_ge3_distinct_appearances = true`。数字 0–8 均出现在 4/4 个片段，数字 9 出现在 3/4 个片段（demo_02 因贴近左边缘被边界规则过滤）；每个数字拥有 3–5 条独立轨迹、框宽覆盖 **32.0–243.2 px**（数字 2、7 为 small+large 两档，其余全部覆盖 small/medium/large 三档），满足“展示 0–9 全部数字、每个数字至少 3 个不同画面/位置/大小样例”。代表性截图：[`docs/inference_video_samples.jpg`](docs/inference_video_samples.jpg)（已按 800 视频重生成），轨迹第 5 帧样例保存在 `results/inference_samples/`（41 张）。

---

## 6. 选做任务——门框识别、测距与方位角（增强 + 四角点 PnP + 轨迹恢复版）

完整内容见 [`optional_gate/README.md`](optional_gate/README.md) 与相机参数说明 [`optional_gate/CAMERA_PARAMS.md`](optional_gate/CAMERA_PARAMS.md)，要点：

- **相机内参**（由网站 `world.js` / `rov.js` 源码推出，理想针孔无畸变）：`fx = fy = 640/tan(40°) = 762.722 px`，`cx=640, cy=360`，水平 FOV 80°、垂直 FOV 50.534°；门框轴线尺寸宽 1.5 m、高 1.2 m。
- **浑浊场景改进（两轮数据 + CLAHE + 微调）**：新增 12 个通用绿色浑浊来源 + 10 个针对 `val_04` 失败构型的绿色难例斜视来源（绕门框 1，近门贴边、远门被遮挡）；数据集扩至 **3411 张 / 6767 框**（train 2920/5789、val 223/488、test 268/490，49 个来源，160 负样本、2277 多门框）；训练/验证/测试/推理统一使用 [`scripts/underwater_enhance.py`](scripts/underwater_enhance.py) 的 LAB-L CLAHE（clipLimit=2.0, 8×8）增强；检测器与 Pose 模型在难例数据上各微调 20 epochs（5.1 min + 6.35 min）。
- **斜视场景改进**：四角点 YOLO-Pose 模型（`weights/best_gate_pose.pt`）输出 bbox + 4 角点，`cv2.solvePnP(SOLVEPNP_IPPE)` + `cv2.solvePnPRefineLM` 非线性精修 + 验证集拟合的深度比例标定 ×1.004701，解出光轴深度 Z 与水平角 θ，斜视系统偏差基本消除。
- **视频端保守轨迹恢复**：推理低阈值 0.1 取候选并 IoU 跟踪，高置信（0.8）或连续 8 帧且均值≥0.5/中位≥0.45/最大≥0.55 才确认显示；低置信拖尾降级；轨迹最近 5 帧 Z/θ 中值平滑；PnP 重投影>15 px 回退 bbox 公式（31/5186 ≈0.6%）。
- **检测结果（增强版检测器）**：标准 Ultralytics val：P 0.9958 / R 1.0000 / mAP50 0.9945 / mAP50-95 0.9772（初始 0.9720/0.9261/0.9523/0.9194）；test：P 0.9999 / R 1.0000 / mAP50 0.9950 / mAP50-95 0.9950。操作点 `conf=0.55, IoU 0.5, NMS IoU 0.6, class-agnostic NMS`、贴边过滤 0.5 px：val **TP 488 / FP 1 / 漏检 0（P 0.9980, R 1.0000）**（初始漏检 45）；test **TP 490 / FP 1 / 漏检 0（P 0.9980, R 1.0000）**（初始 FP 9）。`val_04` 漏检 44 → 22 → 0。
- **测距与方位角（YOLO-Pose + PnP，conf=0.8）**：测试集检测 TP 490 / FP 5 / 漏检 0（P 0.9899, R 1.0000）；匹配 490 框、四角点平均误差 2.02 px、PnP 490/490 成功（`SOLVEPNP_IPPE` + `solvePnPRefineLM`，深度比例在 val 上拟合为 ×1.004701）。
  - 近似正对 `frontal≤8°`（n=144）：PnP 深度相对误差平均 0.35% / 中位 0.29% / P90 0.68% / 最大 1.79%，θ 平均 0.054°（中位 0.040°）；
  - 斜视 `frontal>8°`（n=346）：PnP 深度相对误差平均 0.82% / 中位 0.61% / P90 1.79% / 最大 4.21%（同批 bbox 公式平均 12.56% / 中位 9.84% / P90 26.45%），θ 平均 0.076°（bbox 公式 0.402°）；
  - 全部（n=490）：PnP 深度相对误差平均 0.69% / 中位 0.46% / P90 1.66% / 最大 4.21%，θ 平均 0.070° / 中位 0.051°；相比未精修 IPPE（平均 1.10% / 中位 0.93%、θ 0.098°）显著降低，残余误差来自角点定位。完整报告 `optional_gate/results/eval_test_pnp/gate_pnp_eval.md`、精度图 `pnp_depth_theta_accuracy.png`。
- **完整推理视频**：[`optional_gate/results/inference_video_gate.mp4`](optional_gate/results/inference_video_gate.mp4)（29.9 MB，2736 帧 / 124.4 s，5 段未参与训练新录像，含难例绿色斜视片段 demo_gate_05；画面显示增强图、门框框、4 角点、中心点、置信度、PnP 深度 Z 与水平角 θ；15 条确认轨迹、1 条低置信轨迹恢复、1676 帧多门同框、PnP 回退 31 个（0.6%）、背景假轨迹被降级抑制）。截图 [`optional_gate/results/inference_video_gate_samples.jpg`](optional_gate/results/inference_video_gate_samples.jpg)，统计 `optional_gate/results/inference_video_gate_report.json`。
- **耗时**：基础训练 11.0 + 18.3 min；难例微调 5.1 + 6.35 min；方案 1+2 实际执行（采集/增强/微调/评估/轨迹与视频重生成）约 25–30 分钟。复现命令见 `optional_gate/README.md` 第 3.2 与 4.2 节。

---

## 7. 仓库结构

```text
vision_assessment/
├── README.md
├── requirements.txt
├── .gitignore
├── data.yaml                          # 与 data/dataset/data.yaml 相同
├── data/
│   ├── dataset/{labels/{train,val,test}, data.yaml}   # 图片不入库（见 2.5）
│   └── meta/{sources.json, frames.jsonl, demo_sources.json, demo_recordings.json}
├── scripts/
│   ├── browser_helper.js              # 注入网页的确定性驾驶/投影/录像助手
│   ├── capture_dataset.py             # 采集 + 精确投影标注 + 来源划分
│   ├── dataset_report.py              # 统计、重复/格式检查、标注示例图
│   ├── record_demo.py                 # 录制 4 段未参与训练的演示录像
│   ├── run_val.py                     # Ultralytics 标准验证 → JSON
│   ├── benchmark_models.py            # 延迟/吞吐基准
│   ├── compare_val.py                 # 验证集对比表
│   ├── evaluate_detection.py          # 逐类 TP/错分/漏检/FP、混淆矩阵、错误案例、阈值扫描
│   └── infer_video.py                 # 完整视频推理与覆盖统计
├── weights/{best.pt, yolo26n_best.pt} # 最终模型 / 对比模型
├── runs/
│   ├── compare/{yolo26n_640,yolo26s_640,yolo26s_640_ft,yolo26s_640_ft_refine}/  # 配置、csv/png 曲线、混淆矩阵（权重被 ignore）
│   ├── val/final_test/, val/final_val/ # 最终 800 测试/验证 PR/混淆矩阵图
│   └── logs/*_summary.log             # 训练摘要日志
├── optional_gate/                     # 选做任务：门框识别/测距/方位角（见 optional_gate/README.md）
├── results/
│   ├── dataset_stats.{md,json,csv}
│   ├── comparison_val.md, benchmark.json
│   ├── val_threshold_sweep/, eval_val/, eval_val_iou75/
│   ├── val_error_case_before_fix/
│   ├── test_val_result.json, val_val_result.json, eval_test/  # 最终 800 测试/验证结果
│   ├── before_imgsz800/                    # 640 推理配置的最终测试结果、报告与 1 个 5→2 错例存档
│   ├── before_digit_edge_fix/              # 贴边难例微调前的旧测试报告与 3 张 5→1 错误图存档
│   ├── inference_video.mp4, inference_video_report.json, inference_samples/  # 800 + FP16 最终视频
└── docs/
    ├── label_examples/*.jpg
    └── inference_video_samples.jpg
```

## 8. 一键复现流程

```bash
source ~/yolo-env/bin/activate
# 1) 数据（约 2 min；输出到 data/dataset，标签与图片一一对应）
# 当前 capture_dataset.py 全量采集包含 50 个来源（约 3 分钟）；对已有旧 42 来源数据可用 --append-extra 只追加 8 个贴边难例来源
python scripts/capture_dataset.py
python scripts/dataset_report.py
# 2) 训练（二选一或都跑；命令见 3.2 节）
# 3) 验证对比与阈值扫描
python scripts/run_val.py --model weights/yolo26n_best.pt --split val --project "$PWD/runs/val" --name yolo26n_val --out runs/compare/yolo26n_640/val_result.json
# 单变量对比用初始（微调前）yolo26s 权重（第 2 步训练输出）；最终微调权重单独评估
python scripts/run_val.py --model runs/compare/yolo26s_640/weights/best.pt --split val --project "$PWD/runs/val" --name yolo26s_pre_ft_val --out runs/compare/yolo26s_640/val_result.json
python scripts/run_val.py --model weights/best.pt --split val --project "$PWD/runs/val" --name yolo26s_val --out runs/compare/yolo26s_640_ft_refine/val_result.json
python scripts/benchmark_models.py --models yolo26n_640=weights/yolo26n_best.pt yolo26s_640=weights/best.pt --out results/benchmark.json
python scripts/compare_val.py --runs yolo26n_640=runs/compare/yolo26n_640 yolo26s_640=runs/compare/yolo26s_640 --out results/comparison_val.md
# 最终 800 推理配置的 val 评估（FP32 指标；+ --half 可复核 FP16 操作点）
python scripts/run_val.py --model weights/best.pt --split val --imgsz 800 --project "$PWD/runs/val" --name final_val --out results/val_val_result.json
python scripts/evaluate_detection.py --model weights/best.pt --split val --imgsz 800 --conf 0.25 --iou-match 0.5 --nms-iou 0.6 --out-dir results/eval_val
python scripts/evaluate_detection.py --model weights/best.pt --split val --imgsz 800 --conf 0.25 --iou-match 0.75 --nms-iou 0.6 --out-dir results/eval_val_iou75
python scripts/evaluate_detection.py --model weights/best.pt --split val --imgsz 800 --conf 0.05 --sweep 0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5 --iou-match 0.5 --out-dir results/val_threshold_sweep --no-errors
# 4) 最终测试复评（最终配置 imgsz=800；初版独立基线存档在 results/before_digit_edge_fix/，640 配置存档在 results/before_imgsz800/）
python scripts/run_val.py --model weights/best.pt --split test --imgsz 800 --project "$PWD/runs/val" --name final_test --out results/test_val_result.json
python scripts/evaluate_detection.py --model weights/best.pt --split test --imgsz 800 --conf 0.25 --iou-match 0.5 --nms-iou 0.6 --out-dir results/eval_test
# 5) 推理视频（需先有 data/raw_videos/demo_01..04.webm：python scripts/record_demo.py）
python scripts/infer_video.py --model weights/best.pt --conf 0.25 --iou 0.6 --imgsz 800 --half --fps 22 --batch 8 --border-margin 2 --border-conf 1.01 --crf 23 --out results/inference_video.mp4 --report results/inference_video_report.json --samples-dir results/inference_samples
```

> 仓库地址：<https://github.com/promissory-note/hte-final-homework-for-submersibles>（`main` 分支）。`weights/best.pt`、`weights/yolo26n_best.pt`、`optional_gate/weights/best_gate.pt`、两段完整推理视频（`results/inference_video.mp4`、`optional_gate/results/inference_video_gate.mp4`）均已入库；数据集图片与原始录像不入库，按 2.5 节与 `optional_gate/README.md` 的放置/生成说明即可复现。
