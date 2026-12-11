# 自建数据集 YOLO 目标检测全流程实践

基于自拍桌面多物体视频，完成 **视频采集 → 抽帧清洗 → YOLO 标注与分组划分 → YOLO11n 微调与评估 → 未见视频推理与误差分析** 全流程，并在 [`bash/train.sh`](bash/train.sh) 中完成 YOLO 训练与日志排查常用 Bash 命令的逐行中文注释练习。

## 仓库目录结构

```text
vision-yolo/
├── README.md                        # 项目说明、实验配置、指标与误差分析
├── .gitignore                       # Git 忽略规则（排除缓存、虚拟环境、大视频与密钥）
├── requirements.txt                 # Python 依赖清单
├── scripts/
│   ├── extract_frames.py            # 按固定时间/帧间隔抽帧，自动转正手机竖屏 MOV
│   ├── split_dataset.py             # 按视频来源严格分组划分 train/val/test 并生成 data.yaml
│   ├── visualize_labels.py          # 随机抽样绘制 YOLO 标注示例拼图
│   ├── train.py                     # YOLO11n 模型训练脚本
│   ├── evaluate.py                  # 独立 test 集评估并导出指标 JSON / 表格
│   └── infer_video.py               # 未见测试视频推理与关键帧截图导出
├── dataset/
│   ├── images/{train,val,test}/     # 95 张有效清洗图片（videoXX_XXXXXX.jpg）
│   ├── labels/{train,val,test}/     # 95 个一一对应的 YOLO 归一化标签文件
│   └── data.yaml                    # 数据集路径与类别配置
├── runs/
│   ├── annotation_samples.png       # 标注示例拼图
│   └── detect/
│       ├── train/                   # 最优权重 best.pt、last.pt、results.png、混淆矩阵等
│       ├── test_eval/               # 独立 test 集评估图表与 metrics.json
│       └── predict/                 # 预留测试视频推理结果 video04_pred.mp4 与截图
└── bash/
    └── train.sh                     # 带逐行中文注释的 Bash 练习脚本（仅阅读，勿直接运行）
```

---

## 1. 识别目标与采集概况

- **识别目标（3 类桌面常见物体）**：
  - `0: mouse`（ThinkBook 深灰色无线鼠标）
  - `1: correction_tape`（黑黄透明壳修正带）
  - `2: earbuds`（米白底紫色史迪仔图案耳机盒）
- **素材来源**：手机实拍桌面物品（4 段独立 MOV 视频，均由本人录制，未使用任何公开数据集）。拍摄过程中依次移动物品并改变机位方向、俯仰角度与环境光照。
- **抽帧与清洗策略**：使用 `scripts/extract_frames.py`（基于 `cv2.VideoCapture`，自动读取容器旋转元数据将竖屏视频转正，长边等比缩放至 `1280px`），按 **每 `0.6` 秒抽取 1 帧**（30fps 视频步长 18 帧，24fps 视频步长 14 帧），共初步抽取 **116 张**图片；随后人工剔除 **21 张**首尾静止重复帧及手臂完全遮挡目标的无效帧，最终保留 **95 张**有效图片（满足 ≥ 60 张要求），文件名严格遵循 `<视频来源>_<6位帧序号>.jpg` 格式。

| 视频编号 | 原始文件名 | 分辨率（转正后）/ FPS | 时长 / 总帧数 | 场景、角度与光照说明 | 所属集合 | 抽帧数 → 有效数 |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| `video01` | `IMG_3599.MOV` | `1280×720` / 29.99 | 18.0s / 539 | 横屏高俯拍，明亮灯光，手部依次移动三件物品 | `train` | 30 → 26 |
| `video02` | `IMG_3600.MOV` | `720×1280` / 29.99 | 21.9s / 657 | 竖屏斜俯拍，明亮灯光，含远近透视与轻微遮挡 | `train` | 37 → 29 |
| `video03` | `IMG_3601.MOV` | `720×1280` / 23.99 | 13.0s / 313 | 竖屏极端暗光（平均灰度 23.3）伴随轻微失焦 | `val` | 23 → 18 |
| `video04` | `IMG_3602.MOV` | `1280×720` / 29.99 | 15.2s / 455 | 横屏低角度侧面平移，明亮灯光，含边缘裁切 | `test` / 推理 | 26 → 22 |

---

## 2. 类别与数据集划分数量及标注示例

- **标注格式**：标准 YOLO 文本格式（每行 `class_id x_center y_center width height`，坐标归一化到 `[0, 1]`），结合局部分割初标与全量 95 张坐标网格逐帧核验修正完成，确保图片与 `.txt` 主名一一对应；严重被手臂/手指遮挡或完全移出画面的目标不强行标注。
- **分组划分原则**：严格按**视频来源**隔离划分 `train` / `val` / `test`，同一段视频抽出的帧绝不跨集合出现，避免相邻帧数据泄漏；三个集合均包含全部 3 个目标类别。配置文件见 [`dataset/data.yaml`](dataset/data.yaml)。

| 集合 | 视频来源 | 图片数（占比） | `mouse` 框数 | `correction_tape` 框数 | `earbuds` 框数 | 标注框合计 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `train` | `video01`, `video02` | 55 (57.9%) | 55 | 53 | 55 | 163 |
| `val` | `video03` | 18 (18.9%) | 18 | 18 | 18 | 54 |
| `test` | `video04` | 22 (23.2%) | 16 | 22 | 22 | 60 |
| **合计** | 4 段独立视频 | **95 (100%)** | **89** | **93** | **95** | **277** |

### 标注示例图

![标注示例图](runs/annotation_samples.png)

---

## 3. 环境配置、模型参数与运行命令

- **硬件环境**：CPU — Intel Xeon Platinum 8481C（无 GPU，纯 CPU 微调）
- **软件环境**：Linux / Python `3.11.2` / PyTorch `2.15.0+cpu` / Torchvision `0.29.2+cpu` / Ultralytics `8.4.234` / OpenCV `4.11.0`
- **基础模型**：`yolo11n.pt`（101 fused layers，2,597,537 params，6.4 GFLOPs）
- **核心训练参数**：`epochs=60`（`patience=30`，实际在第 56 轮早停，最优权重保存自第 26 轮，总耗时约 `0.214` 小时）、`imgsz=480`、`batch=8`、`seed=42`；针对跨明暗光照与横竖屏旋转差异，开启 `hsv_v=0.88`、`degrees=20.0`、`flipud=0.2`

```bash
# 安装依赖
pip install -r requirements.txt

# 1. 视频抽帧（固定时间间隔 0.6s，自动转正竖屏，长边限制 1280px）
python scripts/extract_frames.py --input-dir raw_videos --output-dir extracted_frames --interval-sec 0.6 --diff-thresh 1.2 --max-edge 1280

# 2. 按视频来源分组划分数据集并生成 dataset/data.yaml
python scripts/split_dataset.py \
  --images-dir cleaned_frames \
  --labels-dir extracted_labels \
  --output-dir dataset \
  --train-videos video01 video02 \
  --val-videos video03 \
  --test-videos video04 \
  --names mouse correction_tape earbuds \
  --clean

# 3. 生成标注示例拼图
python scripts/visualize_labels.py --data dataset/data.yaml --split all --rows 2 --cols 3 --seed 7 --output runs/annotation_samples.png

# 4. 训练 YOLO11n
python scripts/train.py --model yolo11n.pt --data dataset/data.yaml --epochs 60 --imgsz 480 --batch 8 --device cpu --hsv-v 0.88 --degrees 20.0 --flipud 0.2 --patience 30

# 5. 使用最优权重在独立 test 集（video04）上评估
python scripts/evaluate.py --weights runs/detect/train/weights/best.pt --data dataset/data.yaml --imgsz 480 --batch 8 --device cpu

# 6. 对预留未参与训练的新视频（video04 / IMG_3602.MOV）运行推理
python scripts/infer_video.py --weights runs/detect/train/weights/best.pt --source raw_videos/video04.MOV --imgsz 480 --conf 0.25 --max-edge 1280 --save-samples 6
```

---

## 4. 训练曲线与测试集指标

### 训练损失与验证曲线

训练损失（`box_loss`、`cls_loss`、`dfl_loss`）在整个训练过程中平稳下降；由于验证集 `video03` 为未在训练中出现的极端暗光失焦视频，验证指标波动较大，早停机制（`patience=30`）在第 56 轮停止训练并保留第 26 轮权重作为 `best.pt`。

![训练曲线](runs/detect/train/results.png)

### 独立测试集（`test` / `video04`，22 张 / 60 个目标）评估指标

使用官方早停选出的最优权重 **`best.pt`（Epoch 26）** 评估结果（完整 JSON 见 [`runs/detect/test_eval/metrics.json`](runs/detect/test_eval/metrics.json)）：

| 类别 | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | 22 | 60 | **0.7151** | **0.7350** | **0.8322** | **0.3582** |
| `mouse` | 16 | 16 | 0.6405 | 0.7801 | 0.7360 | 0.1703 |
| `correction_tape` | 22 | 22 | 0.5048 | 0.9545 | 0.9235 | 0.5436 |
| `earbuds` | 22 | 22 | 1.0000 | 0.4702 | 0.8372 | 0.3608 |

![测试集混淆矩阵](runs/detect/test_eval/confusion_matrix.png)

> **跨权重与暗光对照参考（辅助诊断）**：
> - `best.pt` 在极端暗光失焦验证集 `val`（`video03`，18 张 / 54 个目标）上的指标为：`Precision=0.4304`、`Recall=0.4259`、`mAP50=0.3835`、`mAP50-95=0.1721`（其中 `mouse` `mAP50=0.5747`，`correction_tape` `0.4052`，`earbuds` `0.1707`）。
> - 同一次训练的第 56 轮权重 **`last.pt`** 在独立亮光测试集 `test`（`video04`）上指标进一步上升至 `Precision=0.8300`、`Recall=0.9223`、`mAP50=0.9095`、`mAP50-95=0.4033`（`mouse` `0.7945`、`correction_tape` `0.9525`、`earbuds` `0.9815` 且召回率达 `1.0000`），说明模型在亮光场景下并未过拟合，只是受暗光验证集域偏移影响提前锁定了 `best.pt`。

---

## 5. 新视频推理展示与误差分析

- **推理视频**：`video04.MOV`（原始文件 `IMG_3602.MOV`，未参与训练与验证；`1280×720 @ 29.99fps`，共 455 帧）
- **使用权重与阈值**：`runs/detect/train/weights/best.pt`，`imgsz=480`，`conf=0.25`
- **结果视频**：[`runs/detect/predict/video04_pred.mp4`](runs/detect/predict/video04_pred.mp4)（H.264 编码，含检测框、类别名与置信度）
- **推理统计**（见 [`runs/detect/predict/video04_stats.json`](runs/detect/predict/video04_stats.json)）：455 / 455 帧检出目标（100.0%），平均置信度 `0.5524`，单帧纯 CPU 推理耗时约 `31.5–34.1ms`（≈ 29–32 FPS）。

### 推理关键帧截图

![新视频推理关键帧](runs/detect/predict/inference_samples.png)

### 误差分析与改进方向

1. **主要问题**：
   - **视角变化导致的类别混淆**：从测试集混淆矩阵与首帧截图（`video04_pred_000000.jpg`）可见，共有 9 个 `earbuds` 实例被误判为 `correction_tape`（如低角度侧面拍扁后的耳机盒被判为 `correction_tape 0.60`），同时 `earbuds` 召回率偏低（`0.4702`）；这是因为训练集只有高俯拍与斜俯拍两个视角，缺少低角度侧面样本。
   - **背景纹理与阴影误检**：在 `conf=0.25` 下，测试视频左上角的格子被单/笔记本边缘和桌面暗影偶发误检为 `correction_tape`（如 `000272` 的 `0.28`、`000363` 的 `0.35`）或 `mouse`（如 `000363` 左下角暗影 `0.56`），原因是两段训练视频几乎均为单一纯白桌面，缺少复杂背景负样本。
   - **边缘裁切与框偏移**：当目标被镜头平移切掉大半或靠近手部时（如 `000090` 顶部边缘的鼠标）会出现漏检；`mouse` 在低角度侧面下的高宽比与俯拍差异大，导致其 `mAP50-95`（`0.1703`）明显低于 `mAP50`（`0.7360`）。
   - **暗光失焦域偏移**：验证集 `video03` 极暗且模糊，使 `best.pt` 在第 26 轮即停止更新，未能充分保留后期对亮光细节的判别力（`last.pt` 测试集 `mAP50` 达到 `0.9095` 即印证了这一点）。
2. **优先改进计划**：
   - **补采多样性样本**：在训练集中补充低角度侧面、中等/暗光环境（保持清晰对焦）以及非纯白复杂桌面背景的短视频，并加入少量不含目标的纯背景负样本帧以压低误检。
   - **优化训练与验证策略**：在保证按视频分组隔离的前提下，将明暗场景均衡覆盖到 `train`/`val` 中；配合适当提高推理置信度阈值（如 `conf=0.40–0.45`）并尝试 `imgsz=640` 或稍大模型 `yolo11s.pt`，可显著减少低置信度误检并提升 `mAP50-95`。

---

## 6. Bash 实战命令注释练习

完整逐行中文注释见 [`bash/train.sh`](bash/train.sh)，覆盖路径与查找、文件操作、脚本权限与日志重定向、进程查询与终止全部 16 条命令。该文件仅供阅读与注释提交，**请勿直接运行整个脚本**。
