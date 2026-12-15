# 建筑垃圾智能分选处理系统（Python）

> 多级筛分 + 智能机器人分选 · 建筑垃圾图像数据集 · 两阶段深度学习视觉检测 · 稳态质量流工艺仿真

本项目是一个可以直接运行的 Python 系统，把"**机器视觉识别 + 智能机器人分选**"接到"**多级筛分 + 磁选 + 风选 + 破碎**"的建筑垃圾处理工艺线上：

1. **图像数据集**：程序化生成带标注的输送带图像数据集（木材、塑料、纸板、石膏板、砖砼 5 类，train 400 / val 80 / test 80 张），同时输出 YOLO txt 与 COCO 风格 JSON；也支持导入真实 YOLO 标注数据。
2. **视觉检测模型（两阶段，纯 PyTorch，无 torchvision/预训练依赖）**：
   - 第一阶段 **FCOS-Lite 定位器**（约 0.54M 参数）：无锚框、单前景类，只回答"哪里是物料"，在 320×320 输入上从零训练；
   - 第二阶段 **CropClassifier 裁剪分类器**（约 0.17M 参数）：把检测框内的**原图分辨率**裁剪区缩放到 64×64，用 6 层小卷积网络判定 5 类材质；最终分数 = 前景分数 × 分类概率。两阶段把"定位"和"细粒度材质识别"解耦，分类器能看清木纹、瓦楞压痕、护面纸、砖孔等纹理，小样本 CPU 训练也能得到高分类准确率。
3. **机器人分选**：对最终检测框做前景分割与距离变换得到**抓取点**，估算单件质量/价值并标记异常（超大件、细长缠绕、低置信度、重叠），按"塑料 > 木材 > 纸板 > 石膏板"的优先级和皮带位置生成**抓取动作序列**。
4. **工艺仿真**：一级筛分（450 mm）→ 筛上粗碎 / 筛中（250–450 mm）机器人分选 / 筛下二级筛分（60 mm）→ 磁选 → 风选 → 细碎，做全线质量流平衡，计算产品产量、组成、回收率与参考收益。**机器人对各类物料的抓取成功率直接取自视觉模型在测试集上的分类别召回率**。
5. **交付物**：可上传图像的 FastAPI 服务、自包含 HTML 运行看板、Markdown 运行报告、PR 曲线 / 训练曲线 / 质量流图表、19 项单元测试。

> 说明：仓库中的 400/80/80 图像数据集是**程序化合成数据**（不是真实产线采集），用于打通"数据 → 训练 → 评估 → 工艺仿真 → 看板"全链路；价格、密度、单件质量为演示用工程估算。接入真实产线时请按文末"接入真实数据"替换并重新训练与标定。

---

## 一、运行结果（本机实测，CPU）

| 项目 | 结果 |
|---|---|
| 图像数据集 | train 400 / val 80 / test 80 张，448×448，三个 split 合计 4530 个标注框 |
| 定位器 | FCOS-Lite 单前景类，0.537M 参数，输入 320×320，CPU 从零训练 12 轮 |
| 分类器 | CropClassifier，0.173M 参数，64×64 裁剪输入，val 准确率 **0.880** |
| 测试集 mAP@0.5 | **0.762** |
| 工作点（conf=0.35） | Precision **0.8907** / Recall **0.6738** / F1 **0.7672** |
| CPU 推理速度 | 约 81–87 FPS（测试集 80 张、8 图/批、全部 CPU 线程，含分类与重分类；随机器负载波动，单张在线检测低于该值） |
| 入料规模 | 50 t/h |
| 再生骨料 | **30.79 t/h**（占入料 61.6%），其中砖砼 87.2%、可燃物杂质 7.18%、石膏 4.32% |
| 风选轻质物（RDF 原料） | 4.30 t/h，可燃物纯度 96.8% |
| 机器人分选 | 1,973 件/h（产能利用率 82.2%），抓取物料 1.88 t/h |
| 质量平衡 | 闭合，误差 0.000001% |

逐类指标、产品表、设备负荷等完整结果见 [`outputs/report.md`](outputs/report.md)，图形化看板见 [`outputs/dashboard.html`](outputs/dashboard.html)。

---

## 二、快速开始

环境：Python 3.10+（本机 Python 3.14.6，仅 CPU）。

```bash
pip install -r requirements.txt

# 一键：生成数据 → 训练定位器+分类器 → 评估 → 在线演示 → 工艺仿真 → 看板（CPU 约 13 分钟）
python -m waste_sorting.cli all

# 已有数据和权重时再次运行（跳过生成/训练，约 20 秒）
python -m waste_sorting.cli all
```

分步执行：

```bash
# 1) 生成合成图像数据集（YOLO txt + JSON 标注）
python -m waste_sorting.cli generate-data --out data/construction_waste --train 400 --val 80 --test 80 --seed 42

# 2a) 训练第一阶段定位器（单前景类，12 轮 CPU 约 9 分钟；--epochs 可调大以继续提升）
python -m waste_sorting.cli train --data-dir data/construction_waste --output outputs/models/detector.pt --epochs 12 --single-class

# 2b) 训练第二阶段裁剪分类器（CPU 约 2–3 分钟）
python -m waste_sorting.cli train-classifier --data-dir data/construction_waste --output outputs/models/classifier.pt --epochs 12

# 3) 在测试集上评估（自动加载同目录 classifier.pt），输出 AP/P/R/F1 与 PR 曲线
python -m waste_sorting.cli evaluate --checkpoint outputs/models/detector.pt --data-dir data/construction_waste --conf-thresh 0.35

# 4) 机器人在线演示：检测 → 抓取点 → 抓取顺序（测试图像 + 标注图 + 拼图）
python -m waste_sorting.cli demo --num-images 6 --capacity 2400 --horizon 8

# 5) 工艺仿真 + 报告 + 看板（自动读取上一步的视觉召回率）
python -m waste_sorting.cli simulate --feed-tph 50

# 6) 启动 Web 服务：看板 + 上传图像检测 + 仿真参数调整
python -m waste_sorting.cli serve --port 8000
# 浏览器打开 http://127.0.0.1:8000/        （运行看板）
#           http://127.0.0.1:8000/predict   （上传图像检测与抓取调度）
#           http://127.0.0.1:8000/docs      （OpenAPI 文档）

# 单元测试
python -m unittest discover -s tests -v
```

自定义产线参数：复制一份 `PlantConfig` JSON（字段见 [`waste_sorting/config.py`](waste_sorting/config.py)），例如：

```json
{
  "feed_tph": 80.0,
  "robot_capacity_picks_per_hour": 3200.0,
  "composition": {"wood": 0.08, "plastic": 0.07, "cardboard": 0.05, "gypsum": 0.05, "brick_concrete": 0.72, "ferrous": 0.03}
}
```

```bash
python -m waste_sorting.cli simulate --config my_plant.json
```

---

## 三、系统架构与工艺路线

```
┌──────────────────────────── ① 视觉链路（两阶段）────────────────────────────┐
│ 图像数据集 ─┬─► DetectionDataset ─► FCOS-Lite 定位器（单前景类，320×320）    │
│             └─► CropDataset      ─► CropClassifier（5 类，64×64 裁剪）      │
│                                                                             │
│ 上传图像/测试图像 ─► FCOS-Lite ─► 候选框（前景分数）                        │
│                       └─► 按框裁剪原图 ─► CropClassifier ─► 类别概率        │
│                              └─► 最终分数 = 前景分数 × 分类概率             │
│                                    ├─► 前景掩膜+距离变换 ─► 抓取点 (grasp)   │
│                                    ├─► 质量/价值估算 + 异常标记             │
│                                    └─► 机器人优先级调度（抓取序列）         │
│ 测试集评估：mAP@0.5、各类别 Recall ───────────────┐                         │
└───────────────────────────────────────────────────┼─────────────────────────┘
                                                    ▼ 机器人抓取成功率
┌──────────────────────────── ② 工艺链路 ────────────────────────────────────┐
│ 入料 ─► 一级筛分(450mm)                                                    │
│   ├─ 筛上 >450mm ─► 颚式粗碎 ─► 汇入二级筛分                              │
│   ├─ 筛中 250–450mm ─► 智能分选机器人（视觉 + 并联机械手）                 │
│   │      ├─ 塑料/木材/纸板/石膏板 ─► 对应缓存货格                          │
│   │      └─ 残余料（砖砼、漏拣物）─► 细碎 ─► 再生骨料                      │
│   └─ 筛下 <250mm ─► 二级筛分(60mm)                                         │
│          ├─ 60–250mm ─► 磁选 ─► 风选 ─┬─ 轻质物 ─► RDF 原料               │
│          │                              └─ 重质物 ─► 细碎 ─► 再生骨料       │
│          └─ <60mm ─► 磁选 ─► 细骨料/粉料                                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 与需求说明的对应关系

| 说明中的能力 | 本系统实现 | 代码位置 |
|---|---|---|
| 一级筛分取 250–450 mm 筛中物给机器人 | 一级筛分按各物料粒径分布精确分流，筛中物进入机器人线；>450 mm 粗碎后汇入二级筛分 | [`process/plant.py`](waste_sorting/process/plant.py) |
| 工业相机采集 + 深度学习识别材质 | 图像数据集 → 两阶段检测（FCOS-Lite 定位 + CropClassifier 分类），输出 5 类材质、框、置信度 | [`vision/model.py`](waste_sorting/vision/model.py)、[`vision/classifier.py`](waste_sorting/vision/classifier.py) |
| 目标检测 / 分类 | FCOS 分类头 + 中心度 + NMS；裁剪分类 CNN + 分数融合 | [`vision/loss.py`](waste_sorting/vision/loss.py)、[`vision/classifier.py`](waste_sorting/vision/classifier.py) |
| 轮廓与可抓取点 | 框内前景掩膜（Otsu + 形态学 + 连通域）→ 欧氏距离变换峰值 = 抓取点 | [`vision/grasp.py`](waste_sorting/vision/grasp.py) |
| 结合大小、价值、位置确定优先级 | 类别优先级 → 估算价值 → 置信度选件；按皮带方向（x 降序）排执行时刻；节拍上限 2400 件/h | [`process/robot.py`](waste_sorting/process/robot.py) |
| 异常检测与报警 | 超大件、细长/疑似缠绕、低置信度、遮挡/边界不清、重叠/疑似重复标记；异常目标不抓取并进入报警队列 | [`vision/grasp.py`](waste_sorting/vision/grasp.py)、[`process/robot.py`](waste_sorting/process/robot.py) |
| 多级筛分 + 磁选 + 风选 + 破碎协同 | 全线质量流仿真：磁选效率、风选分离概率、破碎粉尘损失、机器人节拍约束；质量平衡闭合校核 | [`process/plant.py`](waste_sorting/process/plant.py) |
| 视觉评估反哺工艺 | 机器人对每类物料的抓取成功率 = 模型在测试集工作点下的分类别 Recall | [`vision/evaluate.py`](waste_sorting/vision/evaluate.py)、[`pipeline.py`](waste_sorting/pipeline.py) |
| 看板 / 报告 / 服务化 | 自包含 HTML 看板、Markdown 报告、FastAPI 上传检测与仿真接口 | [`web/dashboard.py`](waste_sorting/web/dashboard.py)、[`web/app.py`](waste_sorting/web/app.py) |

---

## 四、图像数据集

- 位置：`data/construction_waste/`
- 规模：train 400 / val 80 / test 80，448×448 RGB JPEG（不同 split 使用独立随机种子区间，避免场景泄漏）。
- 类别（顺序与模型、YOLO 标注一致）：

| id | name | 中文 | 类别归属 | 机器人是否抓取 | 去向 |
|---|---|---|---|---|---|
| 0 | wood | 木材 | 可燃物 | 是 | 木料仓 |
| 1 | plastic | 塑料 | 可燃物 | 是（最高优先级） | 塑料仓 |
| 2 | cardboard | 纸板 | 可燃物 | 是 | 纸板仓 |
| 3 | gypsum | 石膏板 | 石膏杂质 | 是 | 石膏仓 |
| 4 | brick_concrete | 砖砼 | 惰性骨料 | 否 | 残余料 → 骨料线 |

- 标注格式：
  - `labels/{split}/{split}_00000.txt`：YOLO 格式 `class cx cy w h`（归一化）；
  - `annotations/{split}.json`：COCO 风格，额外包含 `foreground_area`（物体前景像素面积）与 `grasp`（质心抓取点）；
  - `dataset.json`：类别、各 split 图像/目标数统计。
- 场景生成：`synthetic.py` 用 Pillow/NumPy 渲染深色橡胶输送带（护栏、污渍、碎屑、光斑、光照梯度、传感器噪声、轻微失焦），叠加随机旋转/缩放/半透明/阴影的物料实例；每类含多种子形态（木板/木块、瓶子/薄膜/压扁容器、纸箱/面单/胶带、切角石膏板+护面纸边、烧结砖/混凝土块+骨料颗粒+裂缝）。单图 5–11 个目标，允许真实重叠。
- 可视化样例：`outputs/dataset_preview.jpg`（带真值框）。

### 接入真实数据

真实数据可以是任意来源，只要转换成下面的结构（或直接用 YOLO 导入命令）：

```bash
# 每个 split 调用一次；类别顺序：0 wood, 1 plastic, 2 cardboard, 3 gypsum, 4 brick_concrete
python -m waste_sorting.cli import-yolo --images path/to/images/train --labels path/to/labels/train --split train --out data/custom
python -m waste_sorting.cli import-yolo --images path/to/images/val   --labels path/to/labels/val   --split val   --out data/custom
python -m waste_sorting.cli import-yolo --images path/to/images/test  --labels path/to/labels/test  --split test  --out data/custom

python -m waste_sorting.cli train            --data-dir data/custom --output outputs/custom/detector.pt --epochs 60 --single-class  # 真实数据建议 60–150 轮
python -m waste_sorting.cli train-classifier --data-dir data/custom --output outputs/custom/classifier.pt --epochs 20
python -m waste_sorting.cli evaluate         --data-dir data/custom --checkpoint outputs/custom/detector.pt --output outputs/custom/metrics/vision_test.json
python -m waste_sorting.cli demo             --data-dir data/custom --checkpoint outputs/custom/detector.pt --output-dir outputs/custom/demo
python -m waste_sorting.cli simulate         --data-dir data/custom --vision-metrics outputs/custom/metrics/vision_test.json --output-dir outputs/custom
```

> 真实数据上建议：按现场相机视场重新标定 `BELT_FOV_WIDTH_MM`，用称重样本标定各类单件质量，定位器训练轮数提高到 60–150 轮，并补充粉尘、运动模糊、反光、遮挡等现场数据增强。模型结构不变。

---

## 五、关键实现说明

### 1. 第一阶段：FCOS-Lite 单前景类定位器

- 主干：Conv stem（stride 4）+ 3 个残差阶段（stride 8/16/32），FPN 自顶向下融合（48 通道），共享检测头输出 1 个前景类别的 logits、边界框距离 (l, t, r, b)、中心度。
- 训练目标：Sigmoid Focal Loss（α=0.25, γ=2）+ GIoU 回归损失（权重 2）+ 中心度 BCE；按"位置落在目标框内且 max(l,t,r,b) 落在该层尺度范围"分配正样本，重叠目标取面积最小者；`--single-class` 把所有标注统一映射为前景类 0。
- 解码：前景分数 = 前景概率 × 中心度；`exp(raw)` 解码距离；候选框做贪心 NMS（IoU=0.45）。
- 优化：AdamW，lr 2e-3，1 个 epoch 线性预热 + 余弦退火到 2%，按验证损失保存最佳权重。
- 为什么拆成两阶段：在 400 张训练图、约 1200 步优化的预算下，单阶段 5 类 FCOS 的类别混淆较重——20 张测试子集消融结果为 mAP@0.5 = 0.620、Recall = 0.329（木材/纸板召回仅 0.13/0.09）；两阶段让定位器只判断"哪里是物料"，分类器用原图分辨率裁剪判定材质，同一子集上定位器仅训练 4 轮时 mAP@0.5 已达 0.738、Recall = 0.491，最终全量测试结果见第一节。

> 对比实验的单阶段 5 类 FCOS 权重与训练日志归档在 `outputs/archive/stage1_5class/`，便于核对（未参与最终流程）。

### 2. 第二阶段：CropClassifier 裁剪分类器

- 结构：6 层 3×3 卷积（宽度 24→48→72→96，stride 总下采样 32）+ 全局平均池化 + Dropout(0.15) + 全连接 5 类；约 0.17M 参数。
- 输入：检测框外扩 6% 后从**原始图像**裁剪并缩放到 64×64，ImageNet 均值方差归一化。
- 训练：交叉熵（label smoothing 0.05）+ AdamW（lr 2e-3，余弦退火，12 轮）；增强包含水平翻转、亮度/对比度/饱和度扰动，以及模拟检测框抖动的随机外扩（0–16%）、平移（±5%）与缩放（±8%），使分类器适应不完美的检测框。
- 推理：`最终分数 = 定位器前景分数 × softmax 分类概率`；低于置信度阈值的结果被过滤。
- 检查点：`outputs/models/detector.pt` 保存定位器；同目录 `classifier.pt` 保存分类器，评估/演示/服务会自动识别并加载（`vision/bundle.py`）。

### 3. 抓取点与异常标记

- 在检测框外扩 8 px 的环形区域估计皮带背景中位色，计算框内像素到背景色的 RGB 距离；
- Otsu 自适应阈值得到前景掩膜，开/闭运算去噪，保留主要连通域；
- 对掩膜做欧氏距离变换，峰值为"离轮廓最远"的稳定抓取点，并与质心做 0.6/0.4 融合；
- 异常规则：置信度 < 0.45 → 低置信度；框最长边 > 34% 视场宽（视场 1400 mm 时约 >475 mm）→ 超大件；长宽比 > 3.6 → 细长/疑似缠绕；掩膜覆盖率 < 30% → 遮挡/边界不清；检测框两两 IoU > 0.45 → 重叠/疑似重复。上述任一阻断标记都会让目标进入 `blocked` 报警列表而不抓取。
- 质量估算：`质量 = 前景面积 × (1400/图像宽)² × 特征厚度 × 密度`，用于抓取优先级价值排序与单件件数换算，属于工程估算而非称重。

### 4. 机器人调度

- 节拍：默认 2400 件/h（1.5 s/件）；一个调度窗口内可执行 `floor(窗口秒数 / 节拍周期)` 件。
- 选件：仅在机器人目标类且无阻断异常的目标中选；先按类别优先级（塑料 1 > 木材 2 > 纸板 3 > 石膏板 4），同类别按估算价值、再按置信度降序，直到节拍用尽。
- 执行顺序：假设皮带向右运行、机器人在右侧分选位，被选目标按检测框右边界 x 降序依次到达，动作时刻 = 序号 × 节拍周期。
- 未选中的目标进入 `unpicked`，与砖砼、铁磁性金属等 `residual` 一起进入后端骨料线；被选中的目标按类别进入塑料/木料/纸板/石膏缓存货格。

### 5. 工艺质量流模型

稳态质量流（t/h），所有物料按类别逐项守恒：

| 环节 | 规则 |
|---|---|
| 一级筛分（450 mm） | 各物料按自身粒径分布 `[>450, 250–450, 60–250, <60]` 分成筛上、筛中（去机器人）、筛下 |
| 颚式粗碎（>450 mm） | 粉尘损失 `crush_primary_dust`=1%；破碎产物按比例 25% 进入 <60 mm、75% 进入 60–250 mm 汇入二级筛分（简化认为粗碎后全部 <250 mm） |
| 二级筛分（60 mm） | 分成 60–250 mm 与 <60 mm 两股 |
| 磁选（两处） | 对经过的铁磁性金属按 `magnet_efficiency`=95% 回收，其余留在主物流 |
| 风选（60–250 mm 线） | 各物料按 `air_light_recovery` 概率进入轻质流：木材 78% / 塑料 62% / 纸板 82% / 石膏 4% / 砖砼 0.5% / 铁 0%；其余进入重质流 |
| 机器人线（250–450 mm） | 目标件数 = 物料质量流量 ÷ 单件特征质量；按优先级分配 2400 件/h 节拍；各类别抓取量 = min(件数 × 视觉召回率, 剩余节拍)；未抓到部分 + 砖砼 + 铁进入残余料 |
| 细碎（风选重质物 & 机器人残余料） | 粉尘损失 `crusher_dust`=2%，其余成为再生骨料 |

默认入料 50 t/h：木材 8%、塑料 7%、纸板 5%、石膏板 5%、砖砼 72%、铁磁性金属 3%。视觉模型的分类别 Recall 通过 `with_robot_recall` 注入 `PlantConfig.robot_recall`，所以模型对某类物料识别得越准，机器人能抓到的比例越高，骨料中该杂质越少、回收料越多。

---

## 六、目录结构

```
.
├─ README.md
├─ requirements.txt
├─ waste_sorting/
│  ├─ config.py                 # 物料字典、PlantConfig、质量/尺寸标定
│  ├─ pipeline.py               # 一键流水线、仿真+报告编排
│  ├─ reporting.py              # Markdown 报告
│  ├─ plotting.py               # PR/训练/工艺图表（统一色板与中文字体）
│  ├─ demo.py                   # 检测→抓取点→调度→标注出图
│  ├─ cli.py                    # 命令行入口
│  ├─ data/
│  │  ├─ synthetic.py           # 合成图像数据集生成器
│  │  ├─ dataset.py             # DetectionDataset / collate / 预处理
│  │  └─ yolo.py                # 真实 YOLO 标注数据导入
│  ├─ vision/
│  │  ├─ model.py               # FCOS-Lite 定位网络
│  │  ├─ loss.py                # Focal + GIoU + Centerness
│  │  ├─ box_ops.py             # IoU / GIoU / NMS
│  │  ├─ postprocess.py         # 解码与 NMS
│  │  ├─ classifier.py          # CropClassifier 裁剪分类器（训练/推理）
│  │  ├─ bundle.py              # 定位器+分类器打包加载
│  │  ├─ predict.py             # 统一推理接口（两阶段/单阶段兼容）
│  │  ├─ train.py               # 定位器训练与检查点
│  │  ├─ evaluate.py            # AP@0.5 / PR / 工作点指标
│  │  ├─ grasp.py               # 抓取点、异常标记
│  │  └─ visualize.py           # 检测/真值/抓取序列可视化
│  ├─ process/
│  │  ├─ plant.py               # 多级筛分 + 磁选 + 风选 + 机器人质量流仿真
│  │  └─ robot.py               # 机器人优先级调度
│  └─ web/
│     ├─ dashboard.py           # 自包含 HTML 看板
│     └─ app.py                 # FastAPI 服务
├─ tests/test_system.py         # 19 项单元测试
├─ data/construction_waste/     # 合成图像数据集（生成）
└─ outputs/                     # 模型、指标、图表、演示图、报告、看板（生成）
```

`outputs/` 主要产物：

| 文件 | 内容 |
|---|---|
| `outputs/dashboard.html` | 自包含运行看板（图片 Base64 内嵌） |
| `outputs/report.md` | Markdown 运行报告 |
| `outputs/models/detector.pt` | 第一阶段定位器最佳权重与配置 |
| `outputs/models/classifier.pt` | 第二阶段裁剪分类器最佳权重 |
| `outputs/models/detector_history.json` / `classifier_history.json` | 训练历史 |
| `outputs/metrics/vision_test.json` | 测试集指标（AP/PR/P/R/F1/分类别召回率） |
| `outputs/figures/pr_curves.png` | 测试集 PR 曲线 |
| `outputs/figures/training_history.png` | 定位器训练/验证损失曲线 |
| `outputs/figures/plant_outputs.png` | 产品产量与组成 |
| `outputs/demo/demo_sheet.jpg` 及单图 | 机器人抓取顺序标注图 |
| `outputs/plant_report.json` | 工艺仿真完整结果 |

---

## 七、Web 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 运行看板（`outputs/dashboard.html`） |
| GET | `/predict` | 图像上传检测与机器人抓取调度页面 |
| GET | `/api/health` | 健康检查（含权重文件是否存在） |
| GET | `/api/metrics/vision` | 视觉评估指标 JSON |
| GET | `/api/plant` | 工艺仿真报告 JSON |
| GET | `/api/dataset` | 数据集元数据 |
| POST | `/api/predict` | 表单：`file`（图像）、`conf_thresh`、`capacity`、`horizon`；返回检测、抓取序列与 Base64 标注图 |
| POST | `/api/simulate` | JSON：`feed_tph`、`robot_capacity_picks_per_hour`、`use_vision_recall`、`composition`、`robot_recall`；返回重新仿真的 KPI/产品/设备结果 |

示例：

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -F "file=@data/construction_waste/images/test/test_00000.jpg" \
  -F "conf_thresh=0.35" -F "capacity=2400" -F "horizon=8"

curl -X POST http://127.0.0.1:8000/api/simulate \
  -H "Content-Type: application/json" \
  -d '{"feed_tph": 80, "robot_capacity_picks_per_hour": 3200}'
```

---

## 八、测试

```bash
python -m unittest discover -s tests -v
```

覆盖：数据生成与标注合法性、数据集加载、YOLO 导入、FCOS 前向/损失/反向/解码、NMS 与 GIoU、检查点保存加载、裁剪分类器前向/分类/重分类与训练冒烟、质量平衡闭合、筛分/机器人节拍/召回率影响、机器人优先级与阻断规则、抓取点估计、FastAPI 健康检查/仿真/上传预测接口。

---

## 九、局限与后续演进

**当前局限**

- 合成图像较真实产线干净、规则，模型迁移到真实照片会有域差距；真实数据需重新训练与调参。
- 抓取点是 2D 图像估计，未考虑物料厚度、重心、夹爪尺寸与机械臂运动学/碰撞；真实控制需接入标定与轨迹规划。
- 工艺模型为稳态质量流，未模拟动态停留时间、设备堵塞、皮带速度与机器人节拍的时域耦合，也未包含湿选、涡电流分选、除尘风量等环节；机器人抓取成功率直接使用测试集工作点召回率，未额外扣除异常阻断（超大件、细长缠绕、低置信度等）造成的漏拣。
- 破碎产物粒径按固定比例简化；未考虑筛分效率（错配）与物料含水率。
- 分类器默认仅使用单一检测框裁剪，重遮挡目标依赖框质量；价格为演示值，未做成本（电耗、人工、折旧、处置费）核算。

**与说明中"大模型进一步赋能"的衔接点**

- `vision/predict.py`、`vision/classifier.py` 是统一推理接口：可将定位/分类替换为开放词汇检测/分割模型（如 Grounding DINO + SAM 类方案）或视觉大模型，实现"优先抓取所有塑料包装物"这类自然语言规则；只要保持 `class/box/score/grasp` 输出结构，机器人调度与工艺仿真可直接复用。
- 数据集可先用大模型/VLM 自动标注 + 人工抽检，或生成合成数据扩充长尾物料；`data/synthetic.py` 已是可扩展的合成数据来源。
- 多模态大模型可用于分拣规则理解、异常复核与报告生成；当前这些位置由确定性规则实现，便于离线、低延迟部署，后续可作为可选增强层。
- 边缘部署：定位器约 0.54M 参数、分类器约 0.17M 参数，输入尺寸小，适合工控机/边缘端 CPU 推理；实际多相机多机器人产线可做批处理与多线程调度。

---

## 十、许可与致谢

本项目为教学/原型演示用途，未使用任何第三方数据集或预训练权重；所用 Python 依赖见 `requirements.txt`。
