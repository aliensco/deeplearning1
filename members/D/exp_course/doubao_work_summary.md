# 成员 D 工作总结：CTSpine1K 数据集替换实验

> 对应题目：提高题 2（数据集适配）——"在网上下载 CTSpine1K 数据集，将现有数据集替换，观察三维检测结果性能"。
> 本文档分四部分：①我生成/改动过的文件夹与文件逐项说明；②从下载数据到跑完实验的完整工作流与理论原理；③结论（三套结果对比、原因、发现的问题）；④复现命令、术语表、提交记录等附录。
> 阅读提示：文中"第一轮"指**整块椎骨标注**（直接用官方掩膜外接框），"第二轮"指**椎体标注**（用形态学开运算把掩膜里的椎弓/棘突削掉后再求框）。这两个说法只在本文档里出现，含义就是这两句话。

---

## 一、文件夹与文件用途清单

仓库根目录：`DL_course/`（全英文路径，git 管理，分支 `main`）。文中与仓库内脚本、配置、标注文件里的路径均写成相对 `DL_course/` 根目录（或相对配置文件所在目录）的形式，把整个 `DL_course/` 文件夹放到任意英文路径下，按同样顺序运行即可。

### 1.0 先分清三类内容

| 类别 | 位置 | 说明 |
| --- | --- | --- |
| **下载来的原始数据**（未改动） | `ctspine1k/dataset/raw/` | 从 Hugging Face 下载的 CTSpine1K 原始 NIfTI（影像 `volumes/` + 掩膜 `labels/`），120 例、约 12.8 GB，不入库 |
| **课程/成员 A 给的材料**（原样保留） | `A_baseline-main/`（我们的基座）、`baseline-main/`（老师原始下发+你早期自跑，只作对照）、`detector-tools/`、`tools/`、`学生材料说明.md` | 除 `A_baseline-main/` 里我新加的 2 个配置和 `predict.py` 一行空图守卫外，未改动 |
| **我新写/新生成的**（入库） | `ctspine1k/` 下的 `scripts/`、`docs/`、`detector_cfg/`、`dataset/_meta/`、`dataset/ct_gnn/`（影像被忽略、标注与划分入库）、`dataset/gnn_input*/` 的元信息与划分、`runs/` 的结果文件、本文档 | 详见下文 |

### 1.1 仓库顶层

| 路径 | 用途 |
| --- | --- |
| `ctspine1k/` | **成员 D 的全部工作目录**（新建）。原始数据、转换产物、脚本、文档、实验输出都在这里，见 1.2 |
| `A_baseline-main/` | 成员 A 复现的共享基线，**D 实验的代码基座**。我只改了 3 处：新增两个配置、`predict.py` 加空图守卫（见 1.3） |
| `baseline-main/` | 老师原始下发版 + 你早期自跑结果（含一些重名 `(1)` 文件和 `__pycache__`）。**保留不动**，仅作 diff 参照 |
| `detector-tools/` | 课程配套的 YOLO 检测器代码、参考权重 `weights/yolov8l_reference.pt`（89 MB，被 ignore）、原始数据集清单。我用它导出候选，未改代码 |
| `tools/peek_data.py` | 课程自带的查看数据小工具，未使用；默认数据目录按脚本自身位置定位到 `baseline-main/data` |
| `学生材料说明.md` | 课程使用说明，未改 |
| `DL_course_检测器与影像配套.zip` | 课程原始压缩包（2.38 GB），被 ignore，未改 |
| `.gitignore` | 我按需修改过：把原始影像/掩膜、`*.nii.gz`、`*.pt`、`*.json.gz`、`**/outputs/`、`ctspine1k/work/`、`ctspine1k/dataset/raw/` 排除在 git 之外；但显式放行 `ctspine1k/dataset/_meta/*.txt,*.tsv`（病例清单）和标注 json、划分清单（小文件、属于 D 的核心交付） |
| `.gitattributes` | 我新增：统一换行符处理，避免 Windows CRLF 警告 |
| `.vscode/settings.json` | 编辑器设置，未改 |
| `doubao_work_summary.md` | 本文档 |
| `.git/` | 仓库本体，约 6 MB |

### 1.2 `ctspine1k/` 目录（逐层展开）

```
ctspine1k/
├── README.md                    任务边界、阶段、运行顺序、决策记录、两轮结果摘要
├── docs/
│   ├── 分工与基线.md             题目归属、组内分工、共同对照口径、与 F 的接口约定
│   ├── 接口对照.md               课程包(VerSe) 与 CTSpine1K 的字段/坐标/类别/评测四张对照表
│   ├── 结果与诊断.md             两轮实验的指标表、诊断链、原始标注核验、形态学方法细节
│   └── figures/                  6 张 PNG 图（见下）
├── scripts/                      9 个脚本（见下）
├── detector_cfg/
│   └── ctspine1k_detector.yaml   候选导出配置（YOLO 超参，与基线逐项一致）
├── outputs/                      被 ignore，磁盘上有 2 个检测缓存（第一轮/第二轮）
├── dataset/                      全部数据（体积大）
│   ├── raw/                      下载来的原始数据（12.8 GB，被 ignore）
│   ├── _meta/                    病例清单与来源表（入库）
│   ├── ct_gnn/                   转换后的影像+金标+划分（影像被 ignore，标注/划分入库）
│   └── gnn_input/ , gnn_input_body/   喂给 GNN 的输入/标签/划分（第一轮/第二轮）
├── runs/
│   ├── gnn_ctspine1k/            第一轮（整块椎骨）训练与 public 评测结果
│   └── gnn_ctspine1k_body/       第二轮（椎体）训练与 public 评测结果
└── work/                         被 ignore 的临时工作目录；现有内容为空（已清理）
```

#### 文档

| 文件 | 用途 |
| --- | --- |
| `README.md` | 任务边界、阶段计划、目录约定、完整运行顺序、决策记录、S4 候选导出结果、S5 两轮结果 |
| `docs/分工与基线.md` | 记录题目原文、六人分工、A 的五项参考指标、共同对照口径、D 与 F 的接口约定、A/B 两个基线包的区别 |
| `docs/接口对照.md` | 两套数据在例数/层内视野/层厚/方向/标注形式/类别数/划分/强度上的差异；YOLO 读图四步坐标链；γ 公式；字段、坐标、类别、评测四张对照表；风险清单 |
| `docs/结果与诊断.md` | 两轮全部数字、诊断过程（为什么指标塌、怎么排除两种错误解释）、原始掩膜核验证据、形态学开运算方法与 R 选值、分母不可比说明 |
| `docs/figures/anatomy_axial_body_zh.png` | 中文标注图：轴位切面经椎体中部（①椎体 ②椎管 ③椎弓根 ④椎板 ⑤横突） |
| `docs/figures/anatomy_axial_process_zh.png` | 中文标注图：轴位切面经棘突层 |
| `docs/figures/anatomy_sagittal_zh.png` | 中文标注图：矢状位（①椎体 ②棘突 ③椎管 ④椎间盘间隙） |
| `docs/figures/ctspine1k_mask_axial.png` | 原始掩膜（标签 18=T11）轴位切片红色叠加，显示是整块椎骨、椎管被挖空 |
| `docs/figures/ctspine1k_mask_sagittal.png` | 同一例矢状位叠加 |
| `docs/figures/gt_vs_candidate_liver_14.png` | 关键诊断图：`liver_14` 的 T11 某层放大 4 倍，绿框=掩膜派生的整骨金标框，红框=检测器输出的椎体候选框 |

#### 脚本（都在 `ctspine1k/scripts/`）

| 脚本 | 作用 | 输入 → 输出 |
| --- | --- | --- |
| `download_ctspine1k.py` | 按 120 例名单从 Hugging Face（`alexanderdann/CTSpine1K`，支持 `hf-mirror.com` 镜像）下载影像和掩膜 | `dataset/_meta/cases_120_src.tsv` → `dataset/raw/raw_data/{volumes,labels}/<来源>/*.nii.gz` |
| `prepare_ctspine1k.py` | **S2 转换**：重定向到 PIR、层内重采样 1 mm、按课程 stride=4 规则抽层、固定强度窗、掩膜→框+6 关键点+类别，写 `annots/*.json` | 原始 NIfTI → `dataset/ct_gnn/{images,annots}` |
| `make_splits.py` | **S3 患者级划分**：按"来源+椎段"分层，120 例分 train 80 / public 40 | `meta.csv` → `splits/{train,public}.txt`、`split_cases.csv`、`split_report.csv` |
| `make_detector_lists.py` | 从划分清单派生检测器需要的 `dataset/{train,public}.txt` 和导出配置 yaml | `splits/` → `dataset/train.txt`、`dataset/public.txt`、`detector_cfg/ctspine1k_detector.yaml` |
| `export_candidates.py` | **S4 候选导出启动器**：调用课程 `export_yolo.py` 的冻结 YOLOv8l 推理，产出检测缓存；支持分片 `--shard K/N`、单例 `--only`、合并 `--merge`、自动把 batch 夹到 8、无 CUDA NMS 时退回 CPU、开跑前从 `splits/` 重建被强杀弄残的清单 | `dataset/ct_gnn` + 权重 → `outputs/yolo_cache_ctspine1k.json.gz` |
| `make_body_annots.py` | **第二轮框派生**：只读掩膜，对每层掩膜做半径 R 的形态学开运算，取最大连通域外接矩形，替换缓存里的 `gold_data`；`--mode whole --check` 可零误差复现第一轮框 | 原始掩膜 + 第一轮缓存 → `outputs/yolo_cache_ctspine1k_body.json.gz` |
| `class_subset_f1.py` | 从 `metrics.json` 的 28×28 混淆矩阵重算 Macro-F1：课程原口径（GT 出现过就参与平均） vs 限定在共有 23 类上的子集口径，并打印逐类 F1 | `metrics.json` → 终端表 |
| `summarize_by_source.py` | 按四个数据来源（COLONOG/COVID-19/HNSCC/MSD-T10）汇总切片 F1、三维 F1 等 | `per_case.json` + `split_cases.csv` → 终端表 |
| `anatomy_figure.py` | 用原始掩膜和影像画出上面三张中文解剖标注图 | 原始 NIfTI → `docs/figures/anatomy_*_zh.png` |

#### 数据子目录（`ctspine1k/dataset/`）

| 路径 | 内容 | 是否入库 |
| --- | --- | --- |
| `raw/raw_data/volumes/<来源>/*.nii.gz` | 下载的原始 CT 影像，按四个来源分 4 个子目录，文件名即病例名 | 否（12.8 GB） |
| `raw/raw_data/labels/<来源>/*.nii.gz` | 下载的原始分割掩膜，与影像同名，像素值 1–24 为椎骨类别号 | 否 |
| `raw/.cache/` | Hugging Face 下载缓存留下的空/小文件 | 否 |
| `_meta/cases_120_src.tsv` | 我确定的 120 例名单：病例名、来源；另含 `cases_120.txt`（纯名单）、`fdm_urls.txt`（每条直链，供 FDM 加速）、`repo_files.txt`（仓库文件清单核对） | 是 |
| `ct_gnn/meta.csv` | 每例转换后的元信息：来源、原始 spacing、切片数、层内/切片轴间距、类别数等 | 是 |
| `ct_gnn/split_cases.csv`、`split_report.csv` | 划分结果逐例表、分层统计表 | 是 |
| `ct_gnn/train.txt`、`public.txt` | 给检测器读的清单（**带 `.nii.gz` 后缀**，两行一句"病例+来源"格式） | 是 |
| `ct_gnn/splits/train.txt`、`public.txt` | 给 `prepare_data.py` 读的清单（**不带后缀**），两份不要混用 | 是 |
| `ct_gnn/images/*.nii.gz` + `images/annots/*.json` | 转换后的影像（120 张，816 MB）与金标标注（120 份 json，6.3 MB）：每份含 `gold_data[切片号]`（`bbox` xyxy、`keypoint` 6 点、`category`）、`preprocess_intensity_window`、`anisotropy_sampling` 等 | 影像否；json 是 |
| `gnn_input/`（第一轮）、`gnn_input_body/`（第二轮） | `prepare_data.py` 的产物：`inputs/<case>.json.gz`（候选+影像元数据）、`labels/<case>.json.gz`（金标框与类别）、`splits/`、`categories.json`、`manifest.json` | 元信息与划分是；`*.json.gz` 否 |

#### 缓存与实验输出

| 路径 | 用途 | 是否入库 |
| --- | --- | --- |
| `outputs/yolo_cache_ctspine1k.json.gz` | 第一轮整骨标注的检测缓存（36.6 MB）：120 例的检测器候选（框、score、256 维视觉特征、28 维类别分数、6 关键点）+ `gold_data` | 否 |
| `outputs/yolo_cache_ctspine1k_body.json.gz` | 第二轮椎体标注的缓存（37.9 MB）：`detect_data` 与第一轮**完全相同**，只把 `gold_data` 换成开运算后的框 | 否 |
| `runs/gnn_ctspine1k/history.csv`、`run.json` | 第一轮 10 轮训练的逐轮损失/准确率、运行配置与环境摘要 | 是 |
| `runs/gnn_ctspine1k/last.pt` | 第一轮第 10 轮权重（16.7 MB） | 否 |
| `runs/gnn_ctspine1k/public/metrics.json` | 第一轮 public 五项指标与混淆矩阵 | 是 |
| `runs/gnn_ctspine1k/public/per_case.json` | 第一轮逐病例计数 | 是 |
| `runs/gnn_ctspine1k/public/*.npz`、`*_proxy3d.json` | 第一轮 40 例逐节点预测与三维代理预测 | 是（小文件） |
| `runs/gnn_ctspine1k_body/…` | 第二轮同结构的一套产物 | last.pt 否，其余是 |

### 1.3 `A_baseline-main/`（我改动过的部分）

| 文件 | 状态 | 说明 |
| --- | --- | --- |
| `config_ctspine1k.yaml` | **我新增** | 第一轮配置：`data_dir: ../ctspine1k/dataset/gnn_input`、`output_dir: ../ctspine1k/runs/gnn_ctspine1k`；其余（seed 8971、10 轮、batch 1、lr 1e-3、wd 1e-4、clip 1.0、2 层、1 阶、order_loss_weight 1.0、use_slcl_loss false、graph_distance 1.8、num_threads 2）与 `config.yaml` 逐项相同 |
| `config_ctspine1k_body.yaml` | **我新增** | 第二轮配置：同超参，只换 `data_dir: ../ctspine1k/dataset/gnn_input_body`、`output_dir: ../ctspine1k/runs/gnn_ctspine1k_body` |
| `predict.py` 第 35 行 | **我改 1 行** | 空图守卫：`proxy=native_proxy3d(...) if nodes.shape[0]>0 else []`。原因：检查"某例 det 为空"时发现，原生代码对零候选病例直接调 `native_proxy3d` 会抛错，这与"换数据集后某例检测器一个框都没给出"的现实冲突；加守卫后 `--no-evaluate` 生成的预测与评分结果不受影响 |
| `config.yaml`、`evaluate.py`、`math_utils.py`、`data_loader.py`、`runtime.py`、`model.py`、`train.py`、`prepare_data.py`、`plot_results.py`、`data/`、`outputs/my_run/`、`docs/` | 未改 | A 的共享基线；`outputs/my_run/` 里是 A 第 10 轮权重与 public 结果（我们对比的参照） |

### 1.4 `baseline-main/` 与 `detector-tools/`

`baseline-main/` 是老师下发的原始版本 + 你早期自己跑过的结果（有很多重名带 `(1)` 的文件和 `__pycache__`），保留下来只为了和 `A_baseline-main/` 做 diff。`detector-tools/` 是课程配套检测器包：`export_yolo.py`（推理导出）、`train_detector.py`（训练检测器，本次没用到）、`model_zoo/YOLOV8/`（模型源码）、`weights/yolov8l_reference.pt`（冻结参考权重）、`dataset/`（原始数据清单）、`outputs/settings/settings.yaml`。

---

## 二、工作流与理论原理（从下载到出结果）

整条链路：

```
CTSpine1K 原始 NIfTI（影像+掩膜）
   │  S1 下载 120 例（Hugging Face）
   ▼
S2 几何标准化 + 掩膜→框/关键点/类别   →  ct_gnn/images + annots（VerSe 课程包的同一格式）
   │  S3 按患者/来源分层划分
   ▼
train 80 / public 40
   │  S4 冻结 YOLOv8l 导出候选
   ▼
检测缓存（框+256 维特征+28 维分类分数） + 金标
   │  prepare_data.py
   ▼
gnn_input（inputs / labels / splits）
   │  A_baseline-main/train.py（10 轮，随机初始化）
   ▼
predict.py → evaluate.py → public/metrics.json（五项指标）
```

### S0：任务对齐与判断"哪些不能动"

先读课件和分工，确认成员 D 的题面是两句话："在网上下载 CTSpine1K 数据集，将现有数据集替换，观察三维检测结果性能"和"撰写报告：记录脊柱数据集下的诊断结果"；最小交付是"数据划分、类别映射、转换脚本、新数据集结果"。由此确定原则：**能不改的都不改**——

- `evaluate.py` 的评分规则、`categories.json` 的 28 类顺序、`predict.py` 的指标口径不可动；
- 训练超参、优化器、种子、轮数、模型结构全部沿用 A 的基线，只换数据目录和输出目录，保证"换了数据集"是唯一变量；
- 基座用 `A_baseline-main/` 而不是 `baseline-main/`，因为全组要以 A 复现的基线为共同对照。

### S1：下载数据集

- **来源**：CTSpine1K 托管在 Hugging Face 上的 `alexanderdann/CTSpine1K`，全量 1005 例、约 150 GB。本次是课程实验，不需要全量，按"覆盖颈椎、胸椎、腰椎 + 四个来源都有"的目标抽了 **120 例**（与课程基线的 120 例同规模）：
  - MSD-T10（腹部 CT）40 例、HNSCC-3DCT-RT（头颈放疗 CT）31 例、COLONOG（结肠 CT）29 例、COVID-19（胸部 CT）20 例。
  - 合计 240 个文件（影像 + 掩膜各 120），约 12.8 GB。
- **下载方式**：脚本走 `hf-mirror.com` 镜像逐文件下载，支持断点续传；同时把所有直链写进 `_meta/fdm_urls.txt`，也可用支持多线程、断点续传的下载工具（如 FDM）加速。
- **为什么只取 120 例**：全量 150 GB 的读入、重采样、检测器推理成本远超一次课程实验所需；而且课程基线的 public 是 40 例，留 120 例正好能做成 80/40 与基线同规模对照。这属于"抽样实验"，报告里要写明。

### S2：影像标准化 + 掩膜转课程标签（`prepare_ctspine1k.py`）

这一步是把 CTSpine1K 的原始数据"翻译"成课程 YOLO 与 GNN 能直接读的格式。课程包的影像/标注是"已经做过预处理"的成品，所以 CTSpine1K 要自己把同样的处理重放一遍：

**1）方向统一到 PIR。** PIR 指轴位三个方向里：P=Posterior（后）、I=Inferior（下，头脚方向）、R=Right（右），即切片轴沿头脚方向排。原因是后面所有"第几张切片"、γ 公式都默认 z 轴是头脚轴。原始数据方向各不相同，用 SimpleITK 的 `DICOMOrient` 统一。

**2）层内重采样到 1 mm/像素。** 原始层内像素间距约 0.7–1.0 mm 不等，课程基线把 x、y 两轴统一到 1 mm，这样"1 像素 = 1 mm"在 x、y 上成立（γ 公式硬编码了这个前提）。

**3）切片轴抽层：重放课程的 stride=4 规则。** 这里曾犯过一个错并已修正：一开始把切片轴目标间距定死为 8 mm，但核对课程包 `annots/*.json` 发现老师的规则是 `anisotropy_sampling: verse19-pir-center-stride-v1, stride=4, offset=2`，即**有效间距 = 4 × 该病例原始左右方向采样间距**，逐例不同——老师 120 例算出来是 4/8/12 mm 三种（62/48/10 例）。改正后 CTSpine1K 侧得到 1.8–5.1 mm（中位 3.18），每例 18–56 层（中位 33），老师包是中位 38 层。**不同病例间距不同才是正确的**，因为原始体数据的左右采样间距本来就逐例不同。

**4）强度窗。** 把 CT 的 HU 值按全卷固定的窗宽窗位映射到 0–255，并把窗参数写进 `annots` 的 `preprocess_intensity_window`，检测器读图时直接沿用。用全卷固定窗而不是逐层 min-max，是为了避免同一病例不同层的亮度跳变。

**5）读入方式（内存受限）。** 原始卷可到 512×512×871，整卷读入在内存有限的机器上会分配失败。实现上先只读头信息算出全局目标网格，再沿左右轴分薄片（`read_slab`）逐片读入、重采样到同一全局网格再拼回（`pir_grid`、`resample_sagittal`），峰值内存只有几十 MB。重采样时**影像用线性插值、掩膜用最近邻**——最近邻保证掩膜标签值不被插值"糊"出 0.5 这种不存在的类别。

**6）类别映射（`direct_label_map`）。** CTSpine1K 掩膜每个体素的整数值就是类别号：1–7 是 C1–C7，8–19 是 T1–T12，20–24 是 L1–L5，共 24 个椎骨类别，正好按课程 `categories.json` 的前 24 个前景类顺序排（课程 28 类 = BG + C1–C7 + T1–T12 + L1–L6 + S1 + T13，缺 S1/T13/L6）。实测 120 例编号沿头脚方向严格递增，可直接查表。另外有 1 例数据集自身的编号顺序有跳变（`CTC-2869933960`，T9→T8→T10…），保留并打标记。

**7）掩膜 → 框 + 6 关键点（`slice_gold`、`hull_6points`）。** 课程金标格式是"每层切片、每个类别一个框 + 6 个轮廓关键点"。转换规则：
- 对第 k 层、第 c 类的掩膜像素，取**外接矩形** `bbox = [xmin, ymin, xmax+1, ymax+1]`（半开区间，xyxy 格式）；**不膨胀、不腐蚀、不平滑**。小于 30 像素的碎片丢弃（实测 120 例里被丢的很少）。
- 6 个关键点：对该层掩膜的所有像素求凸包，沿凸包周长等角度取 6 个点。它只写进 `labels`，训练和评测只用框，不参与计算。
- 这样得到的框就是**整块椎骨（椎体+椎弓根+椎板+棘突+横突）的外接矩形**——这是第一轮的低分根源，后面细讲。

产物：`ct_gnn/images/*.nii.gz`（120 张，816 MB）+ `images/annots/*.json`（120 份）。视觉校验过 `HN_P034` 等病例，框贴合椎体、无越界。

### S3：患者级划分（`make_splits.py`）

- **为什么要按患者分**：同一患者的相邻切片高度相似，如果同一患者既进训练又进 public，就会"见过考题"，指标虚高。CTSpine1K 每个病例文件就是一个患者，所以按病例名互斥划分，120 例 → train 80 / public 40，**零重叠**。
- **怎么分**：以"数据来源 + 椎段（颈椎/胸椎/腰椎/多段）"为分层键做分层抽样，保证两份子集里四个来源的比例接近（COLONOG 19/10、COVID-19 14/6、HNSCC 21/10、MSD-T10 26/14），且两边都覆盖 24 个类别，避免某个类只在一边出现导致 Macro-F1 失真。
- 产物：`splits/{train,public}.txt`（无后缀，给 `prepare_data.py` 用）；`train.txt`、`public.txt`（带 `.nii.gz`，给检测器读）；`split_cases.csv`、`split_report.csv`。

### S4：候选导出（`make_detector_lists.py` + `export_candidates.py`）

**为什么用检测器**：GNN 不是直接看图的，它的节点是"检测器提出的候选框"。课程基线的候选来自冻结的 YOLOv8l 权重（在 VerSe 上训练的参考权重）。成员 D 不训练 YOLO，直接沿用这个冻结权重在我们的转换后影像上做推理——这一点和成员 F（训练/微调替代检测器）不同。

**导出配置**（`detector_cfg/ctspine1k_detector.yaml`）：`dataset_dir` 指向 `../dataset/ct_gnn`；`weights` 指向课程参考权重；`imgsz: 640`、`conf: 0.05`、`iou: 0.8`、`agnostic_nms: true`、`device: '0'`——超参与基线一字不差。推理时读图会依次执行：PIR 方向 → xy 1 mm → 读 `annots` 里的固定强度窗 → 映射到 0–255，这就是为什么 S2 必须把这些信息都写进 `annots`。

**输出缓存字段**：每例每层的候选框（xyxy）、置信度 score、256 维 `semantic_feature`（视觉特征）、28 维 `class_logits`、6 点 `keypoint`，加上 `gold_data`（每层金标框）。120/120 例全覆盖，总候选 13,263 个（均值 110.5/例），总切片 3,918。

**两个实现问题与对策**：
- 显存紧张时（例如 8 GB 档位）：batch 夹到 8，防止候选多时显存溢出；`torchvision::nms` 在 CUDA 上没实现，代码里自动把 NMS 搬到 CPU 兜底。
- 可用内存紧张时（实测可用内存约 3 GB 时）：单进程连续导出超过 ~56 例会内存耗尽。因此启动器支持 `--shard K/N` 分片、`--only 病例名` 单例、`--merge` 合并；分片靠临时改写 `train.txt`/`public.txt` 实现，进程被杀会留下残缺清单，所以开跑前会从 `splits/` 重建全量清单自愈，结束后 `finally` 恢复。

**关于"每例候选数差别很大"的发现**：按来源均值 MSD-T10 171.2、COLONOG 135.4、HNSCC 61.9、COVID-19 只有 28.6，其中 4 例零候选（`A-0046/A-0096/A-0120/A-0173`，全在 train）。用 `conf=0.001` 复跑 A-0173 也只出 1 个 score 0.0026 的框，说明不是阈值卡掉，而是冻结权重在 COVID-19 这类肺窗 CT 上几乎不响应（影像本身正常，脊柱可见、金标框贴合）。public 侧最差是 A-0270 的 3 个候选，**没有零候选病例进 public**。

### 把缓存转成 GNN 输入（`A_baseline-main/prepare_data.py`）

这一步把检测缓存按官方代码拆成 GNN 需要的目录结构：`inputs/<case>.json.gz`（候选+影像元数据：spacing、图像大小等）、`labels/<case>.json.gz`（金标框与类别）、`splits/`、`categories.json`、`manifest.json`。两种数据规模对照：

| | A（VerSe） | D（CTSpine1K） |
| --- | ---: | ---: |
| train 病例 / 候选节点 | 80 / 7,282 | 80 / 8,858 |
| public 病例 / 候选节点 | 40 / 3,308 | 40 / 4,405 |

第一轮后第二轮只把缓存里的 `gold_data` 换掉重跑这一步，得到 `gnn_input_body/`，`inputs` 完全相同。

### S5：GNN 模型与训练（课程给定，D 不改结构）

课程基线的 GNN 是"以候选框为节点、以解剖类别为代理节点"的图神经网络，A 的 README 里称为"基于 GNN 的组织架构建模"。按代码（`A_baseline-main/model.py`）逐步说明：

1. **节点**：每个检测器候选（框）是一个节点，输入是 256 维视觉特征 + 它在图像里的三维位置（像素坐标按 spacing 归一化）。
2. **位置编码与 γ**：由于切片轴与层内分辨率不同，建图前把切片轴坐标乘一个尺度因子：
   \[
   \gamma=\frac{s_z}{(s_x+s_y)/2},\qquad D=\left\lVert(x_n-1,\;y_n-1,\;\gamma(z_n-1))\right\rVert
   \]
   即把"隔几层"换算成与层内像素可比的毫米距离。
3. **建图（`build_refine_subgraph`）**：对每个节点，按"归一化三维距离 + 视觉特征余弦距离"综合选邻居。邻居分两类：**同切片**（层内相邻的椎骨候选）和**跨切片**（相邻层里位置接近的候选）。边记录尺度、切片关系（0=同切片，1=跨切片）、关系重要性。同切片与跨切片一起进图，等价于让模型同时利用"一层之内有几个椎体、谁是谁的邻居"和"沿脊柱上下相邻层的候选是不是同一个椎体"这两类解剖结构信息。
4. **KAN 关系核（`KANEdgeWeight`）**：边的权重/关系分数不是固定的，而是由一条可学习的 KAN 网络从"两端节点的特征 + 相对位置"算出来；`spline_order=1` 即一阶 KAN（近似线性样条）。每层对同一接收节点的所有邻居分数做归一化后聚合消息。
5. **解剖代理节点**：每个类别（C1…L5 等）对应一个可学习的"代理"向量与坐标。候选节点和代理节点之间双向交换信息：候选把证据汇聚给代理，代理再回传给候选。这样代理相当于该类别的"代表", 同时承担两件事：分类时给出该类的归属概率、定位时输出该类的一条三维坐标。
6. **输出**：分类用末层各类别代理与背景槽的归属；三维定位用末层代理坐标反变换回毫米。
7. **损失**：节点分类损失（每个候选匹配到金标或背景）+ 关系排序损失（`order_loss_weight=1.0`），`use_slcl_loss=false` 表示不加额外的结构损失。训练时金标匹配是贪心一对一：按 IoU 代价配对，`model.py` 里 `cost_threshold=0.7`，即 **IoU ≥ 0.3 就接受配对**并给类别标签，未匹配的候选记为背景；推理时 GT 不参与，关系由预测类别构造。
8. **训练设置**：随机初始化、AdamW、lr 0.001、weight decay 1e-4、batch size 1、梯度裁剪 1.0、10 轮、seed 8971、固定最后一轮为测试权重。检测缓存里的 256 维特征和 28 维 logits 是冻结检测器给的，GNN 只更新自己的参数。

**为什么不从头微调 YOLO**：D 的题面是"换数据集观察三维检测性能"，检测器是固定的一环（F 才负责训练替代检测器）；若连 YOLO 也重训，就同时动了两个变量，无法把性能差异归因到"数据集替换"。

### 评测指标（`A_baseline-main/evaluate.py`，课程固定规则）

五项指标分三层，**不能互换名称**：

| 层级 | 指标 | 定义 |
| --- | --- | --- |
| 节点分类 | 节点准确率 | 所有候选节点中预测类别（含背景）正确的比例 |
| | 前景准确率 | GT 为非背景的候选节点中预测正确的比例（预测成背景也算错） |
| | 前景 Macro-F1 | 对每个前景类算 `F1=2TP/(2TP+FP+FN)`，再只在"GT 中出现过"的前景类上等权平均（背景不参与） |
| 逐切片框检测 | P / R / F1 | 每例每层独立匹配：忽略预测为背景的候选，按置信度降序，在同类别未匹配 GT 里取最大 IoU，**IoU ≥ 0.5** 算 TP；未匹配预测为 FP、未匹配 GT 为 FN；跨病例累加 TP/FP/FN 后算比例 |
| 三维代理定位 | P / R / F1@20mm、命中误差均值 | 每例每类最多一个预测代理（末层代理坐标换算 mm）；GT 中心 = 该类全部可见标注层框中心乘以 spacing 后等权平均；同类且欧氏距离 ≤ 20 mm 算 TP；命中误差只统计匹配成功的对 |

注意两个阈值不能混：**IoU≥0.3（代码）用于给候选节点打类别标签；IoU≥0.5 用于逐切片检测评测**。三维定位用毫米距离，不用 IoU。

### 第二轮：把金标从整块椎骨改成椎体（`make_body_annots.py`）

**动机**：第一轮结果（三维 F1 0.304、切片 F1 0.038）低得反常，诊断发现是标注对象不同——详见第三部分。为了让"只换数据集、其余全同"尽量成立，第二轮在不重跑影像和 YOLO 的前提下，只把掩膜重新派生为"椎体框"。

**方法：形态学开运算。**
- 什么是开运算：对一层掩膜先用一个半径 R 的圆盘做**腐蚀**（把边界向内收 R），再做**膨胀**（向外长回 R）。效果是：凡是装不下这个圆盘的细结构（粗细小于 2R 的凸起）会被整段消掉，而大块厚实区域只被磨圆尖角、尺寸基本不变。
- 为什么能区分椎体和后方结构：在 1 mm/像素的层内平面上，椎体前后径约 25–35 mm，椎弓根约 6–9 mm、椎板 5–7 mm、棘突更薄。取 R=6 mm，椎体保留，椎弓根/椎板/棘突/横突被削掉。之后取最大连通域（剩下的那块就是椎体），求它的外接矩形。
- 为什么不用"椎管孔洞"切：最初设想把掩膜里的椎管孔洞当分界，但实测只有约 1/7 的层掩膜能看到孔洞，其余层被填实，路走不通。
- **为什么是 R=6 而不是更大**：在 9 例样本（public 前 6 例 + 两个边缘病例 + liver_47）上扫描 R=5/6/7/8：

| R | 保留框比例 | 与最佳候选 IoU 中位 | IoU≥0.5 占比 | 本样本空病例 |
| --- | --- | --- | --- | --- |
| 5 mm | 62.0% | 0.637 | 64.8% | 0 |
| **6 mm** | **51.1%** | **0.684** | **70.8%** | **0** |
| 7 mm | 40.1% | 0.788 | 82.8% | 1 例 |
| 8 mm | 36.6% | 0.784 | 89.9% | 2 例 |

  R=8 的框更"像椎体"，但 `liver_31` 和 `volume-covid19-A-0013_ct` 两例会变成整例没有任何椎体框（模型对空金标会报 `ValueError: Training model requires non-empty gold_data for refine supervision.`），而这两例都在 train。R=6 是"分离度可用、又不丢病例"的折中。
- **一致性校验**：`--mode whole --check` 在 5 例上逐框最大偏差 0.0 px，证明"读掩膜重算"能精确复现第一轮金标，换口径后的所有差异只可能来自开运算。

**全量效果**（public 40 例，同一套检测器候选）：GT 框数从 9,770 降到 5,008（−48.7%，其中 51.3% 是框变小保留、48.7% 是整层没有椎体、<30 像素丢弃为 0）；与最佳候选的 IoU 中位 0.281 → 0.681、IoU≥0.5 占比 5.3% → 71.6%；金标框宽中位 51 px → 33 px（VerSe 侧是 32 px）。消失的 4,762 个框：整骨框最大边中位 15 px、掩膜面积中位 125 px、最大边≤20 px 占 62.9%、93.8% 位于该节椎骨自身左右跨度的最外侧 1/3——也就是那些只露出"椎骨最外侧碎角"的边缘层，在椎体标注下本来就没有椎体。

### 关于 git 管理

- 仓库根 `DL_course/` 做了 `git init`，分支 `main`，提交按阶段（S4 候选导出、A 基线入库、D 侧配置、结果与诊断、原始标签核验、解剖图、第二轮重跑等）分开，每条提交信息说明改了什么、为什么。
- `.gitignore` 忽略大文件（原始影像、转换后影像、权重、检测缓存、`*.npz`、`*.json.gz`），保留小而有价值的（脚本、配置、标注 json、划分清单、指标 json、文档、图）。仓库 `.git` 只有约 6 MB。
- 大文件都在磁盘上，只是不进 git；`baseline-main/` 完全没动。

---

## 三、结论

### 3.1 三套结果并列（同一 public 40 例）

| 指标 | A 基线（VerSe19） | D 第一轮（整块椎骨标注） | D 第二轮（椎体标注，R=6） |
| --- | ---: | ---: | ---: |
| 节点准确率 | 0.7421 | 0.6568 | **0.6742** |
| 前景准确率 | 0.7328 | 0.6588 | 0.6401 |
| 前景 Macro-F1（课程原口径） | 0.6689（25 类） | 0.5218（23 类） | **0.5506（23 类）** |
| 前景 Macro-F1（共有 23 类子集） | 0.6863 | 0.5218 | **0.5506** |
| 逐切片 检测 P / R / F1 | 0.7576 / 0.7118 / 0.7340 | 0.0704 / 0.0261 / 0.0381 | 0.594 / 0.413 / **0.4875** |
| 三维 @20mm P / R / F1 | 0.8299 / 0.8215 / 0.8257 | 0.3607 / 0.2631 / 0.3043 | 0.508 / 0.412 / **0.4548** |
| 命中误差均值 | 5.38 mm | 15.94 mm | **9.07 mm** |
| 评测候选节点数 | 3,308 | 4,405 | 4,405 |
| GT 框数 | 2,845 | 9,770 | 5,008 |

训练过程：第一轮 10 轮 312.9 s，参数 4,164,284，train_acc 0.375 → 0.7393，loss 2.559 → 1.037；第二轮 10 轮约 661 s，train_acc 0.365 → 0.7715。

按数据来源（三维 F1@20mm / 切片 F1）：

| 来源 | 例数（public） | 第一轮整骨 | 第二轮椎体 |
| --- | ---: | ---: | ---: |
| COLONOG | 10 | 0.547 / 0.094 | **0.819 / 0.670** |
| MSD-T10 | 14 | 0.245 / 0.034 | **0.470 / 0.529** |
| HNSCC-3DCT-RT | 10 | 0.340 / 0.004 | 0.346 / 0.305 |
| COVID-19 | 6 | 0.035 / 0.001 | 0.091 / 0.093 |
| 合计 | 40 | 0.304 / 0.038 | **0.455 / 0.487** |

### 3.2 核心结论

1. **第一轮指标塌陷的主要原因是标注对象不同，不是流水线故障，也不是 GNN 不行。**
   - 排除"检测器在 CTSpine1K 上看不见脊柱"：候选置信度均值 0.699（VerSe 0.701）、score>0.25 的占比 87.8%（VerSe 88.3%），同级。
   - 排除"尺度不匹配"：候选框尺寸中位 33×28 px（VerSe 32×28）、金标框宽占图宽 9.9%（VerSe 10.2%）。
   - 真正差异：CTSpine1K 官方标注是**整块椎骨**（椎体+椎弓根+椎板+棘突+横突）的体素掩膜，掩膜外接矩形把后部结构一并包进去；VerSe 的人工 6 点轮廓画的是**椎体**。在 `liver_14` T11 一层叠加可视化：冻结的检测器输出红框正好套住椎体，我方绿框向右（后方）多出一整块，框宽 41 vs 33 px、面积比 0.46、中心沿前后方向偏 12–14 px——正好等于 15.94 mm 的命中误差量级。
   - 原始掩膜直接核验（未经过转换）：`labels/MSD-T10/liver_14_seg.nii.gz` 中标签 18（T11）有 87,324 个连通体素、1 个连通块、3D 包围盒前后径 76.8 mm、逐层前后径中位 49.0 mm，远超椎体本身（约 32 mm）；轴的图上红色区域包住椎体+椎弓、椎管被挖空成洞。证实官方标注就是整块椎骨。

2. **为什么节点指标只掉 8.5 个点，切片和三维指标却几乎塌掉**：三层指标对框的松紧要求不同。给候选打类别标签时模型实际用的阈值是 IoU≥0.3（`cost_threshold=0.7`），整骨框下仍有 47% 的 GT 能与候选配上、加上 256 维视觉特征本身能分椎段，所以节点准确率 0.657；逐切片检测要求 IoU≥0.5（只有 5.3% 的 GT 够得着），塌到 0.038；三维定位直接吃中心误差（偏 12–14 mm），降到 0.304。三层落差是同一个几何原因的不同表现。

3. **改成椎体标注后大幅回升，但离 A 仍有差距**：切片 F1 0.038 → 0.487、三维 F1 0.304 → 0.455、命中误差 15.94 → 9.07 mm、节点准确率 0.657 → 0.674、Macro-F1 0.522 → 0.551，而模型、超参、候选、划分全没变。这证明第一轮的低分主要是**标注规范不同造成的度量假象**。改口径后对比 A（切片 0.734、三维 0.826）仍差约 0.25 和 0.37，这部分才是**真正的跨数据集域偏移**：CTSpine1K 是四个来源拼接（扫描协议、层厚、重建核、窗宽各异），且检测器权重是在 VerSe 上训练后冻结搬到这里的。分来源看也印证：COLONOG 三维 F1 0.819 已接近 A 水平，而 COVID-19 只有 0.091（其 4 例零候选全在 train，public 也只有平均 28.6 个候选/例，属于严重域外）。

4. **"分母不可比"是什么意思、怎么读这些数字**：F1 = 2TP/(2TP+FP+FN) 的 TP/FP/FN 是在 GT 集合上数出来的，GT 框数就是分母的一部分。三套实验的 GT 框数分别是 VerSe 2,845、整骨 9,770、椎体 5,008，**把两列的 F1 直接相减不能说明"性能差了多少"**——整骨口径的 9,770 个 GT 框里包含大量只露出椎弓/棘突的碎角层，这些层在椎体口径下根本不算 GT，分母结构已经变了。所以结论要这样表述：三列指标各自在各自分母下成立，并列展示并注明 GT 框数；两轮之间（整骨 0.304 → 椎体 0.455）能说"同一套候选、同一套模型超参、同一批 40 例病例上，金标定义对齐椎体后三维 F1 从 0.304 升到 0.455"，因为它回答的是"金标口径造成多大影响"；而 D 与 A 的差距（椎体 0.455 vs VerSe 0.826）除了域偏移，还叠加了"形态学近似框 vs 人工 6 点轮廓"和"患者群体/层间距不同"的差异，报告里必须把这几点一起写明。

5. **Macro-F1 的类别子集问题及对齐**：课程 Macro-F1 只在"GT 中出现过的前景类"上平均。VerSe 有 25 个前景类参与，CTSpine1K 只有 23 个（缺 S1、L6、T13；其中 S1 在 VerSe 上 F1 高达 0.9393、支持 216 个节点，L6 F1=0、支持 6，T13 支持 0）。所以 0.6689 与 0.5218 不是同一个平均基准。用 `class_subset_f1.py` 限定到共有的 23 类重算后，A 是 **0.6863**、整骨 0.5218、椎体 0.5506——按同基准比，差距比原口径看起来还大一点。报告里两个口径都给。

6. **对课程要求的符合性**：
   - 数据集替换：用的是 CTSpine1K 官方原始影像与掩膜，120 例子集（不是全量 1005 例，需在报告中说明抽样）；划分按患者互斥、覆盖四个来源和 24 个类别。
   - "其他都一样"：GNN 代码、超参、训练轮数、种子、评测函数均与 A 基线一致，只换 `data_dir`/`output_dir`；唯一改动是 `predict.py` 一行空图守卫（防零候选病例抛错，不影响有候选的病例）。
   - 观测三维结果：三维代理 F1@20mm、Recall@20mm、命中误差均值都给出。
   - 报告记录诊断结果：第一轮与第二轮并列、诊断链与原始标注证据都在 `docs/结果与诊断.md`。
   - 合规性风险（需在报告中写明）：课程金标原本是人工画的 6 点轮廓/框，我们是由官方掩膜**确定性派生**（外接矩形；第二轮加形态学开运算近似椎体），这不是官方给的框标注，属于"掩膜转框"的近似，需在报告中披露。论文（arXiv:2001.09193v3）明文只说"被扫描上下端截断、只部分可见的椎骨不标注、不分割"，没有明文规定左右最外侧碎角层；但实测 VerSe 金标 public 40 例 2,845 个框、493 节椎骨、层号无空缺、每节椎骨首尾层面积中位为最大层的 0.83、最小 0.49、没有低于 25% 的实例——即 VerSe 在数据上确实不会出现"只露出碎角"的层，所以整骨→椎体框数减少 48.7% 是两数据集标注方式差异的必然结果，不是可以避免的数据丢失。

### 3.3 发现的现象与思考

- **标注规范的差异会伪装成"模型性能下降"**：同一个冻结检测器、同一套 GNN，仅因金标从"整骨"改为"椎体近似"，切片 F1 差 12 倍（0.038 vs 0.487）。跨数据集比较时，必须先对齐标注规范再谈模型好坏。
- **检测器学到的语义就是"椎体"**：在 VerSe 上训练的 YOLO 参考权重迁移到 CTSpine1K 后仍输出椎体框，说明它学的是椎体这一解剖对象的通用外观，而非 VerSe 特有的框法。这对成员 F 的检测器替换实验也有参考价值。
- **冻结检测器的域外表现按来源差异极大**：MSD-T10 平均 171 个候选，COVID-19 平均 28.6 个且有 4 例零候选。换数据集实验不能只看总平均，必须分来源看，并检查"零候选"病例是否进了 public。
- **形态学近似是折中而非真分割**：开运算 R=6 保留率约一半，框宽中位与 VerSe 一致（33 vs 32 px）、IoU 与候选从 0.281 提到 0.681，但它削掉的是"细结构"，不等于真正的椎体解剖分割；R 越大越像椎体但会让病例变空。R=6 是在"像椎体"和"不丢病例"之间的选择。
- **数据读取要按规则而不是按记忆**：切片轴间距的教训——一开始定死 8 mm 只对上 40% 的病例，之后读课程包 `annots` 才发现规则是 stride=4 逐例推算。做"重放课程预处理"时必须以课程包里的实际参数为准。

---

## 四、可复现命令速查

在仓库根目录 `DL_course/` 下执行（`python` 指装好依赖的 Python 环境，例如作业要求的 3.10 环境）：

```powershell
# 1. 转换（若已下载好 raw 数据）
python ctspine1k/scripts/prepare_ctspine1k.py
# 2. 划分
python ctspine1k/scripts/make_splits.py --meta ctspine1k/dataset/ct_gnn/meta.csv --out ctspine1k/dataset/ct_gnn
# 3. 检测清单与配置
python ctspine1k/scripts/make_detector_lists.py
# 4. 候选导出（按需分片/单例，最后 --merge；详见 ctspine1k/README.md 第四节）
python ctspine1k/scripts/export_candidates.py --config ctspine1k/detector_cfg/ctspine1k_detector.yaml --split all --batch 8
# 5. 转 GNN 输入（在 A_baseline-main 目录下运行）
python prepare_data.py --cache ../ctspine1k/outputs/yolo_cache_ctspine1k.json.gz --splits-dir ../ctspine1k/dataset/ct_gnn/splits --categories data/categories.json --output ../ctspine1k/dataset/gnn_input
# 6. 第一轮训练 + 测试
python train.py --config config_ctspine1k.yaml
python predict.py --config config_ctspine1k.yaml --split public
# 7. 第二轮：重算椎体口径金标 → 换缓存重跑 prepare_data → 训练测试
python ctspine1k/scripts/make_body_annots.py --mode body --radius 6 --out ctspine1k/outputs/yolo_cache_ctspine1k_body.json.gz
python prepare_data.py --cache ../ctspine1k/outputs/yolo_cache_ctspine1k_body.json.gz --splits-dir ../ctspine1k/dataset/ct_gnn/splits --categories data/categories.json --output ../ctspine1k/dataset/gnn_input_body
python train.py --config config_ctspine1k_body.yaml
python predict.py --config config_ctspine1k_body.yaml --split public
# 8. 辅助统计
python ctspine1k/scripts/class_subset_f1.py A_baseline-main/outputs/my_run/public/metrics.json ctspine1k/runs/gnn_ctspine1k/public/metrics.json ctspine1k/runs/gnn_ctspine1k_body/public/metrics.json
python ctspine1k/scripts/summarize_by_source.py ... --splits ctspine1k/dataset/ct_gnn/split_cases.csv
```

注意：`train.py` 拒绝覆盖已有 `last.pt`，换实验请换 `output_dir`；`prepare_data.py` 的 `--splits-dir` 传无后缀清单所在的 `ctspine1k/dataset/ct_gnn/splits`；`summarize_by_source.py` 的 `--splits` 传 `split_cases.csv`。

## 五、术语表

| 说法 | 含义 |
| --- | --- |
| 第一轮 / 整块椎骨标注 | GT 框直接取官方掩膜（包含椎体+椎弓根+椎板+棘突+横突）的像素外接矩形 |
| 第二轮 / 椎体标注 | GT 框取掩膜经形态学开运算（R=6 mm）削掉后方细结构后的最大连通域外接矩形，是对"椎体"的近似 |
| 归一化间距（γ） | 切片轴层间距与层内像素间距的比值，用于把"第几层"换算到与层内像素可比的长度单位 |
| 形态学开运算 | 先腐蚀后膨胀：用半径 R 的圆盘遍历，能消掉比圆盘细的凸起、保留厚实区域，尖角被磨圆 |
| 代理节点 | GNN 里每个解剖类别可学习的"代表"向量与坐标，负责分类归属和三维定位 |
| 空图守卫 | `predict.py` 里对"该病例没有任何候选"时跳过三维代理计算的保护判断 |
| 零候选病例 | 检测器在该病例所有切片上一个框都没输出 |
| 分母不可比 | 两套评测的 GT 框数不同，F1 的 TP/FP/FN 来自不同的金标集合，数值不能直接相减 |
| 域偏移 | 训练数据与测试数据分布不同，这里指冻结检测器是在 VerSe 上训练的，搬到 CTSpine1K 的四个来源上表现下降 |
| 患者级互斥划分 | 同一病例只出现在 train 或 public 其中之一 |

## 六、提交记录（git log，时间顺序）

| 提交 | 内容 |
| --- | --- |
| `219af80` | 修正切片轴抽层改用课程 stride=4 规则（原实现定死 8 mm 只对上 40% 病例），重跑 120 例 |
| `dbc079c` | S4 导出 120 例检测候选（13,263 个），补分片/单例/合并启动器与清单自愈 |
| `7c0a2a1` | 入库 A 基线基座（代码+划分+清单+public 指标），补零候选空图守卫 |
| `8f88d8b` | 新增 D 侧 GNN 配置与转换后清单；统一换行符 |
| `bb0ec52` | 增加两种口径的 Macro-F1 对照脚本 |
| `800aae2` | D-S5：CTSpine1K GNN 训练评测结果与金标口径诊断（第一轮整骨） |
| `c377c0f` | 补原始标签核验证据（整骨掩膜 vs VerSe 椎体轮廓） |
| `a6121a7` | 增加椎骨结构中文标注图（轴位两视角 + 矢状位）与出图脚本 |
| `5813e5b` | D 第二轮：金标改椎体标注（R=6 mm 开运算）重训评测，两套结果并列 |
| `fd647bb` | 修正文档中 VerSe 的 GT 框数 3308 → 2845（3308 是候选节点数） |

（中间还有一次交叉评测提交 `e0cbf63` 及其 `git revert e8cd897`，按要求已完整撤销，不在当前结果里体现。）