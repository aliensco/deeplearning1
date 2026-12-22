# 提高题 2：CTSpine1K 数据集适配（成员 D）

本目录是成员 D（提高题 2）的工作区。目标：把课程包里的 VerSe19 子集替换成
CTSpine1K，按患者重新划分，把**分割标注**转成课程要求的**框 + 六关键点 + 类别**
标签，导出检测器候选后从头训练 GNN，并在同一套评分程序下给出结果。

## 一、任务边界

> **工作基座是 `A_baseline-main/`**（A 复现的共享基线，含第 10 轮权重与 Public 逐例预测）。
> `baseline-main/` 是教师原始下发版，只作 diff 参照，不在其中做实验。
> 分工、共同对照口径、与 F 的接口约定见 [docs/分工与基线.md](docs/分工与基线.md)。

| 项 | 内容 |
| --- | --- |
| 对应题目 | 提高题 2 —— 数据集适配（较易）：更换数据集，观察三维检测结果性能 |
| 最小交付 | 数据划分、类别映射、转换脚本、新数据集结果（四项） |
| 与 F 的接口 | D 出「影像 + 金标 + 划分」，F 出「YOLO 候选 + 256 维特征 + 28 维 logits」；本次 D 自行使用参考权重导出候选，以便独立跑通全链路 |
| 不可改动的部分 | `evaluate.py` 的评分规则、`categories.json` 的 28 类顺序、`predict.py` 的指标口径 |

## 二、阶段计划与交付物

| 阶段 | 做什么 | 交付物 | 状态 |
| --- | --- | --- | --- |
| S0 | 材料盘点、接口对齐、环境确认 | 本 README、`docs/接口对照.md` | 已完成 |
| S1 | 下载 CTSpine1K 子集并核对文件结构 | `data/raw/{volumes,labels}`、`docs/数据清单.md` | 待数据到位 |
| S2 | 影像标准化（PIR + xy 1mm + z 抽层 + 固定窗）与标注转换 | `scripts/prepare_ctspine1k.py`、`data/ct_gnn/images|annots` | 待 S1 |
| S3 | 患者级互斥划分（stratified by 来源/椎段） | `scripts/make_splits.py`、`data/ct_gnn/splits/{train,public}.txt` | 待 S2 |
| S4 | 候选导出 → `prepare_data.py` → 新数据目录 | `detector-tools/outputs/ctspine1k_cache.json.gz`、`baseline-main/data_ctspine1k` | 待 S3 |
| S5 | 从头训练 + Public 测试 + 基线对照 + 报告 | `outputs/d_ctspine1k/`、报告章节 | 待 S4 |

刻意把「转换」和「训练」拆成两段：转换脚本只要改配置就能复用，训练失败不会污染标注。

## 三、目录约定

> **影像必须放在纯 ASCII 路径**。SimpleITK 在 Windows 上用窄字符 API 打开 NIfTI，
> 路径里只要有一层中文就报 `sitk::ERROR: Unable to open "..."`。
> 因此仓库 `DL_course/` 本身应放在不含中文、不含空格的路径下；脚本内部一律使用相对路径
> （相对于仓库根或相对于配置文件所在目录），换机器、换盘符都不用改配置。
> GNN 训练/评测只读 json，本来就不受这条限制；受限的只有"读 NIfTI"那一步。

```
ctspine1k/
├── README.md              本文件
├── docs/
│   ├── 接口对照.md         字段/坐标/类别/评测 四张对照表 + 风险清单
│   └── 数据清单.md         S1 产出的逐例元信息（来源、层厚、标注椎体数）
├── scripts/
│   ├── download_ctspine1k.py   按病例列表从 Hugging Face 拉取（含国内镜像）
│   ├── prepare_ctspine1k.py    S2 影像标准化 + 掩膜转框/关键点 + annots.json
│   └── make_splits.py          S3 患者级划分
├── dataset/               （体积大，.gitignore）CTSpine1K 的全部实际材料
│   ├── raw\raw_data\{volumes,labels}\<来源>\*.nii.gz   原始数据（12.8GB）
│   ├── ct_gnn\{images,annots,meta.csv}                 转换产物（348MB），格式与 detector-tools/dataset 一致
│   └── _meta\                                          病例清单 cases_120.txt、来源表、HF 直链（入库）
└── work/                  （.gitignore）中间产物、试跑缓存
```

> 数据不叫 `data`：仓库里 `baseline-main/data`、`detector-tools/dataset` 已经是课程原始数据集，
> CTSpine1K 的材料统一收在 `ctspine1k/dataset` 下，避免和它们混在一起。

## 四、运行顺序（S2 之后）

所有路径参数都有默认值，直接跑即可（默认指向仓库内 `ctspine1k/dataset`）：

```powershell
# 1. 影像 + 金标
python ctspine1k/scripts/prepare_ctspine1k.py

# 2. 患者级划分
python ctspine1k/scripts/make_splits.py --meta ctspine1k/dataset/ct_gnn/meta.csv --out ctspine1k/dataset/ct_gnn

# 3. 候选导出（必须用启动器，不要直接跑 export_yolo.py）
#    理由：启动器把 batch 夹到 8（防 8G 卡 OOM）、给 CUDA 版 torchvision 的 nms 加 CPU 兜底、
#    支持分片/单例跑（内存紧张的机器上整卷连读几十例会 RAM 耗尽）
python ctspine1k/scripts/make_detector_lists.py            # 先派生 train/public 清单 + 配置
python ctspine1k/scripts/export_candidates.py --config ctspine1k/detector_cfg/ctspine1k_detector.yaml --split all --batch 8 --shard 3/4 --output ctspine1k/work/shard3.json.gz
# 反复崩的分片可以一例一进程跑，最后合并：
python ctspine1k/scripts/export_candidates.py --config ... --only <病例名> --output ctspine1k/work/one/<病例名>.json.gz
python ctspine1k/scripts/export_candidates.py --merge ctspine1k/work/shard3.json.gz ... --output ctspine1k/outputs/yolo_cache_ctspine1k.json.gz

# 4. 转成 GNN 输入（在 baseline-main 下）
python prepare_data.py --cache ../detector-tools/outputs/ctspine1k_cache.json.gz `
  --splits-dir ../ctspine1k/dataset/ct_gnn/splits --categories data/categories.json `
  --output data_ctspine1k

# 5. 从头训练 + 测试（复制 config.yaml 改 data_dir / output_dir）
python train.py --config config_ctspine1k.yaml
python predict.py --config config_ctspine1k.yaml --split public
```

## 五、决策记录

| 决策 | 选择 | 理由 |
| --- | --- | --- |
| 切片轴抽层 | **沿用课程包规则**：有效间距 = 4 × 本例原始左右采样间距（`stride=4`），逐例推算 | 课程包 `annots/*.json` 里的 `anisotropy_sampling: verse19-pir-center-stride-v1, stride=4, offset=2` 就是这条规则；实测老师 120 例的切片轴间距因此是 4/8/12mm 三种（62/48/10 例），并非定值。CTS 原始层内 0.7–1.0mm × 4 → 2–5mm，切片数中位 33（老师中位 38） |
| 层内重采样 | xy 统一 1mm，与基线一致 | 基线 `ReadImage(new_direction="PIR", new_spacing=[1,1])` 的固定动作，否则坐标不可比 |
| 强度窗 | 全卷固定窗写入 `preprocess_intensity_window` | 新数据视野差异大，逐层 min-max 会让同一病例不同层亮度跳变 |
| 类别 | 沿用课程 28 类，CTSpine1K 只有 24 类（缺 S1/T13/L6） | 类别表不能动；缺的类在 GT 中不出现，Macro-F1 只在出现的类上平均 |
| 掩膜编号 | 按全局类别序号查表（1=C1 … 24=L5） | 120 例实测：编号沿头脚方向严格递增，且各来源的取值范围与解剖部位自洽 |
| 病例子集 | 先取约 120–160 例（80/40）覆盖颈胸腰 | 全量 1005 例、约 150GB，转换 + 推理成本远超一次课程实验所需 |
| 读入方式 | 先读头信息算全局网格，再按左右薄片分块读（`read_slab`） | 16 GB 内存档位的机器上整卷读 512×512×871 会 `bad allocation`；薄片读峰值只几十 MB，且所有薄片重采样到同一全局网格，坐标一致 |
| 掩膜读入类型 | uint8（类别号只到 24） | 比 int16 省一半内存；类别号上限远小于 255 |

### 2026-12-20 转换结果（S2 完成，已按课程包 stride=4 规则重做）

- 120/120 例全部转换成功，0 失败，输出 `ctspine1k/dataset/ct_gnn`（823MB，120 张影像 + 120 份 annots）。
- 切片轴间距 1.8–5.1mm（中位 3.18，分布：2mm×4、3mm×72、4mm×32、5mm×12 例）；每例切片数 18–56，中位 **33**。
- 与老师包对照：老师 120 例切片轴 4/8/12mm（62/48/10 例），切片数 9–128、中位 38。两边规则相同（stride=4），
  差异来自源数据的存盘点：老师包的 PIR 体在左右轴上本来就采到 1/2/3mm（4×→4/8/12），CTS 原始的左右轴是层内 0.7–1.0mm（4×→2.8–4.0）。
- 层内两轴 120/120 都是 1.000±0.002mm；老师包是 116/120 精确 1.0mm，另 4 例为 0.903/0.958/0.977。
- 1 例顺序校验异常（数据集自身编号跳变，保留并标记）：`CTC-2869933960` 序列 T9→T8→T10…。
- 视觉校验：`HN_P034` 中间层叠加 13 个框（C1–T6）与 6 点轮廓，均贴在椎体上，无越界框。
- 与旧两步实现（`orient_pir` + 重采样）在重叠病例上逐一对照：层数 HN_P001 12→12、`.0001` 14→13；
  同一"框中心 vs 骨性质心偏移"指标：新 2.9/2.1px、4.9/2.3px，旧 3.0/2.1px、4.4/2.0px，**统计等价**。

### 2026-12-20 候选导出结果（S4 完成）

- `ctspine1k/outputs/yolo_cache_ctspine1k.json.gz`（36.6MB）覆盖 **120/120** 例，与 `train.txt`+`public.txt` 病例名逐一核对一致，无缺无多。
- 候选总数 **13263**，均值 110.5/例（冒烟时 `0001` 例 118 个，量级一致）；总切片 3918。缓存字段与基线 schema 相同：
  `semantic_feature` 256 维、`class_logits` 28 维、`keypoint` 6 点、`bbox_mode=xyxy`，另有 `gold_data`（每层金标框）。
- 按来源（120 例）：

  | 来源 | 例数 | 候选均值 | 最少 | 最多 |
  | --- | --- | --- | --- | --- |
  | MSD-T10 | 40 | 171.2 | 23 | 275 |
  | COLONOG | 29 | 135.4 | 109 | 174 |
  | HNSCC-3DCT-RT | 31 | 61.9 | 48 | 87 |
  | COVID-19 | 20 | 28.6 | **0** | 107 |

- **COVID-19 是明显的域外**：4 例零候选（A-0046/0096/0120/0173，全部落在 train）、1 例 2 个、2 例 3 个。
  用 `conf=0.001` 复跑 A-0173 也只有 1 个 boxes、score 0.0026，说明是冻结权重在这类肺窗 CT 上几乎不响应，
  不是阈值卡掉的；影像本身正常（已渲染该层核对，脊柱可见、金标框贴合）。public 侧最差是 A-0270 的 3 个候选，**没有零候选进 public**。
- 运行方式与两个坑：内存紧张时整卷连跑 50 例以上会 `_ArrayMemoryError`，必须分片/单例跑再 `--merge`；
  分片靠临时改写 `train.txt`/`public.txt` 实现，进程被强杀会留下残缺清单，因此脚本开跑前会先从 `splits/` 重建全量清单自愈。

## 六、已知风险（写进报告）

1. **域偏移**：参考权重在 VerSe 上训练，CTSpine1K 含造影、金属伪影、不同厂商，检测 recall 可能明显下降，节点指标会跟着掉。
   S4 已经量到最极端的一种：20 例 COVID-19 里 4 例零候选、均值只有 28.6 个候选（MSD-T10 是 171.2），
   报告里的三维指标必须连同这个前提一起解释，不能直接说"GNN 不行"。
2. **图规模**：CTSpine1K 是全脊柱长卷，抽层后单例层数可达 30–60，候选数约为基线的 3–8 倍，显存和耗时需实测。
3. **S1/T13/L6 缺失**：类别映射后只有 24 类有金标（基线 27 类），报告里必须说明指标可比性。
4. **掩膜→框**：课程金标是人工画的 6 点轮廓，掩膜转出来的框由像素外接矩形决定，框会略大（含部分皮质边缘），IoU 分布与基线不完全同源。

## 七、S5 训练与评测结果（CTSpine1K）

训练与评测配置与 A 基线逐项一致，只换 `data_dir` / `output_dir`（`A_baseline-main/config_ctspine1k.yaml`）。
10 轮、312.9 s、参数 4,164,284；产物在 `ctspine1k/runs/gnn_ctspine1k/`。

| 指标 | A（VerSe19） | D（CTSpine1K） |
| --- | --- | --- |
| 节点准确率 | 0.7421 | 0.6568 |
| 前景 Macro-F1 | 0.6689（25 类） | 0.5218（23 类） |
| 逐切片检测 F1 | 0.7340 | 0.0381 |
| 三维 F1@20mm | 0.8257 | 0.3043 |
| 命中误差均值 | 5.38 mm | 15.94 mm |

按来源（public 40 例）：

| 来源 | 例数 | 切片 F1 | 三维 F1@20mm |
| --- | --- | --- | --- |
| COLONOG | 10 | 0.094 | 0.547 |
| HNSCC-3DCT-RT | 10 | 0.004 | 0.340 |
| MSD-T10 | 14 | 0.034 | 0.245 |
| COVID-19 | 6 | 0.001 | 0.035 |

**指标塌陷的根因已定位：金标框定义不同，不是流水线故障。** 冻结检测器在 CTS 上的候选置信度（0.699／>0.25 占 87.8%）
与框尺寸（33×28 px）和 VerSe 侧（0.701／88.3%、32×28 px）同级，但它输出的是**椎体**框，
而我们从掩膜派生的金标框把椎弓根与棘突一并包住（宽 41 vs 33 px，中心沿 A–P 偏 12–14 px，面积比 0.46）。
VerSe 人工 6 点画的是椎体轮廓，CTSpine1K 官方标注是整块椎骨掩膜——这是两份数据集标注规范的差异。
完整证据链、三层指标为何分层下滑、以及"是否改椎体口径重跑"的决策点，见 `docs/结果与诊断.md`。

## 八、第二轮：椎体口径（与第七节并列汇报，两套结果都保留）

第七节的整骨口径结果原样保留在 `runs/gnn_ctspine1k/`；第二轮把金标改成**椎体口径**后重训，
产物在 `runs/gnn_ctspine1k_body/`，配置 `A_baseline-main/config_ctspine1k_body.yaml`。

- 框派生：`scripts/make_body_annots.py`，对每层掩膜做半径 R=6 mm 的**形态学开运算**削掉椎弓/棘突，
  取最大连通域的外接矩形（为什么不用椎管切、为什么取 6 mm，见 `docs/结果与诊断.md` 第六节）。
  检测器缓存与影像完全复用，未重跑 YOLO。
- 效果：与最佳候选的 IoU 中位 0.281 → 0.681，切片 F1 0.038 → 0.487，三维 F1@20mm 0.304 → 0.455，
  命中误差 15.94 → 9.07 mm；节点准确率 0.657 → 0.674。
- 口径说明：三个臂的 GT 框数不同（VerSe 2,845 / 整骨 9,770 / 椎体 5,008），指标分母不可比，
  只能读"同一分母下两轮的改进量"，详见文档第六节结论。
