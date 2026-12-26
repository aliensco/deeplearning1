# CTSpine1K 目录清单

本目录保存成员D的CTSpine1K适配数据、脚本、检测器配置与已有结果。**plan A**为整骨掩膜派生框，**plan B**为半径6像素开运算派生近似框；两者共用固定80例训练、40例Public验证划分。

## 子目录与文件清单

以下清单对应当前目录实际内容。对于按病例重复的文件，使用`<case>`表示病例名，不逐一列出120个名称；`.json.gz`为压缩JSON，`.pt`为模型权重，`.npz`为数组文件。各病例的具体名单见`dataset/_meta/cases_120.txt`。

| 子目录或文件 | 内容与用途 |
| --- | --- |
| `README.md` | 本目录导航、文件清单和使用入口。 |
| `scripts/` | 数据下载、转换、划分、候选导出和分析代码；逐文件说明见[scripts/README.md](scripts/README.md)。 |
| `detector_cfg/ctspine1k_detector.yaml` | 冻结检测器的输入位置、参考权重、推理参数和缓存位置。 |
| `dataset/_meta/cases_120.txt` | 120例固定病例名单。 |
| `dataset/_meta/cases_120_src.tsv` | 病例与原始数据来源的对应表。 |
| `dataset/ct_gnn/meta.csv` | 各病例转换后的切片数、间距、类别覆盖及检查结果。 |
| `dataset/ct_gnn/splits/train.txt`、`public.txt` | 已报告的80/40病例划分，病例名不带影像后缀。 |
| `dataset/gnn_input/` | plan A的可运行GNN数据目录。 |
| `dataset/gnn_input_body/` | plan B的可运行GNN数据目录。 |
| 上述两个目录中的`inputs/<case>.json.gz` | 候选框、视觉特征、分类向量和影像元信息；模型输入不含参考标签。 |
| 上述两个目录中的`labels/<case>.json.gz` | 对应方案的逐切片参考框与类别。 |
| 上述两个目录中的`splits/train.txt`、`public.txt` | 训练/验证病例清单，与已报告划分一致。 |
| 上述两个目录中的`categories.json` | 课程28类输出的固定顺序。 |
| `runs/gnn_ctspine1k/` | plan A已有训练与评估结果。 |
| `runs/gnn_ctspine1k_body/` | plan B已有训练与评估结果。 |
| 上述两个结果目录中的`last.pt` | 对应方案第10个训练轮次保存的模型权重。 |
| 上述两个结果目录中的`history.csv` | 每个训练轮次的损失、准确率与累计用时。 |
| 上述两个结果目录中的`run.json` | 历史训练配置、运行环境和文件摘要；历史机器路径不作为当前运行入口。 |
| 上述两个结果目录中的`public/metrics.json` | Public汇总指标和节点混淆矩阵。 |
| 上述两个结果目录中的`public/per_case.json` | 逐病例二维检测和三维定位计数。 |
| `dataset/_meta/reported_split.json` | 运行依赖：精确重放已报告划分的病例、顺序和文本。 |

本交接目录没有原始CT、转换影像、检测器缓存及审计目录。已有候选输入足以训练和评分；从原始CT重建时，脚本会在指定的新输出位置生成缺少的文件。

## 运行入口

环境安装、已有权重评分、独立重训练和原始CT重建命令，统一见[仓库根README](../README.md)。必须从仓库根运行示例命令，而不是在本目录或scripts目录直接省略路径执行。

训练和推理入口位于`../A_baseline-main/`，冻结检测器代码与参考权重位于`../detector-tools/`。数据目录和输出目录的配置路径相对配置文件解析；不要随意改目录名。

plan B属于探索方法，标签范围和三维参考目标数与plan A不同，不能将两个方案的分数差全部解释为模型能力提升。详细限制见仓库根README。已有标签、权重与结果保留，重训练使用独立输出目录。
