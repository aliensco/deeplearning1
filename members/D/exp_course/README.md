# 成员D：CTSpine1K数据集适配实验（提高题2）

方案命名：**plan A** 为整骨掩膜派生框方案，**plan B** 为半径 6 像素开运算派生近似框方案。“轮”仅用于训练轮次。现有目录与配置文件名保持不变；历史原文归档中的旧称谓分别对应这两个方案。

本目录是可独立运行的交接副本。包含课程GNN代码、CTSpine1K选定120例的候选输入与两种标签、固定80/40划分、plan A 和 plan B 训练的第10轮权重、训练记录与汇总结果，以及原始数据转换和检测器导出脚本。没有包含审计材料或原始CT。

plan A 为整骨掩膜外接框，plan B 为半径6像素的二维开运算近似框。plan B 属于探索结果，不等同于经人工验证的椎体标注。plan A 和 plan B 改变了监督和参考目标集合，因此不能将分数变化全部解释为模型能力提升。

## 1. 环境与运行目录

运行的依赖环境与老师给的环境配置相同，使用Python 3.10。所有命令从本README所在目录执行。项目所在完整路径建议只含英文字符，避免Windows下医学影像读写兼容问题。

```powershell
conda create -n D_ctspine1k python=3.10 -y
conda activate D_ctspine1k
python -m pip install -r requirements.txt
```

只有GNN训练和评分时，也可只安装 `A_baseline-main/requirements.txt`。实际实验使用PyTorch 2.9.1+cu128；若需要GPU，应按本机驱动和PyTorch安装说明安装匹配的CUDA构建。依赖文件固定包版本，不会自动保证CUDA变体相同。

## 2. 直接加载交付权重评分

```powershell
python A_baseline-main/predict.py --config A_baseline-main/config_ctspine1k.yaml --split public --output-dir local_runs/whole_prediction
python A_baseline-main/predict.py --config A_baseline-main/config_ctspine1k_body.yaml --split public --output-dir local_runs/opening_prediction
```

程序读取输入和权重，生成逐节点概率npz、三维代理JSON、metrics.json和per_case.json。评分时才读取labels，模型前向不读取GT。输出写入新目录，保留交付结果。

## 3. 重新训练GNN

```powershell
python A_baseline-main/train.py --config A_baseline-main/config_ctspine1k_retrain.yaml
python A_baseline-main/predict.py --config A_baseline-main/config_ctspine1k_retrain.yaml --split public
python A_baseline-main/train.py --config A_baseline-main/config_ctspine1k_body_retrain.yaml
python A_baseline-main/predict.py --config A_baseline-main/config_ctspine1k_body_retrain.yaml --split public
```

重训配置仅将输出改到local_runs，其他超参与原实验一致。若已有last.pt，训练会拒绝覆盖，应复制配置并换新output_dir。配置中的data_dir/output_dir相对配置文件位置解析；命令行其他路径相对当前目录。相同配置不保证不同设备上数值逐位相同。

## 4. 从原始CT重新构建数据（可选）

日常GNN训练和评分不需要这一步。原始CT和分割掩膜体积约13GB，按固定清单下载，不放进Git。下载版本固定为 `9b454add169b94f2c322ad6f08b66823975e8dbd`。

```powershell
python ctspine1k/scripts/download_ctspine1k.py --cases ctspine1k/dataset/_meta/cases_120.txt --out ctspine1k/dataset/raw --mirror
python ctspine1k/scripts/prepare_ctspine1k.py --raw ctspine1k/dataset/raw --out reproduction/ct_gnn
python ctspine1k/scripts/make_splits.py --meta reproduction/ct_gnn/meta.csv --out reproduction/ct_gnn
python ctspine1k/scripts/make_detector_lists.py --data-dir reproduction/ct_gnn --cfg-dir reproduction/detector_cfg
python ctspine1k/scripts/export_candidates.py --config reproduction/detector_cfg/ctspine1k_detector.yaml --output reproduction/whole_cache.json.gz --batch 8
python A_baseline-main/prepare_data.py --cache reproduction/whole_cache.json.gz --splits-dir reproduction/ct_gnn/splits --categories ctspine1k/dataset/gnn_input/categories.json --output reproduction/gnn_input
```

转换脚本默认stride=4，影像线性插值、掩膜最近邻；当前预处理利用参考掩膜确定左右裁剪范围，应视为带标注辅助裁剪的课程数据构建，不是原始CT全流程无需标签的部署方案。

固定划分读取 `ctspine1k/dataset/_meta/reported_split.json`，精确重放 plan A 和 plan B 已报告清单；不按当前meta重新随机划分。病例标识互斥已核验，真实患者唯一性依赖来源的一病例一患者假设。

检测器参考权重已随本目录提供，约85MiB。显存/内存不足时可用--only或--shard分批导出，每次指定独立--output，最后--merge合并。分片不会改写病例清单。

## 5. 重现 plan B 历史标签（可选）

生成 plan B 标签需要原始掩膜和 plan A 转换的annots，不是直接对GNN输入操作。脚本默认读取 `ctspine1k/dataset/ct_gnn/images/annots/`，本交接版不包含该批转换影像/标注，需要独立转换一次：

```powershell
# 本目录已提供meta和splits，但没有images；以下只创建缺少的影像/annots
python ctspine1k/scripts/prepare_ctspine1k.py --raw ctspine1k/dataset/raw --out ctspine1k/dataset/ct_gnn
python ctspine1k/scripts/export_candidates.py --config ctspine1k/detector_cfg/ctspine1k_detector.yaml --output reproduction/whole_cache_for_opening.json.gz --batch 8
python ctspine1k/scripts/make_body_annots.py --mode body --radius 6 --cache reproduction/whole_cache_for_opening.json.gz --accept-approximation --allow-entire-vertebra-removal --out reproduction/opening_cache.json.gz
python A_baseline-main/prepare_data.py --cache reproduction/opening_cache.json.gz --splits-dir ctspine1k/dataset/ct_gnn/splits --categories ctspine1k/dataset/gnn_input/categories.json --output reproduction/gnn_input_body
```

确认参数只表明重现历史近似方案，不证明标签正确。开运算根据厚度去除区域，不识别解剖完整性；新缓存附带逐例变更记录，已有输出拒绝覆盖。Public三维目标从517节变为476节，其中多数消失标签接触原始扫描边界，也存在内部标签消失。按当前工作决定保留 plan A 和 plan B，不在此交接中另造新版标签。

## 6. 结果与交付内容

| Public指标 | 整骨派生框 | 开运算派生框 |
| --- | ---: | ---: |
| 节点准确率 | 0.656754 | 0.674234 |
| 前景Macro-F1 | 0.521839 | 0.550629 |
| 切片检测F1 | 0.038077 | 0.487454 |
| 三维代理F1@20mm | 0.304251 | 0.454756 |
| 二维参考框数 | 9770 | 5008 |
| 三维参考椎骨数 | 517 | 476 |

节点参考匹配IoU≥0.25；切片检测同类IoU≥0.5；三维代理同类距离≤20毫米。三维参考中心按标注切片框中心毫米坐标等权平均，不是官方VerSe中心协议。每轮训练清单80例，其中4例没有候选、不产生更新；Public40例。

| 目录 | 内容 |
| --- | --- |
| A_baseline-main | 共享基线模型、训练/评分代码、plan A 和 plan B 原配置及独立重训配置 |
| ctspine1k/dataset/gnn_input* | plan A 和 plan B 可直接使用的输入、标签、固定划分和类别表 |
| ctspine1k/dataset/_meta | 病例清单、来源及固定划分文件 |
| ctspine1k/runs | plan A 和 plan B 权重、历史日志、原运行记录和汇总结果 |
| ctspine1k/scripts | 下载、转换、划分重放、候选导出及历史开运算脚本 |
| detector-tools | 冻结检测器实现、依赖和参考权重 |

run.json及权重内部可能记录原运行机器的绝对路径，保留作为历史信息；当前加载入口使用本目录配置路径。预测npz和三维逐例输出可由权重重新生成，未重复交付。原始文件获取和再分发仍应遵守课程及数据源约定。

交接目录不含本地审计报告、复核表、历史文档副本和测试临时产物。源码相对原工作仅作依赖路径适配，未改变模型或标签核心方法。
