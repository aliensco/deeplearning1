# scripts 源代码文件说明

本目录保存CTSpine1K数据适配与实验辅助脚本。plan A指整骨掩膜派生框，plan B指半径6像素开运算派生近似框；“轮”仅表示训练轮次。

## 源代码清单

下表每行对应本目录实际存在的一个Python文件。

| 源代码文件 | 功能 |
| --- | --- |
| [class_subset_f1.py](class_subset_f1.py) | 从指标文件的混淆矩阵计算逐类F1、原口径宏平均F1，以及多套结果实际共有类别的宏平均F1。 |
| [download_ctspine1k.py](download_ctspine1k.py) | 根据病例清单下载固定版本的CTSpine1K影像与掩膜，支持镜像和仅打印下载计划，并检查缺失文件。 |
| [export_candidates.py](export_candidates.py) | 用课程冻结检测器从影像导出候选框、256维视觉特征和28维分类向量；支持路径预检查、单例、分片及缓存合并，不改写划分清单。 |
| [make_body_annots.py](make_body_annots.py) | 从原始掩膜重建plan A框，或用逐切片开运算和最大连通域生成plan B近似框；支持双向核对、整节消失记录和防覆盖。 |
| [make_detector_lists.py](make_detector_lists.py) | 把固定病例划分转换成检测器所需的文件名清单，并生成影像、权重和缓存路径正确的检测器配置。 |
| [make_splits.py](make_splits.py) | 默认重放已报告的80例训练、40例Public清单；显式指定新实验时，按病例标识及来源、椎段分层建立新划分并记录依据。 |
| [prepare_ctspine1k.py](prepare_ctspine1k.py) | 检查影像与掩膜的物理空间，重采样到PIR矢状位网格，将整骨掩膜转换为plan A逐层框和六点，并保存影像、标注和元信息；裁剪范围使用参考掩膜。 |
| [summarize_by_source.py](summarize_by_source.py) | 将逐病例结果与来源表对应，按四种数据来源累计检测计数，再计算各来源的精确率、召回率和F1。 |

## 使用关系与注意事项

完整数据构建顺序：下载 → 影像和掩膜转换 → 固定划分重放 → 检测器清单与配置 → 候选导出。plan B额外重新派生标签；最终由仓库根的`A_baseline-main/prepare_data.py`整理GNN输入，由`train.py`和`predict.py`训练、评分。

`make_splits.py`默认读取[固定划分文件](../dataset/_meta/reported_split.json)。`make_body_annots.py`复用`prepare_ctspine1k.py`中的几何和框派生函数；两者应一起保留。检测器导出依赖仓库根`detector-tools/`代码和参考权重。

建议从仓库根目录执行命令，运行示例见[上一级README](../README.md)。已有数据、权重及缓存不要覆盖；plan B是形态学近似，不等于经过人工校注的椎体标签。只有已有候选输入时，不需要运行原始CT转换与导出脚本。
