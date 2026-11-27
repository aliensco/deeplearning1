"""读取冻结检测器输出；输入和 GT 分目录，纯推理不读取 GT。"""
import gzip
import json
from pathlib import Path
import yaml


def load_config(path):
    path=Path(path).resolve()
    cfg=yaml.safe_load(path.read_text(encoding='utf-8'))
    for key in ['data_dir','output_dir']:
        cfg[key]=str((path.parent/cfg[key]).resolve())
    return cfg


def read_json(path):
    path=Path(path)
    if path.suffix=='.gz':
        with gzip.open(path,'rt',encoding='utf-8') as f:
            return json.load(f)
    return json.loads(path.read_text(encoding='utf-8'))


def names(data_dir,split):
    values=(Path(data_dir)/'splits'/f'{split}.txt').read_text().splitlines()
    if not values or len(values)!=len(set(values)):
        raise ValueError('划分清单为空或有重复')
    return values


def load_cases(data_dir,split,with_labels=False):
    data_dir=Path(data_dir)
    cases={}
    # split 清单决定病例范围及遍历顺序，输入 JSON 保存冻结检测器候选。
    for name in names(data_dir,split):
        case=read_json(data_dir/'inputs'/f'{name}.json.gz')
        if 'gold_data' in case:
            raise ValueError('输入目录中不能包含 gold_data')
        # 训练显式合并 GT；预测只载入候选，评分阶段再单独读取 GT。
        if with_labels:
            case['gold_data']=read_json(data_dir/'labels'/f'{name}.json.gz')
        cases[name]=case
    return cases
