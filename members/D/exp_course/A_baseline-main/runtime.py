"""设备选择、随机种子设置与模型配置。"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
from pathlib import Path
import random
import numpy as np
import torch
import math_utils
from model import MainModel


def setup(cfg):
    device=cfg['device']
    if device=='auto':
        device='cuda:0' if torch.cuda.is_available() else 'cpu'
    device=torch.device(device)
    torch.set_num_threads(cfg['num_threads'])
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    math_utils.DEVICE=device
    return device


def categories(data_dir):
    return json.loads((Path(data_dir)/'categories.json').read_text())


def model_config(cfg,cats,device):
    # 将课程 YAML 映射到模型内部设置；类别索引由 categories.json 决定。
    m=cfg['model']
    return dict(DEVICE=str(device),PLOTS=False,DATA=dict(CATEGORIES=cats,KPT_SHAPE=[6,2],L6T13='DEFAULT'),
                TRAIN=dict(PRETRAIN_EPOCHS=0),
                ABLATION=dict(use_pos_emb=True,use_proxy_pred=True,use_slcl_loss=m['use_slcl_loss'],
                              order_loss_weight=m['order_loss_weight']),
                REFINE_CFG=dict(NUM_LAYERS=m['num_layers'],SPLINE_ORDER=m['spline_order'],
                                SEMANTIC_FEATURE_DIM=256,USE_CCGC=True,EDGE_DIRECTION='receiver',
                                CCHGC_D0=m['graph_distance'],COST_THRESHOLD=0.75,
                                PRIOR_GUIDED_PROXY_INIT=True,PROXY_FEATURE_INIT='evidence_fallback_pooled',
                                PROXY_CLASS_PRIOR_WEIGHT=0.1,PROXY_POSITION_PRIOR_WEIGHT=0.1,
                                ASSIGNMENT_PRIOR_LAYER_WEIGHTS=[0.0],INTERMEDIATE_CE_LAYER_WEIGHTS=[0.0],
                                MESSAGE_MODE='shared_dominant_factor',PROXY_ASSIGNMENT_SOURCE='shared_kasew',
                                SHADOW_STRUCTURE_DIAGNOSTICS=False))


def build(cfg,cats,device):
    return MainModel(model_config(cfg,cats,device))


def load_checkpoint(path,device):
    # 按权重携带的配置和类别顺序重建架构，再严格检查参数能否逐项加载。
    payload=torch.load(path,map_location='cpu',weights_only=True)
    cfg=payload['config'];cats=payload['categories']
    model=build(cfg,cats,device)
    model.load_state_dict(payload['model'],strict=True)
    return model.eval(),payload
