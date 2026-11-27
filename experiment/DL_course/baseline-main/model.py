"""基于图神经网络的组织关系建模。

输入候选框的视觉特征与三维位置，通过KAN关系核进行节点间消息传递，
并更新解剖代理节点的特征、坐标和类别归属。模型参数见config.yaml。
"""
import math
import warnings
import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from pathlib import Path
from typing import Dict
from math_utils import IOU, greedy_match
EPS = 1e-09
NODE_META_DIM = 23
PAPER_POSITION_DIM = 3
DEFAULT_CATEGORIES = ['BG', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'S1', 'T13']

def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if hasattr(cfg, 'get'):
        return cfg.get(key, default)
    return getattr(cfg, key, default)

def _float_list(value, *, length, default=0.0):
    """Parse a scalar/list config into one non-negative weight per GNN layer."""
    if isinstance(value, str):
        values = [float(item.strip()) for item in value.split(',') if item.strip()]
    elif isinstance(value, (list, tuple)):
        values = [float(item) for item in value]
    elif value is None:
        values = []
    else:
        values = [float(value)]
    if not values:
        values = [float(default)]
    if len(values) == 1:
        values = values * int(length)
    if len(values) != int(length):
        raise ValueError(f'expected one assignment-prior weight per layer ({length}), got {values}')
    if min(values) < 0:
        raise ValueError('assignment-prior layer weights must be non-negative')
    return values

def _normalise_categories(categories):
    if categories is None:
        categories = DEFAULT_CATEGORIES
    if isinstance(categories, dict):
        if all((isinstance(v, (int, np.integer)) for v in categories.values())):
            label2class = [None] * (max((int(v) for v in categories.values())) + 1)
            for (name, idx) in categories.items():
                label2class[int(idx)] = name
            label2class = [str(i) if name is None else name for (i, name) in enumerate(label2class)]
            return (label2class, {name: idx for (idx, name) in enumerate(label2class)})

        def sort_key(item):
            (key, _) = item
            try:
                return (0, int(key))
            except (TypeError, ValueError):
                return (1, str(key))
        items = sorted(categories.items(), key=sort_key)
        label2class = [name for (_, name) in items]
        return (label2class, {name: idx for (idx, name) in enumerate(label2class)})
    label2class = list(categories)
    return (label2class, {name: idx for (idx, name) in enumerate(label2class)})

def shadow_topz_membership(assignment, proxy_node_mask=None, node_slice_ids=None, threshold=0.05, top_z=0):
    """Compute WTA/threshold/Top-Z masks for detached diagnostics only."""
    if assignment.numel() == 0:
        return assignment
    legal = None
    if proxy_node_mask is not None:
        legal = proxy_node_mask.to(device=assignment.device, dtype=torch.bool)
        assignment = assignment.masked_fill(~legal, 0.0)
    winner = assignment.argmax(dim=1)
    confidence = assignment.gather(1, winner.unsqueeze(1)).squeeze(1)
    selected = torch.zeros_like(assignment, dtype=torch.bool)
    selected.scatter_(1, winner.unsqueeze(1), confidence.ge(float(threshold)).unsqueeze(1))
    if legal is not None:
        selected &= legal
    fixed_top_z = int(top_z) if int(top_z) > 0 else None
    for proxy_id in range(assignment.shape[1]):
        if legal is None:
            legal_nodes = torch.ones(assignment.shape[0], dtype=torch.bool, device=assignment.device)
        else:
            legal_nodes = legal[:, proxy_id]
        if fixed_top_z is not None:
            limit = fixed_top_z
        elif node_slice_ids is not None and node_slice_ids.numel() > 0:
            slices = node_slice_ids[legal_nodes]
            limit = max(int(torch.unique(slices).numel()), 1) if slices.numel() else 1
        else:
            limit = max(int(legal_nodes.sum().item()), 1)
        candidates = torch.where(selected[:, proxy_id])[0]
        if candidates.numel() > limit:
            keep_local = torch.topk(assignment[candidates, proxy_id], k=limit, largest=True).indices
            keep = torch.zeros_like(candidates, dtype=torch.bool)
            keep[keep_local] = True
            selected[candidates, proxy_id] &= keep
    return assignment * selected.to(dtype=assignment.dtype)

# 位置编码：将三维空间位置映射到与视觉特征可拼接的向量。
class PositionEmbedding(tnn.Module):
    """3D位置编码（可选，文档未要求但保留作为增强）"""

    def __init__(self, pe_dim=64, device=None):
        super().__init__()
        self.pe_dim = pe_dim
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dim_per_coord = max(1, (self.pe_dim - 3) // 6 + 1)
        div_term = torch.exp(torch.arange(0, self.dim_per_coord) * (-math.log(10000.0) / self.dim_per_coord))
        self.register_buffer('div_term', div_term)
        self.hash_levels = 8
        self.hash_table_size = 2 ** 16
        self.hash_feature_dim = self.pe_dim // self.hash_levels
        self.hash_table = tnn.Parameter(torch.randn(self.hash_table_size, self.hash_feature_dim) * 0.01)
        self.register_buffer('resolutions', 2.0 ** torch.linspace(1.0, 8.0, self.hash_levels))

    def forward(self, position, mode='sincos', group_ids=None, normalize=True):
        N = position.size(0)
        if not normalize:
            if mode == 'sincos':
                return self.sine_cosine_encoding(position)
            if mode == 'learn':
                return self.hash_encoding(position)
            raise ValueError(f'未知的位置编码模式: {mode}')
        if group_ids is None:
            if N <= 1:
                mean = torch.zeros_like(position)
                std = torch.ones_like(position) * 1e-06
            else:
                mean = position.mean(dim=0, keepdim=True)
                std = position.std(dim=0, keepdim=True).clamp(min=1e-06)
        else:
            group_ids = group_ids.to(device=position.device).reshape(-1)
            if group_ids.numel() != N:
                raise ValueError('group_ids must contain one id per position')
            mean = torch.zeros_like(position)
            std = torch.ones_like(position)
            for group_id in torch.unique(group_ids):
                mask = group_ids.eq(group_id)
                group_position = position[mask]
                if group_position.shape[0] <= 1:
                    mean[mask] = 0.0
                    std[mask] = 1e-06
                else:
                    mean[mask] = group_position.mean(dim=0, keepdim=True)
                    std[mask] = group_position.std(dim=0, keepdim=True).clamp(min=1e-06)
        position_norm = (position - mean) / std
        if mode == 'sincos':
            return self.sine_cosine_encoding(position_norm)
        elif mode == 'learn':
            return self.hash_encoding(position_norm)
        else:
            raise ValueError(f'未知的位置编码模式: {mode}')

    def sine_cosine_encoding(self, coords):
        coords_expanded = coords.unsqueeze(-1)
        coords_freq = coords_expanded * self.div_term.unsqueeze(0).unsqueeze(0)
        sin_enc = torch.sin(coords_freq * math.pi)
        cos_enc = torch.cos(coords_freq * math.pi)
        encodings = torch.cat([sin_enc, cos_enc], dim=-1).reshape(coords.shape[0], -1)
        final_enc = torch.cat([coords, encodings], dim=1)
        return final_enc[:, :self.pe_dim]

    def hash_encoding(self, coords):
        N = coords.shape[0]
        coords_expanded = coords.unsqueeze(-1)
        grid_coords = (coords_expanded * self.resolutions.unsqueeze(0).unsqueeze(0)).long()
        (x, y, z) = (grid_coords[:, 0, :], grid_coords[:, 1, :], grid_coords[:, 2, :])
        hash_val = x * 73856093 ^ y * 19349663 ^ z * 83492791
        hash_idx = hash_val % self.hash_table_size
        hash_feat = self.hash_table[hash_idx].reshape(N, -1)
        if hash_feat.shape[1] < self.pe_dim:
            pad = torch.zeros(N, self.pe_dim - hash_feat.shape[1], device=self.device)
            hash_feat = torch.cat([hash_feat, pad], dim=1)
        return hash_feat[:, :self.pe_dim]

# KAN线性层由基础激活分支与B样条分支相加组成。
class KANLinear(tnn.Module):

    def __init__(self, in_features, out_features, grid_size=3, spline_order=4, scale_noise=0.01, scale_base=1.0, scale_spline=0.1, enable_standalone_scale_spline=False, base_activation=tnn.SiLU, grid_eps=0.05, grid_range=[-1, 1]):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.grid_range = grid_range
        self.spline_order = spline_order
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]).expand(in_features, -1).contiguous()
        self.register_buffer('grid', grid)
        self.base_weight = tnn.Parameter(torch.randn(out_features, in_features, device=self.grid.device) * 0.01)
        self.spline_weight = tnn.Parameter(torch.randn(out_features, in_features, grid_size + spline_order, device=self.grid.device) * 0.01)
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps
        self.register_buffer('last_out_of_grid_fraction', torch.zeros(()), persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        tnn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        tnn.init.normal_(self.spline_weight, std=self.scale_spline * 0.01)

    def b_splines(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        if x.size(0) == 0:
            return x.new_zeros(0, self.in_features, self.grid_size + self.spline_order)
        grid: torch.Tensor = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (x - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)] + 1e-08) * bases[:, :, :-1] + (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:-k] + 1e-08) * bases[:, :, 1:]
        assert bases.size() == (x.size(0), self.in_features, self.grid_size + self.spline_order)
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)
        A = self.b_splines(x).transpose(0, 1)
        B = y.transpose(0, 1)
        solution = torch.linalg.lstsq(A, B, driver='gelsd').solution
        result = solution.permute(2, 0, 1)
        assert result.size() == (self.out_features, self.in_features, self.grid_size + self.spline_order)
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (self.spline_scaler.unsqueeze(-1) if self.enable_standalone_scale_spline else 1.0)

    def forward(self, x: torch.Tensor):
        assert x.size(-1) == self.in_features
        if x.numel() == 0:
            return x.new_zeros(*x.shape[:-1], self.out_features)
        if not torch.isfinite(x).all():
            raise FloatingPointError('KANLinear received NaN or Inf input')
        original_shape = x.shape
        x = x.reshape(-1, self.in_features)
        with torch.no_grad():
            outside = (x < self.grid_range[0]) | (x > self.grid_range[1])
            self.last_out_of_grid_fraction.copy_(outside.float().mean().to(self.last_out_of_grid_fraction.device))
        base_output = F.linear(self.base_activation(x), self.base_weight * self.scale_base)
        spline_output = F.linear(self.b_splines(x).view(x.size(0), -1), self.spline_weight.view(self.out_features, -1) * self.scale_spline)
        output = base_output + spline_output
        output = output.reshape(*original_shape[:-1], self.out_features)
        return output

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)
        if not self.training or batch < self.grid_size + self.spline_order:
            return
        splines = self.b_splines(x).permute(1, 0, 2)
        orig_coeff = self.scaled_spline_weight.permute(1, 2, 0)
        unreduced_spline_output = torch.bmm(splines, orig_coeff).permute(1, 0, 2)
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[torch.linspace(0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device)]
        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = torch.arange(self.grid_size + 1, dtype=torch.float32, device=x.device).unsqueeze(1) * uniform_step + x_sorted[0] - margin
        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.cat([grid[:1] - uniform_step * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1), grid, grid[-1:] + uniform_step * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1)], dim=0)
        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))

    def regularization_loss(self, regularize_activation=0.1, regularize_entropy=0.01):
        l1_fake = torch.clamp(self.spline_weight.abs().mean(-1), min=1e-08)
        regularization_loss_activation = l1_fake.sum() + 1e-08
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = torch.clamp(-torch.sum(p * torch.log(p + 1e-08)), min=0.0)
        return regularize_activation * regularization_loss_activation + regularize_entropy * regularization_loss_entropy

class KANEdgeWeight(tnn.Module):
    """
    KAN关系核：根据发送特征、接收特征和相对位置计算关系得分与消息值。

    当前路径将拼接特征投影为共享关系向量；KAN对该向量打分，
    同一向量作为消息内容，注意力权重在接收端归一化。
    """
    VALID_MESSAGE_MODES = {'legacy', 'dominant_factor', 'shared_dominant_factor'}
    VALID_FACTOR_PROJECTIONS = {'mlp', 'paper_linear'}

    def __init__(self, in_dim=256, grid_size=3, spline_order=4, use_kan=True, message_mode='legacy', dominant_factor_projection='mlp'):
        super().__init__()
        self.in_dim = in_dim
        self.geom_dim = 3
        self.message_mode = 'shared_dominant_factor'
        self.dominant_factor_projection = 'mlp'
        if 'shared_dominant_factor' not in self.VALID_MESSAGE_MODES:
            raise ValueError(f'message_mode must be one of {sorted(self.VALID_MESSAGE_MODES)}, got {message_mode!r}')
        if 'mlp' not in self.VALID_FACTOR_PROJECTIONS:
            raise ValueError(f'dominant_factor_projection must be one of {sorted(self.VALID_FACTOR_PROJECTIONS)}, got {dominant_factor_projection!r}')
        pair_dim = 2 * in_dim + self.geom_dim
        score_dim = in_dim
        if use_kan:
            self.kan = KANLinear(score_dim, 1, grid_size=grid_size, spline_order=spline_order)
        else:
            self.kan = tnn.Sequential(tnn.Linear(score_dim, in_dim), tnn.SiLU(), tnn.Linear(in_dim, 1))
        self.factor_proj = tnn.Sequential(tnn.Linear(pair_dim, in_dim), tnn.SiLU(), tnn.Linear(in_dim, in_dim))

    def forward(self, feat_a, feat_b, pos_delta):
        """Return pre-softmax score and the value carried by this relation."""
        if pos_delta.dim() == 1:
            pos_delta = pos_delta.unsqueeze(-1)
        if pos_delta.shape[-1] == 1:
            pos_delta = torch.cat([pos_delta, pos_delta.new_zeros(*pos_delta.shape[:-1], self.geom_dim - 1)], dim=-1)
        if pos_delta.shape[-1] != self.geom_dim:
            raise ValueError(f'pos_delta should have last dim {self.geom_dim}, got {pos_delta.shape[-1]}')
        # 关系核同时接收发送端、接收端特征及相对三维位置；KAN 产生标量关系分数。
        pair_feat = torch.cat([torch.tanh(feat_a), torch.tanh(feat_b), torch.tanh(pos_delta)], dim=-1)
        dominant_factor = None if self.factor_proj is None else self.factor_proj(pair_feat)
        score_input = dominant_factor
        edge_score = self.kan(score_input).squeeze(-1)
        message_value = feat_a if dominant_factor is None else dominant_factor
        return (edge_score, message_value)

def normalize_node_edge_attention(edge_scores, dst, num_nodes, edge_type=None, separate_edge_types=False):
    """Softmax incoming edges jointly, or within intra/inter-slice groups.

    Separate normalization gives each available relation type equal total
    mass. A receiver with only one type still gets total mass one.
    """
    if separate_edge_types and edge_type is not None:
        relation = edge_type.long()
        if bool(((relation != 0) & (relation != 1)).any()):
            raise ValueError('edge_type must be 0 (intra) or 1 (inter)')
        bucket = dst * 2 + relation
        max_scores = edge_scores.new_full((num_nodes * 2,), -torch.inf)
        max_scores.scatter_reduce_(0, bucket, edge_scores, reduce='amax', include_self=False)
        max_scores = torch.where(torch.isfinite(max_scores), max_scores, torch.zeros_like(max_scores))
        exp_scores = torch.exp(edge_scores - max_scores[bucket])
        sum_exp = edge_scores.new_zeros(num_nodes * 2)
        sum_exp.scatter_add_(0, bucket, exp_scores)
        present = sum_exp.reshape(num_nodes, 2).gt(0).sum(dim=1)
        return exp_scores / sum_exp[bucket].clamp_min(EPS) / present[dst].clamp_min(1)
    max_scores = edge_scores.new_full((num_nodes,), -torch.inf)
    max_scores.scatter_reduce_(0, dst, edge_scores, reduce='amax', include_self=False)
    max_scores = torch.where(torch.isfinite(max_scores), max_scores, torch.zeros_like(max_scores))
    exp_scores = torch.exp(edge_scores - max_scores[dst])
    sum_exp = edge_scores.new_zeros(num_nodes)
    sum_exp.scatter_add_(0, dst, exp_scores)
    return exp_scores / sum_exp[dst].clamp_min(EPS)

# 一个图层依次执行节点→节点、节点→代理、代理→节点的消息传递。
class CCHGCBlock(tnn.Module):
    """
    Cross-hierarchy graph block with directionally distinct assignments.

    Node-to-proxy aggregation, node membership, and proxy-to-node attention are
    intentionally separate tensors. Proxy positions are recomputed after every
    node-to-proxy update instead of being frozen at initialization.
    """

    def __init__(self, dim=256, num_heads=4, use_kan=True, spline_order=4, message_mode='legacy', dominant_factor_projection='mlp', proxy_coordinate_update_mode='evidence_fallback', shadow_structure_diagnostics=True, shadow_proxy_assign_threshold=0.05, shadow_top_z=0, proxy_assignment_source='independent', assignment_prior_weight=0.0, separate_edge_type_normalization=False):
        super().__init__()
        self.message_mode = 'shared_dominant_factor'
        self.shadow_structure_diagnostics = False
        self.shadow_proxy_assign_threshold = float(shadow_proxy_assign_threshold)
        self.shadow_top_z = int(shadow_top_z)
        self.proxy_assignment_source = 'shared_kasew'
        self.assignment_prior_weight = 0.0
        self.separate_edge_type_normalization = False
        self.proxy_coordinate_update_mode = 'evidence_fallback'
        if not 0.0 <= self.shadow_proxy_assign_threshold <= 1.0:
            raise ValueError('shadow_proxy_assign_threshold must be in [0, 1]')
        if self.shadow_top_z < 0:
            raise ValueError('shadow_top_z must be non-negative')
        self.last_shadow_structure_diagnostics = {}
        self.last_shadow_owner = None
        kernel_kwargs = {'in_dim': dim, 'spline_order': spline_order, 'use_kan': use_kan, 'message_mode': 'shared_dominant_factor', 'dominant_factor_projection': dominant_factor_projection}
        self.edge_net = KANEdgeWeight(**kernel_kwargs)
        self.edge_net_inter = KANEdgeWeight(**kernel_kwargs)
        self.proxy_edge_net = KANEdgeWeight(**kernel_kwargs)
        self.proxy_to_node_edge_net = KANEdgeWeight(**kernel_kwargs)
        self.membership_node_norm = tnn.LayerNorm(dim)
        self.membership_proxy_norm = tnn.LayerNorm(dim)
        self.membership_node_proj = tnn.Linear(dim, dim, bias=False)
        self.membership_proxy_proj = tnn.Linear(dim, dim, bias=False)
        membership_pos_dim = max(dim // 4, 8)
        self.membership_pos_score = tnn.Sequential(tnn.Linear(3, membership_pos_dim), tnn.SiLU(), tnn.Linear(membership_pos_dim, 1))
        self.null_membership_head = tnn.Sequential(tnn.LayerNorm(dim), tnn.Linear(dim, 1))
        self.norm = tnn.LayerNorm(dim)
        self.proxy_norm = tnn.LayerNorm(dim)
        self.proxy_pair_chunk_size = 2048

    def _proxy_edge_outputs(self, kernel, feat_a, feat_b, pos_delta):
        pair_count = int(feat_a.shape[0])
        if pair_count <= self.proxy_pair_chunk_size or not self.training:
            return kernel(feat_a, feat_b, pos_delta)
        scores = []
        values = []
        for start in range(0, pair_count, self.proxy_pair_chunk_size):
            end = min(start + self.proxy_pair_chunk_size, pair_count)
            (score, value) = checkpoint(kernel, feat_a[start:end], feat_b[start:end], pos_delta[start:end], use_reentrant=False)
            scores.append(score)
            values.append(value)
        return (torch.cat(scores, dim=0), torch.cat(values, dim=0))

    @staticmethod
    def _masked_softmax(scores, mask, dim):
        if mask is None:
            return F.softmax(scores, dim=dim)
        mask = mask.to(device=scores.device, dtype=torch.bool)
        masked = scores.masked_fill(~mask, -10000.0)
        weights = F.softmax(masked, dim=dim) * mask.to(scores.dtype)
        mass = weights.sum(dim=dim, keepdim=True)
        return torch.where(mass > EPS, weights / mass.clamp_min(EPS), torch.zeros_like(weights))

    def _node_edge_outputs(self, src_feat, dst_feat, pos_delta, edge_type):
        if self.edge_net_inter is None or edge_type is None:
            return self._proxy_edge_outputs(self.edge_net, src_feat, dst_feat, pos_delta)
        scores = src_feat.new_empty(src_feat.shape[0])
        values = src_feat.new_empty(src_feat.shape)
        inter = edge_type.to(device=src_feat.device).long().eq(1)
        for (mask, kernel) in ((~inter, self.edge_net), (inter, self.edge_net_inter)):
            if bool(mask.any()):
                (relation_scores, relation_values) = self._proxy_edge_outputs(kernel, src_feat[mask], dst_feat[mask], pos_delta[mask])
                scores[mask] = relation_scores.to(dtype=scores.dtype)
                values[mask] = relation_values.to(dtype=values.dtype)
        return (scores, values)

    def _class_aligned_membership(self, node_feat, node_pos, proxy_feat, proxy_pos, proxy_node_mask):
        """Return null probability and real class-proxy membership.

        The null column is always valid. Real proxy columns are masked by
        patient so a batched node can only select the anatomical slots of its
        own scan.
        """
        num_nodes = node_feat.shape[0]
        num_proxies = proxy_feat.shape[0]
        if num_proxies == 0:
            return (node_feat.new_empty(num_nodes, 0), node_feat.new_ones(num_nodes))
        node_query = self.membership_node_proj(self.membership_node_norm(node_feat))
        proxy_key = self.membership_proxy_proj(self.membership_proxy_norm(proxy_feat))
        scores = node_query @ proxy_key.transpose(0, 1)
        scores = scores / math.sqrt(float(node_feat.shape[-1]))
        position_delta = node_pos.unsqueeze(1) - proxy_pos.unsqueeze(0)
        scores = scores + self.membership_pos_score(torch.tanh(position_delta)).squeeze(-1)
        if proxy_node_mask is None:
            real_mask = torch.ones_like(scores, dtype=torch.bool)
        else:
            real_mask = proxy_node_mask.to(device=scores.device, dtype=torch.bool)
        null_score = self.null_membership_head(node_feat).squeeze(-1)
        full_scores = torch.cat([null_score.unsqueeze(-1), scores], dim=-1)
        full_mask = torch.cat([torch.ones(num_nodes, 1, dtype=torch.bool, device=scores.device), real_mask], dim=-1)
        full_membership = self._masked_softmax(full_scores, full_mask, dim=-1)
        return (full_membership[:, 1:], full_membership[:, 0])

    def forward(self, node_feat, node_pos, proxy_feat, proxy_pos, membership_prior, edge_index, proxy_node_mask=None, edge_type=None, node_slice_ids=None, null_membership_prior=None):
        """
        membership_prior is used only to initialize the input proxy states.
        Each layer recomputes class-aligned membership independently, without
        recursively adding log(previous_membership), so early mistakes remain
        correctable.
        """
        (num_nodes, channels) = node_feat.shape
        num_proxies = proxy_feat.shape[0]
        (src, dst) = edge_index
        if proxy_node_mask is not None:
            proxy_node_mask = proxy_node_mask.to(device=node_feat.device, dtype=torch.bool)
        if src.numel() > 0:
            (edge_scores, edge_values) = self._node_edge_outputs(node_feat[src], node_feat[dst], node_pos[src] - node_pos[dst], edge_type)
            edge_scores = edge_scores.float()
            # 对指向同一接收节点的边做softmax，控制邻居消息的相对贡献。
            edge_attention = normalize_node_edge_attention(edge_scores, dst, num_nodes, edge_type, False)
            msg_n2n = node_feat.new_zeros(num_nodes, channels)
            msg_n2n.index_add_(0, dst, edge_attention.unsqueeze(-1) * edge_values)
        else:
            edge_scores = node_feat.new_empty(0)
            msg_n2n = node_feat.new_zeros(num_nodes, channels)
        if num_proxies > 0:
            if proxy_node_mask is None:
                pair_node = torch.arange(num_nodes, device=node_feat.device).repeat_interleave(num_proxies)
                pair_proxy = torch.arange(num_proxies, device=node_feat.device).repeat(num_nodes)
            else:
                (pair_node, pair_proxy) = torch.where(proxy_node_mask)
            (n2p_pair_scores, n2p_pair_values) = self._proxy_edge_outputs(self.proxy_edge_net, node_feat[pair_node], proxy_feat[pair_proxy], node_pos[pair_node] - proxy_pos[pair_proxy])
            n2p_scores = node_feat.new_zeros(num_nodes, num_proxies)
            n2p_scores[pair_node, pair_proxy] = n2p_pair_scores.to(dtype=n2p_scores.dtype)
            effective_n2p_scores = n2p_scores
            null_score = self.null_membership_head(node_feat).squeeze(-1)
            real_mask = torch.ones_like(effective_n2p_scores, dtype=torch.bool) if proxy_node_mask is None else proxy_node_mask.to(device=effective_n2p_scores.device, dtype=torch.bool)
            full_scores = torch.cat([null_score.unsqueeze(-1), effective_n2p_scores], dim=-1)
            full_mask = torch.cat([torch.ones(num_nodes, 1, dtype=torch.bool, device=effective_n2p_scores.device), real_mask], dim=-1)
            # 每个节点在背景槽与本病例解剖代理之间分配概率，总和为1。
            full_membership = self._masked_softmax(full_scores, full_mask, dim=-1)
            membership = full_membership[:, 1:]
            null_membership = full_membership[:, 0]
            assignment_scores = effective_n2p_scores
            structure_assignment = self._masked_softmax(assignment_scores, proxy_node_mask, dim=1)
            self.last_shadow_owner = None
            self.last_shadow_structure_diagnostics = {}
            # 按代理归一化节点贡献；病例掩码阻止不同CT之间相互传递信息。
            aggregation_attention = self._masked_softmax(assignment_scores, proxy_node_mask, dim=0)
            gated_aggregation = aggregation_attention * membership
            proxy_message = node_feat.new_zeros(num_proxies, channels)
            proxy_message.index_add_(0, pair_proxy, gated_aggregation[pair_node, pair_proxy].unsqueeze(-1) * n2p_pair_values)
            new_proxy_feat = self.proxy_norm(proxy_feat + proxy_message)
            position_mass = gated_aggregation.sum(dim=0).unsqueeze(-1)
            pooled_proxy_pos = gated_aggregation.transpose(0, 1) @ node_pos / position_mass.clamp_min(EPS)
            proxy_evidence = membership.amax(dim=0).unsqueeze(-1)
            # 代理证据弱时保留更多已有位置，避免不可靠节点主导坐标更新。
            new_proxy_pos = proxy_evidence * pooled_proxy_pos + (1.0 - proxy_evidence) * proxy_pos
            (p2n_pair_scores, p2n_pair_values) = self._proxy_edge_outputs(self.proxy_to_node_edge_net, new_proxy_feat[pair_proxy], node_feat[pair_node], new_proxy_pos[pair_proxy] - node_pos[pair_node])
            p2n_scores = node_feat.new_zeros(num_nodes, num_proxies)
            p2n_scores[pair_node, pair_proxy] = p2n_pair_scores.to(dtype=p2n_scores.dtype)
            proxy_to_node_attention = self._masked_softmax(p2n_scores, proxy_node_mask, dim=-1)
            msg_p2n = node_feat.new_zeros(num_nodes, channels)
            msg_p2n.index_add_(0, pair_node, (proxy_to_node_attention[pair_node, pair_proxy] * membership[pair_node, pair_proxy]).unsqueeze(-1) * p2n_pair_values)
        else:
            new_proxy_feat = proxy_feat
            new_proxy_pos = proxy_pos
            membership = node_feat.new_empty(num_nodes, 0)
            null_membership = node_feat.new_ones(num_nodes)
            proxy_to_node_attention = node_feat.new_empty(num_nodes, 0)
            aggregation_attention = node_feat.new_empty(num_nodes, 0)
            msg_p2n = torch.zeros_like(node_feat)
            self.last_shadow_owner = None
            self.last_shadow_structure_diagnostics = {}
        # 节点残差更新同时保留自身特征、候选邻居消息和代理回传消息。
        out = self.norm(node_feat + msg_n2n + msg_p2n)
        return (out, new_proxy_feat, new_proxy_pos, membership, null_membership, proxy_to_node_attention, edge_scores, aggregation_attention)

class OrderLoss(tnn.Module):
    """
    可微分排序损失，按 receiver 节点构造 P(v) x Q(v) 弱序 triplet。
    """

    def __init__(self, max_triplets_per_receiver=100000):
        super().__init__()
        self.max_triplets_per_receiver = max_triplets_per_receiver

    def forward(self, edge_scores, edge_weight, edge_index):
        """
        edge_scores: [E] 每条边的原始得分（未归一化）
        edge_weight: [E, *] 最后一列为边重要性，1 表示 P(v)，0 表示 Q(v)
        edge_index: [2, E] src/dst 边索引，按 dst 作为 receiver 分组
        """
        if edge_scores.numel() == 0 or edge_weight.numel() == 0 or edge_index.numel() == 0:
            return edge_scores.sum() * 0.0
        (_, dst) = edge_index
        edge_importance = edge_weight[:, -1]
        pos_mask = edge_importance > 0.5
        neg_mask = ~pos_mask
        triplet_losses = []
        for receiver in torch.unique(dst):
            receiver_mask = dst == receiver
            pos_scores = edge_scores[receiver_mask & pos_mask]
            neg_scores = edge_scores[receiver_mask & neg_mask]
            if pos_scores.numel() == 0 or neg_scores.numel() == 0:
                continue
            num_pairs = pos_scores.numel() * neg_scores.numel()
            if num_pairs > self.max_triplets_per_receiver:
                pos_idx = torch.randint(pos_scores.numel(), (self.max_triplets_per_receiver,), device=edge_scores.device)
                neg_idx = torch.randint(neg_scores.numel(), (self.max_triplets_per_receiver,), device=edge_scores.device)
                diff = pos_scores[pos_idx] - neg_scores[neg_idx]
            else:
                diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
                diff = diff.reshape(-1)
            triplet_losses.append(F.softplus(-diff))
        if not triplet_losses:
            return edge_scores.sum() * 0.0
        return torch.cat(triplet_losses).mean()

class CCKAGNN(tnn.Module):
    """多层图消息传递网络，显式维护节点到解剖代理的归属概率。"""

    def __init__(self, dim=256, num_layers=2, use_cchgc=True, use_order_loss=True, use_kan=True, use_pe=True, spline_order=4, message_mode='legacy', node_init_mode='sincos_pe', dominant_factor_projection='mlp', proxy_coordinate_update_mode='evidence_fallback', order_loss_layers='all', order_loss_layer_reduction='mean', order_max_triplets_per_receiver=100000, shadow_structure_diagnostics=True, shadow_proxy_assign_threshold=0.05, shadow_top_z=0, proxy_assignment_source='independent', assignment_prior_layer_weights=None, separate_edge_type_normalization=False):
        super().__init__()
        self.use_cchgc = use_cchgc
        self.use_order_loss = use_order_loss
        self.use_pe = use_pe
        self.message_mode = 'shared_dominant_factor'
        self.node_init_mode = 'sincos_pe'
        self.proxy_assignment_source = 'shared_kasew'
        self.order_loss_layers = str(order_loss_layers).strip().lower()
        self.order_loss_layer_reduction = str(order_loss_layer_reduction).strip().lower()
        if self.order_loss_layers not in {'all', 'last'}:
            raise ValueError("order_loss_layers must be 'all' or 'last'")
        if self.order_loss_layer_reduction not in {'mean', 'sum'}:
            raise ValueError("order_loss_layer_reduction must be 'mean' or 'sum'")
        self.input_feature_dim = int(dim)
        self.graph_dim = dim
        if self.use_pe:
            self.pe = PositionEmbedding(pe_dim=dim)
            self.proj = tnn.Linear(dim * 2, dim)
        else:
            self.pe = None
            self.proj = tnn.Identity()
        self.num_layers = num_layers
        self.assignment_prior_layer_weights = _float_list(assignment_prior_layer_weights, length=num_layers, default=0.0)
        self.cchgc_layers = tnn.ModuleList([CCHGCBlock(dim=self.graph_dim, use_kan=use_kan, spline_order=spline_order, message_mode='shared_dominant_factor', dominant_factor_projection=dominant_factor_projection, proxy_coordinate_update_mode=proxy_coordinate_update_mode, shadow_structure_diagnostics=shadow_structure_diagnostics, shadow_proxy_assign_threshold=shadow_proxy_assign_threshold, shadow_top_z=shadow_top_z, proxy_assignment_source='shared_kasew', assignment_prior_weight=self.assignment_prior_layer_weights[layer_index], separate_edge_type_normalization=separate_edge_type_normalization) for layer_index in range(num_layers)])
        self.order_loss = OrderLoss(max_triplets_per_receiver=order_max_triplets_per_receiver)
        self.last_order_loss_by_layer = []
        self.last_shadow_structure_diagnostics = []
        self.capture_intermediate_memberships = False
        self.last_intermediate_memberships = []

    def _reduce_order_losses(self, all_edge_scores, edge_weight, edge_index):
        if not self.use_order_loss or not all_edge_scores:
            zero_source = all_edge_scores[-1] if all_edge_scores else edge_weight
            self.last_order_loss_by_layer = []
            return zero_source.sum() * 0.0
        selected = all_edge_scores if self.order_loss_layers == 'all' else all_edge_scores[-1:]
        losses = [self.order_loss(scores, edge_weight, edge_index) for scores in selected]
        self.last_order_loss_by_layer = losses
        stacked = torch.stack(losses)
        return stacked.sum() if self.order_loss_layer_reduction == 'sum' else stacked.mean()

    def forward(self, roi_feats, rois, edge_index, edge_weight, proxy_feat, proxy_pos, membership, null_membership, node_gold_label=None, proxy_node_mask=None, node_group_ids=None, node_slice_ids=None):
        """
        Real class-proxy membership plus null membership sum to one per node.
        Both are recomputed at every hierarchical layer.
        """
        if self.use_pe:
            # 图坐标已在构图阶段归一化，这里编码位置并与视觉特征拼接。
            pe = self.pe(rois, group_ids=node_group_ids, normalize=False)
            feat = self.proj(torch.cat([roi_feats, pe], dim=-1)).float()
        else:
            feat = roi_feats.float()
        all_edge_scores = []
        shadow_diagnostics = []
        self.last_intermediate_memberships = []
        previous_shadow_owner = None
        aggregation_attention = None
        proxy_to_node_attention = None
        edge_type = edge_weight[:, 2] if edge_weight.numel() > 0 else None
        if self.use_cchgc:
            for (layer_index, layer) in enumerate(self.cchgc_layers):
                (feat, proxy_feat, proxy_pos, membership, null_membership, proxy_to_node_attention, edge_scores, aggregation_attention) = layer(feat, rois, proxy_feat, proxy_pos, membership, edge_index, proxy_node_mask, edge_type, node_slice_ids, null_membership_prior=null_membership)
                all_edge_scores.append(edge_scores)
                if self.capture_intermediate_memberships and layer_index < self.num_layers - 1:
                    self.last_intermediate_memberships.append((membership, null_membership))
                layer_diag = dict(layer.last_shadow_structure_diagnostics)
                owner = layer.last_shadow_owner
                if layer_diag:
                    layer_diag['layer'] = int(layer_index)
                    if previous_shadow_owner is not None and owner is not None:
                        layer_diag['winner_changes'] = int(owner.ne(previous_shadow_owner).sum().item())
                        layer_diag['winner_comparisons'] = int(owner.numel())
                    else:
                        layer_diag['winner_changes'] = 0
                        layer_diag['winner_comparisons'] = 0
                    if owner is not None and node_gold_label is not None:
                        fragmented = 0
                        groups = 0
                        group_ids = node_group_ids if node_group_ids is not None else torch.zeros_like(node_gold_label)
                        for group_id in torch.unique(group_ids):
                            group_mask = group_ids.eq(group_id)
                            for label in torch.unique(node_gold_label[group_mask]):
                                if int(label.item()) <= 0:
                                    continue
                                indices = torch.where(group_mask & node_gold_label.eq(label))[0]
                                assigned = owner[indices]
                                assigned = assigned[assigned.ge(0)]
                                if indices.numel() < 2 or assigned.numel() == 0:
                                    continue
                                groups += 1
                                if torch.unique(assigned).numel() > 1:
                                    fragmented += 1
                        layer_diag['same_class_fragmented'] = fragmented
                        layer_diag['same_class_groups'] = groups
                    shadow_diagnostics.append(layer_diag)
                previous_shadow_owner = owner
        self.last_proxy_membership = membership
        self.last_null_membership = null_membership
        self.last_alpha_node_to_proxy = aggregation_attention
        self.last_alpha_proxy_to_node = proxy_to_node_attention
        self.last_proxy_pos = proxy_pos
        self.last_shadow_structure_diagnostics = shadow_diagnostics
        loss_ord = self._reduce_order_losses(all_edge_scores, edge_weight, edge_index)
        return (feat, proxy_feat, membership, null_membership, loss_ord)

class MainModel(tnn.Module):

    def __init__(self, cfg, model_ckpt=None, model_yaml=None, verbose=True, model=None):
        super().__init__()
        if model_ckpt is None:
            model_ckpt = model
        self.cfg = cfg
        self.device = torch.device(_cfg_get(cfg, 'DEVICE', 'cuda:0' if torch.cuda.is_available() else 'cpu'))
        self.plots = False
        data_cfg = _cfg_get(self.cfg, 'DATA_CFG', None) or _cfg_get(self.cfg, 'DATA', {})
        self.kpt_shape = _cfg_get(data_cfg, 'KPT_SHAPE', [6, 2])
        (self.label2class, self.class2label) = _normalise_categories(_cfg_get(data_cfg, 'CATEGORIES', DEFAULT_CATEGORIES))
        self.num_classes = len(self.label2class)
        (self.detector_label2class, self.detector_class2label) = _normalise_categories(_cfg_get(data_cfg, 'DETECTOR_CATEGORIES', self.label2class))
        missing_detector_categories = [name for name in self.label2class if name not in self.detector_class2label]
        if missing_detector_categories:
            raise ValueError(f'Detector categories do not cover model categories: {missing_detector_categories}')
        self.detector_projection_indices = [int(self.detector_class2label[name]) for name in self.label2class]
        self.bg_label = int(self.class2label.get('BG', 0))
        self.register_buffer('proxy_label_ids', torch.tensor([index for index in range(self.num_classes) if index != self.bg_label], dtype=torch.long))
        self.l6_t13 = True
        self.l6_t13 = str(self.l6_t13).upper()
        if self.l6_t13 not in {'L6', 'T13', 'DEFAULT'}:
            self.l6_t13 = 'DEFAULT'
        order_names = {'DEFAULT': ['S1', 'L5', 'L4', 'L3', 'L2', 'L1', 'T12', 'T11', 'T10', 'T9', 'T8', 'T7', 'T6', 'T5', 'T4', 'T3', 'T2', 'T1', 'C7', 'C6', 'C5', 'C4', 'C3', 'C2', 'C1', 'BG']}
        if 'L6' in self.class2label:
            order_names['L6'] = ['S1', 'L6', 'L5', 'L4', 'L3', 'L2', 'L1', 'T12', 'T11', 'T10', 'T9', 'T8', 'T7', 'T6', 'T5', 'T4', 'T3', 'T2', 'T1', 'C7', 'C6', 'C5', 'C4', 'C3', 'C2', 'C1', 'BG']
        if 'T13' in self.class2label:
            order_names['T13'] = ['S1', 'L5', 'L4', 'L3', 'L2', 'L1', 'T13', 'T12', 'T11', 'T10', 'T9', 'T8', 'T7', 'T6', 'T5', 'T4', 'T3', 'T2', 'T1', 'C7', 'C6', 'C5', 'C4', 'C3', 'C2', 'C1', 'BG']
        self.index_dict = {variant: torch.tensor([self.class2label[name] for name in names]) for (variant, names) in order_names.items()}
        if self.l6_t13 not in self.index_dict:
            self.l6_t13 = 'DEFAULT'
        self.class2order = self.index_dict[self.l6_t13].to(self.device)
        self.order_weights = tnn.Parameter(torch.ones(self.num_classes, device=self.device), requires_grad=True)
        self.label2order = torch.full((self.num_classes,), int(self.class2order.shape[0] - 1), dtype=torch.long, device=self.device)
        for (rank, label) in enumerate(self.class2order):
            self.label2order[label] = rank
        model_cfg = _cfg_get(self.cfg, 'MODEL_CFG', {})
        refine_cfg = _cfg_get(self.cfg, 'REFINE_CFG', {})
        model_refine_cfg = _cfg_get(model_cfg, 'refine', {})
        runtime_ablation_cfg = _cfg_get(self.cfg, 'ABLATION', {})
        legacy_use_diffpool = _cfg_get(runtime_ablation_cfg, 'use_diffpool', None)
        if legacy_use_diffpool is not None:
            warnings.warn('ABLATION.use_diffpool is ignored by model; use MODEL_CFG.refine.proxy_init_mode and structure_evolution_mode instead.', FutureWarning, stacklevel=2)
        self.dynamic_variant_order = bool(_cfg_get(runtime_ablation_cfg, 'dynamic_variant_order', True))
        self.identity_residual = False
        self.detach_proxy_assignment = False
        self.safe_refine_gate = False
        self.use_hungarian_matching = False
        self.use_soft_slcl_loss = False
        self.use_proxy_consistency_loss = False
        self.identity_residual_scale = float(_cfg_get(refine_cfg, 'IDENTITY_RESIDUAL_SCALE', _cfg_get(model_refine_cfg, 'identity_residual_scale', 1.0)))
        self.safe_gate_bias = float(_cfg_get(runtime_ablation_cfg, 'safe_gate_bias', -2.0))
        self.safe_gate_sparsity_weight = 0.0
        self.detector_preservation_weight = 0.0
        self.detector_preservation_temperature = float(_cfg_get(runtime_ablation_cfg, 'detector_preservation_temperature', 1.0))
        self.detector_preservation_confidence_power = float(_cfg_get(runtime_ablation_cfg, 'detector_preservation_confidence_power', 2.0))
        self.detector_preserve_only_correct = bool(_cfg_get(runtime_ablation_cfg, 'detector_preserve_only_correct', True))
        self.soft_slcl_weight = 0.0
        self.anatomical_order_loss_weight = 0.0
        self.proxy_purity_weight = 0.0
        self.proxy_balance_weight = 0.0
        self.regularizer_warmup_steps = int(_cfg_get(runtime_ablation_cfg, 'regularizer_warmup_steps', 0))
        self.order_loss_weight = float(_cfg_get(runtime_ablation_cfg, 'order_loss_weight', 1.0))
        self.hard_node_weight = float(_cfg_get(runtime_ablation_cfg, 'hard_node_weight', 1.0))
        self.background_ce_weight = float(_cfg_get(runtime_ablation_cfg, 'background_ce_weight', 1.0))
        self.low_score_fg_ce_weight = float(_cfg_get(runtime_ablation_cfg, 'low_score_fg_ce_weight', 1.0))
        self.low_score_fg_ce_threshold = float(_cfg_get(runtime_ablation_cfg, 'low_score_fg_ce_threshold', 0.6))
        self.independent_fg_gate = False
        self.independent_fg_gate_threshold = float(_cfg_get(runtime_ablation_cfg, 'independent_fg_gate_threshold', 0.5))
        self.independent_fg_gate_loss_weight = float(_cfg_get(runtime_ablation_cfg, 'independent_fg_gate_loss_weight', 1.0))
        self.gate_supervision_weight = 0.0
        self.gate_balance_classes = bool(_cfg_get(runtime_ablation_cfg, 'gate_balance_classes', False))
        self.base_logit_temperature = float(_cfg_get(runtime_ablation_cfg, 'base_logit_temperature', 1.0))
        self.prediction_only_train_topology = bool(_cfg_get(runtime_ablation_cfg, 'prediction_only_train_topology', False))
        self.ignore_duplicate_bg_supervision = False
        self.duplicate_bg_ignore_iou = float(_cfg_get(runtime_ablation_cfg, 'duplicate_bg_ignore_iou', 0.9))
        if not 0.0 <= self.duplicate_bg_ignore_iou <= 1.0:
            raise ValueError('duplicate_bg_ignore_iou must be in [0, 1]')
        self.remove_duplicate_bg_nodes = False
        self.duplicate_bg_remove_iou = float(_cfg_get(runtime_ablation_cfg, 'duplicate_bg_remove_iou', 0.8))
        self.standard_only_vertebrae = False
        self.variant_node_remove_iou = float(_cfg_get(runtime_ablation_cfg, 'variant_node_remove_iou', 0.5))
        if not 0.0 <= self.duplicate_bg_remove_iou <= 1.0:
            raise ValueError('duplicate_bg_remove_iou must be in [0, 1]')
        if not 0.0 <= self.variant_node_remove_iou <= 1.0:
            raise ValueError('variant_node_remove_iou must be in [0, 1]')
        self.excluded_variant_categories = {name for name in ('L6', 'T13') if name not in self.class2label}
        self.pairwise_correction_weight = 0.0
        self.pairwise_correction_margin = float(_cfg_get(runtime_ablation_cfg, 'pairwise_correction_margin', 0.5))
        self.correct_margin_safety_weight = 0.0
        self.correct_margin_tolerance = float(_cfg_get(runtime_ablation_cfg, 'correct_margin_tolerance', 0.25))
        self.classification_loss_weight = float(_cfg_get(runtime_ablation_cfg, 'classification_loss_weight', 1.0))
        self.residual_target_weight = 0.0
        self.residual_target_margin = float(_cfg_get(runtime_ablation_cfg, 'residual_target_margin', 0.5))
        self.correct_delta_zero_weight = 0.0
        self.explicit_error_gate = False
        self.error_gate_hidden_dim = int(_cfg_get(runtime_ablation_cfg, 'error_gate_hidden_dim', 64))
        self.error_gate_threshold = float(_cfg_get(runtime_ablation_cfg, 'error_gate_threshold', 0.5))
        self.error_gate_focal_gamma = float(_cfg_get(runtime_ablation_cfg, 'error_gate_focal_gamma', 2.0))
        self.error_gate_warmup_steps = int(_cfg_get(runtime_ablation_cfg, 'error_gate_warmup_steps', 0))
        self.detach_error_gate_from_correction = bool(_cfg_get(runtime_ablation_cfg, 'detach_error_gate_from_correction', True))
        self.constrained_correction = False
        self.correction_rank_radius = int(_cfg_get(runtime_ablation_cfg, 'correction_rank_radius', 1))
        self.correction_allow_background = bool(_cfg_get(runtime_ablation_cfg, 'correction_allow_background', False))
        self.learned_component_decoder = False
        self.component_keep_loss_weight = float(_cfg_get(runtime_ablation_cfg, 'component_keep_loss_weight', 1.0))
        self.component_ranking_loss_weight = float(_cfg_get(runtime_ablation_cfg, 'component_ranking_loss_weight', 1.0))
        self.component_ranking_margin = float(_cfg_get(runtime_ablation_cfg, 'component_ranking_margin', 0.5))
        self.component_focal_gamma = float(_cfg_get(runtime_ablation_cfg, 'component_focal_gamma', 2.0))
        self.structured_css_learned_weight = float(_cfg_get(runtime_ablation_cfg, 'structured_css_learned_weight', 2.0))
        self.hungarian_iou_weight = float(_cfg_get(runtime_ablation_cfg, 'hungarian_iou_weight', 1.0))
        self.hungarian_class_weight = float(_cfg_get(runtime_ablation_cfg, 'hungarian_class_weight', 0.25))
        self.hungarian_center_weight = float(_cfg_get(runtime_ablation_cfg, 'hungarian_center_weight', 0.25))
        if not 0.0 <= self.error_gate_threshold <= 1.0:
            raise ValueError('error_gate_threshold must be in [0, 1]')
        if self.error_gate_hidden_dim < 1 or self.error_gate_warmup_steps < 0:
            raise ValueError('error gate hidden dimension must be positive and warmup non-negative')
        if self.error_gate_focal_gamma < 0 or self.correction_rank_radius < 0:
            raise ValueError('error gate focal gamma and correction rank radius must be non-negative')
        if self.hard_node_weight < 1.0:
            raise ValueError('hard_node_weight must be >= 1.0')
        if not 0.0 < self.background_ce_weight <= 1.0:
            raise ValueError('background_ce_weight must be in (0, 1]')
        if self.low_score_fg_ce_weight < 1.0:
            raise ValueError('low_score_fg_ce_weight must be >= 1')
        if not 0.0 <= self.low_score_fg_ce_threshold <= 1.0:
            raise ValueError('low_score_fg_ce_threshold must be in [0, 1]')
        if not 0.0 < self.independent_fg_gate_threshold < 1.0:
            raise ValueError('independent_fg_gate_threshold must be in (0, 1)')
        if self.independent_fg_gate_loss_weight <= 0:
            raise ValueError('independent_fg_gate_loss_weight must be positive')
        if self.base_logit_temperature <= 0:
            raise ValueError('base_logit_temperature must be > 0')
        if min(0.0, self.pairwise_correction_margin, 0.0, self.correct_margin_tolerance, self.classification_loss_weight, 0.0, self.residual_target_margin, 0.0, self.component_keep_loss_weight, self.component_ranking_loss_weight, self.component_ranking_margin, self.component_focal_gamma, self.structured_css_learned_weight) < 0:
            raise ValueError('classification, margin, residual-target, and component weights/margins must be >= 0')
        self.dilation_scales = _cfg_get(model_refine_cfg, 'dilation_scales', _cfg_get(refine_cfg, 'DILATION_SCALES', [1, 2, 3]))
        self.cost_threshold = _cfg_get(model_refine_cfg, 'cost_threshold', _cfg_get(refine_cfg, 'COST_THRESHOLD', 0.7))
        self.score_threshold = _cfg_get(model_refine_cfg, 'score_threshold', _cfg_get(refine_cfg, 'SCORE_THRESHOLD', 0.1))
        self.dist_threshold = _cfg_get(model_refine_cfg, 'dist_threshold', _cfg_get(refine_cfg, 'DIST_THRESHOLD', [10, 50]))
        self.cchgc_d0 = float(_cfg_get(model_refine_cfg, 'd0', _cfg_get(model_refine_cfg, 'cchgc_d0', _cfg_get(refine_cfg, 'CCHGC_D0', _cfg_get(refine_cfg, 'D0', 1.8)))))
        self.edge_direction = str(_cfg_get(model_refine_cfg, 'edge_direction', _cfg_get(refine_cfg, 'EDGE_DIRECTION', 'receiver'))).lower()
        if self.edge_direction not in {'receiver', 'paper', 'neighbor_to_center', 'legacy_source', 'source', 'center_to_neighbor'}:
            self.edge_direction = 'receiver'
        self.message_mode = 'shared_dominant_factor'
        self.share_dominant_factor = False
        if 'shared_dominant_factor' not in KANEdgeWeight.VALID_MESSAGE_MODES:
            raise ValueError(f"Unsupported MESSAGE_MODE={'shared_dominant_factor'!r}")
        self.node_init_mode = 'sincos_pe'
        self.dominant_factor_projection = 'mlp'
        if 'mlp' not in KANEdgeWeight.VALID_FACTOR_PROJECTIONS:
            raise ValueError("DOMINANT_FACTOR_PROJECTION must be 'mlp' or 'paper_linear'")
        self.use_proxy_pred = True
        ablation = _cfg_get(model_cfg, 'ablation', 'CCKAGNN')
        ablations_dict = _cfg_get(model_cfg, 'ablations', {})
        self.proxy_init_mode = 'class_aligned'
        self.structure_evolution_mode = 'soft_class_aligned'
        valid_proxy_paths = {('class_aligned', 'soft_class_aligned'), ('latent_potential', 'soft_latent_all_active')}
        if ('class_aligned', 'soft_class_aligned') not in valid_proxy_paths:
            raise ValueError(f"unsupported proxy path: {'class_aligned'}/{'soft_class_aligned'}")
        self.proxy_coordinate_update_mode = 'evidence_fallback'
        self.num_potential_proxies = int(_cfg_get(model_refine_cfg, 'num_potential_proxies', _cfg_get(refine_cfg, 'NUM_POTENTIAL_PROXIES', 25)))
        self.proxy_classification_loss_weight = float(_cfg_get(model_refine_cfg, 'proxy_classification_loss_weight', _cfg_get(refine_cfg, 'PROXY_CLASSIFICATION_LOSS_WEIGHT', 1.0)))
        self.proxy_no_object_weight = float(_cfg_get(model_refine_cfg, 'proxy_no_object_weight', _cfg_get(refine_cfg, 'PROXY_NO_OBJECT_WEIGHT', 0.1)))
        if self.num_potential_proxies < 1:
            raise ValueError('NUM_POTENTIAL_PROXIES must be positive')
        if min(self.proxy_classification_loss_weight, self.proxy_no_object_weight) < 0:
            raise ValueError('proxy classification/no-object weights must be non-negative')
        self.proxy_assignment_source = 'shared_kasew'
        self.prior_guided_proxy_init = bool(_cfg_get(model_refine_cfg, 'prior_guided_proxy_init', _cfg_get(refine_cfg, 'PRIOR_GUIDED_PROXY_INIT', True)))
        self.proxy_feature_init = str(_cfg_get(model_refine_cfg, 'proxy_feature_init', _cfg_get(refine_cfg, 'PROXY_FEATURE_INIT', 'evidence_fallback_pooled'))).lower()
        if self.proxy_feature_init not in {'current', 'evidence_fallback_pooled'}:
            raise ValueError("proxy_feature_init must be 'current' or 'evidence_fallback_pooled'")
        self.proxy_class_prior_weight = float(_cfg_get(model_refine_cfg, 'proxy_class_prior_weight', _cfg_get(refine_cfg, 'PROXY_CLASS_PRIOR_WEIGHT', 0.1)))
        self.proxy_position_prior_weight = float(_cfg_get(model_refine_cfg, 'proxy_position_prior_weight', _cfg_get(refine_cfg, 'PROXY_POSITION_PRIOR_WEIGHT', 0.1)))
        self.proxy_position_prior_temperature = float(_cfg_get(model_refine_cfg, 'proxy_position_prior_temperature', _cfg_get(refine_cfg, 'PROXY_POSITION_PRIOR_TEMPERATURE', 1.0)))
        if min(self.proxy_class_prior_weight, self.proxy_position_prior_weight) < 0:
            raise ValueError('proxy class/position prior weights must be non-negative')
        if self.proxy_position_prior_temperature <= 0:
            raise ValueError('proxy position prior temperature must be positive')
        self.order_loss_layers = str(_cfg_get(model_refine_cfg, 'order_loss_layers', _cfg_get(refine_cfg, 'ORDER_LOSS_LAYERS', 'all'))).lower()
        self.order_loss_layer_reduction = str(_cfg_get(model_refine_cfg, 'order_loss_layer_reduction', _cfg_get(refine_cfg, 'ORDER_LOSS_LAYER_REDUCTION', 'mean'))).lower()
        self.order_max_triplets_per_receiver = int(_cfg_get(model_refine_cfg, 'order_max_triplets_per_receiver', _cfg_get(refine_cfg, 'ORDER_MAX_TRIPLETS_PER_RECEIVER', 100000)))
        self.shadow_structure_diagnostics = False
        self.shadow_proxy_assign_threshold = float(_cfg_get(model_refine_cfg, 'shadow_proxy_assign_threshold', _cfg_get(refine_cfg, 'SHADOW_PROXY_ASSIGN_THRESHOLD', 0.05)))
        self.shadow_top_z = int(_cfg_get(model_refine_cfg, 'shadow_top_z', _cfg_get(refine_cfg, 'SHADOW_TOP_Z', 0)))
        if not 0.0 <= self.shadow_proxy_assign_threshold <= 1.0:
            raise ValueError('shadow_proxy_assign_threshold must be in [0, 1]')
        if self.shadow_top_z < 0 or self.order_max_triplets_per_receiver < 1:
            raise ValueError('shadow_top_z must be non-negative and order triplet cap positive')
        ablation_flags = _cfg_get(ablations_dict, ablation, None)
        if ablation_flags is not None:
            (self.use_ccr, self.use_proxy, self.use_cchgc, self.use_kan, self.use_order_loss) = ablation_flags
        else:
            ablation_cfg = _cfg_get(self.cfg, 'ABLATION', {})
            self.use_ccr = _cfg_get(refine_cfg, 'USE_CCGC', True)
            self.use_proxy = _cfg_get(ablation_cfg, 'use_proxy', True)
            self.use_cchgc = _cfg_get(ablation_cfg, 'use_cchgc', True)
            self.use_kan = _cfg_get(ablation_cfg, 'use_kan', True)
            self.use_order_loss = _cfg_get(ablation_cfg, 'use_order_loss', True)
        self.use_pe = _cfg_get(model_cfg, 'use_pe', _cfg_get(_cfg_get(self.cfg, 'ABLATION', {}), 'use_pos_emb', True))
        self.num_cckag_layers = _cfg_get(model_cfg, 'num_cckag_layers', _cfg_get(refine_cfg, 'NUM_LAYERS', 2))
        self.assignment_prior_layer_weights = _float_list(_cfg_get(model_refine_cfg, 'assignment_prior_layer_weights', _cfg_get(refine_cfg, 'ASSIGNMENT_PRIOR_LAYER_WEIGHTS', [0.0])), length=self.num_cckag_layers, default=0.0)
        self.separate_edge_type_normalization = False
        if self.num_cckag_layers > 1:
            self.intermediate_ce_layer_weights = []
        else:
            self.intermediate_ce_layer_weights = []
        self.spline_order = int(_cfg_get(model_refine_cfg, 'spline_order', _cfg_get(refine_cfg, 'SPLINE_ORDER', 4)))
        if self.spline_order < 1:
            raise ValueError('spline_order must be >= 1')
        self.use_proxy_pred = True
        train_cfg = _cfg_get(self.cfg, 'TRAIN', {})
        self.pre_train = _cfg_get(train_cfg, 'PRETRAIN_EPOCHS', 0)
        self.pseudo = {}
        self.hidden_dim = int(_cfg_get(model_refine_cfg, 'semantic_feature_dim', _cfg_get(refine_cfg, 'SEMANTIC_FEATURE_DIM', 256)))
        if self.hidden_dim < 1:
            raise ValueError('SEMANTIC_FEATURE_DIM must be positive')
        self.graph_dim = self.hidden_dim
        self.proxy_label_prior_weight = 0.0
        self.use_slcl_loss = bool(_cfg_get(model_refine_cfg, 'use_slcl_loss', _cfg_get(refine_cfg, 'USE_SLCL_LOSS', _cfg_get(_cfg_get(self.cfg, 'ABLATION', {}), 'use_slcl_loss', True))))
        self.num_proxy_classes = int(self.proxy_label_ids.numel())
        self.proxy_class_embedding = tnn.Parameter(torch.empty(self.num_proxy_classes, self.hidden_dim))
        tnn.init.normal_(self.proxy_class_embedding, mean=0.0, std=0.02)
        self.proxy_assign_projector = tnn.Sequential(tnn.LayerNorm(self.hidden_dim), tnn.Linear(self.hidden_dim, self.hidden_dim), tnn.SiLU())
        self.proxy_assign_bias = tnn.Parameter(torch.zeros(self.num_proxy_classes))
        self.proxy_null_head = tnn.Sequential(tnn.LayerNorm(self.hidden_dim), tnn.Linear(self.hidden_dim, 1))
        self.register_buffer('_regularizer_step', torch.zeros((), dtype=torch.long))
        self.cckagnn = CCKAGNN(dim=self.hidden_dim, num_layers=self.num_cckag_layers, use_cchgc=self.use_cchgc, use_order_loss=self.use_order_loss, use_kan=self.use_kan, use_pe=self.use_pe, spline_order=self.spline_order, message_mode='shared_dominant_factor', node_init_mode='sincos_pe', dominant_factor_projection='mlp', proxy_coordinate_update_mode='evidence_fallback', order_loss_layers=self.order_loss_layers, order_loss_layer_reduction=self.order_loss_layer_reduction, order_max_triplets_per_receiver=self.order_max_triplets_per_receiver, shadow_structure_diagnostics=False, shadow_proxy_assign_threshold=self.shadow_proxy_assign_threshold, shadow_top_z=self.shadow_top_z, proxy_assignment_source='shared_kasew', assignment_prior_layer_weights=self.assignment_prior_layer_weights, separate_edge_type_normalization=False)
        self.cckagnn.capture_intermediate_memberships = any([])
        if model_ckpt is not None and Path(model_ckpt).exists():
            ckpt = torch.load(model_ckpt, map_location=self.device)
            self.load_state_dict(ckpt, strict=False)
        self.to(self.device)

    def forward_refine_results(self, backbone_results):
        """Run the refine graph directly from saved detector results."""
        return self._forward_refine_results(backbone_results)

    def _forward_refine_results(self, backbone_results, total_loss=None, plot_images=None):
        if total_loss is None:
            total_loss = torch.tensor(0.0, device=self.device)
        if not isinstance(backbone_results, dict):
            raise TypeError("model.MainModel 现在只接受 dict 格式的 backbone_results：{patient_id: {'image_spacing': ..., 'detect_data': ..., 'gold_data': ...}}。")
        (nodes, edge_index, edge_weight, proxy_feat, proxy_pos, alpha, null_membership, proxy_node_mask) = self.build_refine_graph(backbone_results)
        if nodes.shape[0] == 0:
            empty_out = torch.empty(0, self.num_classes, device=self.device)
            return ((empty_out, nodes), total_loss)
        paper_positions = nodes[:, NODE_META_DIM:NODE_META_DIM + PAPER_POSITION_DIM]
        semantic_start = NODE_META_DIM + PAPER_POSITION_DIM
        semantic_features = nodes[:, semantic_start:semantic_start + self.hidden_dim]
        base_features = nodes[:, semantic_start + self.hidden_dim:semantic_start + self.hidden_dim + self.num_classes]
        # GT只用于训练监督；eval模式的图关系和预测由输入候选决定。
        node_gold_label = nodes[:, 4].long()
        (node_feat_out, proxy_feat_out, alpha_out, null_out, loss_ord) = self.cckagnn(semantic_features, paper_positions, edge_index, edge_weight, proxy_feat, proxy_pos, alpha, null_membership, node_gold_label if self.training else None, proxy_node_mask, nodes[:, 0].long(), nodes[:, 3].long())
        self.last_proxy_node_mask = proxy_node_mask
        total_loss += self.order_loss_weight * loss_ord
        component_zero = node_feat_out.sum() * 0.0
        component_keep_loss = component_zero
        component_ranking_loss = component_zero
        self.last_component_unique_ids = torch.empty(0, dtype=torch.long, device=nodes.device)
        self.last_component_keep_logits = torch.empty(0, device=nodes.device)
        self.last_node_component_keep_logits = torch.zeros(nodes.shape[0], device=nodes.device)
        self.last_component_diagnostics = {}
        self.last_error_gate_features = None
        proxy_logits = None
        # 末层代理归属按椎体类别映射到分类输出，空代理槽提供背景分数。
        (node_logits, proxy_logits, _) = self._decode_class_aligned_predictions(alpha_out, null_out)
        node_logits = self._apply_identity_residual(node_logits, base_features, nodes=nodes)
        self.last_node_logits = node_logits
        if self.training:
            if not self._has_gold_supervision(backbone_results):
                raise ValueError('Training model requires non-empty gold_data for refine supervision.')
            warmup = self._regularizer_warmup_factor()
            classification_loss = self._refine_classification_loss(node_logits, base_features, node_gold_label, getattr(self, 'last_node_supervision_mask', None), detector_scores=nodes[:, 6])
            refine_loss = self.classification_loss_weight * classification_loss
            intermediate_ce_losses = []
            if any([]):
                captured = self.cckagnn.last_intermediate_memberships
                if len(captured) != len([]):
                    raise RuntimeError('missing intermediate proxy memberships')
                for (layer_index, ((layer_pi, layer_null), weight)) in enumerate(zip(captured, [])):
                    if weight == 0:
                        continue
                    layer_probs = layer_pi.new_zeros(node_gold_label.numel(), self.num_classes)
                    layer_probs[:, self.bg_label] = layer_null
                    layer_probs.index_add_(1, self.proxy_label_ids, layer_pi)
                    layer_loss = self._refine_classification_loss(layer_probs.clamp_min(EPS).log(), base_features, node_gold_label, getattr(self, 'last_node_supervision_mask', None))
                    refine_loss = refine_loss + weight * layer_loss
                    intermediate_ce_losses.append((layer_index, layer_loss))
            proxy_classification_loss = node_logits.sum() * 0.0
            correction_margin_loss = node_logits.sum() * 0.0
            safety_margin_loss = node_logits.sum() * 0.0
            residual_target_loss = node_logits.sum() * 0.0
            correct_delta_zero_loss = node_logits.sum() * 0.0
            gate_supervision_loss = node_logits.sum() * 0.0
            if self.use_slcl_loss and hasattr(self, '_slcl_loss'):
                refine_loss = refine_loss + self._slcl_loss(node_logits, edge_index, edge_weight, nodes)
            anatomical_order_loss = node_logits.sum() * 0.0
            anatomical_order_pairs = 0
            self.last_loss_components = {'classification': classification_loss.detach(), 'proxy_classification': proxy_classification_loss.detach(), 'correction_margin': correction_margin_loss.detach(), 'safety_margin': safety_margin_loss.detach(), 'residual_target': residual_target_loss.detach(), 'correct_delta_zero': correct_delta_zero_loss.detach(), 'gate_supervision': gate_supervision_loss.detach(), 'component_keep': component_keep_loss.detach(), 'component_ranking': component_ranking_loss.detach(), 'order': loss_ord.detach(), 'anatomical_order': anatomical_order_loss.detach(), 'anatomical_order_pairs': anatomical_order_pairs, 'warmup': torch.as_tensor(warmup, device=node_logits.device)}
            for (layer_index, layer_loss) in intermediate_ce_losses:
                self.last_loss_components[f'intermediate_ce_layer_{layer_index + 1}'] = layer_loss.detach()
            for (layer_index, layer_loss) in enumerate(self.cckagnn.last_order_loss_by_layer):
                self.last_loss_components[f'order_layer_{layer_index}'] = layer_loss.detach()
            total_loss += refine_loss
        return ((node_logits, nodes), total_loss)

    def _decode_class_aligned_predictions(self, membership, null_membership):
        """Decode permanent anatomical proxy membership directly as classes."""
        if membership.dim() != 2:
            raise ValueError('class-aligned membership must be a [N, K] tensor')
        if null_membership.shape != membership.shape[:1]:
            raise ValueError('null membership must contain one probability per node')
        proxy_labels = getattr(self, 'last_proxy_label_ids', None)
        if proxy_labels is None or proxy_labels.numel() != membership.shape[1]:
            raise ValueError('proxy label mapping does not match membership columns')
        class_membership = membership.new_zeros(membership.shape[0], self.num_classes)
        class_membership[:, self.bg_label] = null_membership
        if membership.shape[1] > 0:
            class_membership.index_add_(1, proxy_labels.to(device=membership.device, dtype=torch.long), membership)
        class_membership = class_membership / class_membership.sum(dim=-1, keepdim=True).clamp_min(EPS)
        node_logits = class_membership.clamp_min(EPS).log()
        predicted_label = class_membership.argmax(dim=-1)
        proxy_id = torch.where(predicted_label.eq(self.bg_label), torch.full_like(predicted_label, -1), predicted_label)
        hard_membership = F.one_hot(predicted_label, num_classes=self.num_classes).to(class_membership.dtype)
        self.last_class_membership = class_membership
        self.last_proxy_logits = None
        self.last_proxy_id = proxy_id
        self.last_proxy_membership = membership
        self.last_null_membership = null_membership
        self.last_hard_proxy_membership = hard_membership
        self.last_alpha = membership
        self.last_alpha_node_to_proxy = getattr(self.cckagnn, 'last_alpha_node_to_proxy', None)
        self.last_alpha_proxy_to_node = getattr(self.cckagnn, 'last_alpha_proxy_to_node', None)
        return (node_logits, None, proxy_id)

    def _base_logits(self, base_features):
        if base_features.dim() == 1:
            base_features = base_features.unsqueeze(0)
        if base_features.shape[-1] < self.num_classes:
            base_logits = F.pad(base_features, (0, self.num_classes - base_features.shape[-1]))
        else:
            base_logits = base_features[:, :self.num_classes]
        return base_logits / max(float(getattr(self, 'base_logit_temperature', 1.0)), 1e-06)

    def _hard_node_mask(self, base_features, gold_labels):
        return self._base_logits(base_features).detach().argmax(dim=-1).ne(gold_labels)

    def _refine_classification_loss(self, node_logits, base_features, gold_labels, supervision_mask=None, detector_scores=None):
        per_node = F.cross_entropy(node_logits, gold_labels, reduction='none')
        hard = self._hard_node_mask(base_features, gold_labels)
        hard_weight = max(float(getattr(self, 'hard_node_weight', 1.0)), 1.0)
        weights = torch.ones_like(per_node)
        if hard_weight > 1.0:
            weights = torch.where(hard, weights.new_full((), hard_weight), weights)
        background_weight = float(getattr(self, 'background_ce_weight', 1.0))
        weights = torch.where(gold_labels.eq(self.bg_label), weights * background_weight, weights)
        low_score_weight = float(getattr(self, 'low_score_fg_ce_weight', 1.0))
        if low_score_weight > 1.0:
            if detector_scores is None or detector_scores.shape != gold_labels.shape:
                raise ValueError('final-layer low-score foreground CE requires one detector score per node')
            low_score_fg = gold_labels.ne(self.bg_label) & detector_scores.lt(self.low_score_fg_ce_threshold)
            weights = torch.where(low_score_fg, weights * low_score_weight, weights)
        if supervision_mask is not None:
            supervision_mask = supervision_mask.to(device=weights.device, dtype=torch.bool)
            if supervision_mask.shape != weights.shape:
                raise ValueError('supervision mask must contain exactly one value per graph node')
            weights = weights * supervision_mask.to(weights.dtype)
        return (per_node * weights).sum() / weights.sum().clamp_min(EPS)

    def _apply_identity_residual(self, refine_delta, base_features, nodes=None):
        self.last_refine_gate = None
        self.last_applied_refine_gate = None
        self.last_error_gate_logits = None
        return refine_delta

    def _regularizer_warmup_factor(self):
        if self.training:
            self._regularizer_step.add_(1)
        if self.regularizer_warmup_steps <= 0:
            return 1.0
        return min(1.0, float(self._regularizer_step.item()) / float(self.regularizer_warmup_steps))

    def _node_rank_table(self, nodes):
        """Return the per-node class-to-anatomical-rank table for DEFAULT/L6/T13."""
        num_nodes = int(nodes.shape[0])
        table = torch.empty(num_nodes, self.num_classes, device=nodes.device, dtype=torch.float32)
        patient_ids = nodes[:, 0].long()
        if self.training:
            variant_labels = nodes[:, 4].long()
        else:
            final_membership = getattr(self, 'last_class_membership', None)
            if final_membership is not None and final_membership.shape[0] == num_nodes:
                variant_labels = final_membership.argmax(dim=-1)
            else:
                variant_labels = nodes[:, 5].long()
        for patient_id in torch.unique(patient_ids):
            mask = patient_ids == patient_id
            (label2order, _) = self._label2order_for_prediction_labels(variant_labels[mask])
            table[mask] = label2order.to(device=nodes.device, dtype=torch.float32)
        return table

    def _has_gold_supervision(self, backbone_results):
        if not isinstance(backbone_results, dict):
            return False
        for result in backbone_results.values():
            gold_data = result.get('gold_data', {}) if isinstance(result, dict) else {}
            if any((len(slice_golds) > 0 for slice_golds in gold_data.values())):
                return True
        return False

    def _paper_positions(self, positions, spacing=None, coordinate_space_size=None, image_size=None, slice_index_origin=None, num_slices=None):
        """
        Canonical position p=(x, y, gamma*z)/D; gamma accounts for slice anisotropy.

        Detector boxes/keypoints stay in their raw evaluation coordinate space.
        Only graph geometry, PE, KAN deltas, and proxy positions use p.
        """
        positions = positions.float()
        if positions.numel() == 0:
            return positions.clone()
        spacing_tensor = torch.as_tensor(spacing if spacing is not None else [1.0, 1.0, 1.0], dtype=positions.dtype, device=positions.device).flatten()
        spacing_tensor = F.pad(spacing_tensor, (0, max(0, 3 - spacing_tensor.numel())), value=1.0)[:3]
        spacing_tensor = torch.where(torch.isfinite(spacing_tensor) & spacing_tensor.gt(EPS), spacing_tensor, torch.ones_like(spacing_tensor))
        (sx, sy, sz) = spacing_tensor.unbind()
        gamma = sz / ((sx + sy) * 0.5).clamp_min(EPS)
        x_extent = y_extent = z_extent = None
        if isinstance(coordinate_space_size, dict):
            x_extent = coordinate_space_size.get('x')
            y_extent = coordinate_space_size.get('y')
            z_extent = coordinate_space_size.get('z')
        elif coordinate_space_size is not None:
            size = torch.as_tensor(coordinate_space_size).flatten().tolist()
            if len(size) >= 2:
                (x_extent, y_extent) = size[:2]
            if len(size) >= 3:
                z_extent = size[2]
        if x_extent is None or y_extent is None:
            if image_size is not None:
                legacy_size = torch.as_tensor(image_size).flatten()
                if legacy_size.numel() >= 2:
                    x_extent = float(legacy_size[1].item()) / float(sx.item())
                    y_extent = float(legacy_size[0].item()) / float(sy.item())
            if x_extent is None:
                x_extent = float(positions[:, 0].max().item()) + 1.0
            if y_extent is None:
                y_extent = float(positions[:, 1].max().item()) + 1.0
        z_origin = float(slice_index_origin) if slice_index_origin is not None else float(positions[:, 2].min().item())
        if num_slices is not None:
            z_extent = num_slices
        if z_extent is None:
            z_extent = float(positions[:, 2].max().item()) - z_origin + 1.0
        x_span = positions.new_tensor(max(float(x_extent) - 1.0, 1.0))
        y_span = positions.new_tensor(max(float(y_extent) - 1.0, 1.0))
        z_span = positions.new_tensor(max(float(z_extent) - 1.0, 0.0))
        denominator = torch.sqrt(x_span.square() + y_span.square() + gamma.square() * z_span.square()).clamp_min(EPS)
        local = positions.clone()
        local[:, 2] = local[:, 2] - z_origin
        paper_pos = torch.stack([local[:, 0], local[:, 1], gamma * local[:, 2]], dim=-1) / denominator
        if not torch.isfinite(paper_pos).all():
            raise FloatingPointError('Canonical paper coordinates contain NaN or Inf')
        self.last_coordinate_diagnostics = {'x_extent': float(x_extent), 'y_extent': float(y_extent), 'z_extent': float(z_extent), 'z_origin': z_origin, 'gamma': float(gamma.item()), 'denominator': float(denominator.item())}
        return paper_pos

    def build_refine_graph(self, backbone_results):
        num_node = 0
        node_list = []
        edge_list = []
        weight_list = []
        all_proxy_feats = []
        all_proxy_pos = []
        all_alpha = []
        all_null_membership = []
        all_supervision_masks = []
        patient_node_counts = []
        self.last_slice_ids = []
        # 逐 CT 建子图并初始化本病例代理，组批时用节点偏移和掩码隔离病例。
        for (i, (ilename, result)) in enumerate(backbone_results.items()):
            current_spacing = result.get('image_spacing', [1.0, 1.0, 1.0])
            pred_data = result.get('detect_data', {})
            (sub_nodes, sub_edges, sub_weights) = self.build_refine_subgraph(result.get('gold_data', {}), pred_data, num_node, current_spacing, i, result.get('image_size', result.get('ori_shape', result.get('img_size', None))), result.get('coordinate_space_size'), result.get('slice_index_origin'), result.get('num_slices'))
            num_nodes_this = len(sub_nodes)
            if num_nodes_this == 0:
                continue
            sub_supervision_mask = getattr(self, '_last_subgraph_supervision_mask', None)
            if sub_supervision_mask is None or sub_supervision_mask.shape != (num_nodes_this,):
                raise RuntimeError('subgraph supervision mask does not align with nodes')
            all_supervision_masks.append(sub_supervision_mask)
            node_pos = sub_nodes[:, NODE_META_DIM:NODE_META_DIM + PAPER_POSITION_DIM]
            semantic_start = NODE_META_DIM + PAPER_POSITION_DIM
            node_feat = sub_nodes[:, semantic_start:semantic_start + self.hidden_dim]
            class_logits = sub_nodes[:, semantic_start + self.hidden_dim:semantic_start + self.hidden_dim + self.num_classes]
            pred_class = sub_nodes[:, 5].long()
            (proxy_feat, proxy_pos, alpha, null_membership) = self._build_proxy_nodes(node_pos, node_feat, pred_class, class_logits)
            all_proxy_feats.append(proxy_feat)
            all_proxy_pos.append(proxy_pos)
            all_null_membership.append(null_membership)
            all_alpha.append(alpha)
            patient_node_counts.append(num_nodes_this)
            num_node += num_nodes_this
            node_list.append(sub_nodes)
            edge_list.append(sub_edges)
            weight_list.append(sub_weights)
        if not node_list:
            nodes = torch.empty(0, NODE_META_DIM + PAPER_POSITION_DIM + self.hidden_dim + self.num_classes, device=self.device)
            edge_index = torch.empty(2, 0, dtype=torch.long, device=self.device)
            edge_weight = torch.empty(0, 4, dtype=torch.float32, device=self.device)
            proxy_feat = torch.empty(0, self.hidden_dim, device=self.device)
            proxy_pos = torch.empty(0, 3, device=self.device)
            alpha = torch.empty(0, 0, device=self.device)
            null_membership = torch.empty(0, device=self.device)
            proxy_node_mask = torch.empty(0, 0, dtype=torch.bool, device=self.device)
            self.last_node_supervision_mask = torch.empty(0, dtype=torch.bool, device=self.device)
            self.last_proxy_label_ids = torch.empty(0, dtype=torch.long, device=self.device)
            return (nodes, edge_index, edge_weight, proxy_feat, proxy_pos, alpha, null_membership, proxy_node_mask)
        nodes = torch.cat(node_list, dim=0)
        self.last_node_supervision_mask = torch.cat(all_supervision_masks, dim=0).to(device=self.device, dtype=torch.bool)
        edge_index = torch.cat(edge_list, dim=-1)
        edge_weight = torch.cat(weight_list, dim=0)
        if all_proxy_feats:
            proxy_feat = torch.cat(all_proxy_feats, dim=0)
            proxy_pos = torch.cat(all_proxy_pos, dim=0)
            alphas = []
            masks = []
            for (i, alpha_p) in enumerate(all_alpha):
                N_p = patient_node_counts[i]
                K_prev = sum([p.shape[0] for p in all_proxy_feats[:i]])
                K_curr = alpha_p.shape[1]
                full_alpha = torch.zeros(N_p, proxy_feat.shape[0], device=nodes.device)
                full_mask = torch.zeros(N_p, proxy_feat.shape[0], dtype=torch.bool, device=nodes.device)
                full_alpha[:, K_prev:K_prev + K_curr] = alpha_p
                full_mask[:, K_prev:K_prev + K_curr] = True
                alphas.append(full_alpha)
                masks.append(full_mask)
            null_membership = torch.cat(all_null_membership, dim=0)
            self.last_proxy_label_ids = torch.cat([self.proxy_label_ids for _ in all_proxy_feats], dim=0)
            alpha = torch.cat(alphas, dim=0)
            proxy_node_mask = torch.cat(masks, dim=0)
        else:
            proxy_feat = torch.empty(0, self.hidden_dim, device=self.device)
            proxy_pos = torch.empty(0, 3, device=self.device)
            alpha = torch.empty(nodes.shape[0], 0, device=self.device)
            null_membership = torch.ones(nodes.shape[0], device=self.device)
            proxy_node_mask = torch.empty(nodes.shape[0], 0, dtype=torch.bool, device=self.device)
            self.last_proxy_label_ids = torch.empty(0, dtype=torch.long, device=self.device)
        return (nodes, edge_index, edge_weight, proxy_feat, proxy_pos, alpha, null_membership, proxy_node_mask)

    def _variant_from_prediction_labels(self, pred_labels):
        """Infer the anatomical variant from detector predictions only."""
        label_ids = set(torch.as_tensor(pred_labels).detach().cpu().long().tolist())
        t13_label = self.class2label.get('T13')
        l6_label = self.class2label.get('L6')
        if t13_label is not None and t13_label in label_ids:
            return 'T13'
        if l6_label is not None and l6_label in label_ids:
            return 'L6'
        return 'DEFAULT'

    def _label2order_for_prediction_labels(self, pred_labels):
        if not self.dynamic_variant_order:
            return (self.label2order, self.l6_t13)
        variant = self._variant_from_prediction_labels(pred_labels)
        class_order = self.index_dict[variant].to(self.device)
        bg_rank = int(class_order.shape[0] - 1)
        label2order = torch.full((self.num_classes,), bg_rank, dtype=torch.long, device=self.device)
        for (rank, label) in enumerate(class_order):
            label2order[label] = rank
        return (label2order, variant)

    def _assignment_indices(self, assignment_cost, iou_cost):
        """贪心一对一监督匹配；仅接受IoU代价不超过cost_threshold的配对。"""
        if assignment_cost.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=assignment_cost.device)
            return (empty, empty)
        return greedy_match(iou_cost, self.cost_threshold)

    def _match_gold_predictions(self, gold_box, gold_cls, pred_box, pred_feature):
        iou_cost = 1.0 - IOU(gold_box, pred_box)
        return self._assignment_indices(iou_cost, iou_cost)

    def build_refine_subgraph(self, golds: Dict, preds: Dict, global_idx=0, spacing=None, pid=0, image_size=None, coordinate_space_size=None, slice_index_origin=None, num_slices=None):
        """
        Construct one patient graph.

        Node layout:
          [23 raw/evaluation metadata | 3 normalized spatial coordinates |
           semantic_feature | detector class_logits]
        """
        metadata_rows = []
        raw_positions = []
        semantic_rows = []
        logit_rows = []
        supervision_rows = []
        slice_ids = []
        self._last_subgraph_filter_counts = {'variant_nodes': 0, 'duplicate_bg_nodes': 0}
        self._last_subgraph_source_node_ids = []
        for (slice_idx, pred_list) in preds.items():
            if len(pred_list) == 0:
                continue
            source_indices = torch.arange(len(pred_list), dtype=torch.long)
            all_gold_records = list(golds.get(slice_idx, []))
            variant_gold_records = [record for record in all_gold_records if record.get('category', 'BG') in self.excluded_variant_categories]
            standard_gold_records = [record for record in all_gold_records if record.get('category', 'BG') not in self.excluded_variant_categories]
            (pred_box, pred_score, pred_cls, pred_keypoint, pred_semantic, pred_logits) = self.list2tensor(pred_list, is_gold=False)
            cx = (pred_box[:, 0] + pred_box[:, 2]) / 2
            cy = (pred_box[:, 1] + pred_box[:, 3]) / 2
            sid = int(slice_idx.split('_')[-1])
            z = torch.full((len(cx),), sid)
            pids = torch.full((len(cx),), pid).unsqueeze(-1)
            raw_position = torch.stack([cx, cy, z], dim=-1)
            gold_label_tensor = torch.zeros_like(pred_cls, dtype=torch.long)
            supervision_mask = torch.ones(pred_cls.shape[0], dtype=torch.bool, device=pred_cls.device)
            if standard_gold_records:
                (gold_box, _gold_score, gold_cls, _gold_keypoint, _gold_semantic, _gold_logits) = self.list2tensor(standard_gold_records, is_gold=True)
                (row_ind, col_ind) = self._match_gold_predictions(gold_box, gold_cls, pred_box, pred_logits)
                for (pred_index, gold_index) in zip(col_ind, row_ind):
                    gold_label_tensor[pred_index] = gold_cls[gold_index].squeeze(-1).long()
            self._last_subgraph_source_node_ids.extend(((str(slice_idx), int(index)) for index in source_indices.tolist()))
            metadata_rows.append(torch.cat([pids, raw_position, gold_label_tensor, pred_cls, pred_score, pred_box, pred_keypoint], dim=-1))
            raw_positions.append(raw_position)
            semantic_rows.append(pred_semantic)
            logit_rows.append(pred_logits)
            supervision_rows.append(supervision_mask)
            slice_ids.extend([sid] * len(raw_position))
        node_width = NODE_META_DIM + PAPER_POSITION_DIM + self.hidden_dim + self.num_classes
        if not metadata_rows:
            self._last_subgraph_supervision_mask = torch.empty(0, dtype=torch.bool, device=self.device)
            return (torch.empty(0, node_width, device=self.device), torch.empty(2, 0, dtype=torch.long, device=self.device), torch.empty(0, 4, device=self.device))
        metadata = torch.cat(metadata_rows, dim=0).float().to(self.device)
        raw_positions = torch.cat(raw_positions, dim=0).float().to(self.device)
        semantic_features = torch.cat(semantic_rows, dim=0).float().to(self.device)
        detector_logits = torch.cat(logit_rows, dim=0).float().to(self.device)
        self._last_subgraph_supervision_mask = torch.cat(supervision_rows, dim=0).to(device=self.device, dtype=torch.bool)
        slice_ids = torch.tensor(slice_ids, device=self.device)
        paper_positions = self._paper_positions(raw_positions, spacing=spacing, coordinate_space_size=coordinate_space_size, image_size=image_size, slice_index_origin=slice_index_origin, num_slices=num_slices)
        all_nodes = torch.cat([metadata, paper_positions, semantic_features, detector_logits], dim=-1)
        self.last_paper_positions = paper_positions
        node_gold_label = metadata[:, 4].long()
        node_pred_label = metadata[:, 5].long()
        # 训练可使用监督关系；推理只能使用检测器的预测类别。
        topology_label = node_pred_label if self.prediction_only_train_topology or not self.training else node_gold_label
        (patient_label2order, _) = self._label2order_for_prediction_labels(topology_label)
        self.last_topology_label = topology_label
        node_order = patient_label2order[topology_label]
        num_nodes = len(all_nodes)
        # 建边距离由归一化三维位置距离和视觉余弦距离共同决定。
        spatial_dists = torch.cdist(paper_positions, paper_positions)
        feat_dists = (1 - F.cosine_similarity(semantic_features.unsqueeze(1), semantic_features.unsqueeze(0), dim=-1)) / 2
        dist_mat = spatial_dists + feat_dists
        num_scales = 3
        neighbours_per_scale = 2
        local_edges = []
        edges_type = []
        paper_receiver_direction = self.edge_direction in {'receiver', 'paper', 'neighbor_to_center'}

        def append_center_neighbor_edge(center_idx, neighbor_idx, edge_meta):
            center_idx = int(center_idx)
            neighbor_idx = int(neighbor_idx.item()) if torch.is_tensor(neighbor_idx) else int(neighbor_idx)
            if paper_receiver_direction:
                local_edges.append((neighbor_idx, center_idx))
            else:
                local_edges.append((center_idx, neighbor_idx))
            edges_type.append(edge_meta)
        if self.use_ccr:
            for center in range(num_nodes):
                same_slice = slice_ids == slice_ids[center]
                not_self = torch.arange(num_nodes, device=self.device) != center
                # 同切片与跨切片分别选邻居；边元数据的第二项分别标记为 0、1。
                intra = same_slice & not_self
                inter = ~same_slice & not_self
                if intra.any():
                    candidates = torch.where(intra)[0]
                    candidates = candidates[dist_mat[center, candidates] <= self.cchgc_d0]
                    if candidates.numel() > 0:
                        order = dist_mat[center, candidates].argsort()
                        for scale in range(num_scales):
                            start = scale * neighbours_per_scale
                            end = min((scale + 1) * neighbours_per_scale, len(candidates))
                            if start >= len(candidates):
                                break
                            for neighbour in candidates[order[start:end]]:
                                importance = int(torch.abs(node_order[center] - node_order[neighbour]) == 1)
                                append_center_neighbor_edge(center, neighbour, (scale, 0, importance))
                if inter.any():
                    candidates = torch.where(inter)[0]
                    candidates = candidates[dist_mat[center, candidates] <= self.cchgc_d0]
                    if candidates.numel() > 0:
                        order = dist_mat[center, candidates].argsort()
                        for scale in range(num_scales):
                            start = scale * neighbours_per_scale
                            end = min((scale + 1) * neighbours_per_scale, len(candidates))
                            if start >= len(candidates):
                                break
                            for neighbour in candidates[order[start:end]]:
                                same_track_label = topology_label[center] == topology_label[neighbour] and topology_label[center] > 0
                                append_center_neighbor_edge(center, neighbour, (scale, 1, int(same_track_label)))
        else:
            for center in range(num_nodes):
                same_slice = slice_ids == slice_ids[center]
                for neighbour in range(num_nodes):
                    if center != neighbour:
                        append_center_neighbor_edge(center, neighbour, (0, 0 if same_slice[neighbour] else 1, 1))
        if not local_edges:
            return (all_nodes, torch.empty(2, 0, device=self.device, dtype=torch.long), torch.empty(0, 4, device=self.device))
        local_src = torch.tensor([edge[0] for edge in local_edges], device=self.device)
        local_dst = torch.tensor([edge[1] for edge in local_edges], device=self.device)
        edge_weight = torch.cat((torch.exp(-dist_mat[local_src, local_dst]).unsqueeze(-1), torch.tensor(edges_type, device=self.device)), dim=-1)
        edge_index = torch.stack([local_src + global_idx, local_dst + global_idx], dim=0)
        return (all_nodes, edge_index, edge_weight)

    @staticmethod
    def _fit_vector_dim(vector, size):
        vector = vector.flatten().float()
        if vector.numel() < size:
            vector = F.pad(vector, (0, size - vector.numel()))
        elif vector.numel() > size:
            vector = vector[:size]
        return vector

    def list2tensor(self, list_data, *, is_gold=False):
        boxes = []
        scores = []
        classes = []
        keypoints = []
        semantic_features = []
        class_logits = []
        for data in list_data:
            category = data.get('category', 'BG')
            det_score = float(data.get('score', 1.0))
            boxes.append(torch.tensor(data.get('bbox', [0, 0, 0, 0]), dtype=torch.float32))
            scores.append(det_score)
            keypoints.append(torch.tensor(data.get('keypoint', np.zeros((6, 2))), dtype=torch.float32).flatten())
            raw_logits = data.get('class_logits', data.get('detector_logits', data.get('feature', [])))
            logits = torch.as_tensor(raw_logits, dtype=torch.float32).flatten()
            if logits.numel() == len(self.detector_label2class):
                logits = logits[self.detector_projection_indices]
            else:
                logits = self._fit_vector_dim(logits, self.num_classes)
            if logits.numel() == 0:
                logits = torch.zeros(self.num_classes, dtype=torch.float32)
            if is_gold:
                if category not in self.class2label:
                    raise ValueError(f'Gold category {category!r} is excluded from this model')
                label = self.class2label[category]
            elif logits.numel() > 0:
                label = int(logits.argmax().item())
            else:
                label = self.class2label.get(category, self.bg_label)
            if not torch.any(logits) and 0 <= label < self.num_classes:
                logits[label] = det_score
            classes.append(label)
            class_logits.append(logits)
            raw_semantic = data.get('semantic_feature')
            if raw_semantic is None:
                raw_semantic = data.get('feature', [])
            semantic = torch.as_tensor(raw_semantic, dtype=torch.float32).flatten()
            if semantic.numel() == 0:
                semantic = torch.zeros(self.hidden_dim, dtype=torch.float32)
            semantic_features.append(self._fit_vector_dim(semantic, self.hidden_dim))
        return (torch.stack(boxes, 0), torch.tensor(scores).unsqueeze(-1), torch.tensor(classes).unsqueeze(-1), torch.stack(keypoints, 0), torch.stack(semantic_features, 0), torch.stack(class_logits, 0))

    def _build_proxy_nodes(self, node_pos, node_feat, pred_class, class_logits):
        """
        Build one permanent proxy for every non-background vertebra class.

        Assignment includes a dedicated null/background state so absent
        classes need not absorb node mass. The pooled contribution is
        evidence-gated so tiny diffuse mass cannot create a full proxy feature.
        The detector prior remains optional and weak.
        """
        num_nodes = node_pos.shape[0]
        num_proxies = int(self.proxy_label_ids.numel())
        if num_nodes == 0 or not self.use_proxy:
            return (torch.empty(0, node_feat.shape[-1], device=self.device), torch.empty(0, 3, device=self.device), torch.empty(num_nodes, 0, device=self.device), torch.ones(num_nodes, device=self.device))
        node_feat = node_feat.float()
        node_pos = node_pos.float()
        class_logits = class_logits.float()
        assign_query = self.proxy_assign_projector(node_feat)
        real_logits = assign_query @ self.proxy_class_embedding.transpose(0, 1) / math.sqrt(float(self.hidden_dim))
        real_logits = real_logits + self.proxy_assign_bias
        null_logits = self.proxy_null_head(node_feat).squeeze(-1)
        full_logits = node_feat.new_empty(num_nodes, self.num_classes)
        full_logits[:, self.bg_label] = null_logits
        full_logits[:, self.proxy_label_ids] = real_logits
        # 在代理初始化中弱融合检测器的类别概率和由候选位置估计的中心。
        if bool(getattr(self, 'prior_guided_proxy_init', False)):
            detector_probs = F.softmax(self._base_logits(class_logits), dim=-1)
            real_detector_probs = detector_probs[:, self.proxy_label_ids]
            class_prior = real_detector_probs.clamp_min(EPS).log()
            detector_mass = real_detector_probs.sum(dim=0).unsqueeze(-1)
            detector_anchor = real_detector_probs.transpose(0, 1) @ node_pos / detector_mass.clamp_min(EPS)
            detector_evidence = real_detector_probs.amax(dim=0).unsqueeze(-1)
            scan_center = node_pos.mean(dim=0, keepdim=True)
            detector_anchor = detector_evidence * detector_anchor + (1.0 - detector_evidence) * scan_center
            scan_scale = (node_pos - scan_center).square().sum(dim=-1).mean().sqrt().clamp_min(0.001)
            position_distance2 = (node_pos.unsqueeze(1) - detector_anchor.unsqueeze(0)).square().sum(dim=-1) / scan_scale.square()
            position_prior = -0.5 * position_distance2 / self.proxy_position_prior_temperature ** 2
            position_prior = position_prior * detector_evidence.squeeze(-1).unsqueeze(0)
            full_logits[:, self.proxy_label_ids] = full_logits[:, self.proxy_label_ids] + self.proxy_class_prior_weight * class_prior + self.proxy_position_prior_weight * position_prior
            full_logits[:, self.bg_label] = full_logits[:, self.bg_label] + self.proxy_class_prior_weight * detector_probs[:, self.bg_label].clamp_min(EPS).log()
        full_membership = F.softmax(full_logits, dim=-1)
        membership = full_membership[:, self.proxy_label_ids]
        null_membership = full_membership[:, self.bg_label]
        proxy_mass = membership.sum(dim=0).unsqueeze(-1)
        pooled_feat = membership.transpose(0, 1) @ node_feat / proxy_mass.clamp_min(EPS)
        pooled_pos = membership.transpose(0, 1) @ node_pos / proxy_mass.clamp_min(EPS)
        evidence = membership.amax(dim=0).unsqueeze(-1)
        scan_center = node_pos.mean(dim=0, keepdim=True)
        if getattr(self, 'proxy_feature_init', 'current') == 'evidence_fallback_pooled':
            proxy_feat = evidence * pooled_feat + (1.0 - evidence) * self.proxy_class_embedding
        else:
            proxy_feat = self.proxy_class_embedding + evidence * pooled_feat
        proxy_pos = evidence * pooled_pos + (1.0 - evidence) * scan_center
        # 下面的熵/相似度仅记录代理分配的诊断统计，不修改输出概率。
        conditional_membership = membership / membership.sum(dim=1, keepdim=True).clamp_min(EPS)
        top1 = conditional_membership.amax(dim=1)
        entropy = -(conditional_membership * conditional_membership.clamp_min(EPS).log()).sum(dim=1) / max(math.log(max(num_proxies, 2)), 1.0)
        proxy_soft_mass = conditional_membership.sum(dim=0)
        if num_proxies > 1:
            normalized_proxy_feat = F.normalize(proxy_feat, dim=-1)
            feat_similarity = normalized_proxy_feat @ normalized_proxy_feat.transpose(0, 1)
            upper = torch.triu_indices(num_proxies, num_proxies, offset=1, device=node_feat.device)
            feature_cosine = feat_similarity[upper[0], upper[1]]
            position_distance = torch.pdist(proxy_pos)
        else:
            feature_cosine = proxy_feat.new_empty(0)
            position_distance = proxy_pos.new_empty(0)
        self.last_initial_proxy_diagnostics = {'node_count': int(num_nodes), 'top1_sum': float(top1.detach().sum().item()), 'entropy_sum': float(entropy.detach().sum().item()), 'proxy_mass_sum': float(proxy_soft_mass.detach().sum().item()), 'proxy_mass_sq_sum': float(proxy_soft_mass.detach().square().sum().item()), 'proxy_count': int(num_proxies), 'feature_cosine_sum': float(feature_cosine.detach().sum().item()), 'feature_cosine_count': int(feature_cosine.numel()), 'position_distance_sum': float(position_distance.detach().sum().item()), 'position_distance_count': int(position_distance.numel())}
        self.last_initial_class_membership = full_membership
        self.last_initial_proxy_evidence = evidence.squeeze(-1)
        self.last_initial_proxy_label_ids = self.proxy_label_ids
        return (proxy_feat, proxy_pos, membership, null_membership)

    def _slcl_loss(self, cls_logits, edge_index, edge_weight, nodes=None):
        """
        edge_weight: weight+R+type+importance
        可选的结构化损失（保持原有逻辑但基于实例ID进行改进）
        """
        device = cls_logits.device
        loss = torch.tensor(0.0, device=device)
        if nodes is not None and nodes.shape[0] == cls_logits.shape[0]:
            rank_table = self._node_rank_table(nodes)
        else:
            rank_table = self.label2order.to(device=device, dtype=torch.float32)
            rank_table = rank_table.unsqueeze(0).expand(cls_logits.shape[0], -1)
        edge_type = edge_weight[:, 2].long()
        edge_importance = edge_weight[:, -1].long()
        zero_edge_mask = (edge_type == 0) & (edge_importance == 1)
        zero_edge_index = edge_index[:, zero_edge_mask]
        src_logits = cls_logits[zero_edge_index[0, :]]
        dst_logits = cls_logits[zero_edge_index[1, :]]
        src_class = torch.argmax(src_logits, dim=1)
        dst_class = torch.argmax(dst_logits, dim=1)
        valid_mask = (src_class != 0) & (dst_class != 0)
        valid_src_class = src_class[valid_mask]
        valid_dst_class = dst_class[valid_mask]
        valid_src_nodes = zero_edge_index[0, valid_mask]
        valid_dst_nodes = zero_edge_index[1, valid_mask]
        src_order = rank_table[valid_src_nodes, valid_src_class]
        dst_order = rank_table[valid_dst_nodes, valid_dst_class]
        if len(src_order):
            order_diff = src_order - dst_order - 1
            loss_weights = F.softplus(self.order_weights[valid_src_class])
            violation_loss = F.smooth_l1_loss(order_diff.float(), torch.zeros_like(order_diff.float()), reduction='none')
            weighted_loss = violation_loss * loss_weights
            loss += weighted_loss.mean()
        one_edge_mask = (edge_type == 1) & (edge_importance == 1)
        one_edge_index = edge_index[:, one_edge_mask]
        src_logits = cls_logits[one_edge_index[0, :]]
        dst_logits = cls_logits[one_edge_index[1, :]]
        src_class = torch.argmax(src_logits, dim=1)
        dst_class = torch.argmax(dst_logits, dim=1)
        valid_mask = (src_class != 0) & (dst_class != 0)
        valid_src_class = src_class[valid_mask]
        valid_dst_class = dst_class[valid_mask]
        if len(valid_src_class):
            cls_diff = valid_src_class - valid_dst_class
            loss_weights = F.softplus(self.order_weights[valid_src_class])
            violation_loss = F.smooth_l1_loss(cls_diff.float(), torch.zeros_like(cls_diff.float()), reduction='none')
            weighted_loss = violation_loss * loss_weights
            loss += weighted_loss.mean()
            sim = F.cosine_similarity(src_logits, dst_logits, dim=-1)
            loss += (1 - sim).mean()
        return loss

    def forward(self, detector_results):
        return self.forward_refine_results(detector_results)
RefineModel = MainModel
