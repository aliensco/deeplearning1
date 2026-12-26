"""IoU、坐标变换与贪心匹配；greedy_match用于监督标签匹配。"""
import math
import torch
DEVICE = torch.device("cpu")

def IOU(a, b, iou_type="iou", mode="xyxy"):
    """
    纯PyTorch IOU/GIOU/DIOU/CIOU计算
    """
    # 转为张量并标准化
    a = torch.as_tensor(a, dtype=torch.float32, device=DEVICE).reshape(-1, 4)
    b = torch.as_tensor(b, dtype=torch.float32, device=DEVICE).reshape(-1, 4)
    
    # 转换为xyxy格式
    a = ConvertCoords(a, mode=f"{mode}2xyxy")
    b = ConvertCoords(b, mode=f"{mode}2xyxy")

    # 计算宽高和面积
    a_w, a_h = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    b_w, b_h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]  

    a_area = a_w * a_h
    b_area = b_w * b_h

    # 计算交集
    i_w = torch.minimum(a[:, 2].unsqueeze(1), b[:, 2]) - torch.maximum(a[:, 0].unsqueeze(1), b[:, 0])
    i_h = torch.minimum(a[:, 3].unsqueeze(1), b[:, 3]) - torch.maximum(a[:, 1].unsqueeze(1), b[:, 1])
    i_w = torch.clamp(i_w, min=0)
    i_h = torch.clamp(i_h, min=0)
    i_area = i_w * i_h
    
    # 计算并集
    u_area = a_area.unsqueeze(1) + b_area - i_area
    u_area = torch.clamp(u_area, min=1e-8) 

    # 基础IOU
    IoUs = i_area / u_area

    # 扩展IOU计算
    if iou_type in ["diou", "ciou"]:
        # 最小包围框
        c_w = torch.maximum(a[:, 2].unsqueeze(1), b[:, 2]) - torch.minimum(a[:, 0].unsqueeze(1), b[:, 0])
        c_h = torch.maximum(a[:, 3].unsqueeze(1), b[:, 3]) - torch.minimum(a[:, 1].unsqueeze(1), b[:, 1])
        c2 = c_w**2 + c_h**2 + 1e-8
        
        # 中心点距离平方
        a_center = (a[:, 0] + a[:, 2]).unsqueeze(1) / 2, (a[:, 1] + a[:, 3]).unsqueeze(1) / 2
        b_center = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        rho2 = ((b_center[0] - a_center[0])**2 + (b_center[1] - a_center[1])**2)
        
        if iou_type == "ciou":
            # 长宽比一致性
            v = (4 / math.pi**2) * torch.pow(
                torch.atan(b_w / (b_h + 1e-8)) - torch.atan(a_w.unsqueeze(1) / (a_h.unsqueeze(1) + 1e-8)), 
                2
            )
            alpha = v / (v - IoUs + 1 + 1e-8)
            IoUs = IoUs - (rho2 / c2) - alpha * v
        else:  # DIOU
            IoUs = IoUs - rho2 / c2
            
    elif iou_type == "giou":
        # GIOU计算
        cw = torch.maximum(a[:, 2], b[:, 2]) - torch.minimum(a[:, 0], b[:, 0])
        ch = torch.maximum(a[:, 3], b[:, 3]) - torch.minimum(a[:, 1], b[:, 1])
        c_area = cw * ch + 1e-8
        IoUs = IoUs - (c_area - u_area) / c_area       

    return IoUs

def ConvertCoords(bboxes, mode="xyxy2tlwh"):
    """
    纯PyTorch bbox格式转换
    """
    assert mode in [
        "xyxy2tlwh", "tlwh2xyxy", "xyxy2xywh", "xywh2xyxy",
        "tlwh2xywh", "xywh2tlwh", "xyxy2xyxy"
    ], f"Unsupported mode: {mode}"

    if not torch.is_tensor(bboxes):
        bboxes = torch.as_tensor(bboxes, dtype=torch.float32, device=DEVICE)
    
    if bboxes.numel() == 0:
        return bboxes
    
    bboxes = bboxes.reshape(-1, 4)
    
    if mode == "xyxy2tlwh":
        tl = bboxes[..., :2]
        wh = bboxes[..., 2:] - bboxes[..., :2]
        bboxes = torch.cat([tl, wh], dim=-1)
    elif mode == "tlwh2xyxy":
        tl = bboxes[..., :2]
        br = tl + bboxes[..., 2:]
        bboxes = torch.cat([tl, br], dim=-1)
    elif mode == "xyxy2xywh":
        center = (bboxes[..., :2] + bboxes[..., 2:]) / 2
        wh = bboxes[..., 2:] - bboxes[..., :2]
        bboxes = torch.cat([center, wh], dim=-1)
    elif mode == "xywh2xyxy":
        center = bboxes[..., :2]
        wh = bboxes[..., 2:]
        tl = center - wh / 2
        br = center + wh / 2
        bboxes = torch.cat([tl, br], dim=-1)
    elif mode == "tlwh2xywh":
        tl = bboxes[..., :2]
        wh = bboxes[..., 2:]
        center = tl + wh / 2
        bboxes = torch.cat([center, wh], dim=-1)
    elif mode == "xywh2tlwh":
        center = bboxes[..., :2]
        wh = bboxes[..., 2:]
        tl = center - wh / 2
        bboxes = torch.cat([tl, wh], dim=-1)
    
    return bboxes

def greedy_match(cost_matrix: torch.Tensor, threshold: float = float('inf')):
    """
    贪心匹配，返回匹配的行索引和列索引。
    当最小代价大于 threshold 时停止匹配。
    """
    N, M = cost_matrix.shape
    # 复制矩阵用于修改，标记已匹配的位置为无穷大
    cost = cost_matrix.clone()
    # 记录匹配结果
    row_ind = []
    col_ind = []

    # 向量化循环：每次找全局最小
    while True:
        # 找到当前最小的元素
        min_val = cost.min()
        if min_val == float('inf') or min_val > threshold:
            break
        # 找到其坐标
        min_flat = cost.argmin()
        r = min_flat // M
        c = min_flat % M

        # 记录匹配
        row_ind.append(r.item())
        col_ind.append(c.item())

        # 锁定该行和列（设为无穷大，不再参与匹配）
        cost[r, :] = float('inf')
        cost[:, c] = float('inf')

    # 转换为Tensor返回
    return torch.tensor(row_ind, device=cost_matrix.device), torch.tensor(col_ind, device=cost_matrix.device)
