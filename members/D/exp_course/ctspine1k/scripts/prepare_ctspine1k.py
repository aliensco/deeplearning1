"""CTSpine1K → 课程 GNN 数据格式（影像 + 金标 + 元数据）。

做三件事：
1. 影像标准化：方向统一到 PIR，重采样成「矢状位切片堆」——层内 1mm，
   切片轴（左右方向）按课程包的抽层规则放粗：**有效间距 = stride × 本例原始左右采样间距**。

   课程包的规则写在 annots 的 anisotropy_sampling 里（verse19-pir-center-stride-v1，
   stride=4，offset=2，即沿左右方向每 4 张取 1 张），所以老师那 120 例的切片轴间距
   不是定值，而是 4/8/12mm 三种（4mm 62 例、8mm 48 例、12mm 10 例，实测）。
   这里照同一规则：CTS 原始层内 0.7~1.0mm × 4 → 2.8~4.0mm，得到每例 26~33 张切片，
   与老师包的中位 38 张同一量级。区别只在于我们是**等间距重采样**，课程包是**隔 4 取 1**，
   有效间距一致，采样方式不同（线性插值会顺带把相邻 1mm 层轻微平均）。
2. 标注转换：把像素级分割掩膜转成课程要求的「xyxy 框 + 6 点轮廓 + 类别」；
3. 元数据落地：每例写一份 annots/<case>.json，含全卷固定强度窗，
   供 detector-tools 的 ReadImage 复现同一套像素值。

为什么是矢状位：课程包的每个「切片」都是一张矢状面（一层内能看到 11 节椎体，
切片轴是左右方向）。轴向切片里同层只能看到 1~2 节椎体，图的先验会完全变样，
所以这里必须重放同样的重排，才谈得上「保持坐标空间一致」。

用法：
    python prepare_ctspine1k.py --raw ../data/raw --out ../data/ct_gnn --limit 5
    python prepare_ctspine1k.py --self-test          # 不需要真实数据，造一例走通全流程
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# 课程解剖顺序（不含 BG）；本子集实测仅有 1–24，对应 C1–L5。
ORDER = (
    [f"C{i}" for i in range(1, 8)]
    + [f"T{i}" for i in range(1, 13)]
    + [f"L{i}" for i in range(1, 7)]
)
STRIDE_LR = 4             # 切片轴抽层倍数，对齐课程包 anisotropy_sampling 的 stride=4
KEYPOINT_N = 6            # 课程金标固定 6 个轮廓点

# 路径一律相对本文件解析，换机器/换盘符都不用改配置
# 本文件位于 <仓库>/ctspine1k/scripts/，故 parents[2] 是仓库根 DL_course/
REPO_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_DIR / "ctspine1k" / "dataset"


def repo_rel(p: Path) -> str:
    """把仓库内的路径记成相对仓库根的 POSIX 形式，换机器后仍然有效。"""
    try:
        return Path(p).resolve().relative_to(REPO_DIR).as_posix()
    except ValueError:
        return Path(p).name

# PIR 方向矩阵（列 = 轴 0/1/2 的方向）：轴0=P(+y)，轴1=I(-z)，轴2=R(-x)
PIR_DIR = (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0)


# --------------------------------------------------------------------------- #
# 几何：直接重采样到「PIR 矢状位」网格
# --------------------------------------------------------------------------- #


# 目标网格的三个正交基向量（世界坐标恒为 LPS：P=+y，I=-z，R=-x）
AXES = (
    np.array([0.0, 1.0, 0.0]),    # 轴0 = P（前后）
    np.array([0.0, 0.0, -1.0]),   # 轴1 = I（头脚）
    np.array([-1.0, 0.0, 0.0]),   # 轴2 = R（左右）
)


def volume_corners(size, spacing, direction, origin) -> np.ndarray:
    """体数据 8 个角点的世界坐标（LPS，mm），形状 (8, 3)。"""
    M = np.array(direction, dtype=float).reshape(3, 3)
    o = np.array(origin, dtype=float)
    sp = np.array(spacing, dtype=float)
    pts = []
    for i in (0, size[0] - 1):
        for j in (0, size[1] - 1):
            for k in (0, size[2] - 1):
                pts.append(o + M @ (np.array([i, j, k], dtype=float) * sp))
    return np.array(pts)


def project_extent(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把角点投影到三个新轴上，返回 (lo, hi)：沿每个新轴的最小/最大坐标。"""
    proj = np.stack([corners @ a for a in AXES], axis=1)
    return proj.min(0), proj.max(0)


def pir_grid(size, spacing, direction, origin, lr_spacing: float) -> dict:
    """由**完整**体数据几何算出 PIR 矢状位目标网格（与是否分块读入无关）。

    返回 {"lo","hi","origin","spacing","size"}：
      origin/spacing/size 可直接喂给 Resample；lo/hi 是沿三个新轴的坐标范围。
    """
    lo, hi = project_extent(volume_corners(size, spacing, direction, origin))
    want = np.array([1.0, 1.0, lr_spacing])
    n = np.maximum(np.round((hi - lo) / want).astype(int) + 1, 1)
    sp = (hi - lo) / np.maximum(n - 1, 1)     # 尺寸与间距反算，两端严格对齐
    # lo 是「沿三个新轴的投影值」，不是世界坐标；原点要按基向量还原回去，
    # 否则输出网格会落到体数据外面（表现为整卷都是 -1024）。
    org = AXES[0] * lo[0] + AXES[1] * lo[1] + AXES[2] * lo[2]
    return {"lo": lo, "hi": hi, "origin": org, "spacing": sp, "size": n}


def resample_sagittal(img: sitk.Image, lr_spacing: float, interp: int,
                      grid: dict | None = None) -> sitk.Image:
    """把图像重采样到 PIR 矢状位网格；grid 不给就按传入图像自身的几何现算。

    为什么不用 DICOMOrient 再重采样：MSD-T10 的部分病例是 512×512×781 的
    32 位浮点，单个体数据就 800MB，方向重排要再复制一份，16GB 内存的机器上
    直接分配失败。这里直接算出目标网格，一次重采样到位。

    传入 grid 的另一个好处：可以先只读入一个「左右方向的薄片」（见 read_slab），
    再重采样到**全局**网格上，输出尺寸恒定、不同薄片之间坐标系一致。
    """
    if grid is None:
        grid = pir_grid(img.GetSize(), img.GetSpacing(), img.GetDirection(), img.GetOrigin(),
                        lr_spacing)
    rf = sitk.ResampleImageFilter()
    rf.SetSize([int(v) for v in grid["size"]])
    rf.SetOutputSpacing([float(v) for v in grid["spacing"]])
    rf.SetOutputDirection(PIR_DIR)
    rf.SetOutputOrigin([float(v) for v in grid["origin"]])
    rf.SetTransform(sitk.Transform())
    rf.SetInterpolator(interp)
    rf.SetDefaultPixelValue(-1024.0 if interp != sitk.sitkNearestNeighbor else 0.0)
    return rf.Execute(img)


def read_slab(path: Path, index: list[int], size: list[int], pixel_type: int) -> sitk.Image:
    """只把 NIfTI 的一个长方体子区域读进内存（ITK 的 NIfTI IO 支持分块流式读）。

    512×512×604 的 int16 体数据整体读要 316MB，加上 ITK 内部缓冲和
    GetArrayFromImage 的拷贝很容易把 16GB 机器顶爆；按左右方向切薄片读，
    峰值只和薄片厚度成正比。
    """
    r = sitk.ImageFileReader()
    r.SetFileName(str(path))
    r.ReadImageInformation()
    r.SetExtractIndex([int(v) for v in index])
    r.SetExtractSize([int(v) for v in size])
    r.SetOutputPixelType(pixel_type)
    return r.Execute()


def shift_origin(img: sitk.Image, axis: int, index: int) -> sitk.Image:
    """沿指定轴裁剪后修正原点，保证 spacing/direction/origin 三者自洽。"""
    d = np.array(img.GetDirection()).reshape(3, 3)
    sp = np.array(img.GetSpacing())
    o = np.array(img.GetOrigin()) + d[:, axis] * sp[axis] * index
    img.SetOrigin([float(v) for v in o])
    return img


# --------------------------------------------------------------------------- #
# 标注：掩膜 → 框 + 6 点轮廓
# --------------------------------------------------------------------------- #
def hull_6points(ys: np.ndarray, xs: np.ndarray) -> list[list[float]]:
    """用凸包近似椎体轮廓，再按等角度取 6 个点（课程金标是 6 点闭合多边形）。"""
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    # 去重后按 x 排序，Andrew monotone chain 求凸包
    pts = np.unique(pts, axis=0)
    if len(pts) < 3:
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        return [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)],
                [float(x0), float(y1)], [float(x0), float(y0)], [float(x1), float(y1)]]
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(tuple(p))
    upper: list = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(tuple(p))
    hull = np.array(lower[:-1] + upper[:-1])

    cx, cy = hull[:, 0].mean(), hull[:, 1].mean()
    ang = np.arctan2(hull[:, 1] - cy, hull[:, 0] - cx)
    out = []
    for k in range(KEYPOINT_N):
        target = -np.pi + 2 * np.pi * k / KEYPOINT_N
        idx = int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - target))))))
        out.append([float(hull[idx, 0]), float(hull[idx, 1])])
    return out


def direct_label_map(lab: np.ndarray) -> dict[int, str]:
    """掩膜整数值 → 类别名：CTSpine1K 用的是**全局类别编号**。

    实测 120 例：118 例的编号在 1–25 内连续（liver_31/34 有缺号，属于该例本身
    缺少某几节标注），最大编号 24，且沿头脚方向编号严格递增——说明编号就是
    全局类别序号：1=C1, 2=C2, …, 7=C7, 8=T1, …, 19=T12, 20=L1, …, 24=L5。
    这与课程 categories.json 前 25 项的顺序完全一致，可以直接查表，不需要猜。
    """
    out: dict[int, str] = {}
    for v in np.unique(lab):
        v = int(v)
        if v <= 0:
            continue
        if v > len(ORDER):
            raise ValueError(f"标签值 {v} 超出解剖顺序表（1–{len(ORDER)}）")
        out[v] = ORDER[v - 1]
    return out


def order_check(lab: np.ndarray, id2cat: dict[int, str]) -> str:
    """沿头脚轴验证「编号越大越靠下」，返回 "" 表示通过。

    PIR 之后 axis1 的方向是 Inferior，索引增大 = 向脚侧；解剖顺序表也是
    从头到脚，所以各类别的平均 axis1 索引必须随类别顺序单调递增。
    """
    sub = lab[::4, ::4, ::4]
    idx = np.nonzero(sub)
    vals = sub[idx]
    ys = idx[1]
    cent: dict[int, float] = {}
    for v in np.unique(vals):
        if v > 0:
            cent[int(v)] = float(ys[vals == v].mean())
    seq = [id2cat[v] for v in sorted(cent, key=cent.get)]
    pos = [ORDER.index(c) for c in seq]
    if pos != sorted(pos):
        return "顺序异常:" + "→".join(seq)
    return ""


def geometric_label_map(lab: np.ndarray, top_label: str) -> dict[int, str]:
    """备用：按几何位置从头往下依次命名（仅在编号方案未知时使用）。

    取每个标签值的质心，沿 PIR 的头脚轴（axis 1）从小到大排序=从上到下，
    再从 top_label 起按解剖顺序依次命名。
    """
    ids = [int(v) for v in np.unique(lab) if v > 0]
    if not ids:
        return {}
    sub = lab[::4, ::4, ::4]
    idx = np.nonzero(sub)
    vals = sub[idx]
    ys = idx[1]
    centroids = {v: float(ys[vals == v].mean()) for v in ids}
    ids.sort(key=lambda v: centroids[v])
    start = ORDER.index(top_label)
    if start + len(ids) > len(ORDER):
        raise ValueError(f"{len(ids)} 个标签从 {top_label} 起会超出解剖顺序表")
    return {v: ORDER[start + i] for i, v in enumerate(ids)}


def slice_gold(lab2d: np.ndarray, id2cat: dict[int, str]) -> list[dict]:
    """单层掩膜 → 该层的金标列表（与课程 labels 字段完全一致）。"""
    out = []
    for v, cat in id2cat.items():
        ys, xs = np.nonzero(lab2d == v)
        if len(xs) == 0:
            continue
        # 保留历史面积阈值以复现旧实验；未证明小于30像素的区域均为噪声。
        if len(xs) < 30:
            continue
        out.append({
            "annot_type": "polygon",
            "category": cat,
            "visible": True,
            "keypoint": hull_6points(ys, xs),
            "bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
            "bbox_mode": "xyxy",
            "score": 1.0,
        })
    # 同一层按从上到下的解剖顺序输出，便于人工比对
    order = {c: i for i, c in enumerate(ORDER)}
    out.sort(key=lambda d: order.get(d["category"], 99))
    return out


# --------------------------------------------------------------------------- #
# 单例处理
# --------------------------------------------------------------------------- #
def validate_geometry(image, label, name: str) -> None:
    """尺寸相同还不够：必须确认掩膜与影像处于同一物理空间。"""
    if image.GetSize() != label.GetSize():
        raise ValueError(f"{name}: 影像与掩膜尺寸不一致")
    for attribute in ("GetSpacing", "GetOrigin", "GetDirection"):
        left, right = getattr(image, attribute)(), getattr(label, attribute)()
        if not np.allclose(left, right, atol=1e-5, rtol=0):
            raise ValueError(f"{name}: 影像与掩膜 {attribute} 不一致：{left} / {right}")


def process_case(img_path: Path, lab_path: Path, out: Path, args) -> dict:
    # 0) 只读头信息：确认几何一致，并算出**全局** PIR 网格（此时不碰体数据）
    ri = sitk.ImageFileReader()
    ri.SetFileName(str(img_path))
    ri.ReadImageInformation()
    rl = sitk.ImageFileReader()
    rl.SetFileName(str(lab_path))
    rl.ReadImageInformation()
    validate_geometry(ri, rl, img_path.name)
    # 在开始计算前检查目标，避免先写影像、再发现标注文件已存在。
    case = img_path.name[:-7] if img_path.name.endswith(".nii.gz") else img_path.stem
    targets = [out / "images" / f"{case}.nii.gz",
               out / "images" / "annots" / f"{case}.json"]
    if any(path.exists() for path in targets):
        raise FileExistsError(f"{case}: 已有转换产物，请指定新的 --out，不能覆盖旧实验")
    full_size, full_sp = ri.GetSize(), ri.GetSpacing()
    # 「左右」在源数据里是哪根轴：方向矩阵的列就是每根轴的世界方向，
    # 与右向量（AXES[2]）点积最大的那根就是左右轴。轴位 CT 一般是轴0。
    align = np.abs(np.array(ri.GetDirection(), dtype=float).reshape(3, 3).T @ AXES[2])
    lr_axis = int(np.argmax(align))
    if lr_axis != 0:
        # 下面按「源轴0 = 左右」做薄片读取，换别的朝向要改读法，宁可报错不要默默错
        raise ValueError(f"{img_path.name}: 左右轴落在源轴{lr_axis}，本脚本只支持轴0，请先检查方向")
    native_lr = float(full_sp[0])
    # 切片轴有效间距：默认 stride × 本例原始左右采样间距（课程包规则）；--lr-spacing 可覆盖
    stride = int(getattr(args, "stride", STRIDE_LR))
    if stride < 1 or args.context < 0:
        raise ValueError("stride 必须为正整数，context 不能为负")
    lr_sp = float(args.lr_spacing) if getattr(args, "lr_spacing", None) else stride * native_lr
    if not np.isfinite(lr_sp) or lr_sp <= 0:
        raise ValueError("左右方向目标间距必须为有限正数")
    grid = pir_grid(full_size, full_sp, ri.GetDirection(), ri.GetOrigin(), lr_sp)

    # 1) 定位「左右方向用到了哪几层」。掩膜的类别号只到 24，按 uint8 读即够，
    #    内存只有 int16 的一半；超大病例（MSD 的 871 层）再切成左右薄片扫描。
    n_vox = int(full_size[0]) * int(full_size[1]) * int(full_size[2])
    if n_vox <= 150_000_000:                     # ≤150MB(uint8)，一次读完更省时间
        lab_full = sitk.ReadImage(str(lab_path), sitk.sitkUInt8)
        # GetArrayView 是零拷贝视图，只沿 (k,j) 求最大值，不额外分配等大数组
        used_x = np.flatnonzero(sitk.GetArrayViewFromImage(lab_full).max(axis=(0, 1)) > 0)
        del lab_full
        gc.collect()
    else:
        hits: list[int] = []
        step = 64
        for xa in range(0, int(full_size[0]), step):
            w = min(step, int(full_size[0]) - xa)
            sl = read_slab(lab_path, [xa, 0, 0], [w, int(full_size[1]), int(full_size[2])],
                           sitk.sitkUInt8)
            hit = sitk.GetArrayViewFromImage(sl).max(axis=(0, 1)) > 0
            hits.extend((np.flatnonzero(hit) + xa).tolist())
            del sl, hit
            gc.collect()
        used_x = np.array(hits, dtype=int)
    if used_x.size == 0:
        raise ValueError(f"{img_path.name}: 掩膜全空")

    # 2) 只把「标注跨度 + 两端上下文」这一段左右薄片读进来（分块读，峰值几十 MB）
    sx = full_sp[0]
    ctx_native = int(np.ceil(args.context * lr_sp / max(sx, 1e-6))) + 2
    x0 = max(0, int(used_x[0]) - ctx_native)
    x1 = min(int(full_size[0]) - 1, int(used_x[-1]) + ctx_native)
    win = [x1 - x0 + 1, int(full_size[1]), int(full_size[2])]
    img = read_slab(img_path, [x0, 0, 0], win, sitk.sitkInt16)
    lab = read_slab(lab_path, [x0, 0, 0], win, sitk.sitkUInt8)

    # 3) 矢状位重采样到全局网格；影像线性插值，掩膜最近邻，保证两者落在同一网格
    img_r = resample_sagittal(img, lr_sp, sitk.sitkLinear, grid)
    del img
    lab_r = resample_sagittal(lab, lr_sp, sitk.sitkNearestNeighbor, grid)
    del lab
    gc.collect()
    spacing = np.array(img_r.GetSpacing())
    size = np.array(img_r.GetSize())

    arr = sitk.GetArrayFromImage(img_r)          # (z_lr, y_si, x_ap) float32
    del img_r
    lab_arr = sitk.GetArrayFromImage(lab_r).astype(np.int32)
    del lab_r
    gc.collect()

    # 4) 固定强度窗：全卷（重采样后、裁剪前）的 HU 极值，带 YOLO 的历史夹紧规则
    lo = max(-1000.0, float(arr.min()))
    hi = min(float(arr.max()), lo + 8000.0)
    if hi <= lo:
        raise ValueError(f"{img_path.name}: 强度窗退化 [{lo}, {hi}]")

    # 5) 只保留标注覆盖的左右范围，再向两侧各留 context 层空白；
    #    同时夹住「薄片实际覆盖到的层」，避免把薄片外面的默认像素当成数据
    slab_org = (np.array(ri.GetOrigin(), dtype=float)
                + np.array(ri.GetDirection()).reshape(3, 3)[:, 0] * full_sp[0] * x0)
    lo_s, hi_s = project_extent(volume_corners(win, full_sp, ri.GetDirection(), slab_org))
    sp2 = float(grid["spacing"][2])
    k0 = int(np.floor((lo_s[2] - grid["lo"][2]) / sp2)) - 1
    k1 = int(np.ceil((hi_s[2] - grid["lo"][2]) / sp2)) + 1
    lr_used = np.nonzero(lab_arr.reshape(lab_arr.shape[0], -1).max(axis=1) > 0)[0]
    if len(lr_used) == 0:
        raise ValueError(f"{img_path.name}: 掩膜全空")
    lo_i = max(0, int(lr_used.min()) - args.context, k0)
    hi_i = min(int(size[2]) - 1, int(lr_used.max()) + args.context, k1)
    arr = arr[lo_i:hi_i + 1]
    lab_arr = lab_arr[lo_i:hi_i + 1]
    img_c = sitk.GetImageFromArray(arr.copy())
    img_c.SetSpacing([float(v) for v in spacing])
    img_c.SetDirection(PIR_DIR)
    # 裁剪后原点要跟着平移，保持 spacing/direction/origin 三者自洽
    img_c.SetOrigin([float(v) for v in (np.array(grid["origin"], dtype=float)
                                        + AXES[2] * float(spacing[2]) * lo_i)])

    # 4) 标签值 → 类别名：默认按全局编号查表，再沿头脚轴做一致性校验
    if args.label_map:
        id2cat = {int(k): v for k, v in json.loads(Path(args.label_map).read_text("utf-8")).items()}
        warn = ""
    elif args.infer_order:
        id2cat = geometric_label_map(lab_arr, args.top_label)
        warn = ""
    else:
        id2cat = direct_label_map(lab_arr)
        warn = order_check(lab_arr, id2cat)

    # 5) 逐层金标
    gold = {}
    n_lab_slices = 0
    for k in range(lab_arr.shape[0]):
        rows = slice_gold(lab_arr[k], id2cat)
        if rows:
            n_lab_slices += 1
            gold[f"slice_{k}"] = rows

    # 6) 落盘：影像 + annots
    out.mkdir(parents=True, exist_ok=True)
    (out / "images" / "annots").mkdir(parents=True, exist_ok=True)
    case = img_path.name[:-7] if img_path.name.endswith(".nii.gz") else img_path.stem
    sitk.WriteImage(sitk.Cast(img_c, sitk.sitkInt16), str(out / "images" / f"{case}.nii.gz"))
    meta = {
        "image_name": f"{case}.nii.gz",
        "image_spacing": [float(v) for v in img_c.GetSpacing()],
        "image_size": [int(v) for v in img_c.GetSize()],
        "image_scale": [1.0, 1.0, 1.0],
        "image_direction": "PIR",
        "image_windowcenter": int((hi - lo) / 2),
        "image_windowwidth": int(hi - lo),
        "image_model": "NULL",
        "preprocess_intensity_window": {
            "version": "cckagnn-source-volume-window-v1",
            "minimum": lo,
            "maximum": hi,
            "output_minimum": 0.0,
            "output_maximum": 255.0,
            "source": "resampled-label-selected-slab-before-final-crop",
        },
        "provenance": {
            "cropping_uses_ground_truth": True,
            "gold_derivation": "whole-mask slice boxes; area >=30 pixels; six convex-hull sample points",
            "source_image": repo_rel(img_path),
            "source_spacing": [float(v) for v in full_sp],
            "source_size": [int(v) for v in full_size],
            "lr_window": [int(lo_i), int(hi_i)],
            "lr_native_window": [int(x0), int(x1)],
            "label_map": {str(k): v for k, v in id2cat.items()},
        },
        # 切片轴怎么放粗的：课程包用「每 stride 张取 1 张」，这里用等间距重采样，
        # 两者有效间距同源（stride × 原始左右采样间距），字段留痕便于报告里交代口径
        "anisotropy_sampling": {
            "version": "ccspine1k-pir-resample-v1",
            "course_package_rule": "verse19-pir-center-stride-v1 (stride=4, offset=2, select)",
            "stride": int(getattr(args, "stride", STRIDE_LR)),
            "sample_kind": "equidistant-resample",
            "native_lr_spacing": round(native_lr, 4),
            "requested_lr_spacing": lr_sp,
            "source_lr_spacing_exact": native_lr,
            "effective_lr_spacing": round(float(spacing[2]), 4),
        },
        "gold_data": gold,
    }
    (out / "images" / "annots" / f"{case}.json").write_text(
        json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    cats = sorted({r["category"] for rows in gold.values() for r in rows}, key=ORDER.index)
    return {
        "case": case,
        "n_slices": int(lab_arr.shape[0]),
        "spacing_lr": round(float(img_c.GetSpacing()[2]), 3),
        "n_labeled_slices": n_lab_slices,
        "n_vertebrae": len(id2cat),
        "top_label": cats[0] if cats else "",
        "bottom_label": cats[-1] if cats else "",
        "categories": "|".join(cats),
        "size_ap": int(img_c.GetSize()[0]),
        "size_si": int(img_c.GetSize()[1]),
        "window": f"[{lo:.0f},{hi:.0f}]",
        "order_check": warn or "ok",
    }


# --------------------------------------------------------------------------- #
# 自检：造一例合成数据，走通全流程
# --------------------------------------------------------------------------- #
def _make_case(path_img: Path, path_lab: Path, ids_top_to_bottom: list[int]) -> None:
    """造一例合成体数据：轴位 LPS 布局（和真实 CT 一致），8 节椎体沿头脚轴排开。

    刻意用轴位而不是 PIR：这样自检才能真正走一遍「方向重排 + 切片轴放粗」，
    否则 PIR 输入会让重排逻辑根本没被执行到。
    """
    size, spacing = (120, 200, 170), (1.0, 1.0, 1.0)   # x=R 左右, y=A 前后, z=S 头脚
    a = np.full((size[2], size[1], size[0]), -1000, dtype=np.int16)   # (S, A, R)
    lab = np.zeros_like(a, dtype=np.int16)
    for k, vid in enumerate(ids_top_to_bottom):
        z_top = 150 - 18 * k                     # 自上而下沿 S 排开
        a[z_top - 13:z_top + 1, 80:110, 45:75] = 200 + 40 * k
        lab[z_top - 13:z_top + 1, 80:110, 45:75] = vid
    img = sitk.GetImageFromArray(a)
    lab_img = sitk.GetImageFromArray(lab)
    for im in (img, lab_img):
        im.SetSpacing(spacing)
        im.SetOrigin((0.0, 0.0, 0.0))
        im.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))   # FS 恒等 = LPS 轴位
    sitk.WriteImage(img, str(path_img))
    sitk.WriteImage(lab_img, str(path_lab))


def self_test(args) -> None:
    tmp = Path(args.out) / "_selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(lr_spacing=None, stride=STRIDE_LR, context=1, label_map=None,
                            top_label="C1", infer_order=False)

    # 用例 1：编号自上而下递增 1..8，对应 C1..C7,T1，一致性校验应通过
    img_p, lab_p = tmp / "sample_ct.nii.gz", tmp / "sample_ct_seg.nii.gz"
    _make_case(img_p, lab_p, [1, 2, 3, 4, 5, 6, 7, 8])
    row = process_case(img_p, lab_p, tmp / "out", ns)

    meta = json.loads((tmp / "out" / "images" / "annots" / "sample_ct.json").read_text("utf-8"))
    cats = [r["category"] for rows in meta["gold_data"].values() for r in rows]
    assert row["n_vertebrae"] == 8, row
    assert set(cats) == {f"C{i}" for i in range(1, 8)} | {"T1"}, cats
    assert row["order_check"] == "ok", row["order_check"]
    assert abs(meta["image_spacing"][0] - 1.0) < 1e-6
    # 等间距网格对齐两端时存在尾差，但实际间距应接近请求值。
    assert abs(row["spacing_lr"] - STRIDE_LR) < 0.8, row["spacing_lr"]
    for rows in meta["gold_data"].values():
        for r in rows:
            x1, y1, x2, y2 = r["bbox"]
            assert 0 <= x1 < x2 <= meta["image_size"][0], r
            assert 0 <= y1 < y2 <= meta["image_size"][1], r
            assert len(r["keypoint"]) == KEYPOINT_N

    # 用例 2：编号方向反了（上大下小），一致性校验必须报警
    img_p2, lab_p2 = tmp / "flip_ct.nii.gz", tmp / "flip_ct_seg.nii.gz"
    _make_case(img_p2, lab_p2, [8, 7, 6, 5, 4, 3, 2, 1])
    row2 = process_case(img_p2, lab_p2, tmp / "out2", ns)
    assert row2["order_check"].startswith("顺序异常"), row2["order_check"]

    print(json.dumps(row, ensure_ascii=False, indent=2))
    print("反序用例的告警:", row2["order_check"])
    print("SELF-TEST OK")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=DATASET_DIR / "raw",
                    help="原始目录，需含 raw_data/volumes 与 raw_data/labels（默认仓库内 ctspine1k/dataset/raw）")
    ap.add_argument("--out", type=Path, default=DATASET_DIR / "ct_gnn",
                    help="输出目录（默认仓库内 ctspine1k/dataset/ct_gnn）")
    ap.add_argument("--cases", type=Path, default=DATASET_DIR / "_meta" / "cases_120.txt",
                    help="病例清单；不给则取 volumes 与 labels 的交集")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 例，用于试跑")
    ap.add_argument("--stride", type=int, default=STRIDE_LR,
                    help="切片轴抽层倍数，有效间距 = stride × 本例原始左右采样间距（课程包=4）")
    ap.add_argument("--lr-spacing", type=float, default=None,
                    help="手动指定切片轴间距(mm)；默认不填，按 --stride 规则逐例推算")
    ap.add_argument("--context", type=int, default=2, help="左右两端各留几层空白上下文")
    ap.add_argument("--top-label", default="C1", help="仅 --infer-order 时用：最靠上的椎体名")
    ap.add_argument("--infer-order", action="store_true",
                    help="不按全局编号查表，改为按几何位置顺序命名（编号方案未知时用）")
    ap.add_argument("--label-map", help="JSON 文件：{\"1\":\"C1\",...}，给了就不再推断")
    ap.add_argument("--self-test", action="store_true", help="用合成数据自检，不需要真实数据")
    args = ap.parse_args()
    if args.stride < 1 or args.context < 0 or args.limit < 0:
        ap.error("stride 必须为正整数，context 和 limit 不能为负")

    if args.self_test:
        self_test(args)
        return
    if not args.raw:
        ap.error("需要 --raw 或 --self-test")

    if args.cases:
        cases = [ln.strip() for ln in args.cases.read_text("utf-8").splitlines() if ln.strip()]
    else:
        vols = {p.name[:-7] for p in args.raw.rglob("*.nii.gz") if not p.name.endswith("_seg.nii.gz")}
        labs = {p.name[:-11] for p in args.raw.rglob("*_seg.nii.gz")}
        cases = sorted(vols & labs)
        missing = sorted(vols - labs)
        if missing:
            print(f"警告：{len(missing)} 例缺掩膜，已跳过，例如 {missing[:3]}", file=sys.stderr)
    if args.limit:
        cases = cases[:args.limit]

    # 整批预检必须在异常捕获之外，否则拒绝覆盖会被误写成转换失败并污染旧meta。
    if len(cases) != len(set(cases)):
        raise ValueError("病例清单有重复")
    for case in cases:
        for target in (args.out / "images" / f"{case}.nii.gz",
                       args.out / "images" / "annots" / f"{case}.json"):
            if target.exists():
                raise FileExistsError(f"已有转换产物，整批停止：{target}；请指定新的 --out")

    rows = []
    for i, c in enumerate(cases, 1):
        img_p = next(iter(args.raw.rglob(f"{c}.nii.gz")), None)
        lab_p = next(iter(args.raw.rglob(f"{c}_seg.nii.gz")), None)
        if img_p is None or lab_p is None:
            raise FileNotFoundError(f"{c}: 影像或掩膜不全，停止转换")
        try:
            row = process_case(img_p, lab_p, args.out, args)
        except Exception as e:
            raise RuntimeError(f"{c}: 转换失败，已停止；请检查当前新输出目录后再继续") from e
        rows.append(row)
        print(f"[{i}/{len(cases)}] {c} 层={row['n_slices']} 椎体={row['n_vertebrae']} "
              f"{row['top_label']}~{row['bottom_label']}", flush=True)

    if rows:
        csv_path = args.out / "meta.csv"
        args.out.mkdir(parents=True, exist_ok=True)
        # 分批跑时按病例合并，后面的结果覆盖前面的，避免每次覆盖整张表
        merged: dict[str, dict] = {}
        if csv_path.exists():
            with csv_path.open(encoding="utf-8") as f:
                for old in csv.DictReader(f):
                    merged[old["case"]] = old
        for r in rows:
            merged[r["case"]] = {k: str(v) for k, v in r.items()}
        # 旧表可能来自更早版本的脚本（少列），按「并集」写表头，缺的列留空
        fields: list[str] = []
        for row in merged.values():
            for k in row:
                if k not in fields:
                    fields.append(k)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            for k in sorted(merged):
                w.writerow(merged[k])
        print(f"写出 {csv_path}（累计 {len(merged)} 行）")


if __name__ == "__main__":
    main()

