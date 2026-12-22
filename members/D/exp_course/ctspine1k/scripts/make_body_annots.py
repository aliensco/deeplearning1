"""把检测器缓存里的 gold_data 从"整骨外接框"换成"椎体口径"，生成一份新的缓存。

为什么不重跑 YOLO：
  · 影像与检测器候选（detect_data）跟金标定义无关，换口径只需要改 gold_data；
  · 但 prepare_data.py 的金标正是从缓存里的 gold_data 拆出来的，所以换口径＝换缓存。

原始掩膜是什么：CTSpine1K 每例掩膜把**整块椎骨**涂成一个标签值
（椎体＋椎弓根＋椎板＋棘突＋横突，椎管在掩膜里多数层是被填实的实心块，
实测只有约 1/7 的层能看到椎管孔洞，所以"按椎管切"不可行）。

怎么近似出椎体：
  椎体是椎骨里唯一"厚实"的部位——前后径 25–35mm，而椎弓根约 6–9mm、椎板 5–7mm、
  棘突更薄。用半径 R 的圆盘对每层掩膜做**形态学开运算**（先腐蚀再膨胀）：
  凡是装不下半径 R 圆盘的细结构（椎弓根、椎板、棘突、横突尖）都会被削掉，
  而椎体因为足够厚能保留下来（平坦边界不缩，只有尖角被磨圆）。
  再取最大连通域、求外接矩形，即该层"椎体口径"的框。
  R=6mm 是主口径（比椎弓根/椎板厚，又不会让病例整例为空）；R=5/7/8mm 作为敏感性对照。

用法：
  python ctspine1k/scripts/make_body_annots.py --mode whole --limit 5 --check   # 验证能零误差复现原框
  python ctspine1k/scripts/make_body_annots.py --mode body --radius 6 --out ctspine1k/outputs/yolo_cache_ctspine1k_body.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from prepare_ctspine1k import (ORDER, hull_6points, pir_grid,  # noqa: E402
                               read_slab, resample_sagittal)

RAW = Path("ctspine1k/dataset/raw/raw_data")
ANNOTS = Path("ctspine1k/dataset/ct_gnn/images/annots")
CACHE = Path("ctspine1k/outputs/yolo_cache_ctspine1k.json.gz")
MIN_PX = 30


def disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y) <= radius * radius


def body_region(mask: np.ndarray, foot: np.ndarray) -> np.ndarray:
    """单层掩膜 → 椎体近似区域（开运算削细结构 + 取最大连通域）。"""
    op = ndi.binary_opening(mask, structure=foot)
    if not op.any():
        return op
    lab, n = ndi.label(op)
    if n > 1:
        sizes = ndi.sum(op, lab, range(1, n + 1))
        op = lab == (int(np.argmax(sizes)) + 1)
    return op


def load_case_lab(case: str):
    """按 annots 里记录的读写窗口，复现该例重采样后的标签体（只读掩膜，不碰影像）。"""
    ann = json.loads((ANNOTS / f"{case}.json").read_text("utf-8"))
    prov = ann["provenance"]
    lo_i, hi_i = prov["lr_window"]
    x0, x1 = prov["lr_native_window"]
    id2cat = {int(k): v for k, v in prov["label_map"].items()}
    lr_sp = float(ann["anisotropy_sampling"]["native_lr_spacing"]) * int(
        ann["anisotropy_sampling"]["stride"])

    lab_path = None
    for src_dir in (RAW / "labels").iterdir():
        p = src_dir / f"{case}_seg.nii.gz"
        if p.exists():
            lab_path = p
            break
    if lab_path is None:
        raise FileNotFoundError(case)

    rl = sitk.ImageFileReader()
    rl.SetFileName(str(lab_path))
    rl.ReadImageInformation()
    grid = pir_grid(rl.GetSize(), rl.GetSpacing(), rl.GetDirection(), rl.GetOrigin(), lr_sp)
    win = [x1 - x0 + 1, int(rl.GetSize()[1]), int(rl.GetSize()[2])]
    slab = read_slab(lab_path, [x0, 0, 0], win, sitk.sitkUInt8)
    lab_r = resample_sagittal(slab, lr_sp, sitk.sitkNearestNeighbor, grid)
    lab = sitk.GetArrayFromImage(lab_r).astype(np.int32)[lo_i:hi_i + 1]
    del lab_r, slab
    want = (hi_i - lo_i + 1, ann["image_size"][1], ann["image_size"][0])
    if lab.shape != want:
        raise ValueError(f"{case}: 复现网格失败 {lab.shape} vs {want}")
    return lab, id2cat


def gold_for_case(case: str, mode: str, radius: int) -> dict:
    lab, id2cat = load_case_lab(case)
    foot = disk(radius)
    gold = {}
    for k in range(lab.shape[0]):
        rows = []
        for v, cat in id2cat.items():
            m = lab[k] == v
            if m.sum() < MIN_PX:
                continue
            if mode == "body":
                m = body_region(m, foot)
            ys, xs = np.nonzero(m)
            if len(xs) < MIN_PX:
                continue
            rows.append({
                "category": cat,
                "bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                "keypoint": hull_6points(ys, xs),
            })
        if rows:
            rows.sort(key=lambda r: ORDER.index(r["category"]))
            gold[f"slice_{k}"] = rows
    return gold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["whole", "body"], default="body")
    ap.add_argument("--radius", type=int, default=6, help="开运算圆盘半径（像素≈毫米），默认 6 即已入库的主口径")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 例，用于核对")
    ap.add_argument("--check", action="store_true", help="与缓存里的金标逐框比对（whole 模式下应完全一致）")
    args = ap.parse_args()

    cache = json.loads(gzip.decompress(args.cache.read_bytes()))
    names = list(cache)
    if args.limit:
        names = names[:args.limit]
    print(f"[{args.mode} r={args.radius}] 病例 {len(names)} 例")

    worst = 0.0
    for n in names:
        case = n.removesuffix(".nii.gz")
        gold = gold_for_case(case, args.mode, args.radius)
        if args.check:
            old = cache[n].get("gold_data", {})
            maxd = 0.0
            miss = 0
            for k, rows in old.items():
                bycat = {r["category"]: r for r in gold.get(k, [])}
                for r in rows:
                    nr = bycat.get(r["category"])
                    if nr is None:
                        miss += 1
                        continue
                    maxd = max(maxd, float(np.max(np.abs(np.array(r["bbox"]) - np.array(nr["bbox"])))))
            worst = max(worst, maxd)
            print(f"  {case}: 逐框最大偏差 {maxd:.1f}px, 缺失 {miss}")
        else:
            cache[n]["gold_data"] = gold

    if args.check:
        print(f"全部病例逐框最大偏差 = {worst:.1f}px")
        return

    default_name = f"yolo_cache_ctspine1k_body{'' if args.radius == 6 else f'_r{args.radius}'}.json.gz"
    out = args.out or args.cache.with_name(default_name)
    out.write_bytes(gzip.compress(json.dumps(cache, separators=(",", ":")).encode(), mtime=0))
    print("写出", out, f"{out.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
