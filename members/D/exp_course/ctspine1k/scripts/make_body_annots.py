"""复现整骨框，或生成历史二维开运算近似标签；不代表已验证的椎体标注。

为什么不重跑 YOLO：
  · 影像与检测器候选（detect_data）跟金标定义无关，换口径只需要改 gold_data；
  · 但 prepare_data.py 的金标正是从缓存里的 gold_data 拆出来的，所以换口径＝换缓存。

原始掩膜是什么：CTSpine1K 每例掩膜把**整块椎骨**涂成一个标签值
（椎体＋椎弓根＋椎板＋棘突＋横突，椎管在掩膜里多数层是被填实的实心块，
实测只有约 1/7 的层能看到椎管孔洞，所以"按椎管切"不可行）。

怎么近似出椎体：
  开运算按局部厚度筛选区域，不识别解剖结构或椎骨完整性。
  最大连通域也未必是椎体。历史 R=6 方案删除了部分整节标签，因此输出前必须
  明确确认近似性质；若有整节标签消失，还需另行允许，并写出逐节变更记录。
  R 的单位为像素；当前层内间距约为1毫米，不能把它称为精确的毫米半径。

用法：
  python ctspine1k/scripts/make_body_annots.py --mode whole --limit 5 --check   # 验证能零误差复现原框
  python ctspine1k/scripts/make_body_annots.py --mode body --radius 6 --out ctspine1k/outputs/yolo_cache_ctspine1k_body.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from prepare_ctspine1k import (ORDER, hull_6points, pir_grid,  # noqa: E402
                               read_slab, resample_sagittal)

REPO_DIR = Path(__file__).resolve().parents[2]
RAW = REPO_DIR / "ctspine1k/dataset/raw/raw_data"
ANNOTS = REPO_DIR / "ctspine1k/dataset/ct_gnn/images/annots"
CACHE = REPO_DIR / "ctspine1k/outputs/yolo_cache_ctspine1k.json.gz"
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
    sampling = ann["anisotropy_sampling"]
    # 新转换写精确请求间距；旧产物保留历史四位小数重建规则，避免悄然改变旧标签。
    lr_sp = float(sampling.get("requested_lr_spacing",
                              float(sampling["native_lr_spacing"]) * int(sampling["stride"])))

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


def compare_gold(old: dict, new: dict) -> dict:
    """双向比较键集合及坐标；仅最大偏差为零并不能排除缺失标签。"""
    def flatten(gold):
        result = {}
        for key, rows in gold.items():
            for row in rows:
                index = (key, row["category"])
                if index in result:
                    raise ValueError(f"同层同类标注重复：{index}")
                result[index] = np.asarray(row["bbox"], dtype=float)
        return result

    left, right = flatten(old), flatten(new)
    shared = left.keys() & right.keys()
    max_difference = max((float(np.abs(left[k] - right[k]).max()) for k in shared), default=0.0)
    old_categories = {c for _, c in left}
    new_categories = {c for _, c in right}
    return dict(missing=sorted(left.keys() - right.keys()), added=sorted(right.keys() - left.keys()),
                max_bbox_difference_px=max_difference,
                removed_vertebrae=sorted(old_categories - new_categories),
                added_vertebrae=sorted(new_categories - old_categories),
                old_boxes=len(left), new_boxes=len(right))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["whole", "body"], default="body")
    ap.add_argument("--radius", type=int, default=6, help="二维结构元素半径，单位为像素")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--out", type=Path, help="写出时必须指定新的缓存路径；已有文件不覆盖")
    ap.add_argument("--limit", type=int, default=0, help="只可与 --check 同用，避免输出混合标签缓存")
    ap.add_argument("--check", action="store_true", help="与现有缓存双向逐框核对，差异时返回非零状态")
    ap.add_argument("--accept-approximation", action="store_true",
                    help="确认 body 只是历史开运算近似，不能解释为经过验证的解剖标签")
    ap.add_argument("--allow-entire-vertebra-removal", action="store_true",
                    help="明确允许输出整节标签消失的探索缓存；删除名单仍写入变更记录")
    args = ap.parse_args()
    if args.radius < 1 or args.limit < 0:
        ap.error("radius 必须为正整数，limit 不能为负")
    if args.limit and not args.check:
        ap.error("--limit 只用于 --check；写缓存必须处理全部病例")
    if not args.check:
        if args.out is None:
            ap.error("请用 --out 指定新的输出缓存，避免覆盖历史实验")
        if args.mode == "body" and not args.accept_approximation:
            ap.error("body 是未验证的开运算近似；探索使用需显式 --accept-approximation")
        if args.out.exists() or args.out.with_name(args.out.name + ".changes.json").exists():
            raise FileExistsError("缓存或变更记录已存在，请指定全新的输出名称")

    cache = json.loads(gzip.decompress(args.cache.read_bytes()))
    names = list(cache)[:args.limit or None]
    print(f"[{args.mode} radius_px={args.radius}] 病例 {len(names)} 例", flush=True)
    changes = {}
    failures = []
    for name in names:
        gold = gold_for_case(name.removesuffix(".nii.gz"), args.mode, args.radius)
        change = compare_gold(cache[name].get("gold_data", {}), gold)
        changes[name] = change
        if change["missing"] or change["added"] or change["max_bbox_difference_px"] > 1e-6:
            failures.append(name)
        print(f"{name}: 原框={change['old_boxes']} 新框={change['new_boxes']} "
              f"整节消失={change['removed_vertebrae']} 最大共同框偏差={change['max_bbox_difference_px']:.6g}px",
              flush=True)
        if not args.check:
            cache[name]["gold_data"] = gold
    if args.check:
        if failures:
            raise SystemExit(f"核对未通过：{len(failures)} 例存在框集合或坐标差异")
        print("全部所选病例框集合与坐标核对通过")
        return

    removed = {n: c["removed_vertebrae"] for n, c in changes.items() if c["removed_vertebrae"]}
    if removed and not args.allow_entire_vertebra_removal:
        raise SystemExit("未写出缓存：出现整节标签消失。请先核验，探索性输出需显式 "
                         f"--allow-entire-vertebra-removal。删除名单：{removed}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as handle:
        handle.write(gzip.compress(json.dumps(cache, separators=(",", ":")).encode(), mtime=0))
    provenance = dict(mode=args.mode, radius_px=args.radius, min_area_px=MIN_PX,
                      anatomical_validity="not_validated" if args.mode == "body" else "whole_mask_boxes",
                      complete_removals_are_not_completeness_decisions=True,
                      source_cache=str(args.cache.resolve()),
                      source_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest(),
                      output_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(), changes=changes)
    args.out.with_name(args.out.name + ".changes.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print("写出", args.out)


if __name__ == "__main__":
    main()
