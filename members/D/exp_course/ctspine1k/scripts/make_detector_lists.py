"""把患者级划分转成 detector-tools 要的清单，并生成这份数据的检测器配置。

为什么需要这一步：`export_yolo.py` 读的是 `<dataset_dir>/train.txt`、`<dataset_dir>/public.txt`
（每行一个 `<case>.nii.gz`），而我们的划分清单 `splits/*.txt` 存的是不带后缀的病例名。
两边格式不同，与其手工复制一份，不如用脚本从唯一真源（splits）派生，避免以后改动不同步。

用法（默认值即可，全部相对本文件解析）：
    python make_detector_lists.py
    python make_detector_lists.py --split-dir ../dataset/ct_gnn/splits --data-dir ../dataset/ct_gnn
产物：
    <data-dir>/train.txt、<data-dir>/public.txt   # 检测器要的清单
    ../detector_cfg/ctspine1k_detector.yaml        # 指向本数据集 + 冻结参考权重
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

# 本文件位于 <仓库>/ctspine1k/scripts/，parents[2] 是仓库根
REPO_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_DIR / "ctspine1k" / "dataset" / "ct_gnn"
CFG_DIR = REPO_DIR / "ctspine1k" / "detector_cfg"

# 检测器超参：与课程基线 detector-tools/detector.yaml 完全一致，
# 只把 dataset 指到新数据——「同一系统换数据」的对照才成立
DETECTOR_ARGS = {
    "weights": "../../detector-tools/weights/yolov8l_reference.pt",
    "output_cache": "../outputs/yolo_cache_ctspine1k.json.gz",
    "device": "0",
    "imgsz": 640,
    "conf": 0.05,
    "iou": 0.8,
    "agnostic_nms": True,
}


def write_list(split_txt: Path, out_txt: Path, images: Path) -> int:
    """把「病历名」清单写成「文件名」清单；顺手核对影像确实存在。"""
    names = [ln.strip() for ln in split_txt.read_text("utf-8").splitlines() if ln.strip()]
    missing = [n for n in names if not (images / f"{n}.nii.gz").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} 个病例找不到影像，例如 {missing[:3]}")
    text = "\n".join(f"{n}.nii.gz" for n in names) + "\n"
    if out_txt.exists():
        if out_txt.read_text(encoding="utf-8").splitlines() != text.splitlines():
            raise FileExistsError(f"检测清单与固定划分不同，拒绝覆盖：{out_txt}")
    else:
        out_txt.write_text(text, encoding="utf-8")
    return len(names)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--split-dir", type=Path, default=None, help="默认 <data-dir>/splits")
    ap.add_argument("--cfg-dir", type=Path, default=CFG_DIR)
    args = ap.parse_args()

    data_dir = args.data_dir
    split_dir = args.split_dir or (data_dir / "splits")
    images = data_dir / "images"

    for split in ("train", "public"):
        n = write_list(split_dir / f"{split}.txt", data_dir / f"{split}.txt", images)
        print(f"{split}: {n} 例 → {data_dir / f'{split}.txt'}")

    # dataset_dir 由 export_yolo 相对「配置文件所在目录」解析，所以这里写相对路径，
    # 整个仓库搬盘/换机器都不用改
    cfg = dict(DETECTOR_ARGS)
    cfg["dataset_dir"] = os.path.relpath(data_dir.resolve(), args.cfg_dir.resolve()).replace("\\", "/")
    cfg["weights"] = os.path.relpath(REPO_DIR / "detector-tools/weights/yolov8l_reference.pt", args.cfg_dir.resolve()).replace("\\", "/")
    cfg["output_cache"] = os.path.relpath(REPO_DIR / "ctspine1k/outputs/yolo_cache_ctspine1k.json.gz", args.cfg_dir.resolve()).replace("\\", "/")
    args.cfg_dir.mkdir(parents=True, exist_ok=True)
    out = args.cfg_dir / "ctspine1k_detector.yaml"
    if out.exists() and yaml.safe_load(out.read_text(encoding="utf-8")) != cfg:
        raise FileExistsError(f"已有检测配置不同，请指定新的 --cfg-dir：{out}")
    if not out.exists():
        out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"配置 → {out}")


if __name__ == "__main__":
    main()
