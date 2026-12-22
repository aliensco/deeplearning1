"""导出候选的启动器：把批大小限住，并绕开 CPU 版 torchvision 的 NMS。

两处需要这一层（都不改动课程包源码）：

1. **批大小**：`detector-tools/model_zoo/YOLOV8/data/loaders.py` 里
   `LoadMedicalImages.__init__` 把 `self.bs = min(len(self.im0), 32)` 写死了，
   于是一次性把同尺寸的 32 张切片塞进网络。YOLOv8l@640 在 8GB 卡上走几层就
   `CUDA out of memory`。推理逐图独立，批大小只影响显存峰值和吞吐，
   所以这里把 `bs` 夹到 `--batch`（默认 8）。

2. **NMS 算子**：本机装的是 `torchvision 0.24.1+cpu`（torch 是 2.9.1+cu128），
   没有编译 CUDA 版的 `torchvision::nms`，后处理一调就
   `NotImplementedError: ... 'torchvision::nms' ... CUDA`。NMS 只作用在几十个框上，
   放 CPU 算与放 GPU 算结果同构、耗时可以忽略，所以这里给 `nms` 加一个
   「CUDA 输入就搬到 CPU 算、再把索引搬回去」的兜底。
   根治办法是装 `torchvision==0.24.1+cu128`（约几 MB，`--no-deps` 即可），
   但那要改你的 conda 环境，没经你同意我不动。

用法（工作目录无所谓，脚本会自己把 detector-tools 放进 sys.path）：
    python export_candidates.py --config ../detector_cfg/ctspine1k_detector.yaml --limit 2
    python export_candidates.py --config ../detector_cfg/ctspine1k_detector.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

REPO_DIR = Path(__file__).resolve().parents[2]
DETECTOR_DIR = REPO_DIR / "detector-tools"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="检测器配置（yaml）；--merge 模式下不需要")
    ap.add_argument("--split", default="all", choices=["train", "public", "all"])
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 例，用于试跑")
    ap.add_argument("--output", default=None, help="覆盖配置里的 output_cache")
    ap.add_argument("--batch", type=int, default=8, help="每次送进网络的切片数上限")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="只跑第 K 片（1..N），用于控制单进程的内存峰值；跑完用 --merge 合并")
    ap.add_argument("--only", default=None,
                    help="只跑指定病例（逗号分隔），一例一进程时用，把内存峰值压到单例")
    ap.add_argument("--merge", nargs="+", default=None, metavar="CACHE",
                    help="把若干分片缓存合并成 --output 指定的一个文件，不跑推理")
    args = ap.parse_args()

    if not args.merge and not args.config:
        ap.error("要么给 --config 跑推理，要么给 --merge 合并分片")

    if args.merge:
        import gzip
        import json
        merged: dict = {}
        for p in args.merge:
            part = json.loads(gzip.decompress(Path(p).read_bytes()))
            overlap = set(merged) & set(part)
            if overlap:
                raise ValueError(f"分片重叠 {len(overlap)} 例，例如 {list(overlap)[:2]}")
            merged.update(part)
        out = Path(args.output or (DETECTOR_DIR / "outputs" / "yolo_cache_ctspine1k.json.gz"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(gzip.compress(json.dumps(merged, separators=(",", ":")).encode(), mtime=0))
        print(f"MERGED {len(merged)} 例 → {out}")
        return

    # 缓解显存碎片：小卡上反复申请/释放不同尺寸的激活很常见
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, str(DETECTOR_DIR))
    os.chdir(DETECTOR_DIR)          # export_yolo 里用的是相对 import

    import torchvision

    original_nms = torchvision.ops.nms

    def nms_with_cpu_fallback(boxes, scores, iou_threshold):
        """CPU 版 torchvision 没有 CUDA 核：搬到 CPU 算，再把索引搬回原设备。"""
        if boxes.is_cuda or scores.is_cuda:
            idx = original_nms(boxes.detach().cpu(), scores.detach().cpu(), iou_threshold)
            return idx.to(boxes.device)
        return original_nms(boxes, scores, iou_threshold)

    torchvision.ops.nms = nms_with_cpu_fallback

    from model_zoo.YOLOV8.data import loaders

    original_init = loaders.LoadMedicalImages.__init__

    def capped_init(self, im0, imgsz=640):
        original_init(self, im0, imgsz)
        self.bs = max(1, min(self.bs, args.batch))

    loaders.LoadMedicalImages.__init__ = capped_init

    import export_yolo

    argv = ["export_yolo.py", "--config", str(Path(args.config).resolve()),
            "--split", args.split]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    if args.output:
        argv += ["--output", str(Path(args.output).resolve())]

    # 分片/单例：export_yolo 只认 <dataset_dir>/{train,public}.txt，这里临时把清单换成交错
    # 切片的子集（全塞进 train.txt，public.txt 留空）。两处防崩设计：
    #   ① 开跑前先从 splits 重建全量清单——上次如果被强杀（finally 没跑到）留下残缺清单，
    #      这一步会自愈，不会一路「只找到 0/N 个病例」；
    #   ② finally 恢复的是「从 splits 重建的全量清单」，不是崩溃现场的快照。
    list_restore = None
    if args.only or args.shard:
        from make_detector_lists import write_list

        k, n = (int(v) for v in args.shard.split("/")) if args.shard else (1, 1)
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        data_dir = (Path(args.config).resolve().parent / cfg["dataset_dir"]).resolve()
        train_txt, public_txt = data_dir / "train.txt", data_dir / "public.txt"
        full = {}
        for split in ("train", "public"):
            write_list(data_dir / "splits" / f"{split}.txt", data_dir / f"{split}.txt",
                       data_dir / "images")
            full[split] = (data_dir / f"{split}.txt").read_text("utf-8")
        names = full["train"].split() + full["public"].split()
        if args.only:
            want = {f"{c.strip()}.nii.gz" if not c.strip().endswith(".nii.gz") else c.strip()
                    for c in args.only.split(",") if c.strip()}
            chunk = [ln for ln in names if ln in want]
            if len(chunk) != len(want):
                raise ValueError(f"清单里只找到 {len(chunk)}/{len(want)} 个病例，检查名字对不对")
        else:
            chunk = names[k - 1::n]
        list_restore = (train_txt, public_txt, full["train"], full["public"])
        train_txt.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        public_txt.write_text("", encoding="utf-8")
        print(f"{'单例' if args.only else f'分片 {k}/{n}'}：{len(chunk)} 例")

    try:
        sys.argv = argv
        export_yolo.main()
    finally:
        if list_restore:
            train_txt, public_txt, train_body, public_body = list_restore
            train_txt.write_text(train_body, encoding="utf-8")
            public_txt.write_text(public_body, encoding="utf-8")


if __name__ == "__main__":
    main()

