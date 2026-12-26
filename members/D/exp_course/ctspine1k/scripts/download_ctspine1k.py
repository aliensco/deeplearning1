"""按病例清单从 Hugging Face 拉取 CTSpine1K 的影像与分割掩膜（断点续传、可只下子集）。

为什么不用整库下载：全库 1005 例、约 150GB，本实验只需要 120–160 例。
Hugging Face 的 snapshot_download 支持按 allow_patterns 只取需要的文件，
已下过的文件会跳过，所以中断后重跑命令即可续传。

用法（国内网络建议加 --mirror）：
    python download_ctspine1k.py --cases cases.txt --out ../data/raw --mirror
    python download_ctspine1k.py --cases cases.txt --out ../data/raw --dry-run

依赖：
    python -m pip install huggingface_hub
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ID = "alexanderdann/CTSpine1K"     # 官方 README 在 2025-05 指向的这个 HF 镜像库
REVISION = "9b454add169b94f2c322ad6f08b66823975e8dbd"  # 已下载240份文件的共同版本
MIRROR = "https://hf-mirror.com"        # 国内镜像，等价于官方站点的文件服务


def read_cases(path: Path) -> list[str]:
    """读病例清单：一行一个病例名，允许 # 注释与空行。

    病例名用原始文件名去掉扩展名，例如:
        liver_106
        verse506_CT-iso
        1.3.6.1.4.1.9328.50.4.0004
    """
    cases: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name:
            cases.append(name)
    if not cases:
        raise SystemExit(f"清单为空: {path}")
    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True, type=Path, help="病例清单 txt")
    ap.add_argument("--out", required=True, type=Path, help="下载根目录，最终落在 <out>/volumes 与 <out>/labels")
    ap.add_argument("--mirror", action="store_true", help="使用 hf-mirror.com 镜像（国内网络）")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要下载的文件模式，不联网")
    ap.add_argument("--workers", type=int, default=4, help="并行下载线程数，网差时调到 1–2")
    ap.add_argument("--revision", default=REVISION, help="固定原始数据版本，避免未来下载内容漂移")
    args = ap.parse_args()

    cases = read_cases(args.cases)
    # 仓库实际结构：raw_data/{volumes,labels}/<来源数据集>/<case>.nii.gz
    # 来源目录名随病例不同（COLONOG / COVID-19 / HNSCC-3DCT-RT / MSD-T10），
    # 所以用 ** 通配，让服务端自己匹配。
    patterns: list[str] = []
    for c in cases:
        patterns.append(f"raw_data/volumes/**/{c}.nii.gz")
        patterns.append(f"raw_data/labels/**/{c}_seg.nii.gz")

    print(f"病例数 {len(cases)}，期望文件数 {len(patterns)}")
    print(f"数据版本：{args.revision}")
    if args.dry_run:
        for p in patterns[:10]:
            print("  ", p)
        if len(patterns) > 10:
            print(f"   ... 共 {len(patterns)} 条")
        return

    if args.mirror:
        os.environ["HF_ENDPOINT"] = MIRROR
        print(f"使用镜像 {MIRROR}")

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("缺少 huggingface_hub，请先: python -m pip install huggingface_hub")

    # local_dir 保留原始目录结构；max_workers 控制并发；repo_type 必填 dataset
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(args.out),
        allow_patterns=patterns,
        max_workers=args.workers,
    )

    # 事后核对：缺文件就明确报出来，而不是让后续脚本莫名失败
    missing = []
    for c in cases:
        img = list((args.out / "raw_data" / "volumes").glob(f"**/{c}.nii.gz"))
        lab = list((args.out / "raw_data" / "labels").glob(f"**/{c}_seg.nii.gz"))
        if not img or not lab:
            missing.append(c)
    print(f"完成。缺失 {len(missing)} 例")
    if missing:
        print("缺失清单：")
        for c in missing:
            print("  ", c)


if __name__ == "__main__":
    main()
