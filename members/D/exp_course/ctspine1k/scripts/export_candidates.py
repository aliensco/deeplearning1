"""导出课程冻结检测器候选；分片只筛选文件，不改写划分清单。

命令行相对路径相对启动目录，配置内部路径相对配置文件。
--dry-run 检查病例与路径，不加载检测器。已有缓存禁止覆盖。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

REPO_DIR = Path(__file__).resolve().parents[2]
DETECTOR_DIR = REPO_DIR / "detector-tools"
DEFAULT_OUTPUT = REPO_DIR / "ctspine1k/outputs/yolo_cache_ctspine1k.json.gz"


def build_plan(config: Path, split: str, only: str | None = None,
               shard: str | None = None, limit: int = 0) -> tuple[dict, list[Path]]:
    """从固定清单派生本次文件列表；只读，不借用 train.txt 保存子集。"""
    config = config.resolve()
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    for key in ("dataset_dir", "weights", "output_cache"):
        cfg[key] = str((config.parent / cfg[key]).resolve())
    if not Path(cfg["weights"]).is_file():
        raise FileNotFoundError(cfg["weights"])
    groups = ["train", "public"] if split == "all" else [split]
    names = []
    for group in groups:
        source = Path(cfg["dataset_dir"]) / "splits" / f"{group}.txt"
        values = [line.strip() for line in source.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        names.extend(n if n.endswith(".nii.gz") else f"{n}.nii.gz" for n in values)
    if len(names) != len(set(names)):
        raise ValueError("病例清单有重复或 train/public 重叠")
    if only:
        wanted = {n.strip() if n.strip().endswith(".nii.gz") else f"{n.strip()}.nii.gz"
                  for n in only.split(",") if n.strip()}
        missing = wanted - set(names)
        if missing:
            raise ValueError(f"所选集合中找不到病例：{sorted(missing)}")
        names = [n for n in names if n in wanted]
    if shard:
        try:
            k, total = map(int, shard.split("/"))
        except (TypeError, ValueError) as exc:
            raise ValueError("--shard 应为 K/N，例如 1/4") from exc
        if not 1 <= k <= total:
            raise ValueError("分片必须满足 1 <= K <= N")
        names = names[k - 1::total]
    if limit < 0:
        raise ValueError("--limit 不能为负")
    if limit:
        names = names[:limit]
    if not names:
        raise ValueError("本次选择没有病例")
    files = [Path(cfg["dataset_dir"]) / "images" / n for n in names]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    return cfg, files


def write_cache(path: Path, value: dict) -> None:
    """排他创建，防止误覆盖已报告实验的缓存。"""
    payload = json.dumps(value, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(gzip.compress(payload, mtime=0) if path.suffix == ".gz" else payload)


def run_detector(cfg: dict, files: list[Path], batch: int) -> dict:
    """复用课程模型和推理参数；批次限制、NMS 设备调整仅在当前进程有效。"""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(DETECTOR_DIR / "outputs/settings"))
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, str(DETECTOR_DIR))
    import torchvision
    from model_zoo.YOLOV8.data import loaders
    from model_zoo.YOLOV8 import BaseModel

    original_nms = torchvision.ops.nms
    original_init = loaders.LoadMedicalImages.__init__

    def cpu_nms(boxes, scores, threshold):
        if boxes.is_cuda or scores.is_cuda:
            return original_nms(boxes.detach().cpu(), scores.detach().cpu(), threshold).to(boxes.device)
        return original_nms(boxes, scores, threshold)

    def capped_init(self, im0, imgsz=640):
        original_init(self, im0, imgsz)
        self.bs = max(1, min(self.bs, batch))

    torchvision.ops.nms = cpu_nms
    loaders.LoadMedicalImages.__init__ = capped_init
    try:
        model = BaseModel(cfg["weights"], task="pose")
        output = {}
        for path in files:
            result = model.predict(source=[str(path)], stream=True, device=cfg["device"],
                                   imgsz=cfg["imgsz"], conf=cfg["conf"], iou=cfg["iou"],
                                   agnostic_nms=cfg["agnostic_nms"], augment=False,
                                   save=False, verbose=False)
            if not isinstance(result, dict):
                raise TypeError("课程检测器未返回病例字典")
            for name, case in result.items():
                name = name.removesuffix(".nii.gz")
                if name in output:
                    raise ValueError(f"检测器重复返回病例：{name}")
                for records in case["detect_data"].values():
                    for record in records:
                        if len(record["semantic_feature"]) != 256 or len(record["class_logits"]) != 28:
                            raise ValueError(f"{name} 候选特征维数不符合课程接口")
                output[name] = case
            print("EXPORTED", path.name, flush=True)
        if set(output) != {p.name.removesuffix(".nii.gz") for p in files}:
            raise ValueError("导出病例集合与计划不一致")
        return output
    finally:
        torchvision.ops.nms = original_nms
        loaders.LoadMedicalImages.__init__ = original_init


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=["train", "public", "all"], default="all")
    parser.add_argument("--only")
    parser.add_argument("--shard")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--merge", nargs="+", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch 必须为正整数")
    if args.merge:
        if args.config or args.only or args.shard or args.limit or args.dry_run:
            parser.error("--merge 不能与病例选择或 --dry-run 同用")
        output = args.output.resolve() if args.output else DEFAULT_OUTPUT
        if output.exists():
            raise FileExistsError(f"请换新输出路径：{output}")
        merged = {}
        for path in args.merge:
            payload = path.read_bytes()
            part = json.loads(gzip.decompress(payload) if path.suffix == ".gz" else payload)
            overlap = set(merged) & set(part)
            if overlap:
                raise ValueError(f"分片有重复病例：{sorted(overlap)}")
            merged.update(part)
        write_cache(output, merged)
        print(f"MERGED {len(merged)} 例 -> {output}")
        return
    if args.config is None:
        parser.error("导出需要 --config；合并需要 --merge")
    config = args.config.resolve()
    cfg, files = build_plan(config, args.split, args.only, args.shard, args.limit)
    output = args.output.resolve() if args.output else Path(cfg["output_cache"])
    plan = {"config": str(config), "output": str(output), "batch": args.batch,
            "cases": [p.name for p in files], "output_already_exists": output.exists()}
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if output.exists():
        raise FileExistsError(f"已有缓存不能覆盖，请使用 --output 指定新路径：{output}")
    result = run_detector(cfg, files, args.batch)
    write_cache(output, result)
    provenance = {"plan": plan, "effective_detector_config": cfg,
                  "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                  "weights_sha256": hashlib.sha256(Path(cfg["weights"]).read_bytes()).hexdigest(),
                  "cache_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                  "nms_note": "CUDA 输入使用 CPU NMS；同分框的 CPU/GPU 选择可能不同"}
    output.with_name(output.name + ".provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED", len(result), output)


if __name__ == "__main__":
    main()
