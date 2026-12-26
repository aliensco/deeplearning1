"""按患者做互斥划分（train / public），并给出类别覆盖报告。

为什么不能用随机切：同一患者的多期/多体位扫描会同时出现在训练和验证里，
指标会被「记住了这个病人」抬高。所以先聚成患者，再以患者为单位分配。

分层依据：每例出现的椎段（颈/胸/腰）。只在同一层内分配，避免某个划分里
完全没有颈段或完全没有腰段。

用法：
    python make_splits.py --meta ../data/ct_gnn/meta.csv --out ../data/ct_gnn --ratio 2:1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
FROZEN_SPLIT = REPO_DIR / "ctspine1k/dataset/_meta/reported_split.json"


def replay_split(manifest: Path, out: Path, meta: Path) -> None:
    """重放已报告的病例归属；类别元信息变化不会重新抽签。"""
    value = json.loads(manifest.read_text(encoding="utf-8"))
    groups = value["groups"]
    if set(groups) != {"train", "public"}:
        raise ValueError("固定划分必须同时包含 train 和 public")
    flat = groups["train"] + groups["public"]
    if not all(isinstance(n, str) and n and Path(n).name == n for n in flat):
        raise ValueError("病例名必须是非空的单个文件名")
    if len(flat) != len(set(flat)) or any(not ns for ns in groups.values()):
        raise ValueError("固定划分有重复、重叠或空集合")
    with meta.open(encoding="utf-8") as handle:
        available = {r["case"] for r in csv.DictReader(handle)}
    if set(flat) != available:
        raise ValueError("固定划分与当前 meta 病例集合不同；请检查数据版本")
    payloads = {}
    for split, names in groups.items():
        content = value["split_file_contents"][f"{split}.txt"]
        if content.splitlines() != names:
            raise ValueError(f"{split}: 固定清单原文与病例数组不一致")
        payloads[f"splits/{split}.txt"] = content.encode("utf-8")
    # 对已有相同文件允许只读复核；任何差异都拒绝覆盖。
    for name, content in payloads.items():
        path = out / name
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"已有划分不同，拒绝覆盖：{path}")
        expected = value["split_sha256"][name.split("/")[-1]]
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"固定划分摘要不一致：{name}")
    for name, content in payloads.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(content)
    print(json.dumps({"mode": "replay_reported_split", "manifest": str(manifest),
                      "counts": {s: len(ns) for s, ns in groups.items()},
                      "note": "病例名互斥；患者身份未独立核验"}, ensure_ascii=False, indent=2))

SEGMENTS = {
    "cervical": {f"C{i}" for i in range(1, 8)},
    "thoracic": {f"T{i}" for i in range(1, 14)},
    "lumbar": {f"L{i}" for i in range(1, 7)} | {"S1"},
}


def patient_key(case: str, pattern: str | None) -> str:
    """从病例名还原患者 id。

    CTSpine1K 的命名分三类：`liver_106`、`verse506_CT-iso`、
    DICOM 序列号 `1.3.6.1.4.1.9328.50.4.0004`。默认整名当患者（一号一患）。
    若同一患者有多期（如 HNSCC 的 pre/mid/post），用 --patient-regex 去掉尾缀，
    例如 `--patient-regex '^(.*?)(_\\d+)?$'`。
    """
    if pattern:
        m = re.match(pattern, case)
        if m and m.group(1):
            return m.group(1)
    return case


def load_source(path: Path | None) -> dict[str, str]:
    """读「病例 → 来源」表（cases_120_src.tsv）。没有就返回空表。"""
    if path is None:
        return {}
    rows = list(map(lambda ls: ls.rstrip("\n").split("\t"), path.read_text("utf-8").splitlines()))
    head = rows[0]
    ci, si = head.index("case"), head.index("source")
    return {r[ci]: r[si] for r in rows[1:] if len(r) > max(ci, si)}


def segments_of(categories: str) -> str:
    cats = set(filter(None, categories.split("|")))
    hit = [s for s, names in SEGMENTS.items() if cats & names]
    return "+".join(hit) if hit else "none"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, type=Path, help="prepare 阶段产出的 meta.csv")
    ap.add_argument("--out", required=True, type=Path, help="输出 splits 的目录")
    ap.add_argument("--replay", type=Path, default=None, help="重放指定固定划分；默认使用已报告清单")
    ap.add_argument("--new-split", action="store_true", help="明确创建新实验划分，必须使用新的输出目录")
    ap.add_argument("--ratio", default="2:1", help="train:public 比例")
    ap.add_argument("--seed", type=int, default=8971)
    ap.add_argument("--patient-regex", default=None)
    ap.add_argument("--public-cases", type=int, default=0, help="直接指定 public 例数，优先于比例")
    ap.add_argument("--src", type=Path, default=None,
                    help="病例→来源表（cases_120_src.tsv）；给了就按「来源+椎段」分层，保证各来源配平")
    args = ap.parse_args()

    if args.replay and args.new_split:
        ap.error("--replay 与 --new-split 不能同时使用")
    if not args.new_split:
        replay_split(args.replay or FROZEN_SPLIT, args.out, args.meta)
        return
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("创建新划分必须使用空目录，防止旧结果与新清单混用")

    src_map = load_source(args.src)

    rows = [r for r in csv.DictReader(args.meta.open(encoding="utf-8"))
            if r.get("n_vertebrae") and int(r["n_vertebrae"]) > 0]
    if not rows:
        raise SystemExit("meta.csv 里没有可用病例")

    # 1) 聚成患者；一个患者的多例必须同进同出
    by_patient: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_patient[patient_key(r["case"], args.patient_regex)].append(r)

    # 2) 按「来源 + 椎段签名」分层
    #    只按椎段分层的话，可能出现某个来源整块落进 public，指标差异就分不清是
    #    「泛化到新病人」还是「换了个数据源」。加上来源这一层，两边来源配比接近。
    strata: dict[str, list[str]] = defaultdict(list)
    for p, items in by_patient.items():
        seg = segments_of("|".join(i["categories"] for i in items))
        srcs = sorted({src_map.get(i["case"], "unknown") for i in items})
        strata["+".join(srcs) + "|" + seg].append(p)

    a, b = (int(x) for x in args.ratio.split(":"))
    if a <= 0 or b <= 0:
        raise ValueError("划分比例必须为正数")
    total = len(by_patient)
    n_public = args.public_cases or max(1, round(total * b / (a + b)))
    if not 1 <= n_public < total:
        raise ValueError("比例须为正数，训练和验证都必须至少有一个患者标识")

    rng = random.Random(args.seed)
    train: list[str] = []
    public: list[str] = []
    for sig in sorted(strata):
        names = sorted(strata[sig])
        rng.shuffle(names)
        # 该层应分到 public 的患者数，按层大小占比折算，至少 0（不强制每层都有）
        quota = round(len(names) * n_public / total)
        public.extend(names[:quota])
        train.extend(names[quota:])

    # 3) 数量不对就用最靠后的患者补齐/回退，保证 public 恰为 n_public
    while len(public) > n_public:
        train.append(public.pop())
    while len(public) < n_public and len(train) > 1:
        public.append(train.pop())

    assert not set(train) & set(public), "患者级划分出现重叠"

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "splits").mkdir(exist_ok=True)
    for name, pats in (("train", train), ("public", public)):
        cases = sorted(i["case"] for p in pats for i in by_patient[p])
        (args.out / "splits" / f"{name}.txt").write_text("\n".join(cases) + "\n", encoding="utf-8")

    # 4) 报告：类别覆盖 + 每例归属
    def coverage(pats: list[str]) -> Counter:
        c: Counter = Counter()
        for p in pats:
            for i in by_patient[p]:
                c.update(filter(None, i["categories"].split("|")))
        return c

    cov_tr, cov_pu = coverage(train), coverage(public)
    all_cats = sorted(set(cov_tr) | set(cov_pu))
    only_train = [c for c in all_cats if cov_tr[c] and not cov_pu[c]]
    only_public = [c for c in all_cats if cov_pu[c] and not cov_tr[c]]

    with (args.out / "split_report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category", "train_count", "public_count", "note"])
        for c in all_cats:
            note = "只在训练集" if c in only_train else ("只在验证集" if c in only_public else "")
            w.writerow([c, cov_tr[c], cov_pu[c], note])

    with (args.out / "split_cases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "patient", "split", "source", "segments", "categories"])
        for name, pats in (("train", train), ("public", public)):
            for p in sorted(pats):
                for i in by_patient[p]:
                    w.writerow([i["case"], p, name, src_map.get(i["case"], "unknown"),
                                segments_of(i["categories"]), i["categories"]])

    print(f"患者 {total} 例 → train {len(train)} 患者 / public {len(public)} 患者")
    print(f"病例数 train {sum(len(by_patient[p]) for p in train)} / "
          f"public {sum(len(by_patient[p]) for p in public)}")
    if src_map:
        def src_cov(pats: list[str]) -> Counter:
            c: Counter = Counter()
            for p in pats:
                for i in by_patient[p]:
                    c[src_map.get(i["case"], "unknown")] += 1
            return c
        st, sp = src_cov(train), src_cov(public)
        print("来源配比：")
        for s in sorted(set(st) | set(sp)):
            print(f"  {s:<16} train {st[s]:>3}  public {sp[s]:>3}")
    print(f"类别覆盖：train {len(cov_tr)} 类，public {len(cov_pu)} 类")
    if only_train:
        print("只在训练集出现（验证集测不到）:", ", ".join(only_train))
    if only_public:
        print("只在验证集出现（训练集没见过）:", ", ".join(only_public))
    print(f"写出 {args.out/'splits'}、split_report.csv、split_cases.csv")
    provenance = dict(mode="new_split", seed=args.seed, ratio=args.ratio,
                      requested_public_patients=n_public,
                      patient_identity_note="默认使用病例名；不能独立证明真实患者唯一性",
                      meta_sha256=hashlib.sha256(args.meta.read_bytes()).hexdigest(),
                      source_sha256=hashlib.sha256(args.src.read_bytes()).hexdigest() if args.src else None)
    (args.out / "split_generation.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
