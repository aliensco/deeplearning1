"""按数据来源拆开看 public 表现：CTSpine1K 的四个来源域差异很大，整体分数会掩盖这一点。

读 `predict.py` 产出的 `per_case.json`（每例的逐切片检测计数与三维代理计数），
配对 `split_cases.csv` 里的来源标签，按来源累计 tp/fp/fn 再算 P/R/F1。

用法：
    python summarize_by_source.py --per-case ../runs/gnn_ctspine1k/public/per_case.json \
        --splits ../dataset/ct_gnn/split_cases.csv

注意：计数是先按来源汇总再算比例，不是"每例比例的均值"，避免小病例被过度加权。
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def ratio(tp, fp, fn):
    return dict(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-case", required=True, help="predict.py 的 per_case.json")
    ap.add_argument("--splits", default="../dataset/ct_gnn/split_cases.csv",
                    help="含 case,source 两列的划分表")
    args = ap.parse_args()

    per_case = json.loads(Path(args.per_case).read_text("utf-8"))
    source = {}
    with Path(args.splits).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            source[row["case"]] = row.get("source", "?")

    agg = defaultdict(lambda: dict(cases=0, tp=0, fp=0, fn=0, tp3=0, fp3=0, fn3=0, gold3=0))
    for case, r in per_case.items():
        s = source.get(case, "?")
        a = agg[s]
        a["cases"] += 1
        a["tp"] += r["slice_detection"]["tp"]; a["fp"] += r["slice_detection"]["fp"]
        a["fn"] += r["slice_detection"]["fn"]
        a["tp3"] += r["proxy3d"]["tp"]; a["fp3"] += r["proxy3d"]["fp"]
        a["fn3"] += r["proxy3d"]["fn"]; a["gold3"] += r["proxy3d"]["gold"]

    print(f"{'来源':<16}{'例数':>4}{'切片P':>8}{'切片R':>8}{'切片F1':>8}{'三维P':>8}{'三维R':>8}{'三维F1':>8}")
    for s, a in sorted(agg.items()):
        d = ratio(a["tp"], a["fp"], a["fn"])
        t = ratio(a["tp3"], a["fp3"], a["fn3"])
        print(f"{s:<16}{a['cases']:>4}{d['precision']:>8.3f}{d['recall']:>8.3f}{d['f1']:>8.3f}"
              f"{t['precision']:>8.3f}{t['recall']:>8.3f}{t['f1']:>8.3f}")

    tot = dict(tp=sum(a["tp"] for a in agg.values()), fp=sum(a["fp"] for a in agg.values()),
               fn=sum(a["fn"] for a in agg.values()), tp3=sum(a["tp3"] for a in agg.values()),
               fp3=sum(a["fp3"] for a in agg.values()), fn3=sum(a["fn3"] for a in agg.values()))
    d, t = ratio(tot["tp"], tot["fp"], tot["fn"]), ratio(tot["tp3"], tot["fp3"], tot["fn3"])
    print(f"{'合计':<16}{sum(a['cases'] for a in agg.values()):>4}"
          f"{d['precision']:>8.3f}{d['recall']:>8.3f}{d['f1']:>8.3f}"
          f"{t['precision']:>8.3f}{t['recall']:>8.3f}{t['f1']:>8.3f}")


if __name__ == "__main__":
    main()
