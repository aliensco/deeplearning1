"""两种口径下的前景 Macro-F1：原始口径 vs 限定在共有类别子集上的口径。

为什么需要：课程基线在 VerSe 上有 27 个前景类，CTSpine1K 只有 24 个（缺 L6/S1/T13）。
`evaluate.py` 的 Macro-F1 是"只在 GT 中出现的类上取平均"，分母不同会让两边数字不可直接比。
本脚本从 metrics.json 里的 28x28 混淆矩阵重算两种口径，并把逐类 F1/支持数打出来，
让"子集口径"始终以附表形式出现，且偏差方向可见（缺的三类各自多少分）。

用法：
    python class_subset_f1.py <metrics.json> [<metrics.json> ...] [--classes L6 S1 T13]

约定：混淆矩阵来自 evaluate.classification_metrics，行=GT、列=预测，索引与 categories.json 一致。
BG 不参与前景平均（与课程实现一致）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# 与课程 categories.json 完全一致：BG=0, C1..C7=1..7, T1..T12=8..19, L1..L5=20..24, L6=25, S1=26, T13=27
CATEGORIES = (["BG"] + [f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)]
              + [f"L{i}" for i in range(1, 6)] + ["L6", "S1", "T13"])


def per_class_f1(cm):
    """由混淆矩阵算逐类 F1；分母用 (预测数 + 支持数)，与 evaluate.py 相同。"""
    out = {}
    for i, name in enumerate(CATEGORIES):
        tp = cm[i][i]
        support = sum(cm[i])
        predicted = sum(row[i] for row in cm)
        f1 = 2 * tp / max(predicted + support, 1)
        out[name] = dict(f1=f1, support=support, predicted=predicted, tp=tp)
    return out


def macro_f1(stats, classes):
    """只在给定类别里"GT 出现过"的那些上取平均。"""
    present = [c for c in classes if stats[c]["support"] > 0]
    return (sum(stats[c]["f1"] for c in present) / len(present) if present else 0.0), present


def report(path, missing, common=None):
    m = json.loads(Path(path).read_text("utf-8"))
    cm = m["confusion_matrix"]
    stats = per_class_f1(cm)
    foreground = CATEGORIES[1:]
    full, full_present = macro_f1(stats, foreground)
    shared = [c for c in foreground if c not in missing and (common is None or c in common)]
    sub, sub_present = macro_f1(stats, shared)

    print(f"\n=== {path} ===")
    print(f"病例 {m.get('cases')} / 节点 {m.get('nodes')} / 前景节点 {m.get('foreground_nodes')}")
    print(f"原口径 Macro-F1（课程原样）      : {full:.6f}   （{len(full_present)} 类参与）")
    print(f"共有类别子集 Macro-F1            : {sub:.6f}   （{len(sub_present)} 类参与）")
    print("本次子集实际参与类别：" + ", ".join(sub_present))
    print(f"从原口径里剔除的三类，各自 F1   : " + ", ".join(
        f"{c}={stats[c]['f1']:.4f}(支持{stats[c]['support']})" for c in missing))
    print("\n逐类明细（GT 出现过的前景类）：")
    print(f"{'类':<5}{'F1':>8}{'支持':>8}{'预测':>8}")
    for c in foreground:
        s = stats[c]
        if s["support"] == 0 and s["predicted"] == 0:
            continue
        mark = "  ← 新数据集没有" if c in missing else ""
        print(f"{c:<5}{s['f1']:>8.4f}{s['support']:>8}{s['predicted']:>8}{mark}")
    return dict(full=full, subset=sub, classes_full=len(full_present), classes_subset=len(sub_present))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metrics", nargs="+", help="predict.py 生成的 metrics.json")
    ap.add_argument("--classes", nargs="+", default=["L6", "S1", "T13"],
                    help="新数据集缺失、需要从子集口径里剔除的类")
    args = ap.parse_args()
    # 多份结果必须使用支持集合的交集；只排除固定三类并不能保证分母相同。
    supports = []
    for path in args.metrics:
        metrics = json.loads(Path(path).read_text("utf-8"))
        stats = per_class_f1(metrics["confusion_matrix"])
        supports.append({c for c in CATEGORIES[1:] if stats[c]["support"] > 0})
    common = set.intersection(*supports) - set(args.classes)
    for path in args.metrics:
        report(path, set(args.classes), common)


if __name__ == "__main__":
    main()
