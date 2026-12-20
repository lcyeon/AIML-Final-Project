"""results/<run>/metrics.json 을 모아 비교표(markdown)를 만든다. 보고서 표에 바로 붙이기 위한 것.
사용: python tools/summarize_runs.py [run1 run2 ...]   (인자 없으면 전부)
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

runs = sys.argv[1:] or sorted(p.name for p in RES.iterdir() if (p / "metrics.json").exists())
rows = [json.load(open(RES / r / "metrics.json", encoding="utf-8")) for r in runs]
classes = list(rows[0]["per_class_recall"])

print("| run | data | n_train | n_val | best val acc (epoch) | final val acc | top confusion |")
print("|---|---|---|---|---|---|---|")
for m in rows:
    tc = m["top_confusions"][0] if m["top_confusions"] else None
    tc_s = f"{tc['true']}→{tc['pred']} ({tc['count']})" if tc else "-"
    print(f"| {m['run']} | {m['data']} | {m['n_train']} | {m['n_val']} | "
          f"{m['best_val_acc']:.3f} ({m['best_epoch']}) | {m['final_val_acc']:.3f} | {tc_s} |")

print("\n클래스별 recall (best epoch)\n")
print("| class | " + " | ".join(m["run"] for m in rows) + " |")
print("|---|" + "---|" * len(rows))
for c in classes:
    print(f"| {c} | " + " | ".join(f"{m['per_class_recall'][c]:.2f}" for m in rows) + " |")
