"""results/<run>/confusion_matrix.csv 를 읽어 그림을 다시 그린다 (학습 없이). 그리는 코드를 바꿨을 때 쓴다.
최종 모델(final_video_flip)의 그림은 템플릿 경로 results/confusion_matrix.png 로도 저장한다."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import save_confusion_matrix

for d in sorted(ROOT.glob("results/*/")):
    csv = d / "confusion_matrix.csv"
    if not csv.exists():
        continue
    names = csv.read_text().splitlines()[0].split(",")
    cm = np.loadtxt(csv, delimiter=",", skiprows=1, dtype=int)
    if (d / "cv_summary.json").exists():
        m = json.load(open(d / "cv_summary.json")); title = f"{m['run']}: {m['folds']}-fold by {m['group']}, acc {m['pooled_acc_last']:.3f} (last epoch, all folds)"
    else:
        m = json.load(open(d / "metrics.json")); title = f"{m['run']}: val acc {m['best_val_acc']:.3f} (epoch {m['best_epoch']})"
    save_confusion_matrix(cm, names, d / "confusion_matrix.png", title)
    print("redrew", d.name)
    if d.name == "final_video_flip":
        save_confusion_matrix(cm, names, ROOT / "results" / "confusion_matrix.png", title)
        print("  -> results/confusion_matrix.png")
