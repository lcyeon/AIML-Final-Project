"""검증 구간(npz 파일)별로 예측 결과를 본다. 틀린 클립이 어느 영상인지 찾기 위한 것 (실패 분석용).
사용: python tools/eval_per_file.py --data data/dataset_video --run split_video
출력: results/<run>/per_file.csv  (파일, 정답, 예측(다수결), 정확도, 평균 확신도, view/note)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import load_raw_keypoints, create_sequences
from p3_train_mlp import ActionMLP

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--run", required=True)
p.add_argument("--split", default="val")
a = p.parse_args()

data_dir = ROOT / a.data
labels = json.load(open(data_dir / "labels.json", encoding="utf-8"))
names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
split = pd.read_csv(data_dir / "split.csv")
split = split[split.split == a.split]
seg = pd.read_csv(ROOT / "data" / "segments.csv")

X0 = np.load(data_dir / "X_train.npy", mmap_mode="r")
model = ActionMLP(input_size=X0.shape[1] * X0.shape[2], num_classes=len(names))
model.load_state_dict(torch.load(ROOT / "checkpoints" / f"best_mlp_{a.run}.pth", map_location="cpu", weights_only=True))
model.eval()

rows = []
for r in split.itertuples():
    motion = load_raw_keypoints(ROOT / "data" / "raw_keypoints" / r.cls / r.file)
    X = torch.tensor(np.asarray(create_sequences(motion), dtype=np.float32))
    with torch.no_grad():
        prob = torch.softmax(model(X), dim=1).numpy()
    pred = prob.argmax(1); t = labels[r.cls]
    start = int(r.file.rsplit("_", 1)[1][:-4])
    s = seg[(seg.video_id == r.video_id) & (seg.start == start)]
    view = s.view.iloc[0] if len(s) else ""; note = s.note.iloc[0] if len(s) else ""
    maj = np.bincount(pred, minlength=len(names)).argmax()
    rows.append(dict(cls=r.cls, file=r.file, n_seq=len(pred), acc=float((pred == t).mean()),
                     pred_major=names[maj], conf_true=float(prob[:, t].mean()),
                     conf_pred=float(prob.max(1).mean()), view=view, note=note if isinstance(note, str) else ""))
df = pd.DataFrame(rows).sort_values(["acc", "cls"])
out = ROOT / "results" / a.run / f"per_file_{a.split}.csv"
df.to_csv(out, index=False)
pd.set_option("display.width", 200)
print(df.to_string(index=False))
print("saved", out)
