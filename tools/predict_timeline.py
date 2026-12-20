"""키포인트 npz 하나(영상 전체)를 30프레임 창으로 잘라 최종 모델로 예측하고, 시간축 그림과 CSV 로 저장.
학습에 안 쓴 영상으로 모델을 대충 확인하거나, 데모 영상의 예측 흐름을 보는 용도.
사용: python tools/predict_timeline.py data/test_keypoints/_unused/<id>.npz [--expect catcow] [--model checkpoints/best_mlp.pth]
출력: results/timeline/<id>.png, <id>.csv, 그리고 요약 한 줄
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP, ARCHS
SEQ, STRIDE = 30, 15

def load(npz):
    d = np.load(npz, allow_pickle=True); data = d["data"].astype(np.float64); fps = float(d["fps"])
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames, ids, vis = [], [], []
    for f, g in df.groupby("frame"):
        g = g.sort_values("landmark")
        if len(g) == 33:
            frames.append(g[["x", "y", "z"]].to_numpy(np.float32)); ids.append(int(f)); vis.append(g["visibility"].mean())
    return np.asarray(frames), np.asarray(ids), np.asarray(vis), fps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("--expect", default=None)
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "best_mlp.pth"))
    ap.add_argument("--arch", choices=list(ARCHS), default="wide_dropout", help="체크포인트의 모델 구조 (p3_train_mlp.ARCHS). 최종 모델 best_mlp.pth 는 wide_dropout")
    ap.add_argument("--labels", default=str(ROOT / "data" / "dataset_final" / "labels.json"))
    a = ap.parse_args()
    labels = json.load(open(a.labels, encoding="utf-8")); names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    motion, ids, vis, fps = load(a.npz)
    starts = list(range(0, len(motion) - SEQ + 1, STRIDE))
    X = torch.tensor(np.stack([motion[s:s + SEQ].reshape(SEQ, 99) for s in starts]))
    model = ARCHS[a.arch](SEQ * 99, len(names))
    model.load_state_dict(torch.load(a.model, map_location="cpu", weights_only=True)); model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(X), 1).numpy()
    pred = prob.argmax(1); conf = prob.max(1)
    t = np.array([ids[s + SEQ // 2] / fps for s in starts]); wvis = np.array([vis[s:s + SEQ].mean() for s in starts])
    out = ROOT / "results" / "timeline"; out.mkdir(parents=True, exist_ok=True); stem = Path(a.npz).stem
    pd.DataFrame(dict(time_s=t, pred=[names[p] for p in pred], conf=conf, mean_visibility=wvis,
                      **{f"p_{n}": prob[:, i] for i, n in enumerate(names)})).to_csv(out / f"{stem}.csv", index=False)
    # 그림: 위 = 예측 클래스(색 띠), 아래 = 확신도와 가시성
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 5), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    cmap = plt.get_cmap("tab10")
    for i, n in enumerate(names):
        m = pred == i
        ax1.scatter(t[m], np.full(m.sum(), i), s=18, color=cmap(i))
    ax1.set_yticks(range(len(names))); ax1.set_yticklabels(names); ax1.grid(axis="y", alpha=.3)
    if a.expect in labels:
        ax1.axhline(labels[a.expect], color="k", lw=0.8, ls="--")
    ax2.plot(t, conf, label="confidence (max prob)"); ax2.plot(t, wvis, label="mean visibility", alpha=.6)
    ax2.set_ylim(0, 1.02); ax2.set_xlabel("time (s)"); ax2.legend(loc="lower right", fontsize=8)
    frac = (pred == labels[a.expect]).mean() if a.expect in labels else float("nan")
    maj = names[np.bincount(pred, minlength=len(names)).argmax()]
    ax1.set_title(f"{stem}  expected={a.expect}  majority={maj}  windows={len(pred)}  frac_expected={frac:.2f}  detected_frames={len(motion)}")
    fig.tight_layout(); fig.savefig(out / f"{stem}.png", dpi=120); plt.close(fig)
    print(f"{stem}\texpect={a.expect}\tmajority={maj}\tfrac_expected={frac:.2f}\tmean_conf={conf.mean():.2f}\twindows={len(pred)}\tpred_counts={dict(zip(*np.unique([names[p] for p in pred], return_counts=True)))}")

if __name__ == "__main__":
    main()
