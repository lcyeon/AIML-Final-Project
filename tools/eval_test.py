"""직접 찍은 테스트 영상(data/test_videos, 학습·검증에 안 씀)으로 최종 모델을 평가한다.
입력: data/test_keypoints/_whole/<video_id>.npz (tools/extract_whole_video.py 로 영상 전체 키포인트),
      data/test_segments.csv (video_id, cls, start, end, view, variant, note; 초 단위)
각 구간의 프레임을 잘라 p2 와 같은 30프레임 창(간격 15)으로 만들고 checkpoints/best_mlp.pth 로 예측.
출력: results/test/per_segment.csv, confusion_matrix.csv/.png, metrics.json, windows.csv
사용: python tools/eval_test.py [--model checkpoints/best_mlp.pth] [--run test]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tools"))
from p3_train_mlp import ActionMLP, save_confusion_matrix, ARCHS
from sklearn.metrics import confusion_matrix
from predict_timeline import load, SEQ, STRIDE

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "best_mlp.pth"))
    ap.add_argument("--arch", choices=list(ARCHS), default="wide_dropout", help="체크포인트의 모델 구조 (p3_train_mlp.ARCHS). 최종 모델 best_mlp.pth 는 wide_dropout")
    ap.add_argument("--labels", default=str(ROOT / "data" / "dataset_final" / "labels.json"))
    ap.add_argument("--segments", default=str(ROOT / "data" / "test_segments.csv"))
    ap.add_argument("--run", default="test")
    a = ap.parse_args()
    labels = json.load(open(a.labels, encoding="utf-8")); names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    model = ARCHS[a.arch](SEQ * 99, len(names))
    model.load_state_dict(torch.load(a.model, map_location="cpu", weights_only=True)); model.eval()
    seg = pd.read_csv(a.segments)
    cache = {}
    rows, wins = [], []
    for _, s in seg.iterrows():
        if s.video_id not in cache:
            cache[s.video_id] = load(str(ROOT / "data" / "test_keypoints" / "_whole" / f"{s.video_id}.npz"))
        motion, ids, vis, fps = cache[s.video_id]
        m = (ids >= s.start * fps) & (ids < s.end * fps)          # 구간 안에서 포즈가 검출된 프레임만
        mo, vi, fr = motion[m], vis[m], ids[m]
        starts = list(range(0, len(mo) - SEQ + 1, STRIDE))
        if not starts:
            rows.append(dict(video_id=s.video_id, cls=s.cls, start=s.start, end=s.end, view=s.view, n_frames=len(mo), n_win=0)); continue
        X = torch.tensor(np.stack([mo[k:k + SEQ].reshape(SEQ, 99) for k in starts]))
        with torch.no_grad():
            prob = torch.softmax(model(X), 1).numpy()
        pred = prob.argmax(1); y = labels[s.cls]
        for k, p, pr in zip(starts, pred, prob):
            wins.append(dict(video_id=s.video_id, cls=s.cls, start=s.start, time_s=round(fr[k + SEQ // 2] / fps, 2),
                             true=y, pred=int(p), pred_name=names[p], conf=float(pr.max()), vis=float(vi[k:k + SEQ].mean())))
        cnt = np.bincount(pred, minlength=len(names))
        rows.append(dict(video_id=s.video_id, cls=s.cls, start=s.start, end=s.end, view=s.view, note=s.note,
                         n_frames=len(mo), n_win=len(pred), acc=float((pred == y).mean()),
                         pred_major=names[cnt.argmax()], mean_conf=float(prob.max(1).mean()), mean_vis=float(vi.mean()),
                         wrong=", ".join(f"{names[i]}:{c}" for i, c in enumerate(cnt) if c and i != y)))
    out = ROOT / "results" / a.run; out.mkdir(parents=True, exist_ok=True)
    per = pd.DataFrame(rows); W = pd.DataFrame(wins)
    per.to_csv(out / "per_segment.csv", index=False); W.to_csv(out / "windows.csv", index=False)
    cm = confusion_matrix(W.true, W.pred, labels=range(len(names)))
    pd.DataFrame(cm, index=names, columns=names).to_csv(out / "confusion_matrix.csv", index=False)
    acc = float((W.true == W.pred).mean())
    save_confusion_matrix(cm, names, out / "confusion_matrix.png", f"test ({a.run}): {len(W)} windows, acc {acc:.3f}")
    recall = {n: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None for i, n in enumerate(names)}
    conf_pairs = sorted([(int(cm[i, j]), names[i], names[j]) for i in range(len(names)) for j in range(len(names)) if i != j and cm[i, j]], reverse=True)
    mp = Path(a.model).resolve()
    model_rel = str(mp.relative_to(ROOT)) if mp.is_relative_to(ROOT) else a.model   # 상대 경로로 기록
    metrics = dict(model=model_rel, n_segments=len(per), n_windows=int(len(W)), window_acc=acc,
                   segment_major_acc=float((per.pred_major == per.cls).mean()), per_class_recall=recall,
                   top_confusions=[dict(count=c, true=t, pred=p) for c, t, p in conf_pairs[:8]])
    json.dump(metrics, open(out / "metrics.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    pd.set_option("display.width", 200)
    print(per[["video_id", "cls", "start", "end", "view", "n_win", "acc", "pred_major", "mean_conf", "mean_vis", "wrong"]].to_string(index=False))
    print(f"\nwindow acc {acc:.3f} ({(W.true == W.pred).sum()}/{len(W)}), segment-majority acc {metrics['segment_major_acc']:.3f}")
    print("recall", {k: round(v, 2) for k, v in recall.items() if v is not None}); print("top confusions", conf_pairs[:6])

if __name__ == "__main__":
    main()
