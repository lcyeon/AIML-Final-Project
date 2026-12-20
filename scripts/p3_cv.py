"""영상 단위 k-fold 교차검증.

클래스마다 영상이 6~12개뿐이라 p2 처럼 20% 를 한 번만 떼면 어느 영상이 검증에 들어가느냐에 따라 정확도가
0.93~0.99 로 흔들린다 (results/split_video vs split_channel). 그래서 모든 영상을 한 번씩 검증에 넣어 평균 정확도와
전체 구간의 혼동행렬을 본다. 창 나누기는 p2, 학습은 p3 의 train_model() 을 그대로 쓰고 모델·하이퍼파라미터도 같다.
fold 는 클래스마다 영상(또는 채널)을 섞어 k 개로 나눈다 (SEED 42).

사용: python scripts/p3_cv.py --run cv_baseline [--group video|channel] [--folds 5] [--norm none|yaw] [--flip] [--arch ...]
결과: results/<run>/  cv_summary.json, fold_*.csv(history), confusion_matrix.png/csv (fold 합산), per_file.csv
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import load_raw_keypoints, create_sequences, load_channel_map, INPUT_DIR, SEED
from p3_train_mlp import train_model, confusion_matrix, save_confusion_matrix, ARCHS, count_params
from features import mirror, TRANSFORMS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--group", choices=["video", "channel"], default="video")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--norm", choices=list(TRANSFORMS), default="none")
    ap.add_argument("--flip", action="store_true", help="학습 데이터에 좌우 반전 증강 추가")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--arch", choices=list(ARCHS), default="baseline", help="모델 구조 (p3_train_mlp.ARCHS)")
    ap.add_argument("--global-groups", action="store_true",
                    help="영상(또는 채널)을 클래스별이 아니라 전체에서 한 번만 fold 에 배정 (같은 영상의 다른 클래스 구간이 학습에 남지 않게)")
    args = ap.parse_args()

    out = ROOT / "results" / args.run
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    channel_map = load_channel_map()
    seg = pd.read_csv(ROOT / "data" / "segments.csv")

    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    names = [p.name for p in class_dirs]
    labels = {n: i for i, n in enumerate(names)}

    # 1) 파일 전부 읽고 창으로 나눔 (전처리는 여기서 적용)
    transform = TRANSFORMS[args.norm]
    files = []   # dict(cls, file, video_id, group, fold, X)
    for cd in class_dirs:
        for p in sorted(cd.glob("*.npz")):
            vid = p.stem.rsplit("_", 1)[0]
            motion = load_raw_keypoints(p)
            seqs = create_sequences(transform(motion))
            if not seqs:
                print("skip (too short):", p.name); continue
            X = np.asarray(seqs, dtype=np.float32)
            Xf = np.asarray(create_sequences(mirror(transform(motion))), dtype=np.float32) if args.flip else None
            files.append(dict(cls=cd.name, file=p.name, video_id=vid,
                              group=vid if args.group == "video" else channel_map[vid], X=X, Xflip=Xf))

    # 2) 클래스마다 group 을 섞어 fold 배정
    if args.global_groups:
        # --global-groups: 영상 하나는 모든 클래스에서 같은 fold 에 둔다 (같은 사람이 한 클래스에서는 학습,
        # 다른 클래스에서는 검증에 들어가는 것을 막기 위해. EXPERIMENTS.md 실험 5)
        groups = sorted({f["group"] for f in files})
        rng.shuffle(groups)
        fold_of = {g: i % args.folds for i, g in enumerate(groups)}
        for f in files:
            f["fold"] = fold_of[f["group"]]
    else:
        for cls in names:
            groups = sorted({f["group"] for f in files if f["cls"] == cls})
            rng.shuffle(groups)
            fold_of = {g: i % args.folds for i, g in enumerate(groups)}
            for f in files:
                if f["cls"] == cls:
                    f["fold"] = fold_of[f["group"]]

    # 3) fold 마다 학습
    n = len(names)
    cm_best, cm_last = np.zeros((n, n), int), np.zeros((n, n), int)
    fold_rows, file_rows = [], []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for k in range(args.folds):
        tr = [f for f in files if f["fold"] != k]
        va = [f for f in files if f["fold"] == k]
        X_tr = np.concatenate([f["X"] for f in tr] + ([f["Xflip"] for f in tr] if args.flip else []))
        y_tr = np.concatenate([np.full(len(f["X"]), labels[f["cls"]]) for f in tr] * (2 if args.flip else 1))
        X_va = np.concatenate([f["X"] for f in va])
        y_va = np.concatenate([np.full(len(f["X"]), labels[f["cls"]]) for f in va])
        print(f"\n=== fold {k}: train {len(X_tr)} seq / {len(tr)} files, val {len(X_va)} seq / {len(va)} files")
        hist, best, last = train_model(X_tr, y_tr, X_va, y_va, n, epochs=args.epochs, device=device, verbose=False, arch=args.arch)
        print(f"  best val acc {best['val_acc']:.3f} (epoch {best['epoch']}), last val acc {last['val_acc']:.3f}")
        pd.DataFrame(hist, columns=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]).to_csv(out / f"fold{k}_history.csv", index=False)
        cm_best += confusion_matrix(best["trues"], best["preds"], n)
        cm_last += confusion_matrix(last["trues"], last["preds"], n)
        fold_rows.append(dict(fold=k, n_train=len(X_tr), n_val=len(X_va), best_val_acc=best["val_acc"],
                              best_epoch=best["epoch"], last_val_acc=last["val_acc"]))
        # 파일별 결과 (마지막 에포크 기준: 검증셋으로 에포크를 고르지 않은 값)
        i = 0
        for f in va:
            m = len(f["X"]); pred = last["preds"][i:i + m]; i += m
            t = labels[f["cls"]]
            start = int(f["file"].rsplit("_", 1)[1][:-4])
            s = seg[(seg.video_id == f["video_id"]) & (seg.start == start)]
            file_rows.append(dict(fold=k, cls=f["cls"], file=f["file"], n_seq=m, acc=float((pred == t).mean()),
                                  pred_major=names[np.bincount(pred, minlength=n).argmax()],
                                  view=s.view.iloc[0] if len(s) else "", note=(s.note.iloc[0] if len(s) and isinstance(s.note.iloc[0], str) else "")))

    folds = pd.DataFrame(fold_rows); folds.to_csv(out / "folds.csv", index=False)
    pf = pd.DataFrame(file_rows).sort_values(["acc", "cls"]); pf.to_csv(out / "per_file.csv", index=False)
    acc_last = np.trace(cm_last) / cm_last.sum(); acc_best = np.trace(cm_best) / cm_best.sum()
    np.savetxt(out / "confusion_matrix.csv", cm_last, fmt="%d", delimiter=",", header=",".join(names), comments="")
    save_confusion_matrix(cm_last, names, out / "confusion_matrix.png",
                          f"{args.run}: {args.folds}-fold by {args.group}, acc {acc_last:.3f} (last epoch, all folds)")
    off = sorted([(int(cm_last[i, j]), names[i], names[j]) for i in range(n) for j in range(n) if i != j and cm_last[i, j] > 0], reverse=True)
    summary = dict(run=args.run, arch=args.arch, n_params=count_params(ARCHS[args.arch](X_tr.shape[1] * X_tr.shape[2], n)), group=args.group, global_groups=args.global_groups, folds=args.folds, norm=args.norm, flip=args.flip, epochs=args.epochs,
                   input_shape=[30, 99], n_files=len(files),
                   last_acc_mean=float(folds.last_val_acc.mean()), last_acc_std=float(folds.last_val_acc.std()),
                   best_acc_mean=float(folds.best_val_acc.mean()), best_acc_std=float(folds.best_val_acc.std()),
                   pooled_acc_last=float(acc_last), pooled_acc_best=float(acc_best),
                   per_class_recall={c: float(cm_last[i, i] / cm_last[i].sum()) for i, c in enumerate(names)},
                   top_confusions=[dict(count=c, true=t, pred=p) for c, t, p in off[:8]],
                   files_below_half=int((pf.acc < 0.5).sum()))
    json.dump(summary, open(out / "cv_summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n" + json.dumps({k: v for k, v in summary.items() if k not in ("per_class_recall",)}, indent=1, ensure_ascii=False))
    print("per-class recall:", {k: round(v, 2) for k, v in summary["per_class_recall"].items()})
    print("worst files:\n", pf.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
