
from pathlib import Path
import argparse
import json
import csv

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# 수정한 부분 (원본: p3_train_mlp_original.py)
# - num_classes 2 -> labels.json 의 클래스 수. 입력 크기는 X_train 의 shape 에서 읽음
# - --data, --run, --arch 인자 추가. 결과(history.csv, confusion_matrix, metrics.json)는 results/<run>/ 에 저장
# - 배치, 에포크, 학습률, 시드는 원본 그대로


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# 모델 구조 비교 실험용 (EXPERIMENTS.md 실험 6). 기본값 baseline 은 원본 ActionMLP 그대로.
#  small: 2970-32-10 (파라미터를 줄이면 사람을 덜 외우는지)
#  baseline_dropout: 원본 + Dropout 0.3
#  wide_dropout: 2970-256-128-10 + Dropout 0.3 (최종 모델)
#  framewise: 프레임마다 같은 MLP(99-128-64) 를 거친 뒤 30프레임 평균 (프레임 순서 없이도 되는지)
class SmallMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(input_size, 32), nn.ReLU(), nn.Linear(32, num_classes))
    def forward(self, x):
        return self.network(x)

class DropoutMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2, h1=128, h2=64, p=0.3):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(input_size, h1), nn.ReLU(), nn.Dropout(p),
                                     nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(p), nn.Linear(h2, num_classes))
    def forward(self, x):
        return self.network(x)

class FramewiseMLP(nn.Module):
    """(N, 30, 99) → 프레임별 MLP → (N, 30, 64) → 시간 평균 → (N, 64) → 분류"""
    def __init__(self, input_size=30 * 99, num_classes=2, feat=99):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(feat, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.head = nn.Linear(64, num_classes)
    def forward(self, x):
        return self.head(self.frame(x).mean(dim=1))

ARCHS = {
    "baseline": lambda i, n: ActionMLP(input_size=i, num_classes=n),
    "small": lambda i, n: SmallMLP(input_size=i, num_classes=n),
    "baseline_dropout": lambda i, n: DropoutMLP(input_size=i, num_classes=n),
    "wide_dropout": lambda i, n: DropoutMLP(input_size=i, num_classes=n, h1=256, h2=128),
    "framewise": lambda i, n: FramewiseMLP(input_size=i, num_classes=n),
}

def count_params(model):
    return sum(p.numel() for p in model.parameters())


def confusion_matrix(y_true, y_pred, n):
    """혼동행렬. 행=정답, 열=예측. 보고서 템플릿(5번 슬라이드)의 sklearn 코드와 같은 함수를 쓴다."""
    from sklearn.metrics import confusion_matrix as sk_cm
    return sk_cm(y_true, y_pred, labels=list(range(n)))


def save_confusion_matrix(cm, class_names, path, title):
    """보고서용 혼동행렬 그림. 템플릿 코드(ConfusionMatrixDisplay(cm, display_labels=class_names).plot())
    그대로이고, 제목과 글자 기울이기만 더했다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", xticks_rotation=45)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(model, loader, device, criterion):
    """검증 loop 를 함수로 빼고 예측값도 같이 돌려준다 (혼동행렬용)."""
    model.eval()
    total_loss, preds, trues = 0.0, [], []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            total_loss += criterion(logits, y).item() * len(y)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            trues.append(y.cpu().numpy())
    preds, trues = np.concatenate(preds), np.concatenate(trues)
    return total_loss / len(trues), (preds == trues).mean(), preds, trues


def train_model(X_train, y_train, X_val, y_val, num_classes, epochs=EPOCHS,
                device=None, verbose=True, save_path=None, arch="baseline"):
    """원본 main() 의 학습 loop 를 함수로 뺐다 (scripts/p3_cv.py 교차검증에서 같은 코드를 쓰기 위해).
    돌려주는 것: history(에포크별 loss/acc), best(가장 좋은 에포크의 번호/정확도/예측/정답), last(마지막 에포크)
    배치, 학습률, 시드, 모델 선택 규칙(검증 정확도 최고)은 원본 그대로.
    """
    torch.manual_seed(42)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = X_train.shape[1] * X_train.shape[2]

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model (--arch 로 구조 선택, 기본은 원본 ActionMLP)
    model = ARCHS[arch](input_size, num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best = {"val_acc": -1.0, "epoch": -1}
    history = []

    for epoch in range(epochs):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        val_loss, val_acc, preds, trues = evaluate(model, val_loader, device, criterion)

        train_loss /= len(train_dataset)
        train_acc = train_correct / len(train_dataset)

        if verbose:
            print(
                f"Epoch {epoch + 1:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.3f}"
            )
        history.append([epoch + 1, train_loss, train_acc, val_loss, val_acc])
        last = {"val_acc": float(val_acc), "epoch": epoch + 1, "preds": preds, "trues": trues}

        if val_acc > best["val_acc"]:
            best = {"val_acc": float(val_acc), "epoch": epoch + 1, "preds": preds, "trues": trues}
            if save_path is not None:
                torch.save(model.state_dict(), save_path)

    return history, best, last


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_DIR), help="X_train.npy 등이 있는 폴더")
    parser.add_argument("--run", default="baseline", help="결과를 저장할 results/<run> 이름")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--arch", choices=list(ARCHS), default="baseline", help="모델 구조 (ARCHS). 기본은 원본 ActionMLP")
    args = parser.parse_args()

    data_dir = Path(args.data)
    result_dir = ROOT / "results" / args.run
    result_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    X_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")

    with open(data_dir / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    num_classes = len(class_names)          # 2 -> labels.json 의 클래스 수

    print("X_train:", X_train.shape, "X_val:", X_val.shape)
    print("Classes:", class_names)

    save_path = MODEL_DIR / f"best_mlp_{args.run}.pth"
    history, best, last = train_model(X_train, y_train, X_val, y_val, num_classes,
                                      epochs=args.epochs, device=device, save_path=save_path, arch=args.arch)
    if args.run == "baseline":
        # p4 가 읽는 기본 이름도 같이 저장
        import shutil
        shutil.copy(save_path, MODEL_DIR / "best_mlp.pth")

    best_val_acc, best_epoch = best["val_acc"], best["epoch"]
    best_cm = confusion_matrix(best["trues"], best["preds"], num_classes)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f} (epoch {best_epoch})")

    # 결과 저장
    with open(result_dir / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerows(history)

    np.savetxt(result_dir / "confusion_matrix.csv", best_cm, fmt="%d", delimiter=",",
               header=",".join(class_names), comments="")
    save_confusion_matrix(best_cm, class_names, result_dir / "confusion_matrix.png",
                          f"{args.run}: val acc {best_val_acc:.3f} (epoch {best_epoch})")

    per_class = {c: (best_cm[i, i] / best_cm[i].sum() if best_cm[i].sum() else 0.0)
                 for i, c in enumerate(class_names)}
    # 가장 많이 헷갈린 쌍 (정답 i -> 예측 j, i != j) 상위 5개
    off = [(int(best_cm[i, j]), class_names[i], class_names[j])
           for i in range(num_classes) for j in range(num_classes) if i != j and best_cm[i, j] > 0]
    off.sort(reverse=True)
    summary = {
        "run": args.run,
        "data": str(data_dir.relative_to(ROOT)) if data_dir.is_relative_to(ROOT) else str(data_dir),
        "input_shape": list(X_train.shape[1:]),
        "n_train": int(len(y_train)), "n_val": int(len(y_val)),
        "epochs": args.epochs, "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
        "best_epoch": best_epoch, "best_val_acc": float(best_val_acc),
        "final_train_acc": float(history[-1][2]), "final_val_acc": float(history[-1][4]),
        "per_class_recall": per_class,
        "top_confusions": [{"count": c, "true": t, "pred": p} for c, t, p in off[:5]],
    }
    with open(result_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Per-class recall:", {k: round(v, 3) for k, v in per_class.items()})
    print("Top confusions:", off[:5])
    print("Saved to", result_dir)


if __name__ == "__main__":
    main()
