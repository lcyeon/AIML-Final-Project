
from pathlib import Path
import argparse
import json
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # features.py import 용

# 수정한 부분 (원본: p2_create_dataset_original.py)
# - 원본은 npz 파일 단위로 train/val 을 나누는데, 여기서는 npz 하나가 영상의 한 구간이라 같은 영상이 양쪽에 들어간다.
#   --group video (파일 이름의 video_id) / channel (video_candidates.csv 의 채널) 로 묶어서 나누게 했다. 기본값 file 은 원본과 같다.
# - --flip: 학습 쪽에만 좌우 반전 복사본 추가 (features.mirror). 검증 쪽은 그대로.
# - --out: 저장 폴더. 어떤 파일이 어느 쪽에 갔는지 split.csv 로 저장.

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)

def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def load_channel_map():
    """video_id -> channel. 후보 목록 csv 두 개에서 읽는다."""
    frames = []
    for name in ["video_candidates.csv", "extra_candidates.csv"]:
        p = ROOT / "data" / name
        if p.exists():
            frames.append(pd.read_csv(p, encoding="utf-8-sig"))
    df = pd.concat(frames, ignore_index=True)
    return dict(zip(df["video_id"], df["channel"]))


def group_key(path, group, channel_map):
    """파일을 묶는 키."""
    if group == "file":
        return path.name
    video_id = path.stem.rsplit("_", 1)[0]
    if group == "video":
        return video_id
    if group == "channel":
        if video_id not in channel_map:
            raise KeyError(f"channel unknown for {video_id}")
        return channel_map[video_id]
    raise ValueError(group)


def split_video_paths(paths, rng, group="file", channel_map=None):
    """
    Split by video, not by individual sequence.
    group 단위로 묶어서 나눈다. group="file" 이면 원본과 같다.
    """
    paths = sorted(paths)
    groups = {}
    for p in paths:
        groups.setdefault(group_key(p, group, channel_map), []).append(p)

    keys = sorted(groups)
    rng.shuffle(keys)

    if len(keys) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(keys) * VAL_RATIO))
    n_val = min(n_val, len(keys) - 1)

    val_keys = keys[:n_val]
    train_paths = [p for k in keys[n_val:] for p in groups[k]]
    val_paths = [p for k in val_keys for p in groups[k]]
    return train_paths, val_paths


def build_dataset(group="file", out_dir=OUTPUT_DIR, flip=False):
    rng = np.random.default_rng(SEED)
    if flip:
        from features import mirror
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    channel_map = load_channel_map() if group == "channel" else None
    split_rows = []   # split.csv 용

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(class_dir.glob("*.npz"))

        train_paths, val_paths = split_video_paths(paths, rng, group, channel_map)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)
                sequences = create_sequences(motion)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                split_rows.append((class_dir.name, path.name,
                                   group_key(path, "video", None), split, len(sequences)))
                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                    if flip:   # 반전 복사본은 학습 쪽에만
                        flipped = create_sequences(mirror(motion))
                        X_train.extend(flipped)
                        y_train.extend([label] * len(flipped))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "y_val.npy", y_val)

    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    pd.DataFrame(split_rows, columns=["cls", "file", "video_id", "split", "n_seq"]) \
        .to_csv(out_dir / "split.csv", index=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["file", "video", "channel"], default="file",
                        help="학습/검증을 나누는 단위 (file=원본과 같음)")
    parser.add_argument("--out", default=str(OUTPUT_DIR), help="저장 폴더")
    parser.add_argument("--flip", action="store_true", help="학습 데이터에 좌우 반전 복사본 추가")
    args = parser.parse_args()
    build_dataset(args.group, args.out, args.flip)
