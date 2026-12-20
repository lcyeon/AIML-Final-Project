"""뽑은 구간이 정말 그 자세인지 숫자로 확인.
구간마다 자세를 대표하는 값 몇 개를 계산하고, 같은 클래스 안에서 혼자 튀는 구간을 표시한다.
결과: data/segment_check.csv, data/segment_check.png
"""
import os, glob, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KP = os.path.join(ROOT, "data", "raw_keypoints")

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28


def load(path):
    d = np.load(path, allow_pickle=True)
    df = pd.DataFrame(d["data"], columns=["frame", "landmark", "x", "y", "z", "vis"])
    df = df.astype(float).sort_values(["frame", "landmark"])
    T = df.frame.nunique()
    pts = df[["x", "y", "z"]].values.reshape(T, 33, 3)
    vis = df["vis"].values.reshape(T, 33)
    return pts, vis, float(d["fps"])


def angle(a, b, c):
    """b 에서의 관절 각도 (도)."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def features(pts, vis, fps):
    sh = (pts[:, L_SH] + pts[:, R_SH]) / 2
    hip = (pts[:, L_HIP] + pts[:, R_HIP]) / 2
    torso = sh - hip
    # 몸통이 수직(서 있음)이면 0도, 수평(누움/엎드림)이면 90도
    tilt = np.degrees(np.arccos(np.clip(torso[:, 1] / (np.linalg.norm(torso, axis=1) + 1e-9), -1, 1)))
    knee = np.minimum(angle(pts[:, L_HIP], pts[:, L_KN], pts[:, L_AN]),
                      angle(pts[:, R_HIP], pts[:, R_KN], pts[:, R_AN]))
    hipang = np.minimum(angle(pts[:, L_SH], pts[:, L_HIP], pts[:, L_KN]),
                        angle(pts[:, R_SH], pts[:, R_HIP], pts[:, R_KN]))
    speed = np.linalg.norm(np.diff(pts, axis=0), axis=-1).mean(1) * fps * 100  # cm/s
    return {
        "frames": len(pts),
        "speed_cms": np.median(speed),
        "torso_tilt": np.median(tilt),                      # 서기 0, 눕기 90
        "torso_upside": float((torso[:, 1] < 0).mean()),       # 어깨가 엉덩이보다 아래인 프레임 비율
        "min_knee": np.median(knee),                        # 무릎 굽힘(작을수록 많이 굽힘)
        "min_hip": np.median(hipang),                       # 고관절 접힘(작을수록 많이 접힘)
        "ankle_dy_cm": np.median(np.abs(pts[:, L_AN, 1] - pts[:, R_AN, 1])) * 100,
        "feet_w_cm": np.median(np.linalg.norm(pts[:, L_AN] - pts[:, R_AN], axis=1)) * 100,
        "wrist_d_cm": np.median(np.linalg.norm(pts[:, L_WR] - pts[:, R_WR], axis=1)) * 100,
        "low_vis": float((vis[:, [L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]] < 0.5).mean()),
    }


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(KP, "*", "*.npz"))):
        pts, vis, fps = load(f)
        if len(pts) < 30:
            rows.append({"file": os.path.relpath(f, KP), "cls": os.path.basename(os.path.dirname(f)), "frames": len(pts)})
            continue
        r = features(pts, vis, fps)
        r.update(file=os.path.relpath(f, KP), cls=os.path.basename(os.path.dirname(f)))
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = ["torso_tilt", "min_knee", "min_hip", "ankle_dy_cm", "feet_w_cm"]
    # 같은 클래스 중앙값에서 많이 벗어난 값 표시 (robust z > 3)
    flags = []
    for _, r in df.iterrows():
        g = df[df.cls == r.cls]
        bad = []
        for c in cols:
            med = g[c].median(); mad = (g[c] - med).abs().median() + 1e-6
            if abs(r[c] - med) / (1.4826 * mad) > 3 and abs(r[c] - med) > 15:
                bad.append(c)
        if r.frames < 30: bad.append("too_short")
        if r.get("speed_cms", 0) > 15: bad.append("moving")
        if r.get("low_vis", 0) > 0.5: bad.append("low_vis")
        flags.append(";".join(bad))
    df["flag"] = flags
    df.to_csv(os.path.join(ROOT, "data", "segment_check.csv"), index=False)

    print(df.groupby("cls")[["frames", "speed_cms"] + cols].median().round(1))
    print("\nflagged:")
    print(df[df.flag != ""][["file", "flag", "speed_cms"] + cols].round(1).to_string())

    # 클래스별 분포 그림
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4))
    order = sorted(df.cls.unique())
    for ax, c in zip(axes, cols):
        for i, k in enumerate(order):
            v = df[df.cls == k][c]
            ax.scatter(np.full(len(v), i) + np.random.uniform(-.15, .15, len(v)), v, s=12)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=60, fontsize=8)
        ax.set_title(c)
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "data", "segment_check.png"), dpi=110)


if __name__ == "__main__":
    main()
