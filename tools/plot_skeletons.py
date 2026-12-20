"""클래스별 대표 구간의 가운데 프레임을 BlazePose 스켈레톤으로 그려 results/pose_skeletons.png 에 저장.
카메라에서 본 x-y 투영이라 영상에 보이는 모습과 같다. 보고서의 '무엇을 분류하는지' 그림용."""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import load_raw_keypoints

# (클래스, 대표 파일, 한글 이름, 촬영 방향)
REPS = [("mountain", "Vlw4Clffr0I_426", "산", "front"), ("tree", "Km-vkKWmb9Y_9", "나무", "front"),
        ("warrior2", "0L_IR7Qv3bM_70", "전사 2", "front"), ("triangle", "QuJZ1nYQKuw_36", "삼각", "front"),
        ("child", "PJJvxYVnVYU_45", "아기", "side"), ("forward_fold", "8M2YYKJthd8_152", "앉아 전굴", "side"),
        ("bridge", "AFtm5M2pzso_100", "다리", "side"), ("savasana", "Nfrx_1PbUPk_148", "송장", "side"),
        ("sphinx", "yJnjJr34l8E_200", "스핑크스", "side"), ("catcow", "G___lDQX-lE_12", "고양이-소", "side")]
EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),
         (27,31),(28,32),(27,29),(28,30),(0,11),(0,12)]
LEFT = {11,13,15,23,25,27,29,31}

plt.rcParams["font.family"] = ["AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(2, 5, figsize=(15, 7))
for ax, (cls, f, ko, view) in zip(axes.ravel(), REPS):
    m = load_raw_keypoints(ROOT / "data" / "raw_keypoints" / cls / f"{f}.npz")
    p = m[len(m) // 2]
    for a, b in EDGES:
        c = "tab:blue" if (a in LEFT and b in LEFT) else ("tab:red" if (a not in LEFT and b not in LEFT and a != 0) else "gray")
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=c, lw=2.5)
    ax.scatter(p[:, 0], p[:, 1], s=12, color="k", zorder=3)
    ax.scatter(p[0, 0], p[0, 1], s=60, color="orange", zorder=4)   # 코
    ax.set_title(f"{ko} ({cls})\n{view} view", fontsize=11)
    ax.set_aspect("equal"); ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.9, 0.9); ax.axis("off")
fig.suptitle("클래스별 대표 프레임 (BlazePose world landmarks, 카메라에서 본 x-y 투영. 파랑=왼쪽, 빨강=오른쪽, 주황=코)", fontsize=12)
fig.tight_layout()
out = ROOT / "results" / "pose_skeletons.png"
fig.savefig(out, dpi=130); print("saved", out)
