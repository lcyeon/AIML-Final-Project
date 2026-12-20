"""segments.csv 의 구간마다 BlazePose 3D 키포인트를 뽑아 data/raw_keypoints/<cls>/ 에 저장.
- 포즈 설정은 교수님 p1_create_raw_keypoints.py 와 같음
- 구간마다 Pose 를 새로 만들어 이전 구간의 추적 상태가 넘어오지 않게 함
- 추적 초기화 때 튀는 앞 10프레임은 버림
"""
import os, sys, cv2, numpy as np, pandas as pd
import mediapipe as mp
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos", "yoga")
OUT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
SKIP = 10

def new_pose():
    return mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                                  smooth_landmarks=True, enable_segmentation=False,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)

def run(row):
    vid, cls, start, end = row["video_id"], row["cls"], float(row["start"]), float(row["end"])
    out = os.path.join(OUT_DIR, cls, f"{vid}_{int(start)}.npz")
    if os.path.exists(out):
        return out, -1, -1
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, f"{vid}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    f0, f1 = int(round(start * fps)), int(round(end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    pose, rows, missing, n = new_pose(), [], 0, 0
    for k in range(f1 - f0):
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if k < SKIP:
            continue
        if not res.pose_world_landmarks:
            missing += 1
            continue
        for i, lm in enumerate(res.pose_world_landmarks.landmark):
            rows.append((k - SKIP, i, lm.x, -lm.y, lm.z, lm.visibility))
    cap.release(); pose.close()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, data=np.array(rows, dtype=np.float64), fps=fps)  # float64 로 저장 (object 배열이면 p2 의 np.isfinite 에서 에러)
    return out, n - SKIP, missing

if __name__ == "__main__":
    seg = pd.read_csv(os.path.join(ROOT, "data", "segments.csv"))
    rows = seg.to_dict("records")
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for i, (out, n, miss) in enumerate(p.imap_unordered(run, rows), 1):
            print(f"[{i}/{len(rows)}] {os.path.relpath(out, ROOT)} frames={n} missing={miss}", flush=True)
