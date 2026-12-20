"""구간(시작~끝 초)만 BlazePose 3D keypoint로 추출한다. 교수님 p1_create_raw_keypoints.py와 같은 설정·같은 npz 형식."""
import os, sys, cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from p1_create_raw_keypoints import pose_model   # 같은 MediaPipe 설정 재사용

def extract_segment(video, start, end, out_path):
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS)
    f0, f1 = int(round(start * fps)), int(round(end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    rows, missing = [], 0
    for k in range(f1 - f0):
        ok, frame = cap.read()
        if not ok: break
        res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not res.pose_world_landmarks: missing += 1; continue
        for i, lm in enumerate(res.pose_world_landmarks.landmark):
            rows.append((k, i, lm.x, -lm.y, lm.z, lm.visibility))
    cap.release()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, data=np.array(rows, dtype=np.float64), fps=fps)  # float64 로 저장 (object 배열이면 p2 의 np.isfinite 에서 에러)
    return f1 - f0, missing, fps
