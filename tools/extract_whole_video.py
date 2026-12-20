"""영상 전체(또는 앞 max_sec 초)의 BlazePose 키포인트를 뽑아 data/test_keypoints/_unused/<video_id>.npz 에 저장.
학습에 안 쓴 영상으로 모델을 대충 확인해 보기 위한 것. 설정은 tools/extract_all.py 와 같다.
사용: python tools/extract_whole_video.py <video_id> [<video_id> ...] --max-sec 240 --workers 4
      python tools/extract_whole_video.py IMG_4937 --video-dir data/test_videos --ext .MOV --out-dir data/test_keypoints/_whole
직접 찍은 테스트 영상(.MOV, 1080p)은 --video-dir/--ext/--out-dir 로 지정. 학습 데이터(360p)와 맞추려고 긴 변이 640 을 넘으면 640 으로 줄인다.
"""
import os, sys, argparse, cv2, numpy as np
import mediapipe as mp
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos", "yoga")
OUT_DIR = os.path.join(ROOT, "data", "test_keypoints", "_unused")

def run(args):
    vid, max_sec, video_dir, ext, out_dir = args
    out = os.path.join(out_dir, f"{vid}.npz")
    if os.path.exists(out):
        return vid, -1, -1
    cap = cv2.VideoCapture(os.path.join(video_dir, f"{vid}{ext}"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    limit = int(max_sec * fps) if max_sec else 10**9
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    rows, missing, k = [], 0, 0
    while k < limit:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if max(h, w) > 640:  # 학습 영상(360p)과 비슷한 해상도로
            sc = 640 / max(h, w)
            frame = cv2.resize(frame, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append((k, i, lm.x, -lm.y, lm.z, lm.visibility))
        else:
            missing += 1
        k += 1
    cap.release(); pose.close()
    os.makedirs(out_dir, exist_ok=True)
    np.savez(out, data=np.array(rows, dtype=np.float64), fps=fps)
    return vid, k, missing

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+"); ap.add_argument("--max-sec", type=float, default=0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--video-dir", default=VIDEO_DIR); ap.add_argument("--ext", default=".mp4"); ap.add_argument("--out-dir", default=OUT_DIR)
    a = ap.parse_args()
    with Pool(a.workers) as p:
        for vid, n, miss in p.imap_unordered(run, [(v, a.max_sec, a.video_dir, a.ext, a.out_dir) for v in a.videos]):
            print(f"{vid}: frames={n} missing={miss}", flush=True)
