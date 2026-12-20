"""데모 영상 만들기: 테스트 영상 → BlazePose → 30프레임 창 → MLP 예측을 프레임마다 그려 MP4 로 저장.
화면: 스켈레톤(BlazePose 2D 관절), 예측 라벨과 확신도(색: 초록 ≥0.8, 노랑 ≥0.5, 빨강 <0.5),
      data/test_segments.csv 에 적힌 정답 라벨(구간 밖이면 transition), 맞으면 OK 틀리면 WRONG.
키포인트는 tools/extract_all.py 와 같은 설정(model_complexity 2, world landmarks, y 부호 반전)으로 다시 뽑는다.
사용: python tools/make_demo.py --clips IMG_4937:3-63 IMG_4937:66-74 ... --out results/demo/demo.mp4
      (--clips 를 생략하면 아래 DEFAULT_CLIPS. 영상은 data/test_videos/<id>.MOV)
"""
import argparse, json, sys, subprocess, os
from pathlib import Path
import numpy as np, pandas as pd, torch, cv2
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP, ARCHS
SEQ, STRIDE = 30, 15
# 기본 클립: 1회차 서서 하는 자세 → 아기(정면은 틀림, 측면) → 앉아 전굴 → 다리 → 2회차 다리·송장 → 1회차 발 쪽 송장(틀림)
# → 스핑크스 → 고양이-소 → 2회차 산(발 넓게 벌리면 틀림, 모으면 맞음) → 나무. 3분 제한에 맞춰 잘랐다.
DEFAULT_CLIPS = ["IMG_4937:4-62", "IMG_4937:65-74", "IMG_4937:78-85", "IMG_4937:111-120", "IMG_4937:127-140",
                 "IMG_4938:84-105", "IMG_4937:156-167", "IMG_4937:176-186", "IMG_4938:115-123", "IMG_4937:193-203",
                 "IMG_4938:2-25"]
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"

def color(conf):
    return (60, 200, 90) if conf >= 0.8 else (235, 190, 40) if conf >= 0.5 else (230, 70, 60)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=DEFAULT_CLIPS)
    ap.add_argument("--out", default=str(ROOT / "results" / "demo" / "demo.mp4"))
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "best_mlp.pth"))
    ap.add_argument("--arch", choices=list(ARCHS), default="wide_dropout", help="체크포인트의 모델 구조 (p3_train_mlp.ARCHS). 최종 모델 best_mlp.pth 는 wide_dropout")
    ap.add_argument("--labels", default=str(ROOT / "data" / "dataset_final" / "labels.json"))
    ap.add_argument("--width", type=int, default=1280)
    a = ap.parse_args()
    labels = json.load(open(a.labels, encoding="utf-8")); names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    model = ARCHS[a.arch](SEQ * 99, len(names))
    model.load_state_dict(torch.load(a.model, map_location="cpu", weights_only=True)); model.eval()
    seg = pd.read_csv(ROOT / "data" / "test_segments.csv")
    font_big = ImageFont.truetype(FONT, 44); font = ImageFont.truetype(FONT, 26); font_small = ImageFont.truetype(FONT, 20)
    draw_util, pose_conn = mp.solutions.drawing_utils, mp.solutions.pose.POSE_CONNECTIONS
    spec_pt = draw_util.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=3)
    spec_ln = draw_util.DrawingSpec(color=(0, 200, 255), thickness=3)
    out_path = Path(a.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".raw.mp4")
    writer = None; fps_out = 30
    total = 0
    for clip in a.clips:
        vid, rng = clip.split(":"); s, e = map(float, rng.split("-"))
        cap = cv2.VideoCapture(str(ROOT / "data" / "test_videos" / f"{vid}.MOV")); fps = cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s * fps))
        pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                      min_detection_confidence=0.5, min_tracking_confidence=0.5)
        buf, pred, conf, probs = [], None, 0.0, None
        k = int(s * fps)
        gt_rows = seg[seg.video_id == vid]
        while k < int(e * fps):
            ok, frame = cap.read()
            if not ok:
                break
            t = k / fps; k += 1
            h, w = frame.shape[:2]; sc = 640 / max(h, w)
            small = cv2.resize(frame, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            res = pose.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                buf.append([(lm.x, -lm.y, lm.z) for lm in res.pose_world_landmarks.landmark])
                buf = buf[-SEQ:]
            if len(buf) == SEQ and (k % 5 == 0 or pred is None):   # 5프레임마다 최근 30프레임 창으로 예측
                X = torch.tensor(np.asarray(buf, np.float32).reshape(1, SEQ, 99))
                with torch.no_grad():
                    probs = torch.softmax(model(X), 1)[0].numpy()
                pred, conf = names[int(probs.argmax())], float(probs.max())
            # 출력 프레임
            out = cv2.resize(frame, (a.width, int(h * a.width / w)), interpolation=cv2.INTER_AREA)
            if res.pose_landmarks:
                draw_util.draw_landmarks(out, res.pose_landmarks, pose_conn, spec_pt, spec_ln)
            g = gt_rows[(gt_rows.start <= t) & (t < gt_rows.end)]
            gt = g.cls.iloc[0] if len(g) else None
            im = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im, "RGBA")
            d.rectangle([0, 0, 470, 150], fill=(0, 0, 0, 150))
            if pred is None:
                d.text((16, 12), "collecting 30 frames...", font=font, fill=(200, 200, 200))
            else:
                c = color(conf)
                d.text((16, 8), pred, font=font_big, fill=c)
                d.text((16, 64), f"confidence {conf:.2f}", font=font, fill=c)
                d.rectangle([16, 98, 16 + int(300 * conf), 110], fill=c); d.rectangle([16, 98, 316, 110], outline=(255, 255, 255))
                if gt is None:
                    d.text((16, 118), "true: (transition)", font=font_small, fill=(200, 200, 200))
                else:
                    okk = gt == pred
                    d.text((16, 118), f"true: {gt}   {'OK' if okk else 'WRONG'}", font=font_small, fill=(120, 255, 140) if okk else (255, 110, 110))
            if probs is not None:   # 오른쪽 위: 클래스별 확률 막대
                x0, y0 = a.width - 300, 8; d.rectangle([x0 - 8, 0, a.width, 20 * len(names) + 16], fill=(0, 0, 0, 150))
                for i, n in enumerate(names):
                    y = y0 + i * 20; d.text((x0, y), n, font=font_small, fill=(230, 230, 230))
                    d.rectangle([x0 + 130, y + 4, x0 + 130 + int(150 * probs[i]), y + 16], fill=color(probs[i]) if n == pred else (150, 150, 150))
            d.text((16, im.height - 30), f"{vid}  {t:6.1f}s", font=font_small, fill=(220, 220, 220))
            out = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
            if writer is None:
                writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (out.shape[1], out.shape[0]))
            writer.write(out); total += 1
        cap.release(); pose.close()
        print(f"{clip}: done ({total} frames so far)", flush=True)
    writer.release()
    # H.264 로 다시 인코딩 (E-class, 일반 플레이어 호환)
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out_path)], check=True)
        os.remove(tmp)
    except Exception as ex:
        print("ffmpeg 재인코딩 실패, mp4v 파일을 그대로 둠:", ex); os.replace(tmp, out_path)
    print(f"saved {out_path}  frames={total}  length={total / fps_out:.1f}s")

if __name__ == "__main__":
    main()
