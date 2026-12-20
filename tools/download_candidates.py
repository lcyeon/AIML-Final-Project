"""video_candidates.csv(또는 인자로 준 csv)의 영상을 360p(영상만)로 받아 썸네일 묶음을 만든다."""
import csv, os, sys
from concurrent.futures import ThreadPoolExecutor
from pytubefix import YouTube
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contact_sheet import contact_sheet
import cv2
VID_DIR = "data/raw_videos/yoga"
os.makedirs(VID_DIR, exist_ok=True)

def get(vid):
    path = f"{VID_DIR}/{vid}.mp4"
    try:
        if not os.path.exists(path):
            y = YouTube(f"https://youtu.be/{vid}")
            s = (y.streams.filter(only_video=True, file_extension="mp4", res="360p").first()
                 or y.streams.filter(file_extension="mp4").order_by("resolution").first())
            s.download(output_path=VID_DIR, filename=f"{vid}.mp4")
        cap = cv2.VideoCapture(path); dur = cap.get(7) / cap.get(5); cap.release()
        step = max(2.0, round(dur / 150))
        if not os.path.exists(f"data/contact_sheets/{vid}.png"):
            contact_sheet(path, step)
        return vid, "ok", round(dur), step
    except Exception as e:
        return vid, f"ERR {e}", 0, 0

ids = list(dict.fromkeys(r["video_id"] for r in csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "data/video_candidates.csv", encoding="utf-8-sig"))))
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(get, ids): print(*r, flush=True)
