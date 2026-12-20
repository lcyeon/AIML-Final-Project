"""영상에서 일정 간격으로 프레임을 뽑아 시간 표시가 붙은 썸네일 묶음(PNG) 하나로 만든다.
사용: python tools/contact_sheet.py data/raw_videos/yoga/<id>.mp4 --step 2
"""
import argparse, os, cv2
from PIL import Image, ImageDraw

def contact_sheet(video, step=2.0, cols=10, tw=192, out_dir="data/contact_sheets"):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    thumbs = []
    t = 0.0
    while t < dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; th = int(tw * h / w)
        im = Image.fromarray(cv2.cvtColor(cv2.resize(f, (tw, th)), cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        label = f"{int(t//60)}:{int(t%60):02d}"
        d.rectangle([0, 0, 44, 14], fill=(0, 0, 0)); d.text((3, 1), label, fill=(255, 255, 0))
        thumbs.append(im); t += step
    th = thumbs[0].height; rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), "white")
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(video))[0] + ".png")
    sheet.save(out); return out, dur, len(thumbs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--step", type=float, default=2.0)
    a = ap.parse_args(); print(contact_sheet(a.video, a.step))
