"""앉아 전굴(forward_fold) 보강용 검색. 이미 본 영상(search.json, search2.json, 후보 csv)은 뺀다. 이 폴더 안에서 실행."""
import json, csv, os
from pytubefix import Search
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
qs = ["앉은 전굴 자세 요가", "파스치모타나아사나 요가 자세", "앉아서 전굴 요가 튜토리얼", "앉은전굴 햄스트링 요가",
      "seated forward fold yoga pose", "paschimottanasana tutorial", "paschimottanasana hold yin yoga", "seated forward bend yoga hold"]
known = set(json.load(open(f"{HERE}/search.json"))) | set(json.load(open(f"{HERE}/search2.json")))
for f in ["video_candidates.csv", "extra_candidates.csv"]:
    known |= {r["video_id"] for r in csv.DictReader(open(f"{ROOT}/data/{f}", encoding="utf-8-sig"))}
out = {}
for q in qs:
    try: vids = Search(q).videos[:12]
    except Exception as e: print("ERR", q, e); continue
    for v in vids:
        try:
            if v.video_id in known: continue
            out.setdefault(v.video_id, dict(cls="forward_fold", q=q, author=v.author, title=v.title, length=v.length, url=v.watch_url))
        except Exception: pass
json.dump(out, open(f"{HERE}/search3.json", "w"), ensure_ascii=False, indent=1)
for k, v in out.items():
    if v["length"] and 40 <= v["length"] <= 900: print(k, v["length"], v["author"], "|", v["title"][:70])
