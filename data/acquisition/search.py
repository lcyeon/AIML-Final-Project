# 이 폴더 안에서 실행 (결과 json 도 여기 저장)
import json, itertools
from pytubefix import Search
poses = {
 "mountain":["산자세","타다아사나"],
 "tree":["나무자세","브릭샤아사나"],
 "warrior2":["전사자세2","전사자세 2","비라바드라아사나2"],
 "triangle":["삼각자세","트리코나아사나"],
 "child":["아기자세","발라아사나"],
 "forward_fold":["앉아서 전굴","파스치모타나아사나","앉은 전굴"],
 "bridge":["다리자세","브릿지자세","세투반다"],
 "savasana":["송장자세","사바아사나"],
 "sphinx":["스핑크스자세"],
 "catcow":["고양이 소 자세","캣카우"],
}
channels = ["에일린 mind yoga","요가소년","요가테라스","서리요가",""]
out={}
for cls, names in poses.items():
    for ch, nm in itertools.product(channels, names):
        q=f"{ch} {nm}".strip()
        try: vids=Search(q).videos[:8]
        except Exception as e: print("ERR",q,e); continue
        for v in vids:
            try:
                out.setdefault(v.video_id, dict(url=v.watch_url, author=v.author, title=v.title, length=v.length, hits=set()))["hits"].add(cls)
            except Exception: pass
    print(cls, len(out), flush=True)
for k in out: out[k]["hits"]=sorted(out[k]["hits"])
json.dump(out, open("search.json","w"), ensure_ascii=False, indent=1)
