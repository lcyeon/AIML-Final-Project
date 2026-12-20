# 이 폴더 안에서 실행 (결과 json 도 여기 저장)
import os
import json
from pytubefix import Search
qs = {"bridge":["브릿지 자세 유지 요가","세투반다사나","다리자세 요가 따라하기","bridge pose yoga hold","setu bandha sarvangasana tutorial"],
      "sphinx":["스핑크스 자세 요가","살람바 부장가사나","sphinx pose yoga","sphinx pose yin yoga hold","스핑크스자세 허리"]}
known=set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "search.json"))))
out={}
for cls,ql in qs.items():
    for q in ql:
        try: vids=Search(q).videos[:12]
        except Exception as e: print("ERR",q,e); continue
        for v in vids:
            try:
                if v.video_id in known: continue
                out.setdefault(v.video_id,dict(cls=cls,q=q,author=v.author,title=v.title,length=v.length))
            except Exception: pass
json.dump(out,open("search2.json","w"),ensure_ascii=False,indent=1)
for k,v in out.items():
    if v["length"] and 40<=v["length"]<=1500: print(v["cls"],k,v["length"],v["author"],"|",v["title"][:60])
