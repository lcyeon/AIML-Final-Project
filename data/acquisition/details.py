# 이 폴더 안에서 실행 (결과 json 도 여기 저장)
import json, re, sys
from pytubefix import YouTube
from concurrent.futures import ThreadPoolExecutor
d=json.load(open("search.json"))
kw = {"mountain":["산 자세","산자세","타다"],"tree":["나무"],"warrior2":["전사","비라바드라","워리어"],
      "triangle":["삼각","트리코나"],"child":["아기","발라"],"forward_fold":["전굴","파스치모"],
      "bridge":["다리 자세","다리자세","브릿지","세투"],"savasana":["송장","사바"],"sphinx":["스핑크스"],
      "catcow":["고양이","캣카우","소 자세","캣 카우"]}
ts = re.compile(r'(\d{1,2}:\d{2}(?::\d{2})?)')
def get(item):
    vid,v=item
    try:
        y=YouTube(v["url"]); desc=y.description or ""
    except Exception as e: desc=f"ERR {e}"
    lines=[l.strip() for l in desc.splitlines() if ts.search(l)]
    v["ts_lines"]=lines
    txt=(v["title"]+"\n"+desc)
    v["mentions"]=sorted(c for c,ws in kw.items() if any(w in txt for w in ws))
    return vid,v
with ThreadPoolExecutor(8) as ex:
    res=dict(ex.map(get, d.items()))
json.dump(res, open("details.json","w"), ensure_ascii=False, indent=1)
print(len(res))
