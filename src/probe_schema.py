# -*- coding: utf-8 -*-
"""
probe_schema.py
- VSRT/SHRT/GK2A(AI/DSR) 응답 스키마와 샘플을 확인하는 도구.
- 헤더 자동 탐지, -99→NaN, 원문/파싱된 상위행 저장.
사용:
  python -m src.probe_schema vsrt --hours 6 --vars T1H,REH,SKY
  python -m src.probe_schema shrt --hours 24
  python -m src.probe_schema gk2a_ana --hours 6
  python -m src.probe_schema gk2a_dsr --hours 6
"""
import os, io, math, argparse, re
from datetime import datetime, timedelta, timezone
import requests, pandas as pd
from dotenv import load_dotenv

load_dotenv()
AUTH=os.getenv("KMA_HUB_KEY")
LAT=float(os.getenv("LAT","35.1729"))
LON=float(os.getenv("LON","126.8916"))
KST=timezone(timedelta(hours=9))
NA_SENTINELS=["-99","-99.0","-99.00",-99,-99.0,-99.00]
HEADER_HINTS={"TM","TM_EF","TMEF","TIME","X","Y","NX","NY","LON","LAT",
              "T1H","TMP","UUU","VVV","WSD","SKY","PTY","RN1","REH","POP","PCP"}

def _tm(dt, with_minute=True): return dt.strftime("%Y%m%d%H%M" if with_minute else "%Y%m%d%H")
def _round10(dt): m=(dt.minute//10)*10; return dt.replace(minute=m, second=0, microsecond=0)
def _xy(lon,lat):
    RE=6371.00877; GRID=5.0; SLAT1=30.0; SLAT2=60.0; OLON=126.0; OLAT=38.0; XO=43; YO=136; D=math.pi/180
    re=RE/GRID; s1=SLAT1*D; s2=SLAT2*D; ol=OLON*D; oa=OLAT*D
    sn=math.tan(math.pi*0.25+s2*0.5)/math.tan(math.pi*0.25+s1*0.5); sn=math.log(math.cos(s1)/math.cos(s2))/math.log(sn)
    sf=math.tan(math.pi*0.25+s1*0.5); sf=(sf**sn)*math.cos(s1)/sn
    ro=math.tan(math.pi*0.25+oa*0.5); ro=re*sf/(ro**sn)
    ra=math.tan(math.pi*0.25+(lat)*D*0.5); ra=re*sf/(ra**sn)
    th=lon*D-ol; th=th-2*math.pi if th>math.pi else th+2*math.pi if th<-math.pi else th; th*=sn
    x=int((ra*math.sin(th)+XO)+0.5); y=int((ro-ra*math.cos(th)+YO)+0.5); return x,y

def _detect(raw):
    # 1) 라인 정리 (빈줄/HTML 제거)
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.lstrip().startswith("<")]
    txt = "\n".join(lines)

    # 2) 먼저 쉼표 CSV 시도 (줄이 고르게 쉼표 기반인 경우)
    try:
        df = pd.read_csv(io.StringIO(txt), header=None, na_values=NA_SENTINELS,
                         engine="python", skip_blank_lines=True, on_bad_lines="skip")
    except Exception:
        df = pd.DataFrame()

    # 3) 쉼표 파싱이 1컬럼이거나 실패했다면 → 공백/쉼표 혼용 수동 토크나이즈
    if df.shape[1] <= 1:
        rows = []
        for ln in lines:
            toks = [t for t in re.split(r"[,\s]+", ln.strip()) if t != ""]
            if toks:
                rows.append(toks)
        maxlen = max((len(r) for r in rows), default=0)
        rows = [r + [""] * (maxlen - len(r)) for r in rows]  # 짧은 줄 패딩
        df = pd.DataFrame(rows)

    # 4) 숫자형으로 캐스팅 + 센티넬 -99 → NaN + 빈열 제거
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace(NA_SENTINELS, pd.NA).dropna(axis=1, how="all")

    names = None; header_idx = -1
    return df, names, header_idx



def _save(kind, url, raw, df, names, idx):
    ts=datetime.now(tz=KST).strftime("%Y%m%d_%H%M%S")
    os.makedirs("debug_dump", exist_ok=True)
    with open(os.path.join("debug_dump", f"{ts}_{kind}_raw.csv"),"w",encoding="utf-8") as f: f.write(raw)
    df.head(60).to_csv(os.path.join("debug_dump", f"{ts}_{kind}_parsed_head.csv"), index=False, encoding="utf-8")
    print(f"[dump] {kind} URL  : {url}")
    print(f"[dump] rows={len(df)}  header={names if names else '(none)'} idx={idx}")
    print(f"[dump] cols: {list(df.columns)}")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("kind", choices=["vsrt","shrt","gk2a_ana","gk2a_dsr"])
    ap.add_argument("--hours", type=int, default=6)
    ap.add_argument("--vars", type=str, default="")
    args=ap.parse_args()
    if not AUTH: raise SystemExit("Need KMA_HUB_KEY")

    x,y=_xy(LON,LAT)
    print(f"[info] probe kind={args.kind}, hours={args.hours}, grid=({x},{y})")

    if args.kind=="vsrt":
        now=datetime.now(tz=KST)
        tmfc=_round10(now); tmef=tmfc+timedelta(hours=min(6,args.hours))
        vs=args.vars.strip() or "T1H,UUU,VVV,WSD,SKY,PTY,RN1,REH"
        url=("https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-dfs_vsrt_grd"
             f"?tmfc={_tm(tmfc,True)}&tmef={_tm(tmef,False)}&vars={vs}&x={x}&y={y}&disp=1&help=1&authKey={AUTH}")
    elif args.kind=="shrt":
        now=datetime.now(tz=KST); base=max([h for h in [2,5,8,11,14,17,20,23] if h<=now.hour] or [23])
        tmfc=now.replace(hour=base, minute=0, second=0, microsecond=0); tmef=now+timedelta(hours=args.hours)
        vs=args.vars.strip() or "TMP,UUU,VVV,WSD,SKY,PTY,POP,PCP,REH"
        url=("https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-dfs_shrt_grd"
             f"?tmfc={_tm(tmfc,False)}&tmef={_tm(tmef,False)}&vars={vs}&x={x}&y={y}&disp=1&help=1&authKey={AUTH}")
    elif args.kind=="gk2a_ana":
        now_utc=datetime.now(timezone.utc)
        tm1=(now_utc - timedelta(minutes=30)).strftime("%Y%m%d%H%M")
        tm2=(now_utc + timedelta(hours=args.hours)).strftime("%Y%m%d%H%M")
        url=("https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph_sun_sat_ana_txt"
             f"?tm1={tm1}&tm2={tm2}&int=30&lat={LAT}&lon={LON}&authKey={AUTH}")
    else: # gk2a_dsr
        now_utc=datetime.now(timezone.utc)
        tm1=(now_utc - timedelta(minutes=30)).strftime("%Y%m%d%H%M")
        tm2=(now_utc + timedelta(hours=args.hours)).strftime("%Y%m%d%H%M")
        url=("https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph_sun_sat_txt"
             f"?tm1={tm1}&tm2={tm2}&int=10&varn=DSR&lat={LAT}&lon={LON}&authKey={AUTH}")

    try:
        r=requests.get(url, timeout=60); r.raise_for_status()
        raw=r.text
        df,names,idx=_detect(raw)
        _save(args.kind.upper(), url, raw, df, names, idx)
    except requests.HTTPError as e:
        print(f"❌ HTTPError: {e}")
        if getattr(e,"response",None) is not None:
            ts=datetime.now(tz=KST).strftime("%Y%m%d_%H%M%S")
            os.makedirs("debug_dump", exist_ok=True)
            with open(os.path.join("debug_dump", f"error_{args.kind}_{ts}.html"), "w", encoding="utf-8") as f:
                f.write(e.response.text)
            print("[dump] saved error body.")

if __name__=="__main__":
    main()
