# -*- coding: utf-8 -*-
"""
nowcast_baseline.py
- 기상청 API허브 VSRT(0–6h)/SHRT(7–48h) + GK2A(천리안2A) 일사로
  시간별 태양광 발전량(kWh) 간단 예측.
- 결측(-99)·헤더 없음 대응, 디버그 덤프, SKY-only 모드 지원.
사용:
  python -m src.nowcast_baseline --hours 6 --source vsrt
  python -m src.nowcast_baseline --hours 24 --source auto
  # 일사 미사용(권한 없을 때 깔끔):
  python -m src.nowcast_baseline --hours 6 --source vsrt --no-gk2a
  # 흐림(SKY)만으로 감쇠:
  python -m src.nowcast_baseline --hours 6 --source vsrt --sky-only
"""
import os, io, math, argparse, re
from datetime import datetime, timedelta, timezone
import requests, pandas as pd, numpy as np
from dotenv import load_dotenv
from astral import LocationInfo
from astral.sun import sun

# ---------- env ----------
load_dotenv()
AUTH = os.getenv("KMA_HUB_KEY")      # KMA API 허브 인증키(계정당 1개, URL-인코딩 권장)
LAT  = float(os.getenv("LAT", "35.1729"))
LON  = float(os.getenv("LON", "126.8916"))
TZ   = os.getenv("TIMEZONE", "Asia/Seoul")
KWP  = float(os.getenv("PV_RATED_KW", "3.0"))       # 패널 정격(kW)
PR   = float(os.getenv("PERFORMANCE_RATIO", "0.80"))
KST  = timezone(timedelta(hours=9))
GK2A_BUFFER = 3   # 기본 3시간 버퍼
GK2A_RETRIES = 12 # 기본 최대 12시간 백오프


# ---------- flags ----------
DEBUG = False
SKY_ONLY = False  # --sky-only로 활성화

# ---------- debug dump ----------
def _debug_dump(name: str, url: str, raw_text: str, df: pd.DataFrame):
    if not DEBUG:
        return
    ts = datetime.now(tz=KST).strftime("%Y%m%d_%H%M%S")
    os.makedirs("debug_dump", exist_ok=True)
    with open(os.path.join("debug_dump", f"{ts}_{name}_raw.csv"), "w", encoding="utf-8") as f:
        f.write(raw_text)
    df.head(40).to_csv(os.path.join("debug_dump", f"{ts}_{name}_parsed_head.csv"),
                       index=False, encoding="utf-8")
    print(f"[debug] {name} cols: {list(df.columns)}")

# ---------- helpers ----------
NA_SENTINELS = ["-99", "-99.0", "-99.00", -99, -99.0, -99.00]
HEADER_HINTS = {"TM","TM_EF","TMEF","TIME","X","Y","NX","NY","LON","LAT",
                "T1H","TMP","UUU","VVV","WSD","SKY","PTY","RN1","REH","POP","PCP"}


def _floor_to_ana_slot(dt_utc: datetime) -> datetime:
    # ANA는 매시 20, 50분(UTC)만 존재 → 가장 가까운 과거 슬롯으로 내림
    m = dt_utc.minute
    if m >= 50:
        return dt_utc.replace(minute=50, second=0, microsecond=0)
    elif m >= 20:
        return dt_utc.replace(minute=20, second=0, microsecond=0)
    else:
        prev = dt_utc - timedelta(hours=1)
        return prev.replace(minute=50, second=0, microsecond=0)
    
def _tm(dt_kst: datetime, with_minute=True) -> str:
    return dt_kst.strftime("%Y%m%d%H%M" if with_minute else "%Y%m%d%H")

def _extract_numeric_tokens(raw_text: str) -> np.ndarray:
    """HTML/문자 섞여도 모든 숫자 토큰을 안전하게 추출한다."""
    # 태그 제거
    text = re.sub(r"<[^>]+>", " ", raw_text)
    # 줄 단위
    tokens = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    arr = pd.to_numeric(pd.Series(tokens), errors="coerce").astype(float).to_numpy()
    # 유효 숫자만
    arr = arr[np.isfinite(arr)]
    return arr

def _read_table_auto(raw_text: str) -> pd.DataFrame:
    """쉼표/공백/혼용 텍스트를 강건하게 파싱."""
    lines = [ln for ln in raw_text.splitlines() if ln.strip() and not ln.lstrip().startswith("<")]
    txt = "\n".join(lines)

    # (a) 쉼표 CSV 시도
    try:
        df = pd.read_csv(io.StringIO(txt), header=None, na_values=NA_SENTINELS,
                         engine="python", skip_blank_lines=True, on_bad_lines="skip")
    except Exception:
        df = pd.DataFrame()

    # (b) 1컬럼이면 공백/쉼표 혼용 수동 토크나이즈
    if df.shape[1] <= 1:
        rows = []
        for ln in lines:
            toks = [t for t in re.split(r"[,\s]+", ln.strip()) if t != ""]
            if toks:
                rows.append(toks)
        maxlen = max((len(r) for r in rows), default=0)
        rows = [r + [""] * (maxlen - len(r)) for r in rows]
        df = pd.DataFrame(rows)

    # (c) 숫자 캐스팅 + 센티넬 처리 + 빈열 제거
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace(NA_SENTINELS, np.nan).dropna(axis=1, how="all")
    return df


def _round_down_10min(dt_kst: datetime) -> datetime:
    m = (dt_kst.minute // 10) * 10
    return dt_kst.replace(minute=m, second=0, microsecond=0)

def _xy_from_lonlat(lon: float, lat: float) -> tuple[int, int]:
    """위경도→DFS 격자(x,y) (KMA LCC)."""
    RE=6371.00877; GRID=5.0; SLAT1=30.0; SLAT2=60.0; OLON=126.0; OLAT=38.0; XO=43; YO=136; DEGRAD=math.pi/180.0
    re=RE/GRID; sl1=SLAT1*DEGRAD; sl2=SLAT2*DEGRAD; ol=OLON*DEGRAD; oa=OLAT*DEGRAD
    sn=math.tan(math.pi*0.25+sl2*0.5)/math.tan(math.pi*0.25+sl1*0.5); sn=math.log(math.cos(sl1)/math.cos(sl2))/math.log(sn)
    sf=math.tan(math.pi*0.25+sl1*0.5); sf=(sf**sn)*math.cos(sl1)/sn
    ro=math.tan(math.pi*0.25+oa*0.5);  ro=re*sf/(ro**sn)
    ra=math.tan(math.pi*0.25+(lat)*DEGRAD*0.5); ra=re*sf/(ra**sn)
    th=lon*DEGRAD-ol
    if th>math.pi: th-=2*math.pi
    if th<-math.pi: th+=2*math.pi
    th*=sn
    x=int(math.floor(ra*math.sin(th)+XO+0.5))
    y=int(math.floor(ro-ra*math.cos(th)+YO+0.5))
    return x,y

def _detect_header_and_parse(raw_text: str) -> pd.DataFrame:
    """원문에서 헤더행을 찾아 names로 지정. 없으면 header=None. -99→NaN."""
    lines=[ln for ln in raw_text.splitlines() if ln.strip() and not ln.startswith("<")]
    header_idx=-1; names=None
    for i,ln in enumerate(lines[:50]):
        if "," in ln:
            toks=[t.strip() for t in ln.split(",")]
            if any(re.search(r"[A-Za-z]", t) for t in toks) and any(t in HEADER_HINTS for t in toks):
                header_idx=i; names=toks; break
    if header_idx>=0 and names:
        data="\n".join(lines[header_idx+1:])
        df=pd.read_csv(io.StringIO(data), header=None, names=names,
                       na_values=NA_SENTINELS, engine="python", skip_blank_lines=True)
    else:
        df=pd.read_csv(io.StringIO("\n".join(lines)), header=None,
                       na_values=NA_SENTINELS, engine="python", skip_blank_lines=True)
    df=df.dropna(axis=1, how="all")
    return df

def _parse_time_col(df: pd.DataFrame, tmfc_dt: datetime, tmef_dt: datetime) -> pd.Series:
    """시간 컬럼 자동 감지, 실패 시 tmfc~tmef 1시간 간격 생성."""
    if df.empty: return pd.Series([], dtype="datetime64[ns]")
    for c in ["TM_EF","TMEF","TM","TIME","time"]:
        if c in df.columns:
            s=pd.to_datetime(df[c].astype(str), format="%Y%m%d%H%M", errors="coerce")
            if s.notna().any(): return s.dt.tz_localize(KST) if s.dt.tz is None else s
    if {"FCST_DATE","FCST_TIME"}<=set(df.columns):
        s=pd.to_datetime(df["FCST_DATE"].astype(str)+df["FCST_TIME"].astype(str).str.zfill(4),
                         format="%Y%m%d%H%M", errors="coerce")
        if s.notna().any(): return s.dt.tz_localize(KST)
    rng=pd.date_range(tmfc_dt.replace(minute=0, second=0, microsecond=0), tmef_dt, freq="h")
    if len(rng)<len(df): rng=pd.date_range(rng[0], periods=len(df), freq="h")
    return pd.Series(rng[:len(df)])

def _filter_grid_rows(df: pd.DataFrame, x: int, y: int) -> pd.DataFrame:
    """응답 내 다양한 그리드 열 이름을 탐색해 (x,y)만 남김."""
    if df.empty: return df
    for Xc,Yc in [("X","Y"),("x","y"),("NX","NY"),("nx","ny"),("GRID_X","GRID_Y"),("grid_x","grid_y")]:
        if Xc in df.columns and Yc in df.columns:
            d=df.copy()
            d[Xc]=pd.to_numeric(d[Xc], errors="coerce")
            d[Yc]=pd.to_numeric(d[Yc], errors="coerce")
            sel=d[(d[Xc]==x)&(d[Yc]==y)]
            if not sel.empty: return sel
    return df

# ---------- headerless 열 의미 추정 ----------
def _infer_columns_headerless(df: pd.DataFrame) -> dict:
    cand={i:pd.to_numeric(df[i], errors="coerce") for i in df.columns if pd.api.types.is_numeric_dtype(df[i])}
    stats={}
    for i,s in cand.items():
        v=s.dropna()
        if len(v)==0: continue
        stats[i]=(v.min(), v.max(), v.mean(), (v.round()==v).mean(), (v>=0).mean(), v.std())
    m={}
    # SKY: int, 1~4 or 0~10
    best=(-1,None)
    for i,(mn,mx,_,ir,_,_) in stats.items():
        sc=0
        if ir>0.95:
            if 1<=mn<=4 and 1<=mx<=4: sc=3
            elif 0<=mn and mx<=10: sc=2
        if sc>best[0]: best=(sc,i)
    if best[1] is not None and best[0]>=2: m["SKY"]=best[1]
    # PTY: 0~7 int
    best=(-1,None)
    for i,(mn,mx,_,ir,nn,_) in stats.items():
        sc=2 if ir>0.95 and nn>0.99 and 0<=mn and mx<=9 else 0
        if sc>best[0]: best=(sc,i)
    if best[1] is not None and best[0]>=2: m["PTY"]=best[1]
    # REH: 0~100
    best=(-1,None)
    for i,(mn,mx,_,_,_,_) in stats.items():
        sc=2 if 0<=mn and mx<=100 else 0
        if sc>best[0]: best=(sc,i)
    if best[1] is not None and best[0]>=2: m["REH"]=best[1]
    # WSD: nonneg, float, max<=60
    best=(-1,None)
    for i,(mn,mx,_,ir,nn,_) in stats.items():
        sc=2 if nn>0.99 and mx<=60 and ir<0.98 else 0
        if sc>best[0]: best=(sc,i)
    if best[1] is not None and best[0]>=2: m["WSD"]=best[1]
    # RN1: nonneg, mean small, spikes
    best=(-1,None)
    for i,(mn,mx,mean,_,nn,std) in stats.items():
        sc=3 if nn>0.99 and mn>=0 and mean<=0.5 and mx>=1.0 else (1 if nn>0.99 and mn>=0 else 0)
        if sc>best[0]: best=(sc,i)
    if best[1] is not None and best[0]>=2: m["RN1"]=best[1]
    # TMP: -50~50
    best=(-1,None)
    for i,(mn,mx,_,_,_,_) in stats.items():
        sc=2 if -50<=mn<=10 and 10<=mx<=50 else 0
        if sc>best[0]: best=(sc,i)
    if best[1] is not None and best[0]>=2: m["TMP"]=best[1]
    return m

# ---------- SKY-only 보조 ----------
def sky_transmittance_discrete(sky_code: float) -> float:
    try: s=float(sky_code)
    except (TypeError,ValueError): return 0.45
    if np.isnan(s): return 0.45
    s=int(round(s))
    return {1:1.00, 2:0.75, 3:0.45, 4:0.25}.get(s, 0.45)

def sky_transmittance_continuous(sky_0to10: float, k: float=1.3) -> float:
    try: s=float(sky_0to10)
    except (TypeError,ValueError): return 0.45
    if np.isnan(s): return 0.45
    x=np.clip(s/10.0, 0.0, 1.0)
    return float(np.exp(-k*x))

# ---------- weather weight ----------
def _sky_bucket(val)->int:
    try: s=float(val)
    except (TypeError,ValueError): return 3
    if np.isnan(s): return 3
    if s>4.0:
        if s<=2: return 1
        if s<=5: return 2
        if s<=8: return 3
        return 4
    b=int(round(s)); return max(1,min(4,b))

def weather_factor_row(row)->float:
    if SKY_ONLY:
        v=row.get("SKY")
        try: vv=float(v)
        except (TypeError,ValueError): vv=np.nan
        if np.isnan(vv): return 0.45
        return sky_transmittance_continuous(vv) if 0.0<=vv<=10.0 else sky_transmittance_discrete(vv)

    sky_b=_sky_bucket(row.get("SKY"))
    sky_w={1:1.0, 2:0.8, 3:0.5, 4:0.25}[sky_b]
    pty=row.get("PTY",0); rn1=row.get("RN1",0)
    try: pty=float(pty); rn1=float(rn1)
    except (TypeError,ValueError): pty,rn1=0.0,0.0
    rain_w=0.6 if (pty>0 or (not np.isnan(rn1) and rn1>0)) else 1.0
    reh=row.get("REH",50); wsd=row.get("WSD",1)
    try:
        reh=50.0 if pd.isna(reh) else float(reh)
        wsd=1.0  if pd.isna(wsd) else float(wsd)
    except (TypeError,ValueError): reh,wsd=50.0,1.0
    reh_w=1.0 - max(0.0,(reh-70.0)/60.0)*0.1
    wind_w=1.0 - min(wsd,8.0)/80.0
    w=sky_w*rain_w*reh_w*wind_w
    return max(0.0, min(1.0, w))

# ---------- clear-sky ----------
def clear_sky_factor_series(times: pd.Series, lat: float, lon: float, tz_name: str)->pd.Series:
    loc=LocationInfo(latitude=lat, longitude=lon, timezone=tz_name)
    out=[]
    for t in times:
        s=sun(loc.observer, date=t, tzinfo=tz_name)
        sr=s["sunrise"].astimezone(KST); ss=s["sunset"].astimezone(KST)
        if t<sr or t>ss: out.append(0.0); continue
        day_len=(ss-sr).total_seconds()
        x=(t-sr).total_seconds()/day_len
        out.append(math.sin(math.pi*x))
    return pd.Series(out, index=times)

def estimate_pv_kwh(df: pd.DataFrame)->pd.DataFrame:
    df=df.copy()
    # 기본 컬럼 주입
    for c,v in {"TMP":np.nan,"REH":50.0,"WSD":1.0,"SKY":np.nan,"PTY":0.0,"RN1":0.0,"POP":0.0,"PCP":0.0}.items():
        if c not in df.columns: df[c]=v
    if "TMP" in df.columns and df["TMP"].isna().all() and "T1H" in df.columns:
        df["TMP"]=pd.to_numeric(df["T1H"], errors="coerce")
    # time tz 정규화
    t=pd.to_datetime(df["time"], errors="coerce")
    try:
        if t.dt.tz is None: t=t.dt.tz_localize(TZ)
        else: t=t.dt.tz_convert(TZ)
    except AttributeError:
        t=pd.to_datetime(t, errors="coerce").tz_localize(TZ)
    df["time"]=t
    # clear-sky (행 순서로 대입)
    cs=clear_sky_factor_series(df["time"], LAT, LON, TZ)
    df["clear_sky"]=cs.to_numpy()
    # weather weight & PV
    df["weather_w"]=df.apply(weather_factor_row, axis=1)
    df["pv_kwh"]=(KWP*PR*df["clear_sky"]*df["weather_w"]).clip(lower=0.0, upper=KWP)
    return df

# ---------- fetchers ----------
def fetch_vsrt_grd(tmfc: datetime, tmef: datetime, vars_csv: str, x: int, y: int)->pd.DataFrame:
    url=("https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-dfs_vsrt_grd"
         f"?tmfc={_tm(tmfc,True)}&tmef={_tm(tmef,False)}&vars={vars_csv}&x={x}&y={y}&disp=1&help=1&authKey={AUTH}")
    r=requests.get(url, timeout=60); r.raise_for_status()
    raw=r.text
    df=_detect_header_and_parse(raw).replace(NA_SENTINELS, np.nan).dropna(axis=1, how="all")
    df["time"]=_parse_time_col(df, tmfc, tmef)
    if all(isinstance(c,(int,np.integer)) for c in df.columns):
        colmap=_infer_columns_headerless(df)
        for name,idx in colmap.items():
            if name not in df.columns and idx in df.columns:
                df[name]=pd.to_numeric(df[idx], errors="coerce")
    for c in ["T1H","TMP","UUU","VVV","WSD","SKY","PTY","RN1","REH","X","Y","NX","NY","x","y","nx","ny"]:
        if c in df.columns: df[c]=pd.to_numeric(df[c], errors="coerce")
    if "T1H" in df.columns and "TMP" not in df.columns: df["TMP"]=df["T1H"]
    if "WSD" not in df.columns and {"UUU","VVV"}<=set(df.columns):
        df["WSD"]= (df["UUU"]**2 + df["VVV"]**2) ** 0.5
    df=_filter_grid_rows(df, x, y)
    _debug_dump("VSRT", url, raw, df)
    return df

def fetch_short_grd(tmfc: datetime, tmef: datetime, vars_csv: str, x: int, y: int)->pd.DataFrame:
    url=("https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-dfs_shrt_grd"
         f"?tmfc={_tm(tmfc,False)}&tmef={_tm(tmef,False)}&vars={vars_csv}&x={x}&y={y}&disp=1&help=1&authKey={AUTH}")
    r=requests.get(url, timeout=60); r.raise_for_status()
    raw=r.text
    df=_detect_header_and_parse(raw).replace(NA_SENTINELS, np.nan).dropna(axis=1, how="all")
    df["time"]=_parse_time_col(df, tmfc, tmef)
    for c in ["TMP","UUU","VVV","WSD","SKY","PTY","POP","PCP","REH","X","Y","NX","NY","x","y","nx","ny"]:
        if c in df.columns: df[c]=pd.to_numeric(df[c], errors="coerce")
    df=_filter_grid_rows(df, x, y)
    _debug_dump("SHRT", url, raw, df)
    return df

def fetch_gk2a_irradiance(hours: int, mode: str="ana", *, buffer_hours: int=3, retries: int=12) -> pd.DataFrame:
    """
    GK2A(천리안2A) 일사 가져오기 (강화판).
    - mode="ana": AI 일사(30분 간격) [권장]
    - mode="dsr": 원자료 DSR(10분)    [권한 필요]
    - buffer_hours: 현재시각 기준 안전 버퍼(기본 3h)
    - retries: 데이터 없을 때 1시간씩 과거로 후퇴 재시도 횟수(기본 12h)
    반환: time(KST), DSR(Wh/m² 동등 스케일) 1시간값
    """
    def _floor_to_ana_slot(dt_utc: datetime) -> datetime:
        m = dt_utc.minute
        if m >= 50:
            return dt_utc.replace(minute=50, second=0, microsecond=0)
        elif m >= 20:
            return dt_utc.replace(minute=20, second=0, microsecond=0)
        else:
            prev = dt_utc - timedelta(hours=1)
            return prev.replace(minute=50, second=0, microsecond=0)

    def _request_once(start_utc: datetime, end_utc: datetime) -> tuple[np.ndarray, str, str]:
        tm1 = start_utc.strftime("%Y%m%d%H%M")
        tm2 = end_utc.strftime("%Y%m%d%H%M")
        if mode == "ana":
            url = ("https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph_sun_sat_ana_txt"
                   f"?tm1={tm1}&tm2={tm2}&int=30&lat={LAT}&lon={LON}&authKey={AUTH}")
        else:
            url = ("https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph_sun_sat_txt"
                   f"?tm1={tm1}&tm2={tm2}&int=10&varn=DSR&lat={LAT}&lon={LON}&authKey={AUTH}")

        r = requests.get(url, timeout=60)
        try:
            r.raise_for_status()
        except Exception as e:
            if DEBUG:
                _debug_dump("GK2A_HTTP_FAIL", url, r.text if hasattr(r, "text") else str(e), pd.DataFrame())
            raise

        raw = r.text
        vals = _extract_numeric_tokens(raw)

        # 노이즈 제거: 음수/비정상대/좌표/타임스탬프
        vals = vals[(vals >= 0) & (vals <= 20000)]
        vals = vals[~np.isclose(vals, LAT, atol=1e-3)]
        vals = vals[~np.isclose(vals, LON, atol=1e-3)]
        vals = vals[~((vals >= 1e7) & (vals < 1e12))]

        if DEBUG:
            print(f"[gk2a] tokens={len(vals)} tm1={tm1} tm2={tm2}")
        if len(vals) == 0:
            # 실패 본문도 저장 (원인 추적)
            if DEBUG:
                _debug_dump("GK2A_EMPTY", url, raw, pd.DataFrame())
        return vals, raw, url

    now_utc = datetime.now(timezone.utc)
    base_end = _floor_to_ana_slot(now_utc - timedelta(hours=buffer_hours))

    last_raw = ""
    last_url = ""
    for back in range(retries + 1):  # 0..retries 시간 후퇴
        end_utc   = base_end - timedelta(hours=back)
        start_utc = end_utc - timedelta(hours=hours)

        vals, raw, url = _request_once(start_utc, end_utc)
        last_raw, last_url = raw, url

        if len(vals) == 0:
            # 다음 백오프 시도
            continue

        # 기대 샘플 수(30분) 계산 (요청 구간 기준)
        times_utc = pd.date_range(start=start_utc, end=end_utc, freq="30min", tz=timezone.utc)
        expected = len(times_utc)

        if len(vals) >= expected:
            vals = vals[-expected:]
        else:
            vals = np.concatenate([np.full(expected - len(vals), np.nan), vals])

        finite_vals = vals[np.isfinite(vals)]
        p95 = float(np.nanpercentile(finite_vals, 95)) if finite_vals.size else 0.0
        is_energy_kj_m2 = p95 > 2000.0  # kJ/m²로 보이면 Wh/m²로 환산

        times_kst = times_utc.tz_convert(KST)
        half = pd.DataFrame({"time": times_kst, "val": vals})

        if is_energy_kj_m2:
            half["wh_m2"] = half["val"] * (1.0/3.6)
            hourly = half.set_index("time")["wh_m2"].resample("1h").sum().reset_index()
            hourly.rename(columns={"wh_m2": "DSR"}, inplace=True)
        else:
            hourly = half.set_index("time")["val"].resample("1h").mean().reset_index()
            hourly.rename(columns={"val": "DSR"}, inplace=True)

        _debug_dump("GK2A", last_url, last_raw, hourly)
        return hourly

    # 모든 재시도 실패 시
    raise RuntimeError(
        "GK2A: 최신 생산 슬롯을 벗어나거나 일시적 오류로 데이터를 확보하지 못했습니다. "
        f"(buffer={buffer_hours}h, retried {retries}h). URL 예: {last_url}"
    )






# ---------- main pipeline ----------
def run(hours: int, source: str, use_gk2a: bool=True)->pd.DataFrame:
    if not AUTH: raise SystemExit("⚠️  .env의 KMA_HUB_KEY가 필요합니다.")
    x,y=_xy_from_lonlat(LON, LAT)
    now_kst=datetime.now(tz=KST)
    print(f"[info] grid(x,y)=({x},{y}), hours={hours}, source={source}")

    tmfc_vsrt=_round_down_10min(now_kst); tmef_vsrt=tmfc_vsrt+timedelta(hours=min(6,hours))
    vsrt_vars="T1H,UUU,VVV,WSD,SKY,PTY,RN1,REH"

    nearest=[2,5,8,11,14,17,20,23]
    base=max([h for h in nearest if h<=now_kst.hour] or [nearest[-1]])
    tmfc_shrt=now_kst.replace(hour=base, minute=0, second=0, microsecond=0)
    tmef_shrt=now_kst+timedelta(hours=hours)
    shrt_vars="TMP,UUU,VVV,WSD,SKY,PTY,POP,PCP,REH"

    df_vsrt=pd.DataFrame(); df_shrt=pd.DataFrame()
    if source in ("auto","vsrt"):
        df_vsrt=fetch_vsrt_grd(tmfc_vsrt, tmef_vsrt, vsrt_vars, x, y)
        print(f"[ok] fetched VSRT {len(df_vsrt)} rows")
    if source in ("auto","shrt") and hours>6:
        try:
            df_shrt=fetch_short_grd(tmfc_shrt, tmef_shrt, shrt_vars, x, y)
            print(f"[ok] fetched SHRT {len(df_shrt)} rows")
        except requests.HTTPError as e:
            print(f"[warn] SHRT fetch failed ({e}). Fallback to VSRT-only.")

    use_cols=["time","TMP","REH","WSD","SKY","PTY","RN1","POP","PCP"]
    if not df_vsrt.empty:
        if "T1H" in df_vsrt.columns and "TMP" not in df_vsrt.columns:
            df_vsrt["TMP"]=pd.to_numeric(df_vsrt["T1H"], errors="coerce")
        df_vsrt=df_vsrt[[c for c in use_cols if c in df_vsrt.columns]].copy()
    if not df_shrt.empty:
        df_shrt=df_shrt[[c for c in use_cols if c in df_shrt.columns]].copy()

    df_all=pd.concat([df_vsrt, df_shrt], ignore_index=True)
    if df_all.empty: raise SystemExit("❌ 수집된 예보가 없습니다.")
    df_all=df_all.sort_values("time").drop_duplicates(subset=["time"], keep="first").reset_index(drop=True)

    start=now_kst.replace(minute=0, second=0, microsecond=0); end=now_kst+timedelta(hours=hours)
    df_all=df_all[(df_all["time"]>=start)&(df_all["time"]<=end)]
    for c in ["TMP","REH","WSD","SKY","PTY","RN1","POP","PCP"]:
        if c in df_all.columns: df_all[c]=pd.to_numeric(df_all[c], errors="coerce")

    out=estimate_pv_kwh(df_all)

    if use_gk2a:
        # 승인된 AI 일사 먼저 시도, 실패하면 원자료 DSR 시도
        try:
            dsr=fetch_gk2a_irradiance(hours, mode="ana", buffer_hours=GK2A_BUFFER, retries=GK2A_RETRIES)
        except Exception as e:
            print(f"[warn] GK2A ANA failed: {e}. Trying DSR...")
            try:
                dsr=fetch_gk2a_irradiance(hours, mode="dsr", buffer_hours=GK2A_BUFFER, retries=GK2A_RETRIES)
            except Exception as e2:
                print(f"[warn] GK2A DSR failed: {e2}")
                dsr=None
        if dsr is not None:
            out=out.merge(dsr, on="time", how="left")
            if "DSR" in out.columns and out["DSR"].notna().any():
                out["pv_kwh_dsr"]=KWP*PR*(out["DSR"]/1000.0)
                out.loc[out["clear_sky"]<=0, "pv_kwh_dsr"]=0.0
                out["pv_kwh"]=out["pv_kwh_dsr"].combine_first(out["pv_kwh"])
                print(f"[ok] GK2A applied to {out['pv_kwh_dsr'].notna().sum()} hours")

    cols=["time","clear_sky","weather_w","pv_kwh","DSR","pv_kwh_dsr","TMP","REH","WSD","SKY","PTY","RN1","POP","PCP"]
    for c in cols:
        if c not in out.columns: out[c]=np.nan if c in ["DSR","pv_kwh_dsr","TMP","SKY"] else 0.0
    out=out[cols]
    return out

# ---------- CLI ----------
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--gk2a-buffer", type=int, default=3, help="GK2A 안전 버퍼(시간). 기본 3h")
    ap.add_argument("--gk2a-retries", type=int, default=12, help="GK2A 백오프 재시도(시간). 기본 12h")
    
    ap.add_argument("--hours", type=int, default=6, help="예측 시간(0–48 권장)")
    ap.add_argument("--source", type=str, default="auto", choices=["auto","vsrt","shrt"])
    ap.add_argument("--debug", action="store_true", help="원시 응답/컬럼 덤프 저장")
    ap.add_argument("--no-gk2a", action="store_true", help="GK2A 일사 비활성화")
    ap.add_argument("--sky-only", action="store_true", help="흐림(SKY)만으로 감쇠 계산")
    args=ap.parse_args()
    DEBUG=args.debug
    SKY_ONLY = args.sky_only
    GK2A_BUFFER = args.gk2a_buffer
    GK2A_RETRIES = args.gk2a_retries

    df=run(args.hours, args.source, use_gk2a=(not args.no_gk2a))
    pd.set_option("display.max_columns", 50)
    print(df.to_string(index=False))
