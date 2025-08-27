# fetch_gk2a_bulk.py
import os, sys, json, argparse, time, re
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests

KST = timezone(timedelta(hours=9))

def to_utc_str(dt): return dt.astimezone(timezone.utc).strftime("%Y%m%d%H%M")
def round_to_interval(dt, minutes): return dt.replace(minute=(dt.minute//minutes)*minutes, second=0, microsecond=0)

def _find_header_index_from_text_lines(lines):
    # 'TMFC' 문자열이 들어간 첫 라인을 헤더로 간주
    for i, ln in enumerate(lines):
        if "TMFC" in ln.upper():
            return i
    return None

def _make_unique_cols(cols):
    seen = {}
    out = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            out.append(f"{c}.{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    return out

def _parse_tmfc_to_utc_dt(val: str):
    # '2,03E+11' → float → int → 12자리 → yyyymmddhhmm
    if val is None:
        return pd.NaT
    s = str(val).strip().replace(",", ".")
    # 이미 12자리 숫자면 그대로
    if s.isdigit() and len(s) in (12, 14):
        fmt = "%Y%m%d%H%M" if len(s) == 12 else "%Y%m%d%H%M%S"
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except Exception:
            return pd.NaT
    try:
        v = int(round(float(s)))
        s12 = f"{v:012d}"
        return datetime.strptime(s12, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    except Exception:
        return pd.NaT

def parse_response_to_df(r: requests.Response) -> pd.DataFrame:
    """GK2A 텍스트/CSV 응답을 robust하게 DataFrame으로 변환"""
    # 1) JSON 먼저 시도
    try:
        j = r.json()
        if isinstance(j, dict) and isinstance(j.get("data"), list):
            return pd.json_normalize(j["data"])
        if isinstance(j, list):
            return pd.json_normalize(j)
    except Exception:
        pass

    # 2) 텍스트 파싱 (구분선/헤더 탐색)
    text = r.text
    lines = [ln for ln in text.splitlines() if ln.strip()]  # 공백 라인 제거
    if not lines:
        return pd.DataFrame()

    # 구분선(====) 라인 제거
    lines = [ln for ln in lines if not re.fullmatch(r"=+", ln.strip())]

    hidx = _find_header_index_from_text_lines(lines)
    if hidx is None:
        # 일반적 CSV/공백 파서로 fallback
        def split(ln):
            if "," in ln:
                return [t.strip() for t in ln.split(",")]
            if "|" in ln:
                return [t.strip() for t in ln.split("|")]
            return re.split(r"\s+", ln.strip())
        head = split(lines[0])
        header_is_text = any(re.search(r"[A-Za-z가-힣_]", t) for t in head)
        rows = [split(ln) for ln in (lines[1:] if header_is_text else lines)]
        if not rows:
            return pd.DataFrame()
        maxlen = max(len(rw) for rw in rows)
        rows = [rw + [""]*(maxlen-len(rw)) for rw in rows]
        cols = head if (header_is_text and len(head)==maxlen) else [f"col{i+1}" for i in range(maxlen)]
        df = pd.DataFrame(rows, columns=cols)
    else:
        # 헤더 지정 파싱 (TMFC 포함 행이 헤더)
        header = lines[hidx]
        data_lines = lines[hidx+1:]
        # 구분자 추정: 콤마 > 파이프 > 공백
        if "," in header:
            splitter = lambda ln: [t.strip() for t in ln.split(",")]
        elif "|" in header:
            splitter = lambda ln: [t.strip() for t in ln.split("|")]
        else:
            splitter = lambda ln: re.split(r"\s+", ln.strip())
        cols = _make_unique_cols(splitter(header))
        rows = [splitter(ln) for ln in data_lines if ln.strip()]
        if not rows:
            return pd.DataFrame(columns=cols)
        maxlen = max(len(rw) for rw in rows)
        rows = [rw + [""]*(maxlen-len(rw)) for rw in rows]
        if len(cols) != maxlen:
            cols = [f"col{i+1}" for i in range(maxlen)]
        df = pd.DataFrame(rows, columns=cols)

    # 3) TMFC → tm(UTC)
    tmfc_cols = [c for c in df.columns if c.upper().startswith("TMFC")]
    if tmfc_cols:
        tmfc_col = tmfc_cols[0]
        df["tm"] = df[tmfc_col].apply(_parse_tmfc_to_utc_dt)

    # 4) 수치형 일반화(콤마→점) + coerce
    for c in df.columns:
        if c != "tm":
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "."), errors="coerce")

    # 5) DSR 선택
    if "DSR" not in df.columns:
        # 숫자형 컬럼들 중 DSR 유력 후보 (tm 제외)
        num_cols = [c for c in df.columns if c != "tm" and pd.api.types.is_numeric_dtype(df[c])]
        if num_cols:
            df["DSR"] = pd.to_numeric(df[num_cols[0]], errors="coerce")

    # 6) 최종 정리
    if "tm" in df.columns:
        df = df.dropna(subset=["tm"]).sort_values("tm").reset_index(drop=True)
    return df


def fetch_day(url, api_key, lat, lon, interval, day_kst, debug_dir=None):
    """
    하루(00:00~24:00 KST)를 '최대 24개 시점' 제한에 맞게 자동 분할 호출.
    interval: 10/30/60(분)
    """
    start = day_kst.replace(hour=0, minute=0, second=0, microsecond=0)
    end   = start + timedelta(days=1)

    # 24개 제한 → 한 청크에 담을 수 있는 시간(시간 단위)
    # 청크시간 = 24 * (interval / 60)
    chunk_hours = max(1, int(24 * (interval / 60.0)))  # 10분→4h, 30분→12h, 60분→24h
    # 혹시 24개를 넘지 않도록 보수적으로 -1h 여유를 줘도 됨
    # chunk_hours = max(1, int(24 * (interval / 60.0)) - 1)

    def call_once(tm1_utc, tm2_utc, tag="varn"):
        params = {
            "tm1": tm1_utc, "tm2": tm2_utc,
            "int": interval,
            "lat": lat, "lon": lon,
            "authKey": api_key
        }
        if tag == "varn":
            params["varn"] = "DSR"
        else:
            params["VAR"]  = "DSR"

        r = requests.get(url, params=params, timeout=25)
        return r, tag

    def parse_or_debug(r, tag, when_label):
        df = parse_response_to_df(r)
        # 에러 본문/빈 응답 디버그 저장
        if (r.status_code != 200) or df.empty or ("tm" not in df.columns):
            if debug_dir:
                os.makedirs(debug_dir, exist_ok=True)
                with open(os.path.join(debug_dir, f"raw_{when_label}_{tag}.txt"), "w", encoding="utf-8") as f:
                    f.write(r.text)
            return pd.DataFrame()
        # DSR 보정
        if "DSR" not in df.columns:
            num_cols = [c for c in df.columns if c != "tm" and pd.api.types.is_numeric_dtype(df[c])]
            if num_cols:
                df["DSR"] = pd.to_numeric(df[num_cols[0]], errors="coerce")
            else:
                if debug_dir:
                    df.to_csv(os.path.join(debug_dir, f"bad_{when_label}_{tag}.csv"), index=False, encoding="utf-8")
                return pd.DataFrame()
        return df[["tm", "DSR"]].dropna(subset=["tm", "DSR"])

    pieces = []
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(hours=chunk_hours), end)

        # KST → UTC 문자열
        tm1_utc = to_utc_str(cur)
        tm2_utc = to_utc_str(nxt - timedelta(minutes=interval))
        when_label = f"{day_kst.date()}_{cur.hour:02d}-{nxt.hour:02d}"

        # 1차: varn
        r1, tag1 = call_once(tm1_utc, tm2_utc, tag="varn")
        df1 = parse_or_debug(r1, tag1, when_label)

        if df1.empty:
            # 2차: VAR
            r2, tag2 = call_once(tm1_utc, tm2_utc, tag="VAR")
            df2 = parse_or_debug(r2, tag2, when_label)
            if not df2.empty:
                pieces.append(df2)
        else:
            pieces.append(df1)

        cur = nxt
        time.sleep(0.2)  # API 예의상 소폭 딜레이

    if not pieces:
        return pd.DataFrame()

    out = pd.concat(pieces, ignore_index=True).drop_duplicates(subset=["tm"]).sort_values("tm")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug_dir", type=str, default=None, help="원문/실패 df 저장 폴더")
    ap.add_argument("--days", type=int, default=30, help="가져올 지난 일수(KST 기준)")
    ap.add_argument("--int", dest="interval", type=int, default=30, choices=[10,30])
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--out", type=str, default=r"D:\data\gk2a_bulk.csv")
    ap.add_argument("--url", type=str, default="https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph_sun_sat_txt")
    ap.add_argument("--api_key_env", type=str, default="KMA_API_KEY")
    args = ap.parse_args()

    api_key = os.getenv(args.api_key_env, "").strip()
    if not api_key:
        print(f"[error] 환경변수 {args.api_key_env} 가 비었습니다(.env 확인)."); sys.exit(1)

    all_df = []
    today_kst = datetime.now(KST)
    for d in range(args.days):
        day = (today_kst - timedelta(days=d)).date()
        day_kst = datetime(day.year, day.month, day.day, tzinfo=KST)
        print(f"[fetch] {day} ...")
        try:
            # ✅ debug_dir을 fetch_day에 전달
            df = fetch_day(
                args.url,
                api_key,
                args.lat,
                args.lon,
                args.interval,
                day_kst,
                debug_dir=args.debug_dir
            )
            if not df.empty:
                all_df.append(df)
        except Exception as e:
            print(f"[warn] {day} fetch error: {e}")

        time.sleep(0.3)  # 예의상 약간의 간격

    if not all_df:
        print("[error] 수집 결과가 비었습니다."); sys.exit(2)

    out = pd.concat(all_df, ignore_index=True).drop_duplicates(subset=["tm"]).sort_values("tm")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8")
    print(f"[OK] saved: {args.out} (rows={len(out)})")


if __name__ == "__main__":
    main()

