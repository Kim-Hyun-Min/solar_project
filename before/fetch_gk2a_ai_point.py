# fetch_gk2a_ai_point.py
import os, sys, argparse, time, json, re
from datetime import datetime, timedelta, timezone
import logging
import pandas as pd
import requests

# .env 로딩 (선택)
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

KST = timezone(timedelta(hours=9))

def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

def require_env(name: str) -> str:
    v = os.getenv(name, "").strip()
    if not v:
        logging.error(f"[환경변수 누락] {name} 이(가) 비어있습니다. .env를 확인하세요.")
        sys.exit(1)
    return v

def to_utc_str(dt: datetime) -> str:
    """yyyymmddhhmm (UTC)"""
    return dt.astimezone(timezone.utc).strftime("%Y%m%d%H%M")

def round_to_interval(dt: datetime, minutes: int) -> datetime:
    """분 단위를 minutes(10/30)로 내림 정렬"""
    m = (dt.minute // minutes) * minutes
    return dt.replace(minute=m, second=0, microsecond=0)

def request_once(url: str, params: dict, timeout: int = 25) -> requests.Response:
    r = requests.get(url, params=params, timeout=timeout)
    return r

def parse_response_to_df(r: requests.Response) -> pd.DataFrame:
    import csv, io, re
    ctype = r.headers.get("Content-Type", "").lower()
    text = r.text

    # 1) JSON 우선 파싱
    try:
        j = r.json()
        if isinstance(j, dict) and "data" in j and isinstance(j["data"], list):
            return pd.json_normalize(j["data"])
        elif isinstance(j, list):
            return pd.json_normalize(j)
    except Exception:
        pass  # 텍스트 포맷으로 이어감

    # 2) 텍스트 포맷(쉼표/공백/파이프 등) 일반화 파싱
    # - 라인별 토큰 개수가 다르면 가장 긴 개수(maxlen)에 맞춰 패딩
    # - 헤더 추정: 첫 줄이 전부 숫자/기호가 아니고 영문/한글이 섞이면 헤더로 간주
    raw_lines = [ln for ln in text.splitlines() if ln.strip()]
    if not raw_lines:
        return pd.DataFrame()

    # 구분자 추정: 콤마 우선, 아니면 파이프, 아니면 공백
    def split_line(ln: str):
        if "," in ln:
            return [t.strip() for t in ln.split(",")]
        if "|" in ln:
            return [t.strip() for t in ln.split("|")]
        return re.split(r"\s+", ln.strip())

    first_tokens = split_line(raw_lines[0])
    header_is_textual = all(bool(re.search(r"[A-Za-z가-힣_]", t)) for t in first_tokens)

    data_lines = raw_lines[1:] if header_is_textual else raw_lines
    rows = [split_line(ln) for ln in data_lines]

    if not rows:
        # 헤더만 있고 데이터가 없는 경우
        return pd.DataFrame(columns=first_tokens if header_is_textual else None)

    maxlen = max(len(rw) for rw in rows)
    # 패딩(짧은 행 뒤에 빈 문자열 추가)
    norm_rows = [rw + [""] * (maxlen - len(rw)) for rw in rows]

    if header_is_textual and len(first_tokens) == maxlen:
        cols = first_tokens
    else:
        cols = [f"col{i+1}" for i in range(maxlen)]

    df = pd.DataFrame(norm_rows, columns=cols)

    # ---- 시간 컬럼 정규화 (tm로 맞춤) ----
    # 후보 탐색: 명시적 이름 또는 12자리 숫자(yyyymmddhhmm) 패턴 열
    time_col = None
    name_candidates = [c for c in df.columns if c.lower() in ("tm","time","datetime","dt","tm_utc")]
    if name_candidates:
        time_col = name_candidates[0]
    else:
        # 첫 번째로 12자리 숫자만으로 구성된 컬럼을 시간으로 추정
        for c in df.columns:
            sample = str(df[c].iloc[0]).strip()
            if re.fullmatch(r"\d{12}", sample or ""):
                time_col = c
                break

    def parse_tm_val(s: str):
        s = (s or "").strip()
        for fmt in ("%Y%m%d%H%M", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M", "%Y%m%d%H%M%S"):
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            except Exception:
                pass
        return pd.NaT

    if time_col:
        df.rename(columns={time_col: "tm"}, inplace=True)
        df["tm"] = df["tm"].apply(parse_tm_val)
        df.sort_values("tm", inplace=True, ignore_index=True)

    # 숫자형 변환 시도(시간 제외)
    for c in df.columns:
        if c != "tm":
            df[c] = pd.to_numeric(df[c], errors="ignore")

    return df


def nan_report(df: pd.DataFrame, time_col_guess=("tm","time","datetime","dt","tm_utc")) -> dict:
    if df.empty:
        return {"empty": True}
    rep = {}
    rep["null_percent"] = (df.isna().sum() / len(df) * 100).round(2).to_dict()

    # 연속 결측 블록(모든 수치열 동시 NaN)
    tcol = None
    for c in time_col_guess:
        if c in df.columns:
            tcol = c
            break
    num_cols = [c for c in df.columns if c != tcol and pd.api.types.is_numeric_dtype(df[c])]
    if num_cols:
        all_nan = df[num_cols].isna().all(axis=1)
        blocks, in_blk, s = [], False, None
        for i, v in enumerate(all_nan.tolist()):
            if v and not in_blk:
                in_blk, s = True, i
            elif not v and in_blk:
                in_blk = False
                blocks.append((s, i-1))
        if in_blk:
            blocks.append((s, len(df)-1))
        blk_time = []
        for s,e in blocks:
            s_t = df.loc[s, tcol] if tcol in df.columns else s
            e_t = df.loc[e, tcol] if tcol in df.columns else e
            blk_time.append({"start": str(s_t), "end": str(e_t), "length": e-s+1})
        rep["all_numeric_nan_blocks"] = blk_time
    return rep

def save_outputs(df: pd.DataFrame, out_path: str, save_parquet: bool):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    logging.info(f"[저장] CSV: {out_path}")
    if save_parquet:
        df.to_parquet(os.path.splitext(out_path)[0] + ".parquet", index=False)
        logging.info(f"[저장] Parquet: {os.path.splitext(out_path)[0] + '.parquet'}")

def main():
    setup_logger()
    p = argparse.ArgumentParser(description="GK2A AI 일사량(지점) 재수집")
    # 기본은 '최근 N시간(KST)' 구간
    p.add_argument("--hours", type=int, default=24, help="과거 몇 시간(KST 기준)부터 현재까지")
    p.add_argument("--int", dest="interval", type=int, default=30, choices=[10,30], help="자료 간격(분)")
    p.add_argument("--lat", type=float, required=True, help="위도")
    p.add_argument("--lon", type=float, required=True, help="경도")
    p.add_argument("--area", type=str, default="", help="행정구역 코드(선택)")
    p.add_argument("--out", type=str, default="out/gk2a_ai_point.csv")
    p.add_argument("--parquet", action="store_true")
    # 기관 포털의 '요청 URL'을 그대로 넣을 수 있도록 --url 제공
    p.add_argument(
        "--url",
        type=str,
        default="https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph_sun_sat_txt",
        help="요청 URL(기관 포털의 요청 URL과 동일하게 설정)",
    )
    args = p.parse_args()

    api_key = require_env("KMA_API_KEY")

    # 시간 구간(KST→UTC), 기관 규격에 맞춰 분 단위 내림 정렬
    now_kst = datetime.now(KST)
    end_kst = round_to_interval(now_kst, args.interval)
    start_kst = end_kst - timedelta(hours=args.hours)

    tm1 = to_utc_str(start_kst)
    tm2 = to_utc_str(end_kst)

    if tm1 >= tm2:
        logging.error(f"[시간오류] tm1({tm1}) < tm2({tm2}) 여야 합니다.")
        sys.exit(1)

    # 기관별 파라미터 이름 그대로 사용
    # ※ varn=DSR(일사량) – 포털 가이드에 맞춰 필요시 다른 변수코드로 교체
    params = {
        "tm1": tm1,
        "tm2": tm2,
        "int": args.interval,
        "varn": "DSR",
        "lat": args.lat,
        "lon": args.lon,
        "authKey": api_key,
    }
    if args.area:
        params["area"] = args.area

    logging.info(f"[요청] {args.url}")
    logging.info(f"[파라미터] {params}")

    # 호출
    try:
        r = request_once(args.url, params=params, timeout=25)
    except requests.RequestException as e:
        logging.error(f"[네트워크 오류] {e}")
        sys.exit(2)

    if r.status_code == 403:
        logging.error("[403] 인증 실패. authKey 또는 API 사용 권한/슬롯(UTC 시간대) 확인이 필요합니다.")
        sys.exit(3)
    if r.status_code != 200:
        logging.error(f"[HTTP {r.status_code}] {r.text[:200]}")
        sys.exit(3)

    # 파싱
    df = parse_response_to_df(r)
    if df.empty:
        logging.error("[파싱 실패] 응답을 표 형태로 변환하지 못했습니다. (URL/varn/응답 포맷 확인)")
        # 진단용 원문 저장
        raw_path = os.path.splitext(args.out)[0] + "_raw.txt"
        os.makedirs(os.path.dirname(raw_path) or ".", exist_ok=True)
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(r.text)
        logging.info(f"[원문 저장] {raw_path}")
        sys.exit(4)

    # 시간 컬럼 표준화(있으면 tm로 맞춤)
    time_col = None
    for c in ("tm","time","datetime","dt","tm_utc"):
        if c in df.columns:
            time_col = c
            break
    if time_col:
        df = df.rename(columns={time_col: "tm"})
        time_col = "tm"

    # 결측 리포트
    report = nan_report(df, time_col_guess=("tm","time","datetime","dt","tm_utc"))
    rep_path = os.path.splitext(args.out)[0] + "_nan_report.json"

    # 디렉토리 자동 생성 추가
    os.makedirs(os.path.dirname(rep_path) or ".", exist_ok=True)

    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logging.info(f"[저장] 결측 리포트: {rep_path}")


    # 저장
    save_outputs(df, args.out, args.parquet)

if __name__ == "__main__":
    main()
