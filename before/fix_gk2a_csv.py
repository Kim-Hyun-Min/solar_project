# fix_gk2a_csv.py
import os, glob, argparse
import numpy as np
import pandas as pd
from datetime import datetime, timezone

def find_header_index(df: pd.DataFrame) -> int:
    """행들 중 'TMFC'가 들어있는 첫 행을 헤더로 간주"""
    hits = df.apply(lambda r: r.astype(str).str.contains(r"\bTMFC\b", case=False, na=False)).any(axis=1)
    idxs = np.where(hits.values)[0]
    if len(idxs)==0:
        raise RuntimeError("헤더(TMFC)가 있는 행을 찾지 못했습니다.")
    return int(idxs[0])

def parse_tmfc_to_dt_utc(s: str):
    """'2,03E+11' 같은 값을 12자리 yyyymmddhhmm로 복원해 UTC datetime으로 변환"""
    if s is None or str(s).strip()=="":
        return pd.NaT
    t = str(s).strip().replace(",", ".")  # 유럽식 소수점 → 점
    try:
        # float → 반올림 정수 → 12자리 제로패딩
        v = int(round(float(t)))
        s12 = f"{v:012d}"
        return pd.to_datetime(s12, format="%Y%m%d%H%M", utc=True)
    except Exception:
        # 혹시 이미 12자리 문자열이면 그대로 파싱
        if t.isdigit() and len(t)==12:
            return pd.to_datetime(t, format="%Y%m%d%H%M", utc=True)
        return pd.NaT

def clean_one(path: str) -> pd.DataFrame:
    import numpy as np
    import pandas as pd

    # 1) 헤더 없이 읽고 구분선 제거
    raw = pd.read_csv(path, header=None, dtype=str, na_filter=False)
    sep_row = raw.apply(lambda r: r.astype(str).str.fullmatch(r"=+").any(), axis=1)
    raw = raw[~sep_row].reset_index(drop=True)

    # 2) 헤더 행 찾기
    hidx = find_header_index(raw)
    header = [str(x).strip() for x in raw.iloc[hidx].tolist()]
    data = raw.iloc[hidx+1:].reset_index(drop=True)

    # 3) 중복 컬럼명 고유화
    def make_unique(cols):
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
    data.columns = make_unique(header)

    # 4) 첫 번째 열 기준으로 구분선 같은 행 제거
    firstcol_series = data.iloc[:, 0].astype(str)
    mask_is_sep = firstcol_series.str.contains(r"^=+", regex=True, na=False)
    data = data[~mask_is_sep].copy()

    # 5) TMFC → tm(UTC)
    tmfc_candidates = [c for c in data.columns if c.startswith("TMFC")]
    if not tmfc_candidates:
        raise RuntimeError("헤더에 TMFC 컬럼이 없습니다.")
    tmfc_col = tmfc_candidates[0]
    data["tm"] = data[tmfc_col].apply(parse_tmfc_to_dt_utc)

    # 6) DSR: 'DSR'이 있으면 사용, 없으면 'TMFC','tm'을 제외한 **첫 번째 열(위치)** 사용
    if any(c.startswith("DSR") for c in data.columns):
        dsr_col = [c for c in data.columns if c.startswith("DSR")][0]
        dsr_series = data[dsr_col].astype(str)
    else:
        cand_idx = next(i for i, c in enumerate(data.columns) if c not in (tmfc_col, "tm"))
        dsr_series = data.iloc[:, cand_idx].astype(str)
    # 유럽식 소수점 처리
    data["DSR"] = pd.to_numeric(dsr_series.str.replace(",", "."), errors="coerce")

    # 7) LAT/LON 정리(있으면)
    for base in ("LAT","LON"):
        latlon_cols = [c for c in data.columns if c.startswith(base)]
        if latlon_cols:
            c = latlon_cols[0]
            data[base] = pd.to_numeric(data[c].astype(str).str.replace(",", "."), errors="coerce")

    # 8) 최종 정리
    out_cols = ["tm","DSR"] + [c for c in ("LAT","LON") if c in data.columns]
    out = data[out_cols].dropna(subset=["tm"]).sort_values("tm").reset_index(drop=True)
    return out



def main():
    ap = argparse.ArgumentParser(description="GK2A 지점 CSV 정리(헤더/과학표기/소수점 콤마 처리)")
    ap.add_argument("--csv", required=True, help=r'입력 CSV 글롭 예: "D:\data\gk2a_ai_*.csv"')
    ap.add_argument("--outdir", required=True, help=r'정리 결과 저장 폴더 예: "D:\data\cleaned"')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    paths = sorted(glob.glob(args.csv))
    if not paths:
        raise SystemExit(f"입력 CSV를 찾지 못했습니다: {args.csv}")

    for p in paths:
        df = clean_one(p)
        out = os.path.join(args.outdir, os.path.basename(p).replace(".csv", "_clean.csv"))
        df.to_csv(out, index=False, encoding="utf-8")
        print(f"[OK] {os.path.basename(p)} → {out} (rows={len(df)})")

if __name__ == "__main__":
    main()
