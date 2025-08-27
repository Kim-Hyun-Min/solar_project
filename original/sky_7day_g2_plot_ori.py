# -*- coding: utf-8 -*-
# 최근 7일 PV Power (kW) — Clear vs Full (운량+온도+습도+소일링+강수)

import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import timezone, timedelta

# ===== 설정 =====
CSV_PATH = r"D:\data\sky_30day.csv"
OUTDIR   = "pv_simple"
KST = timezone(timedelta(hours=9))
LAT, LON = 35.1511, 126.8902
CAPACITY_KW, PR = 3.0, 0.75

# 운량·보정 파라미터
ATTEN_MODEL = "table"   # "table" or "linear"
ATTEN_K = 0.9
NOCT_C = 45.0
TEMP_COEFF_PCT_PER_C = -0.4  # [%/°C]
SOILING_PCT_PER_DAY = 0.15   # [%/day], 최대 20%, 비오면 리셋
HUMIDITY_PENALTY_PCT = 3.0   # REH≥90% 시 벌점(%)
RAIN_RUNNING_PENALTY = 0.85  # 강수 중 벌점


# ===== 한글 폰트 세팅 =====
def _setup_korean_font():
    candidates = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]
    for name in candidates:
        try:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False
    
# ===== 유틸 =====
def parse_sky_to_cloudfrac(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().upper()
    table = {"DB01":0.0,"00":0.0,"DB02":0.3,"01":0.3,"DB03":0.6,"02":0.6,"DB04":0.9,"03":0.9}
    if s in table: return table[s]
    try:
        x = float(s)
        if x in (1,3,4):      return {1:0.1, 3:0.6, 4:0.9}[int(x)]
        if 0 <= x <= 1:       return x
        if 1 < x <= 10:       return min(max(x/10.0, 0.0), 1.0)
        if 0 <= x <= 100:     return min(max(x/100.0, 0.0), 1.0)
    except: pass
    return np.nan

def cloudfrac_to_multiplier(cf, mode="table", k=0.9):
    if np.isnan(cf): return np.nan
    if mode == "linear":
        return float(np.clip(1.0 - k*cf, 0.05, 1.0))
    if cf <= 0.15: return 0.95
    if cf <= 0.35: return 0.80
    if cf <= 0.70: return 0.55
    return 0.22

def solar_elevation_kst(dt_kst, lat, lon):
    dt_utc = dt_kst.tz_convert("UTC")
    n = dt_utc.timetuple().tm_yday
    frac = dt_utc.hour + dt_utc.minute/60
    gamma = 2*math.pi/365 * (n-1 + (frac-12)/24)
    decl = (0.006918 - 0.399912*math.cos(gamma) + 0.070257*math.sin(gamma)
           -0.006758*math.cos(2*gamma) + 0.000907*math.sin(2*gamma)
           -0.002697*math.cos(3*gamma) + 0.00148*math.sin(3*gamma))
    eqtime = (229.18 * (0.000075 + 0.001868*math.cos(gamma)
             - 0.032077*math.sin(gamma) - 0.014615*math.cos(2*gamma)
             - 0.040849*math.sin(2*gamma)))
    time_offset = eqtime + 4*lon
    tst = frac*60 + time_offset
    ha = math.radians((tst/4) - 180)
    latr = math.radians(lat)
    elev = math.degrees(math.asin(
        math.sin(latr)*math.sin(decl) + math.cos(latr)*math.cos(decl)*math.cos(ha)
    ))
    return elev

def shape_clear_sky(dt_kst, lat, lon):
    elev = solar_elevation_kst(dt_kst, lat, lon)
    return max(0.0, math.sin(math.radians(max(0.0, elev))))

def temp_coeff_multiplier(t_cell_c):
    if t_cell_c is None or np.isnan(t_cell_c): return 1.0
    return float(1.0 + (TEMP_COEFF_PCT_PER_C/100.0) * (t_cell_c - 25.0))

def estimate_tcell_from_poa(poa_wm2, temp_air_c, wind_ms):
    if poa_wm2 <= 0:
        return float(temp_air_c if not np.isnan(temp_air_c) else 25.0)
    ta = temp_air_c if not np.isnan(temp_air_c) else 20.0
    v  = wind_ms if not np.isnan(wind_ms) else 1.0
    base = ta + (NOCT_C - 20.0)/800.0 * poa_wm2
    cool = max(0.6, 1.0 - 0.06 * max(0.0, v - 1.0))
    return float(base * cool + (1.0 - cool) * ta)

def humidity_penalty_multiplier(reh_pct):
    if reh_pct is None or np.isnan(reh_pct): return 1.0
    return 1.0 - (HUMIDITY_PENALTY_PCT/100.0) if reh_pct >= 90 else 1.0

def rainfall_cleaning_soiling_multiplier(pcp_mm_series: pd.Series):
    m = []
    days_since_rain = 0.0
    last_ts = None
    for ts, p in pcp_mm_series.items():
        if last_ts is None: last_ts = ts
        dt_days = (ts - last_ts).total_seconds() / (3600*24.0)
        last_ts = ts
        if p is not None and not np.isnan(p) and p > 0:
            days_since_rain = 0.0
        else:
            days_since_rain += max(0.0, dt_days)
        loss = min(0.20, days_since_rain * (SOILING_PCT_PER_DAY/100.0))
        m.append(1.0 - loss)
    return np.array(m, dtype=float)

def ptype_rain_penalty_multiplier(pty):
    try:
        v = float(pty)
    except:
        return 1.0
    return RAIN_RUNNING_PENALTY if v in (1,2,3,5,6,7) else 1.0

# ===== 메인 =====
def main():
    _setup_korean_font()
    os.makedirs(OUTDIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        print(f"[ERROR] CSV 없음: {CSV_PATH}")
        return
    os.makedirs(OUTDIR, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    df["dt_kst"] = pd.to_datetime(df["tmef"], format="%Y%m%d%H").dt.tz_localize(KST)

    df["cloud_frac"] = df["SKY"].apply(parse_sky_to_cloudfrac).interpolate().bfill().ffill().fillna(0.6)
    df["clear_shape"] = [shape_clear_sky(t, LAT, LON) for t in df["dt_kst"]]
    df["m_cloud"] = df["cloud_frac"].apply(lambda x: cloudfrac_to_multiplier(x, ATTEN_MODEL, ATTEN_K))

    for col in ["TMP","REH","WSD","PCP","PTY"]:
        if col not in df.columns:
            df[col] = np.nan

    poa_cloud = 1000.0 * df["clear_shape"].astype(float) * df["m_cloud"].astype(float)
    tcell = [estimate_tcell_from_poa(poa, ta, ws) for poa, ta, ws in zip(poa_cloud, df["TMP"], df["WSD"])]
    df["m_temp"] = np.array([temp_coeff_multiplier(tc) for tc in tcell], dtype=float)
    df["m_humid"] = df["REH"].apply(humidity_penalty_multiplier)

    idx = pd.to_datetime(df["dt_kst"])
    df["m_soil"] = rainfall_cleaning_soiling_multiplier(pd.Series(df["PCP"].values, index=idx))
    df["m_rain"] = df["PTY"].apply(ptype_rain_penalty_multiplier)

    # 발전량
    df["pv_clear_kw"] = CAPACITY_KW * PR * df["clear_shape"]
    df["pv_full_kw"]  = df["pv_clear_kw"] * df["m_cloud"] * df["m_temp"] * df["m_humid"] * df["m_soil"] * df["m_rain"]

    # 최근 7일
    last = df["dt_kst"].max()
    week_start = last - pd.Timedelta(days=7)
    df7 = df[df["dt_kst"] >= week_start]

    # 평균 보정계수 출력
    avg_factor = (df7["pv_full_kw"].sum() / df7["pv_clear_kw"].sum()) if df7["pv_clear_kw"].sum()>0 else np.nan
    print(f"[INFO] 최근 7일 평균 보정계수 = {avg_factor:.2f} (Clear 대비 {avg_factor*100:.1f}%)")

    # 그래프
    plt.figure(figsize=(14,6))
    plt.plot(df7["dt_kst"], df7["pv_clear_kw"], label="Clear Sky (이론)", linewidth=2, linestyle="--")
    plt.plot(df7["dt_kst"], df7["pv_full_kw"],  label="Full (정밀 보정)", linewidth=2)
    plt.title("PV Power (최근 7일) — Clear vs Full")
    plt.xlabel("KST Time"); plt.ylabel("Power (kW)")
    plt.grid(True, alpha=0.3); plt.legend()
    out_path = os.path.join(OUTDIR, "pv_power_last7days_clear_vs_full.png")
    plt.tight_layout(); plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"[OK] 그래프 저장: {out_path}")
    
    # ===== CSV 저장 =====
    out_csv = os.path.join(OUTDIR, "pv_power_last7days.csv")
    df7_out = df7[["dt_kst", "pv_clear_kw", "pv_full_kw"]].copy()
    df7_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] CSV 저장: {out_csv}")

if __name__ == "__main__":
    main()
