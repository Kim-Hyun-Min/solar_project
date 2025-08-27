# -*- coding: utf-8 -*-
# 최근 7일 기상 요소를 "각각의 PNG"로 저장 + 발전량 CSV (Clear vs Full)
# - SKY: 그래프에서 %로 변환해서 표시 (원본 컬럼은 변경 안 함)
# - PTY: y축 눈금을 코드가 아닌 한글 라벨로 표시
# - 생성물:
#   pv_factors/factor_sky.png (운량 %)
#   pv_factors/factor_tmp.png (°C)
#   pv_factors/factor_reh.png (%)
#   pv_factors/factor_wsd.png (m/s)
#   pv_factors/factor_pcp.png (mm)
#   pv_factors/factor_pty.png (라벨)
#   pv_factors/pv_hourly_power.csv (dt_kst, pv_clear_kw, pv_full_kw)

import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import timezone, timedelta

# ===== 기본 설정 =====
KST = timezone(timedelta(hours=9))
CSV_PATH = r"D:\data\sky_30day.csv"
OUTDIR   = "pv_factors"
LAT, LON = 35.1511, 126.8902
CAPACITY_KW, PR = 3.0, 0.75

# 보정 파라미터
NOCT_C = 45.0
TEMP_COEFF_PCT_PER_C = -0.4
SOILING_PCT_PER_DAY = 0.15
HUMIDITY_PENALTY_PCT = 3.0
RAIN_RUNNING_PENALTY = 0.85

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

# SKY 코드/수치 -> 운량 비율(0~1)
def parse_sky_to_cloudfrac(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().upper()
    table = {"DB01":0.0, "00":0.0, "DB02":0.3, "01":0.3, "DB03":0.6, "02":0.6, "DB04":0.9, "03":0.9}
    if s in table: return table[s]
    try:
        x = float(s)
        if x in (1,3,4): return {1:0.1, 3:0.6, 4:0.9}[int(x)]
        if 0 <= x <= 1:   return x
        if 1 < x <= 10:   return min(max(x/10.0, 0.0), 1.0)
        if 0 <= x <= 100: return min(max(x/100.0, 0.0), 1.0)
    except: pass
    return np.nan

# ===== 메인 =====
def main():
    _setup_korean_font()
    if not os.path.exists(CSV_PATH):
        print(f"[ERROR] CSV 없음: {CSV_PATH}")
        return
    os.makedirs(OUTDIR, exist_ok=True)

    # CSV 로드 및 최근 7일 필터
    df = pd.read_csv(CSV_PATH)
    df["dt_kst"] = pd.to_datetime(df["tmef"], format="%Y%m%d%H").dt.tz_localize(KST)
    df = df.sort_values("dt_kst")
    last = df["dt_kst"].max()
    week_start = last - pd.Timedelta(days=7)
    df = df[df["dt_kst"] >= week_start].copy()

    # 결측 대비 안전 컬럼
    for col in ["SKY","TMP","REH","WSD","PCP","PTY"]:
        if col not in df.columns:
            df[col] = np.nan

    # ===== 요소별 그래프 — 각각 PNG (단위 표기) =====
    # (1) SKY → % 변환해서 표시
    sky_pct = df["SKY"].apply(parse_sky_to_cloudfrac) * 100.0
    plt.figure(figsize=(14, 3.8))
    plt.plot(df["dt_kst"], sky_pct, linewidth=1.6)
    ax = plt.gca()
    locator = mdates.AutoDateLocator(minticks=6, maxticks=10)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    plt.ylabel("운량 (%)"); plt.xlabel("KST 시각")
    plt.title("최근 7일 운량(%) 변동")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTDIR, "factor_sky.png")
    plt.savefig(path, dpi=150); print(f"[OK] 저장: {path}")

    # (2) TMP °C
    def _plot_one(col, ylab, fname, title):
        plt.figure(figsize=(14, 3.8))
        plt.plot(df["dt_kst"], df[col], linewidth=1.6)
        ax = plt.gca()
        locator = mdates.AutoDateLocator(minticks=6, maxticks=10)
        formatter = mdates.ConciseDateFormatter(locator)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        plt.ylabel(ylab); plt.xlabel("KST 시각")
        plt.title(title); plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = os.path.join(OUTDIR, fname)
        plt.savefig(out_path, dpi=150); print(f"[OK] 저장: {out_path}")

    _plot_one("TMP", "기온 (°C)",    "factor_tmp.png", "최근 7일 기온(°C) 변동")
    _plot_one("REH", "상대습도 (%)", "factor_reh.png", "최근 7일 상대습도(%) 변동")
    _plot_one("WSD", "풍속 (m/s)",   "factor_wsd.png", "최근 7일 풍속(m/s) 변동")
    _plot_one("PCP", "강수량 (mm)",  "factor_pcp.png", "최근 7일 강수량(mm) 변동")

    # (3) PTY 라벨 축
    pty_labels = {
        0: "없음", 1: "비", 2: "비/눈", 3: "눈",
        5: "빗방울", 6: "빗방울/눈날림", 7: "눈날림"
    }
    # 숫자 변환
    def to_int_or_nan(x):
        try: return int(float(x))
        except: return np.nan
    pty_int = df["PTY"].apply(to_int_or_nan)

    plt.figure(figsize=(14, 3.8))
    plt.step(df["dt_kst"], pty_int, where="post", linewidth=1.6)
    ax = plt.gca()
    locator = mdates.AutoDateLocator(minticks=6, maxticks=10)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    yticks = [k for k in [0,1,2,3,5,6,7] if k in pty_int.unique()]
    ax.set_yticks(yticks)
    ax.set_yticklabels([pty_labels.get(k, str(k)) for k in yticks])

    plt.ylabel("강수형태"); plt.xlabel("KST 시각")
    plt.title("최근 7일 강수형태 변동")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTDIR, "factor_pty.png")
    plt.savefig(path, dpi=150); print(f"[OK] 저장: {path}")

    # ===== 발전량 계산 (CSV만 저장: Clear vs Full) =====
    df["clear_shape"] = [shape_clear_sky(t, LAT, LON) for t in df["dt_kst"]]
    df["pv_clear_kw"] = CAPACITY_KW * PR * df["clear_shape"]

    # 운량 보정 (cloud frac)
    cf = df["SKY"].apply(parse_sky_to_cloudfrac).interpolate().bfill().ffill().fillna(0.6)
    m_cloud = np.clip(1.0 - 0.9*cf, 0.05, 1.0)

    # 온도/습도/소일링/강수 벌점
    poa = 1000.0 * df["clear_shape"].astype(float) * m_cloud
    tcell = [estimate_tcell_from_poa(p, ta, ws) for p, ta, ws in zip(poa, df["TMP"], df["WSD"])]
    m_temp  = np.array([temp_coeff_multiplier(tc) for tc in tcell], dtype=float)
    m_humid = df["REH"].apply(humidity_penalty_multiplier)
    idx     = pd.to_datetime(df["dt_kst"])
    m_soil  = rainfall_cleaning_soiling_multiplier(pd.Series(df["PCP"].values, index=idx))
    m_rain  = df["PTY"].apply(ptype_rain_penalty_multiplier)

    df["pv_full_kw"] = df["pv_clear_kw"] * m_cloud * m_temp * m_humid * m_soil * m_rain

    # CSV 저장 (시간별 kW)
    out_csv = os.path.join(OUTDIR, "pv_hourly_power.csv")
    df_out = df[["dt_kst", "pv_clear_kw", "pv_full_kw"]].copy()
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] 발전량 CSV 저장: {out_csv}")

    print("[DONE] 요소별 PNG(단위 명시) + 발전량 CSV 완료.")

if __name__ == "__main__":
    main()
