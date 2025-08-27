# -*- coding: utf-8 -*-
# plot_14panel.py
# 최근 7일: 요소별 시계열 + 해당 요소 반영 전력(only) 그래프를 바로 아래에 배치 (총 14패널)
# 1: SKY(%), 2: Power—Cloud only
# 3: TMP(°C), 4: Power—Temp only
# 5: REH(%), 6: Power—Humidity only
# 7: WSD(m/s), 8: Power—Temp only(풍속 영향 포함)
# 9: PCP(mm), 10: Power—Soiling only
# 11: PTY(라벨), 12: Power—Rain only
# 13: Power—Clear(이론), 14: Power—Full(모든 요소)

import os, math, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import timezone, timedelta

# ===== 기본 설정 =====
KST = timezone(timedelta(hours=9))
CSV_DEFAULT = r"D:\data\sky_30day.csv"
OUTDIR_DEFAULT = "pv_factors"
LAT_DEFAULT, LON_DEFAULT = 35.1511, 126.8902
CAPACITY_KW_DEFAULT, PR_DEFAULT = 3.0, 0.75

# 보정 파라미터
ATTEN_MODEL = "table"   # "table" or "linear"
ATTEN_K = 0.9
NOCT_C = 45.0
TEMP_COEFF_PCT_PER_C = -0.4   # [%/°C], 25°C 기준
SOILING_PCT_PER_DAY = 0.15    # [%/day], 비 오면 리셋, 최대 20%
HUMIDITY_PENALTY_PCT = 3.0    # REH>=90% 벌점(%)
RAIN_RUNNING_PENALTY = 0.85   # 강수 중 벌점 배율

def _setup_korean_font():
    try:
        plt.rcParams["font.family"] = "Malgun Gothic"
    except Exception:
        pass
    plt.rcParams["axes.unicode_minus"] = False

# ===== 유틸 =====
def parse_sky_to_cloudfrac(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().upper()
    table = {"DB01":0.0, "00":0.0, "DB02":0.3, "01":0.3, "DB03":0.6, "02":0.6, "DB04":0.9, "03":0.9}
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
    if isinstance(dt_kst, pd.Timestamp):
        if dt_kst.tz is None:
            dt_kst = dt_kst.tz_localize(KST)
        dt_utc = dt_kst.tz_convert("UTC").to_pydatetime()
    else:
        if dt_kst.tzinfo is None:
            dt_kst = dt_kst.replace(tzinfo=KST)
        dt_utc = dt_kst.astimezone(timezone.utc)
    n = dt_utc.timetuple().tm_yday
    frac = dt_utc.hour + dt_utc.minute/60 + dt_utc.second/3600
    gamma = 2*math.pi/365 * (n-1 + (frac-12)/24)
    decl = (0.006918 - 0.399912*math.cos(gamma) + 0.070257*math.sin(gamma)
           - 0.006758*math.cos(2*gamma) + 0.000907*math.sin(2*gamma)
           - 0.002697*math.cos(3*gamma) + 0.00148*math.sin(3*gamma))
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
    last_time = None
    for ts, p in pcp_mm_series.items():
        if last_time is None:
            last_time = ts
        dt_days = (ts - last_time).total_seconds() / (3600*24.0)
        last_time = ts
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

def build_power_scenarios(df, lat, lon, capacity_kw, pr):
    df["cloud_frac"] = df.get("SKY", np.nan).apply(parse_sky_to_cloudfrac).interpolate().bfill().ffill().fillna(0.6)
    df["clear_shape"] = [shape_clear_sky(t, lat, lon) for t in df["dt_kst"]]
    df["m_cloud"] = df["cloud_frac"].apply(lambda x: cloudfrac_to_multiplier(x, ATTEN_MODEL, ATTEN_K))

    for col in ["TMP","REH","WSD","PCP","PTY"]:
        if col not in df.columns: df[col] = np.nan

    poa_clear = 1000.0 * df["clear_shape"].astype(float)
    tcell_clear = [estimate_tcell_from_poa(poa, ta, ws) for poa, ta, ws in zip(poa_clear, df["TMP"], df["WSD"])]
    m_temp_clear = np.array([temp_coeff_multiplier(tc) for tc in tcell_clear], dtype=float)

    poa_cloud = 1000.0 * df["clear_shape"].astype(float) * df["m_cloud"].astype(float)
    tcell_cloud = [estimate_tcell_from_poa(poa, ta, ws) for poa, ta, ws in zip(poa_cloud, df["TMP"], df["WSD"])]
    df["m_temp"] = np.array([temp_coeff_multiplier(tc) for tc in tcell_cloud], dtype=float)

    df["m_humid"] = df["REH"].apply(humidity_penalty_multiplier)
    idx = pd.to_datetime(df["dt_kst"])
    df["m_soil"]  = rainfall_cleaning_soiling_multiplier(pd.Series(df["PCP"].values, index=idx))
    df["m_rain"]  = df["PTY"].apply(ptype_rain_penalty_multiplier)

    base_clear = capacity_kw * pr * df["clear_shape"].astype(float)
    scen = {
        "clear":      base_clear,
        "cloud_only": base_clear * df["m_cloud"].astype(float),
        "temp_only":  base_clear * m_temp_clear,  # WSD/TMP 영향 포함
        "humid_only": base_clear * df["m_humid"].astype(float),
        "soil_only":  base_clear * df["m_soil"].astype(float),
        "rain_only":  base_clear * df["m_rain"].astype(float),
        "full":       base_clear * df["m_cloud"] * df["m_temp"] * df["m_humid"] * df["m_soil"] * df["m_rain"],
    }
    return scen

def main():
    _setup_korean_font()
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV_DEFAULT)
    ap.add_argument("--outdir", default=OUTDIR_DEFAULT)
    ap.add_argument("--lat", type=float, default=LAT_DEFAULT)
    ap.add_argument("--lon", type=float, default=LON_DEFAULT)
    ap.add_argument("--capacity-kw", type=float, default=CAPACITY_KW_DEFAULT)
    ap.add_argument("--pr", type=float, default=PR_DEFAULT)
    ap.add_argument("--last-days", type=int, default=7, help="최근 n일(기본 7)")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {args.csv}")
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.csv)
    if "tmef" not in df.columns:
        raise ValueError("CSV에 'tmef' 컬럼이 필요합니다. 예: 202507010200")
    # 최신 tmfc 유지
    if "tmfc" in df.columns:
        df = df.sort_values(["tmef","tmfc"]).drop_duplicates(subset=["tmef"], keep="last")
    df["dt_kst"] = pd.to_datetime(df["tmef"], format="%Y%m%d%H")

    # 최근 N일 필터
    df = df.sort_values("dt_kst")
    last = df["dt_kst"].max()
    start_ts = last - pd.Timedelta(days=args.last_days)
    df = df[df["dt_kst"] >= start_ts].copy()

    # 시나리오 계산
    scen = build_power_scenarios(df, args.lat, args.lon, args.capacity_kw, args.pr)

    # ===== 14 패널 Figure =====
    fig, axes = plt.subplots(nrows=14, ncols=1, figsize=(18, 36), sharex=True)
    locator = mdates.AutoDateLocator(minticks=6, maxticks=12)
    formatter = mdates.ConciseDateFormatter(locator)

    t = pd.to_datetime(df["dt_kst"])

    def stylize(ax, ylabel, title):
        ax.grid(True, alpha=0.3)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

    # 1–2 SKY & cloud_only
    sky_pct = df.get("SKY", np.nan).apply(parse_sky_to_cloudfrac) * 100.0
    axes[0].plot(t, sky_pct, linewidth=1.6)
    stylize(axes[0], "운량(%)", "최근 7일 운량(%)")
    axes[1].plot(t, scen["cloud_only"].values, linewidth=1.8)
    stylize(axes[1], "kW", "예측전력 — Cloud only")

    # 3–4 TMP & temp_only
    axes[2].plot(t, df.get("TMP", np.nan), linewidth=1.6)
    stylize(axes[2], "기온(°C)", "최근 7일 기온(°C)")
    axes[3].plot(t, scen["temp_only"].values, linewidth=1.8)
    stylize(axes[3], "kW", "예측전력 — Temp only")

    # 5–6 REH & humid_only
    axes[4].plot(t, df.get("REH", np.nan), linewidth=1.6)
    stylize(axes[4], "상대습도(%)", "최근 7일 상대습도(%)")
    axes[5].plot(t, scen["humid_only"].values, linewidth=1.8)
    stylize(axes[5], "kW", "예측전력 — Humidity only")

    # 7–8 WSD & temp_only (풍속이 온도보정에 반영됨)
    axes[6].plot(t, df.get("WSD", np.nan), linewidth=1.6)
    stylize(axes[6], "풍속(m/s)", "최근 7일 풍속(m/s)")
    axes[7].plot(t, scen["temp_only"].values, linewidth=1.8)
    stylize(axes[7], "kW", "예측전력 — Temp only (풍속 영향 포함)")

    # 9–10 PCP & soil_only
    axes[8].plot(t, df.get("PCP", np.nan), linewidth=1.6)
    stylize(axes[8], "강수량(mm)", "최근 7일 강수량(mm)")
    axes[9].plot(t, scen["soil_only"].values, linewidth=1.8)
    stylize(axes[9], "kW", "예측전력 — Soiling only")

    # 11–12 PTY(라벨) & rain_only
    def to_int_or_nan(x):
        try: return int(float(x))
        except: return np.nan
    pty_int = df.get("PTY", np.nan).apply(to_int_or_nan)
    axes[10].step(t, pty_int, where="post", linewidth=1.6)
    yticks = [k for k in [0,1,2,3,5,6,7] if k in pd.Series(pty_int).dropna().unique()]
    pty_labels = {0:"없음",1:"비",2:"비/눈",3:"눈",5:"빗방울",6:"빗방울/눈날림",7:"눈날림"}
    axes[10].set_yticks(yticks)
    axes[10].set_yticklabels([pty_labels.get(k, str(k)) for k in yticks])
    stylize(axes[10], "강수형태", "최근 7일 강수형태(PTY)")
    axes[11].plot(t, scen["rain_only"].values, linewidth=1.8)
    stylize(axes[11], "kW", "예측전력 — Rain only")

    # 13 Clear, 14 Full
    axes[12].plot(t, scen["clear"].values, linewidth=1.8, linestyle="--")
    stylize(axes[12], "kW", "예측전력 — Clear(이론)")
    axes[13].plot(t, scen["full"].values, linewidth=2.0)
    stylize(axes[13], "kW", "예측전력 — Full(모든 요소 반영)")
    axes[13].set_xlabel("KST 시각")

    plt.tight_layout()
    out_path = os.path.join(args.outdir, "pv_14panel.png")
    plt.savefig(out_path, dpi=150)
    print(f"[OK] 14패널 저장: {out_path}")

if __name__ == "__main__":
    main()
