# -*- coding: utf-8 -*-
# pv_from_sky.py — 저장된 sky_30day.csv만 읽어 7개 시나리오(kW) 그래프 저장 (+옵션: SOC)
import os, math, argparse, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import timezone, timedelta

# ===== 기본 설정 =====
KST = timezone(timedelta(hours=9))
LAT_DEFAULT, LON_DEFAULT = 35.1511, 126.8902
CAPACITY_KW_DEFAULT, PR_DEFAULT = 3.0, 0.75
OUTDIR_DEFAULT = "pv_simple"
CSV_DEFAULT = r"D:\data\sky_30day.csv"

# 운량/보정 파라미터
ATTEN_MODEL = "table"   # "table" or "linear"
ATTEN_K = 0.9           # linear 모드일 때 기울기
NOCT_C = 45.0
TEMP_COEFF_PCT_PER_C = -0.4   # [%/°C], 25°C 기준
SOILING_PCT_PER_DAY = 0.15    # [%/day], 비 오면 리셋, 최대 20%
HUMIDITY_PENALTY_PCT = 3.0    # REH>=90% 벌점(%)
RAIN_RUNNING_PENALTY = 0.85   # 강수 중 벌점 배율

# 배터리(선택 시뮬레이션용)
BATTERY_KWH = 10.0
MAX_CHARGE_KW = 3.0
CHG_EFF = 0.95
INV_EFF = 0.96
INIT_SOC = 0.50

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
    """
    dt_kst: pandas.Timestamp 또는 datetime.datetime 모두 허용
           - naive이면 KST로 간주하여 tz 부여
           - tz-aware이면 그대로 사용
    내부 계산은 UTC 기준
    """
    # pandas.Timestamp 처리
    if isinstance(dt_kst, pd.Timestamp):
        if dt_kst.tz is None:
            dt_kst = dt_kst.tz_localize(KST)
        dt_utc = dt_kst.tz_convert("UTC").to_pydatetime()
    else:
        # 일반 datetime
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

def temp_coeff_multiplier(t_cell_c: float):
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

def simulate_soc_kwh(timestamps: pd.Series, power_kw: pd.Series,
                     cap_kwh=BATTERY_KWH, max_chg_kw=MAX_CHARGE_KW,
                     chg_eff=CHG_EFF, inv_eff=INV_EFF, init_soc=INIT_SOC):
    t = pd.to_datetime(timestamps).sort_values().reset_index(drop=True)
    p = pd.Series(power_kw.values, index=t).sort_index().reindex(t).fillna(0.0).clip(lower=0.0)
    soc = [init_soc]; step_kwh = [0.0]
    for i in range(len(t)-1):
        dt_h = (t[i+1] - t[i]).total_seconds() / 3600.0
        if dt_h <= 0: step_kwh.append(0.0); soc.append(soc[-1]); continue
        chg_kw = min(p.iloc[i] * inv_eff, max_chg_kw)
        add_kwh = chg_kw * dt_h * chg_eff
        new_soc = min(1.0, soc[-1] + add_kwh / cap_kwh)
        step_kwh.append((new_soc - soc[-1]) * cap_kwh)
        soc.append(new_soc)
    return pd.Series(step_kwh, index=t), pd.Series(soc, index=t)

# ===== 시나리오 구성 =====
def build_power_scenarios(df, lat, lon, capacity_kw, pr):
    # 운량/시간 기초
    df["cloud_frac"] = df.get("SKY", np.nan).apply(parse_sky_to_cloudfrac).interpolate().bfill().ffill().fillna(0.6)
    df["clear_shape"] = [shape_clear_sky(t, lat, lon) for t in df["dt_kst"]]
    df["m_cloud"] = df["cloud_frac"].apply(lambda x: cloudfrac_to_multiplier(x, ATTEN_MODEL, ATTEN_K))
    # 기상 결측 컬럼 채우기
    for col in ["TMP","REH","WSD","PCP","PTY"]:
        if col not in df.columns: df[col] = np.nan

    # 온도계수 (clear-only vs cloud 포함)
    poa_clear = 1000.0 * df["clear_shape"].astype(float)
    tcell_clear = [estimate_tcell_from_poa(poa, ta, ws) for poa, ta, ws in zip(poa_clear, df["TMP"], df["WSD"])]
    m_temp_clear = np.array([temp_coeff_multiplier(tc) for tc in tcell_clear], dtype=float)

    poa_cloud = 1000.0 * df["clear_shape"].astype(float) * df["m_cloud"].astype(float)
    tcell_cloud = [estimate_tcell_from_poa(poa, ta, ws) for poa, ta, ws in zip(poa_cloud, df["TMP"], df["WSD"])]
    df["m_temp"] = np.array([temp_coeff_multiplier(tc) for tc in tcell_cloud], dtype=float)

    # 기타 벌점
    df["m_humid"] = df["REH"].apply(humidity_penalty_multiplier)
    idx = pd.to_datetime(df["dt_kst"])
    df["m_soil"]  = rainfall_cleaning_soiling_multiplier(pd.Series(df["PCP"].values, index=idx))
    df["m_rain"]  = df["PTY"].apply(ptype_rain_penalty_multiplier)

    # 전력(kW) 시나리오
    base_clear = capacity_kw * pr * df["clear_shape"].astype(float)
    scen = {
        "clear":      base_clear,
        "cloud_only": base_clear * df["m_cloud"].astype(float),
        "temp_only":  base_clear * m_temp_clear,             # clear-only 기준 온도 보정
        "humid_only": base_clear * df["m_humid"].astype(float),
        "soil_only":  base_clear * df["m_soil"].astype(float),
        "rain_only":  base_clear * df["m_rain"].astype(float),
        "full":       base_clear * df["m_cloud"] * df["m_temp"] * df["m_humid"] * df["m_soil"] * df["m_rain"],
    }
    return scen

# ===== 플롯 유틸 =====
def plot_7_separate(t, scen, outdir, prefix="pv", ylab="Power (kW)"):
    os.makedirs(outdir, exist_ok=True)
    names = [
        ("clear", f"{prefix}_clear.png", f"{ylab} — Clear (이론)"),
        ("full",  f"{prefix}_full.png",  f"{ylab} — All factors"),
        ("cloud_only", f"{prefix}_factor_cloud.png",  f"{ylab} — Cloud only"),
        ("temp_only",  f"{prefix}_factor_temp.png",   f"{ylab} — Temp only"),
        ("humid_only", f"{prefix}_factor_humid.png",  f"{ylab} — Humidity only"),
        ("soil_only",  f"{prefix}_factor_soil.png",   f"{ylab} — Soiling only"),
        ("rain_only",  f"{prefix}_factor_rain.png",   f"{ylab} — Rain only"),
    ]
    for key, fname, ttl in names:
        plt.figure(figsize=(12,4))
        if key not in ("clear", "full"):
            plt.plot(t, scen["clear"].values, label="Clear", linestyle="--", alpha=0.6)
        plt.plot(t, scen[key].values, label=key.replace("_", " ").title(), linewidth=1.8)
        plt.title(ttl)
        plt.xlabel("KST Time"); plt.ylabel(ylab)
        plt.grid(True, alpha=0.3); plt.legend()
        plt.tight_layout()
        path = os.path.join(outdir, fname)
        plt.savefig(path, dpi=140)
        print(f"[OK] 저장: {path}")

def plot_7in1(t, scen, outdir, fname, ylab, ylim=None):
    import matplotlib.dates as mdates
    plt.figure(figsize=(16,6))
    labels = [
        ("clear",      "Clear (이론)"),
        ("full",       "All factors"),
        ("cloud_only", "Cloud only"),
        ("temp_only",  "Temp only"),
        ("humid_only", "Humidity only"),
        ("soil_only",  "Soiling only"),
        ("rain_only",  "Rain only"),
    ]
    for key, lab in labels:
        plt.plot(t, scen[key].values, label=lab, linewidth=1.6)
    ax = plt.gca()
    locator = mdates.AutoDateLocator(minticks=8, maxticks=16)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    if ylim: plt.ylim(*ylim)
    plt.ylabel(ylab); plt.xlabel("KST Time")
    plt.title(f"{ylab} — 7 Scenarios")
    plt.grid(True, alpha=0.25); plt.legend(ncol=2, fontsize=9)
    plt.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, fname)
    plt.savefig(out_path, dpi=150)
    print(f"[OK] 저장: {out_path}")

# ===== 메인 =====
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV_DEFAULT, help="입력 CSV 경로 (tmef, SKY, TMP, REH, WSD, PCP, PTY)")
    ap.add_argument("--outdir", default=OUTDIR_DEFAULT, help="출력 폴더")
    ap.add_argument("--lat", type=float, default=LAT_DEFAULT)
    ap.add_argument("--lon", type=float, default=LON_DEFAULT)
    ap.add_argument("--capacity-kw", type=float, default=CAPACITY_KW_DEFAULT)
    ap.add_argument("--pr", type=float, default=PR_DEFAULT)
    ap.add_argument("--last-days", type=int, help="최근 n일만 (예: 7)")
    ap.add_argument("--start", help="시작 날짜 YYYY-MM-DD")
    ap.add_argument("--end", help="종료 날짜 YYYY-MM-DD (포함)")
    ap.add_argument("--with-soc", action="store_true", help="SOC(축전량) 그래프/CSV도 함께 저장")
    args = ap.parse_args()

    # CSV 읽기
    if not os.path.exists(args.csv):
        print(f"[ERROR] CSV 파일이 없습니다: {args.csv}", file=sys.stderr); sys.exit(1)
    df = pd.read_csv(args.csv)
    if "tmef" not in df.columns:
        raise ValueError("CSV에 'tmef' 컬럼이 필요합니다. 예: 202507010200")

    # 동일 tmef의 중복이 있으면 최신 tmfc만 사용
    if "tmfc" in df.columns:
        df = df.sort_values(["tmef","tmfc"]).drop_duplicates(subset=["tmef"], keep="last")

    # KST 기준 시간열 (naive여도 solar 함수에서 KST로 처리)
    df["dt_kst"] = pd.to_datetime(df["tmef"], format="%Y%m%d%H", errors="coerce")

    # 기간 필터
    df = df.sort_values("dt_kst")
    t_all = df["dt_kst"]
    mask = pd.Series(True, index=df.index)
    title_suffix = ""
    if args.last_days:
        start_ts = t_all.max() - pd.Timedelta(days=args.last_days)
        mask &= (t_all >= start_ts)
        title_suffix = f" (Last {args.last_days} days)"
    elif args.start or args.end:
        if args.start:
            mask &= (t_all >= pd.to_datetime(args.start))
        if args.end:
            mask &= (t_all <= pd.to_datetime(args.end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
        title_suffix = f" ({args.start or ''}~{args.end or ''})".strip(" ()")
    df = df.loc[mask].copy()

    # 시나리오(kW)
    scen_kw = build_power_scenarios(df, args.lat, args.lon, args.capacity_kw, args.pr)

    # 평균 보정계수 로그
    try:
        ratio = scen_kw["full"].sum() / max(scen_kw["clear"].sum(), 1e-9)
        print(f"[INFO] 평균 보정계수{title_suffix}: {ratio:.2f} (Clear 대비 {ratio*100:.1f}%)")
    except Exception as e:
        print(f"[WARN] 평균 보정계수 계산 실패: {e}")

    # 결과 CSV 구성 (kW)
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    df_out = pd.DataFrame({"dt_kst": df["dt_kst"]})
    df_out["pv_clear_kw"]      = scen_kw["clear"].values
    df_out["pv_full_kw"]       = scen_kw["full"].values
    df_out["pv_cloud_only_kw"] = scen_kw["cloud_only"].values
    df_out["pv_temp_only_kw"]  = scen_kw["temp_only"].values
    df_out["pv_humid_only_kw"] = scen_kw["humid_only"].values
    df_out["pv_soil_only_kw"]  = scen_kw["soil_only"].values
    df_out["pv_rain_only_kw"]  = scen_kw["rain_only"].values

    # (옵션) SOC 계산
    scen_soc = None
    if args.with_soc:
        scen_soc = {}
        for k, s in scen_kw.items():
            _, soc = simulate_soc_kwh(df["dt_kst"], pd.Series(s.values))
            scen_soc[k] = soc
            df_out[f"soc_{k}"] = soc.values

    # CSV 저장
    out_csv = os.path.join(outdir, "pv_from_sky_power_soc.csv" if args.with_soc else "pv_from_sky_power.csv")
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] CSV 저장: {out_csv}")

    # --- 그래프 저장 ---
    t = pd.to_datetime(df_out["dt_kst"])

    # (A) kW 개별 7장
    plot_7_separate(t, scen_kw, outdir, prefix="pv", ylab="Power (kW)")
    # (B) kW 7-in-1 한 장
    plot_7in1(t, scen_kw, outdir, "pv_kw_7in1.png", "Power (kW)")

    if args.with_soc:
        # (C) SOC 개별 7장
        plot_7_separate(t, scen_soc, outdir, prefix="battery_soc", ylab="SOC (0–1)")
        # (D) SOC 7-in-1 한 장
        plot_7in1(t, scen_soc, outdir, "battery_soc_7in1.png", "SOC (0–1)", ylim=(0,1.05))

    print("[DONE] 그래프 저장 완료.")

if __name__ == "__main__":
    main()
