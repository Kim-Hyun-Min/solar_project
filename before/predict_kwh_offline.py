import argparse
from datetime import datetime, timedelta, timezone
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------- 간이 천문/클리어스카이 모델 ----------
def solar_declination(day_of_year):
    b = 2 * math.pi * (day_of_year - 1) / 365
    return (0.006918
            - 0.399912 * math.cos(b)
            + 0.070257 * math.sin(b)
            - 0.006758 * math.cos(2*b)
            + 0.000907 * math.sin(2*b)
            - 0.002697 * math.cos(3*b)
            + 0.00148  * math.sin(3*b))

def equation_of_time(day_of_year):
    b = 2 * math.pi * (day_of_year - 81) / 364
    return 9.87*math.sin(2*b) - 7.53*math.cos(b) - 1.5*math.sin(b)

def solar_elevation_deg(dt_kst, lat_deg, lon_deg):
    doy = int(dt_kst.strftime("%j"))
    dec = solar_declination(doy)
    lat = math.radians(lat_deg)
    eot = equation_of_time(doy)  # minutes
    time_correction = 4*(lon_deg - 135.0) + eot  # minutes (KST 표준경도 135E 기준)
    true_solar_time = dt_kst.hour*60 + dt_kst.minute + time_correction
    hour_angle = math.radians((true_solar_time/4) - 180)
    sin_el = math.sin(lat)*math.sin(dec) + math.cos(lat)*math.cos(dec)*math.cos(hour_angle)
    sin_el = max(-1.0, min(1.0, sin_el))
    return math.degrees(math.asin(sin_el))

def clear_sky_ghi_wm2(dt_kst, lat_deg, lon_deg, tau=0.75):
    i0 = 1361.0  # W/m2
    doy = int(dt_kst.strftime("%j"))
    ecc = 1 + 0.033 * math.cos(2*math.pi*doy/365)
    el = solar_elevation_deg(dt_kst, lat_deg, lon_deg)
    if el <= 0:
        return 0.0
    ghi = i0 * ecc * math.sin(math.radians(el)) * tau
    return max(0.0, ghi)

# --------- 단위 변환 ----------
def convert_to_wm2(series, unit):
    unit = unit.lower()
    if unit in ("w/m2", "w", "wm2", "w_per_m2"):
        return series.astype(float)
    if unit in ("mj/m2", "mjm2", "mj_per_m2"):
        return (series.astype(float) * 1e6 / 3600.0)  # MJ/m2 → W/m2 (1h 평균)
    raise ValueError(f"지원하지 않는 단위: {unit}")

def main():
    ap = argparse.ArgumentParser(description="정격 3kW(기본) 패널 기준: 24개 시계열로 일일 kWh 예측(정격 클리핑 지원)")
    ap.add_argument("--date", required=True, help="KST 날짜 YYYY-MM-DD")
    ap.add_argument("--lat", type=float, required=True, help="위도")
    ap.add_argument("--lon", type=float, required=True, help="경도")

    # 입력 데이터
    ap.add_argument("--input-csv", default="", help="(옵션) 시간별 데이터 CSV 경로")
    ap.add_argument("--time-col", default="", help="CSV의 시각 컬럼명(없으면 자동감지)")
    ap.add_argument("--value-col", default="", help="CSV의 일사값 컬럼명(없으면 자동감지: DSR/ghi/W_per_m2 등)")
    ap.add_argument("--unit", default="W/m2", help="입력 단위: W/m2 | MJ/m2")

    # 시스템 파라미터
    ap.add_argument("--rated-kw", type=float, default=3.0, help="설비 정격(kW), 시간별 출력은 이 값을 상한으로 클리핑")
    ap.add_argument("--pv-area-m2", type=float, default=0.0, help="패널 총 면적(㎡). 0이면 정격에서 자동 계산")
    ap.add_argument("--module-eff", type=float, default=0.18, help="모듈 효율(0~1)")
    ap.add_argument("--derate", type=float, default=0.85, help="시스템 손실계수(배선/인버터 등)")
    ap.add_argument("--no-clip", action="store_true", help="정격 클리핑 비활성화(상한 적용 안함)")

    # 출력
    ap.add_argument("--out-prefix", default="offline_kwh")
    args = ap.parse_args()

    total_eff = args.module_eff * args.derate
    # 면적 자동 산출: 정격(kW)이 1000 W/m2에서 나오도록 면적을 계산
    # rated_W = 1000 * area * total_eff → area = rated_W / (1000 * total_eff)
    auto_area = (args.rated-kw if hasattr(args, "rated-kw") else args.rated_kw)  # guard (arg name)
    rated_kw = args.rated_kw
    if args.pv_area_m2 > 0:
        pv_area = args.pv_area_m2
    else:
        pv_area = rated_kw / max(total_eff, 1e-9)  # (kW) / eff  → m2  (단위상 동일식 성립)

    # 타임인덱스(24개, KST 정시)
    KST = timezone(timedelta(hours=9))
    day0 = datetime.strptime(args.date, "%Y-%m-%d")
    idx = [datetime(day0.year, day0.month, day0.day, h, 0, tzinfo=KST) for h in range(24)]
    df = pd.DataFrame({"time_kst": idx}).set_index("time_kst")

    # 1) 입력 CSV가 있으면 사용
    used_source = "clear-sky"
    if args.input_csv:
        try:
            raw = pd.read_csv(args.input_csv)
            time_col = args.time_col or next((c for c in raw.columns if "time" in c.lower() or "date" in c.lower()), None)
            if not time_col:
                raise ValueError("시간 컬럼을 찾지 못했습니다. --time-col 지정 필요")
            raw[time_col] = pd.to_datetime(raw[time_col])
            raw = raw.set_index(time_col).sort_index()

            value_col = args.value_col or next((c for c in raw.columns if c.lower() in ("dsr","ghi","w_per_m2","w/m2","value")), None)
            if not value_col:
                cand = [c for c in raw.columns if "dsr" in c.lower()]
                if cand: value_col = cand[0]
                else: raise ValueError("일사 컬럼을 찾지 못했습니다. --value-col 지정 필요")

            day_mask = (raw.index.date == day0.date())
            raw_day = raw.loc[day_mask, [value_col]].copy()
            hourly = raw_day.resample("1H").mean().asfreq("1H")
            if hourly[value_col].isna().any():
                hourly[value_col] = hourly[value_col].interpolate(limit_direction="both")

            df["ghi_wm2"] = convert_to_wm2(hourly[value_col], args.unit)
            df = df.join(hourly[[value_col]], how="left")
            used_source = f"csv:{args.input_csv}"
        except Exception as e:
            print(f"[warn] 입력 CSV 사용 실패 → 클리어스카이로 전환: {e}")

    # 2) 없으면 클리어스카이 합성
    if "ghi_wm2" not in df.columns:
        df["ghi_wm2"] = [clear_sky_ghi_wm2(t, args.lat, args.lon, tau=0.75) for t in df.index]

    # ---- 시간별 전력(kW) 산출 → 정격 클리핑 → 시간별 에너지(kWh) 합산 ----
    # P_est_kW = GHI(W/m2) * area(m2) * total_eff / 1000
    df["p_est_kw"] = (df["ghi_wm2"].fillna(0.0) * pv_area * total_eff) / 1000.0
    if not args.no_clip:
        df["p_kw"] = np.minimum(df["p_est_kw"], rated_kw)
    else:
        df["p_kw"] = df["p_est_kw"]

    # 1시간 간격이므로 시간별 kWh = p_kw * 1h
    df["e_kwh"] = df["p_kw"] * 1.0
    daily_kwh = float(df["e_kwh"].sum())

    # 저장/플롯
    csv_path = f"{args.out_prefix}_{args.date}.csv"
    png_path = f"{args.out_prefix}_{args.date}.png"
    out = df.copy()
    out["hour"] = [t.strftime("%H:%M") for t in out.index]
    out.to_csv(csv_path, index_label="time_kst", encoding="utf-8-sig")

    plt.figure(figsize=(9,4))
    plt.plot(out["hour"], out["p_kw"], marker="o")
    plt.title(f"Power (kW) with rated cap [{args.date} KST]  source={used_source}")
    plt.xlabel("Hour (KST)"); plt.ylabel("kW"); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(png_path, dpi=150); plt.close()

    print(f"[result] 일일 예측 발전량 ≈ {daily_kwh:.2f} kWh  (rated={rated_kw} kW, source={used_source})")
    print(f"[save] CSV: {csv_path}")
    print(f"[save] PNG: {png_path}")
    print(f"[note] pv_area={pv_area:.3f}㎡ (auto={args.pv_area_m2<=0}), eff={args.module_eff}, derate={args.derate}, total_eff={total_eff:.3f}")
if __name__ == "__main__":
    main()
