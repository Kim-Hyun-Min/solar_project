# -*- coding: utf-8 -*-
"""
clear_sky_baseline.py
- VSRT/GK2A 등 외부 일사/기상 감쇠 없이,
  '클리어스카이 곡선'만으로 시간대별 태양광 발전량(kWh)을 계산하는 베이스라인.
"""
import os
import argparse
from datetime import datetime, timedelta, timezone
import math
import pandas as pd
from dotenv import load_dotenv
from astral import LocationInfo
from astral.sun import sun

# -------- env --------
load_dotenv()
LAT = float(os.getenv("LAT", "35.1729"))
LON = float(os.getenv("LON", "126.8916"))
TZ_NAME = os.getenv("TIMEZONE", "Asia/Seoul")
KWP = float(os.getenv("PV_RATED_KW", "3.0"))
PR  = float(os.getenv("PERFORMANCE_RATIO", "0.80"))
KST = timezone(timedelta(hours=9))  # 출력 표시에만 사용

def clear_sky_factor_series(times: pd.Series, lat: float, lon: float, tz_name: str)->pd.Series:
    """일출~일몰 사이를 sin 곡선으로 0~1 스케일링."""
    loc = LocationInfo(latitude=lat, longitude=lon, timezone=tz_name)
    out = []
    for t in times:
        s = sun(loc.observer, date=t, tzinfo=tz_name)
        sr = s["sunrise"].astimezone(KST)
        ss = s["sunset"].astimezone(KST)
        if t < sr or t > ss:
            out.append(0.0)
            continue
        day_len = (ss - sr).total_seconds()
        x = (t - sr).total_seconds() / day_len
        out.append(math.sin(math.pi * x))
    return pd.Series(out, index=times)

def run(hours: int, tz_name: str, lat: float, lon: float,
        kwp: float, pr: float, save_path: str|None, past_hours: int=0,
        save_plot_path: str|None=None):

    now = datetime.now(tz=KST)
    now_floor = now.replace(minute=0, second=0, microsecond=0)
    start = now_floor - timedelta(hours=max(0, past_hours))
    end   = now_floor + timedelta(hours=max(0, hours))
    times = pd.date_range(start=start, end=end, freq="h", tz=KST)

    cs = clear_sky_factor_series(times, lat, lon, tz_name)
    df = pd.DataFrame({
        "time": times,
        "clear_sky": cs.astype(float)
    })
    df["pv_kwh_cs"] = (kwp * pr * df["clear_sky"]).clip(lower=0.0, upper=kwp)
    df["segment"] = df["time"].apply(lambda t: "past" if t <= now_floor else "future")
    df["clear_sky"] = df["clear_sky"].round(6)
    df["pv_kwh_cs"] = df["pv_kwh_cs"].round(6)

    if save_path:
        df.to_csv(save_path, index=False, encoding="utf-8")
        print(f"[saved] CSV -> {save_path}")

    if save_plot_path:
        try:
            import matplotlib.pyplot as plt
            past = df[df["segment"] == "past"]
            future = df[df["segment"] == "future"]

            plt.figure(figsize=(10,5))
            if not past.empty:
                plt.plot(past["time"], past["pv_kwh_cs"], 'o-', color='blue', label='과거(기준)')
            if not future.empty:
                plt.plot(future["time"], future["pv_kwh_cs"], 'o-', color='red', label='미래(예측)')

            plt.axvline(now_floor, linestyle="--", color="gray")
            plt.title("클리어스카이 기반 태양광 발전량")
            plt.xlabel("시간")
            plt.ylabel("발전량 (kWh)")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(save_plot_path, dpi=150)
            plt.close()
            print(f"[saved] PNG -> {save_plot_path}")
        except ImportError:
            print("⚠ matplotlib이 설치되어 있지 않습니다. `pip install matplotlib` 실행 후 다시 시도하세요.")

    print(df.to_string(index=False))
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=12, help="예측 시간")
    ap.add_argument("--past-hours", type=int, default=0, help="과거 포함 시간")
    ap.add_argument("--tz", type=str, default=TZ_NAME, help="타임존")
    ap.add_argument("--lat", type=float, default=LAT, help="위도")
    ap.add_argument("--lon", type=float, default=LON, help="경도")
    ap.add_argument("--kwp", type=float, default=KWP, help="설비 정격(kW)")
    ap.add_argument("--pr",  type=float, default=PR,  help="성능비(0~1)")
    ap.add_argument("--save", type=str, default="", help="CSV 저장 경로")
    ap.add_argument("--save-plot", type=str, default="", help="PNG 저장 경로")
    args = ap.parse_args()

    run(args.hours, args.tz, args.lat, args.lon, args.kwp, args.pr,
        args.save or None, args.past_hours, args.save_plot or None)
