# daily_kwh_predict.py
import os
import glob
import math
import json
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras import layers, models

# -------------------------------------------------------
# 1) 설정
# -------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser(description="3kW 가정용 PV 하루(kWh) 예측 (DSR 기반 LSTM)")
    p.add_argument("--csv", type=str, default=r"D:\data\gk2a_ai_*.csv",
                   help="학습용 CSV 경로(글롭 허용, 예: D:\\data\\gk2a_ai_*.csv)")
    p.add_argument("--outdir", type=str, default=r"D:\data\pv_model_out",
                   help="결과(모델/그래프) 저장 폴더")
    p.add_argument("--lookback_days", type=int, default=7, help="입력으로 사용할 과거 일수")
    p.add_argument("--epochs", type=int, default=50, help="학습 에폭")
    p.add_argument("--batch", type=int, default=32, help="배치 크기")
    p.add_argument("--val_ratio", type=float, default=0.15, help="검증 비율")
    p.add_argument("--test_ratio", type=float, default=0.15, help="테스트 비율")
    p.add_argument("--seed", type=int, default=42, help="난수 시드")
    return p.parse_args()

# -------------------------------------------------------
# 2) 유틸
# -------------------------------------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def detect_interval_hours(tm: pd.Series) -> float:
    tm = pd.to_datetime(tm, errors="coerce")
    tm = tm.sort_values()
    mins = tm.diff().dt.total_seconds().div(60).dropna()
    if mins.empty:
        return 0.5  # 기본 30분
    med = float(mins.median())
    if med <= 0:
        return 0.5
    return med / 60.0

def load_and_concat(csv_glob: str) -> pd.DataFrame:
    paths = sorted(glob.glob(csv_glob))
    if not paths:
        raise FileNotFoundError(f"CSV 경로가 비었습니다: {csv_glob}")
    dfs = []
    for p in paths:
        try:
            df = pd.read_csv(p)
            df["__src"] = os.path.basename(p)
            dfs.append(df)
        except Exception as e:
            print(f"[경고] {p} 로드 실패: {e}")
    if not dfs:
        raise RuntimeError("CSV를 하나도 읽지 못했습니다.")
    df = pd.concat(dfs, ignore_index=True)
    return df

def get_irradiance_series(df: pd.DataFrame) -> pd.Series:
    # 컬럼명이 'DSR'이면 그걸 사용, 아니면 두번째 열을 일사량으로 가정
    if "DSR" in df.columns:
        irr = pd.to_numeric(df["DSR"], errors="coerce")
    else:
        # tm 다음 열을 일사량으로 가정
        non_tm_cols = [c for c in df.columns if c.lower() not in ("tm","time","datetime","dt","tm_utc","__src")]
        if not non_tm_cols:
            raise RuntimeError("DSR 컬럼을 찾을 수 없습니다.")
        irr = pd.to_numeric(df[non_tm_cols[0]], errors="coerce")
    return irr

def make_daily_energy(df: pd.DataFrame, panel_kw: float = 3.0) -> pd.DataFrame:
    # 시간 파싱
    time_col = None
    for c in ("tm","time","datetime","dt","tm_utc"):
        if c in df.columns:
            time_col = c
            break
    if time_col is None:
        raise RuntimeError("시간 컬럼(tm/time/datetime/dt/tm_utc)을 찾을 수 없습니다.")
    df = df.copy()
    df["tm"] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    df = df.dropna(subset=["tm"])
    df = df.sort_values("tm").reset_index(drop=True)

    # 간격(시간) 추정
    dt_hours = detect_interval_hours(df["tm"])
    if dt_hours <= 0:
        dt_hours = 0.5

    # 일사량 → 순간 출력(kW) → 에너지(kWh)
    irr = get_irradiance_series(df)  # W/m^2
    power_kw = np.clip(panel_kw * (irr / 1000.0), 0, panel_kw)
    energy_kWh = power_kw * dt_hours

    df["date"] = df["tm"].dt.tz_convert("Asia/Seoul").dt.date
    daily = df.assign(energy_kWh=energy_kWh).groupby("date", as_index=False)["energy_kWh"].sum()
    daily = daily.sort_values("date").reset_index(drop=True)
    return daily  # columns: [date, energy_kWh]

def make_supervised(daily_df: pd.DataFrame, lookback_days: int):
    """
    X: (N, lookback_days, 1)
    y: (N,)
    """
    y_all = daily_df["energy_kWh"].values.astype("float32")
    dates = pd.to_datetime(daily_df["date"])

    X, y, y_dates = [], [], []
    for i in range(lookback_days, len(y_all)):
        X.append(y_all[i - lookback_days:i].reshape(-1, 1))
        y.append(y_all[i])
        y_dates.append(dates.iloc[i])
    X = np.stack(X, axis=0) if X else np.empty((0, lookback_days, 1), dtype="float32")
    y = np.array(y, dtype="float32")
    y_dates = pd.to_datetime(y_dates)
    return X, y, y_dates

def split_train_val_test(X, y, y_dates, val_ratio=0.15, test_ratio=0.15):
    n = len(X)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    if n_train < 1:
        raise RuntimeError("데이터가 너무 적어 학습/검증/테스트를 나눌 수 없습니다. 더 많은 일수를 수집하세요.")

    X_train, y_train = X[:n_train], y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:],        y[n_train+n_val:]
    d_train = y_dates[:n_train]
    d_val   = y_dates[n_train:n_train+n_val]
    d_test  = y_dates[n_train+n_val:]

    return (X_train, y_train, d_train), (X_val, y_val, d_val), (X_test, y_test, d_test)

def build_model(lookback_days: int):
    model = models.Sequential([
        layers.Input(shape=(lookback_days, 1)),
        layers.LSTM(32, return_sequences=True),
        layers.LSTM(16, activation="relu"),
        layers.Dense(1)
    ])
    opt = tf.keras.optimizers.Adam(learning_rate=5e-4, clipnorm=1.0)
    model.compile(optimizer=opt, loss=tf.keras.losses.Huber(delta=0.5))
    return model

def plot_results(dates, y_true, y_pred, out_png: str, title: str):
    plt.figure(figsize=(10,4))
    plt.plot(dates, y_true, label="Actual (kWh)")
    plt.plot(dates, y_pred, label="Predicted (kWh)")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Daily kWh")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

# -------------------------------------------------------
# 3) 메인 파이프라인
# -------------------------------------------------------
def main():
    args = get_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    ensure_dir(args.outdir)

    # 3-1) 데이터 로드 & 일별 kWh 만들기
    df = load_and_concat(args.csv)
    daily = make_daily_energy(df, panel_kw=3.0)   # columns: date, energy_kWh

    if len(daily) < args.lookback_days + 10:
        raise RuntimeError(f"일수({len(daily)})가 적습니다. 최소 {args.lookback_days + 10}일 이상 권장합니다. "
                           f"(현재 lookback_days={args.lookback_days})")

    # 3-2) 입력/정답 시퀀스 생성
    X, y, y_dates = make_supervised(daily, lookback_days=args.lookback_days)

    # 스케일러는 안정성 위해 y에만 적용(입력은 상대 규모 보존)
    scaler = StandardScaler()
    y_scaled = scaler.fit_transform(y.reshape(-1,1)).ravel()

    # 3-3) 학습/검증/테스트 분할(시간 순서 유지)
    (X_tr, y_tr, d_tr), (X_val, y_val, d_val), (X_te, y_te, d_te) = split_train_val_test(
        X, y_scaled, y_dates, val_ratio=args.val_ratio, test_ratio=args.test_ratio
    )

    # 3-4) 모델
    model = build_model(args.lookback_days)
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1)
    ]
    hist = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch,
        verbose=1,
        callbacks=callbacks
    )

    # 3-5) 예측 및 역스케일
    y_pred_scaled = model.predict(X_te, batch_size=args.batch, verbose=0).ravel()
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1,1)).ravel()
    y_true = scaler.inverse_transform(y_te.reshape(-1,1)).ravel()

    # 3-6) 베이스라인(naive: 어제값) 비교
    # 테스트 구간의 각 샘플은 lookback 끝의 마지막값(=어제 kWh)을 베이스라인으로 사용
    naive_pred = np.array([seq[-1,0] for seq in X_te])  # 스케일 안된 y 기준이므로 스케일 역변환 일치 필요
    # 위 naive_pred는 "스케일 전" y값이어야 하므로, 스케일 전 y를 다시 재구성
    # 편의상 y_true의 바로 이전 값을 사용할 수 없으니, 입력 시퀀스의 원시 kWh가 필요:
    # X_te는 스케일 전 y를 갖고 있지 않으므로 daily에서 재구성:
    # 간단 대체: naive_pred를 y_true와 같은 길이로 맞춘 뒤 "y_true를 한칸 전으로 시프트" (첫 값은 y_true로 채움)
    naive_pred = np.r_[y_true[:1], y_true[:-1]]  # 보수적 근사

    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae_naive = mean_absolute_error(y_true, naive_pred)
    rmse_naive = mean_squared_error(y_true, naive_pred, squared=False)

    # 3-7) 결과 저장
    result = pd.DataFrame({
        "date": d_te.date,
        "y_true_kWh": y_true,
        "y_pred_kWh": y_pred,
        "naive_kWh": naive_pred
    })
    out_csv = os.path.join(args.outdir, "test_predictions.csv")
    result.to_csv(out_csv, index=False, encoding="utf-8")

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAE_naive": float(mae_naive),
        "RMSE_naive": float(rmse_naive),
        "lookback_days": args.lookback_days,
        "epochs": args.epochs,
        "batch": args.batch,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio
    }
    with open(os.path.join(args.outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 플롯
    plot_results(d_te, y_true, y_pred,
                 os.path.join(args.outdir, "prediction_plot.png"),
                 title="Daily PV Energy Prediction (3kW)")

    print("\n=== 성능 ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"[저장] 예측 CSV: {out_csv}")
    print(f"[저장] 그래프: {os.path.join(args.outdir, 'prediction_plot.png')}")
    model.save(os.path.join(args.outdir, "pv_daily_lstm.keras"))
    print(f"[저장] 모델: {os.path.join(args.outdir, 'pv_daily_lstm.keras')}")

if __name__ == "__main__":
    main()
