"""第 04 章代码对照：曝光中点修正、分段互相关估计时钟偏移 δ0 与晶振漂移斜率 α。"""
from __future__ import annotations

import numpy as np


def exposure_midpoint_ns(sof_ns: int, exposure_us: int) -> int:
    """相机物理发生时刻 = 帧起始曝光时间戳 + 曝光时长的一半。"""
    return sof_ns + (exposure_us * 1000) // 2


def estimate_lag_ncc(sig_ref: np.ndarray, sig_cmp: np.ndarray, dt_ms: float, max_lag_steps: int) -> float:
    """归一化互相关（NCC）求 sig_cmp 相对 sig_ref 的最佳时间偏移 (ms)。"""
    a = sig_ref - np.mean(sig_ref)
    b = sig_cmp - np.mean(sig_cmp)
    best_lag = 0
    best_corr = -1e9
    n = len(a)
    for lag in range(-max_lag_steps, max_lag_steps + 1):
        if lag >= 0:
            x, y = a[: n - lag], b[lag:]
        else:
            x, y = a[-lag:], b[: n + lag]
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        corr = float(np.dot(x, y) / denom) if denom > 1e-12 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    return best_lag * dt_ms


def fit_clock_drift(
    window_centers_min: np.ndarray,
    measured_lags_ms: np.ndarray,
    drift_alert_ms_per_min: float = 1.0,
) -> dict[str, float | bool]:
    """最小二乘拟合 Δt(t) = δ0 + α * t，并换算 ppm 与告警标志。"""
    slope, intercept = np.polyfit(window_centers_min, measured_lags_ms, 1)
    ppm = (slope / 60_000.0) * 1e6
    return {
        "delta0_ms": round(float(intercept), 3),
        "alpha_ms_per_min": round(float(slope), 3),
        "drift_ppm": round(float(ppm), 2),
        "clock_drift_alert": bool(abs(slope) > drift_alert_ms_per_min),
    }


def rolling_shutter_skew_mm(hand_speed_m_s: float, readout_ms: float) -> float:
    """卷帘快门逐行读出期间，高速运动末端在画面顶底两行之间的空间错位 (mm)。"""
    return round(hand_speed_m_s * readout_ms, 2)


if __name__ == "__main__":
    print("曝光中点 (ns):", exposure_midpoint_ns(1_000_000_000, exposure_us=8_000))
    print("卷帘快门错位 (mm):", rolling_shutter_skew_mm(hand_speed_m_s=1.2, readout_ms=15.0))

    # 构造 100 Hz 信号（dt=10ms），人为注入 lag=+20ms 检验 NCC
    t = np.arange(0, 5.0, 0.01)
    s_ref = np.sin(2 * np.pi * 1.3 * t) + 0.5 * np.cos(2 * np.pi * 2.7 * t)
    s_cmp = np.sin(2 * np.pi * 1.3 * (t - 0.02)) + 0.5 * np.cos(2 * np.pi * 2.7 * (t - 0.02))
    print("NCC 估计滞后 (ms):", estimate_lag_ncc(s_ref, s_cmp, dt_ms=10.0, max_lag_steps=5))

    wins = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    lags = np.array([4.1, 5.4, 7.1, 8.4, 10.1, 11.4])
    print("漂移拟合结果:", fit_clock_drift(wins, lags))
