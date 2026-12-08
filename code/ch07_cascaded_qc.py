"""第 07 章代码对照：四层级联质量门成本漏斗、速度/Jerk 静止裁剪与马氏距离坏标定设备检测。"""
from __future__ import annotations

import numpy as np


def cascaded_funnel_cost(
    total_hours: float = 10_000.0,
    pass_rates: tuple[float, float, float, float] = (0.65, 0.815, 0.85, 0.89),
    unit_costs_usd_per_h: tuple[float, float, float, float] = (0.02, 0.15, 0.80, 2.40),
) -> dict[str, float]:
    """核算级联漏斗总清洗成本 vs 不做级联直接全量跑 L1–L4 的成本节省。"""
    rem = total_hours
    cascaded = 0.0
    for pr, uc in zip(pass_rates, unit_costs_usd_per_h):
        cascaded += rem * uc
        rem *= pr
    naive = total_hours * sum(unit_costs_usd_per_h)
    return {
        "cascaded_cost_usd": round(cascaded, 2),
        "naive_cost_usd": round(naive, 2),
        "savings_pct": round((1.0 - cascaded / naive) * 100.0, 2),
        "final_usable_hours": round(rem, 2),
    }


def kinematic_qc_metrics(positions: np.ndarray, dt: float, v_eps: float = 0.02, jerk_limit: float = 50.0) -> dict[str, float | int]:
    """计算轨迹的静止帧占比与 Jerk（三阶导）超限点数。"""
    vel = np.diff(positions, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    speed = np.linalg.norm(vel, axis=1)
    jerk_mag = np.linalg.norm(jerk, axis=1)
    return {
        "idle_fraction": round(float(np.mean(speed < v_eps)), 4),
        "max_jerk": round(float(np.max(jerk_mag)) if len(jerk_mag) else 0.0, 3),
        "jerk_outliers": int(np.sum(jerk_mag > jerk_limit)),
    }


def mahalanobis_distance(x: np.ndarray, population: np.ndarray) -> float:
    """群体马氏距离 D_M(x) = sqrt((x - mu)^T Sigma^{-1} (x - mu))，用于抓坏标定设备。"""
    mu = np.mean(population, axis=0)
    cov = np.cov(population, rowvar=False) + np.eye(population.shape[1]) * 1e-6
    diff = x - mu
    return round(float(np.sqrt(diff @ np.linalg.inv(cov) @ diff)), 3)


if __name__ == "__main__":
    print("万小时级联成本账:", cascaded_funnel_cost())

    # 构造 100Hz 轨迹并在中段注入一个位置跳变毛刺
    t = np.arange(0, 1.0, 0.01)
    pos = np.column_stack([0.5 * t, np.zeros_like(t), np.zeros_like(t)])
    pos[50, 0] += 0.05  # 传感器跳变
    print("运动学质量门:", kinematic_qc_metrics(pos, dt=0.01, jerk_limit=500.0))

    # 正常设备群体（重投影误差与 IMU 零偏正相关）
    rng = np.random.default_rng(7)
    z = rng.normal(size=(60, 2))
    cov_half = np.array([[0.8, 0.6], [0.6, 0.8]])
    pop = z @ cov_half
    bad_dev = np.array([-0.8, 2.2])
    print("坏标定设备马氏距离 D_M:", mahalanobis_distance(bad_dev, pop))
