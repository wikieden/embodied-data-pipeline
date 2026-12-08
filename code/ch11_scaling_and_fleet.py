"""第 11 章代码对照：scaling-fitter 幂律拟合、边际 ROI 采集派单与四信号 OOD 检测/回流优先级。"""
from __future__ import annotations

import math
import numpy as np


def fit_power_law(data_hours: np.ndarray, val_losses: np.ndarray, l_inf: float = 0.10) -> dict[str, float]:
    """对 log(L - L_inf) = alpha * log(D_c) - alpha * log(D) 做线性回归，拟合幂律参数。"""
    y = np.log(np.clip(val_losses - l_inf, 1e-6, None))
    x = np.log(data_hours)
    slope, intercept = np.polyfit(x, y, 1)
    alpha = -float(slope)
    d_c = math.exp(float(intercept) / alpha) if alpha > 1e-6 else 0.0
    return {"alpha": round(alpha, 4), "D_c": round(d_c, 2), "L_inf": l_inf}


def pick_best_collection_axis(
    axes_marginal_loss_drop: dict[str, float],
    axes_cost_usd: dict[str, float],
) -> tuple[str, dict[str, float]]:
    """计算每个采集轴每千元预算带来的验证损失下降（ROI），自动输出下一单采集方向。"""
    roi = {
        k: round((axes_marginal_loss_drop[k] / axes_cost_usd[k]) * 1000.0, 4)
        for k in axes_marginal_loss_drop
    }
    best = max(roi, key=lambda k: roi[k])
    return best, roi


def detect_ood_signals(
    chunk_jump: float,
    knn_dist: float,
    stall_sec: float,
    force_n: float,
    thresholds: tuple[float, float, float, float] = (0.15, 0.85, 8.0, 25.0),
) -> list[str]:
    """运行时四信号 OOD 检测器，任一超限即写入 /event/ood 并分级处置。"""
    names = ("chunk_discontinuity", "embedding_knn_ood", "subtask_stall", "force_overload")
    vals = (chunk_jump, knn_dist, stall_sec, force_n)
    return [name for name, v, thr in zip(names, vals, thresholds) if v > thr]


def select_fleet_uploads(episodes: list[dict], success_sample_rate: float = 0.20) -> list[str]:
    """车队回流带宽优先级：含接管/OOD/失败全量上传，纯成功 episode 确定性抽样 20%。"""
    selected = []
    succ_idx = 0
    step = max(1, int(round(1.0 / success_sample_rate)))
    for ep in episodes:
        if ep.get("has_takeover") or ep.get("has_ood") or not ep.get("success", True):
            selected.append(ep["id"])
        else:
            if succ_idx % step == 0:
                selected.append(ep["id"])
            succ_idx += 1
    return selected


if __name__ == "__main__":
    ds = np.array([200.0, 500.0, 1000.0, 2000.0, 4000.0])
    ls = 0.10 + (120.0 / ds) ** 0.35
    print("scaling-fitter 拟合:", fit_power_law(ds, ls, l_inf=0.10))

    best, rois = pick_best_collection_axis(
        {"new_scenes": 0.042, "new_objects": 0.030, "repeat_same_scene": 0.006},
        {"new_scenes": 4000.0, "new_objects": 2500.0, "repeat_same_scene": 1500.0},
    )
    print("采集方向 ROI (降损/千美元):", rois, "-> 最优派单:", best)
    print("OOD 触发信号:", detect_ood_signals(chunk_jump=0.22, knn_dist=0.60, stall_sec=9.5, force_n=12.0))
