"""第 03 章代码对照：人工接管窗口提取、MimicGen 物体相对变换增殖与静止帧梯度稀释。"""
from __future__ import annotations

import math
import numpy as np


def extract_correction_windows(
    timestamps_s: np.ndarray,
    takeover_intervals: list[tuple[float, float]],
    pad_s: float = 5.0,
) -> np.ndarray:
    """给接管区间及其前后 ±pad_s 纠错边界窗口打二值掩码。"""
    mask = np.zeros(len(timestamps_s), dtype=bool)
    for t_start, t_end in takeover_intervals:
        mask |= (timestamps_s >= t_start - pad_s) & (timestamps_s <= t_end + pad_s)
    return mask


def se2_matrix(x: float, y: float, theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]], dtype=float)


def mimicgen_transform_trajectory(
    demo_ee_poses: list[np.ndarray],
    demo_obj_pose: np.ndarray,
    new_obj_pose: np.ndarray,
) -> list[np.ndarray]:
    """DexMimicGen 核心公式：T_new(t) = T_obj,new @ inv(T_obj,demo) @ T_ee,demo(t)。"""
    rel = new_obj_pose @ np.linalg.inv(demo_obj_pose)
    return [rel @ t_ee for t_ee in demo_ee_poses]


def dwell_dilution_ratio(velocities: np.ndarray, v_eps: float = 0.05) -> dict[str, float]:
    """统计轨迹中静止驻留帧占比，以及对平均有效移动信号的稀释程度。"""
    speeds = np.abs(velocities)
    active = speeds >= v_eps
    dwell_frac = float(np.mean(~active))
    mean_all = float(np.mean(speeds))
    mean_active = float(np.mean(speeds[active])) if np.any(active) else 0.0
    return {
        "dwell_fraction": round(dwell_frac, 4),
        "mean_speed_all": round(mean_all, 4),
        "mean_speed_active": round(mean_active, 4),
        "signal_retention": round(mean_all / mean_active, 4) if mean_active > 0 else 0.0,
    }


if __name__ == "__main__":
    ts = np.arange(0.0, 30.0, 1.0)
    win = extract_correction_windows(ts, [(12.0, 16.0)], pad_s=5.0)
    print("纠错窗口帧数:", int(win.sum()), "/ 30（时间 7s–21s）")

    t_obj_demo = se2_matrix(0.40, 0.10, 0.0)
    t_obj_new = se2_matrix(0.55, 0.25, math.pi / 2)
    t_ee_demo = [se2_matrix(0.30, 0.10, 0.0), se2_matrix(0.40, 0.10, 0.0)]
    transformed = mimicgen_transform_trajectory(t_ee_demo, t_obj_demo, t_obj_new)
    print("增殖起点 (x, y):", np.round(transformed[0][:2, 2], 4).tolist())
    print("增殖终点 (x, y):", np.round(transformed[1][:2, 2], 4).tolist())

    v_teleop = np.array([0.4, 0.5, 0.01, 0.01, 0.02, 0.01, 0.01, 0.02, 0.45, 0.45])
    print("含驻留段稀释统计:", dwell_dilution_ratio(v_teleop, v_eps=0.05))
