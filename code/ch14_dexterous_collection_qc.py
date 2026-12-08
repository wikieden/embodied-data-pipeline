"""第 14 章代码对照：对捏向量 IK 重定向、主动/被动轴掩码打包与灵巧专属四道 QC 审计门。"""
from __future__ import annotations

import math
import numpy as np


def pinch_retarget_comparison(
    human_len_mm: float,
    human_base_mm: float,
    human_angle_deg: float,
    robot_len_mm: float,
    robot_base_mm: float,
) -> dict[str, float]:
    """对比「直接拷贝人手关节角」与「对捏向量 IK 重定向」在机械手上的指尖间隙 (mm)。"""
    g_human = human_base_mm - 2.0 * human_len_mm * math.cos(math.radians(human_angle_deg))
    g_naive = robot_base_mm - 2.0 * robot_len_mm * math.cos(math.radians(human_angle_deg))
    cos_target = np.clip((robot_base_mm - max(0.0, g_human)) / (2.0 * robot_len_mm), -1.0, 1.0)
    retarget_deg = math.degrees(math.acos(float(cos_target)))
    g_retarget = robot_base_mm - 2.0 * robot_len_mm * math.cos(math.radians(retarget_deg))
    return {
        "human_gap_mm": round(g_human, 2),
        "naive_copy_gap_mm": round(g_naive, 2),
        "retarget_angle_deg": round(retarget_deg, 2),
        "retarget_gap_mm": round(g_retarget, 2),
    }


def pack_active_hand_slots(
    active_joints: np.ndarray,
    passive_joints: np.ndarray,
    coupling_ratio: float = 0.8,
    residual_tol: float = 0.08,
) -> dict[str, object]:
    """只对主动驱动轴置 action_mask=1，并校验被动耦合指节的机械一致性残差。"""
    n_act = len(active_joints)
    n_pas = len(passive_joints)
    action_vec = np.zeros(20, dtype=float)
    action_mask = np.zeros(20, dtype=float)
    action_vec[:n_act] = active_joints
    action_mask[:n_act] = 1.0  # 被动耦合轴严禁置 1

    expected_pas = active_joints[:n_pas] * coupling_ratio
    max_res = float(np.max(np.abs(passive_joints - expected_pas))) if n_pas > 0 else 0.0
    return {
        "active_mask_count": int(action_mask.sum()),
        "max_coupling_residual": round(max_res, 4),
        "coupling_ok": bool(max_res <= residual_tol),
    }


def dexterous_qc_audit(
    cmd_closed: np.ndarray,
    tactile_n: np.ndarray,
    current_a: np.ndarray,
    joint_vel: np.ndarray,
    dt_s: float = 0.05,
    stall_current_a: float = 1.8,
    stall_sec_limit: float = 1.5,
) -> dict[str, float | bool]:
    """灵巧专属双杀 QC 门：拦截「空气假捏合（指令闭合但触觉 <3g）」与「过压堵转（满流零速超限）」。"""
    air_pinch = cmd_closed & (tactile_n < 0.03)
    stall_mask = (current_a >= stall_current_a) & (np.abs(joint_vel) < 0.02)
    max_steps = 0
    cur = 0
    for s in stall_mask:
        cur = cur + 1 if s else 0
        max_steps = max(max_steps, cur)
    max_stall_s = max_steps * dt_s
    return {
        "air_pinch_ratio": round(float(np.mean(air_pinch)), 4),
        "max_stall_sec": round(max_stall_s, 3),
        "reject_stall_overload": bool(max_stall_s > stall_sec_limit),
    }


if __name__ == "__main__":
    print("对捏重定向对比:", pinch_retarget_comparison(60.0, 60.0, 60.0, 65.0, 74.0))
    print("7A2P 主动轴掩码与耦合校验:", pack_active_hand_slots(np.array([0.5, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1]), np.array([0.41, 0.63])))
    n = 50
    res = dexterous_qc_audit(
        np.ones(n, dtype=bool),
        np.concatenate([np.zeros(10), np.full(40, 1.2)]),
        np.concatenate([np.full(10, 0.2), np.full(40, 2.0)]),
        np.zeros(n),
        dt_s=0.05,
    )
    print("灵巧双杀 QC 审计:", res)
