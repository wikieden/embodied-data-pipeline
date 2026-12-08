"""第 16 章代码对照：软指腹接触斑抗扭力矩、执行器死区迟滞注入仿真与 Sim-Real 探针准入审计。"""
from __future__ import annotations

import numpy as np


def soft_pad_torsional_limit_nm(mu_t: float, patch_radius_mm: float, normal_force_n: float) -> float:
    """真实硅胶软指腹接触斑抗扭极限：tau_max = (2/3) * mu_t * R_patch * F_n（点接触 R=0 时为 0）。"""
    return round((2.0 / 3.0) * mu_t * (patch_radius_mm / 1000.0) * normal_force_n, 4)


def simulate_actuator_hysteresis(
    q_cmd: np.ndarray,
    deadzone: float = 0.06,
    alpha_lag: float = 0.35,
) -> np.ndarray:
    """在仿真执行器前端注入死区回差与一阶滞后，消除理想刚体仿真的过度乐观偏差。"""
    u_eff = np.zeros_like(q_cmd, dtype=float)
    pos = float(q_cmd[0])
    u_eff[0] = pos
    for t in range(1, len(q_cmd)):
        err = float(q_cmd[t]) - pos
        if abs(err) <= deadzone:
            target = pos
        else:
            target = float(q_cmd[t]) - np.sign(err) * deadzone
        pos = (1.0 - alpha_lag) * pos + alpha_lag * target
        u_eff[t] = pos
    return np.round(u_eff, 4)


def audit_sim_contact_health(
    penetration_flags: np.ndarray,
    sim_scores: np.ndarray,
    real_scores: np.ndarray,
) -> dict[str, float | bool]:
    """审计仿真物理健康度（穿模率 < 0.5%）与 Sim-Real 探针准入（Pearson r >= 0.80 且低 MMRV）。"""
    pen_rate = float(np.mean(penetration_flags))
    r = float(np.corrcoef(sim_scores, real_scores)[0, 1])
    n = len(sim_scores)
    viols = []
    for i in range(n):
        v_i = 0.0
        for j in range(n):
            if (sim_scores[i] - sim_scores[j]) * (real_scores[i] - real_scores[j]) < 0:
                v_i = max(v_i, abs(float(real_scores[i] - real_scores[j])))
        viols.append(v_i)
    mmrv = float(np.mean(viols))
    return {
        "penetration_rate_pct": round(pen_rate * 100.0, 3),
        "pearson_r": round(r, 4),
        "mmrv": round(mmrv, 4),
        "ci_ready": bool(pen_rate < 0.005 and r >= 0.80 and mmrv <= 0.05),
    }


if __name__ == "__main__":
    print("软指腹抗扭极限 (N·m):", soft_pad_torsional_limit_nm(0.8, 8.0, 5.0))
    cmd = np.array([0.0, 0.2, 0.5, 0.9, 0.9, 0.6, 0.2])
    print("迟滞注入输出:", simulate_actuator_hysteresis(cmd, deadzone=0.06, alpha_lag=0.35).tolist())
    pen = np.zeros(1000, dtype=bool); pen[:2] = True  # 0.2%
    print("未校准仿真审计:", audit_sim_contact_health(pen, np.array([0.88, 0.92, 0.85]), np.array([0.34, 0.52, 0.68])))
    print("校准后仿真审计:", audit_sim_contact_health(pen, np.array([0.38, 0.56, 0.71, 0.84]), np.array([0.34, 0.52, 0.68, 0.80])))
