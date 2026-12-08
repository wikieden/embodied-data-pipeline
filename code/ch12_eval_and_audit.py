"""第 12 章代码对照：Fisher 精确检验与 MDE 功效账、Sim-Real Pearson r / MMRV 与许可证/口径审计。"""
from __future__ import annotations

import math
import numpy as np


def _hypergeom_pmf(k: int, n1: int, n2: int, total_succ: int) -> float:
    return (math.comb(n1, k) * math.comb(n2, total_succ - k)) / math.comb(n1 + n2, total_succ)


def fisher_exact_two_sided(s1: int, n1: int, s2: int, n2: int) -> float:
    """精确双侧 Fisher 检验（零外部依赖），用于小样本真机 A/B 消融裁决。"""
    total_s = s1 + s2
    p_obs = _hypergeom_pmf(s1, n1, n2, total_s)
    lo = max(0, total_s - n2)
    hi = min(n1, total_s)
    p_val = sum(_hypergeom_pmf(k, n1, n2, total_s) for k in range(lo, hi + 1) if _hypergeom_pmf(k, n1, n2, total_s) <= p_obs + 1e-12)
    return round(min(1.0, p_val), 4)


def min_detectable_effect_pp(n_per_arm: int, p0: float = 0.5, z_alpha: float = 1.96, z_beta: float = 0.84) -> float:
    """80% 功效、双侧 α=0.05 下每组 n 次试验的最小可检出效应 MDE（百分点 pp）。"""
    se = math.sqrt(2.0 * p0 * (1.0 - p0) / n_per_arm)
    return round((z_alpha + z_beta) * se * 100.0, 2)


def sim_real_probe(sim_scores: np.ndarray, real_scores: np.ndarray) -> dict[str, float]:
    """计算仿真-真机一致性：Pearson r（目标 >= 0.80）与最大平均排名违背度 MMRV。"""
    r = float(np.corrcoef(sim_scores, real_scores)[0, 1])
    n = len(sim_scores)
    violations = []
    for i in range(n):
        v_i = 0.0
        for j in range(n):
            if (sim_scores[i] > sim_scores[j] and real_scores[i] < real_scores[j]) or (
                sim_scores[i] < sim_scores[j] and real_scores[i] > real_scores[j]
            ):
                v_i = max(v_i, abs(float(real_scores[i] - real_scores[j])))
        violations.append(v_i)
    return {"pearson_r": round(r, 4), "mmrv": round(float(np.mean(violations)), 4)}


def route_dataset_license(license_spdx: str) -> str:
    """开源数据集入湖许可证防火墙路由。"""
    commercial_ok = {"Apache-2.0", "MIT", "BSD-3-Clause", "CC-BY-4.0"}
    if license_spdx in commercial_ok:
        return "commercial_default"
    if "NC" in license_spdx.upper():
        return "research_isolated_only"
    return "quarantine_pending_legal_review"


if __name__ == "__main__":
    print("n=20 (10/20 vs 12/20, +10pp) Fisher p =", fisher_exact_two_sided(10, 20, 12, 20))
    print("n=80 (40/80 vs 56/80, +20pp) Fisher p =", fisher_exact_two_sided(40, 80, 56, 80))
    print("MDE (n=20):", min_detectable_effect_pp(20), "pp; MDE (n=80):", min_detectable_effect_pp(80), "pp")
    print("Sim-Real 探针:", sim_real_probe(np.array([0.32, 0.46, 0.58, 0.71, 0.82]), np.array([0.29, 0.44, 0.53, 0.68, 0.79])))
    print("许可证路由:", {lic: route_dataset_license(lic) for lic in ("Apache-2.0", "CC-BY-NC-SA-4.0", "Unknown")})
