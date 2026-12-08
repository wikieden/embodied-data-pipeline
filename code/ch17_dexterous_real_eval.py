"""第 17 章代码对照：真机四阶接触进度与力安全打分、精确配对 McNemar 检验与百次热衰减回归。"""
from __future__ import annotations

import math
import numpy as np


def score_staged_dexterous_trial(
    preshape_ok: bool,
    contact_ok: bool,
    inhand_ok: bool,
    seated_release_ok: bool,
    safety_violation: bool = False,
) -> float:
    """四阶接触进度分：0.25 接近 → 0.50 建接触 → 0.75 手内操作 → 1.00 到位撤手；捏碎/堵转直接归零。"""
    if safety_violation:
        return 0.0
    score = 0.0
    for ok in (preshape_ok, contact_ok, inhand_ok, seated_release_ok):
        if ok:
            score += 0.25
        else:
            break
    return score


def mcnemar_exact_pvalue(b_new_only: int, c_old_only: int) -> float:
    """同初始摆位配对盲测的精确双侧 McNemar 检验（仅看结果不一致的配对 b 与 c）。"""
    n_disc = b_new_only + c_old_only
    if n_disc == 0:
        return 1.0
    k = min(b_new_only, c_old_only)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2 ** n_disc)
    return round(min(1.0, 2.0 * tail), 4)


def thermal_degradation_audit(
    stage_scores: np.ndarray,
    overload_flags: np.ndarray,
    cycle_blocks_sr: np.ndarray,
    max_drop_pp_per_20: float = 3.0,
) -> dict[str, float | bool]:
    """汇总真机四维评测：平均进度分、力安全过载率与百次连续循环热衰减斜率。"""
    xs = np.arange(len(cycle_blocks_sr), dtype=float)
    slope, _ = np.polyfit(xs, cycle_blocks_sr * 100.0, 1)
    return {
        "mean_progress": round(float(np.mean(stage_scores)), 4),
        "overload_rate_pct": round(float(np.mean(overload_flags)) * 100.0, 2),
        "thermal_drift_pp_per_20cycles": round(float(slope), 2),
        "endurance_pass": bool(slope >= -max_drop_pp_per_20),
    }


if __name__ == "__main__":
    print("正常拧紧差最后撤手:", score_staged_dexterous_trial(True, True, True, False, False))
    print("捏瘪纸杯安全归零:", score_staged_dexterous_trial(True, True, True, True, safety_violation=True))
    print("同初态配对 McNemar (b=10, c=1) p =", mcnemar_exact_pvalue(10, 1))
    stages = np.array([1.0, 1.0, 0.75, 0.50, 1.0, 0.75, 0.25, 1.0])
    over = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=bool)
    blocks = np.array([0.85, 0.82, 0.78, 0.74, 0.69])
    print("百次热衰减审计:", thermal_degradation_audit(stages, over, blocks))
