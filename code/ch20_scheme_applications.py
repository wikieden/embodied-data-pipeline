"""第 20 章 · 数据采集方案应用：七因子配型、换代存活投影与多场景演进门。

核心内容：
1. 七因子（F1–F7，含 F6 硬件换代存活度、F7 遮挡/恶劣工况抗干扰）场景加权装备选型；
2. 跨代动作多视图兼容投影（多指两节同构手对捏间距 -> 二指夹爪归一化开合度）；
3. 开环物理回放门（Physical Replay Gate >= 90%）与特征分布距离验收；
4. 按数据门触发的 P-α -> P-β -> P-γ 演进与商业站点班次吞吐 ROI 核算。
"""
from __future__ import annotations

import numpy as np


# 五件套采集装备的七因子基准能力画像（1-5 分）
# (F1 观测同构, F2 动作真值, F3 力/接触, F4 规模经济, F5 任务广度, F6 换代存活, F7 遮挡抗干扰)
KIT_PROFILES: dict[str, dict[str, float]] = {
    "D1_isomorphic_wearable": {"F1": 4.9, "F2": 4.7, "F3": 4.6, "F4": 3.8, "F5": 3.2, "F6": 4.5, "F7": 4.7},
    "D2_controlled_headset":  {"F1": 2.0, "F2": 2.2, "F3": 1.0, "F4": 4.4, "F5": 5.0, "F6": 4.8, "F7": 1.6},
    "D3_phone_crowd":         {"F1": 1.5, "F2": 1.8, "F3": 1.0, "F4": 5.0, "F5": 5.0, "F6": 4.9, "F7": 1.3},
    "D4_teleop_station":      {"F1": 5.0, "F2": 5.0, "F3": 4.8, "F4": 1.2, "F5": 3.5, "F6": 3.8, "F7": 4.8},
    "D5_fleet_recorder":      {"F1": 5.0, "F2": 5.0, "F3": 4.8, "F4": 3.6, "F5": 2.8, "F6": 3.8, "F7": 4.9},
}

SCENARIO_WEIGHTS: dict[str, dict[str, float]] = {
    "structured_factory":      {"F1": 0.22, "F2": 0.25, "F3": 0.22, "F4": 0.08, "F5": 0.05, "F6": 0.08, "F7": 0.10},
    "commercial_deformable":   {"F1": 0.22, "F2": 0.20, "F3": 0.16, "F4": 0.12, "F5": 0.06, "F6": 0.10, "F7": 0.14},
    "open_household":          {"F1": 0.10, "F2": 0.12, "F3": 0.08, "F4": 0.25, "F5": 0.25, "F6": 0.15, "F7": 0.05},
    "dexterous_research_lab":  {"F1": 0.20, "F2": 0.25, "F3": 0.20, "F4": 0.08, "F5": 0.10, "F6": 0.07, "F7": 0.10},
}


def score_capture_kits_for_scenario(scenario: str) -> list[tuple[str, float]]:
    """按目标场景七因子权重给五件套采集装备打分排序。"""
    weights = SCENARIO_WEIGHTS[scenario]
    scored = []
    for kit, prof in KIT_PROFILES.items():
        s = sum(weights[f] * prof[f] for f in weights)
        scored.append((kit, round(s, 3)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def project_multifinger_to_gripper_view(
    thumb_tip_xyz: np.ndarray,
    index_tip_xyz: np.ndarray,
    max_gripper_opening_m: float = 0.090,
) -> float:
    """F6 硬件换代存活：将多指同构手的拇-食对捏三维间距投影为二指兼容开合度 [0, 1]。"""
    dist_m = float(np.linalg.norm(thumb_tip_xyz - index_tip_xyz))
    return float(np.clip(dist_m / max_gripper_opening_m, 0.0, 1.0))


def check_physical_replay_gate(
    replay_successes: int,
    replay_trials: int,
    visual_feature_l2: float,
    grip_force_calib_err: float,
    min_replay_sr: float = 0.90,
    max_feature_l2: float = 0.25,
    max_force_err: float = 0.10,
) -> dict[str, float | bool]:
    """同构采集器开环物理回放门验收（Physical Replay Gate）。"""
    replay_sr = replay_successes / max(replay_trials, 1)
    passed = (
        replay_sr >= min_replay_sr
        and visual_feature_l2 <= max_feature_l2
        and grip_force_calib_err <= max_force_err
    )
    return {
        "replay_sr": replay_sr,
        "visual_feature_l2": visual_feature_l2,
        "grip_force_calib_err": grip_force_calib_err,
        "passed": passed,
    }


def evaluate_curriculum_stage_gate(
    isomorphic_hours: float,
    video_hours: float,
    generalization_probe_passed: bool,
    heldout_site_beats_external: bool = False,
) -> dict[str, object]:
    """按数据门（而非日历）裁决 P-α / P-β / P-γ 演进阶段。"""
    total_hours = isomorphic_hours + video_hours
    if total_hours < 1000.0 or (generalization_probe_passed and total_hours < 5000.0):
        return {
            "stage": "P-alpha",
            "model_action": "外取开源基座后训练（如 pi0.5 + VLM 大脑），先跑通商用站点 ROI",
            "enable_wam_future_pred": False,
        }
    if total_hours < 5000.0 or not heldout_site_beats_external:
        return {
            "stage": "P-beta",
            "model_action": "启动自有 S 档预训练（1e3–5e3 h），在留出物体与留出站点上超越外取基座",
            "enable_wam_future_pred": False,
        }
    return {
        "stage": "P-gamma",
        "model_action": "升级 M 档（2–4B）并打开未来帧联合预测（WAM）开关，向开放家庭扩展",
        "enable_wam_future_pred": True,
    }


def evaluate_commercial_shift_roi(
    cycle_rate_per_hour: float,
    quality_pass_rate: float,
    shift_hours: float,
    target_deliverables_per_shift: float,
) -> dict[str, float | bool]:
    """商业驻场班次可交付吞吐 ROI 核对（如 18 h 班次 1,500 件可交付门槛）。"""
    deliverable_per_hour = cycle_rate_per_hour * quality_pass_rate
    shift_deliverables = deliverable_per_hour * shift_hours
    return {
        "deliverable_per_hour": deliverable_per_hour,
        "shift_deliverables": shift_deliverables,
        "roi_crossed": shift_deliverables >= target_deliverables_per_shift,
    }


def demo() -> None:
    print("=== 第 20 章：七因子配型、换代存活投影与商用演进门 ===")
    for sc in ("commercial_deformable", "open_household"):
        print(f"场景 {sc} 装备排序:", score_capture_kits_for_scenario(sc)[:3])

    opening = project_multifinger_to_gripper_view(np.array([0.0, 0.0, 0.0]), np.array([0.036, 0.027, 0.0]), 0.090)
    print(f"多指对捏间距 45 mm -> 二指兼容开合度: {opening:.3f}")

    gate = check_physical_replay_gate(28, 30, visual_feature_l2=0.18, grip_force_calib_err=0.06)
    print("开环物理回放门:", gate)

    print("数据门阶段 (P-beta):", evaluate_curriculum_stage_gate(650.0, 550.0, generalization_probe_passed=False))
    print("商业班次 ROI (95件/h × 93% × 18h):", evaluate_commercial_shift_roi(95.0, 0.93, 18.0, 1500.0))


if __name__ == "__main__":
    demo()
