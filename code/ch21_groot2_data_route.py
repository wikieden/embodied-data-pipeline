"""第 21 章 · NVIDIA GR00T 2 数据路线全拆解：Human-1M、开源硬件三件套与 X-Adapt。

核心内容：
1. 三源预训练金字塔（Human-1M / UMI-10K / 6 源遥操作）的非比例重采样权重计算（灵巧手 18% 小时 -> 35% 样本权重）；
2. Human-1M-100K 生产质检通过率（561K 放行 vs 461K 拒收）与 UMI-10K 三级过滤漏斗（站侧 11% + Agent 16%）；
3. X-Adapt 四条零遥操迁移路线的条件路由（是否需要目标本体 play 数据、是否需要腕视图重投影）；
4. PB 级多模态数据摄取的 32K 变长打包利用率与解码吞吐估算。
"""
from __future__ import annotations


def compute_nonproportional_sampling(
    source_hours: dict[str, float],
    target_shares: dict[str, float],
) -> dict[str, dict[str, float]]:
    """计算各数据源的小时占比、目标采样占比及隐含重采样倍率（upweight factor）。"""
    total_h = sum(source_hours.values())
    out: dict[str, dict[str, float]] = {}
    for name, h in source_hours.items():
        hour_share = h / total_h
        sample_share = target_shares[name]
        out[name] = {
            "hours": h,
            "hour_share": round(hour_share, 4),
            "sample_share": round(sample_share, 4),
            "upweight_factor": round(sample_share / max(hour_share, 1e-9), 2),
        }
    return out


def umi10k_three_stage_yield(
    raw_hours: float,
    station_reject_rate: float = 0.11,
    agent_reject_rate: float = 0.16,
    human_audit_reject_rate: float = 0.02,
) -> dict[str, float]:
    """复现 GR00T 2 UMI-10K 三级过滤漏斗（站侧自动拒收 -> Agent 四维打分 -> 人工金标准审计）。"""
    after_station = raw_hours * (1.0 - station_reject_rate)
    after_agent = after_station * (1.0 - agent_reject_rate)
    final_usable = after_agent * (1.0 - human_audit_reject_rate)
    return {
        "raw_hours": raw_hours,
        "after_station_hours": round(after_station, 2),
        "after_agent_hours": round(after_agent, 2),
        "final_usable_hours": round(final_usable, 2),
        "overall_keep_rate": round(final_usable / max(raw_hours, 1e-9), 4),
    }


def select_xadapt_route(
    has_isomorphic_exoskeleton: bool,
    has_handheld_umi: bool,
    has_mocap_glove: bool,
    single_video_contact_rich: bool = False,
) -> dict[str, object]:
    """根据可用采集条件选择 GR00T 2 X-Adapt 零目标遥操迁移配方。"""
    if single_video_contact_rich:
        return {
            "route": "human_video_to_sim_to_real",
            "needs_robot_play_data": False,
            "needs_wrist_reprojection": False,
            "note": "单段人类视频 -> V2D 3D 重建 -> CHORD 仿真 RL 扰动扩 1.5k 条 -> 真机零样本",
        }
    if has_isomorphic_exoskeleton:
        return {
            "route": "dexumi_direct",
            "needs_robot_play_data": False,
            "needs_wrist_reprojection": False,
            "note": "1:1 同构外骨骼复刻关节/触觉/相机位姿 + 绿色底盘 WAM-Native Inpainting，零 play 数据即可后训练",
        }
    if has_handheld_umi:
        return {
            "route": "umi_to_target_arm",
            "needs_robot_play_data": True,
            "needs_wrist_reprojection": True,
            "note": "鱼眼腕图重渲染对齐目标相机几何 + 动作改写目标空间 + 与目标本体 play 数据联训",
        }
    if has_mocap_glove:
        return {
            "route": "human_glove_to_dexterous",
            "needs_robot_play_data": True,
            "needs_wrist_reprojection": False,
            "note": "头+腕 GMSL 对齐机器人位姿 + 指尖对指尖闭式 IK 重定向 + 1:1 采样目标本体 play 池",
        }
    return {
        "route": "pretrain_only_zero_shot",
        "needs_robot_play_data": False,
        "needs_wrist_reprojection": False,
        "note": "仅靠跨本体预训练零样本执行（Dexter-50 约 40%，加 1–5 条少样本可跃升至 71%–95%）",
    }


def estimate_packing_throughput(
    row_tokens: int = 32_768,
    fill_ratio: float = 0.945,
    naive_pad_fill_ratio: float = 0.58,
) -> dict[str, float]:
    """对比定长零填充与 GR00T 2 变长 token 打包（94.5% 填充率）的有效算力提升。"""
    effective_tokens_packed = row_tokens * fill_ratio
    effective_tokens_naive = row_tokens * naive_pad_fill_ratio
    return {
        "effective_tokens_packed": round(effective_tokens_packed, 1),
        "effective_tokens_naive": round(effective_tokens_naive, 1),
        "compute_speedup": round(fill_ratio / naive_pad_fill_ratio, 3),
    }


def demo() -> None:
    print("=== 第 21 章：NVIDIA GR00T 2 数据路线量化复盘 ===")
    teleop_h = {"YAM_gripper": 18737.0, "Sharpa_dex": 2890.0, "Wuji_dex": 1256.0, "G1_humanoid": 275.0, "DROID": 350.0}
    teleop_s = {"YAM_gripper": 0.616, "Sharpa_dex": 0.206, "Wuji_dex": 0.140, "G1_humanoid": 0.013, "DROID": 0.025}
    res = compute_nonproportional_sampling(teleop_h, teleop_s)
    for k, v in res.items():
        print(f"  {k}: 小时占比 {v['hour_share']*100:.1f}% -> 采样占比 {v['sample_share']*100:.1f}% (提权 {v['upweight_factor']}x)")

    print("Human-1M 生产通过率:", round(561.0 / (561.0 + 461.0), 4))
    print("UMI-10K 三级过滤 (14,000 h 原始):", umi10k_three_stage_yield(14_000.0))
    print("DexUMI 同构外骨骼路线:", select_xadapt_route(True, False, False))
    print("32K 变长打包算力增益:", estimate_packing_throughput())


if __name__ == "__main__":
    demo()
