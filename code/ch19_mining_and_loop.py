"""第 19 章 · 片段级挖掘、跨源合成与三分支回流诊断闭环。

核心内容：
1. 三级片段挖掘（结构化过滤排除 held-out -> Embedding 余弦召回 -> 方向/手别/成败敏感交叉 Rerank 精排）与成对难查询 Top-1 评测；
2. 人类视频 -> 机器人演示合成的专属 QC 门与单位 GPU 成本经济熔断；
3. ⑨ 回流闭环三分支归因诊断（缺数据 / 被质检误杀 / 标注冲突）与不可变 Loop 账本（再评测不涨即回退）。
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClipRecord:
    clip_id: str
    task: str
    hand: str          # "left" | "right" | "bimanual"
    direction: str     # "cw" | "ccw" | "left_to_right" | "right_to_left"
    outcome: str       # "success" | "failure"
    split: str         # "train" | "held_out"
    qc_status: str     # "pass" | "reject_qc" | "flag"
    embedding: np.ndarray


class ThreeStageMiner:
    """⑤ 片段挖掘：结构化过滤 -> 双塔 Embedding 召回 -> 细节敏感交叉精排 Rerank。"""

    def __init__(self, records: list[ClipRecord]):
        self.records = records

    def query(
        self,
        query_emb: np.ndarray,
        target_task: str,
        target_hand: str,
        target_direction: str,
        target_outcome: str,
        top_k_recall: int = 5,
        use_rerank: bool = True,
        include_held_out: bool = False,
    ) -> list[tuple[str, float]]:
        # Stage 1: 结构化过滤（默认严格排除 held_out 与 reject_qc，堵死评测泄漏）
        pool = [
            r for r in self.records
            if r.task == target_task
            and r.qc_status == "pass"
            and (include_held_out or r.split != "held_out")
        ]
        if not pool:
            return []

        # Stage 2: 双塔 Embedding 余弦召回（只看语义大致相似，往往分不清左右手与顺逆时针）
        q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-12)
        recalled: list[tuple[ClipRecord, float]] = []
        for r in pool:
            v_norm = r.embedding / (np.linalg.norm(r.embedding) + 1e-12)
            sim = float(np.dot(q_norm, v_norm))
            recalled.append((r, sim))
        recalled.sort(key=lambda x: x[1], reverse=True)
        candidates = recalled[:top_k_recall]

        if not use_rerank:
            return [(r.clip_id, sim) for r, sim in candidates]

        # Stage 3: 交叉编码器精排（显式区分手别、运动方向与成败结果）
        reranked: list[tuple[str, float]] = []
        for r, sim in candidates:
            bonus = 0.0
            bonus += 0.35 if r.hand == target_hand else -0.35
            bonus += 0.35 if r.direction == target_direction else -0.35
            bonus += 0.30 if r.outcome == target_outcome else -0.30
            reranked.append((r.clip_id, sim + bonus))
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked


def evaluate_synthesis_economics(
    raw_human_hours: float,
    expansion_factor: float,
    hand_residue_rate: float,
    reproj_error_px: float,
    ik_feasible_rate: float,
    gpu_hours_per_synth_hour: float,
    gpu_usd_per_hour: float,
    equiv_device_usd_per_hour: float,
    max_residue_rate: float = 0.05,
    max_reproj_error_px: float = 6.0,
) -> dict[str, float | bool | str]:
    """评估人类视频->机器人深度合成的专属 QC 通过率与成本熔断门。"""
    qc_pass = (hand_residue_rate <= max_residue_rate) and (reproj_error_px <= max_reproj_error_px)
    gross_synth_hours = raw_human_hours * expansion_factor
    usable_pass_rate = ik_feasible_rate * max(0.0, 1.0 - hand_residue_rate) if qc_pass else 0.0
    usable_synth_hours = gross_synth_hours * usable_pass_rate
    total_gpu_cost = gross_synth_hours * gpu_hours_per_synth_hour * gpu_usd_per_hour
    usd_per_usable_hour = total_gpu_cost / usable_synth_hours if usable_synth_hours > 0 else float("inf")
    economic_pass = qc_pass and (usd_per_usable_hour <= equiv_device_usd_per_hour)

    if not qc_pass:
        decision = "reject_synthesis_qc"
    elif not economic_pass:
        decision = "halt_scale_cost_exceeded"
    else:
        decision = "approve_long_tail_synthesis"

    return {
        "gross_synth_hours": gross_synth_hours,
        "usable_synth_hours": usable_synth_hours,
        "usd_per_usable_hour": usd_per_usable_hour,
        "qc_pass": qc_pass,
        "economic_pass": economic_pass,
        "decision": decision,
    }


def diagnose_failure_cluster(
    near_total_neighbors: int,
    near_rejected_qc: int,
    near_label_disagreements: int,
    min_support_neighbors: int = 30,
    over_filter_ratio: float = 0.40,
    mislabel_ratio: float = 0.25,
) -> dict[str, float | str]:
    """⑨ 回流闭环核心诊断：把失败簇归因到「缺数据 / 被误杀 / 标错」三分支。"""
    pass_neighbors = max(0, near_total_neighbors - near_rejected_qc)
    reject_ratio = near_rejected_qc / max(near_total_neighbors, 1)
    disagree_ratio = near_label_disagreements / max(pass_neighbors, 1)

    if near_total_neighbors < min_support_neighbors:
        return {
            "branch": "missing_data",
            "action": "dispatch_collection_quota_or_synthesis_seed",
            "reject_ratio": reject_ratio,
            "disagree_ratio": disagree_ratio,
        }
    if reject_ratio >= over_filter_ratio:
        return {
            "branch": "over_filtered",
            "action": "run_qc_threshold_ablation",
            "reject_ratio": reject_ratio,
            "disagree_ratio": disagree_ratio,
        }
    if disagree_ratio >= mislabel_ratio:
        return {
            "branch": "mislabeled",
            "action": "adjudicate_spec_and_offline_remap",
            "reject_ratio": reject_ratio,
            "disagree_ratio": disagree_ratio,
        }
    return {
        "branch": "missing_data",
        "action": "reweight_and_add_targeted_hard_negatives",
        "reject_ratio": reject_ratio,
        "disagree_ratio": disagree_ratio,
    }


def evaluate_loop_commit(
    before_sr: float,
    after_sr: float,
    p_value: float,
    min_effect_pp: float = 5.0,
    alpha: float = 0.05,
) -> dict[str, float | str]:
    """不可变 loop 账本提交裁决：新版本再评测不显著涨分（<5 pp 或 p>=0.05）一律回退。"""
    gain_pp = (after_sr - before_sr) * 100.0
    if gain_pp >= min_effect_pp and p_value < alpha:
        return {"decision": "commit", "gain_pp": gain_pp, "p_value": p_value}
    return {"decision": "rollback", "gain_pp": gain_pp, "p_value": p_value}


def demo() -> None:
    print("=== 第 19 章：片段挖掘、合成熔断与三分支诊断闭环 ===")
    base = np.array([1.0, 0.2, 0.1, 0.0])
    recs = [
        ClipRecord("c1_wrong_dir", "unscrew_cap", "right", "cw", "success", "train", "pass", base + np.array([0.0, 0.01, 0.0, 0.0])),
        ClipRecord("c2_target", "unscrew_cap", "right", "ccw", "success", "train", "pass", base + np.array([0.0, 0.08, 0.0, 0.0])),
        ClipRecord("c3_heldout", "unscrew_cap", "right", "ccw", "success", "held_out", "pass", base),
    ]
    miner = ThreeStageMiner(recs)
    print("仅 Embedding 召回 Top-1:", miner.query(base, "unscrew_cap", "right", "ccw", "success", use_rerank=False)[0])
    print("加 Rerank 精排 Top-1:", miner.query(base, "unscrew_cap", "right", "ccw", "success", use_rerank=True)[0])

    syn = evaluate_synthesis_economics(
        raw_human_hours=100.0,
        expansion_factor=8.0,
        hand_residue_rate=0.03,
        reproj_error_px=4.2,
        ik_feasible_rate=0.80,
        gpu_hours_per_synth_hour=4.5,
        gpu_usd_per_hour=3.0,
        equiv_device_usd_per_hour=35.0,
    )
    print("合成经济性:", syn)

    for case in [(18, 2, 1), (80, 48, 3), (80, 10, 28)]:
        print(f"反查 {case} ->", diagnose_failure_cluster(*case))
    print("闭环提交裁决:", evaluate_loop_commit(0.62, 0.71, 0.018))


if __name__ == "__main__":
    demo()
