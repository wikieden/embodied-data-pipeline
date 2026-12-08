"""第 22 章 · 机器人公司自建数据平台考量与快速起手模型捷径。

核心内容：
1. 平台容量规划器（H0 100h/月 -> H1 1,000h/月 -> H2 10,000h/月）：计算 VLM 语义质检并发槽、年增向量规模与 pgvector->Milvus 切换点；
2. 平台北极星指标树：新任务上线全成本、可用训练小时与单可用小时全成本核算；
3. 商用开源数据/模型许可证防火墙与快速冷启动方案生成器（按预算与周期输出 30/60/90 天最短路径）。
"""
from __future__ import annotations

import math


def plan_platform_capacity(
    monthly_raw_hours: float,
    rule_pass_rate: float = 0.70,
    vlm_slot_hours_per_video_hour: float = 1.4,
    segments_per_usable_hour: float = 540.0,
    vec_dim: int = 1024,
    safety_headroom: float = 1.5,
) -> dict[str, float | str]:
    """按月原始入湖小时数规划 VLM 并发槽、年度向量索引体量与底层组件切档建议。"""
    hours_to_vlm = monthly_raw_hours * rule_pass_rate
    monthly_vlm_slot_hours = hours_to_vlm * vlm_slot_hours_per_video_hour
    continuous_slots = math.ceil((monthly_vlm_slot_hours / 720.0) * safety_headroom)

    monthly_usable_hours = hours_to_vlm * 0.65
    yearly_vectors = monthly_usable_hours * 12.0 * segments_per_usable_hour
    yearly_vec_gb = (yearly_vectors * vec_dim * 4.0) / (1024.0**3)

    if yearly_vectors < 10_000_000:
        vector_db = "pgvector (PostgreSQL 扩展，零额外运维)"
    else:
        vector_db = "Milvus / Qdrant（已过 1e7 向量切换拐点）"

    if monthly_raw_hours <= 300:
        tier = "H0 (单机 + 1–2 GPU + Prefect 单实例)"
    elif monthly_raw_hours <= 3500:
        tier = "H1 (K8s + GPU 池 + 独立工作队列)"
    else:
        tier = "H2 (多隔离 GPU 池 + 高可用编排)"

    return {
        "tier": tier,
        "monthly_vlm_slot_hours": round(monthly_vlm_slot_hours, 1),
        "recommended_vlm_slots": float(continuous_slots),
        "yearly_vectors_million": round(yearly_vectors / 1e6, 2),
        "yearly_vector_gb": round(yearly_vec_gb, 2),
        "vector_db": vector_db,
    }


# 商用友好度审计表（严防 CC-BY-NC 污染商用权重）
OPEN_ASSETS: list[dict[str, str]] = [
    {"name": "PhysicalAI-Human-1M-100K", "kind": "dataset", "license": "CC-BY-4.0", "commercial": "yes", "role": "10万小时第一视角底座（原生 LeRobot v3）"},
    {"name": "Egocentric-10K", "kind": "dataset", "license": "Apache-2.0", "commercial": "yes", "role": "1万小时工业/日常第一视角视频"},
    {"name": "DROID / OXE (filtered)", "kind": "dataset", "license": "Apache-2.0/MIT", "commercial": "yes", "role": "多场景真机跨本体轨迹"},
    {"name": "YUBI (8,434h)", "kind": "dataset", "license": "CC-BY-4.0", "commercial": "yes", "role": "手指驱动同构夹爪硬件真值"},
    {"name": "AgiBot World 2026", "kind": "dataset", "license": "CC-BY-NC-SA-4.0", "commercial": "no", "role": "仅限研究分支与离线评测对照，禁入商用权重"},
    {"name": "OpenPI (pi0 / pi0.5)", "kind": "model", "license": "Apache-2.0", "commercial": "yes", "role": "流匹配 VLA 商用微调首选基座"},
    {"name": "SmolVLA (450M)", "kind": "model", "license": "Apache-2.0", "commercial": "yes", "role": "单卡快速验证与端侧低延迟起步"},
    {"name": "GR00T-DataHardwarePrototypes", "kind": "hardware", "license": "Apache-2.0/CC-BY", "commercial": "yes", "role": "GEAR UMI / DexUMI / Neck 全套开源 BOM 与 CAD"},
]


def filter_commercial_fast_start_stack(allow_noncommercial: bool = False) -> list[dict[str, str]]:
    """按商用合规红线筛选可直接用于快速起手的现成数据、模型与硬件原型。"""
    if allow_noncommercial:
        return list(OPEN_ASSETS)
    return [a for a in OPEN_ASSETS if a["commercial"] == "yes"]


def estimate_new_task_launch_cost(
    target_usable_hours: float,
    raw_pass_rate: float,
    capture_usd_per_raw_hour: float,
    platform_vlm_usd_per_usable_hour: float,
    human_review_usd_per_usable_hour: float,
    finetune_gpu_hours: float,
    gpu_usd_per_hour: float = 3.0,
) -> dict[str, float]:
    """计算平台北极星指标：单任务上线全成本与每可用训练小时综合成本。"""
    raw_hours_needed = target_usable_hours / max(raw_pass_rate, 1e-6)
    capture_cost = raw_hours_needed * capture_usd_per_raw_hour
    curation_cost = target_usable_hours * (platform_vlm_usd_per_usable_hour + human_review_usd_per_usable_hour)
    train_cost = finetune_gpu_hours * gpu_usd_per_hour
    total_cost = capture_cost + curation_cost + train_cost
    return {
        "raw_hours_needed": round(raw_hours_needed, 1),
        "total_launch_usd": round(total_cost, 2),
        "usd_per_usable_hour": round((capture_cost + curation_cost) / target_usable_hours, 2),
    }


def demo() -> None:
    print("=== 第 22 章：公司数据平台容量规划与快速冷启动捷径 ===")
    for h in (300.0, 3000.0, 30000.0):
        print(f"月原始入湖 {h:.0f} h ->", plan_platform_capacity(h))

    comm = filter_commercial_fast_start_stack(allow_noncommercial=False)
    print(f"商用安全起手资产共 {len(comm)} 项:", [x["name"] for x in comm])

    cost = estimate_new_task_launch_cost(
        target_usable_hours=50.0,
        raw_pass_rate=0.65,
        capture_usd_per_raw_hour=35.0,
        platform_vlm_usd_per_usable_hour=4.0,
        human_review_usd_per_usable_hour=8.0,
        finetune_gpu_hours=40.0,
    )
    print("单新任务 50h 上线全成本:", cost)


if __name__ == "__main__":
    demo()
