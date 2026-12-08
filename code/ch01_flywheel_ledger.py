"""第 01 章代码对照：四轨数据飞轮的等效小时、成本与存储账本。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackSpec:
    name: str
    cost_per_raw_hour_usd: float
    pass_rate: float          # 过审率（raw -> usable）
    efficiency_eta: float     # 相对真机精策划小时的等效折算系数 η_k
    gb_per_raw_hour: float    # 原始录制每小时存储占用 (GB)


DEFAULT_TRACKS: dict[str, TrackSpec] = {
    "robot": TrackSpec("robot", cost_per_raw_hour_usd=180.0, pass_rate=0.75, efficiency_eta=1.00, gb_per_raw_hour=11.5),
    "device": TrackSpec("device", cost_per_raw_hour_usd=35.0, pass_rate=0.65, efficiency_eta=0.55, gb_per_raw_hour=6.0),
    "human": TrackSpec("human", cost_per_raw_hour_usd=8.0, pass_rate=0.50, efficiency_eta=0.12, gb_per_raw_hour=1.6),
    "sim": TrackSpec("sim", cost_per_raw_hour_usd=2.5, pass_rate=0.85, efficiency_eta=0.20, gb_per_raw_hour=3.2),
}


def compute_flywheel_ledger(
    raw_hours: dict[str, float],
    specs: dict[str, TrackSpec] = DEFAULT_TRACKS,
) -> dict[str, float]:
    """计算四轨采集方案的总成本、过审小时、等效训练小时与总存储量。"""
    total_cost = 0.0
    total_usable_h = 0.0
    total_eff_h = 0.0
    total_storage_tb = 0.0
    for k, h_raw in raw_hours.items():
        sp = specs[k]
        h_use = h_raw * sp.pass_rate
        h_eff = h_use * sp.efficiency_eta
        total_cost += h_raw * sp.cost_per_raw_hour_usd
        total_usable_h += h_use
        total_eff_h += h_eff
        total_storage_tb += (h_raw * sp.gb_per_raw_hour) / 1000.0
    return {
        "total_cost_usd": round(total_cost, 2),
        "usable_hours": round(total_usable_h, 2),
        "effective_hours": round(total_eff_h, 2),
        "cost_per_effective_hour_usd": round(total_cost / total_eff_h, 2) if total_eff_h > 0 else 0.0,
        "storage_tb": round(total_storage_tb, 3),
    }


def compare_single_vs_four_track(budget_usd: float = 30_000.0) -> dict[str, dict[str, float]]:
    """同为 3 万美元预算：纯真机遥操作 vs 四轨协同配比。"""
    pure_robot = {"robot": budget_usd / DEFAULT_TRACKS["robot"].cost_per_raw_hour_usd}
    hybrid = {"robot": 50.0, "device": 260.0, "human": 1000.0, "sim": 1560.0}
    return {
        "pure_robot": compute_flywheel_ledger(pure_robot),
        "four_track": compute_flywheel_ledger(hybrid),
    }


if __name__ == "__main__":
    res = compare_single_vs_four_track(30_000.0)
    for name, row in res.items():
        print(f"{name:12s} -> {row}")
