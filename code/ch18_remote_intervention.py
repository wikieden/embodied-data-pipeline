"""第 18 章 · 远程介入、渐进式自主定档与车队坐席调度。

核心内容：
1. 跨网远程介入模式选择（连续遥操 vs 航点/语义辅助 vs 200 ms 心跳急停）；
2. 1:N 远程坐席池 Erlang-C 排队与单任务人工摊销成本；
3. D5 车队 5 min 环形缓冲 [-30 s, +60 s] 触发窗口合并与上传优先级；
4. T0（全遥操）/ T1（共享自主）/ T2（全自主）按「任务簇 × 站点」晋降档状态机。
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def select_intervention_mode(
    rtt_ms: float,
    jitter_ms: float,
    heartbeat_age_ms: float,
    ood_level: int = 2,
) -> str:
    """根据网络往返时延、抖动、心跳间隔与 OOD 分级选择远程处置模式。

    规则：
    - 心跳丢失 > 200 ms 或 OOD 三级或有效往返时延 > 500 ms -> "estop"（硬件安全停机）
    - OOD 一级 -> "slowdown_replan"（端侧降速重规划，不惊动远程坐席）
    - 有效往返时延 rtt_ms + 2 * jitter_ms <= 150 ms -> "continuous_teleop"（连续高频远程遥操）
    - 150 ms < 有效往返时延 <= 500 ms -> "waypoint_assist"（端侧阻抗锁位 + 远程航点/抓取点指派）
    """
    if heartbeat_age_ms > 200.0 or ood_level >= 3:
        return "estop"
    if ood_level <= 1:
        return "slowdown_replan"
    effective_rtt = rtt_ms + 2.0 * jitter_ms
    if effective_rtt > 500.0:
        return "estop"
    if effective_rtt <= 150.0:
        return "continuous_teleop"
    return "waypoint_assist"


def erlang_c_wait_prob(
    num_robots: int,
    ipk: float,
    tasks_per_robot_hour: float,
    handle_sec: float,
    num_operators: int,
    max_wait_sec: float = 15.0,
) -> dict[str, float]:
    """计算 1:N 远程坐席池的 Erlang-C 排队指标。

    参数：
        num_robots: 在线运行机器人台数 M
        ipk: 每 1,000 次任务触发远程干预的次数（Interventions Per 1,000 Tasks）
        tasks_per_robot_hour: 单台机器人每小时完成的任务次数
        handle_sec: 单次远程介入平均处置时长（秒）
        num_operators: 并发远程坐席人数 K
        max_wait_sec: SLA 允许的最大排队等待时长（秒）
    """
    arrival_rate_per_hour = num_robots * tasks_per_robot_hour * (ipk / 1000.0)
    mu_per_hour = 3600.0 / handle_sec
    traffic_erlang = arrival_rate_per_hour / mu_per_hour
    if num_operators <= traffic_erlang:
        return {
            "traffic_erlang": traffic_erlang,
            "utilization": traffic_erlang / max(num_operators, 1),
            "p_queue": 1.0,
            "p_wait_exceed": 1.0,
            "avg_wait_sec": math.inf,
            "fan_out_ratio": num_robots / max(num_operators, 1),
        }

    rho = traffic_erlang / num_operators
    sum_terms = sum((traffic_erlang**n) / math.factorial(n) for n in range(num_operators))
    last_term = ((traffic_erlang**num_operators) / math.factorial(num_operators)) * (1.0 / (1.0 - rho))
    p_queue = last_term / (sum_terms + last_term)

    service_rate_per_sec = 1.0 / handle_sec
    p_wait_exceed = p_queue * math.exp(-(num_operators - traffic_erlang) * service_rate_per_sec * max_wait_sec)
    avg_wait_sec = p_queue / ((num_operators - traffic_erlang) * service_rate_per_sec)

    return {
        "traffic_erlang": traffic_erlang,
        "utilization": rho,
        "p_queue": p_queue,
        "p_wait_exceed": p_wait_exceed,
        "avg_wait_sec": avg_wait_sec,
        "fan_out_ratio": num_robots / num_operators,
    }


def min_operators_for_sla(
    num_robots: int,
    ipk: float,
    tasks_per_robot_hour: float,
    handle_sec: float,
    max_wait_sec: float = 15.0,
    max_exceed_prob: float = 0.05,
    operator_hourly_usd: float = 24.0,
) -> dict[str, float]:
    """搜索满足排队 SLA 红线的最小并发坐席人数，并核算单任务远程人力摊销成本。"""
    k = 1
    while True:
        stats = erlang_c_wait_prob(
            num_robots=num_robots,
            ipk=ipk,
            tasks_per_robot_hour=tasks_per_robot_hour,
            handle_sec=handle_sec,
            num_operators=k,
            max_wait_sec=max_wait_sec,
        )
        if stats["p_wait_exceed"] <= max_exceed_prob:
            total_tasks_per_hour = num_robots * tasks_per_robot_hour
            cost_per_task_usd = (k * operator_hourly_usd) / total_tasks_per_hour
            return {
                "min_operators": float(k),
                "fan_out_ratio": num_robots / k,
                "p_wait_exceed": stats["p_wait_exceed"],
                "avg_wait_sec": stats["avg_wait_sec"],
                "traffic_erlang": stats["traffic_erlang"],
                "cost_per_task_usd": cost_per_task_usd,
            }
        k += 1


@dataclass(frozen=True)
class TriggerEvent:
    ts_sec: float
    kind: str  # "intervention" | "ood" | "failure" | "success"


class RingBufferFreezer:
    """D5 车队回流录制器：5 min 环形缓冲 + [-30 s, +60 s] 触发窗口合并与上传优先级排序。"""

    def __init__(self, pre_sec: float = 30.0, post_sec: float = 60.0, buffer_capacity_sec: float = 300.0):
        self.pre_sec = pre_sec
        self.post_sec = post_sec
        self.buffer_capacity_sec = buffer_capacity_sec

    def freeze_windows(self, events: list[TriggerEvent], episode_duration_sec: float) -> list[dict[str, float | str]]:
        """将高价值触发事件扩展为 [-30 s, +60 s] 窗口，合并重叠窗口并按上传优先级排序。"""
        priority_map = {"intervention": 1, "ood": 2, "failure": 2, "success": 3}
        raw_windows: list[tuple[float, float, int, str]] = []
        for ev in events:
            if ev.kind == "success":
                continue
            start = max(0.0, ev.ts_sec - self.pre_sec)
            end = min(episode_duration_sec, ev.ts_sec + self.post_sec)
            raw_windows.append((start, end, priority_map.get(ev.kind, 3), ev.kind))

        raw_windows.sort(key=lambda x: x[0])
        merged: list[list] = []
        for start, end, prio, kind in raw_windows:
            if not merged or start > merged[-1][1]:
                merged.append([start, end, prio, kind])
            else:
                merged[-1][1] = max(merged[-1][1], end)
                if prio < merged[-1][2]:
                    merged[-1][2] = prio
                    merged[-1][3] = kind

        merged.sort(key=lambda x: (x[2], x[0]))
        return [
            {
                "start_sec": w[0],
                "end_sec": w[1],
                "duration_sec": w[1] - w[0],
                "priority": float(w[2]),
                "primary_kind": w[3],
            }
            for w in merged
        ]


def wilson_lower_bound(successes: int, trials: int, z: float = 1.96) -> float:
    """95% Wilson 置信下界（用于渐进式自主晋档门）。"""
    if trials <= 0:
        return 0.0
    p = successes / trials
    denom = 1.0 + (z * z) / trials
    center = p + (z * z) / (2.0 * trials)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * trials)) / trials)
    return max(0.0, (center - margin) / denom)


def evaluate_tier_transition(
    current_tier: str,
    eval_successes: int,
    eval_trials: int,
    weekly_ipk: list[float],
    prev_week_ipk: float,
    curr_week_ipk: float,
    checklist_passed: bool,
    is_new_checkpoint: bool = False,
    t1_wilson_min: float = 0.75,
    t2_wilson_min: float = 0.90,
    t1_ipk_max: float = 50.0,
    t2_ipk_max: float = 10.0,
    consecutive_weeks: int = 2,
) -> dict[str, object]:
    """按「任务簇 × 站点」评估渐进式自主（T0 / T1 / T2）晋档、保持或降档决策。"""
    w_lb = wilson_lower_bound(eval_successes, eval_trials)
    wow_growth = (curr_week_ipk - prev_week_ipk) / max(prev_week_ipk, 1e-6)

    # 降档优先检查：周环比接管率恶化 > 30% 或统计下界跌破当前档线
    if current_tier == "T2" and (wow_growth > 0.30 or w_lb < t2_wilson_min):
        return {
            "next_tier": "T1",
            "action": "demote",
            "trigger_stage_d": True,
            "wilson_lb": w_lb,
            "wow_growth": wow_growth,
            "reason": "接管率周环比恶化超 30% 或 Wilson 下界跌破 T2 门槛，自动降回 T1 并开启 Stage D 后训练",
        }
    if current_tier == "T1" and (wow_growth > 0.30 or w_lb < t1_wilson_min):
        return {
            "next_tier": "T0",
            "action": "demote",
            "trigger_stage_d": True,
            "wilson_lb": w_lb,
            "wow_growth": wow_growth,
            "reason": "T1 共享自主阶段异常退化，退回 T0 全遥操并写回流 loop 账本",
        }

    # 新 checkpoint 不得直接继承 T2，必须先在 T1 复核
    if is_new_checkpoint and current_tier == "T2":
        return {
            "next_tier": "T1",
            "action": "verify_new_checkpoint",
            "trigger_stage_d": False,
            "wilson_lb": w_lb,
            "wow_growth": wow_growth,
            "reason": "新 checkpoint 先降入 T1 复核，严禁直接继承上一版的 T2 档位",
        }

    recent = weekly_ipk[-consecutive_weeks:]
    if current_tier == "T0":
        if checklist_passed and w_lb >= t1_wilson_min and len(recent) == consecutive_weeks and all(x <= t1_ipk_max for x in recent):
            return {
                "next_tier": "T1",
                "action": "promote",
                "trigger_stage_d": False,
                "wilson_lb": w_lb,
                "wow_growth": wow_growth,
                "reason": "通过 T0 → T1 晋档门，进入共享自主（1:N 远程监看）",
            }
    elif current_tier == "T1":
        if checklist_passed and w_lb >= t2_wilson_min and len(recent) == consecutive_weeks and all(x <= t2_ipk_max for x in recent):
            return {
                "next_tier": "T2",
                "action": "promote",
                "trigger_stage_d": False,
                "wilson_lb": w_lb,
                "wow_growth": wow_growth,
                "reason": "连续达标，晋升 T2 全自主（成功轨迹按 20% 抽样上传）",
            }

    return {
        "next_tier": current_tier,
        "action": "hold",
        "trigger_stage_d": False,
        "wilson_lb": w_lb,
        "wow_growth": wow_growth,
        "reason": "维持当前档位继续积累观测",
    }


def demo() -> None:
    print("=== 第 18 章：远程介入、渐进式自主与 Erlang-C 坐席排班 ===")
    for rtt, jit, hb in [(90, 15, 40), (220, 25, 50), (110, 10, 230)]:
        print(f"RTT={rtt}ms, jitter={jit}ms, hb={hb}ms -> {select_intervention_mode(rtt, jit, hb)}")

    res = min_operators_for_sla(
        num_robots=60,
        ipk=25.0,
        tasks_per_robot_hour=40.0,
        handle_sec=90.0,
        max_wait_sec=15.0,
        max_exceed_prob=0.05,
        operator_hourly_usd=24.0,
    )
    print(f"60台车队 (IPK=25, A={res['traffic_erlang']:.2f} Erlang) -> 最小坐席 K={int(res['min_operators'])} "
          f"(人机比 1:{res['fan_out_ratio']:.0f}), P(等待>15s)={res['p_wait_exceed']*100:.2f}%, "
          f"单任务远程人力=${res['cost_per_task_usd']:.4f} USD")

    freezer = RingBufferFreezer()
    wins = freezer.freeze_windows(
        [TriggerEvent(100.0, "ood"), TriggerEvent(135.0, "intervention"), TriggerEvent(250.0, "success")],
        episode_duration_sec=300.0,
    )
    print("固化上传窗口:", wins)

    dec = evaluate_tier_transition("T1", 96, 100, [8.5, 7.2], 8.5, 7.2, checklist_passed=True)
    print("定档决策:", dec)


if __name__ == "__main__":
    demo()
