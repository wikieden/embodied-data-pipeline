"""第 10 章代码对照：早期骨化缩放损失模型、S/M/L 模型档位选型与训练期部署延迟偏移对齐。"""
from __future__ import annotations

import numpy as np


def ossification_loss(data_hours: float, params_b: float) -> float:
    """模拟容量下界 + 早期骨化相变：L(D, N) = L_inf + (D_c / D)^alpha + (N_c / N)^beta。"""
    l_inf = 0.12
    data_term = (250.0 / max(data_hours, 1.0)) ** 0.32
    cap_floor = (0.45 / max(params_b, 0.1)) ** 0.65
    return round(l_inf + data_term + cap_floor, 4)


def recommend_model_tier(effective_hours: float) -> dict[str, str]:
    """按等效数据小时数推荐模型参数档位与训练策略。"""
    if effective_hours < 1_000:
        return {"tier": "S (0.5B 级)", "strategy": "微调开源基座（SmolVLA / openpi LoRA），不启动 0->1 预训练"}
    if effective_hours < 10_000:
        return {"tier": "M (2–4B 级)", "strategy": "3–5 万 GPU·h 跨具身预训练（离散梯度桥 -> 流匹配部署头）"}
    return {"tier": "L (7B+ 级)", "strategy": "大规模跨具身预训练 + 3–12 s 物理上下文少样本提示"}


def apply_latency_shift_indices(
    num_steps: int,
    control_hz: float = 200.0,
    deploy_latency_ms: float = 35.0,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Helix 式延迟对齐：在训练期把观测帧 idx 与未来 +k 步的动作帧配对，抵消真实推理延迟。"""
    shift_steps = int(round((deploy_latency_ms / 1000.0) * control_hz))
    obs_idx = np.arange(0, max(0, num_steps - shift_steps))
    act_idx = obs_idx + shift_steps
    return shift_steps, obs_idx, act_idx


if __name__ == "__main__":
    for d in (300.0, 3_000.0, 30_000.0):
        print(
            f"D={d:7.0f}h -> 0.5B:{ossification_loss(d, 0.5):.4f}  "
            f"3B:{ossification_loss(d, 3.0):.4f}  7B:{ossification_loss(d, 7.0):.4f}  "
            f"推荐:{recommend_model_tier(d)['tier']}"
        )
    k, obs_i, act_i = apply_latency_shift_indices(100, control_hz=200.0, deploy_latency_ms=35.0)
    print(f"200 Hz 下 35 ms 延迟偏移步数 k={k}，配对样例 obs[{obs_i[0]}]->act[{act_i[0]}]")
