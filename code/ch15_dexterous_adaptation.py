"""第 15 章代码对照：指尖雅可比接触加权损失 L_dex、L0–L3 灵巧适配选型与高频残差阻抗合成。"""
from __future__ import annotations

import numpy as np


def jacobian_contact_weighted_loss(
    q_pred: np.ndarray,
    q_gt: np.ndarray,
    tip_pred_mm: np.ndarray,
    tip_gt_mm: np.ndarray,
    contact_mask: np.ndarray,
    gamma: float = 3.0,
    lambda_tip: float = 0.5,
) -> dict[str, float]:
    """对比均匀关节 MSE 与「指尖 FK + 接触阶段放大 (1 + gamma * c_t)」灵巧适配损失。"""
    joint_sq = np.sum((q_pred - q_gt) ** 2, axis=-1)
    tip_sq = np.sum((tip_pred_mm - tip_gt_mm) ** 2, axis=-1)
    uniform_mse = float(np.mean(joint_sq))
    weights = 1.0 + gamma * contact_mask.astype(float)
    dex_loss = float(np.mean(weights * (joint_sq + lambda_tip * tip_sq)))
    return {"uniform_joint_mse": round(uniform_mse, 4), "dex_contact_loss": round(dex_loss, 4)}


def select_hand_adaptation_recipe(
    target_robot_demos: int,
    has_human_pretrain_base: bool,
    contact_dense_task: bool,
) -> str:
    """按可用真机条数、人类视频底座与任务接触密度推荐 L0–L3 适配配方。"""
    if target_robot_demos == 0:
        return "L0: 免重训顶层 VLM 编排验收 + 功能部位指点"
    if contact_dense_task:
        return "L3: L1/L2 模仿打底 + HIL-SERL 高频触觉残差阻抗 RL / 块级优势重加权"
    if has_human_pretrain_base and target_robot_demos <= 200:
        return "L2: 人类视频预训练底座（EgoScale 式）+ 少样本真机桥接中训练"
    return "L1: 冻结 VLM 主干 + 换具身 MLP 动作头 / 96D 掩码槽位 LoRA 微调"


def blend_chunk_with_residual_rl(
    q_base: np.ndarray,
    delta_q_raw: np.ndarray,
    delta_limit: float = 0.05,
) -> np.ndarray:
    """高频触觉残差合成：把 RL 残差严格限幅在 [-delta_limit, +delta_limit] 后叠加到基础 VLA 动作块。"""
    return np.round(q_base + np.clip(delta_q_raw, -delta_limit, delta_limit), 4)


if __name__ == "__main__":
    q_p = np.array([[0.1, 0.2], [0.1, 0.25]])
    q_g = np.array([[0.1, 0.2], [0.1, 0.20]])
    t_p = np.array([[0.0, 0.0], [3.0, 0.0]])
    t_g = np.array([[0.0, 0.0], [0.0, 0.0]])
    print("接触加权损失对比:", jacobian_contact_weighted_loss(q_p, q_g, t_p, t_g, np.array([0, 1])))
    print("100条拧灯泡配方:", select_hand_adaptation_recipe(100, True, True))
    print("残差限幅合成:", blend_chunk_with_residual_rl(np.array([0.50, 0.80]), np.array([0.12, -0.02]), delta_limit=0.05).tolist())
