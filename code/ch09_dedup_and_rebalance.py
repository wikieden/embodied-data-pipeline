"""第 09 章代码对照：两层余弦去重、带上限裁剪幂采样重平衡与组隔离防评测泄漏。"""
from __future__ import annotations

import hashlib
import math
import numpy as np


def two_tier_dedup(
    embeddings: np.ndarray,
    qualities: np.ndarray,
    operators: list[str],
    near_same_op: float = 0.93,
    near_diff_op: float = 0.96,
    sem_thr: float = 0.85,
) -> tuple[list[int], dict[int, float]]:
    """两层去重：高质优先保留；同操作员近重复阈值更严，语义重复保留但降权 0.5。"""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb = embeddings / np.clip(norms, 1e-12, None)
    order = np.argsort(-qualities)
    kept: list[int] = []
    weights: dict[int, float] = {}
    for idx in order:
        i = int(idx)
        drop = False
        w = 1.0
        for k in kept:
            cos = float(np.dot(emb[i], emb[k]))
            thr = near_same_op if operators[i] == operators[k] else near_diff_op
            if cos > thr:
                drop = True
                break
            if cos >= sem_thr:
                w = min(w, 0.5)
        if not drop:
            kept.append(i)
            weights[i] = w
    return sorted(kept), weights


def power_rebalance_with_cap(counts: np.ndarray, p: float = 0.5, w_max: float = 0.35) -> tuple[np.ndarray, float]:
    """幂采样 w_g ∝ n_g^p + 迭代上限裁剪重分配，返回采样概率与有效簇数 N_eff = exp(H)。"""
    raw = np.power(counts.astype(float), p)
    w = raw / np.sum(raw)
    for _ in range(20):
        over = w > w_max
        if not np.any(over):
            break
        excess = float(np.sum(w[over] - w_max))
        w[over] = w_max
        under = ~over
        if np.any(under):
            w[under] += excess * (w[under] / np.sum(w[under]))
    w = w / np.sum(w)
    entropy = -float(np.sum(w * np.log(np.clip(w, 1e-12, None))))
    return np.round(w, 4), round(math.exp(entropy), 3)


def group_hash_split(scene_id: str, operator_id: str, heldout_ratio: float = 0.10) -> str:
    """按 (scene_id, operator_id) 确定性哈希切分，保证同场景同操作员绝不跨集。"""
    key = f"{scene_id}::{operator_id}".encode("utf-8")
    val = int(hashlib.sha256(key).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "held_out" if val < heldout_ratio else "train"


def purge_train_leakage(train_emb: np.ndarray, heldout_emb: np.ndarray, cos_thr: float = 0.95) -> list[int]:
    """跨集反向清洗：返回应从 train 中剔除的近重复下标（绝不动 held-out）。"""
    t_n = train_emb / np.clip(np.linalg.norm(train_emb, axis=1, keepdims=True), 1e-12, None)
    h_n = heldout_emb / np.clip(np.linalg.norm(heldout_emb, axis=1, keepdims=True), 1e-12, None)
    sim = t_n @ h_n.T
    max_sim = np.max(sim, axis=1)
    return [int(i) for i in np.where(max_sim > cos_thr)[0]]


if __name__ == "__main__":
    counts = np.array([600, 220, 100, 50, 30])
    w_raw, n_raw = power_rebalance_with_cap(counts, p=1.0, w_max=1.0)
    w_p05, n_p05 = power_rebalance_with_cap(counts, p=0.5, w_max=0.35)
    print("原始分布:", w_raw.tolist(), "N_eff =", n_raw)
    print("p=0.5 + 上限 0.35:", w_p05.tolist(), "N_eff =", n_p05)

    t_emb = np.array([[1.0, 0.0], [0.99, 0.14], [0.0, 1.0]])
    h_emb = np.array([[1.0, 0.05]])
    print("跨集泄漏需剔除的 train 下标:", purge_train_leakage(t_emb, h_emb, cos_thr=0.95))
