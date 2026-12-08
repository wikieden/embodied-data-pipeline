"""第 06 章代码对照：五态幂等入湖、分层采样率对齐、6D 旋转正交化与 96 维掩码槽位归一化。"""
from __future__ import annotations

import numpy as np


class IdempotentIngestLedger:
    """以 (episode_id, content_hash, ingest_version) 为幂等键的五态入湖账本。"""

    STATES = ("uploaded", "verified", "aligned", "transcoded", "ingested")

    def __init__(self) -> None:
        self.records: dict[tuple[str, str, str], str] = {}

    def submit(self, episode_id: str, content_hash: str, ingest_version: str) -> str:
        key = (episode_id, content_hash, ingest_version)
        if key in self.records:
            return f"SKIP_DUPLICATE:{self.records[key]}"
        self.records[key] = self.STATES[0]
        return self.STATES[0]

    def advance(self, key: tuple[str, str, str]) -> str:
        cur = self.records[key]
        idx = self.STATES.index(cur)
        if idx + 1 < len(self.STATES):
            self.records[key] = self.STATES[idx + 1]
        return self.records[key]


def align_video_nearest_past(step_ts_ms: np.ndarray, video_ts_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """分层采样率对齐：为每个高频动作步找最近的不晚于它的视频帧索引，并返回帧龄差 Δt (ms)。"""
    idx = np.searchsorted(video_ts_ms, step_ts_ms, side="right") - 1
    idx = np.clip(idx, 0, len(video_ts_ms) - 1)
    age_ms = step_ts_ms - video_ts_ms[idx]
    return idx, age_ms


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    """6D 连续旋转（周等人 2019）经 Gram-Schmidt 还原为正交旋转矩阵 SO(3)。"""
    a1 = r6[:3]
    a2 = r6[3:6]
    b1 = a1 / np.linalg.norm(a1)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / np.linalg.norm(b2)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)


def pack_to_96d_slot(right_ee_9d: np.ndarray, right_gripper: float) -> tuple[np.ndarray, np.ndarray]:
    """把单臂 9D 末端（3D 位置 + 6D 旋转）+ 1D 夹爪映射进 96 维物理槽位并生成 action_mask。"""
    vec = np.zeros(96, dtype=float)
    mask = np.zeros(96, dtype=float)
    vec[29:38] = right_ee_9d
    mask[29:38] = 1.0
    vec[38] = right_gripper
    mask[38] = 1.0
    return vec, mask


def quantile_normalize(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """1%–99% 抗离群分位数归一化到 [-1, 1]。"""
    span = np.where(np.abs(q99 - q01) < 1e-8, 1.0, q99 - q01)
    return np.clip(2.0 * (x - q01) / span - 1.0, -1.0, 1.0)


if __name__ == "__main__":
    ledger = IdempotentIngestLedger()
    print("首次提交:", ledger.submit("ep001", "sha256_abc", "v1"))
    print("重复重试:", ledger.submit("ep001", "sha256_abc", "v1"))

    steps = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    vids = np.array([0.0, 33.3, 66.7])
    v_idx, age = align_video_nearest_past(steps, vids)
    print("50ms 动作步对应视频帧与 Δt:", int(v_idx[5]), round(float(age[5]), 2), "ms")

    R = rot6d_to_matrix(np.array([1.0, 0.2, 0.0, 0.0, 1.0, 0.1]))
    print("SO(3) 行列式:", round(float(np.linalg.det(R)), 6))

    vec, m = pack_to_96d_slot(np.ones(9), 0.8)
    print("96D 有效掩码维度数:", int(m.sum()))
    print("分位数归一化（含离群值 50）:", np.round(quantile_normalize(np.array([-2.0, 0.5, 50.0]), np.array([-2.0, -1.0, -1.0]), np.array([2.0, 1.0, 1.0])), 3).tolist())
