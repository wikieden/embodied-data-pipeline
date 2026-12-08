"""第 08 章代码对照：物理锚点子任务切分、Boundary F1 vs Segment F1@0.75、自运动解耦与六因子打分。"""
from __future__ import annotations

import numpy as np


def segment_by_gripper_and_speed(
    gripper: np.ndarray,
    speed: np.ndarray,
    grip_jump: float = 0.35,
    min_gap: int = 3,
) -> list[tuple[int, int]]:
    """四级切分核心实现：优先用夹爪跳变与速度局部极小值定边界，返回 [start, end) 区间列表。"""
    n = len(gripper)
    cuts = [0]
    dg = np.abs(np.diff(gripper))
    for i in range(1, n - 1):
        is_grip = dg[i - 1] >= grip_jump
        is_vmin = speed[i] < 0.05 and speed[i] <= speed[i - 1] and speed[i] <= speed[i + 1]
        if (is_grip or is_vmin) and (i - cuts[-1] >= min_gap):
            cuts.append(i)
    if n - cuts[-1] < min_gap and len(cuts) > 1:
        cuts[-1] = n
    else:
        cuts.append(n)
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]


def boundary_f1(gt_bounds: list[int], pred_bounds: list[int], tol: int = 2) -> float:
    """宽松边界 F1：预测切点在真值切点 ±tol 帧内即算命中。"""
    used: set[int] = set()
    hits = 0
    for p in pred_bounds:
        for j, g in enumerate(gt_bounds):
            if j not in used and abs(p - g) <= tol:
                used.add(j)
                hits += 1
                break
    if hits == 0:
        return 0.0
    prec = hits / len(pred_bounds)
    rec = hits / len(gt_bounds)
    return round(2 * prec * rec / (prec + rec), 4)


def segment_f1_at_iou(gt_segs: list[tuple[int, int]], pred_segs: list[tuple[int, int]], iou_thr: float = 0.75) -> float:
    """严格整段一对一匹配 F1@IoU>=0.75，专门暴露漏切（欠分割）错误。"""
    used: set[int] = set()
    hits = 0
    for ps, pe in pred_segs:
        best_j, best_iou = -1, 0.0
        for j, (gs, ge) in enumerate(gt_segs):
            if j in used:
                continue
            inter = max(0, min(pe, ge) - max(ps, gs))
            union = max(pe, ge) - min(ps, gs)
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thr:
            used.add(best_j)
            hits += 1
    if hits == 0:
        return 0.0
    prec = hits / len(pred_segs)
    rec = hits / len(gt_segs)
    return round(2 * prec * rec / (prec + rec), 4)


def decouple_ego_hand_pose(t_w_c: np.ndarray, t_c_h: np.ndarray) -> np.ndarray:
    """世界系手部位姿 = 相机世界位姿 @ 相机系手部位姿（消除头戴相机晃动）。"""
    return t_w_c @ t_c_h


def six_factor_quality(factors: tuple[float, float, float, float, float, float]) -> float:
    """六因子乘积质量分 Q = prod(q_j)，任一短板直接拉低总分。"""
    q = 1.0
    for v in factors:
        q *= float(np.clip(v, 0.0, 1.0))
    return round(q, 4)


def spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """无 SciPy 依赖的 Spearman 秩相关系数（用于金标准刻度校验，要求 ρ >= 0.5）。"""
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return round(float(np.dot(rx, ry) / denom), 4) if denom > 1e-12 else 0.0


if __name__ == "__main__":
    gt_segs = [(0, 10), (10, 20), (20, 30), (30, 40)]
    pred_under = [(0, 10), (10, 30), (30, 40)]  # 漏切 t=20
    print("欠分割 Boundary F1:", boundary_f1([0, 10, 20, 30, 40], [0, 10, 30, 40], tol=1))
    print("欠分割 Segment F1@0.75:", segment_f1_at_iou(gt_segs, pred_under, iou_thr=0.75))

    t_wc = np.eye(4); t_wc[:3, 3] = [0.2, 0.0, 1.5]
    t_ch = np.eye(4); t_ch[:3, 3] = [0.3, -0.1, -0.4]
    print("解耦后世界系手腕位置:", decouple_ego_hand_pose(t_wc, t_ch)[:3, 3].tolist())
    print("六因子质量分（一票短板 0.2）:", six_factor_quality((0.95, 0.92, 0.90, 0.20, 0.95, 0.90)))
    print("金标准校验 Spearman ρ:", spearman_rank_corr(np.array([0.2, 0.4, 0.6, 0.8, 0.9]), np.array([0.15, 0.45, 0.55, 0.82, 0.95])))
