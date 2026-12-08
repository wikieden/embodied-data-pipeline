"""第 02 章代码对照：采集设备五因子评分、UMI 视觉指宽反解与侧镜视差深度。"""
from __future__ import annotations

import math

# F1 运动学同构, F2 本体不入画, F3 接触/力真值, F4 自然度与成本, F5 灵巧自由度
DEVICE_SCORES: dict[str, tuple[float, float, float, float, float]] = {
    "UMI": (4.5, 5.0, 3.5, 3.5, 1.5),
    "Sunday_Glove": (4.0, 2.5, 3.0, 4.0, 2.0),
    "TwinDEX": (4.8, 4.2, 4.2, 3.0, 4.5),
    "Aria_Gen2": (1.5, 1.5, 1.0, 5.0, 5.0),
}


def weighted_device_rank(
    weights: tuple[float, float, float, float, float],
    scores: dict[str, tuple[float, float, float, float, float]] = DEVICE_SCORES,
) -> list[tuple[str, float]]:
    """按任务权重 (w1..w5) 对四类设备做归一化加权排序。"""
    w_sum = sum(weights)
    ranked = []
    for name, vals in scores.items():
        s = sum(w * v for w, v in zip(weights, vals)) / w_sum
        ranked.append((name, round(s, 3)))
    return sorted(ranked, key=lambda x: x[1], reverse=True)


def umi_gripper_width_mm(
    pixel_gap: float,
    focal_px: float,
    marker_depth_mm: float,
    soft_pad_compression_mm: float = 0.0,
) -> float:
    """针孔等效模型：由左右指尖 fiducial 像素间距反解实际夹爪开度 (mm)。"""
    raw_width = (pixel_gap * marker_depth_mm) / focal_px
    return max(0.0, round(raw_width - 2.0 * soft_pad_compression_mm, 2))


def side_mirror_depth_mm(baseline_mm: float, focal_px: float, disparity_px: float) -> float:
    """侧镜隐式双目三角测距：Z = B * f / d。"""
    if disparity_px <= 0:
        raise ValueError("视差 disparity_px 必须大于 0")
    return round((baseline_mm * focal_px) / disparity_px, 2)


def fisheye_equidistant_radius_px(theta_deg: float, focal_px: float) -> float:
    """等距鱼眼投影模型 r = f * theta（用于估算 155° 视场边缘覆盖）。"""
    return round(focal_px * math.radians(theta_deg), 2)


if __name__ == "__main__":
    print("灵巧装配权重排序:", weighted_device_rank((0.30, 0.20, 0.20, 0.10, 0.20)))
    print("海量裸手预训练权重排序:", weighted_device_rank((0.10, 0.10, 0.05, 0.45, 0.30)))
    print("UMI 指宽 (mm):", umi_gripper_width_mm(pixel_gap=210.0, focal_px=600.0, marker_depth_mm=180.0, soft_pad_compression_mm=1.5))
    print("侧镜三角测距 Z (mm):", side_mirror_depth_mm(baseline_mm=90.0, focal_px=600.0, disparity_px=150.0))
    print("155° 鱼眼半视场半径 (px):", fisheye_equidistant_radius_px(77.5, 320.0))
