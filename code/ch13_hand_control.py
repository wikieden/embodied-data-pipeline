"""第 13 章代码对照：灵巧手传动回差放大、多指摩擦锥抗扭力矩与 1 kHz 饱和虚拟穿透阻抗控制。"""
from __future__ import annotations

import math
import numpy as np


def tendon_backlash_tip_error_mm(finger_len_mm: float, gear_ratio: float, deadzone_deg: float) -> float:
    """计算电机/腱绳死区经传动放大比 G 传到指长 L 的指尖开环误差 (mm)。"""
    return round(finger_len_mm * gear_ratio * math.radians(deadzone_deg), 2)


def planar_grasp_max_torque_nm(
    num_fingers: int,
    radius_mm: float,
    normal_force_n: float,
    mu: float = 0.6,
) -> float:
    """对比二指共线点接触（绕轴抗扭靠切向力臂）与三指均布包络抓握的最大抗扭转力矩 (N·m)。"""
    r_m = radius_mm / 1000.0
    if num_fingers < 2:
        return 0.0
    # 二指对称点接触绕垂直抓取连线轴线的最大力矩 = 2 * mu * F_n * 0 (共线时仅靠指垫切向),
    # 绕圆柱中心轴线：N 指均布在半径 r 上，每指切向最大静摩擦 mu * F_n，总抗扭 = N * mu * F_n * r；
    # 若为二指共线且存在偏移力矩，纯法向力无法提供抗扭分量，仅三指及以上可形成平面力闭合。
    return round(num_fingers * mu * normal_force_n * r_m, 4)


def is_planar_force_closure(contact_angles_deg: list[float], mu: float = 0.5) -> bool:
    """简化判定平面法向抓取：至少 3 个接触点且任意相邻夹角小于 180° 才能张成正力闭合。"""
    if len(contact_angles_deg) < 3 or mu <= 0:
        return False
    angs = sorted(a % 360.0 for a in contact_angles_deg)
    gaps = [(angs[(i + 1) % len(angs)] - angs[i]) % 360.0 for i in range(len(angs))]
    return max(gaps) < 180.0


def impedance_grasp_force_n(
    virtual_penetration_mm: float,
    tip_vel_mm_s: float,
    kp_n_per_mm: float = 0.8,
    kd_n_s_per_mm: float = 0.05,
    f_max_n: float = 6.0,
) -> float:
    """带力饱和上限的虚拟穿透阻抗控制：稳夹薄片不打滑，同时防压碎易碎品与堵转烧机。"""
    f_raw = kp_n_per_mm * virtual_penetration_mm - kd_n_s_per_mm * tip_vel_mm_s
    return round(float(np.clip(f_raw, 0.0, f_max_n)), 3)


if __name__ == "__main__":
    print("单指回差放大误差 (mm):", tendon_backlash_tip_error_mm(65.0, 3.5, 1.2))
    print("二指 vs 三指平面力闭合:", is_planar_force_closure([0, 180]), "vs", is_planar_force_closure([0, 120, 240]))
    print("三指 5N 抓握半径 25mm 最大抗扭 (N·m):", planar_grasp_max_torque_nm(3, 25.0, 5.0, mu=0.6))
    print("薄片抓握阻抗力 (3mm 穿透):", impedance_grasp_force_n(3.0, 0.0, kp_n_per_mm=0.8, f_max_n=6.0), "N")
    print("过深指令饱和限幅 (10mm 穿透):", impedance_grasp_force_n(10.0, 5.0, kp_n_per_mm=0.8, f_max_n=6.0), "N")
