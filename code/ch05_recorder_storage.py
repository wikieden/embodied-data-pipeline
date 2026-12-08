"""第 05 章代码对照：机上录制带宽账、优先级有界队列、微型 CRC32 崩溃恢复与 Topic-Group I/O 放大。"""
from __future__ import annotations

import struct
import zlib


def storage_budget(
    num_cameras: int = 3,
    cam_bitrate_mbps: float = 8.0,
    signal_bitrate_mbps: float = 1.0,
    disk_gb: float = 256.0,
    shift_hours: float = 4.0,
) -> dict[str, float]:
    """核算录制端写盘带宽、每小时容量与 256 GB 环形盘可撑班次数。"""
    total_mbps = num_cameras * cam_bitrate_mbps + signal_bitrate_mbps
    mb_per_s = total_mbps / 8.0
    gb_per_h = (mb_per_s * 3600.0) / 1000.0
    max_hours = (disk_gb * 0.85) / gb_per_h  # 留 15% 磁盘余量
    return {
        "total_mbps": round(total_mbps, 2),
        "mb_per_s": round(mb_per_s, 3),
        "gb_per_hour": round(gb_per_h, 2),
        "usable_hours_on_disk": round(max_hours, 2),
        "shifts_supported": round(max_hours / shift_hours, 2),
    }


def simulate_priority_queue(incoming: list[tuple[int, str]], capacity: int) -> dict[str, int]:
    """有界队列优先级丢弃：priority 越小越重要（P0=0 动作绝不丢，P3=3 预览最先丢）。"""
    buf: list[tuple[int, str]] = []
    dropped = {0: 0, 1: 0, 2: 0, 3: 0}
    for prio, msg in incoming:
        if len(buf) < capacity:
            buf.append((prio, msg))
        else:
            # 找当前队列中优先级最低（数值最大）的元素
            worst_idx = max(range(len(buf)), key=lambda i: buf[i][0])
            if buf[worst_idx][0] > prio:
                dropped[buf[worst_idx][0]] += 1
                buf[worst_idx] = (prio, msg)
            else:
                dropped[prio] += 1
    return dropped


def write_chunks_with_crc(payloads: list[bytes]) -> bytes:
    """写入极简二进制 chunk 流：[len:4B][crc32:4B][payload]，模拟 MCAP chunk 结构。"""
    out = bytearray()
    for p in payloads:
        crc = zlib.crc32(p) & 0xFFFFFFFF
        out.extend(struct.pack("<II", len(p), crc))
        out.extend(p)
    return bytes(out)


def recover_chunks_after_power_loss(raw_stream: bytes) -> list[bytes]:
    """缺少尾部索引且末块截断时，从头线性扫描并按 CRC32 恢复全部完整 chunk。"""
    recovered: list[bytes] = []
    pos = 0
    n = len(raw_stream)
    while pos + 8 <= n:
        length, expected_crc = struct.unpack("<II", raw_stream[pos : pos + 8])
        pos += 8
        if pos + length > n:
            break  # 末块被断电截断
        chunk = raw_stream[pos : pos + length]
        if (zlib.crc32(chunk) & 0xFFFFFFFF) != expected_crc:
            break
        recovered.append(chunk)
        pos += length
    return recovered


def io_amplification(video_mb: float, signal_mb: float) -> dict[str, float]:
    """对比混写 chunk 与 Topic-Group 分组 chunk 仅读取信号流时的 I/O 放大倍数。"""
    interleaved = (video_mb + signal_mb) / signal_mb
    grouped = signal_mb / signal_mb
    return {
        "interleaved_amp": round(interleaved, 2),
        "topic_group_amp": round(grouped, 2),
    }


if __name__ == "__main__":
    print("存储预算:", storage_budget())
    stream = write_chunks_with_crc([b"chunk-1-ok", b"chunk-2-ok", b"chunk-3-ok", b"chunk-4-will-truncate"])
    truncated = stream[:-5]
    print("断电截断后恢复块数:", len(recover_chunks_after_power_loss(truncated)), "/ 4")
    print("读取信号流 I/O 放大:", io_amplification(video_mb=3.84, signal_mb=0.16))
