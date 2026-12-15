"""智能分选机器人：抓取优先级调度与动作序列生成。

输入是视觉模块对一帧（或一组帧）输送带图像的分析结果；输出是按时间排序的
抓取动作序列。调度规则：
    1. 只抓取"可回收/需剔除"的目标类别（塑料、木材、纸板、石膏板），
       砖砼等重物质留在皮带上进入后端骨料线；
    2. 超高件、细长缠绕、低置信度、重复重叠目标不直接抓取，转入人工/报警；
    3. 抓取能力不足时按类别优先级（塑料 > 木材 > 纸板 > 石膏板）分配节拍，
       同类别内按估算价值（质量 × 单价）与置信度排序；
    4. 被选中的目标按皮带运行方向（x 从大到小，假设皮带向右运行、机器人位于
       右侧分选位）依次执行，每次抓取耗时 = 3600 / 小时节拍。
"""
from __future__ import annotations

import math
from typing import Any

BLOCKING_FLAGS = ("超大件", "细长/疑似缠绕", "低置信度", "重叠/疑似重复")


def schedule_picks(
    detections: list[dict[str, Any]],
    capacity_picks_per_hour: float = 2400.0,
    horizon_seconds: float = 8.0,
    min_confidence: float = 0.35,
) -> dict[str, Any]:
    """生成机器人抓取动作序列。detections 为 analyze_detection 的输出列表。"""
    if capacity_picks_per_hour <= 0:
        raise ValueError("capacity_picks_per_hour 必须大于 0")
    cycle_time = 3600.0 / float(capacity_picks_per_hour)
    max_picks = max(0, int(math.floor(horizon_seconds / cycle_time + 1e-9)))

    candidates: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    residual: list[dict[str, Any]] = []

    for d in detections:
        flags = list(d.get("flags", []))
        if not d.get("robot_target", False):
            residual.append({"class": d["class"], "reason": "非机器人目标，随皮带进入后端骨料线",
                             "box": d.get("box"), "mass_kg": d.get("mass_kg", 0.0)})
            continue
        if float(d.get("score", 0.0)) < min_confidence:
            blocked.append({"class": d["class"], "reason": "低于置信度阈值", "flags": flags, "box": d.get("box")})
            continue
        hit_flags = [f for f in flags if f in BLOCKING_FLAGS]
        if hit_flags:
            blocked.append({"class": d["class"], "reason": "异常目标不直接抓取：" + "、".join(hit_flags),
                            "flags": flags, "box": d.get("box")})
            continue
        candidates.append(d)

    # 能力不足时的入选顺序：类别优先级 → 估算价值 → 置信度
    candidates.sort(key=lambda d: (int(d.get("priority", 99)), -float(d.get("value_cny", 0.0)), -float(d.get("score", 0.0))))
    selected = candidates[:max_picks]
    not_selected = candidates[max_picks:]

    # 实际执行顺序：沿皮带运动方向，靠近出料端（x 大）的先到达抓取位
    selected_sorted = sorted(selected, key=lambda d: -float(d["box"][2] if d.get("box") else 0.0))
    picks: list[dict[str, Any]] = []
    for i, d in enumerate(selected_sorted, start=1):
        picks.append({
            "pick_id": i,
            "execute_at_s": round(i * cycle_time, 3),
            "class": d["class"],
            "class_zh": d.get("class_zh", d["class"]),
            "bin": d.get("bin", ""),
            "grasp": d.get("grasp"),
            "box": d.get("box"),
            "score": d.get("score"),
            "mass_kg": d.get("mass_kg", 0.0),
            "value_cny": d.get("value_cny", 0.0),
            "priority": d.get("priority", 99),
        })

    unpicked = []
    for d in not_selected:
        unpicked.append({"class": d["class"], "reason": "机器人节拍不足，未抓取（随残余料进入骨料线）",
                         "box": d.get("box"), "mass_kg": d.get("mass_kg", 0.0)})

    picked_mass = sum(float(p["mass_kg"]) for p in picks)
    picked_value = sum(float(p["value_cny"]) for p in picks)
    return {
        "picks": picks,
        "residual": residual,
        "blocked": blocked,
        "unpicked": unpicked,
        "summary": {
            "capacity_picks_per_hour": float(capacity_picks_per_hour),
            "cycle_time_s": round(cycle_time, 3),
            "horizon_seconds": float(horizon_seconds),
            "max_picks": int(max_picks),
            "num_candidates": len(candidates),
            "num_picks": len(picks),
            "num_blocked": len(blocked),
            "num_unpicked": len(unpicked),
            "num_residual": len(residual),
            "utilization": round(len(picks) / max_picks, 4) if max_picks > 0 else 0.0,
            "picked_mass_kg": round(picked_mass, 3),
            "picked_value_cny": round(picked_value, 2),
        },
    }
