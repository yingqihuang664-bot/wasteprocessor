"""建筑垃圾多级筛分 + 智能机器人分选工艺线：质量流平衡与工艺指标仿真。

工艺流程（默认 50 t/h 演示线）::

    入料 ──► 一级筛分（450 mm）
      ├─ 筛上 >450 mm ──► 颚式粗碎 ──► 汇入二级筛分
      ├─ 筛中 250–450 mm ──► 智能分选机器人（视觉识别 + 并行机器人抓取）
      │        ├─ 塑料 / 木材 / 纸板 / 石膏板 → 对应缓存货格
      │        └─ 残余料（砖砼、漏拣物）──► 细碎 ──► 再生骨料
      └─ 筛下 <250 mm ──► 二级筛分（60 mm）
               ├─ 筛上 60–250 mm ──► 磁选 ──► 风选
               │        ├─ 轻质物 → 可燃物 / RDF 原料
               │        └─ 重质物 ──► 细碎 ──► 再生骨料
               └─ 筛下 <60 mm ──► 磁选 ──► 细骨料 / 粉料

模型采用稳态质量流（t/h），所有分流均按物料守恒计算；机器人抓取能力、
磁选效率、风选分离概率、破碎粉尘损失均可在 `PlantConfig` 中调整。
"""
from __future__ import annotations

from typing import Any

from ..config import MATERIALS, PlantConfig, typical_item_mass_kg

FEED_MATERIALS: tuple[str, ...] = ("wood", "plastic", "cardboard", "gypsum", "brick_concrete", "ferrous")
PRODUCTS: dict[str, dict[str, str]] = {
    "recycled_aggregate": {"zh": "再生骨料（0–40 mm）", "price_key": "aggregate"},
    "fines_product": {"zh": "细骨料 / 粉料（<60 mm）", "price_key": "fines"},
    "light_fraction": {"zh": "风选轻质物（RDF 原料）", "price_key": "rdf"},
    "plastic_bin": {"zh": "塑料回收料", "price_key": "plastic"},
    "wood_bin": {"zh": "木料", "price_key": "wood"},
    "cardboard_bin": {"zh": "纸板", "price_key": "cardboard"},
    "gypsum_bin": {"zh": "石膏板", "price_key": "gypsum"},
    "recovered_metal": {"zh": "废金属", "price_key": "metal"},
    "dust_loss": {"zh": "粉尘损失（进入除尘系统）", "price_key": None},
}


def _zeros() -> dict[str, float]:
    return {m: 0.0 for m in FEED_MATERIALS}


def _add(target: dict[str, float], source: dict[str, float], scale: float = 1.0) -> None:
    for m in FEED_MATERIALS:
        target[m] += source.get(m, 0.0) * scale


def _scaled(source: dict[str, float], scale: float) -> dict[str, float]:
    return {m: source.get(m, 0.0) * scale for m in FEED_MATERIALS}


def _total(source: dict[str, float]) -> float:
    return float(sum(source.values()))


def _composition_pct(source: dict[str, float]) -> dict[str, float]:
    total = _total(source)
    if total <= 1e-12:
        return {m: 0.0 for m in FEED_MATERIALS}
    return {m: round(source.get(m, 0.0) / total * 100.0, 3) for m in FEED_MATERIALS}


def _stream_summary(source: dict[str, float]) -> dict[str, Any]:
    return {
        "tph": round(_total(source), 4),
        "composition_tph": {m: round(source.get(m, 0.0), 4) for m in FEED_MATERIALS},
        "composition_pct": _composition_pct(source),
    }


def run_plant_simulation(cfg: PlantConfig) -> dict[str, Any]:
    """运行稳态工艺仿真，返回产品质量、物流、设备负荷、KPI 与质量平衡校核。"""
    cfg.validate()
    for m in FEED_MATERIALS:
        if m not in cfg.composition:
            raise ValueError(f"入料组成缺少物料：{m}")
        if m not in cfg.size_distribution:
            raise ValueError(f"粒径分布缺少物料：{m}")

    streams: dict[str, dict[str, float]] = {}

    # ------------------------------------------------------------------ 入料
    feed = {m: cfg.feed_tph * cfg.composition.get(m, 0.0) for m in FEED_MATERIALS}
    streams["feed"] = feed

    # ---------------------------------------------------- 一级筛分（450 mm）
    primary_oversize_in = _zeros()   # >450 mm
    robot_feed = _zeros()            # 250–450 mm
    secondary_in = _zeros()          # <250 mm
    for m in FEED_MATERIALS:
        dist = cfg.size_distribution[m]
        q = feed[m]
        primary_oversize_in[m] = q * dist[0]
        robot_feed[m] = q * dist[1]
        secondary_in[m] = q * (dist[2] + dist[3])
    streams["primary_oversize"] = primary_oversize_in
    streams["robot_feed"] = robot_feed

    # 颚式粗碎：>450 mm → 破碎产物汇入二级筛分（按已破碎至 250 mm 以下简化）
    primary_crushed_dust = _total(primary_oversize_in) * cfg.crush_primary_dust
    primary_crushed_product = _scaled(primary_oversize_in, 1.0 - cfg.crush_primary_dust)
    # 粗碎产物分为 60–250 mm 与 <60 mm 两股
    sec_oversize_from_crush = _scaled(primary_crushed_product, 1.0 - cfg.primary_crushed_fines_share)
    sec_undersize_from_crush = _scaled(primary_crushed_product, cfg.primary_crushed_fines_share)

    # ---------------------------------------------------- 二级筛分（60 mm）
    secondary_oversize = _zeros()  # 60–250 mm
    secondary_undersize = _zeros()  # <60 mm
    for m in FEED_MATERIALS:
        dist = cfg.size_distribution[m]
        small = feed[m] * dist[2] + sec_oversize_from_crush[m]
        fine = feed[m] * dist[3] + sec_undersize_from_crush[m]
        # 粗碎产物全部 <250 mm；其中进入 60–250 mm 的部分按筛孔 60 mm 归属
        secondary_oversize[m] = small
        secondary_undersize[m] = fine
    streams["secondary_oversize"] = secondary_oversize
    streams["secondary_undersize"] = secondary_undersize

    # ------------------------------------------- 二级筛上：磁选 → 风选 → 细碎
    ferrous_before_m1 = secondary_oversize.get("ferrous", 0.0)
    ferrous_recovered_m1 = ferrous_before_m1 * cfg.magnet_efficiency
    after_magnet_1 = dict(secondary_oversize)
    after_magnet_1["ferrous"] = ferrous_before_m1 - ferrous_recovered_m1

    light_fraction = _zeros()
    air_heavy = _zeros()
    for m in FEED_MATERIALS:
        p_light = cfg.air_light_recovery.get(m, 0.0)
        light_fraction[m] = after_magnet_1[m] * p_light
        air_heavy[m] = after_magnet_1[m] * (1.0 - p_light)
    streams["air_light"] = light_fraction
    streams["air_heavy"] = air_heavy

    air_heavy_total = _total(air_heavy)
    dust_crusher_1 = air_heavy_total * cfg.crusher_dust
    aggregate_from_air = _scaled(air_heavy, 1.0 - cfg.crusher_dust)

    # ------------------------------------------- 二级筛下：磁选 → 细骨料/粉料
    ferrous_before_m2 = secondary_undersize.get("ferrous", 0.0)
    ferrous_recovered_m2 = ferrous_before_m2 * cfg.magnet_efficiency
    fines_product = dict(secondary_undersize)
    fines_product["ferrous"] = ferrous_before_m2 - ferrous_recovered_m2
    recoverable_ferrous_left_in_fines = fines_product["ferrous"]

    # ------------------------------------------- 智能分选机器人（250–450 mm）
    robot_items: dict[str, float] = {}
    for m in FEED_MATERIALS:
        if MATERIALS[m].robot_target:
            unit_mass_kg = max(typical_item_mass_kg(m), 1e-6)
            robot_items[m] = robot_feed[m] * 1000.0 / unit_mass_kg  # t/h → kg/h ÷ 单件 kg

    # 按类别优先级分配抓取节拍（同一类别内按视觉召回率抓取）
    remaining_picks = float(cfg.robot_capacity_picks_per_hour)
    picked_items: dict[str, float] = {m: 0.0 for m in FEED_MATERIALS}
    picks_by_class: dict[str, int] = {}
    target_classes = sorted(
        [m for m in FEED_MATERIALS if MATERIALS[m].robot_target],
        key=lambda m: MATERIALS[m].priority,
    )
    for m in target_classes:
        recall = float(cfg.robot_recall.get(m, cfg.robot_recall_fallback))
        recall = min(max(recall, 0.0), 1.0)
        demand = robot_items[m] * recall
        allocated = min(demand, remaining_picks)
        picked_items[m] = allocated
        remaining_picks -= allocated
        picks_by_class[m] = int(round(allocated))

    bins: dict[str, dict[str, float]] = {
        "wood_bin": _zeros(),
        "plastic_bin": _zeros(),
        "cardboard_bin": _zeros(),
        "gypsum_bin": _zeros(),
    }
    robot_residual = _zeros()
    for m in FEED_MATERIALS:
        fed = robot_feed[m]
        if MATERIALS[m].robot_target and robot_items[m] > 1e-9:
            captured_mass = fed * min(1.0, picked_items[m] / robot_items[m])
            bins[f"{m}_bin"][m] = captured_mass
            robot_residual[m] = fed - captured_mass
        else:
            robot_residual[m] = fed

    robot_residual_total = _total(robot_residual)
    dust_crusher_2 = robot_residual_total * cfg.crusher_dust
    aggregate_from_robot = _scaled(robot_residual, 1.0 - cfg.crusher_dust)

    total_picks = float(sum(picked_items.values()))
    robot_utilization = total_picks / float(cfg.robot_capacity_picks_per_hour) if cfg.robot_capacity_picks_per_hour > 0 else 0.0
    robot_pick_mass = sum(_total(b) for b in bins.values())

    # ----------------------------------------------------------- 产品汇总
    aggregate = _zeros()
    _add(aggregate, aggregate_from_air)
    _add(aggregate, aggregate_from_robot)

    dust_loss = {
        "dust_tph": round(primary_crushed_dust + dust_crusher_1 + dust_crusher_2, 6),
    }
    metal = {"ferrous": ferrous_recovered_m1 + ferrous_recovered_m2}

    products_raw: dict[str, dict[str, float]] = {
        "recycled_aggregate": aggregate,
        "fines_product": fines_product,
        "light_fraction": light_fraction,
        "plastic_bin": bins["plastic_bin"],
        "wood_bin": bins["wood_bin"],
        "cardboard_bin": bins["cardboard_bin"],
        "gypsum_bin": bins["gypsum_bin"],
        "recovered_metal": metal,
    }

    products: dict[str, dict[str, Any]] = {}
    revenue_by_product: dict[str, float] = {}
    total_revenue = 0.0
    product_total_mass = 0.0
    for key, stream in products_raw.items():
        meta = PRODUCTS[key]
        total = _total(stream)
        product_total_mass += total
        price_key = meta["price_key"]
        price = float(cfg.prices[price_key]) if price_key else 0.0
        revenue = total * price
        revenue_by_product[key] = round(revenue, 2)
        total_revenue += revenue
        products[key] = {
            "name": meta["zh"],
            **_stream_summary(stream),
            "share_of_feed_pct": round(total / cfg.feed_tph * 100.0, 3),
            "price_cny_per_t": price,
            "revenue_cny_per_h": round(revenue, 2),
        }
    products["dust_loss"] = {
        "name": PRODUCTS["dust_loss"]["zh"],
        "tph": round(dust_loss["dust_tph"], 4),
        "composition_tph": {"dust": round(dust_loss["dust_tph"], 4)},
        "composition_pct": {"dust": 100.0} if dust_loss["dust_tph"] > 0 else {},
        "share_of_feed_pct": round(dust_loss["dust_tph"] / cfg.feed_tph * 100.0, 3),
        "price_cny_per_t": 0.0,
        "revenue_cny_per_h": 0.0,
    }
    product_total_mass += dust_loss["dust_tph"]

    # --------------------------------------------------------------- KPI
    agg_total = max(_total(aggregate), 1e-9)
    light_total = max(_total(light_fraction), 1e-9)
    combustible_keys = ("wood", "plastic", "cardboard")

    def pct(num: float, den: float) -> float:
        return round(num / den * 100.0, 3) if den > 0 else 0.0

    aggregate_purity_brick = pct(aggregate["brick_concrete"], agg_total)
    aggregate_combustible_impurity = pct(sum(aggregate[m] for m in combustible_keys), agg_total)
    aggregate_gypsum_pct = pct(aggregate["gypsum"], agg_total)
    aggregate_ferrous_pct = pct(aggregate["ferrous"], agg_total)

    rdf_combustible_purity = pct(sum(light_fraction[m] for m in combustible_keys), light_total)
    rdf_inert_impurity = pct(light_fraction["brick_concrete"] + light_fraction["gypsum"] + light_fraction["ferrous"], light_total)

    # 各物料分去向回收/去除率
    recovery: dict[str, dict[str, float]] = {}
    for m in FEED_MATERIALS:
        fed = feed[m]
        if fed <= 1e-12:
            recovery[m] = {"feed_tph": 0.0, "to_product_tph": 0.0, "rate_pct": 0.0}
            continue
        if m in combustible_keys:
            to_product = _total(bins[f"{m}_bin"]) + light_fraction[m]
            label = "进入回收料/RDF"
        elif m == "gypsum":
            to_product = _total(bins["gypsum_bin"])
            label = "机器人分选出石膏"
        elif m == "ferrous":
            to_product = metal["ferrous"]
            label = "磁选回收"
        else:  # brick_concrete
            to_product = aggregate[m] + fines_product[m]
            label = "进入再生骨料/细骨料"
        recovery[m] = {
            "feed_tph": round(fed, 4),
            "to_product_tph": round(to_product, 4),
            "rate_pct": pct(to_product, fed),
            "destination": label,
        }

    # 石膏从骨料中去除的比例（石膏是骨料中的有害杂质）
    gypsum_feed = max(feed["gypsum"], 1e-9)
    gypsum_removed_from_aggregate_pct = pct(gypsum_feed - aggregate["gypsum"], gypsum_feed)

    kpis = {
        "feed_tph": round(cfg.feed_tph, 3),
        "aggregate_tph": round(_total(aggregate), 4),
        "aggregate_share_pct": pct(_total(aggregate), cfg.feed_tph),
        "aggregate_brick_concrete_pct": aggregate_purity_brick,
        "aggregate_combustible_impurity_pct": aggregate_combustible_impurity,
        "aggregate_gypsum_pct": aggregate_gypsum_pct,
        "aggregate_ferrous_pct": aggregate_ferrous_pct,
        "light_fraction_tph": round(_total(light_fraction), 4),
        "rdf_combustible_purity_pct": rdf_combustible_purity,
        "rdf_inert_impurity_pct": rdf_inert_impurity,
        "metal_recovery_pct": recovery["ferrous"]["rate_pct"],
        "gypsum_removed_from_aggregate_pct": gypsum_removed_from_aggregate_pct,
        "robot_picks_per_hour": int(round(total_picks)),
        "robot_capacity_utilization_pct": round(robot_utilization * 100.0, 2),
        "robot_picked_mass_tph": round(robot_pick_mass, 4),
        "robot_residual_tph": round(robot_residual_total * (1.0 - cfg.crusher_dust), 4),
        "revenue_cny_per_h": round(total_revenue, 2),
        "revenue_cny_per_t": round(total_revenue / cfg.feed_tph, 2),
    }

    equipment = {
        "primary_screen": {
            "name": "一级振动筛（450 mm 筛孔）",
            "feed_tph": round(_total(feed), 4),
            "oversize_tph": round(_total(primary_oversize_in), 4),
            "middles_tph": round(_total(robot_feed), 4),
            "undersize_tph": round(_total(feed) - _total(primary_oversize_in) - _total(robot_feed), 4),
            "load_pct": round(_total(feed) / cfg.feed_tph * 100.0, 2),
        },
        "primary_crusher": {
            "name": "颚式粗碎机（>450 mm）",
            "feed_tph": round(_total(primary_oversize_in), 4),
            "product_tph": round(_total(primary_crushed_product), 4),
            "dust_tph": round(primary_crushed_dust, 4),
        },
        "secondary_screen": {
            "name": "二级振动筛（60 mm 筛孔）",
            "feed_tph": round(_total(secondary_oversize) + _total(secondary_undersize), 4),
            "oversize_tph": round(_total(secondary_oversize), 4),
            "undersize_tph": round(_total(secondary_undersize), 4),
        },
        "magnet_1": {
            "name": "二级筛上磁选机",
            "feed_tph": round(_total(secondary_oversize), 4),
            "recovered_tph": round(ferrous_recovered_m1, 4),
            "remaining_ferrous_tph": round(after_magnet_1["ferrous"], 4),
        },
        "air_separator": {
            "name": "风选机（60–250 mm 线）",
            "feed_tph": round(_total(after_magnet_1), 4),
            "light_tph": round(_total(light_fraction), 4),
            "heavy_tph": round(_total(air_heavy), 4),
        },
        "robot": {
            "name": "智能分选机器人（视觉 + 并联机械手）",
            "feed_tph": round(_total(robot_feed), 4),
            "target_items_per_hour": {m: int(round(robot_items[m])) for m in target_classes},
            "recall_used": {m: round(float(cfg.robot_recall.get(m, cfg.robot_recall_fallback)), 4) for m in target_classes},
            "picks_by_class_per_hour": picks_by_class,
            "picks_total_per_hour": int(round(total_picks)),
            "capacity_picks_per_hour": float(cfg.robot_capacity_picks_per_hour),
            "utilization_pct": round(robot_utilization * 100.0, 2),
            "picked_mass_tph": round(robot_pick_mass, 4),
            "residual_tph": round(robot_residual_total, 4),
            "residual_after_crusher_tph": round(robot_residual_total * (1.0 - cfg.crusher_dust), 4),
        },
        "crusher_1": {
            "name": "骨料细碎机（风选重质物）",
            "feed_tph": round(air_heavy_total, 4),
            "product_tph": round(_total(aggregate_from_air), 4),
            "dust_tph": round(dust_crusher_1, 4),
        },
        "crusher_2": {
            "name": "骨料细碎机（机器人残余料）",
            "feed_tph": round(robot_residual_total, 4),
            "product_tph": round(_total(aggregate_from_robot), 4),
            "dust_tph": round(dust_crusher_2, 4),
        },
    }

    streams_summary = {
        key: {"tph": round(_total(stream), 4), "composition_tph": {m: round(stream[m], 4) for m in FEED_MATERIALS}}
        for key, stream in streams.items()
    }

    feed_total = _total(feed)
    balance_error_pct = abs(product_total_mass - feed_total) / max(feed_total, 1e-9) * 100.0
    balance = {
        "feed_tph": round(feed_total, 5),
        "products_tph": round(product_total_mass, 5),
        "error_tph": round(product_total_mass - feed_total, 8),
        "error_pct": round(balance_error_pct, 6),
        "closed": bool(balance_error_pct < 1e-4),
    }

    return {
        "config": cfg.to_dict(),
        "products": products,
        "equipment": equipment,
        "streams": streams_summary,
        "recovery": recovery,
        "kpis": kpis,
        "revenue_by_product_cny_per_h": revenue_by_product,
        "balance": balance,
        "robot_recall_used": {m: round(float(cfg.robot_recall.get(m, cfg.robot_recall_fallback)), 4) for m in target_classes},
    }
