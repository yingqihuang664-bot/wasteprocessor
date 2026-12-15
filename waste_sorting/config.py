"""建筑垃圾智能分选处理系统 —— 核心配置与物料字典。

本模块集中定义：
* 视觉可识别的 5 类建筑垃圾物料及其物理/经济属性；
* 多级筛分 + 智能机器人分选工艺线的默认参数；
* 项目内的默认路径。

所有参数都可以通过命令行或 `PlantConfig` 覆盖，便于对接真实产线数据。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# 默认路径（相对项目根目录）
DEFAULT_DATA_DIR = ROOT / "data" / "construction_waste"
DEFAULT_OUTPUT_DIR = ROOT / "outputs"

# 视觉模型的类别顺序（与数据集标注、模型输出保持一致）
CLASS_NAMES: tuple[str, ...] = ("wood", "plastic", "cardboard", "gypsum", "brick_concrete")

CLASS_ZH: dict[str, str] = {
    "wood": "木材",
    "plastic": "塑料",
    "cardboard": "纸板",
    "gypsum": "石膏板",
    "brick_concrete": "砖砼",
    "ferrous": "铁磁性金属",
    "dust": "粉尘损失",
}


@dataclass(frozen=True)
class Material:
    """一种物料的属性。

    density_kg_m3 / thickness_mm 用于由图像面积估算单件质量；
    priority 越小越优先抓取；price_cny_per_t 仅为演示用参考价。
    """

    key: str
    zh: str
    category: str  # combustible | gypsum | inert | ferrous
    density_kg_m3: float
    thickness_mm: float
    robot_target: bool
    bin_name: str
    priority: int
    price_cny_per_t: float
    display_color: tuple[int, int, int]

    @property
    def is_vision_class(self) -> bool:
        return self.key in CLASS_NAMES


# 视觉分类体系：木材、塑料、纸板、石膏板、砖砼
MATERIALS: dict[str, Material] = {
    "wood": Material(
        key="wood", zh="木材", category="combustible", density_kg_m3=550,
        thickness_mm=40, robot_target=True, bin_name="木料仓",
        priority=2, price_cny_per_t=300, display_color=(244, 114, 48),
    ),
    "plastic": Material(
        key="plastic", zh="塑料", category="combustible", density_kg_m3=900,
        thickness_mm=25, robot_target=True, bin_name="塑料仓",
        priority=1, price_cny_per_t=1600, display_color=(37, 125, 224),
    ),
    "cardboard": Material(
        key="cardboard", zh="纸板", category="combustible", density_kg_m3=450,
        thickness_mm=15, robot_target=True, bin_name="纸板仓",
        priority=3, price_cny_per_t=500, display_color=(242, 166, 0),
    ),
    "gypsum": Material(
        key="gypsum", zh="石膏板", category="gypsum", density_kg_m3=800,
        thickness_mm=15, robot_target=True, bin_name="石膏仓",
        priority=4, price_cny_per_t=-40, display_color=(0, 184, 148),
    ),
    "brick_concrete": Material(
        key="brick_concrete", zh="砖砼", category="inert", density_kg_m3=1900,
        thickness_mm=60, robot_target=False, bin_name="残余料（去骨料线）",
        priority=99, price_cny_per_t=0, display_color=(238, 127, 172),
    ),
    # 仅出现在工艺线质量流中（不进视觉数据集），由磁选机回收
    "ferrous": Material(
        key="ferrous", zh="铁磁性金属", category="ferrous", density_kg_m3=7850,
        thickness_mm=6, robot_target=False, bin_name="金属回收仓",
        priority=0, price_cny_per_t=2000, display_color=(0, 138, 23),
    ),
    "dust": Material(
        key="dust", zh="粉尘损失", category="loss", density_kg_m3=0,
        thickness_mm=0, robot_target=False, bin_name="除尘系统",
        priority=999, price_cny_per_t=0, display_color=(90, 90, 90),
    ),
}

# 单件物料的特征尺寸（mm），用于把质量流换算成件数（估算机器人抓取节拍）
TYPICAL_ITEM_SIZE_MM: dict[str, float] = {
    "wood": 330.0,
    "plastic": 260.0,
    "cardboard": 340.0,
    "gypsum": 330.0,
    "brick_concrete": 340.0,
    "ferrous": 180.0,
}

# 相机视场标定：图像宽度对应的输送带实际宽度（mm），用于像素→物理尺寸换算
BELT_FOV_WIDTH_MM = 1400.0


def material_mass_kg(material_key: str, area_px: float, image_width_px: int = 448) -> float:
    """根据检测框/前景像素面积估算单件质量（kg）。

    假设物料以特征厚度平铺在皮带上：质量 = 面积 × 厚度 × 密度。
    这是一个工程估算，用于抓取优先级排序与节拍换算，不追求称重精度。
    """
    mat = MATERIALS[material_key]
    mm_per_px = BELT_FOV_WIDTH_MM / float(image_width_px)
    area_mm2 = max(area_px, 0.0) * mm_per_px * mm_per_px
    volume_m3 = area_mm2 * mat.thickness_mm / 1e9
    return float(volume_m3 * mat.density_kg_m3)


def typical_item_mass_kg(material_key: str) -> float:
    """按特征尺寸估算单件平均质量（kg）。"""
    mat = MATERIALS[material_key]
    size_m = TYPICAL_ITEM_SIZE_MM.get(material_key, 300.0) / 1000.0
    # 平面投影约为外接正方形面积的 65%
    volume_m3 = 0.65 * size_m * size_m * mat.thickness_mm / 1000.0
    return float(volume_m3 * mat.density_kg_m3)


@dataclass
class PlantConfig:
    """多级筛分 + 机器人分选工艺线参数（默认 50 t/h 演示产线）。"""

    feed_tph: float = 50.0

    # 入料组成（质量分数，合计必须为 1）
    composition: dict[str, float] = field(default_factory=lambda: {
        "wood": 0.08,
        "plastic": 0.07,
        "cardboard": 0.05,
        "gypsum": 0.05,
        "brick_concrete": 0.72,
        "ferrous": 0.03,
    })

    # 各物料的粒径分布：>450mm, 250-450mm, 60-250mm, <60mm
    size_distribution: dict[str, list[float]] = field(default_factory=lambda: {
        "wood":          [0.12, 0.28, 0.45, 0.15],
        "plastic":       [0.04, 0.20, 0.56, 0.20],
        "cardboard":     [0.05, 0.15, 0.55, 0.25],
        "gypsum":        [0.08, 0.22, 0.45, 0.25],
        "brick_concrete": [0.22, 0.28, 0.32, 0.18],
        "ferrous":       [0.10, 0.25, 0.45, 0.20],
    })

    # 一级筛分 / 二级筛分筛孔尺寸（mm），只用于报告与校验
    primary_aperture_mm: float = 450.0
    secondary_aperture_mm: float = 60.0

    # 粗碎（颚破）处理 >450mm 物料：粉尘损失、破碎产物进入二级筛分的比例
    crush_primary_dust: float = 0.01
    primary_crushed_fines_share: float = 0.25  # 破碎产物中 <60mm 的占比，其余为 60-250mm

    # 磁选效率（对经过磁选机的铁磁性金属的回收率）
    magnet_efficiency: float = 0.95

    # 风选：各物料被风力带入轻质流（可燃物/RDF）的概率
    air_light_recovery: dict[str, float] = field(default_factory=lambda: {
        "wood": 0.78,
        "plastic": 0.62,
        "cardboard": 0.82,
        "gypsum": 0.04,
        "brick_concrete": 0.005,
        "ferrous": 0.0,
    })

    # 细碎（骨料整形破碎）粉尘损失
    crusher_dust: float = 0.02

    # 智能分选机器人：节拍上限与各类别抓取成功率
    robot_capacity_picks_per_hour: float = 2400.0
    robot_recall: dict[str, float] = field(default_factory=lambda: {
        "wood": 0.90, "plastic": 0.90, "cardboard": 0.88, "gypsum": 0.85,
    })
    robot_recall_fallback: float = 0.85

    # 经济测算用参考单价（元/吨，可覆盖）；aggregate 为再生骨料
    prices: dict[str, float] = field(default_factory=lambda: {
        "aggregate": 55.0,
        "fines": 25.0,
        "rdf": 260.0,
        "metal": 2000.0,
        "wood": 300.0,
        "plastic": 1600.0,
        "cardboard": 500.0,
        "gypsum": -40.0,
        "landfill": -80.0,
    })

    def validate(self) -> None:
        for name, value in (
            ("feed_tph", self.feed_tph),
            ("robot_capacity_picks_per_hour", self.robot_capacity_picks_per_hour),
        ):
            if value <= 0:
                raise ValueError(f"{name} 必须大于 0")
        if any(v < 0 for v in self.composition.values()):
            raise ValueError("入料组成不能为负")
        total = sum(self.composition.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"入料组成之和必须为 1，当前为 {total:.4f}")
        for key, dist in self.size_distribution.items():
            if len(dist) != 4 or any(v < 0 for v in dist) or abs(sum(dist) - 1.0) > 1e-6:
                raise ValueError(f"{key} 的粒径分布必须为 4 个非负数且和为 1")
        for key, value in self.air_light_recovery.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{key} 的风选回收率必须在 [0,1]")
        for key, value in self.robot_recall.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{key} 的机器人召回率必须在 [0,1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlantConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        cfg = cls(**{k: v for k, v in data.items() if k in known})
        cfg.validate()
        return cfg


def with_robot_recall(cfg: PlantConfig, recall: dict[str, float]) -> PlantConfig:
    """返回一个覆盖了机器人召回率的配置副本。"""
    merged = dict(cfg.robot_recall)
    for key, value in recall.items():
        if key in merged:
            merged[key] = float(value)
    new_cfg = replace(cfg, robot_recall=merged)
    new_cfg.validate()
    return new_cfg
