from dataclasses import dataclass, field

import cv2
import numpy as np

from pipeline.perspective import PlacementCheck, check_placement, footprint_polygon, quad_mask, stage_furniture
from pipeline.room_geometry import RoomScale, door_clearance_mask, room_width_cm, wall_span

MIN_SIDE_GAP_CM = 5.0
FRONT_CLEARANCE_CM = 60.0
MIN_HORIZON_DISTANCE_RATIO = 0.04
MAX_HIDDEN_FRACTION = 0.2
FLOOR_FORESHORTENING = 0.5
DEPTH_CANDIDATES = np.round(np.arange(0.02, 0.75, 0.03), 3)
HORIZONTAL_CANDIDATES = 15


@dataclass
class FurnitureItem:
    name: str
    image: np.ndarray
    width_cm: float

    @property
    def aspect(self) -> float:
        return self.image.shape[0] / float(self.image.shape[1])


@dataclass
class Placement:
    item: FurnitureItem
    quad: np.ndarray | None
    fits: bool
    found_position: bool
    room_width_cm: float
    gap_left_cm: float
    gap_right_cm: float
    depth_ratio: float
    check: PlacementCheck | None
    message: str
    manual: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def base_y(self) -> float:
        return float(self.quad[2:, 1].mean()) if self.quad is not None else -1.0


@dataclass
class RoomPlan:
    placements: list[Placement]
    clearance_mask: np.ndarray
    occupied_mask: np.ndarray


def floor_row_range(floor_mask: np.ndarray) -> tuple[int, int]:
    rows = np.where((floor_mask > 0).any(axis=1))[0]
    if rows.size == 0:
        height = floor_mask.shape[0]
        return int(height * 0.6), height - 1
    return int(rows[0]), int(rows[-1])


def row_for_depth(floor_mask: np.ndarray, depth_ratio: float) -> float:
    top, bottom = floor_row_range(floor_mask)
    return float(top + depth_ratio * (bottom - top))


def furniture_quad(item: FurnitureItem, scale: RoomScale, base_y: float, center_x: float, perspective_tilt: float = 0.06) -> np.ndarray:
    base_width = item.width_cm * scale.px_per_cm(base_y)
    object_height = base_width * item.aspect
    top_width = base_width * (1.0 - perspective_tilt)
    top_y = base_y - object_height
    return np.array(
        [
            [center_x - top_width / 2.0, top_y],
            [center_x + top_width / 2.0, top_y],
            [center_x + base_width / 2.0, base_y],
            [center_x - base_width / 2.0, base_y],
        ],
        dtype=np.float32,
    )


def side_gaps(masks: dict[str, np.ndarray], scale: RoomScale, quad: np.ndarray) -> tuple[float, float]:
    base_y = float(quad[2:, 1].mean())
    left_wall, right_wall = wall_span(masks["floor"], base_y, scale.left_line, scale.right_line)
    return scale.cm(quad[3, 0] - left_wall, base_y), scale.cm(right_wall - quad[2, 0], base_y)


def overlap_fraction(region: np.ndarray, target: np.ndarray) -> float:
    area = cv2.countNonZero(region)
    if area == 0:
        return 0.0
    return cv2.countNonZero(cv2.bitwise_and(region, target)) / float(area)


def evaluate_position(
    item: FurnitureItem,
    masks: dict[str, np.ndarray],
    scale: RoomScale,
    blocked_mask: np.ndarray,
    placed_views: list[tuple[np.ndarray, float]],
    depth_ratio: float,
    center_fraction: float,
    perspective_tilt: float,
    overlap_threshold: float,
) -> tuple[float, np.ndarray, PlacementCheck, float, float] | None:
    height, width = masks["floor"].shape
    base_y = row_for_depth(masks["floor"], depth_ratio)
    if base_y - scale.horizon_y < MIN_HORIZON_DISTANCE_RATIO * height:
        return None
    left_wall, right_wall = wall_span(masks["floor"], base_y, scale.left_line, scale.right_line)
    center_x = left_wall + center_fraction * (right_wall - left_wall)
    quad = furniture_quad(item, scale, base_y, center_x, perspective_tilt)
    if quad[:, 0].min() < 0 or quad[:, 0].max() > width - 1 or quad[:, 1].min() < 0:
        return None
    gap_left, gap_right = side_gaps(masks, scale, quad)
    if min(gap_left, gap_right) < MIN_SIDE_GAP_CM:
        return None
    check = check_placement(quad, masks, overlap_threshold)
    footprint = quad_mask(footprint_polygon(quad), masks["floor"].shape)
    if check.footprint_on_floor < 0.9 or check.door_overlap > overlap_threshold:
        return None
    if overlap_fraction(footprint, blocked_mask) > 0.03:
        return None
    if not occlusion_acceptable(quad_mask(quad, masks["floor"].shape), base_y, placed_views):
        return None
    center_offset = abs(center_fraction - 0.5)
    score = 2.0 * depth_ratio + 0.6 * center_offset + 1.5 * check.window_overlap
    return score, quad, check, gap_left, gap_right


def occlusion_acceptable(view: np.ndarray, base_y: float, placed_views: list[tuple[np.ndarray, float]], max_hidden: float = MAX_HIDDEN_FRACTION) -> bool:
    for placed_view, placed_base_y in placed_views:
        overlap = cv2.countNonZero(cv2.bitwise_and(view, placed_view))
        if overlap == 0:
            continue
        hidden_view = placed_view if base_y >= placed_base_y else view
        if overlap / float(max(cv2.countNonZero(hidden_view), 1)) > max_hidden:
            return False
    return True


def find_best_position(
    item: FurnitureItem,
    masks: dict[str, np.ndarray],
    scale: RoomScale,
    blocked_mask: np.ndarray,
    placed_views: list[tuple[np.ndarray, float]],
    perspective_tilt: float = 0.06,
    overlap_threshold: float = 0.05,
):
    best = None
    for depth_ratio in DEPTH_CANDIDATES:
        for center_fraction in np.linspace(0.08, 0.92, HORIZONTAL_CANDIDATES):
            result = evaluate_position(item, masks, scale, blocked_mask, placed_views, float(depth_ratio), float(center_fraction), perspective_tilt, overlap_threshold)
            if result is not None and (best is None or result[0] < best[0][0]):
                best = (result, float(depth_ratio))
    return best


def footprint_block(quad: np.ndarray, shape: tuple[int, int], scale: RoomScale, margin_cm: float = 10.0, front_clearance_cm: float = FRONT_CLEARANCE_CM) -> np.ndarray:
    footprint = footprint_polygon(quad, band_ratio=0.25)
    base_y = float(quad[2:, 1].mean())
    pixels_per_cm = scale.px_per_cm(base_y)
    front_rows = front_clearance_cm * pixels_per_cm * FLOOR_FORESHORTENING
    front = footprint.copy()
    front[2:, 1] += front_rows
    front[2, 0] += front_rows * 0.3
    front[3, 0] -= front_rows * 0.3
    block = cv2.bitwise_or(quad_mask(footprint, shape), quad_mask(front, shape))
    radius = max(3, int(margin_cm * pixels_per_cm))
    return cv2.dilate(block, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, radius + 1)))


def manual_placement(
    item: FurnitureItem,
    masks: dict[str, np.ndarray],
    scale: RoomScale,
    depth_ratio: float,
    center_fraction: float,
    corner_offsets: np.ndarray | None = None,
    perspective_tilt: float = 0.06,
    overlap_threshold: float = 0.05,
) -> Placement:
    base_y = row_for_depth(masks["floor"], depth_ratio)
    left_wall, right_wall = wall_span(masks["floor"], base_y, scale.left_line, scale.right_line)
    quad = furniture_quad(item, scale, base_y, left_wall + center_fraction * (right_wall - left_wall), perspective_tilt)
    if corner_offsets is not None:
        quad = quad + corner_offsets.astype(np.float32)
    width_cm = room_width_cm(masks, scale, base_y)
    gap_left, gap_right = side_gaps(masks, scale, quad)
    fits = item.width_cm + 2 * MIN_SIDE_GAP_CM <= width_cm
    check = check_placement(quad, masks, overlap_threshold)
    message = fit_message(item, fits, True, width_cm, gap_left, gap_right)
    return Placement(item, quad, fits, True, width_cm, gap_left, gap_right, depth_ratio, check, message, manual=True)


def fit_message(item: FurnitureItem, fits: bool, found_position: bool, width_cm: float, gap_left: float, gap_right: float) -> str:
    if not fits:
        return f"Sığmaz: {item.width_cm:.0f} cm genişliğindeki {item.name} için duvardan duvara yaklaşık {width_cm:.0f} cm var."
    if not found_position:
        return f"Genişlik yeterli ({width_cm:.0f} cm) ama kapı geçişini ve diğer eşyaları kapatmadan uygun yer kalmadı. Daha küçük bir eşya deneyin ya da konumu elle belirleyin."
    return f"Sığar: solda yaklaşık {max(gap_left, 0):.0f} cm, sağda {max(gap_right, 0):.0f} cm boşluk kalır (o noktada oda genişliği ~{width_cm:.0f} cm)."


def plan_room(
    items: list[FurnitureItem],
    masks: dict[str, np.ndarray],
    scale: RoomScale,
    manual_settings: dict[int, tuple[float, float, np.ndarray | None]] | None = None,
    perspective_tilt: float = 0.06,
    overlap_threshold: float = 0.05,
) -> RoomPlan:
    manual_settings = manual_settings or {}
    shape = masks["floor"].shape
    clearance = door_clearance_mask(masks, scale)
    occupied = np.zeros(shape, dtype=np.uint8)
    placed_views: list[tuple[np.ndarray, float]] = []
    placements: dict[int, Placement] = {}
    order = sorted(range(len(items)), key=lambda index: (index not in manual_settings, -items[index].width_cm))
    for index in order:
        item = items[index]
        if index in manual_settings:
            depth_ratio, center_fraction, offsets = manual_settings[index]
            placement = manual_placement(item, masks, scale, depth_ratio, center_fraction, offsets, perspective_tilt, overlap_threshold)
            footprint = quad_mask(footprint_polygon(placement.quad), shape)
            if overlap_fraction(footprint, clearance) > 0.03:
                placement.notes.append("Kapının önündeki geçiş alanına taşıyor.")
            if min(placement.gap_left_cm, placement.gap_right_cm) < MIN_SIDE_GAP_CM:
                placement.notes.append("Yan duvara dayanıyor ya da duvarın içine taşıyor.")
            if placement.check is not None and placement.check.footprint_on_floor < 0.9:
                placement.notes.append("Tabanının bir kısmı zemin dışında kalıyor.")
            if overlap_fraction(footprint, occupied) > 0.03 or not occlusion_acceptable(quad_mask(placement.quad, shape), placement.base_y, placed_views):
                placement.notes.append("Başka bir eşyayla çakışıyor ya da onu kapatıyor.")
        else:
            blocked = cv2.bitwise_or(clearance, occupied)
            best = find_best_position(item, masks, scale, blocked, placed_views, perspective_tilt, overlap_threshold)
            if best is not None:
                (score, quad, check, gap_left, gap_right), depth_ratio = best
                width_cm = room_width_cm(masks, scale, float(quad[2:, 1].mean()))
                placement = Placement(item, quad, True, True, width_cm, gap_left, gap_right, depth_ratio, check, fit_message(item, True, True, width_cm, gap_left, gap_right))
            else:
                usable_rows = [row_for_depth(masks["floor"], ratio) for ratio in (DEPTH_CANDIDATES[0], 0.35, 0.7)]
                usable_rows = [row for row in usable_rows if row - scale.horizon_y >= MIN_HORIZON_DISTANCE_RATIO * shape[0]] or [float(shape[0] - 1)]
                width_cm = max(room_width_cm(masks, scale, row) for row in usable_rows)
                fits = item.width_cm + 2 * MIN_SIDE_GAP_CM <= width_cm
                placement = Placement(item, None, fits, False, width_cm, 0.0, 0.0, 0.0, None, fit_message(item, fits, False, width_cm, 0.0, 0.0))
        if placement.quad is not None:
            occupied = cv2.bitwise_or(occupied, footprint_block(placement.quad, shape, scale))
            placed_views.append((quad_mask(placement.quad, shape), placement.base_y))
        placements[index] = placement
    return RoomPlan([placements[index] for index in range(len(items))], clearance, occupied)


def compose_plan(room_rgb: np.ndarray, plan: RoomPlan, floor_mask: np.ndarray, shadow_opacity: float = 0.45, lighting_strength: float = 0.5):
    composite = room_rgb.copy()
    results = {}
    placed = [(index, placement) for index, placement in enumerate(plan.placements) if placement.quad is not None]
    for index, placement in sorted(placed, key=lambda pair: pair[1].base_y):
        result = stage_furniture(composite, placement.item.image, placement.quad, floor_mask, shadow_opacity, lighting_strength)
        composite = result.composite
        results[index] = result
    return composite, results


def item_at_point(plan: RoomPlan, x: float, y: float, tolerance_px: float = 10.0) -> int | None:
    hits = []
    for index, placement in enumerate(plan.placements):
        if placement.quad is None:
            continue
        if cv2.pointPolygonTest(placement.quad.reshape(-1, 1, 2), (float(x), float(y)), True) >= -tolerance_px:
            hits.append((placement.base_y, index))
    return max(hits)[1] if hits else None


def base_center(placement: Placement) -> tuple[float, float]:
    bottom = placement.quad[2:]
    return float(bottom[:, 0].mean()), float(bottom[:, 1].mean())


def position_from_point(masks: dict[str, np.ndarray], scale: RoomScale, x: float, y: float) -> tuple[float, float] | None:
    floor_mask = masks["floor"]
    height, width = floor_mask.shape
    top, bottom = floor_row_range(floor_mask)
    row = int(np.clip(round(y), 0, height - 1))
    column = int(np.clip(round(x), 0, width - 1))
    floor_rows_in_column = np.where(floor_mask[:, column] > 0)[0]
    if floor_rows_in_column.size == 0 or bottom <= top:
        return None
    if floor_mask[row, column] == 0:
        y = float(floor_rows_in_column[np.argmin(np.abs(floor_rows_in_column - row))])
    if y - scale.horizon_y < MIN_HORIZON_DISTANCE_RATIO * height:
        return None
    depth_ratio = float(np.clip((y - top) / (bottom - top), 0.0, 0.95))
    left_wall, right_wall = wall_span(floor_mask, y, scale.left_line, scale.right_line)
    center_fraction = float(np.clip((x - left_wall) / max(right_wall - left_wall, 1.0), 0.0, 1.0))
    return depth_ratio, center_fraction
