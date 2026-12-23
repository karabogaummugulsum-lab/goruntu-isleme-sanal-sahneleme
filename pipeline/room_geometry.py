from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.perspective import fit_wall_line

DEFAULT_CEILING_HEIGHT_CM = 260.0
DEFAULT_CAMERA_HEIGHT_CM = 150.0
STANDARD_DOOR_HEIGHT_CM = 200.0
DOOR_CLEARANCE_CM = 90.0
MANUAL_REFERENCE_DEPTH = 0.35


@dataclass
class WallLine:
    slope: float
    intercept: float

    def x_at(self, y: float) -> float:
        return self.slope * y + self.intercept


@dataclass
class RoomScale:
    horizon_y: float
    camera_height_cm: float
    reference: str
    reference_row: float
    reference_px_per_cm: float
    vanishing_point: tuple[float, float] | None
    left_line: WallLine | None
    right_line: WallLine | None
    back_wall_px: float | None
    door_height_px: float | None
    door_row: float | None

    def px_per_cm(self, y: float) -> float:
        return max((y - self.horizon_y) / self.camera_height_cm, 1e-3)

    def cm(self, pixels: float, y: float) -> float:
        return pixels / self.px_per_cm(y)


@dataclass
class FloorEdges:
    rows: np.ndarray
    left: np.ndarray
    right: np.ndarray
    left_valid: np.ndarray
    right_valid: np.ndarray


def floor_edges(floor_mask: np.ndarray, border_margin: int = 3) -> FloorEdges | None:
    height, width = floor_mask.shape
    has_floor = floor_mask > 0
    rows = np.where(has_floor.any(axis=1))[0]
    if rows.size < 10:
        return None
    trim = max(2, int(0.03 * rows.size))
    rows = rows[trim:rows.size - trim]
    left = has_floor[rows].argmax(axis=1)
    right = width - 1 - has_floor[rows][:, ::-1].argmax(axis=1)
    return FloorEdges(rows, left, right, left > border_margin, right < width - 1 - border_margin)


def floor_wall_lines(floor_mask: np.ndarray) -> tuple[WallLine | None, WallLine | None]:
    edges = floor_edges(floor_mask)
    if edges is None:
        return None, None
    left_fit = fit_wall_line(edges.rows[edges.left_valid], edges.left[edges.left_valid])
    right_fit = fit_wall_line(edges.rows[edges.right_valid], edges.right[edges.right_valid])
    left_line = WallLine(*left_fit) if left_fit is not None and left_fit[0] < -0.05 else None
    right_line = WallLine(*right_fit) if right_fit is not None and right_fit[0] > 0.05 else None
    return left_line, right_line


def vanishing_point(left_line: WallLine | None, right_line: WallLine | None, floor_top: int, image_height: int) -> tuple[float, float] | None:
    if left_line is None or right_line is None:
        return None
    slope_difference = left_line.slope - right_line.slope
    if abs(slope_difference) < 1e-6:
        return None
    y = (right_line.intercept - left_line.intercept) / slope_difference
    if not (-0.5 * image_height < y < floor_top):
        return None
    return float(left_line.x_at(y)), float(y)


def back_wall_height(floor_mask: np.ndarray, ceiling_mask: np.ndarray, center_band: float = 0.4) -> tuple[float, float] | None:
    height, width = floor_mask.shape
    start = int(width * (0.5 - center_band / 2))
    stop = int(width * (0.5 + center_band / 2))
    floor_columns = floor_mask[:, start:stop] > 0
    ceiling_columns = ceiling_mask[:, start:stop] > 0
    has_both = floor_columns.any(axis=0) & ceiling_columns.any(axis=0)
    if has_both.sum() < 5:
        return None
    floor_top = floor_columns.argmax(axis=0)[has_both]
    ceiling_bottom = (height - 1 - ceiling_columns[::-1].argmax(axis=0))[has_both]
    wall_heights = floor_top - ceiling_bottom
    valid = wall_heights > 0.08 * height
    if valid.sum() < 5:
        return None
    return float(np.median(wall_heights[valid])), float(np.median(floor_top[valid]))


def door_height(door_mask: np.ndarray, min_height_ratio: float = 0.15) -> tuple[float, float] | None:
    height = door_mask.shape[0]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(door_mask, connectivity=8)
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = labels == largest
    columns = np.where(component.any(axis=0))[0]
    extents = component[:, columns].sum(axis=0)
    best = int(np.argmax(extents))
    door_pixels = float(extents[best])
    if door_pixels < min_height_ratio * height:
        return None
    bottom = float(height - 1 - component[::-1, columns[best]].argmax())
    return door_pixels, bottom


def resolve_horizon(
    vanishing: tuple[float, float] | None,
    reference_row: float,
    reference_scale: float,
    camera_height_cm: float,
    plausible_camera_heights: tuple[float, float] = (60.0, 260.0),
) -> tuple[float, float]:
    if vanishing is not None and vanishing[1] < reference_row - 5:
        camera_height = (reference_row - vanishing[1]) / reference_scale
        if plausible_camera_heights[0] <= camera_height <= plausible_camera_heights[1]:
            return vanishing[1], camera_height
    return reference_row - camera_height_cm * reference_scale, camera_height_cm


def estimate_room_scale(
    masks: dict[str, np.ndarray],
    ceiling_height_cm: float = DEFAULT_CEILING_HEIGHT_CM,
    camera_height_cm: float = DEFAULT_CAMERA_HEIGHT_CM,
) -> RoomScale | None:
    floor_mask = masks["floor"]
    height = floor_mask.shape[0]
    floor_rows = np.where((floor_mask > 0).any(axis=1))[0]
    if floor_rows.size == 0:
        return None
    left_line, right_line = floor_wall_lines(floor_mask)
    vanishing = vanishing_point(left_line, right_line, int(floor_rows[0]), height)
    wall = back_wall_height(floor_mask, masks["ceiling"])
    door = door_height(masks["door"])
    if wall is not None:
        reference, reference_row, reference_scale = "tavan", wall[1], wall[0] / ceiling_height_cm
    elif door is not None:
        reference, reference_row, reference_scale = "kapı", door[1], door[0] / STANDARD_DOOR_HEIGHT_CM
    else:
        return None
    candidates = []
    for use_vanishing in (True, False):
        horizon_y, camera_height = resolve_horizon(vanishing if use_vanishing else None, reference_row, reference_scale, camera_height_cm)
        candidates.append(
            RoomScale(
                horizon_y=float(horizon_y),
                camera_height_cm=float(camera_height),
                reference=reference,
                reference_row=float(reference_row),
                reference_px_per_cm=float(reference_scale),
                vanishing_point=vanishing if use_vanishing else None,
                left_line=left_line,
                right_line=right_line,
                back_wall_px=wall[0] if wall else None,
                door_height_px=door[0] if door else None,
                door_row=door[1] if door else None,
            )
        )
    return most_consistent(masks, candidates)


def scale_from_room_width(masks: dict[str, np.ndarray], room_width_cm: float, camera_height_cm: float = DEFAULT_CAMERA_HEIGHT_CM) -> RoomScale | None:
    floor_mask = masks["floor"]
    height = floor_mask.shape[0]
    floor_rows = np.where((floor_mask > 0).any(axis=1))[0]
    if floor_rows.size == 0 or room_width_cm <= 0:
        return None
    left_line, right_line = floor_wall_lines(floor_mask)
    vanishing = vanishing_point(left_line, right_line, int(floor_rows[0]), height)
    reference_row = float(floor_rows[0] + MANUAL_REFERENCE_DEPTH * (floor_rows[-1] - floor_rows[0]))
    left_x, right_x = wall_span(floor_mask, reference_row, left_line, right_line)
    reference_scale = (right_x - left_x) / room_width_cm
    candidates = []
    for use_vanishing in (True, False):
        horizon_y, camera_height = resolve_horizon(vanishing if use_vanishing else None, reference_row, reference_scale, camera_height_cm)
        candidates.append(RoomScale(float(horizon_y), float(camera_height), "oda genişliği", reference_row, float(reference_scale), vanishing if use_vanishing else None, left_line, right_line, None, None, None))
    return most_consistent(masks, candidates)


def most_consistent(masks: dict[str, np.ndarray], candidates: list[RoomScale]) -> RoomScale:
    return min(candidates, key=lambda candidate: check_scale_consistency(masks, candidate).spread)


def wall_span(floor_mask: np.ndarray, y: float, left_line: WallLine | None, right_line: WallLine | None, border_margin: int = 3) -> tuple[float, float]:
    height, width = floor_mask.shape
    row = int(np.clip(round(y), 0, height - 1))
    columns = np.where(floor_mask[row] > 0)[0]
    left, right = (float(columns[0]), float(columns[-1])) if columns.size else (0.0, float(width - 1))
    if left_line is not None and (left <= border_margin or columns.size == 0):
        left = min(left, left_line.x_at(y))
    if right_line is not None and (right >= width - 1 - border_margin or columns.size == 0):
        right = max(right, right_line.x_at(y))
    return left, right


def room_width_cm(masks: dict[str, np.ndarray], scale: RoomScale, y: float) -> float:
    left, right = wall_span(masks["floor"], y, scale.left_line, scale.right_line)
    return scale.cm(right - left, y)


def door_clearance_mask(masks: dict[str, np.ndarray], scale: RoomScale | None, clearance_cm: float = DOOR_CLEARANCE_CM) -> np.ndarray:
    door_mask = masks["door"]
    floor_mask = masks["floor"]
    zone = np.zeros_like(floor_mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(door_mask, connectivity=8)
    height, width = door_mask.shape
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 0.002 * height * width:
            continue
        component = labels == label
        columns = np.where(component.any(axis=0))[0]
        bottoms = height - 1 - component[::-1, columns].argmax(axis=0)
        bottom = float(np.median(bottoms))
        if scale is not None:
            radius = clearance_cm * scale.px_per_cm(bottom)
        else:
            radius = 0.9 * (columns[-1] - columns[0])
        edge = np.zeros_like(floor_mask)
        for column, row in zip(columns, bottoms):
            edge[int(row), int(column)] = 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(2 * radius) | 1), max(3, int(radius) | 1)))
        zone = cv2.bitwise_or(zone, cv2.dilate(edge, kernel))
    return cv2.bitwise_and(zone, floor_mask)


@dataclass
class ScaleCheck:
    widths_cm: list[float]
    rows: list[float]
    spread: float
    walls_found: int

    @property
    def reliable(self) -> bool:
        return self.walls_found >= 1 and self.spread <= 1.25


def check_scale_consistency(masks: dict[str, np.ndarray], scale: RoomScale, depth_ratios: tuple[float, ...] = (0.05, 0.35, 0.65)) -> ScaleCheck:
    rows_with_floor = np.where((masks["floor"] > 0).any(axis=1))[0]
    top, bottom = (int(rows_with_floor[0]), int(rows_with_floor[-1])) if rows_with_floor.size else (0, masks["floor"].shape[0] - 1)
    rows = [float(top + ratio * (bottom - top)) for ratio in depth_ratios]
    widths = [room_width_cm(masks, scale, row) for row in rows]
    spread = max(widths) / max(min(widths), 1e-6)
    walls_found = int(scale.left_line is not None) + int(scale.right_line is not None)
    return ScaleCheck(widths, rows, float(spread), walls_found)
