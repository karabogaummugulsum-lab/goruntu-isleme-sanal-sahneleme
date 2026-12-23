import cv2
import numpy as np
import pandas as pd

from pipeline.perspective import footprint_polygon
from pipeline.room_geometry import wall_span

SURFACE_COLORS = {
    "floor": (46, 204, 113),
    "wall": (52, 152, 219),
    "ceiling": (241, 196, 15),
    "window": (155, 89, 182),
    "door": (231, 76, 60),
}
VALID_COLOR = (46, 204, 113)
INVALID_COLOR = (231, 76, 60)
CORNER_TAGS = ("P1", "P2", "P3", "P4")


def overlay_masks(image: np.ndarray, masks: dict[str, np.ndarray], opacity: float = 0.45) -> np.ndarray:
    color_layer = image.copy()
    for name, mask in masks.items():
        color_layer[mask > 0] = SURFACE_COLORS[name]
    blended = cv2.addWeighted(color_layer, opacity, image, 1.0 - opacity, 0)
    for name, mask in masks.items():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, SURFACE_COLORS[name], 2, lineType=cv2.LINE_AA)
    return blended


def mask_to_rgb(mask: np.ndarray, name: str) -> np.ndarray:
    canvas = np.zeros((*mask.shape, 3), dtype=np.uint8)
    canvas[mask > 0] = SURFACE_COLORS[name]
    return canvas


def _interpolate(start: np.ndarray, end: np.ndarray, ratio: float) -> tuple[int, int]:
    point = start + (end - start) * ratio
    return int(round(point[0])), int(round(point[1]))


def draw_placement_grid(image: np.ndarray, points: np.ndarray, is_valid: bool, divisions: int = 6) -> np.ndarray:
    canvas = image.copy()
    color = VALID_COLOR if is_valid else INVALID_COLOR
    top_left, top_right, bottom_right, bottom_left = np.asarray(points, dtype=np.float32)
    fill_layer = canvas.copy()
    cv2.fillPoly(fill_layer, [np.round(points).astype(np.int32)], color)
    canvas = cv2.addWeighted(fill_layer, 0.18, canvas, 0.82, 0)
    footprint = footprint_polygon(points)
    footprint_layer = canvas.copy()
    cv2.fillPoly(footprint_layer, [np.round(footprint).astype(np.int32)], (255, 255, 255))
    canvas = cv2.addWeighted(footprint_layer, 0.25, canvas, 0.75, 0)
    for step in range(1, divisions):
        ratio = step / float(divisions)
        cv2.line(canvas, _interpolate(top_left, top_right, ratio), _interpolate(bottom_left, bottom_right, ratio), color, 1, cv2.LINE_AA)
        cv2.line(canvas, _interpolate(top_left, bottom_left, ratio), _interpolate(top_right, bottom_right, ratio), color, 1, cv2.LINE_AA)
    cv2.polylines(canvas, [np.round(points).astype(np.int32)], True, color, 2, cv2.LINE_AA)
    for tag, point in zip(CORNER_TAGS, points):
        center = (int(round(point[0])), int(round(point[1])))
        cv2.circle(canvas, center, 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, 7, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, tag, (center[0] + 9, center[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, tag, (center[0] + 9, center[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


HISTOGRAM_COLORS = {"Önce": "#9ca3af", "Sonra": "#2e7d5b"}
DARK_PIXEL_LEVEL = 50


def lightness_channel(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[:, :, 0]


def luminance_histograms(before: np.ndarray, after: np.ndarray, bin_width: int = 4) -> pd.DataFrame:
    rows = []
    for label, image in (("Önce", before), ("Sonra", after)):
        histogram = cv2.calcHist([lightness_channel(image)], [0], None, [256 // bin_width], [0, 256]).ravel()
        percentages = histogram / max(histogram.sum(), 1.0) * 100.0
        for index, percentage in enumerate(percentages):
            rows.append({"Parlaklık": index * bin_width + bin_width / 2.0, "Piksel oranı (%)": float(percentage), "Aşama": label})
    return pd.DataFrame(rows)


def luminance_statistics(image: np.ndarray) -> dict[str, float]:
    lightness = lightness_channel(image).astype(np.float32)
    low, high = np.percentile(lightness, [2, 98])
    return {
        "contrast": float(lightness.std()),
        "range_low": float(low),
        "range_high": float(high),
        "dark_ratio": float((lightness < DARK_PIXEL_LEVEL).mean() * 100.0),
    }


def luminance_chart(before: np.ndarray, after: np.ndarray, height: int = 230):
    import altair as alt

    data = luminance_histograms(before, after)
    color = alt.Color(
        "Aşama:N",
        scale=alt.Scale(domain=list(HISTOGRAM_COLORS), range=list(HISTOGRAM_COLORS.values())),
        legend=alt.Legend(orient="top-right", title=None),
    )
    x_scale = alt.Scale(domain=[0, 255], nice=False)
    base = alt.Chart(data).encode(
        x=alt.X("Parlaklık:Q", scale=x_scale, axis=alt.Axis(title=None, labels=False, ticks=False, domain=False, grid=False)),
        y=alt.Y("Piksel oranı (%):Q", stack=None, axis=alt.Axis(title="Piksel oranı (%)", grid=True, tickCount=4)),
        color=color,
    )
    areas = base.mark_area(opacity=0.35, interpolate="monotone") + base.mark_line(strokeWidth=2.2, interpolate="monotone")
    gradient_data = pd.DataFrame({"Parlaklık": np.arange(0, 256, 2), "Bitiş": np.arange(2, 258, 2)})
    gradient = (
        alt.Chart(gradient_data)
        .mark_rect()
        .encode(
            x=alt.X("Parlaklık:Q", scale=x_scale, axis=alt.Axis(title="Parlaklık (0 = siyah, 255 = beyaz)", values=[0, 50, 100, 150, 200, 255])),
            x2="Bitiş:Q",
            color=alt.Color("Parlaklık:Q", scale=alt.Scale(domain=[0, 255], range=["#000000", "#ffffff"]), legend=None),
        )
        .properties(height=16)
    )
    return alt.vconcat(areas.properties(height=height), gradient, spacing=2).resolve_scale(color="independent").configure_view(stroke=None)


def darkest_region(before: np.ndarray, after: np.ndarray, window_ratio: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    height, width = before.shape[:2]
    window_height, window_width = int(height * window_ratio), int(width * window_ratio)
    lightness = lightness_channel(before).astype(np.float32)
    local_mean = cv2.boxFilter(lightness, -1, (window_width, window_height))
    half_height, half_width = window_height // 2, window_width // 2
    valid = local_mean[half_height:height - half_height, half_width:width - half_width]
    row, column = np.unravel_index(np.argmin(valid), valid.shape)
    top, left = row, column
    region = (slice(top, top + window_height), slice(left, left + window_width))
    return before[region], after[region]


def checkerboard_preview(rgba: np.ndarray, square: int = 12) -> np.ndarray:
    height, width = rgba.shape[:2]
    rows, columns = np.indices((height, width))
    board = np.where(((rows // square) + (columns // square)) % 2 == 0, 225, 180).astype(np.float32)
    background = np.dstack([board] * 3)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return (rgba[:, :, :3].astype(np.float32) * alpha + background * (1.0 - alpha)).astype(np.uint8)


SCALE_LINE_COLOR = (220, 38, 38)
HORIZON_COLOR = (234, 179, 8)
MEASURE_COLOR = (37, 99, 235)
CLEARANCE_COLOR = (239, 68, 68)
ITEM_COLORS = [(46, 125, 91), (37, 99, 235), (217, 119, 6), (147, 51, 234), (219, 39, 119)]


def _label(canvas: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int], scale: float = 0.55) -> None:
    x, y = origin
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(canvas, (x - 3, y - text_height - 4), (x + text_width + 3, y + baseline), (255, 255, 255), -1)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_scale_overlay(image: np.ndarray, masks: dict[str, np.ndarray], scale, clearance_mask: np.ndarray | None, width_rows: list[float], widths_cm: list[float], ceiling_height_cm: float) -> np.ndarray:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    if clearance_mask is not None and cv2.countNonZero(clearance_mask):
        layer = canvas.copy()
        layer[clearance_mask > 0] = CLEARANCE_COLOR
        canvas = cv2.addWeighted(layer, 0.4, canvas, 0.6, 0)
    horizon = int(round(scale.horizon_y))
    if 0 <= horizon < height:
        cv2.line(canvas, (0, horizon), (width - 1, horizon), HORIZON_COLOR, 2, cv2.LINE_AA)
        _label(canvas, "ufuk cizgisi", (10, max(horizon - 8, 16)), (120, 90, 0))
    for line in (scale.left_line, scale.right_line):
        if line is not None:
            top_y = max(scale.horizon_y, 0.0)
            cv2.line(canvas, (int(line.x_at(top_y)), int(top_y)), (int(line.x_at(height - 1)), height - 1), SCALE_LINE_COLOR, 2, cv2.LINE_AA)
    if scale.vanishing_point is not None:
        point = (int(scale.vanishing_point[0]), int(scale.vanishing_point[1]))
        if 0 <= point[1] < height:
            cv2.circle(canvas, point, 7, SCALE_LINE_COLOR, -1, cv2.LINE_AA)
            _label(canvas, "kacis noktasi", (point[0] + 10, point[1] - 10), SCALE_LINE_COLOR)
    if scale.back_wall_px is not None and scale.reference == "tavan":
        x = width // 2
        bottom = int(scale.reference_row)
        top = int(scale.reference_row - scale.back_wall_px)
        cv2.line(canvas, (x, top), (x, bottom), MEASURE_COLOR, 3, cv2.LINE_AA)
        for y in (top, bottom):
            cv2.line(canvas, (x - 10, y), (x + 10, y), MEASURE_COLOR, 3, cv2.LINE_AA)
        _label(canvas, f"{ceiling_height_cm:.0f} cm = {scale.back_wall_px:.0f} px", (x + 14, (top + bottom) // 2), MEASURE_COLOR)
    for row, width_cm in zip(width_rows, widths_cm):
        y = int(row)
        left, right = wall_span(masks["floor"], row, scale.left_line, scale.right_line)
        left_x, right_x = int(max(left, 0)), int(min(right, width - 1))
        cv2.line(canvas, (left_x, y), (right_x, y), MEASURE_COLOR, 2, cv2.LINE_AA)
        _label(canvas, f"~{width_cm:.0f} cm", ((left_x + right_x) // 2 - 30, y - 6), MEASURE_COLOR)
    return canvas


def draw_plan(image: np.ndarray, placements, clearance_mask: np.ndarray | None = None, divisions: int = 4) -> np.ndarray:
    canvas = image.copy()
    if clearance_mask is not None and cv2.countNonZero(clearance_mask):
        layer = canvas.copy()
        layer[clearance_mask > 0] = CLEARANCE_COLOR
        canvas = cv2.addWeighted(layer, 0.35, canvas, 0.65, 0)
    for index, placement in enumerate(placements):
        if placement.quad is None:
            continue
        color = ITEM_COLORS[index % len(ITEM_COLORS)]
        points = placement.quad
        top_left, top_right, bottom_right, bottom_left = np.asarray(points, dtype=np.float32)
        footprint = footprint_polygon(points)
        layer = canvas.copy()
        cv2.fillPoly(layer, [np.round(footprint).astype(np.int32)], color)
        canvas = cv2.addWeighted(layer, 0.35, canvas, 0.65, 0)
        for step in range(1, divisions):
            ratio = step / float(divisions)
            cv2.line(canvas, _interpolate(top_left, top_right, ratio), _interpolate(bottom_left, bottom_right, ratio), color, 1, cv2.LINE_AA)
            cv2.line(canvas, _interpolate(top_left, bottom_left, ratio), _interpolate(top_right, bottom_right, ratio), color, 1, cv2.LINE_AA)
        cv2.polylines(canvas, [np.round(points).astype(np.int32)], True, color, 2, cv2.LINE_AA)
        _label(canvas, f"{index + 1}", (int(top_left[0]) + 4, int(top_left[1]) + 18), color, 0.6)
    return canvas
