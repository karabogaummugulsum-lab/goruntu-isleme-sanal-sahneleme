from dataclasses import dataclass, field

import cv2
import numpy as np

CORNER_NAMES = ("sol-üst", "sağ-üst", "sağ-alt", "sol-alt")


@dataclass
class PlacementCheck:
    door_overlap: float
    window_overlap: float
    footprint_on_floor: float
    inside_image: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.warnings


@dataclass
class StagingResult:
    composite: np.ndarray
    homography: np.ndarray
    warped_furniture: np.ndarray
    shadow_alpha: np.ndarray
    adjusted_furniture: np.ndarray


def order_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).ravel()
    top_left = points[np.argmin(sums)]
    bottom_right = points[np.argmax(sums)]
    top_right = points[np.argmin(differences)]
    bottom_left = points[np.argmax(differences)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def crop_to_alpha(furniture_rgba: np.ndarray, alpha_threshold: int = 8) -> np.ndarray:
    alpha = furniture_rgba[:, :, 3]
    rows = np.where((alpha > alpha_threshold).any(axis=1))[0]
    columns = np.where((alpha > alpha_threshold).any(axis=0))[0]
    if rows.size == 0 or columns.size == 0:
        return furniture_rgba
    return furniture_rgba[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1].copy()


def _border_connected(mask: np.ndarray) -> np.ndarray:
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    border_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border_labels = border_labels[border_labels != 0]
    return np.where(np.isin(labels, border_labels), 255, 0).astype(np.uint8)


def _keep_major_components(mask: np.ndarray, relative_area: float = 0.15) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(count, dtype=bool)
    keep[1:] = areas >= relative_area * areas.max()
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def remove_plain_background(furniture_rgba: np.ndarray, color_tolerance: float = 10.0, grabcut_iterations: int = 5, background_clusters: int = 5, residue_tolerance: float = 45.0, residue_band_ratio: float = 0.15, residue_max_chroma: float = 6.0, residue_lightness_gap: float = 60.0, enclosed_background_tolerance: float = 8.0, floor_shadow_tolerance: float = 30.0, floor_shadow_lightness_gap: float = 80.0, floor_shadow_band_ratio: float = 0.3, dark_furniture_lightness: float = 70.0) -> np.ndarray:
    result = furniture_rgba.copy()
    rgb = np.ascontiguousarray(result[:, :, :3])
    height, width = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border_pixels = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]).astype(np.float32)
    cluster_count = min(background_clusters, len(border_pixels))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, background_colors = cv2.kmeans(border_pixels, cluster_count, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    distance = np.min(np.linalg.norm(lab[:, :, None, :] - background_colors[None, None, :, :], axis=3), axis=2)
    near_background = np.where(distance < color_tolerance, 255, 0).astype(np.uint8)
    sure_background = _border_connected(near_background)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    likely_foreground = cv2.morphologyEx(cv2.bitwise_not(sure_background), cv2.MORPH_OPEN, kernel)
    likely_foreground = _keep_major_components(likely_foreground)
    sure_foreground = cv2.erode(likely_foreground, kernel, iterations=3)
    grabcut_mask = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)
    grabcut_mask[likely_foreground > 0] = cv2.GC_PR_FGD
    grabcut_mask[sure_foreground > 0] = cv2.GC_FGD
    grabcut_mask[cv2.erode(sure_background, kernel, iterations=2) > 0] = cv2.GC_BGD
    if np.any(grabcut_mask == cv2.GC_FGD) and np.any(grabcut_mask == cv2.GC_BGD):
        background_model = np.zeros((1, 65), np.float64)
        foreground_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(rgb, grabcut_mask, None, background_model, foreground_model, grabcut_iterations, cv2.GC_INIT_WITH_MASK)
    foreground = np.where((grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    chroma = np.linalg.norm(lab[:, :, 1:] - 128.0, axis=2)
    lightness = lab[:, :, 0]
    furniture_lightness = float(np.median(lightness[foreground > 0])) if np.any(foreground) else 255.0
    lighter_than_furniture = lightness > furniture_lightness + residue_lightness_gap
    residue_pixels = (distance < residue_tolerance) & (chroma < residue_max_chroma)
    residue = cv2.bitwise_and(np.where(residue_pixels, 255, 0).astype(np.uint8), foreground)
    bottom_band = np.zeros_like(foreground)
    rows = np.where(foreground.any(axis=1))[0]
    if rows.size:
        band_start = int(rows[-1] - residue_band_ratio * (rows[-1] - rows[0]))
        bottom_band[band_start:] = 255
    enclosed_background = (distance < enclosed_background_tolerance) & lighter_than_furniture
    foreground[enclosed_background] = 0
    foreground_rows = np.where(foreground.any(axis=1))[0]
    if foreground_rows.size and furniture_lightness < dark_furniture_lightness:
        shadow_start = int(foreground_rows[-1] - floor_shadow_band_ratio * (foreground_rows[-1] - foreground_rows[0]))
        much_lighter = lightness > furniture_lightness + floor_shadow_lightness_gap
        floor_shadow = (distance < floor_shadow_tolerance) & much_lighter
        floor_shadow[:shadow_start] = False
        foreground[floor_shadow] = 0
    foreground = cv2.bitwise_and(foreground, cv2.bitwise_not(cv2.bitwise_and(residue, bottom_band)))
    band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    cleaned_band = cv2.morphologyEx(cv2.bitwise_and(foreground, bottom_band), cv2.MORPH_OPEN, band_kernel)
    foreground = cv2.bitwise_or(cv2.bitwise_and(foreground, cv2.bitwise_not(bottom_band)), cleaned_band)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    foreground = _keep_major_components(foreground)
    padded = cv2.copyMakeBorder(foreground, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    outside = np.zeros((height + 4, width + 4), dtype=np.uint8)
    cv2.floodFill(padded, outside, (0, 0), 128)
    foreground = np.where(padded[1:-1, 1:-1] == 128, 0, 255).astype(np.uint8)
    result[:, :, 3] = cv2.GaussianBlur(foreground, (3, 3), 0)
    return result


def prepare_furniture(furniture_rgba: np.ndarray) -> tuple[np.ndarray, bool]:
    has_transparency = bool((furniture_rgba[:, :, 3] < 250).any())
    prepared = furniture_rgba if has_transparency else remove_plain_background(furniture_rgba)
    return crop_to_alpha(prepared), not has_transparency


@dataclass
class FloorSpan:
    base_y: int
    left: int
    right: int
    wall_left: float
    wall_right: float
    left_extrapolated: bool
    right_extrapolated: bool

    @property
    def width(self) -> float:
        return self.wall_right - self.wall_left

    @property
    def visible_center(self) -> float:
        return (self.left + self.right) / 2.0

    @property
    def walls_visible(self) -> bool:
        return not (self.left_extrapolated or self.right_extrapolated)


def fit_wall_line(rows: np.ndarray, columns: np.ndarray, minimum_points: int = 12) -> tuple[float, float] | None:
    if rows.size < minimum_points:
        return None
    points = np.column_stack([rows, columns]).astype(np.float32)
    direction_y, direction_x, point_y, point_x = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    if abs(direction_y) < 1e-6:
        return None
    slope = direction_x / direction_y
    return float(slope), float(point_x - slope * point_y)


def floor_span_at_depth(floor_mask: np.ndarray, depth_ratio: float, border_margin: int = 3) -> FloorSpan:
    height, width = floor_mask.shape
    has_floor = floor_mask > 0
    floor_rows = np.where(has_floor.any(axis=1))[0]
    if floor_rows.size == 0:
        floor_top, floor_bottom = int(height * 0.6), height - 1
    else:
        floor_top, floor_bottom = int(floor_rows[0]), int(floor_rows[-1])
    base_y = int(np.clip(round(floor_top + depth_ratio * (floor_bottom - floor_top)), 1, height - 2))
    row_columns = np.where(has_floor[base_y])[0]
    if row_columns.size == 0:
        left, right = 0, width - 1
    else:
        left, right = int(row_columns[0]), int(row_columns[-1])
    wall_left, wall_right = float(left), float(right)
    left_extrapolated = right_extrapolated = False
    if floor_rows.size:
        first_columns = np.where(has_floor[floor_rows].any(axis=1), has_floor[floor_rows].argmax(axis=1), 0)
        last_columns = width - 1 - has_floor[floor_rows][:, ::-1].argmax(axis=1)
        trim = max(2, int(0.03 * floor_rows.size))
        usable = slice(trim, floor_rows.size - trim)
        rows_used = floor_rows[usable]
        left_valid = first_columns[usable] > border_margin
        right_valid = last_columns[usable] < width - 1 - border_margin
        if left <= border_margin:
            line = fit_wall_line(rows_used[left_valid], first_columns[usable][left_valid])
            if line is not None:
                wall_left = min(float(left), line[0] * base_y + line[1])
                left_extrapolated = True
        if right >= width - 1 - border_margin:
            line = fit_wall_line(rows_used[right_valid], last_columns[usable][right_valid])
            if line is not None:
                wall_right = max(float(right), line[0] * base_y + line[1])
                right_extrapolated = True
    return FloorSpan(base_y, left, right, wall_left, wall_right, left_extrapolated, right_extrapolated)


def real_size_ratio(furniture_width_cm: float, room_width_cm: float, maximum: float = 0.95) -> float:
    if room_width_cm <= 0:
        return maximum
    return float(np.clip(furniture_width_cm / room_width_cm, 0.05, maximum))


def suggest_placement_quad(
    floor_mask: np.ndarray,
    furniture_aspect: float,
    width_ratio: float = 0.6,
    depth_ratio: float = 0.3,
    perspective_tilt: float = 0.06,
) -> np.ndarray:
    span = floor_span_at_depth(floor_mask, depth_ratio)
    base_y = span.base_y
    center_x = span.visible_center
    base_width = max(20.0, width_ratio * span.width)
    object_height = base_width * furniture_aspect
    if object_height > base_y - 2:
        shrink = (base_y - 2) / object_height
        base_width *= shrink
        object_height *= shrink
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


def quad_mask(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 255)
    return mask


def footprint_polygon(points: np.ndarray, band_ratio: float = 0.18) -> np.ndarray:
    top_left, top_right, bottom_right, bottom_left = np.asarray(points, dtype=np.float32)
    inner_left = bottom_left + (top_left - bottom_left) * band_ratio
    inner_right = bottom_right + (top_right - bottom_right) * band_ratio
    return np.array([inner_left, inner_right, bottom_right, bottom_left], dtype=np.float32)


def _overlap_ratio(region: np.ndarray, target: np.ndarray) -> float:
    region_area = cv2.countNonZero(region)
    if region_area == 0:
        return 0.0
    return cv2.countNonZero(cv2.bitwise_and(region, target)) / float(region_area)


def check_placement(
    points: np.ndarray,
    masks: dict[str, np.ndarray],
    overlap_threshold: float = 0.05,
    floor_threshold: float = 0.85,
) -> PlacementCheck:
    shape = masks["floor"].shape
    height, width = shape
    region = quad_mask(points, shape)
    footprint = quad_mask(footprint_polygon(points), shape)
    door_overlap = _overlap_ratio(region, masks["door"])
    window_overlap = _overlap_ratio(region, masks["window"])
    footprint_on_floor = _overlap_ratio(footprint, masks["floor"])
    inside_image = bool(np.all((points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)))
    warnings = []
    if door_overlap > overlap_threshold:
        warnings.append(
            f"Kapının önüne geliyor: Mobilyanın %{door_overlap * 100:.0f} kadarı kapının önünde kalıyor. "
            "Kapı tam açılmayabilir ve odaya giriş-çıkış engellenebilir. Mobilyayı sola veya sağa kaydırmayı deneyin."
        )
    if window_overlap > overlap_threshold:
        warnings.append(
            f"Pencerenin önüne geliyor: Mobilyanın %{window_overlap * 100:.0f} kadarı pencerenin önünde kalıyor. "
            "Pencere rahat açılmayabilir ve odaya giren gün ışığı azalabilir. Daha alçak bir mobilya seçin veya yerini değiştirin."
        )
    if footprint_on_floor < floor_threshold:
        warnings.append(
            f"Tabanı zemine oturmuyor: Mobilyanın tabanının yalnızca %{footprint_on_floor * 100:.0f} kadarı zeminde. "
            "Mobilya duvara gömülmüş ya da havada duruyormuş gibi görünebilir. İleri / geri ayarıyla zemine indirin."
        )
    if not inside_image:
        warnings.append(
            "Fotoğrafın dışına taşıyor: Mobilyanın bir kısmı kadrajın dışında kalıyor. "
            "Mobilyayı ortaya kaydırın veya genişliğini azaltın."
        )
    return PlacementCheck(door_overlap, window_overlap, footprint_on_floor, inside_image, warnings)


def source_corners(furniture: np.ndarray) -> np.ndarray:
    height, width = furniture.shape[:2]
    return np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)


def compute_homography(source_points: np.ndarray, destination_points: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(source_points.astype(np.float32), destination_points.astype(np.float32))


def warp_furniture(furniture_rgba: np.ndarray, destination_points: np.ndarray, canvas_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    homography = compute_homography(source_corners(furniture_rgba), destination_points)
    height, width = canvas_shape
    premultiplied = furniture_rgba.astype(np.float32)
    premultiplied[:, :, :3] *= premultiplied[:, :, 3:4] / 255.0
    warped = cv2.warpPerspective(
        premultiplied,
        homography,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    alpha = warped[:, :, 3:4]
    safe_alpha = np.where(alpha > 0, alpha, 1.0)
    warped[:, :, :3] = np.where(alpha > 0, warped[:, :, :3] * 255.0 / safe_alpha, 0)
    return np.clip(warped, 0, 255).astype(np.uint8), homography


def match_lighting(furniture_rgba: np.ndarray, room_rgb: np.ndarray, reference_mask: np.ndarray, strength: float = 0.5) -> np.ndarray:
    visible = furniture_rgba[:, :, 3] > 20
    if strength <= 0 or not visible.any() or cv2.countNonZero(reference_mask) == 0:
        return furniture_rgba.copy()
    room_lab = cv2.cvtColor(room_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    furniture_lab = cv2.cvtColor(np.ascontiguousarray(furniture_rgba[:, :, :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
    reference_pixels = room_lab[reference_mask > 0]
    furniture_pixels = furniture_lab[visible]
    room_mean = reference_pixels.mean(axis=0)
    furniture_mean = furniture_pixels.mean(axis=0)
    room_std = float(reference_pixels[:, 0].std()) + 1e-3
    furniture_std = float(furniture_pixels[:, 0].std()) + 1e-3
    brightness_gain = float(np.clip(room_mean[0] / max(furniture_mean[0], 1.0), 0.7, 1.3))
    contrast_gain = float(np.clip(room_std / furniture_std, 0.85, 1.15))
    brightness_gain = 1.0 + strength * (brightness_gain - 1.0)
    contrast_gain = 1.0 + strength * (contrast_gain - 1.0)
    adjusted = furniture_lab.copy()
    adjusted[:, :, 0] = (furniture_lab[:, :, 0] - furniture_mean[0]) * contrast_gain + furniture_mean[0] * brightness_gain
    adjusted[:, :, 1:] += 0.25 * strength * (room_mean[1:] - 128.0)
    adjusted_rgb = cv2.cvtColor(np.clip(adjusted, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    result = furniture_rgba.copy()
    result[:, :, :3] = adjusted_rgb
    return result


def contact_shadow(destination_points: np.ndarray, warped_alpha: np.ndarray, opacity: float = 0.45) -> np.ndarray:
    height, width = warped_alpha.shape
    _, _, bottom_right, bottom_left = np.asarray(destination_points, dtype=np.float32)
    base_vector = bottom_right - bottom_left
    base_length = float(np.linalg.norm(base_vector))
    if base_length < 2 or opacity <= 0:
        return np.zeros((height, width), dtype=np.float32)
    center = (bottom_left + bottom_right) / 2.0
    angle = float(np.degrees(np.arctan2(base_vector[1], base_vector[0])))
    shadow = np.zeros((height, width), dtype=np.uint8)
    axes = (int(base_length * 0.56), max(2, int(base_length * 0.06)))
    cv2.ellipse(shadow, (int(center[0]), int(center[1])), axes, angle, 0, 360, 255, thickness=cv2.FILLED, lineType=cv2.LINE_AA)
    lower_alpha = warped_alpha.copy()
    cutoff_row = int(np.clip(center[1] - base_length * 0.12, 0, height))
    lower_alpha[:cutoff_row] = 0
    shadow = cv2.max(shadow, lower_alpha)
    small = cv2.resize(shadow, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA)
    kernel = _odd_kernel(base_length * 0.08 / 4.0)
    small = cv2.GaussianBlur(small, (kernel, kernel), 0)
    blurred = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    return blurred.astype(np.float32) / 255.0 * opacity


def _odd_kernel(value: float) -> int:
    integer = max(3, int(round(value)))
    return integer if integer % 2 == 1 else integer + 1


def alpha_composite(room_rgb: np.ndarray, warped_rgba: np.ndarray, shadow_alpha: np.ndarray) -> np.ndarray:
    room = room_rgb.astype(np.float32)
    shaded = room * (1.0 - shadow_alpha[:, :, None])
    alpha = cv2.GaussianBlur(warped_rgba[:, :, 3], (3, 3), 0).astype(np.float32)[:, :, None] / 255.0
    composite = warped_rgba[:, :, :3].astype(np.float32) * alpha + shaded * (1.0 - alpha)
    return np.clip(composite, 0, 255).astype(np.uint8)


def stage_furniture(
    room_rgb: np.ndarray,
    furniture_rgba: np.ndarray,
    destination_points: np.ndarray,
    floor_mask: np.ndarray,
    shadow_opacity: float = 0.45,
    lighting_strength: float = 0.5,
) -> StagingResult:
    destination_points = np.asarray(destination_points, dtype=np.float32)
    canvas_shape = room_rgb.shape[:2]
    reference_region = cv2.dilate(quad_mask(footprint_polygon(destination_points, 0.5), canvas_shape), np.ones((41, 41), np.uint8))
    reference_mask = cv2.bitwise_and(reference_region, floor_mask)
    if cv2.countNonZero(reference_mask) < 50:
        reference_mask = floor_mask
    adjusted = match_lighting(furniture_rgba, room_rgb, reference_mask, lighting_strength)
    warped, homography = warp_furniture(adjusted, destination_points, canvas_shape)
    shadow = contact_shadow(destination_points, warped[:, :, 3], shadow_opacity)
    composite = alpha_composite(room_rgb, warped, shadow)
    return StagingResult(composite, homography, warped, shadow, adjusted)
