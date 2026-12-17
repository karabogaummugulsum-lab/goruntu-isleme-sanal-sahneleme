from dataclasses import dataclass, field

import cv2
import numpy as np

DEFAULT_MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
SURFACE_CLASSES = ("floor", "wall", "ceiling", "window", "door")
LABEL_PRIORITY = ("window", "door", "floor", "ceiling", "wall")
SURFACE_LABEL_NAMES = {
    "floor": {"floor", "flooring", "rug", "carpet"},
    "wall": {"wall"},
    "ceiling": {"ceiling"},
    "window": {"windowpane", "window"},
    "door": {"door", "double door", "screen door"},
}
FLOOR_MIN_ROW_RATIO = 0.35
CEILING_MAX_ROW_RATIO = 0.45
MAX_FLOOR_AREA_RATIO = 0.6
MAX_CEILING_AREA_RATIO = 0.35
MIN_COMPONENT_AREA_RATIO = {"floor": 0.01, "wall": 0.005, "ceiling": 0.005, "window": 0.002, "door": 0.004}


@dataclass
class SegmentationResult:
    masks: dict[str, np.ndarray]
    label_map: np.ndarray
    backend: str
    notes: list[str] = field(default_factory=list)


def _normalize_label(label: str) -> set[str]:
    parts = {label.strip().lower()}
    for separator in (";", ","):
        parts |= {piece.strip().lower() for piece in label.split(separator)}
    return parts


def _class_ids_from_config(id2label: dict) -> dict[str, list[int]]:
    surface_ids = {surface: [] for surface in SURFACE_CLASSES}
    for class_id, label in id2label.items():
        names = _normalize_label(str(label))
        for surface, accepted in SURFACE_LABEL_NAMES.items():
            if names & accepted:
                surface_ids[surface].append(int(class_id))
    return surface_ids


def _odd(value: float, minimum: int = 3) -> int:
    integer = max(minimum, int(round(value)))
    return integer if integer % 2 == 1 else integer + 1


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((height + 4, width + 4), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


def morphological_cleanup(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def color_refine_boundary(image: np.ndarray, mask: np.ndarray, band_width: int = 7) -> np.ndarray:
    if cv2.countNonZero(mask) == 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_width, band_width))
    inner = cv2.erode(mask, kernel)
    outer = cv2.dilate(mask, kernel)
    far_outer = cv2.dilate(outer, kernel)
    background_ring = cv2.subtract(far_outer, outer)
    band = cv2.subtract(outer, inner)
    if cv2.countNonZero(inner) == 0 or cv2.countNonZero(background_ring) == 0:
        return mask
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    foreground_color = lab[inner > 0].mean(axis=0)
    background_color = lab[background_ring > 0].mean(axis=0)
    distance_foreground = np.linalg.norm(lab - foreground_color, axis=2)
    distance_background = np.linalg.norm(lab - background_color, axis=2)
    closer_to_foreground = distance_foreground < distance_background
    refined = mask.copy()
    band_pixels = band > 0
    refined[band_pixels] = np.where(closer_to_foreground[band_pixels], 255, 0)
    return refined


def resolve_overlaps(masks: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    height, width = next(iter(masks.values())).shape
    occupied = np.zeros((height, width), dtype=bool)
    label_map = np.full((height, width), -1, dtype=np.int16)
    resolved = {}
    for surface in LABEL_PRIORITY:
        current = (masks[surface] > 0) & ~occupied
        resolved[surface] = np.where(current, 255, 0).astype(np.uint8)
        label_map[current] = SURFACE_CLASSES.index(surface)
        occupied |= current
    return {surface: resolved[surface] for surface in SURFACE_CLASSES}, label_map


def refine_masks(image: np.ndarray, raw_masks: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    height, width = image.shape[:2]
    total_area = height * width
    kernel_size = _odd(min(height, width) * 0.012, minimum=3)
    refined = {}
    for surface in SURFACE_CLASSES:
        mask = morphological_cleanup(raw_masks[surface], kernel_size)
        mask = remove_small_components(mask, int(total_area * MIN_COMPONENT_AREA_RATIO[surface]))
        refined[surface] = mask
    if cv2.countNonZero(refined["floor"]) > 0:
        floor = color_refine_boundary(image, refined["floor"], band_width=_odd(kernel_size * 1.5))
        floor = keep_largest_component(morphological_cleanup(floor, kernel_size))
        refined["floor"] = fill_holes(floor)
    for surface in ("window", "door"):
        refined[surface] = fill_holes(refined[surface])
    return resolve_overlaps(refined)


def _flood_region(smoothed: np.ndarray, seeds: list[tuple[int, int]], tolerance: int) -> np.ndarray:
    height, width = smoothed.shape[:2]
    region = np.zeros((height, width), dtype=np.uint8)
    for seed_x, seed_y in seeds:
        flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
        flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        difference = (tolerance, tolerance, tolerance)
        cv2.floodFill(smoothed.copy(), flood_mask, (seed_x, seed_y), (0, 0, 0), difference, difference, flags)
        region = cv2.bitwise_or(region, flood_mask[1:-1, 1:-1])
    return region


def _floor_top_profile(floor_mask: np.ndarray) -> np.ndarray:
    height, width = floor_mask.shape
    has_floor = floor_mask > 0
    first_rows = np.where(has_floor.any(axis=0), has_floor.argmax(axis=0), height)
    return first_rows.astype(np.int32)


def classical_segmentation(image: np.ndarray) -> dict[str, np.ndarray]:
    height, width = image.shape[:2]
    total_area = height * width
    smoothed = cv2.pyrMeanShiftFiltering(image, sp=10, sr=22)
    bottom_seeds = [(int(width * ratio), height - 3) for ratio in (0.2, 0.35, 0.5, 0.65, 0.8)]
    top_seeds = [(int(width * ratio), 2) for ratio in (0.25, 0.5, 0.75)]
    rows = np.arange(height)[:, None]
    floor_allowed = np.broadcast_to(rows >= int(height * FLOOR_MIN_ROW_RATIO), (height, width))
    ceiling_allowed = np.broadcast_to(rows <= int(height * CEILING_MAX_ROW_RATIO), (height, width))
    floor = np.zeros((height, width), dtype=np.uint8)
    for tolerance in (6, 4, 3, 2):
        floor = _flood_region(smoothed, bottom_seeds, tolerance=tolerance)
        if cv2.countNonZero(floor) <= MAX_FLOOR_AREA_RATIO * total_area:
            break
    floor[~floor_allowed] = 0
    ceiling = np.zeros((height, width), dtype=np.uint8)
    for tolerance in (5, 3, 2):
        ceiling = _flood_region(smoothed, top_seeds, tolerance=tolerance)
        if cv2.countNonZero(ceiling) <= MAX_CEILING_AREA_RATIO * total_area:
            break
    ceiling[~ceiling_allowed] = 0
    ceiling = cv2.bitwise_and(ceiling, cv2.bitwise_not(floor))
    remaining = cv2.bitwise_not(cv2.bitwise_or(floor, ceiling))

    hsv = cv2.cvtColor(smoothed, cv2.COLOR_RGB2HSV)
    value_channel = hsv[:, :, 2]
    saturation_channel = hsv[:, :, 1]
    remaining_values = value_channel[remaining > 0]
    bright_threshold = float(np.percentile(remaining_values, 90)) if remaining_values.size else 255.0
    bright_threshold = max(bright_threshold, 170.0)
    window_candidates = ((value_channel >= bright_threshold) & (saturation_channel < 90) & (remaining > 0)).astype(np.uint8) * 255
    window = np.zeros((height, width), dtype=np.uint8)
    contours, _ = cv2.findContours(window_candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        _, _, box_width, box_height = cv2.boundingRect(contour)
        if area < 0.004 * total_area or box_width * box_height == 0:
            continue
        if area / float(box_width * box_height) > 0.55:
            cv2.drawContours(window, [contour], -1, 255, thickness=cv2.FILLED)

    wall_candidates = cv2.bitwise_and(remaining, cv2.bitwise_not(window))
    lab = cv2.cvtColor(smoothed, cv2.COLOR_RGB2LAB).astype(np.float32)
    door = np.zeros((height, width), dtype=np.uint8)
    if cv2.countNonZero(wall_candidates) > 0:
        wall_color = np.median(lab[wall_candidates > 0], axis=0)
        color_distance = np.linalg.norm(lab - wall_color, axis=2)
        different = ((color_distance > 18) & (wall_candidates > 0)).astype(np.uint8) * 255
        different = morphological_cleanup(different, _odd(min(height, width) * 0.01))
        floor_top = _floor_top_profile(floor)
        contours, _ = cv2.findContours(different, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            box_x, box_y, box_width, box_height = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if box_width == 0 or area < 0.008 * total_area:
                continue
            tall_enough = box_height / float(box_width) > 1.4 and box_height > 0.22 * height
            columns = floor_top[box_x:box_x + box_width]
            reaches_floor = columns.size > 0 and box_y + box_height >= int(np.median(columns)) - int(0.03 * height)
            rectangular = area / float(box_width * box_height) > 0.6
            if tall_enough and reaches_floor and rectangular:
                cv2.drawContours(door, [contour], -1, 255, thickness=cv2.FILLED)

    wall = cv2.bitwise_and(wall_candidates, cv2.bitwise_not(door))
    return {"floor": floor, "wall": wall, "ceiling": ceiling, "window": window, "door": door}


class SurfaceSegmenter:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, use_model: bool = True):
        self.model_name = model_name
        self.backend = "classical"
        self.load_error = ""
        self.model = None
        self.processor = None
        self.surface_ids: dict[str, list[int]] = {}
        if use_model:
            self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

            self.processor = SegformerImageProcessor.from_pretrained(self.model_name)
            self.model = SegformerForSemanticSegmentation.from_pretrained(self.model_name)
            self.model.eval()
            torch.set_grad_enabled(False)
            self.surface_ids = _class_ids_from_config(self.model.config.id2label)
            self.backend = "segformer"
        except Exception as error:
            self.load_error = f"{type(error).__name__}: {error}"
            self.model = None
            self.backend = "classical"

    def _model_masks(self, image: np.ndarray) -> dict[str, np.ndarray]:
        import torch

        height, width = image.shape[:2]
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**inputs).logits
        upsampled = torch.nn.functional.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        label_map = upsampled.argmax(dim=1)[0].cpu().numpy()
        return {
            surface: np.where(np.isin(label_map, ids), 255, 0).astype(np.uint8)
            for surface, ids in self.surface_ids.items()
        }

    def segment(self, image: np.ndarray) -> SegmentationResult:
        notes = []
        if self.backend == "segformer":
            raw_masks = self._model_masks(image)
            if cv2.countNonZero(raw_masks["floor"]) == 0:
                notes.append("SegFormer zemin bulamadı, klasik yöntemle zemin tahmini eklendi.")
                raw_masks["floor"] = classical_segmentation(image)["floor"]
        else:
            raw_masks = classical_segmentation(image)
            if self.load_error:
                notes.append(f"Model yüklenemedi, klasik OpenCV bölütlendirme kullanıldı ({self.load_error}).")
        masks, label_map = refine_masks(image, raw_masks)
        return SegmentationResult(masks=masks, label_map=label_map, backend=self.backend, notes=notes)
