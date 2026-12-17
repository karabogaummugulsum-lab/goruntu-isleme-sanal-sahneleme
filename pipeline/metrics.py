import numpy as np

SURFACE_LABELS_TR = {
    "floor": "Zemin",
    "wall": "Duvar",
    "ceiling": "Tavan",
    "window": "Pencere",
    "door": "Kapı",
}


def mask_ratio(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) / float(mask.size) * 100.0


def window_to_wall_ratio(masks: dict[str, np.ndarray]) -> float:
    window_area = np.count_nonzero(masks["window"])
    facade_area = window_area + np.count_nonzero(masks["wall"]) + np.count_nonzero(masks["door"])
    if facade_area == 0:
        return 0.0
    return window_area / float(facade_area) * 100.0


def surface_metrics(masks: dict[str, np.ndarray]) -> dict[str, float]:
    metrics = {f"{SURFACE_LABELS_TR[name]} alanı (%)": mask_ratio(mask) for name, mask in masks.items()}
    metrics["Pencere açıklık oranı (%)"] = window_to_wall_ratio(masks)
    covered = np.zeros(next(iter(masks.values())).shape, dtype=bool)
    for mask in masks.values():
        covered |= mask > 0
    metrics["Sınıflandırılmamış alan (%)"] = 100.0 - mask_ratio(covered)
    return metrics


def format_homography(matrix: np.ndarray) -> str:
    rows = ["[" + "  ".join(f"{value: .6f}" for value in row) + "]" for row in matrix]
    return "\n".join(rows)
