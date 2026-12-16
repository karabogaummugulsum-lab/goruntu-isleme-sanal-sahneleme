from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_LONG_SIDE = 960
DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_GRID = 8
DENOISE_METHODS = ("bilateral", "gaussian")


@dataclass
class PreprocessResult:
    original: np.ndarray
    resized: np.ndarray
    enhanced: np.ndarray
    scale: float


def resize_keep_aspect(image: np.ndarray, long_side: int = DEFAULT_LONG_SIDE) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = long_side / float(max(height, width))
    new_size = (int(round(width * scale)), int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, new_size, interpolation=interpolation), scale


def apply_clahe_lab(image: np.ndarray, clip_limit: float = DEFAULT_CLIP_LIMIT, tile_grid: int = DEFAULT_TILE_GRID) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    equalized_lightness = clahe.apply(lightness)
    return cv2.cvtColor(cv2.merge((equalized_lightness, channel_a, channel_b)), cv2.COLOR_LAB2RGB)


def reduce_noise(image: np.ndarray, method: str = "bilateral") -> np.ndarray:
    if method == "gaussian":
        return cv2.GaussianBlur(image, (5, 5), 0)
    return cv2.bilateralFilter(image, d=7, sigmaColor=50, sigmaSpace=50)


def preprocess_room(
    image: np.ndarray,
    long_side: int = DEFAULT_LONG_SIDE,
    clip_limit: float = DEFAULT_CLIP_LIMIT,
    denoise_method: str = "bilateral",
) -> PreprocessResult:
    resized, scale = resize_keep_aspect(image, long_side)
    enhanced = reduce_noise(apply_clahe_lab(resized, clip_limit), denoise_method)
    return PreprocessResult(original=image, resized=resized, enhanced=enhanced, scale=scale)
