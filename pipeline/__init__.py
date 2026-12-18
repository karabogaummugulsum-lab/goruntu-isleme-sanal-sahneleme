from pipeline.preprocessing import PreprocessResult, preprocess_room
from pipeline.segmentation import SURFACE_CLASSES, SegmentationResult, SurfaceSegmenter
from pipeline.perspective import (
    PlacementCheck,
    StagingResult,
    FloorSpan,
    check_placement,
    floor_span_at_depth,
    prepare_furniture,
    real_size_ratio,
    stage_furniture,
    suggest_placement_quad,
)
from pipeline.metrics import format_homography, surface_metrics

__all__ = [
    "PreprocessResult",
    "preprocess_room",
    "SURFACE_CLASSES",
    "SegmentationResult",
    "SurfaceSegmenter",
    "PlacementCheck",
    "StagingResult",
    "FloorSpan",
    "check_placement",
    "floor_span_at_depth",
    "real_size_ratio",
    "prepare_furniture",
    "stage_furniture",
    "suggest_placement_quad",
    "format_homography",
    "surface_metrics",
]
