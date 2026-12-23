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
from pipeline.room_geometry import RoomScale, check_scale_consistency, estimate_room_scale, scale_from_room_width
from pipeline.planner import FurnitureItem, Placement, RoomPlan, compose_plan, plan_room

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
    "RoomScale",
    "check_scale_consistency",
    "estimate_room_scale",
    "scale_from_room_width",
    "FurnitureItem",
    "Placement",
    "RoomPlan",
    "compose_plan",
    "plan_room",
    "surface_metrics",
]
