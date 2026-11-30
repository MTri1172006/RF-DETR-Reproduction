"""Fair YOLO baseline dataset conversion, training, and test-set comparison (Section 8)."""

from __future__ import annotations

__all__ = [
    "export_coco_to_yolo",
    "train_yolo_baseline",
    "evaluate_yolo_on_coco_split",
    "run_fair_baseline_comparison",
    "run_qualitative_sample_comparison",
    "filter_coco_annotations_to_voc20",
    "run_external_zeroshot_eval",
]


def __getattr__(name: str):
    if name == "export_coco_to_yolo":
        from rfdetr_reproduction.baselines.yolo_dataset import export_coco_to_yolo

        return export_coco_to_yolo
    if name in ("train_yolo_baseline", "evaluate_yolo_on_coco_split"):
        from rfdetr_reproduction.baselines import train_yolo

        return getattr(train_yolo, name)
    if name == "run_fair_baseline_comparison":
        from rfdetr_reproduction.baselines.compare import run_fair_baseline_comparison

        return run_fair_baseline_comparison
    if name == "run_qualitative_sample_comparison":
        from rfdetr_reproduction.baselines.qualitative import run_qualitative_sample_comparison

        return run_qualitative_sample_comparison
    if name in ("filter_coco_annotations_to_voc20", "run_external_zeroshot_eval"):
        from rfdetr_reproduction.baselines import external_eval

        return getattr(external_eval, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
