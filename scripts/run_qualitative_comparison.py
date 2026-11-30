"""Thin CLI entry point: 3-step Pool Evaluation & Performance-Gap Ranked qualitative comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from configs.paper_config import PAPER
from rfdetr_reproduction.baselines.qualitative import (
    MODEL_PAB,
    MODEL_SANDWICH,
    MODEL_UNIFORM,
    run_qualitative_sample_comparison,
)
from rfdetr_reproduction.utils.backup import BackupManager
from rfdetr_reproduction.utils.paths import ProjectPaths, add_path_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run 3-step Pool Evaluation -> PAB-NAS Advantage Ranking -> Story-Grouped "
            "qualitative comparison on VOC2007."
        )
    )
    add_path_args(parser)
    parser.add_argument("--split", choices=["valid", "test"], default="test", help="VOC2007 split to evaluate.")
    parser.add_argument(
        "--pool-size",
        type=int,
        default=500,
        help="Number of images in Pool Evaluation (use 0 or -1 for the entire split, e.g. 4952 test images).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for pool sampling.")
    parser.add_argument(
        "--image-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit COCO image_ids (bypasses automatic ranking).",
    )
    parser.add_argument("--n-group1", type=int, default=2, help="Samples for Group 1 (Low False Positives).")
    parser.add_argument("--n-group2", type=int, default=2, help="Samples for Group 2 (High Recall).")
    parser.add_argument("--n-group3", type=int, default=2, help="Samples for Group 3 (Localization @ IoU=0.75).")
    parser.add_argument("--min-gt-count", type=int, default=3, help="Secondary filter: minimum GT objects per image.")
    parser.add_argument("--min-pab-f1", type=float, default=0.85, help="Secondary filter: minimum PAB-NAS F1.")
    parser.add_argument("--resolution", type=int, default=384, help="Inference resolution for RF-DETR & YOLO.")
    parser.add_argument("--patch-size", type=int, default=16, help="RF-DETR patch size.")
    parser.add_argument("--num-windows", type=int, default=2, help="RF-DETR window count.")
    parser.add_argument("--decoder-layers", type=int, default=6, help="RF-DETR decoder layers.")
    parser.add_argument("--num-queries", type=int, default=300, help="RF-DETR query count.")
    parser.add_argument("--conf-thresh", type=float, default=0.35, help="Confidence threshold for visualization.")
    parser.add_argument("--uniform-ckpt", type=Path, default=None, help="Optional override for Uniform RF-DETR ckpt.")
    parser.add_argument("--pab-ckpt", type=Path, default=None, help="Optional override for PAB-NAS RF-DETR ckpt.")
    parser.add_argument("--sandwich-ckpt", type=Path, default=None, help="Optional override for Sandwich NAS ckpt.")
    parser.add_argument("--yolov8-weights", type=Path, default=None, help="Optional override for YOLOv8n best.pt.")
    parser.add_argument("--yolo11-weights", type=Path, default=None, help="Optional override for YOLO11n best.pt.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--backup-backend", choices=["local", "hf", "wandb", "s3"], default="local")
    parser.add_argument("--backup-dest", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ProjectPaths.from_env_or_args(args.data_dir, args.ckpt_dir, args.output_dir).ensure_dirs()
    backup = BackupManager(backend=args.backup_backend, destination=args.backup_dest)

    subnet_cfg = {
        "resolution": args.resolution,
        "patch_size": args.patch_size,
        "num_windows": args.num_windows,
        "decoder_layers": args.decoder_layers,
        "num_queries": args.num_queries,
    }

    rfdetr_ckpts = None
    if any(p is not None for p in (args.uniform_ckpt, args.pab_ckpt, args.sandwich_ckpt)):
        rfdetr_ckpts = {}
        if args.uniform_ckpt is not None:
            rfdetr_ckpts[MODEL_UNIFORM] = args.uniform_ckpt
        if args.sandwich_ckpt is not None:
            rfdetr_ckpts[MODEL_SANDWICH] = args.sandwich_ckpt
        if args.pab_ckpt is not None:
            rfdetr_ckpts[MODEL_PAB] = args.pab_ckpt

    yolo_weights = None
    if any(p is not None for p in (args.yolov8_weights, args.yolo11_weights)):
        yolo_weights = {}
        if args.yolov8_weights is not None:
            yolo_weights["YOLOv8n"] = args.yolov8_weights
        if args.yolo11_weights is not None:
            yolo_weights["YOLO11n"] = args.yolo11_weights

    run_qualitative_sample_comparison(
        paths=paths,
        paper_config=PAPER,
        split=args.split,
        pool_size=args.pool_size,
        seed=args.seed,
        explicit_image_ids=args.image_ids,
        n_group1=args.n_group1,
        n_group2=args.n_group2,
        n_group3=args.n_group3,
        min_gt_count=args.min_gt_count,
        min_pab_f1=args.min_pab_f1,
        subnet_cfg=subnet_cfg,
        conf_thresh=args.conf_thresh,
        rfdetr_ckpts=rfdetr_ckpts,
        yolo_weights=yolo_weights,
        device_str=args.device,
        backup_manager=backup,
    )


if __name__ == "__main__":
    main()
