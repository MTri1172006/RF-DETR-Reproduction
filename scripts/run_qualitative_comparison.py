"""Thin CLI entry point: qualitative side-by-side sample comparison across models."""

from __future__ import annotations

import argparse
from pathlib import Path

from configs.paper_config import PAPER
from rfdetr_reproduction.baselines.qualitative import run_qualitative_sample_comparison
from rfdetr_reproduction.utils.backup import BackupManager
from rfdetr_reproduction.utils.paths import ProjectPaths, add_path_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize qualitative detection samples comparing improved RF-DETR-NAS vs other models."
    )
    add_path_args(parser)
    parser.add_argument("--split", choices=["valid", "test"], default="test", help="VOC2007 split to sample from.")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of sample images to visualize.")
    parser.add_argument(
        "--selection-mode",
        choices=["diverse", "hard_small", "random"],
        default="diverse",
        help="How to pick samples when --image-ids is not provided.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample selection.")
    parser.add_argument(
        "--image-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit COCO image_ids to visualize.",
    )
    parser.add_argument("--resolution", type=int, default=384, help="Inference resolution for RF-DETR & YOLO.")
    parser.add_argument("--patch-size", type=int, default=16, help="RF-DETR patch size.")
    parser.add_argument("--num-windows", type=int, default=2, help="RF-DETR window count.")
    parser.add_argument("--decoder-layers", type=int, default=6, help="RF-DETR decoder layers.")
    parser.add_argument("--num-queries", type=int, default=300, help="RF-DETR query count.")
    parser.add_argument("--conf-thresh", type=float, default=0.35, help="Confidence threshold for visualization.")
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="IoU threshold for per-image TP/FP/FN stats.")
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
            rfdetr_ckpts["RF-DETR Uniform"] = args.uniform_ckpt
        if args.pab_ckpt is not None:
            rfdetr_ckpts["RF-DETR PAB-NAS"] = args.pab_ckpt
        if args.sandwich_ckpt is not None:
            rfdetr_ckpts["RF-DETR Sandwich NAS"] = args.sandwich_ckpt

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
        num_samples=args.num_samples,
        selection_mode=args.selection_mode,
        seed=args.seed,
        explicit_image_ids=args.image_ids,
        subnet_cfg=subnet_cfg,
        conf_thresh=args.conf_thresh,
        iou_thresh=args.iou_thresh,
        rfdetr_ckpts=rfdetr_ckpts,
        yolo_weights=yolo_weights,
        device_str=args.device,
        backup_manager=backup,
    )


if __name__ == "__main__":
    main()
