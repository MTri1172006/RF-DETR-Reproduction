"""Thin CLI entry point: Zero-Shot evaluation on external COCO-format datasets (Case A: VOC-20 mapping)."""

from __future__ import annotations

import argparse
from pathlib import Path

from configs.paper_config import PAPER
from rfdetr_reproduction.baselines.external_eval import (
    DEFAULT_ZERO_SHOT_SPECS,
    run_external_zeroshot_eval,
)
from rfdetr_reproduction.utils.backup import BackupManager
from rfdetr_reproduction.utils.paths import ProjectPaths, add_path_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-Shot evaluation of VOC2007-trained RF-DETR checkpoints on COCO val2017 or custom COCO datasets."
    )
    add_path_args(parser)
    parser.add_argument(
        "--dataset",
        type=str,
        default="coco_val2017",
        help="Dataset identifier: 'coco_val2017' (auto-downloads) or a custom dataset name.",
    )
    parser.add_argument("--coco-root", type=Path, default=None, help="Directory for COCO val2017 files.")
    parser.add_argument("--custom-img-dir", type=Path, default=None, help="Image directory for custom COCO dataset.")
    parser.add_argument("--custom-ann-json", type=Path, default=None, help="Annotation JSON for custom COCO dataset.")
    parser.add_argument(
        "--scope",
        choices=["nano_peak", "key_4", "custom"],
        default="nano_peak",
        help="Preset subnet list to evaluate ('nano_peak': 384 & 640, 'key_4': 320/384/512/640, 'custom': single subnet).",
    )
    parser.add_argument("--resolution", type=int, default=384, help="Used when --scope custom.")
    parser.add_argument("--patch-size", type=int, default=16, help="Used when --scope custom.")
    parser.add_argument("--num-windows", type=int, default=2, help="Used when --scope custom.")
    parser.add_argument("--decoder-layers", type=int, default=6, help="Used when --scope custom.")
    parser.add_argument("--num-queries", type=int, default=300, help="Used when --scope custom.")
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of evaluated images (default: all VOC-20 filtered images).",
    )
    parser.add_argument("--score-thresh", type=float, default=0.01, help="Score threshold for COCOeval.")
    parser.add_argument("--uniform-ckpt", type=Path, default=None, help="Optional override for Uniform checkpoint.")
    parser.add_argument("--sandwich-ckpt", type=Path, default=None, help="Optional override for Sandwich NAS checkpoint.")
    parser.add_argument("--pab-ckpt", type=Path, default=None, help="Optional override for PAB-NAS checkpoint.")
    parser.add_argument("--force-recompute", action="store_true", help="Ignore cached CSV rows and re-evaluate.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--backup-backend", choices=["local", "hf", "wandb", "s3"], default="local")
    parser.add_argument("--backup-dest", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ProjectPaths.from_env_or_args(args.data_dir, args.ckpt_dir, args.output_dir).ensure_dirs()
    backup = BackupManager(backend=args.backup_backend, destination=args.backup_dest)

    if args.scope == "custom":
        eval_specs = [
            (
                f"Custom ({args.resolution}/p{args.patch_size}/w{args.num_windows}/d{args.decoder_layers}/q{args.num_queries})",
                {
                    "resolution": args.resolution,
                    "patch_size": args.patch_size,
                    "num_windows": args.num_windows,
                    "decoder_layers": args.decoder_layers,
                    "num_queries": args.num_queries,
                },
            )
        ]
    else:
        eval_specs = DEFAULT_ZERO_SHOT_SPECS[args.scope]

    rfdetr_ckpts = None
    if any(p is not None for p in (args.uniform_ckpt, args.sandwich_ckpt, args.pab_ckpt)):
        rfdetr_ckpts = {}
        if args.uniform_ckpt is not None:
            rfdetr_ckpts["Uniform"] = args.uniform_ckpt
        if args.sandwich_ckpt is not None:
            rfdetr_ckpts["Sandwich NAS"] = args.sandwich_ckpt
        if args.pab_ckpt is not None:
            rfdetr_ckpts["PAB-NAS"] = args.pab_ckpt

    run_external_zeroshot_eval(
        paths=paths,
        paper_config=PAPER,
        dataset_name=args.dataset,
        coco_root=args.coco_root,
        custom_img_dir=args.custom_img_dir,
        custom_ann_json=args.custom_ann_json,
        eval_specs=eval_specs,
        max_images=args.max_images,
        score_thresh=args.score_thresh,
        rfdetr_ckpts=rfdetr_ckpts,
        device_str=args.device,
        force_recompute=args.force_recompute,
        backup_manager=backup,
    )


if __name__ == "__main__":
    main()
