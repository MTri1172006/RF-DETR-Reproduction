"""Zero-shot external dataset evaluation (Case A: Class Mapping to 20 PASCAL VOC classes).

Supports:
  1. Automatic download & preparation of COCO val2017 (filtered & remapped to the 20 VOC classes
     using `VOC_TO_COCO_ID` so VOC-trained checkpoints run zero-shot without modifying weights).
  2. Any custom/Roboflow COCO-format dataset whose classes are a subset of the 20 VOC classes
     (mapped automatically via COCO category_id or class name synonyms).
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from configs.paper_config import NUM_CLASSES, PAPER, VOC_CAT_ID, VOC_CLASSES, VOC_TO_COCO_ID  # noqa: E402
from rfdetr_reproduction.utils.backup import BackupManager, save_dataframe  # noqa: E402
from rfdetr_reproduction.utils.logging import get_logger  # noqa: E402
from rfdetr_reproduction.utils.paths import ProjectPaths  # noqa: E402
from rfdetr_reproduction.utils.plotting import save_figure  # noqa: E402

logger = get_logger(__name__)

COCO_VAL2017_IMG_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_VAL2017_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

# Reverse map: official COCO category_id -> VOC 1-based category_id (1..20)
COCO_ID_TO_VOC_CAT_ID: dict[int, int] = {
    coco_id: VOC_CAT_ID[voc_name] for voc_name, coco_id in VOC_TO_COCO_ID.items()
}

# Name normalization map (handles COCO / Roboflow class naming differences)
_NAME_TO_VOC_CAT_ID: dict[str, int] = {
    **{name.lower(): cid for name, cid in VOC_CAT_ID.items()},
    "airplane": VOC_CAT_ID["aeroplane"],
    "plane": VOC_CAT_ID["aeroplane"],
    "bike": VOC_CAT_ID["bicycle"],
    "motorcycle": VOC_CAT_ID["motorbike"],
    "dining table": VOC_CAT_ID["diningtable"],
    "dining_table": VOC_CAT_ID["diningtable"],
    "potted plant": VOC_CAT_ID["pottedplant"],
    "potted_plant": VOC_CAT_ID["pottedplant"],
    "couch": VOC_CAT_ID["sofa"],
    "tv": VOC_CAT_ID["tvmonitor"],
    "tv/monitor": VOC_CAT_ID["tvmonitor"],
    "tv monitor": VOC_CAT_ID["tvmonitor"],
    "monitor": VOC_CAT_ID["tvmonitor"],
}

DEFAULT_ZERO_SHOT_SPECS: dict[str, list[tuple[str, dict[str, int]]]] = {
    "nano_peak": [
        ("Nano (384/p16/w2/d6/q300)", {"resolution": 384, "patch_size": 16, "num_windows": 2, "decoder_layers": 6, "num_queries": 300}),
        ("Peak (640/p16/w2/d6/q300)", {"resolution": 640, "patch_size": 16, "num_windows": 2, "decoder_layers": 6, "num_queries": 300}),
    ],
    "key_4": [
        ("Tiny (320/p16/w2/d6/q300)", {"resolution": 320, "patch_size": 16, "num_windows": 2, "decoder_layers": 6, "num_queries": 300}),
        ("Nano (384/p16/w2/d6/q300)", {"resolution": 384, "patch_size": 16, "num_windows": 2, "decoder_layers": 6, "num_queries": 300}),
        ("Mid  (512/p16/w2/d6/q300)", {"resolution": 512, "patch_size": 16, "num_windows": 2, "decoder_layers": 6, "num_queries": 300}),
        ("Peak (640/p16/w2/d6/q300)", {"resolution": 640, "patch_size": 16, "num_windows": 2, "decoder_layers": 6, "num_queries": 300}),
    ],
}


def _download_with_progress(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        logger.info("[Cache] Already exists: %s (%.1f MB)", dst, dst.stat().st_size / 1e6)
        return dst
    logger.info("[Download] %s -> %s", url, dst)
    tmp_path = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(dst)
    logger.info("[Downloaded] %s (%.1f MB)", dst, dst.stat().st_size / 1e6)
    return dst


def filter_coco_annotations_to_voc20(
    src_ann_json: Path,
    dst_ann_json: Path,
    mapping_mode: str = "auto",
    keep_empty_images: bool = False,
    drop_crowd: bool = True,
) -> dict[str, Any]:
    """Filter and remap a COCO-format annotation JSON to the 20 PASCAL VOC classes (id 1..20).

    Args:
        src_ann_json: Source COCO JSON (e.g., `instances_val2017.json` or Roboflow `_annotations.coco.json`).
        dst_ann_json: Output path (typically `<img_dir>/_annotations.coco.json` for `SymmetricVOCDetectionDataset`).
        mapping_mode:
            - ``coco_id``: map via official COCO category IDs (`VOC_TO_COCO_ID`).
            - ``name``: map via normalized category names (`airplane` -> `aeroplane`, `tv` -> `tvmonitor`, ...).
            - ``auto``: try category name first, falling back to official COCO category ID.
        keep_empty_images: If False (default), keep only images with >= 1 valid VOC-20 annotation.
        drop_crowd: If True (default), skip annotations with `iscrowd == 1`.

    Returns:
        Summary dictionary with counts of mapped categories, kept images, and kept annotations.
    """
    src_ann_json = Path(src_ann_json)
    dst_ann_json = Path(dst_ann_json)
    raw = json.loads(src_ann_json.read_text(encoding="utf-8"))

    # Build source category_id -> VOC 1-based category_id (1..20)
    src_cat_to_voc_id: dict[int, int] = {}
    matched_names: dict[str, str] = {}
    for cat in raw.get("categories", []):
        cid = int(cat["id"])
        cname = str(cat.get("name", "")).strip().lower()
        voc_id: int | None = None

        if mapping_mode in ("name", "auto") and cname in _NAME_TO_VOC_CAT_ID:
            voc_id = _NAME_TO_VOC_CAT_ID[cname]
        elif mapping_mode in ("coco_id", "auto") and cid in COCO_ID_TO_VOC_CAT_ID:
            voc_id = COCO_ID_TO_VOC_CAT_ID[cid]

        if voc_id is not None:
            src_cat_to_voc_id[cid] = voc_id
            matched_names[cat.get("name", str(cid))] = VOC_CLASSES[voc_id - 1]

    if not src_cat_to_voc_id:
        raise ValueError(
            f"No overlapping VOC-20 categories found in {src_ann_json} (mapping_mode={mapping_mode})."
        )

    kept_anns: list[dict[str, Any]] = []
    kept_img_ids: set[int] = set()
    next_ann_id = 1

    for ann in raw.get("annotations", []):
        src_cid = int(ann["category_id"])
        if src_cid not in src_cat_to_voc_id:
            continue
        if drop_crowd and int(ann.get("iscrowd", 0)) != 0:
            continue
        bbox = ann.get("bbox", [0, 0, 0, 0])
        if len(bbox) != 4 or float(bbox[2]) <= 1.0 or float(bbox[3]) <= 1.0:
            continue

        x, y, w, h = [float(v) for v in bbox]
        img_id = int(ann["image_id"])
        kept_img_ids.add(img_id)
        kept_anns.append(
            {
                "id": next_ann_id,
                "image_id": img_id,
                "category_id": src_cat_to_voc_id[src_cid],
                "bbox": [x, y, w, h],
                "area": float(ann.get("area", w * h)),
                "iscrowd": 0,
            }
        )
        next_ann_id += 1

    all_images = raw.get("images", [])
    if keep_empty_images:
        kept_images = all_images
    else:
        kept_images = [img for img in all_images if int(img["id"]) in kept_img_ids]

    voc_categories = [
        {"id": i + 1, "name": name, "supercategory": "voc20"}
        for i, name in enumerate(VOC_CLASSES)
    ]

    filtered = {
        "info": raw.get("info", {"description": "VOC-20 filtered external COCO dataset"}),
        "licenses": raw.get("licenses", []),
        "images": kept_images,
        "annotations": kept_anns,
        "categories": voc_categories,
    }
    dst_ann_json.parent.mkdir(parents=True, exist_ok=True)
    dst_ann_json.write_text(json.dumps(filtered), encoding="utf-8")

    summary = {
        "src_images": len(all_images),
        "kept_images": len(kept_images),
        "src_annotations": len(raw.get("annotations", [])),
        "kept_annotations": len(kept_anns),
        "matched_classes": len(set(src_cat_to_voc_id.values())),
        "class_mapping": matched_names,
        "output_json": str(dst_ann_json),
    }
    logger.info(
        "[VOC-20 Class Mapping] Matched %d/20 VOC classes | images: %d/%d | annotations: %d/%d -> %s",
        summary["matched_classes"],
        summary["kept_images"],
        summary["src_images"],
        summary["kept_annotations"],
        summary["src_annotations"],
        dst_ann_json,
    )
    return summary


def prepare_coco_val2017_voc20(
    coco_root: Path,
    force_rebuild_json: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Download COCO val2017 (if needed) and build VOC-20 remapped `_annotations.coco.json`."""
    coco_root = Path(coco_root)
    coco_root.mkdir(parents=True, exist_ok=True)

    val_img_dir = coco_root / "val2017"
    raw_ann_json = coco_root / "annotations" / "instances_val2017.json"
    voc20_ann_json = val_img_dir / "_annotations.coco.json"

    if not val_img_dir.exists() or not any(val_img_dir.glob("*.jpg")):
        img_zip = _download_with_progress(COCO_VAL2017_IMG_URL, coco_root / "val2017.zip")
        logger.info("[Extract] Extracting %s -> %s ...", img_zip.name, coco_root)
        with zipfile.ZipFile(img_zip, "r") as zf:
            zf.extractall(coco_root)

    if not raw_ann_json.exists():
        ann_zip = _download_with_progress(COCO_VAL2017_ANN_URL, coco_root / "annotations_trainval2017.zip")
        logger.info("[Extract] Extracting instances_val2017.json from %s ...", ann_zip.name)
        with zipfile.ZipFile(ann_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith("instances_val2017.json"):
                    zf.extract(member, coco_root)
                    break

    if not raw_ann_json.exists():
        raise FileNotFoundError(f"Expected COCO val2017 annotations at {raw_ann_json}")

    if force_rebuild_json or not voc20_ann_json.exists():
        summary = filter_coco_annotations_to_voc20(
            src_ann_json=raw_ann_json,
            dst_ann_json=voc20_ann_json,
            mapping_mode="auto",
            keep_empty_images=False,
            drop_crowd=True,
        )
    else:
        existing = json.loads(voc20_ann_json.read_text(encoding="utf-8"))
        summary = {
            "kept_images": len(existing.get("images", [])),
            "kept_annotations": len(existing.get("annotations", [])),
            "matched_classes": len(existing.get("categories", [])),
            "output_json": str(voc20_ann_json),
        }
        logger.info(
            "[Cache] Reusing VOC-20 remapped COCO val2017 JSON: %d images, %d annotations -> %s",
            summary["kept_images"],
            summary["kept_annotations"],
            voc20_ann_json,
        )

    return val_img_dir, summary


def plot_zeroshot_comparison(
    results_df: pd.DataFrame,
    out_path: Path,
    dataset_label: str = "COCO val2017 (20 VOC Shared Classes)",
) -> Path:
    """Render a 2-panel comparison chart: mAP@50:95 across subnets and AP breakdown (S/M/L)."""
    if results_df.empty:
        raise ValueError("Cannot plot empty zero-shot evaluation results.")

    methods = list(results_df["method"].unique())
    subnets = list(results_df["subnet"].unique())
    colors = {
        "Uniform": "#1f77b4",
        "RF-DETR Uniform": "#1f77b4",
        "Sandwich NAS": "#d62728",
        "RF-DETR Sandwich NAS": "#d62728",
        "PAB-NAS": "#2ca02c",
        "RF-DETR PAB-NAS": "#2ca02c",
        "PAB-NAS (Warmup111)": "#9467bd",
        "RF-DETR PAB-NAS (Warmup111)": "#9467bd",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel 1: Grouped bar chart of mAP@50:95 across subnets
    ax1 = axes[0]
    x = np.arange(len(subnets))
    width = 0.78 / max(len(methods), 1)
    for m_idx, m_name in enumerate(methods):
        sub = results_df[results_df["method"] == m_name].set_index("subnet")
        vals = [float(sub.loc[s, "map"]) if s in sub.index else 0.0 for s in subnets]
        offset = (m_idx - (len(methods) - 1) / 2.0) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=m_name,
            color=colors.get(m_name, None),
            alpha=0.9,
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.35,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    short_subnets = [s.split("(")[0].strip() + f"\n({s.split('(')[1]}" if "(" in s else s for s in subnets]
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_subnets, fontsize=9)
    ax1.set_ylabel("Zero-Shot mAP@50:95 (%)")
    ax1.set_title(f"Zero-Shot mAP@50:95 across Subnets\n{dataset_label}", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left")

    # Panel 2: Scale breakdown (mAP50, AP_S, AP_M, AP_L) on the highest-resolution subnet
    ax2 = axes[1]
    top_res = int(results_df["resolution"].max())
    top_df = results_df[results_df["resolution"] == top_res]
    metrics = [("map", "mAP"), ("map50", "mAP@50"), ("ap_s", "AP_S"), ("ap_m", "AP_M"), ("ap_l", "AP_L")]
    x2 = np.arange(len(metrics))
    width2 = 0.78 / max(len(methods), 1)

    for m_idx, m_name in enumerate(methods):
        sub = top_df[top_df["method"] == m_name]
        vals = [float(sub.iloc[0][col]) if len(sub) else 0.0 for col, _ in metrics]
        offset = (m_idx - (len(methods) - 1) / 2.0) * width2
        bars = ax2.bar(
            x2 + offset,
            vals,
            width=width2 * 0.92,
            label=m_name,
            color=colors.get(m_name, None),
            alpha=0.9,
        )
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.35,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in metrics], fontsize=9.5)
    ax2.set_ylabel("AP (%)")
    ax2.set_title(f"Scale Breakdown at r={top_res}\n{dataset_label}", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right")

    return save_figure(fig, out_path, dpi=220)


def _resolve_rfdetr_ckpts(paths: ProjectPaths) -> dict[str, Path]:
    candidates = [
        ("Uniform", [paths.nas_ema_ckpt, paths.nas_latest_ckpt]),
        (
            "Sandwich NAS",
            [
                paths.nas_ckpt_dir / "nas_supernet_sandwich_nas_ema_only.pth",
                paths.nas_ckpt_dir / "nas_supernet_sandwich_nas_latest.pth",
            ],
        ),
        (
            "PAB-NAS",
            [
                paths.nas_ckpt_dir / "nas_supernet_pab_nas_ema_only.pth",
                paths.nas_ckpt_dir / "nas_supernet_pab_nas_latest.pth",
            ],
        ),
        (
            "PAB-NAS (Warmup111)",
            [
                paths.nas_ckpt_dir / "nas_supernet_pab_nas_warmup111_ema_only.pth",
                paths.nas_ckpt_dir / "nas_supernet_pab_nas_warmup111_latest.pth",
            ],
        ),
    ]
    resolved: dict[str, Path] = {}
    for name, cands in candidates:
        found = next((p for p in cands if p.exists()), None)
        if found is not None:
            resolved[name] = found
    return resolved


def run_external_zeroshot_eval(
    paths: ProjectPaths,
    paper_config: dict[str, Any] = PAPER,
    dataset_name: str = "coco_val2017",
    coco_root: Path | None = None,
    custom_img_dir: Path | None = None,
    custom_ann_json: Path | None = None,
    eval_specs: list[tuple[str, dict[str, int]]] | None = None,
    max_images: int | None = None,
    score_thresh: float = 0.01,
    rfdetr_ckpts: dict[str, Path] | None = None,
    device_str: str | None = None,
    force_recompute: bool = False,
    backup_manager: BackupManager | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Run Zero-Shot evaluation of VOC-trained checkpoints on an external VOC-20-mapped dataset."""
    import torch

    from rfdetr_reproduction.data.dataset import SymmetricVOCDetectionDataset
    from rfdetr_reproduction.nas.adapter import RFDETRNASAdapter, build_official_rfdetr_supernet
    from rfdetr_reproduction.search.evaluation import evaluate_subnet_coco
    from rfdetr_reproduction.training.checkpoint import load_ema_weights
    from rfdetr_reproduction.training.train_utils import resolve_device_and_amp

    paths.ensure_dirs()
    out_dir = paths.output_dir / "external_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare external dataset with VOC-20 class mapping
    if dataset_name == "coco_val2017":
        resolved_coco_root = Path(coco_root) if coco_root else (paths.data_dir / "coco_val2017")
        split_dir, ds_summary = prepare_coco_val2017_voc20(resolved_coco_root)
        dataset_label = "COCO val2017 (20 VOC Shared Classes)"
        tag = "coco_val2017_voc20"
    else:
        if custom_img_dir is None or custom_ann_json is None:
            raise ValueError("For custom external dataset, both --custom-img-dir and --custom-ann-json are required.")
        split_dir = Path(custom_img_dir)
        dst_json = split_dir / "_annotations.coco.json"
        if Path(custom_ann_json).resolve() != dst_json.resolve() or force_recompute:
            ds_summary = filter_coco_annotations_to_voc20(
                src_ann_json=Path(custom_ann_json),
                dst_ann_json=dst_json,
                mapping_mode="auto",
                keep_empty_images=False,
                drop_crowd=True,
            )
        else:
            ds_summary = {"output_json": str(dst_json)}
        dataset_label = f"{dataset_name} (VOC-20 Mapped)"
        tag = f"{dataset_name}_voc20"

    ext_ds = SymmetricVOCDetectionDataset(split_dir, is_train=False)
    n_eval = min(max_images, len(ext_ds)) if max_images is not None else len(ext_ds)
    logger.info(
        "[External Zero-Shot Eval] Dataset=%s | Evaluating %d/%d VOC-20 filtered images (summary=%s)",
        dataset_label,
        n_eval,
        len(ext_ds),
        ds_summary.get("matched_classes", 20),
    )

    specs = eval_specs or DEFAULT_ZERO_SHOT_SPECS["nano_peak"]
    resolved_ckpts = (
        {k: Path(v) for k, v in rfdetr_ckpts.items() if Path(v).exists()}
        if rfdetr_ckpts is not None
        else _resolve_rfdetr_ckpts(paths)
    )
    if not resolved_ckpts:
        raise FileNotFoundError("No RF-DETR checkpoints found for zero-shot evaluation.")

    csv_path = out_dir / f"{tag}_zeroshot.csv"
    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str, int]] = set()

    if csv_path.exists() and not force_recompute:
        prev_df = pd.read_csv(csv_path)
        rows = prev_df.to_dict("records")
        for r in rows:
            done_keys.add((str(r["method"]), str(r["subnet"]), int(r["num_images"])))
        logger.info("[Resume] Loaded %d existing zero-shot rows from %s", len(rows), csv_path.name)

    device, amp_dtype, is_cuda = resolve_device_and_amp(device_str)
    official_model, _, postprocessors, _ = build_official_rfdetr_supernet(
        dataset_root=split_dir.parent,
        num_classes=NUM_CLASSES,
        device=device,
        paper_config=paper_config,
    )
    adapter = RFDETRNASAdapter(official_model, paper_config=paper_config).to(device).eval()

    for method_name, ckpt_path in resolved_ckpts.items():
        pending = [
            (label, cfg)
            for label, cfg in specs
            if (method_name, label, n_eval) not in done_keys
        ]
        if not pending:
            logger.info("[Skip] %s already evaluated for all requested subnets.", method_name)
            continue

        logger.info("Loading %s from %s for Zero-Shot eval...", method_name, ckpt_path)
        load_ema_weights(ckpt_path, official_model, device=device)
        adapter.eval()

        for label, cfg in pending:
            logger.info("  -> [%s] %s on %d images...", method_name, label, n_eval)
            metrics = evaluate_subnet_coco(
                adapter=adapter,
                cfg=cfg,
                dataset=ext_ds,
                postprocessors=postprocessors,
                device=device,
                amp_dtype=amp_dtype,
                max_images=max_images,
                score_thresh=score_thresh,
            )
            row = {
                "dataset": dataset_label,
                "method": method_name,
                "subnet": label,
                "resolution": int(cfg["resolution"]),
                "patch_size": int(cfg["patch_size"]),
                "num_windows": int(cfg["num_windows"]),
                "decoder_layers": int(cfg["decoder_layers"]),
                "num_queries": int(cfg["num_queries"]),
                "num_images": n_eval,
                "map": round(metrics["map"] * 100.0, 2),
                "map50": round(metrics["map50"] * 100.0, 2),
                "ap_s": round(metrics["ap_s"] * 100.0, 2),
                "ap_m": round(metrics["ap_m"] * 100.0, 2),
                "ap_l": round(metrics["ap_l"] * 100.0, 2),
            }
            rows.append(row)
            done_keys.add((method_name, label, n_eval))
            save_dataframe(pd.DataFrame(rows), csv_path)
            logger.info(
                "     Result: mAP=%.2f%% | mAP50=%.2f%% | AP_S=%.2f%% | AP_M=%.2f%% | AP_L=%.2f%%",
                row["map"],
                row["map50"],
                row["ap_s"],
                row["ap_m"],
                row["ap_l"],
            )

    del adapter, official_model
    if is_cuda:
        torch.cuda.empty_cache()

    results_df = pd.DataFrame(rows)
    save_dataframe(results_df, csv_path)

    png_path = plot_zeroshot_comparison(
        results_df=results_df,
        out_path=out_dir / f"{tag}_zeroshot_comparison.png",
        dataset_label=dataset_label,
    )
    logger.info("Saved Zero-Shot comparison chart -> %s", png_path)

    if backup_manager is not None:
        backup_manager.sync_files([csv_path, png_path], subdir="external_eval", exts=(".csv", ".png"))

    return results_df, png_path
