"""Qualitative side-by-side sample comparison across improved RF-DETR-NAS and baseline models."""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from configs.paper_config import NUM_CLASSES, PAPER, VOC_CLASSES  # noqa: E402
from rfdetr_reproduction.utils.backup import BackupManager, save_dataframe  # noqa: E402
from rfdetr_reproduction.utils.logging import get_logger  # noqa: E402
from rfdetr_reproduction.utils.paths import ProjectPaths  # noqa: E402
from rfdetr_reproduction.utils.plotting import save_figure  # noqa: E402

if TYPE_CHECKING:
    import torch
    from pycocotools.coco import COCO

    from rfdetr_reproduction.data.dataset import SymmetricVOCDetectionDataset
    from rfdetr_reproduction.nas.adapter import RFDETRNASAdapter

logger = get_logger(__name__)

# High-contrast, colorblind-friendly palette for 20 Pascal VOC classes
_CLASS_PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
    "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#808080",
]


def get_class_color(class_id: int) -> str:
    """Return a consistent hex color for a 0-based VOC class index."""
    return _CLASS_PALETTE[int(class_id) % len(_CLASS_PALETTE)]


def compute_box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-8), 0.0).astype(np.float32)


def evaluate_sample_detections(
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    pred_boxes: np.ndarray,
    pred_labels: np.ndarray,
    pred_scores: np.ndarray,
    iou_thresh: float = 0.5,
) -> dict[str, float | int]:
    """Greedy class-aware TP/FP/FN matching at `iou_thresh` for a single image."""
    n_gt = int(len(gt_boxes))
    n_pred = int(len(pred_boxes))
    if n_pred == 0:
        return {
            "gt_count": n_gt,
            "pred_count": 0,
            "tp": 0,
            "fp": 0,
            "fn": n_gt,
            "precision": 1.0 if n_gt == 0 else 0.0,
            "recall": 1.0 if n_gt == 0 else 0.0,
            "f1": 1.0 if n_gt == 0 else 0.0,
        }
    if n_gt == 0:
        return {
            "gt_count": 0,
            "pred_count": n_pred,
            "tp": 0,
            "fp": n_pred,
            "fn": 0,
            "precision": 0.0,
            "recall": 1.0,
            "f1": 0.0,
        }

    order = np.argsort(-np.asarray(pred_scores, dtype=np.float32))
    iou_mat = compute_box_iou_matrix(pred_boxes, gt_boxes)
    matched_gt = np.zeros(n_gt, dtype=bool)
    tp = 0
    fp = 0

    for p_idx in order:
        p_cls = int(pred_labels[p_idx])
        best_iou = -1.0
        best_g = -1
        for g_idx in range(n_gt):
            if matched_gt[g_idx] or int(gt_labels[g_idx]) != p_cls:
                continue
            iou = float(iou_mat[p_idx, g_idx])
            if iou > best_iou:
                best_iou = iou
                best_g = g_idx
        if best_g >= 0 and best_iou >= iou_thresh:
            matched_gt[best_g] = True
            tp += 1
        else:
            fp += 1

    fn = int(n_gt - tp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "gt_count": n_gt,
        "pred_count": n_pred,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def select_comparison_image_ids(
    coco: COCO,
    num_samples: int = 5,
    selection_mode: str = "diverse",
    seed: int = 42,
    explicit_image_ids: list[int] | None = None,
) -> list[int]:
    """Choose representative VOC2007 images for qualitative model comparison.

    Modes:
      - ``diverse``: stratified mix of moderate, crowded, and small-object scenes.
      - ``hard_small``: prioritize images with small objects (area < 48*48) and multiple instances.
      - ``random``: deterministic random subset of images containing at least 1 GT box.
    """
    all_ids = sorted(coco.getImgIds())
    if explicit_image_ids:
        valid_set = set(all_ids)
        selected = [int(i) for i in explicit_image_ids if int(i) in valid_set]
        if not selected:
            raise ValueError(f"None of the requested image_ids exist in dataset: {explicit_image_ids}")
        return selected

    if num_samples <= 0:
        raise ValueError("num_samples must be positive.")

    rng = random.Random(seed)
    records = []
    for img_id in all_ids:
        anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id))
        valid_anns = [a for a in anns if a["bbox"][2] > 1.0 and a["bbox"][3] > 1.0]
        if not valid_anns:
            continue
        areas = [float(a["bbox"][2] * a["bbox"][3]) for a in valid_anns]
        n_objs = len(valid_anns)
        n_classes = len({int(a["category_id"]) for a in valid_anns})
        n_small = sum(1 for ar in areas if ar < (48.0 * 48.0))
        records.append(
            {
                "img_id": img_id,
                "n_objs": n_objs,
                "n_classes": n_classes,
                "n_small": n_small,
                "min_area": min(areas),
            }
        )

    if not records:
        return all_ids[:num_samples]

    if selection_mode == "random":
        pool = [r["img_id"] for r in records]
        rng.shuffle(pool)
        return pool[: min(num_samples, len(pool))]

    if selection_mode == "hard_small":
        ranked = sorted(
            records,
            key=lambda r: (r["n_small"], r["n_objs"], r["n_classes"], -r["min_area"]),
            reverse=True,
        )
        top_pool = ranked[: max(num_samples * 5, 25)]
        rng.shuffle(top_pool)
        return [r["img_id"] for r in top_pool[: min(num_samples, len(top_pool))]]

    if selection_mode == "diverse":
        # Buckets: (1) crowded multi-class, (2) small-object scenes, (3) medium 2-4 objects
        crowded = [r["img_id"] for r in records if r["n_objs"] >= 5 and r["n_classes"] >= 2]
        small_obj = [r["img_id"] for r in records if r["n_small"] >= 2 and r["n_objs"] >= 3]
        medium = [r["img_id"] for r in records if 2 <= r["n_objs"] <= 4 and r["n_classes"] >= 2]
        fallback = [r["img_id"] for r in records]

        for bucket in (crowded, small_obj, medium, fallback):
            rng.shuffle(bucket)

        chosen: list[int] = []
        seen: set[int] = set()
        buckets = [small_obj, crowded, medium, fallback]
        b_idx = 0
        while len(chosen) < min(num_samples, len(records)):
            bucket = buckets[b_idx % len(buckets)]
            b_idx += 1
            while bucket and bucket[-1] in seen:
                bucket.pop()
            if bucket:
                cid = bucket.pop()
                seen.add(cid)
                chosen.append(cid)
            elif all(len(b) == 0 for b in buckets):
                break
        return chosen

    raise ValueError(
        f"Unsupported selection_mode={selection_mode!r}. Expected 'diverse', 'hard_small', or 'random'."
    )


def draw_detections_on_axis(
    ax: plt.Axes,
    image: Image.Image | np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray | None = None,
    title: str = "",
    class_names: list[str] = VOC_CLASSES,
    max_boxes: int = 30,
) -> None:
    """Render an image with color-coded bounding boxes and crisp text labels onto a Matplotlib axis."""
    ax.imshow(image)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    ax.axis("off")

    n = min(len(boxes), max_boxes)
    if scores is not None and len(scores) > 0:
        order = np.argsort(-np.asarray(scores, dtype=np.float32))[:n]
    else:
        order = np.arange(n)

    for idx in order:
        x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
        w, h = x2 - x1, y2 - y1
        if w <= 1.0 or h <= 1.0:
            continue
        cls_id = int(labels[idx])
        cls_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
        color = get_class_color(cls_id)

        rect = patches.Rectangle(
            (x1, y1),
            w,
            h,
            linewidth=2.0,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)

        label_text = f"{cls_name} {scores[idx]:.2f}" if scores is not None else cls_name
        ax.text(
            x1,
            max(y1 - 3.0, 2.0),
            label_text,
            fontsize=7.5,
            fontweight="bold",
            color="white",
            va="bottom",
            ha="left",
            bbox={"facecolor": color, "alpha": 0.82, "pad": 1.5, "edgecolor": "none"},
            clip_on=True,
        )


def render_sample_comparison_figure(
    image: Image.Image,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    model_predictions: dict[str, dict[str, Any]],
    image_label: str,
    out_path: Path,
    iou_thresh: float = 0.5,
) -> tuple[Path, list[dict[str, Any]]]:
    """Render a single-row side-by-side comparison figure for one image and return per-model stats."""
    model_names = list(model_predictions.keys())
    n_cols = 1 + len(model_names)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.6 * n_cols, 4.4))
    if n_cols == 1:
        axes = [axes]

    draw_detections_on_axis(
        axes[0],
        image=image,
        boxes=gt_boxes,
        labels=gt_labels,
        scores=None,
        title=f"Ground Truth\n({len(gt_boxes)} objects)",
    )

    stats_rows: list[dict[str, Any]] = []
    for col_idx, model_name in enumerate(model_names, start=1):
        pred = model_predictions[model_name]
        p_boxes = np.asarray(pred["boxes"], dtype=np.float32)
        p_labels = np.asarray(pred["labels"], dtype=np.int64)
        p_scores = np.asarray(pred["scores"], dtype=np.float32)

        stats = evaluate_sample_detections(
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            pred_boxes=p_boxes,
            pred_labels=p_labels,
            pred_scores=p_scores,
            iou_thresh=iou_thresh,
        )
        stats_rows.append({"model": model_name, **stats})

        panel_title = (
            f"{model_name}\n"
            f"Pred:{stats['pred_count']} | TP:{stats['tp']} FP:{stats['fp']} FN:{stats['fn']}"
        )
        draw_detections_on_axis(
            axes[col_idx],
            image=image,
            boxes=p_boxes,
            labels=p_labels,
            scores=p_scores,
            title=panel_title,
        )

    fig.suptitle(f"Qualitative Comparison — {image_label}", fontsize=12, fontweight="bold", y=1.01)
    saved = save_figure(fig, out_path, dpi=200)
    return saved, stats_rows


def render_multi_sample_grid(
    samples_data: list[dict[str, Any]],
    model_names: list[str],
    out_path: Path,
    iou_thresh: float = 0.5,
) -> Path:
    """Render a multi-row grid where each row is one sample and each column is GT or a model."""
    n_rows = len(samples_data)
    n_cols = 1 + len(model_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.3 * n_cols, 3.8 * n_rows), squeeze=False)

    for r_idx, sample in enumerate(samples_data):
        image = sample["image"]
        gt_boxes = sample["gt_boxes"]
        gt_labels = sample["gt_labels"]
        preds = sample["predictions"]
        img_tag = sample["image_label"]

        gt_title = f"Ground Truth ({len(gt_boxes)} objs)" if r_idx == 0 else f"GT ({len(gt_boxes)} objs)"
        draw_detections_on_axis(
            axes[r_idx, 0],
            image=image,
            boxes=gt_boxes,
            labels=gt_labels,
            scores=None,
            title=f"{img_tag}\n{gt_title}",
        )

        for c_idx, model_name in enumerate(model_names, start=1):
            pred = preds[model_name]
            p_boxes = np.asarray(pred["boxes"], dtype=np.float32)
            p_labels = np.asarray(pred["labels"], dtype=np.int64)
            p_scores = np.asarray(pred["scores"], dtype=np.float32)
            stats = evaluate_sample_detections(
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                pred_boxes=p_boxes,
                pred_labels=p_labels,
                pred_scores=p_scores,
                iou_thresh=iou_thresh,
            )
            header = f"{model_name}\n" if r_idx == 0 else ""
            panel_title = f"{header}TP:{stats['tp']} FP:{stats['fp']} FN:{stats['fn']}"
            draw_detections_on_axis(
                axes[r_idx, c_idx],
                image=image,
                boxes=p_boxes,
                labels=p_labels,
                scores=p_scores,
                title=panel_title,
            )

    fig.suptitle(
        "Qualitative Detection Comparison: Improved RF-DETR-NAS vs Baselines (VOC2007)",
        fontsize=14,
        fontweight="bold",
        y=1.005,
    )
    return save_figure(fig, out_path, dpi=200)


def predict_rfdetr_on_samples(
    adapter: RFDETRNASAdapter,
    cfg: dict[str, Any],
    dataset: SymmetricVOCDetectionDataset,
    sample_indices: list[int],
    postprocessors: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype,
    conf_thresh: float = 0.35,
) -> dict[int, dict[str, np.ndarray]]:
    """Run RF-DETR subnet inference on selected dataset indices and return xyxy predictions."""
    import torch
    import torch.nn.functional as F

    from rfdetr_reproduction.nas.adapter import get_nested_tensor_helpers

    _, nested_tensor_from_list = get_nested_tensor_helpers()
    adapter.eval()
    adapter.activate_subnet(cfg, mode="inference")
    res = int(cfg["resolution"])
    postproc = postprocessors["bbox"]
    is_cuda = device.type == "cuda"

    results: dict[int, dict[str, np.ndarray]] = {}
    with torch.no_grad():
        for idx in sample_indices:
            img_t, tgt = dataset[idx]
            img_id = int(tgt["image_id"].item())
            orig_size = tgt["orig_size"].unsqueeze(0).to(device)

            img_resized = F.interpolate(
                img_t.unsqueeze(0), size=(res, res), mode="bilinear", align_corners=False
            )
            samples = nested_tensor_from_list([img_resized.squeeze(0)]).to(device)

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=is_cuda):
                outputs = adapter(samples)

            out_fp32 = {
                "pred_logits": outputs["pred_logits"].float(),
                "pred_boxes": outputs["pred_boxes"].float(),
            }
            preds = postproc(out_fp32, orig_size)[0]
            scores = preds["scores"].cpu().numpy()
            labels = preds["labels"].cpu().numpy()
            boxes = preds["boxes"].cpu().numpy()

            keep = scores >= conf_thresh
            results[img_id] = {
                "boxes": boxes[keep].astype(np.float32),
                "labels": labels[keep].astype(np.int64),
                "scores": scores[keep].astype(np.float32),
            }
    return results


def predict_yolo_on_samples(
    weights_path: Path,
    split_dir: Path,
    coco: COCO,
    image_ids: list[int],
    imgsz: int = 384,
    conf_thresh: float = 0.35,
) -> dict[int, dict[str, np.ndarray]]:
    """Run Ultralytics YOLO inference on selected VOC2007 images and return xyxy predictions."""
    from ultralytics import YOLO

    yolo_model = YOLO(str(weights_path))
    results: dict[int, dict[str, np.ndarray]] = {}
    for img_id in image_ids:
        info = coco.loadImgs(img_id)[0]
        img_path = str(split_dir / info["file_name"])
        res = yolo_model.predict(img_path, imgsz=imgsz, conf=conf_thresh, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            results[img_id] = {
                "boxes": res.boxes.xyxy.cpu().numpy().astype(np.float32),
                "labels": res.boxes.cls.cpu().numpy().astype(np.int64),
                "scores": res.boxes.conf.cpu().numpy().astype(np.float32),
            }
        else:
            results[img_id] = {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
                "scores": np.zeros((0,), dtype=np.float32),
            }
    return results


def _resolve_default_rfdetr_ckpts(paths: ProjectPaths) -> dict[str, Path]:
    """Discover available RF-DETR checkpoints (Baseline Uniform + improved PAB-NAS / Sandwich NAS)."""
    candidates: list[tuple[str, list[Path]]] = [
        (
            "RF-DETR Uniform",
            [
                paths.nas_ema_ckpt,
                paths.nas_latest_ckpt,
            ],
        ),
        (
            "RF-DETR PAB-NAS",
            [
                paths.nas_ckpt_dir / "nas_supernet_pab_nas_ema_only.pth",
                paths.nas_ckpt_dir / "nas_supernet_pab_nas_latest.pth",
            ],
        ),
        (
            "RF-DETR Sandwich NAS",
            [
                paths.nas_ckpt_dir / "nas_supernet_sandwich_nas_ema_only.pth",
                paths.nas_ckpt_dir / "nas_supernet_sandwich_nas_latest.pth",
            ],
        ),
    ]
    resolved: dict[str, Path] = {}
    for label, cand_paths in candidates:
        found = next((p for p in cand_paths if p.exists()), None)
        if found is not None:
            resolved[label] = found
    return resolved


def _resolve_default_yolo_weights(paths: ProjectPaths) -> dict[str, Path]:
    """Discover trained YOLOv8n / YOLO11n checkpoints if present in outputs/baselines/yolo_runs."""
    resolved: dict[str, Path] = {}
    for tag in ("YOLOv8n", "YOLO11n"):
        candidates = [
            paths.baselines_output_dir / "yolo_runs" / tag / "weights" / "best.pt",
            paths.output_dir / "yolo_runs" / tag / "weights" / "best.pt",
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found is not None:
            resolved[tag] = found
    return resolved


def run_qualitative_sample_comparison(
    paths: ProjectPaths,
    paper_config: dict[str, Any] = PAPER,
    split: str = "test",
    num_samples: int = 5,
    selection_mode: str = "diverse",
    seed: int = 42,
    explicit_image_ids: list[int] | None = None,
    subnet_cfg: dict[str, int] | None = None,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.5,
    rfdetr_ckpts: dict[str, Path] | None = None,
    yolo_weights: dict[str, Path] | None = None,
    device_str: str | None = None,
    backup_manager: BackupManager | None = None,
) -> tuple[pd.DataFrame, Path, list[Path]]:
    """Run visual side-by-side sample comparison across improved RF-DETR-NAS and other models.

    Returns:
        (summary_df, combined_grid_path, per_sample_paths)
    """
    paths.ensure_dirs()
    qual_dir = paths.output_dir / "qualitative"
    qual_dir.mkdir(parents=True, exist_ok=True)

    split_dir = paths.dataset_root / split
    if not (split_dir / "_annotations.coco.json").exists():
        raise FileNotFoundError(
            f"COCO annotations not found at {split_dir / '_annotations.coco.json'}. "
            "Run scripts/prepare_dataset.py first."
        )

    cfg = subnet_cfg or {
        "resolution": 384,
        "patch_size": 16,
        "num_windows": 2,
        "decoder_layers": 6,
        "num_queries": 300,
    }
    compare_res = int(cfg["resolution"])

    dataset = None
    from rfdetr_reproduction.data.dataset import SymmetricVOCDetectionDataset

    dataset = SymmetricVOCDetectionDataset(split_dir, is_train=False)
    coco = dataset.coco
    selected_ids = select_comparison_image_ids(
        coco=coco,
        num_samples=num_samples,
        selection_mode=selection_mode,
        seed=seed,
        explicit_image_ids=explicit_image_ids,
    )
    id_to_ds_idx = {img_id: idx for idx, img_id in enumerate(dataset.img_ids)}
    sample_indices = [id_to_ds_idx[img_id] for img_id in selected_ids]
    logger.info(
        "Selected %d VOC2007 %s samples (mode=%s, seed=%d): image_ids=%s",
        len(selected_ids),
        split,
        selection_mode,
        seed,
        selected_ids,
    )

    resolved_rfdetr = (
        {k: Path(v) for k, v in rfdetr_ckpts.items() if Path(v).exists()}
        if rfdetr_ckpts is not None
        else _resolve_default_rfdetr_ckpts(paths)
    )
    resolved_yolo = (
        {k: Path(v) for k, v in yolo_weights.items() if Path(v).exists()}
        if yolo_weights is not None
        else _resolve_default_yolo_weights(paths)
    )

    if not resolved_rfdetr and not resolved_yolo:
        raise FileNotFoundError(
            "No RF-DETR or YOLO checkpoints were found. Provide checkpoint paths or train models first."
        )

    # Run inference per model
    preds_by_model: dict[str, dict[int, dict[str, np.ndarray]]] = {}

    if resolved_rfdetr:
        import torch

        from rfdetr_reproduction.nas.adapter import RFDETRNASAdapter, build_official_rfdetr_supernet
        from rfdetr_reproduction.training.checkpoint import load_ema_weights
        from rfdetr_reproduction.training.train_utils import resolve_device_and_amp

        device, amp_dtype, is_cuda = resolve_device_and_amp(device_str)
        official_model, _, postprocessors, _ = build_official_rfdetr_supernet(
            dataset_root=paths.dataset_root,
            num_classes=NUM_CLASSES,
            device=device,
            paper_config=paper_config,
        )
        adapter = RFDETRNASAdapter(official_model, paper_config=paper_config).to(device).eval()

        for model_name, ckpt_path in resolved_rfdetr.items():
            logger.info("Loading %s from %s (subnet=%s)", model_name, ckpt_path, cfg)
            load_ema_weights(ckpt_path, official_model, device=device)
            preds_by_model[model_name] = predict_rfdetr_on_samples(
                adapter=adapter,
                cfg=cfg,
                dataset=dataset,
                sample_indices=sample_indices,
                postprocessors=postprocessors,
                device=device,
                amp_dtype=amp_dtype,
                conf_thresh=conf_thresh,
            )

        del adapter, official_model
        if is_cuda:
            torch.cuda.empty_cache()

    for yolo_name, w_path in resolved_yolo.items():
        logger.info("Running YOLO inference for %s from %s (imgsz=%d)", yolo_name, w_path, compare_res)
        preds_by_model[yolo_name] = predict_yolo_on_samples(
            weights_path=w_path,
            split_dir=split_dir,
            coco=coco,
            image_ids=selected_ids,
            imgsz=compare_res,
            conf_thresh=conf_thresh,
        )

    model_names = list(preds_by_model.keys())
    logger.info("Models included in qualitative comparison: %s", model_names)

    # Render individual sample panels + collect data for combined overview grid
    samples_data: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    per_sample_paths: list[Path] = []

    for img_id in selected_ids:
        info = coco.loadImgs(img_id)[0]
        file_name = info["file_name"]
        img = Image.open(split_dir / file_name).convert("RGB")

        anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id))
        gt_boxes_list = []
        gt_labels_list = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w > 1.0 and h > 1.0:
                gt_boxes_list.append([x, y, x + w, y + h])
                gt_labels_list.append(int(ann["category_id"]) - 1)
        gt_boxes = (
            np.asarray(gt_boxes_list, dtype=np.float32)
            if gt_boxes_list
            else np.zeros((0, 4), dtype=np.float32)
        )
        gt_labels = (
            np.asarray(gt_labels_list, dtype=np.int64)
            if gt_labels_list
            else np.zeros((0,), dtype=np.int64)
        )

        sample_preds = {m: preds_by_model[m][img_id] for m in model_names}
        img_stem = Path(file_name).stem
        img_label = f"ID {img_id} ({file_name})"
        sample_png = qual_dir / f"sample_{img_id}_{img_stem}.png"

        saved_path, row_stats = render_sample_comparison_figure(
            image=img,
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            model_predictions=sample_preds,
            image_label=img_label,
            out_path=sample_png,
            iou_thresh=iou_thresh,
        )
        per_sample_paths.append(saved_path)

        for st in row_stats:
            summary_rows.append(
                {
                    "image_id": img_id,
                    "file_name": file_name,
                    "resolution": compare_res,
                    "conf_thresh": conf_thresh,
                    **st,
                }
            )

        samples_data.append(
            {
                "image_id": img_id,
                "image_label": img_label,
                "image": img,
                "gt_boxes": gt_boxes,
                "gt_labels": gt_labels,
                "predictions": sample_preds,
            }
        )

    grid_path = render_multi_sample_grid(
        samples_data=samples_data,
        model_names=model_names,
        out_path=qual_dir / "qualitative_comparison_grid.png",
        iou_thresh=iou_thresh,
    )

    summary_df = pd.DataFrame(summary_rows)
    out_csv = save_dataframe(summary_df, qual_dir / "qualitative_comparison_summary.csv")
    logger.info("Saved qualitative comparison grid -> %s", grid_path)
    logger.info("Saved qualitative comparison summary -> %s", out_csv)

    if backup_manager is not None:
        backup_manager.sync_files(
            [out_csv, grid_path, *per_sample_paths],
            subdir="qualitative",
            exts=(".csv", ".png"),
        )

    return summary_df, grid_path, per_sample_paths
