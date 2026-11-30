"""Qualitative side-by-side sample comparison using 3-step Performance-Gap Ranking.

Workflow:
  1. Pool Evaluation: run inference on a large test subset (e.g., 300-500 images or full test set)
     for all available models and compute per-image metrics at both IoU=0.50 and IoU=0.75.
  2. Advantage Score Ranking: score each image by PAB-NAS advantage over baselines:
         Advantage_Score(i) = (F1_PAB(i) - max(F1_Uniform(i), F1_Sandwich(i)))
                              + 0.1 * (FP_Uniform(i) - FP_PAB(i))
     with secondary filters (gt_count >= 3, F1_PAB >= 0.85).
  3. Technical Story Grouping: automatically select non-overlapping showcase samples into:
     - Group 1 (Low False Positives): Uniform FP >= 3 while PAB-NAS FP == 0 & Precision == 1.0
     - Group 2 (High Recall / AP_M, AP_L): Uniform/Sandwich FN >= 2 while PAB-NAS Recall == 1.0
     - Group 3 (Localization @ IoU=0.75): PAB-NAS F1@0.75 == 1.0 while baselines drop at IoU=0.75
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **_kwargs):
        return iterable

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

MODEL_UNIFORM = "RF-DETR Uniform"
MODEL_PAB = "RF-DETR PAB-NAS"
MODEL_SANDWICH = "RF-DETR Sandwich NAS"

STORY_GROUPS = {
    "group1_low_fp": {
        "title": "Group 1 — Low False Positives (Chống dự đoán dư thừa)",
        "short": "G1: Low FP",
        "eval_iou": 0.50,
    },
    "group2_high_recall": {
        "title": "Group 2 — High Recall (Bắt trọn vật thể che khuất / trung–lớn)",
        "short": "G2: High Recall",
        "eval_iou": 0.50,
    },
    "group3_localization_iou75": {
        "title": "Group 3 — Localization Accuracy @ IoU=0.75 (Khung bao ôm sát)",
        "short": "G3: Loc @0.75",
        "eval_iou": 0.75,
    },
}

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


def select_pool_image_ids(
    coco: COCO,
    pool_size: int = 500,
    seed: int = 42,
    explicit_image_ids: list[int] | None = None,
) -> list[int]:
    """Select the evaluation pool of image IDs (pool_size <= 0 selects the entire split)."""
    all_ids = sorted(coco.getImgIds())
    if explicit_image_ids:
        valid_set = set(all_ids)
        selected = [int(i) for i in explicit_image_ids if int(i) in valid_set]
        if not selected:
            raise ValueError(f"None of the requested image_ids exist in dataset: {explicit_image_ids}")
        return selected

    if pool_size <= 0 or pool_size >= len(all_ids):
        return all_ids

    rng = random.Random(seed)
    sampled = list(all_ids)
    rng.shuffle(sampled)
    return sorted(sampled[:pool_size])


def compute_pab_advantage_table(
    per_image_df: pd.DataFrame,
    pab_model: str = MODEL_PAB,
    uniform_model: str = MODEL_UNIFORM,
    sandwich_model: str = MODEL_SANDWICH,
) -> pd.DataFrame:
    """Pivot per-image metrics and compute PAB-NAS Advantage Score (Step 2).

    Formula:
        Advantage_Score(i) = (F1_PAB(i) - max(F1_Uniform(i), F1_Sandwich(i)))
                             + 0.1 * (FP_Uniform(i) - FP_PAB(i))
    """
    if per_image_df.empty:
        return pd.DataFrame()

    models_present = set(per_image_df["model"].unique())
    if pab_model not in models_present:
        raise ValueError(
            f"Target model {pab_model!r} not found in per_image_df models: {sorted(models_present)}"
        )

    base_meta = (
        per_image_df[["image_id", "file_name", "gt_count"]]
        .drop_duplicates(subset=["image_id"])
        .set_index("image_id")
    )

    metric_cols = [
        "pred_count",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "tp_75",
        "fp_75",
        "fn_75",
        "precision_75",
        "recall_75",
        "f1_75",
    ]
    available_metrics = [c for c in metric_cols if c in per_image_df.columns]

    alias_map = {
        pab_model: "pab",
        uniform_model: "uniform",
        sandwich_model: "sandwich",
    }

    wide = base_meta.copy()
    for m_name, alias in alias_map.items():
        if m_name not in models_present:
            continue
        sub = per_image_df[per_image_df["model"] == m_name].set_index("image_id")[available_metrics]
        sub.columns = [f"{alias}_{c}" for c in sub.columns]
        wide = wide.join(sub, how="inner")

    wide = wide.reset_index()

    has_uniform = "uniform_f1" in wide.columns
    has_sandwich = "sandwich_f1" in wide.columns

    if has_uniform and has_sandwich:
        wide["max_baseline_f1"] = np.maximum(wide["uniform_f1"], wide["sandwich_f1"])
        wide["max_baseline_fn"] = np.maximum(wide["uniform_fn"], wide["sandwich_fn"])
        if "uniform_f1_75" in wide.columns and "sandwich_f1_75" in wide.columns:
            wide["max_baseline_f1_75"] = np.maximum(wide["uniform_f1_75"], wide["sandwich_f1_75"])
    elif has_uniform:
        wide["max_baseline_f1"] = wide["uniform_f1"]
        wide["max_baseline_fn"] = wide["uniform_fn"]
        if "uniform_f1_75" in wide.columns:
            wide["max_baseline_f1_75"] = wide["uniform_f1_75"]
    elif has_sandwich:
        wide["max_baseline_f1"] = wide["sandwich_f1"]
        wide["max_baseline_fn"] = wide["sandwich_fn"]
        if "sandwich_f1_75" in wide.columns:
            wide["max_baseline_f1_75"] = wide["sandwich_f1_75"]
    else:
        wide["max_baseline_f1"] = 0.0
        wide["max_baseline_fn"] = 0
        wide["max_baseline_f1_75"] = 0.0

    fp_ref = wide["uniform_fp"] if has_uniform else (wide["sandwich_fp"] if has_sandwich else wide["pab_fp"])
    wide["fp_reduction_vs_uniform"] = fp_ref - wide["pab_fp"]
    wide["f1_gap"] = wide["pab_f1"] - wide["max_baseline_f1"]
    wide["advantage_score"] = (wide["f1_gap"] + 0.1 * wide["fp_reduction_vs_uniform"]).round(4)

    if "pab_f1_75" in wide.columns and "max_baseline_f1_75" in wide.columns:
        wide["f1_75_gap"] = (wide["pab_f1_75"] - wide["max_baseline_f1_75"]).round(4)
    else:
        wide["f1_75_gap"] = 0.0

    return wide.sort_values(
        by=["advantage_score", "f1_gap", "fp_reduction_vs_uniform"],
        ascending=False,
    ).reset_index(drop=True)


def _pick_from_tiers(
    df: pd.DataFrame,
    tiers: list[tuple[str, pd.Series, list[str]]],
    count: int,
    used_ids: set[int],
    group_key: str,
) -> list[dict[str, Any]]:
    """Select up to `count` unique image rows by trying strict-to-relaxed filter tiers in order."""
    picked: list[dict[str, Any]] = []
    if count <= 0 or df.empty:
        return picked

    for tier_name, mask, sort_cols in tiers:
        if len(picked) >= count:
            break
        cand = df[mask & (~df["image_id"].isin(used_ids))].copy()
        if cand.empty:
            continue
        valid_sort = [c for c in sort_cols if c in cand.columns]
        if valid_sort:
            cand = cand.sort_values(by=valid_sort, ascending=False)
        for _, row in cand.iterrows():
            if len(picked) >= count:
                break
            img_id = int(row["image_id"])
            used_ids.add(img_id)
            rec = row.to_dict()
            rec["story_group"] = group_key
            rec["story_title"] = STORY_GROUPS[group_key]["title"]
            rec["match_tier"] = tier_name
            picked.append(rec)
    return picked


def select_story_group_samples(
    ranking_df: pd.DataFrame,
    n_group1: int = 2,
    n_group2: int = 2,
    n_group3: int = 2,
    min_gt_count: int = 3,
    min_pab_f1: float = 0.85,
) -> pd.DataFrame:
    """Step 3: Select non-overlapping showcase samples grouped by technical story.

    Groups:
      - Group 1 (Low FP): Uniform fp >= 3, PAB-NAS fp == 0 & precision == 1.0
      - Group 2 (High Recall): Uniform or Sandwich fn >= 2, PAB-NAS recall == 1.0
      - Group 3 (Localization @ IoU=0.75): PAB-NAS f1_75 == 1.0 while baselines drop (< 1.0)
    """
    if ranking_df.empty:
        return pd.DataFrame()

    df = ranking_df.copy()
    used_ids: set[int] = set()

    has_uniform = "uniform_fp" in df.columns
    uniform_fp = df["uniform_fp"] if has_uniform else df["pab_fp"]
    base_gt_ok = df["gt_count"] >= min_gt_count
    base_pab_ok = df["pab_f1"] >= min_pab_f1

    # --- Group 1: Low False Positives ---
    g1_tiers = [
        (
            "strict",
            base_gt_ok & base_pab_ok & (uniform_fp >= 3) & (df["pab_fp"] == 0) & (df["pab_precision"] >= 0.9999),
            ["advantage_score", "fp_reduction_vs_uniform", "gt_count"],
        ),
        (
            "relaxed_fp2",
            base_gt_ok & base_pab_ok & (uniform_fp >= 2) & (df["pab_fp"] == 0),
            ["advantage_score", "fp_reduction_vs_uniform", "gt_count"],
        ),
        (
            "relaxed_positive_fp_gap",
            base_gt_ok & (df["fp_reduction_vs_uniform"] >= 1) & (df["pab_f1"] >= 0.75),
            ["fp_reduction_vs_uniform", "advantage_score", "gt_count"],
        ),
        (
            "fallback",
            pd.Series(True, index=df.index),
            ["fp_reduction_vs_uniform", "advantage_score"],
        ),
    ]
    g1_rows = _pick_from_tiers(df, g1_tiers, n_group1, used_ids, "group1_low_fp")

    # --- Group 2: High Recall ---
    g2_tiers = [
        (
            "strict",
            base_gt_ok & base_pab_ok & (df["max_baseline_fn"] >= 2) & (df["pab_recall"] >= 0.9999),
            ["advantage_score", "max_baseline_fn", "gt_count"],
        ),
        (
            "relaxed_fn1",
            base_gt_ok & base_pab_ok & (df["max_baseline_fn"] >= 1) & (df["pab_recall"] >= 0.95),
            ["advantage_score", "max_baseline_fn", "gt_count"],
        ),
        (
            "relaxed_recall_gap",
            base_gt_ok & (df["pab_fn"] < df["max_baseline_fn"]) & (df["pab_f1"] >= 0.75),
            ["max_baseline_fn", "advantage_score", "gt_count"],
        ),
        (
            "fallback",
            pd.Series(True, index=df.index),
            ["max_baseline_fn", "advantage_score"],
        ),
    ]
    g2_rows = _pick_from_tiers(df, g2_tiers, n_group2, used_ids, "group2_high_recall")

    # --- Group 3: Localization Accuracy @ IoU=0.75 ---
    g3_tiers = [
        (
            "strict_iou75",
            base_gt_ok & (df["pab_f1_75"] >= 0.9999) & (df["max_baseline_f1_75"] < 0.9999),
            ["f1_75_gap", "advantage_score", "gt_count"],
        ),
        (
            "relaxed_iou75_high",
            base_gt_ok & (df["pab_f1_75"] >= min_pab_f1) & (df["f1_75_gap"] > 0.05),
            ["f1_75_gap", "pab_f1_75", "advantage_score"],
        ),
        (
            "relaxed_iou75_any_gt",
            (df["pab_f1_75"] >= 0.85) & (df["f1_75_gap"] > 0.0),
            ["f1_75_gap", "pab_f1_75", "advantage_score"],
        ),
        (
            "fallback",
            pd.Series(True, index=df.index),
            ["f1_75_gap", "advantage_score"],
        ),
    ]
    g3_rows = _pick_from_tiers(df, g3_tiers, n_group3, used_ids, "group3_localization_iou75")

    return pd.DataFrame(g1_rows + g2_rows + g3_rows)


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
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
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
    story_header: str = "",
) -> tuple[Path, list[dict[str, Any]]]:
    """Render a single-row side-by-side comparison figure for one image and return per-model stats."""
    model_names = list(model_predictions.keys())
    n_cols = 1 + len(model_names)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.6 * n_cols, 4.5))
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

    iou_tag = f"@{int(round(iou_thresh * 100))}"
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
            f"TP:{stats['tp']} FP:{stats['fp']} FN:{stats['fn']} | F1{iou_tag}:{stats['f1']:.2f}"
        )
        draw_detections_on_axis(
            axes[col_idx],
            image=image,
            boxes=p_boxes,
            labels=p_labels,
            scores=p_scores,
            title=panel_title,
        )

    suptitle = f"{story_header} — {image_label}" if story_header else f"Qualitative Comparison — {image_label}"
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=1.02)
    saved = save_figure(fig, out_path, dpi=200)
    return saved, stats_rows


def render_multi_sample_grid(
    samples_data: list[dict[str, Any]],
    model_names: list[str],
    out_path: Path,
    default_iou_thresh: float = 0.5,
    suptitle: str = "Qualitative Detection Comparison: PAB-NAS vs Baselines (VOC2007 Test)",
) -> Path:
    """Render a multi-row grid where each row is one sample and each column is GT or a model."""
    n_rows = len(samples_data)
    n_cols = 1 + len(model_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.3 * n_cols, 3.9 * n_rows), squeeze=False)

    for r_idx, sample in enumerate(samples_data):
        image = sample["image"]
        gt_boxes = sample["gt_boxes"]
        gt_labels = sample["gt_labels"]
        preds = sample["predictions"]
        img_tag = sample["image_label"]
        story_short = sample.get("story_short", "")
        row_iou = float(sample.get("eval_iou", default_iou_thresh))
        iou_tag = f"@{int(round(row_iou * 100))}"

        gt_prefix = f"[{story_short}] " if story_short else ""
        draw_detections_on_axis(
            axes[r_idx, 0],
            image=image,
            boxes=gt_boxes,
            labels=gt_labels,
            scores=None,
            title=f"{gt_prefix}{img_tag}\nGT ({len(gt_boxes)} objs)",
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
                iou_thresh=row_iou,
            )
            header = f"{model_name}\n" if r_idx == 0 else ""
            panel_title = f"{header}TP:{stats['tp']} FP:{stats['fp']} FN:{stats['fn']} | F1{iou_tag}:{stats['f1']:.2f}"
            draw_detections_on_axis(
                axes[r_idx, c_idx],
                image=image,
                boxes=p_boxes,
                labels=p_labels,
                scores=p_scores,
                title=panel_title,
            )

    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=1.005)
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
    desc: str = "RF-DETR",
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
        for idx in tqdm(sample_indices, desc=desc, leave=False):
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
    desc: str = "YOLO",
) -> dict[int, dict[str, np.ndarray]]:
    """Run Ultralytics YOLO inference on selected VOC2007 images and return xyxy predictions."""
    from ultralytics import YOLO

    yolo_model = YOLO(str(weights_path))
    results: dict[int, dict[str, np.ndarray]] = {}
    for img_id in tqdm(image_ids, desc=desc, leave=False):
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
    """Discover available RF-DETR checkpoints (Uniform, Sandwich NAS, PAB-NAS)."""
    candidates: list[tuple[str, list[Path]]] = [
        (
            MODEL_UNIFORM,
            [
                paths.nas_ema_ckpt,
                paths.nas_latest_ckpt,
            ],
        ),
        (
            MODEL_SANDWICH,
            [
                paths.nas_ckpt_dir / "nas_supernet_sandwich_nas_ema_only.pth",
                paths.nas_ckpt_dir / "nas_supernet_sandwich_nas_latest.pth",
            ],
        ),
        (
            MODEL_PAB,
            [
                paths.nas_ckpt_dir / "nas_supernet_pab_nas_ema_only.pth",
                paths.nas_ckpt_dir / "nas_supernet_pab_nas_latest.pth",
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


def _extract_gt_for_image(coco: COCO, img_id: int) -> tuple[np.ndarray, np.ndarray]:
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
    return gt_boxes, gt_labels


def run_qualitative_sample_comparison(
    paths: ProjectPaths,
    paper_config: dict[str, Any] = PAPER,
    split: str = "test",
    pool_size: int = 500,
    seed: int = 42,
    explicit_image_ids: list[int] | None = None,
    n_group1: int = 2,
    n_group2: int = 2,
    n_group3: int = 2,
    min_gt_count: int = 3,
    min_pab_f1: float = 0.85,
    subnet_cfg: dict[str, int] | None = None,
    conf_thresh: float = 0.35,
    rfdetr_ckpts: dict[str, Path] | None = None,
    yolo_weights: dict[str, Path] | None = None,
    device_str: str | None = None,
    backup_manager: BackupManager | None = None,
) -> dict[str, Any]:
    """Run 3-step Pool Evaluation -> PAB-NAS Advantage Ranking -> Story-Grouped Visualization.

    Returns a dictionary with DataFrames and output artifact paths.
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

    from rfdetr_reproduction.data.dataset import SymmetricVOCDetectionDataset

    dataset = SymmetricVOCDetectionDataset(split_dir, is_train=False)
    coco = dataset.coco
    pool_ids = select_pool_image_ids(
        coco=coco,
        pool_size=pool_size,
        seed=seed,
        explicit_image_ids=explicit_image_ids,
    )
    id_to_ds_idx = {img_id: idx for idx, img_id in enumerate(dataset.img_ids)}
    pool_indices = [id_to_ds_idx[img_id] for img_id in pool_ids]
    logger.info(
        "[Step 1: Pool Evaluation] Running on %d VOC2007 %s images (seed=%d, res=%d, conf=%.2f)",
        len(pool_ids),
        split,
        seed,
        compare_res,
        conf_thresh,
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

    # --- Step 1: Run inference over the entire evaluation pool ---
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
            logger.info("Evaluating %s from %s on %d images...", model_name, ckpt_path, len(pool_indices))
            load_ema_weights(ckpt_path, official_model, device=device)
            preds_by_model[model_name] = predict_rfdetr_on_samples(
                adapter=adapter,
                cfg=cfg,
                dataset=dataset,
                sample_indices=pool_indices,
                postprocessors=postprocessors,
                device=device,
                amp_dtype=amp_dtype,
                conf_thresh=conf_thresh,
                desc=model_name,
            )

        del adapter, official_model
        if is_cuda:
            torch.cuda.empty_cache()

    for yolo_name, w_path in resolved_yolo.items():
        logger.info("Evaluating %s from %s on %d images...", yolo_name, w_path, len(pool_ids))
        preds_by_model[yolo_name] = predict_yolo_on_samples(
            weights_path=w_path,
            split_dir=split_dir,
            coco=coco,
            image_ids=pool_ids,
            imgsz=compare_res,
            conf_thresh=conf_thresh,
            desc=yolo_name,
        )

    model_names = list(preds_by_model.keys())
    logger.info("Models evaluated: %s", model_names)

    # Pre-extract GT and compute per-image metrics at BOTH IoU=0.50 and IoU=0.75
    gt_cache: dict[int, tuple[np.ndarray, np.ndarray, str]] = {}
    per_image_rows: list[dict[str, Any]] = []

    for img_id in pool_ids:
        info = coco.loadImgs(img_id)[0]
        file_name = info["file_name"]
        gt_boxes, gt_labels = _extract_gt_for_image(coco, img_id)
        gt_cache[img_id] = (gt_boxes, gt_labels, file_name)

        for model_name in model_names:
            pred = preds_by_model[model_name][img_id]
            st50 = evaluate_sample_detections(
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                pred_boxes=pred["boxes"],
                pred_labels=pred["labels"],
                pred_scores=pred["scores"],
                iou_thresh=0.50,
            )
            st75 = evaluate_sample_detections(
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                pred_boxes=pred["boxes"],
                pred_labels=pred["labels"],
                pred_scores=pred["scores"],
                iou_thresh=0.75,
            )
            per_image_rows.append(
                {
                    "image_id": img_id,
                    "file_name": file_name,
                    "resolution": compare_res,
                    "conf_thresh": conf_thresh,
                    "model": model_name,
                    "gt_count": st50["gt_count"],
                    "pred_count": st50["pred_count"],
                    "tp": st50["tp"],
                    "fp": st50["fp"],
                    "fn": st50["fn"],
                    "precision": st50["precision"],
                    "recall": st50["recall"],
                    "f1": st50["f1"],
                    "tp_75": st75["tp"],
                    "fp_75": st75["fp"],
                    "fn_75": st75["fn"],
                    "precision_75": st75["precision"],
                    "recall_75": st75["recall"],
                    "f1_75": st75["f1"],
                }
            )

    per_image_df = pd.DataFrame(per_image_rows)
    per_image_csv = save_dataframe(per_image_df, qual_dir / "per_image_metrics.csv")

    pool_summary_df = (
        per_image_df.groupby("model", as_index=False)[
            ["tp", "fp", "fn", "precision", "recall", "f1", "precision_75", "recall_75", "f1_75"]
        ]
        .mean()
        .round(4)
    )
    pool_summary_csv = save_dataframe(pool_summary_df, qual_dir / "pool_summary_by_model.csv")
    logger.info("Pool mean metrics (%d images):\n%s", len(pool_ids), pool_summary_df.to_string(index=False))

    # --- Step 2 & Step 3: Advantage Score Ranking & Technical Story Grouping ---
    ranking_df = pd.DataFrame()
    selected_df = pd.DataFrame()
    ranking_csv: Path | None = None
    selected_csv: Path | None = None

    if explicit_image_ids:
        # Explicit IDs bypass automatic story grouping
        selected_records = [
            {
                "image_id": img_id,
                "file_name": gt_cache[img_id][2],
                "gt_count": len(gt_cache[img_id][0]),
                "story_group": "explicit",
                "story_title": "Selected Sample",
                "match_tier": "explicit",
            }
            for img_id in pool_ids
        ]
        selected_df = pd.DataFrame(selected_records)
    elif MODEL_PAB in preds_by_model:
        ranking_df = compute_pab_advantage_table(per_image_df)
        ranking_csv = save_dataframe(ranking_df, qual_dir / "pab_advantage_ranking.csv")
        selected_df = select_story_group_samples(
            ranking_df=ranking_df,
            n_group1=n_group1,
            n_group2=n_group2,
            n_group3=n_group3,
            min_gt_count=min_gt_count,
            min_pab_f1=min_pab_f1,
        )
        selected_csv = save_dataframe(selected_df, qual_dir / "selected_story_samples.csv")
        logger.info(
            "[Step 2 & 3] Selected %d story samples across 3 technical groups:\n%s",
            len(selected_df),
            selected_df[
                [c for c in ["story_group", "match_tier", "image_id", "gt_count", "advantage_score", "f1_75_gap"] if c in selected_df.columns]
            ].to_string(index=False),
        )
    else:
        logger.warning(
            "%s checkpoint not found; falling back to first %d pool images.",
            MODEL_PAB,
            n_group1 + n_group2 + n_group3,
        )
        fallback_ids = pool_ids[: (n_group1 + n_group2 + n_group3)]
        selected_df = pd.DataFrame(
            [
                {
                    "image_id": img_id,
                    "file_name": gt_cache[img_id][2],
                    "gt_count": len(gt_cache[img_id][0]),
                    "story_group": "fallback",
                    "story_title": "Sample Comparison",
                    "match_tier": "fallback",
                }
                for img_id in fallback_ids
            ]
        )

    # --- Render individual sample panels + per-group grids + master combined grid ---
    per_sample_paths: list[Path] = []
    group_grid_paths: dict[str, Path] = {}
    all_samples_data: list[dict[str, Any]] = []
    by_group_samples: dict[str, list[dict[str, Any]]] = {}

    for _, row in selected_df.iterrows():
        img_id = int(row["image_id"])
        gt_boxes, gt_labels, file_name = gt_cache[img_id]
        img = Image.open(split_dir / file_name).convert("RGB")

        group_key = str(row["story_group"])
        group_meta = STORY_GROUPS.get(group_key, {"title": "Qualitative Sample", "short": "Sample", "eval_iou": 0.50})
        eval_iou = float(group_meta["eval_iou"])

        sample_preds = {m: preds_by_model[m][img_id] for m in model_names}
        img_stem = Path(file_name).stem
        img_label = f"ID {img_id} ({file_name})"
        sample_png = qual_dir / f"sample_{group_key}_{img_id}_{img_stem}.png"

        saved_path, _ = render_sample_comparison_figure(
            image=img,
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            model_predictions=sample_preds,
            image_label=img_label,
            out_path=sample_png,
            iou_thresh=eval_iou,
            story_header=group_meta["title"],
        )
        per_sample_paths.append(saved_path)

        sample_entry = {
            "image_id": img_id,
            "image_label": img_label,
            "story_group": group_key,
            "story_short": group_meta["short"],
            "eval_iou": eval_iou,
            "image": img,
            "gt_boxes": gt_boxes,
            "gt_labels": gt_labels,
            "predictions": sample_preds,
        }
        all_samples_data.append(sample_entry)
        by_group_samples.setdefault(group_key, []).append(sample_entry)

    # Per-group grids
    for group_key, g_samples in by_group_samples.items():
        if group_key not in STORY_GROUPS or not g_samples:
            continue
        g_meta = STORY_GROUPS[group_key]
        g_path = render_multi_sample_grid(
            samples_data=g_samples,
            model_names=model_names,
            out_path=qual_dir / f"{group_key}_grid.png",
            default_iou_thresh=float(g_meta["eval_iou"]),
            suptitle=g_meta["title"],
        )
        group_grid_paths[group_key] = g_path

    # Master combined grid across all selected story samples
    master_grid_path = render_multi_sample_grid(
        samples_data=all_samples_data,
        model_names=model_names,
        out_path=qual_dir / "qualitative_comparison_grid.png",
        default_iou_thresh=0.50,
        suptitle="Qualitative Detection Comparison: PAB-NAS vs Baselines (Performance-Gap Ranked)",
    )

    sync_list: list[Path] = [per_image_csv, pool_summary_csv, master_grid_path, *per_sample_paths, *group_grid_paths.values()]
    if ranking_csv is not None:
        sync_list.append(ranking_csv)
    if selected_csv is not None:
        sync_list.append(selected_csv)

    if backup_manager is not None:
        backup_manager.sync_files(sync_list, subdir="qualitative", exts=(".csv", ".png"))

    return {
        "per_image_df": per_image_df,
        "pool_summary_df": pool_summary_df,
        "ranking_df": ranking_df,
        "selected_df": selected_df,
        "master_grid_path": master_grid_path,
        "group_grid_paths": group_grid_paths,
        "per_sample_paths": per_sample_paths,
    }
