"""Unit tests for 3-step Pool Evaluation & Performance-Gap Ranked qualitative comparison."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from rfdetr_reproduction.baselines.qualitative import (
    MODEL_PAB,
    MODEL_SANDWICH,
    MODEL_UNIFORM,
    compute_box_iou_matrix,
    compute_pab_advantage_table,
    evaluate_sample_detections,
    render_multi_sample_grid,
    render_sample_comparison_figure,
    select_pool_image_ids,
    select_story_group_samples,
)


class _DummyCOCO:
    """Minimal duck-typed COCO interface for unit testing without pycocotools."""

    def __init__(self, image_ids: list[int]) -> None:
        self._ids = list(image_ids)

    def getImgIds(self) -> list[int]:
        return list(self._ids)


def _make_per_image_df() -> pd.DataFrame:
    """Synthetic per-image metrics covering all 3 technical story groups."""
    rows = []

    def add_img(
        img_id: int,
        gt: int,
        u: tuple[int, int, int, float, float, float, float],
        s: tuple[int, int, int, float, float, float, float],
        p: tuple[int, int, int, float, float, float, float],
    ) -> None:
        # tuple = (tp, fp, fn, prec, rec, f1, f1_75)
        for model, vals in [(MODEL_UNIFORM, u), (MODEL_SANDWICH, s), (MODEL_PAB, p)]:
            tp, fp, fn, prec, rec, f1, f1_75 = vals
            rows.append(
                {
                    "image_id": img_id,
                    "file_name": f"img_{img_id:04d}.jpg",
                    "gt_count": gt,
                    "model": model,
                    "pred_count": tp + fp,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                    "tp_75": tp,
                    "fp_75": fp,
                    "fn_75": fn,
                    "precision_75": prec,
                    "recall_75": rec,
                    "f1_75": f1_75,
                }
            )

    # Group 1 candidates (Low FP): Uniform fp >= 3, PAB fp == 0 & precision == 1.0
    add_img(101, 4, (3, 4, 1, 0.4286, 0.75, 0.5455, 0.40), (3, 2, 1, 0.60, 0.75, 0.6667, 0.50), (4, 0, 0, 1.0, 1.0, 1.0, 0.80))
    add_img(102, 3, (3, 3, 0, 0.50, 1.0, 0.6667, 0.50), (3, 1, 0, 0.75, 1.0, 0.8571, 0.60), (3, 0, 0, 1.0, 1.0, 1.0, 0.75))

    # Group 2 candidates (High Recall): Uniform/Sandwich fn >= 2, PAB recall == 1.0
    add_img(201, 5, (3, 0, 2, 1.0, 0.60, 0.75, 0.60), (2, 1, 3, 0.6667, 0.40, 0.50, 0.40), (5, 0, 0, 1.0, 1.0, 1.0, 0.80))
    add_img(202, 4, (4, 1, 0, 0.80, 1.0, 0.8889, 0.70), (2, 0, 2, 1.0, 0.50, 0.6667, 0.50), (4, 0, 0, 1.0, 1.0, 1.0, 0.85))

    # Group 3 candidates (Localization @ IoU=0.75): PAB f1_75 == 1.0, baselines drop at 0.75
    add_img(301, 3, (3, 0, 0, 1.0, 1.0, 1.0, 0.6667), (3, 0, 0, 1.0, 1.0, 1.0, 0.6667), (3, 0, 0, 1.0, 1.0, 1.0, 1.0))
    add_img(302, 4, (4, 0, 0, 1.0, 1.0, 1.0, 0.50), (4, 0, 0, 1.0, 1.0, 1.0, 0.75), (4, 0, 0, 1.0, 1.0, 1.0, 1.0))

    # Noise / low-GT image (should not beat strict candidates)
    add_img(401, 1, (1, 0, 0, 1.0, 1.0, 1.0, 1.0), (1, 0, 0, 1.0, 1.0, 1.0, 1.0), (1, 0, 0, 1.0, 1.0, 1.0, 1.0))

    return pd.DataFrame(rows)


class TestQualitativeComparison(unittest.TestCase):
    def test_iou_matrix_and_tp_fp_fn_matching(self) -> None:
        gt_boxes = np.array([[10, 10, 50, 50], [100, 100, 160, 160]], dtype=np.float32)
        gt_labels = np.array([0, 1], dtype=np.int64)

        pred_boxes = np.array(
            [
                [12, 12, 50, 50],      # TP for gt[0] at IoU=0.5
                [10, 10, 50, 50],      # Duplicate on gt[0] -> FP
                [100, 100, 160, 160],  # Wrong class for gt[1] -> FP
            ],
            dtype=np.float32,
        )
        pred_labels = np.array([0, 0, 2], dtype=np.int64)
        pred_scores = np.array([0.95, 0.70, 0.85], dtype=np.float32)

        iou = compute_box_iou_matrix(pred_boxes, gt_boxes)
        self.assertEqual(iou.shape, (3, 2))
        self.assertAlmostEqual(float(iou[1, 0]), 1.0, places=5)

        stats = evaluate_sample_detections(
            gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, iou_thresh=0.5
        )
        self.assertEqual(stats["tp"], 1)
        self.assertEqual(stats["fp"], 2)
        self.assertEqual(stats["fn"], 1)
        self.assertAlmostEqual(stats["precision"], 1 / 3, places=3)
        self.assertAlmostEqual(stats["recall"], 0.5, places=3)

    def test_pool_selection(self) -> None:
        coco = _DummyCOCO(list(range(1, 51)))
        self.assertEqual(select_pool_image_ids(coco, explicit_image_ids=[5, 12]), [5, 12])
        self.assertEqual(len(select_pool_image_ids(coco, pool_size=0)), 50)
        pool_a = select_pool_image_ids(coco, pool_size=15, seed=42)
        pool_b = select_pool_image_ids(coco, pool_size=15, seed=42)
        self.assertEqual(pool_a, pool_b)
        self.assertEqual(len(pool_a), 15)

    def test_advantage_score_and_story_grouping(self) -> None:
        per_img = _make_per_image_df()
        ranking = compute_pab_advantage_table(per_img)

        # Verify exact Advantage_Score formula on image 101:
        # F1_PAB=1.0, max(F1_Uniform=0.5455, F1_Sandwich=0.6667)=0.6667, FP_Uniform=4, FP_PAB=0
        # => (1.0 - 0.6667) + 0.1 * (4 - 0) = 0.3333 + 0.4 = 0.7333
        row_101 = ranking[ranking["image_id"] == 101].iloc[0]
        self.assertAlmostEqual(float(row_101["advantage_score"]), 0.7333, places=4)

        selected = select_story_group_samples(
            ranking_df=ranking,
            n_group1=2,
            n_group2=2,
            n_group3=2,
            min_gt_count=3,
            min_pab_f1=0.85,
        )
        self.assertEqual(len(selected), 6)
        # All selected image IDs across the 3 groups must be unique
        self.assertEqual(selected["image_id"].nunique(), 6)

        g1_ids = set(selected[selected["story_group"] == "group1_low_fp"]["image_id"])
        g2_ids = set(selected[selected["story_group"] == "group2_high_recall"]["image_id"])
        g3_ids = set(selected[selected["story_group"] == "group3_localization_iou75"]["image_id"])

        self.assertEqual(g1_ids, {101, 102})
        self.assertEqual(g2_ids, {201, 202})
        self.assertEqual(g3_ids, {301, 302})
        self.assertTrue((selected["match_tier"].str.startswith("strict")).all())

    def test_render_sample_and_grid_headless(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            img = Image.new("RGB", (200, 150), color=(120, 140, 160))
            gt_boxes = np.array([[20, 20, 90, 90]], dtype=np.float32)
            gt_labels = np.array([14], dtype=np.int64)
            preds = {
                MODEL_UNIFORM: {
                    "boxes": np.array([[26, 26, 86, 86]], dtype=np.float32),
                    "labels": np.array([14], dtype=np.int64),
                    "scores": np.array([0.82], dtype=np.float32),
                },
                MODEL_PAB: {
                    "boxes": np.array([[20, 20, 90, 90]], dtype=np.float32),
                    "labels": np.array([14], dtype=np.int64),
                    "scores": np.array([0.94], dtype=np.float32),
                },
            }

            sample_png = out_dir / "sample_g3.png"
            saved, stats = render_sample_comparison_figure(
                image=img,
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                model_predictions=preds,
                image_label="ID 301 (test.jpg)",
                out_path=sample_png,
                iou_thresh=0.75,
                story_header="Group 3 — Localization @ IoU=0.75",
            )
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 0)
            self.assertEqual(stats[1]["tp"], 1)

            grid_png = out_dir / "grid.png"
            saved_grid = render_multi_sample_grid(
                samples_data=[
                    {
                        "image_id": 301,
                        "image_label": "ID 301 (test.jpg)",
                        "story_short": "G3: Loc @0.75",
                        "eval_iou": 0.75,
                        "image": img,
                        "gt_boxes": gt_boxes,
                        "gt_labels": gt_labels,
                        "predictions": preds,
                    }
                ],
                model_names=list(preds.keys()),
                out_path=grid_png,
            )
            self.assertTrue(saved_grid.exists())
            self.assertGreater(saved_grid.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
