"""Unit tests for qualitative side-by-side sample comparison utilities."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from rfdetr_reproduction.baselines.qualitative import (
    compute_box_iou_matrix,
    evaluate_sample_detections,
    render_multi_sample_grid,
    render_sample_comparison_figure,
    select_comparison_image_ids,
)


class _DummyCOCO:
    """Minimal duck-typed COCO interface for unit testing without pycocotools."""

    def __init__(self, images: list[dict], annotations: list[dict]) -> None:
        self._imgs = {img["id"]: img for img in images}
        self._anns = {ann["id"]: ann for ann in annotations}
        self._img_to_ann_ids: dict[int, list[int]] = {img["id"]: [] for img in images}
        for ann in annotations:
            self._img_to_ann_ids[ann["image_id"]].append(ann["id"])

    def getImgIds(self) -> list[int]:
        return list(self._imgs.keys())

    def getAnnIds(self, imgIds: int) -> list[int]:
        return list(self._img_to_ann_ids.get(imgIds, []))

    def loadAnns(self, ids: list[int]) -> list[dict]:
        return [self._anns[i] for i in ids]


def _create_dummy_coco(tmp_dir: Path) -> _DummyCOCO:
    images = []
    annotations = []
    ann_id = 1
    for img_id in range(1, 9):
        fname = f"img_{img_id:04d}.jpg"
        Image.new("RGB", (320, 240), color=(40 * img_id % 255, 100, 150)).save(tmp_dir / fname)
        images.append({"id": img_id, "file_name": fname, "width": 320, "height": 240})

        # Vary object count and sizes across images to exercise diverse/hard_small selection
        n_objs = img_id
        for j in range(n_objs):
            size = 24.0 if (img_id % 2 == 0 and j < 2) else 70.0
            x = float((j * 35) % 240)
            y = float((j * 25) % 160)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": (j % 3) + 1,
                    "bbox": [x, y, size, size],
                    "area": size * size,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    return _DummyCOCO(images=images, annotations=annotations)


class TestQualitativeComparison(unittest.TestCase):
    def test_iou_matrix_and_tp_fp_fn_matching(self) -> None:
        gt_boxes = np.array([[10, 10, 50, 50], [100, 100, 160, 160]], dtype=np.float32)
        gt_labels = np.array([0, 1], dtype=np.int64)

        pred_boxes = np.array(
            [
                [12, 12, 50, 50],      # TP for gt[0]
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

    def test_sample_selection_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coco = _create_dummy_coco(Path(td))

            explicit = select_comparison_image_ids(coco, explicit_image_ids=[2, 5])
            self.assertEqual(explicit, [2, 5])

            diverse_a = select_comparison_image_ids(coco, num_samples=4, selection_mode="diverse", seed=42)
            diverse_b = select_comparison_image_ids(coco, num_samples=4, selection_mode="diverse", seed=42)
            self.assertEqual(diverse_a, diverse_b)
            self.assertEqual(len(set(diverse_a)), 4)

            hard_small = select_comparison_image_ids(coco, num_samples=3, selection_mode="hard_small", seed=42)
            self.assertEqual(len(set(hard_small)), 3)

            rand_ids = select_comparison_image_ids(coco, num_samples=3, selection_mode="random", seed=7)
            self.assertEqual(len(set(rand_ids)), 3)

            with self.assertRaises(ValueError):
                select_comparison_image_ids(coco, num_samples=3, selection_mode="invalid_mode")

    def test_render_sample_and_grid_headless(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            img = Image.new("RGB", (200, 150), color=(120, 140, 160))
            gt_boxes = np.array([[20, 20, 90, 90]], dtype=np.float32)
            gt_labels = np.array([14], dtype=np.int64)
            preds = {
                "RF-DETR Uniform": {
                    "boxes": np.array([[22, 22, 88, 88]], dtype=np.float32),
                    "labels": np.array([14], dtype=np.int64),
                    "scores": np.array([0.82], dtype=np.float32),
                },
                "RF-DETR Sandwich NAS": {
                    "boxes": np.array([[20, 20, 90, 90]], dtype=np.float32),
                    "labels": np.array([14], dtype=np.int64),
                    "scores": np.array([0.94], dtype=np.float32),
                },
            }

            sample_png = out_dir / "sample_1.png"
            saved, stats = render_sample_comparison_figure(
                image=img,
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                model_predictions=preds,
                image_label="ID 1 (test.jpg)",
                out_path=sample_png,
            )
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 0)
            self.assertEqual(len(stats), 2)
            self.assertEqual(stats[1]["tp"], 1)

            grid_png = out_dir / "grid.png"
            saved_grid = render_multi_sample_grid(
                samples_data=[
                    {
                        "image_id": 1,
                        "image_label": "ID 1 (test.jpg)",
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
