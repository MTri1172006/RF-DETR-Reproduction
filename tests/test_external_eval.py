"""Unit tests for Case A Zero-Shot external dataset evaluation (VOC-20 class mapping)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from configs.paper_config import VOC_CAT_ID, VOC_CLASSES
from rfdetr_reproduction.baselines.external_eval import (
    COCO_ID_TO_VOC_CAT_ID,
    filter_coco_annotations_to_voc20,
    plot_zeroshot_comparison,
)


class TestExternalZeroShotEval(unittest.TestCase):
    def test_coco_to_voc_mapping_is_complete_and_bijective(self) -> None:
        self.assertEqual(len(COCO_ID_TO_VOC_CAT_ID), 20)
        self.assertEqual(set(COCO_ID_TO_VOC_CAT_ID.values()), set(range(1, 21)))
        # Spot-check key COCO -> VOC mappings
        self.assertEqual(COCO_ID_TO_VOC_CAT_ID[1], VOC_CAT_ID["person"])
        self.assertEqual(COCO_ID_TO_VOC_CAT_ID[3], VOC_CAT_ID["car"])
        self.assertEqual(COCO_ID_TO_VOC_CAT_ID[72], VOC_CAT_ID["tvmonitor"])

    def test_filter_coco_annotations_to_voc20(self) -> None:
        raw_coco = {
            "images": [
                {"id": 10, "file_name": "000000000010.jpg", "width": 640, "height": 480},
                {"id": 20, "file_name": "000000000020.jpg", "width": 640, "height": 480},
                {"id": 30, "file_name": "000000000030.jpg", "width": 640, "height": 480},
            ],
            "categories": [
                {"id": 1, "name": "person"},
                {"id": 5, "name": "airplane"},        # synonym -> aeroplane
                {"id": 72, "name": "tv"},             # synonym -> tvmonitor
                {"id": 22, "name": "elephant"},       # non-VOC -> drop
                {"id": 59, "name": "pizza"},          # non-VOC -> drop
            ],
            "annotations": [
                # Valid VOC-20 annotations on image 10
                {"id": 1, "image_id": 10, "category_id": 1, "bbox": [10, 10, 100, 200], "area": 20000, "iscrowd": 0},
                {"id": 2, "image_id": 10, "category_id": 5, "bbox": [50, 20, 80, 60], "area": 4800, "iscrowd": 0},
                # Non-VOC annotation on image 10 -> must be dropped
                {"id": 3, "image_id": 10, "category_id": 22, "bbox": [10, 10, 50, 50], "area": 2500, "iscrowd": 0},
                # Crowd annotation on image 10 -> must be dropped
                {"id": 4, "image_id": 10, "category_id": 1, "bbox": [10, 10, 50, 50], "area": 2500, "iscrowd": 1},
                # Tiny invalid box on image 20 -> must be dropped
                {"id": 5, "image_id": 20, "category_id": 72, "bbox": [10, 10, 0.5, 10], "area": 5, "iscrowd": 0},
                # Valid synonym on image 20
                {"id": 6, "image_id": 20, "category_id": 72, "bbox": [20, 20, 40, 30], "area": 1200, "iscrowd": 0},
                # Only non-VOC annotation on image 30 -> image 30 must be dropped when keep_empty_images=False
                {"id": 7, "image_id": 30, "category_id": 59, "bbox": [10, 10, 50, 50], "area": 2500, "iscrowd": 0},
            ],
        }

        with tempfile.TemporaryDirectory() as td:
            src_json = Path(td) / "instances_val2017.json"
            dst_json = Path(td) / "_annotations.coco.json"
            src_json.write_text(json.dumps(raw_coco), encoding="utf-8")

            summary = filter_coco_annotations_to_voc20(src_json, dst_json, mapping_mode="auto")
            self.assertEqual(summary["matched_classes"], 3)
            self.assertEqual(summary["kept_images"], 2)
            self.assertEqual(summary["kept_annotations"], 3)

            filtered = json.loads(dst_json.read_text(encoding="utf-8"))
            self.assertEqual(len(filtered["categories"]), 20)
            self.assertEqual([c["name"] for c in filtered["categories"]], VOC_CLASSES)
            self.assertEqual({img["id"] for img in filtered["images"]}, {10, 20})

            remapped_cids = [ann["category_id"] for ann in filtered["annotations"]]
            self.assertEqual(
                remapped_cids,
                [VOC_CAT_ID["person"], VOC_CAT_ID["aeroplane"], VOC_CAT_ID["tvmonitor"]],
            )

    def test_plot_zeroshot_comparison_headless(self) -> None:
        df = pd.DataFrame(
            [
                {"method": "Uniform", "subnet": "Nano (384/p16/w2/d6/q300)", "resolution": 384, "map": 36.2, "map50": 54.1, "ap_s": 14.5, "ap_m": 38.0, "ap_l": 55.2},
                {"method": "Sandwich NAS", "subnet": "Nano (384/p16/w2/d6/q300)", "resolution": 384, "map": 37.5, "map50": 55.8, "ap_s": 15.1, "ap_m": 39.2, "ap_l": 56.4},
                {"method": "PAB-NAS", "subnet": "Nano (384/p16/w2/d6/q300)", "resolution": 384, "map": 39.8, "map50": 58.2, "ap_s": 16.4, "ap_m": 41.7, "ap_l": 59.1},
                {"method": "Uniform", "subnet": "Peak (640/p16/w2/d6/q300)", "resolution": 640, "map": 42.1, "map50": 61.3, "ap_s": 21.0, "ap_m": 45.1, "ap_l": 60.2},
                {"method": "Sandwich NAS", "subnet": "Peak (640/p16/w2/d6/q300)", "resolution": 640, "map": 43.0, "map50": 62.1, "ap_s": 21.8, "ap_m": 46.0, "ap_l": 61.0},
                {"method": "PAB-NAS", "subnet": "Peak (640/p16/w2/d6/q300)", "resolution": 640, "map": 45.4, "map50": 64.9, "ap_s": 23.5, "ap_m": 48.6, "ap_l": 63.4},
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "zeroshot.png"
            saved = plot_zeroshot_comparison(df, out_png)
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
