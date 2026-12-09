"""Unit tests for FlexiViT PI-resize and RFDETRNASAdapter."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from rfdetr_reproduction.nas.adapter import (
    RFDETRNASAdapter,
    _PI_CACHE,
    pi_resize_patch_embed,
)


class _DummyBackbone(nn.Module):
    def __init__(self, patch_size: int = 14) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_windows = 4
        self.config = SimpleNamespace(patch_size=patch_size, num_windows=4)
        self.tuple_submod = nn.Module()
        self.tuple_submod.patch_size = (patch_size, patch_size)
        self.patch_embed = nn.Conv2d(3, 16, kernel_size=patch_size, stride=patch_size)


class _DummyOfficialModel(nn.Module):
    def __init__(self, patch_size: int = 14) -> None:
        super().__init__()
        self.backbone = _DummyBackbone(patch_size=patch_size)
        self.num_queries = 300
        self.transformer = SimpleNamespace(
            decoder=SimpleNamespace(layers=nn.ModuleList([nn.Identity() for _ in range(6)])),
            two_stage_num_proposals=300,
            num_queries=300,
        )
        self.refpoint_embed = nn.Embedding(300, 4)
        self.query_feat = nn.Embedding(300, 16)


class TestPIResizePatchEmbed(unittest.TestCase):
    def setUp(self) -> None:
        _PI_CACHE.clear()
        torch.manual_seed(0)

    def test_shapes_for_all_patch_sizes(self) -> None:
        w = torch.randn(32, 3, 14, 14)
        for target_ps in (8, 12, 14, 16, 32):
            w_new = pi_resize_patch_embed(w, target_ps)
            self.assertEqual(tuple(w_new.shape), (32, 3, target_ps, target_ps))

    def test_inner_product_preserved_for_upsampling(self) -> None:
        """For target_ps >= old_ps, <w_new, B x_old> == <w_old, x_old> exactly."""
        w_old = torch.randn(16, 3, 14, 14)
        x_old = torch.randn(4, 3, 14, 14)
        out_old = F.conv2d(x_old, w_old, stride=14)

        for target_ps in (14, 16, 32):
            w_new = pi_resize_patch_embed(w_old, target_ps)
            x_new = F.interpolate(x_old, size=(target_ps, target_ps), mode="bilinear", align_corners=False)
            out_new = F.conv2d(x_new, w_new, stride=target_ps)
            self.assertTrue(
                torch.allclose(out_new, out_old, atol=1e-4, rtol=1e-4),
                msg=f"Inner product mismatch at target_ps={target_ps}: max_diff={(out_new - out_old).abs().max().item()}",
            )

    def test_constant_input_scale_preserved_for_all_sizes(self) -> None:
        """Constant patches must not get scaled by (P_new / P_old)^2."""
        w_old = torch.randn(16, 3, 14, 14)
        x_old = torch.ones(2, 3, 14, 14)
        out_old = F.conv2d(x_old, w_old, stride=14)

        for target_ps in (8, 12, 14, 16, 32):
            w_new = pi_resize_patch_embed(w_old, target_ps)
            x_new = torch.ones(2, 3, target_ps, target_ps)
            out_new = F.conv2d(x_new, w_new, stride=target_ps)
            self.assertTrue(
                torch.allclose(out_new, out_old, atol=1e-3, rtol=1e-3),
                msg=f"Scale mismatch at target_ps={target_ps}: max_diff={(out_new - out_old).abs().max().item()}",
            )


class TestRFDETRNASAdapterPatchSizeSync(unittest.TestCase):
    def test_activate_subnet_updates_int_tuple_and_config_patch_size(self) -> None:
        model = _DummyOfficialModel(patch_size=14)
        with patch("rfdetr_reproduction.nas.adapter.find_rfdetr_symbol", return_value=None):
            adapter = RFDETRNASAdapter(model)

        adapter.activate_subnet(
            {
                "resolution": 384,
                "patch_size": 16,
                "num_windows": 2,
                "decoder_layers": 6,
                "num_queries": 300,
            },
            mode="inference",
        )
        self.assertEqual(adapter._patch_hook_active_size, 16)
        self.assertEqual(model.backbone.patch_size, 16)
        self.assertEqual(model.backbone.tuple_submod.patch_size, (16, 16))
        self.assertEqual(model.backbone.config.patch_size, 16)

        # Verify dynamic conv forward produces expected token grid (384 / 16 = 24)
        x = torch.randn(1, 3, 384, 384)
        feat = model.backbone.patch_embed(x)
        self.assertEqual(tuple(feat.shape), (1, 16, 24, 24))


if __name__ == "__main__":
    unittest.main()
