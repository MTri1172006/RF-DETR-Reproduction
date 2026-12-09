"""Unit tests for Hypothesis 1 single proof graph and Hypothesis 2 grouped bar chart."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from rfdetr_reproduction.diagnostics.hypothesis1 import (
    _compute_monotone_progress,
    compute_hypo1_t90_table,
    plot_hypo1_convergence_proof,
)
from rfdetr_reproduction.diagnostics.hypothesis2 import (
    plot_hypo2_interference_curves,
    plot_hypo2_loss_drift_bar,
)


class TestDiagnosticsPlots(unittest.TestCase):
    def test_hypo1_single_proof_graph_splits_early_and_late(self) -> None:
        epochs = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
        df_h1 = pd.DataFrame(
            {
                "epoch": epochs,
                # 3 Early-converging configs (reach >=90% drop by epoch 4-6)
                "small_320_p16_w2": [10.0, 7.5, 6.3, 6.1, 6.05, 6.02, 6.01, 6.0, 6.0, 6.0, 6.0],
                "nano_384_p16_w2": [9.5, 7.2, 6.1, 5.8, 5.7, 5.65, 5.62, 5.6, 5.6, 5.6, 5.6],
                "coarse_512_p32_w2": [12.0, 9.2, 8.2, 8.05, 8.02, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0],
                # 3 Late-converging configs (keep dropping until epoch 16-20)
                "mid_512_p16_w2": [9.0, 8.6, 8.1, 7.6, 7.1, 6.6, 6.1, 5.7, 5.4, 5.15, 5.0],
                "large_640_p16_w2": [8.8, 8.5, 8.1, 7.7, 7.2, 6.7, 6.1, 5.5, 5.0, 4.6, 4.3],
                "fine_512_p8_w2": [9.2, 8.9, 8.6, 8.2, 7.8, 7.3, 6.7, 6.1, 5.5, 5.0, 4.6],
            }
        )
        probes = [(c, None) for c in df_h1.columns if c != "epoch"]
        summary = compute_hypo1_t90_table(df_h1, probes, total_epochs=20)

        early_t90 = summary[summary["probe"].isin(["small_320_p16_w2", "nano_384_p16_w2", "coarse_512_p32_w2"])]["T90_epoch"]
        late_t90 = summary[summary["probe"].isin(["mid_512_p16_w2", "large_640_p16_w2", "fine_512_p8_w2"])]["T90_epoch"]
        self.assertTrue((early_t90 <= 6).all())
        self.assertTrue((late_t90 >= 16).all())

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "hypo1_convergence.png"
            saved = plot_hypo1_convergence_proof(df_h1, summary, out_png)
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 0)

    def test_hypo1_monotone_envelope_never_exceeds_100_percent(self) -> None:
        # Loss hits minimum 5.0 at epoch 8 then rebounds to 5.4 at epoch 20
        losses = [10.0, 8.0, 6.0, 5.2, 5.0, 5.1, 5.4]
        prog, l_min, total_drop = _compute_monotone_progress(losses)
        self.assertAlmostEqual(l_min, 5.0)
        self.assertAlmostEqual(total_drop, 5.0)
        self.assertTrue((prog >= 0.0).all() and (prog <= 1.0).all())
        self.assertTrue((prog[1:] >= prog[:-1]).all())
        self.assertAlmostEqual(float(prog[-1]), 1.0)

    def test_hypo2_grouped_bar_and_curves_headless(self) -> None:
        watch = ["big_A_640_p16_w2", "mid_512_p16_w2", "small_384_p16_w2", "tiny_320_p16_w2"]
        rows = []
        final_drifts = {
            0.0: [0.35, 0.36, 0.50, 0.36],
            0.3: [0.10, 0.15, 0.20, 0.25],
            0.7: [-0.08, -0.10, 0.08, 0.08],
            1.0: [-0.10, 0.26, 1.66, 2.61],
        }
        for p_big, drifts in final_drifts.items():
            for ex_ep in (0, 5):
                rec = {"p_big": p_big, "extra_epoch": ex_ep}
                for name, d_val in zip(watch, drifts):
                    rec[f"delta_{name}"] = 0.0 if ex_ep == 0 else d_val
                rows.append(rec)
        df_h2 = pd.DataFrame(rows)

        with tempfile.TemporaryDirectory() as td:
            bar_png = Path(td) / "hypo2_loss_drift_bar.png"
            saved_bar = plot_hypo2_loss_drift_bar(df_h2, watch, bar_png, base_epoch=20)
            self.assertTrue(saved_bar.exists())
            self.assertGreater(saved_bar.stat().st_size, 0)

            curves_png = Path(td) / "hypo2_interference.png"
            saved_curves = plot_hypo2_interference_curves(df_h2, watch, [0.0, 0.3, 0.7, 1.0], curves_png, base_epoch=20)
            self.assertTrue(saved_curves.exists())
            self.assertGreater(saved_curves.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
