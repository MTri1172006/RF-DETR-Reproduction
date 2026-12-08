"""Diagnostic experiments: Gradient Conflict (5b), Hypothesis 1 (5d), and Hypothesis 2 (5e)."""

from __future__ import annotations

__all__ = [
    "run_gradient_conflict_diagnosis",
    "run_gradient_conflict_experiment",
    "compute_hypo1_t90_table",
    "plot_hypo1_convergence_proof",
    "replot_hypothesis1_from_csv",
    "run_hypothesis1_experiment",
    "plot_hypo2_loss_drift_bar",
    "plot_hypo2_interference_curves",
    "replot_hypothesis2_from_csv",
    "run_hypothesis2_experiment",
]


def __getattr__(name: str):
    if name in ("run_gradient_conflict_diagnosis", "run_gradient_conflict_experiment"):
        from rfdetr_reproduction.diagnostics import gradient_conflict

        return getattr(gradient_conflict, name)
    if name in (
        "compute_hypo1_t90_table",
        "plot_hypo1_convergence_proof",
        "replot_hypothesis1_from_csv",
        "run_hypothesis1_experiment",
    ):
        from rfdetr_reproduction.diagnostics import hypothesis1

        return getattr(hypothesis1, name)
    if name in (
        "plot_hypo2_loss_drift_bar",
        "plot_hypo2_interference_curves",
        "replot_hypothesis2_from_csv",
        "run_hypothesis2_experiment",
    ):
        from rfdetr_reproduction.diagnostics import hypothesis2

        return getattr(hypothesis2, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
