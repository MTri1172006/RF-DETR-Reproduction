"""Hypothesis 1: Per-architecture convergence curves and T90 analysis (Section 5d)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from configs.experiment_config import HYPO1_CONFIG
from configs.nas_config import NAS_CONFIG
from configs.paper_config import NUM_CLASSES, PAPER
from rfdetr_reproduction.utils.backup import BackupManager, save_dataframe
from rfdetr_reproduction.utils.logging import get_logger
from rfdetr_reproduction.utils.paths import ProjectPaths
from rfdetr_reproduction.utils.plotting import plt, save_figure
from rfdetr_reproduction.utils.seed import seed_everything

logger = get_logger(__name__)

_EARLY_COLORS = ["#1d4ed8", "#0ea5e9", "#14b8a6", "#059669"]
_LATE_COLORS = ["#dc2626", "#f97316", "#d97706", "#9333ea"]


def _compute_monotone_progress(losses: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, float, float]:
    """Compute monotone lower-envelope progress P~(t) in [0, 1] using empirical minimum L_min.

    L~(t) = min_{0 <= tau <= t} L(tau), L_min = min_t L(t)
    P~(t) = (L(0) - L~(t)) / max(L(0) - L_min, eps)
    """
    losses_f = np.asarray(losses, dtype=float)
    l_env = np.minimum.accumulate(losses_f)
    l0 = float(losses_f[0])
    l_min = float(l_env[-1])
    total_drop = l0 - l_min
    if total_drop > eps:
        prog = (l0 - l_env) / total_drop
    else:
        prog = np.zeros_like(losses_f)
    return prog, l_min, total_drop


def compute_hypo1_t90_table(
    df: pd.DataFrame,
    probes: Sequence[tuple[str, Any]],
    total_epochs: int,
) -> pd.DataFrame:
    """Compute T90 convergence epoch and second-half drop percentage using monotone lower envelope."""
    mid_ep = total_epochs // 2
    rows = []
    ep = df["epoch"].to_numpy()
    for name, _ in probes:
        losses = df[name].to_numpy(dtype=float)
        l_env = np.minimum.accumulate(losses)
        prog, l_min, total_drop = _compute_monotone_progress(losses)
        if total_drop > 1e-6:
            t90 = int(ep[np.argmax(prog >= 0.9)])
        else:
            t90 = np.nan
        i_mid = int(np.argmin(np.abs(ep - mid_ep)))
        late_drop = float(l_env[i_mid] - l_min)
        rows.append(
            {
                "probe": name,
                "L0": float(losses[0]),
                "L_end": float(losses[-1]),
                "L_min": l_min,
                "total_drop": total_drop,
                "T90_epoch": t90,
                f"drop_ep{int(ep[i_mid])}_to_{int(ep[-1])}": late_drop,
                "late_drop_pct_of_total": 100.0 * late_drop / total_drop if total_drop > 1e-6 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_hypo1_convergence_proof(
    df_h1: pd.DataFrame,
    h1_summary: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Render a single decisive proof graph for Hypothesis 1.

    Automatically splits the N (6 or 8) probe configurations in half based on their empirical
    convergence speed (`T90_epoch`, tie-broken by `late_drop_pct_of_total`):
      - First N//2 configs: Early-Converging group (cool palette, solid lines)
      - Last  N//2 configs: Late-Converging group  (warm palette, dashed lines)
    """
    summary = h1_summary.copy()
    summary["_t90_sort"] = summary["T90_epoch"].fillna(float(df_h1["epoch"].max()) + 1.0)
    summary["_late_sort"] = summary["late_drop_pct_of_total"].fillna(100.0)
    summary = summary.sort_values(by=["_t90_sort", "_late_sort"], ascending=[True, True]).reset_index(drop=True)

    n_total = len(summary)
    half = max(1, n_total // 2)
    early_df = summary.iloc[:half]
    late_df = summary.iloc[half:]

    epochs = df_h1["epoch"].to_numpy(dtype=float)
    zoom_mask = epochs > epochs[0] if len(epochs) > 1 else np.ones_like(epochs, dtype=bool)
    zoom_epochs = epochs[zoom_mask]

    fig, (ax_full, ax_zoom) = plt.subplots(
        1,
        2,
        figsize=(14.5, 5.6),
        gridspec_kw={"width_ratios": [1.0, 1.25]},
    )

    # Shaded convergence zones for Early vs Late T90 spans (on both panels)
    early_t90s = early_df["T90_epoch"].dropna().to_numpy(dtype=float)
    late_t90s = late_df["T90_epoch"].dropna().to_numpy(dtype=float)
    for ax in (ax_full, ax_zoom):
        if len(early_t90s):
            ax.axvspan(
                max(0.0, float(early_t90s.min()) - 0.35),
                float(early_t90s.max()) + 0.35,
                color="#3b82f6",
                alpha=0.10,
                label=f"Early T90 Zone (Ep {int(early_t90s.min())}–{int(early_t90s.max())})" if ax is ax_full else None,
            )
        if len(late_t90s):
            ax.axvspan(
                max(0.0, float(late_t90s.min()) - 0.35),
                float(late_t90s.max()) + 0.35,
                color="#ef4444",
                alpha=0.10,
                label=f"Late T90 Zone (Ep {int(late_t90s.min())}–{int(late_t90s.max())})" if ax is ax_full else None,
            )

    def _plot_group(group_df: pd.DataFrame, colors: list[str], linestyle: str, marker: str, tag: str) -> None:
        for idx, (_, row) in enumerate(group_df.iterrows()):
            name = str(row["probe"])
            t90 = row["T90_epoch"]
            losses = df_h1[name].to_numpy(dtype=float)
            z_losses = losses[zoom_mask]
            delta_post = float(z_losses[-1] - z_losses[0]) if len(z_losses) > 1 else 0.0
            color = colors[idx % len(colors)]
            t90_str = f"T90=Ep {int(t90)}" if pd.notna(t90) else "T90=N/A"
            label = f"[{tag}] {name} ({t90_str}, L_end={losses[-1]:.2f}, Δpost={delta_post:+.2f})"

            ax_full.plot(
                epochs,
                losses,
                color=color,
                linestyle=linestyle,
                linewidth=2.2,
                marker=marker,
                markersize=5.0,
                label=label,
            )
            ax_zoom.plot(
                zoom_epochs,
                z_losses,
                color=color,
                linestyle=linestyle,
                linewidth=2.4,
                marker=marker,
                markersize=5.5,
            )
            if pd.notna(t90):
                i_t90 = int(np.argmin(np.abs(epochs - float(t90))))
                ax_full.scatter(
                    [epochs[i_t90]], [losses[i_t90]], color=color, marker="D", s=65, zorder=5, edgecolor="white"
                )
                if zoom_mask[i_t90]:
                    ax_zoom.scatter(
                        [epochs[i_t90]], [losses[i_t90]], color=color, marker="D", s=70, zorder=5, edgecolor="white"
                    )

    _plot_group(early_df, _EARLY_COLORS, linestyle="-", marker="o", tag="Early")
    _plot_group(late_df, _LATE_COLORS, linestyle="--", marker="s", tag="Late")

    # Summary callout box on the full-range panel
    if len(early_t90s) and len(late_t90s):
        mean_early = float(np.mean(early_t90s))
        mean_late = float(np.mean(late_t90s))
        callout = (
            f"Early Group ({len(early_df)}/{n_total}): Mean T90 = Ep {mean_early:.1f}\n"
            f"Late Group  ({len(late_df)}/{n_total}): Mean T90 = Ep {mean_late:.1f}\n"
            f"Convergence Gap: +{mean_late - mean_early:.1f} epochs"
        )
        ax_full.text(
            0.97,
            0.96,
            callout,
            transform=ax_full.transAxes,
            ha="right",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f9fafb", "edgecolor": "#9ca3af", "alpha": 0.94},
        )

    # Panel A: Full range (Ep 0..T)
    ax_full.set_title("(A) Full Trajectory (Ep 0–20: COCO Warm-Start Drop)", fontsize=11.0, fontweight="bold")
    ax_full.set_xlabel("Training Epoch", fontsize=10.0)
    ax_full.set_ylabel("Validation Loss (EMA Weights)", fontsize=10.0)
    ax_full.margins(y=0.08)
    ax_full.set_xticks(epochs)
    ax_full.grid(True, linestyle="--", alpha=0.35)

    # Panel B: Zoomed Post-Warmup (Ep 2..T)
    first_z = int(zoom_epochs[0]) if len(zoom_epochs) else 0
    last_z = int(zoom_epochs[-1]) if len(zoom_epochs) else 0
    ax_zoom.set_title(
        f"(B) Zoomed Post-Warmup (Ep {first_z}–{last_z}: Stratification & Late Drift)",
        fontsize=11.0,
        fontweight="bold",
    )
    ax_zoom.set_xlabel("Training Epoch", fontsize=10.0)
    ax_zoom.set_ylabel("Validation Loss (EMA Weights)", fontsize=10.0)
    ax_zoom.margins(y=0.10)
    ax_zoom.set_xticks(zoom_epochs)
    ax_zoom.set_xlim(float(zoom_epochs[0]) - 0.6, float(zoom_epochs[-1]) + 0.6)
    ax_zoom.grid(True, linestyle="--", alpha=0.35)

    # Single shared legend below both panels so curves are completely unobstructed
    handles, labels = ax_full.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=8.5,
        framealpha=0.95,
    )
    fig.suptitle(
        f"Hypothesis 1: Validation Loss Curves — Early ({len(early_df)}) vs Late ({len(late_df)}) Subnets",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )

    return save_figure(fig, out_path, dpi=220)


def replot_hypothesis1_from_csv(
    paths: ProjectPaths,
    hypo1_config: dict[str, Any] = HYPO1_CONFIG,
    backup_manager: BackupManager | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Regenerate the Hypothesis 1 T90 summary table and single proof graph from existing CSV."""
    conv_csv = paths.diagnostics_output_dir / "hypo1_convergence.csv"
    if not conv_csv.exists():
        raise FileNotFoundError(f"Hypothesis 1 CSV not found at {conv_csv}")

    df_h1 = pd.read_csv(conv_csv).sort_values("epoch").reset_index(drop=True)
    probe_cols = [c for c in df_h1.columns if c != "epoch"]
    probes = [(name, None) for name in probe_cols]
    total_epochs = int(df_h1["epoch"].max()) if len(df_h1) else int(hypo1_config["epochs"])

    h1_summary = compute_hypo1_t90_table(df_h1, probes, total_epochs)
    summary_csv = paths.diagnostics_output_dir / "hypo1_t90_summary.csv"
    save_dataframe(h1_summary, summary_csv)

    fig_path = plot_hypo1_convergence_proof(
        df_h1, h1_summary, paths.diagnostics_output_dir / "hypo1_convergence.png"
    )
    logger.info("Replotted Hypo 1 single proof graph -> %s", fig_path)
    if backup_manager is not None:
        backup_manager.sync_files([conv_csv, summary_csv, fig_path], subdir="diagnostics")
    return df_h1, h1_summary, fig_path


def run_hypothesis1_experiment(
    paths: ProjectPaths,
    paper_config: dict[str, Any] = PAPER,
    nas_config: dict[str, Any] = NAS_CONFIG,
    hypo1_config: dict[str, Any] = HYPO1_CONFIG,
    epochs: int | None = None,
    eval_every: int | None = None,
    resume: bool = True,
    device_str: str | None = None,
    max_val_batches: int | None = None,
    backup_manager: BackupManager | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Hypothesis 1 experiment using shared trainer, evaluator, and atomic checkpointing."""
    import torch

    from rfdetr_reproduction.data.dataset import build_dataloader
    from rfdetr_reproduction.nas.adapter import (
        RFDETRNASAdapter,
        build_official_rfdetr_supernet,
        ensure_coco_pretrain_checkpoint,
        load_coco_pretrain_into_supernet,
    )
    from rfdetr_reproduction.nas.sampling import get_train_cfg
    from rfdetr_reproduction.nas.search_space import build_train_search_space
    from rfdetr_reproduction.training.checkpoint import load_hypo1_state, save_hypo1_state
    from rfdetr_reproduction.training.evaluator import evaluate_subnet_val_loss
    from rfdetr_reproduction.training.train_utils import (
        SupernetEMA,
        build_paper_optimizer,
        resolve_device_and_amp,
    )
    from rfdetr_reproduction.training.trainer import train_one_nas_epoch

    paths.ensure_dirs()
    seed_everything(int(hypo1_config["seed"]))
    device, amp_dtype, is_cuda = resolve_device_and_amp(device_str)

    total_epochs = int(epochs if epochs is not None else hypo1_config["epochs"])
    eval_interval = int(eval_every if eval_every is not None else hypo1_config["eval_every"])
    micro_batch = int(nas_config["micro_batch"])
    accum_steps = int(nas_config["accum_steps"])

    _, valid_train_configs, _ = build_train_search_space(
        paper_config=paper_config,
        min_grid_size=int(nas_config["min_grid_size"]),
        max_tokens=int(nas_config["train_max_tokens_l4"]),
    )
    probes = [
        (name, get_train_cfg(valid_train_configs, res, ps, nw))
        for name, (res, ps, nw) in hypo1_config["probes"]
    ]

    _, train_loader = build_dataloader(
        paths.dataset_root / "train",
        batch_size=micro_batch,
        is_train=True,
        scale_range=tuple(paper_config["multi_scale_factor_range"]),
        num_workers=int(nas_config["num_workers"]),
        pin_memory=is_cuda,
    )
    _, val_loader = build_dataloader(
        paths.dataset_root / "valid",
        batch_size=micro_batch,
        is_train=False,
        num_workers=int(nas_config["num_workers"]),
        pin_memory=is_cuda,
    )

    h1_raw_model, criterion, _, _ = build_official_rfdetr_supernet(
        dataset_root=paths.dataset_root,
        num_classes=NUM_CLASSES,
        device=device,
        paper_config=paper_config,
    )
    if not (resume and paths.hypo1_state_path.exists()):
        pretrain = ensure_coco_pretrain_checkpoint(paths.coco_pretrain_path)
        load_coco_pretrain_into_supernet(h1_raw_model, pretrain)

    # Create EMA deepcopy BEFORE wrapping h1_raw_model in RFDETRNASAdapter so no closure leaks
    h1_ema = SupernetEMA(h1_raw_model, decay=float(paper_config["ema_decay"]))
    h1_ema_adapter = RFDETRNASAdapter(h1_ema.ema, paper_config=paper_config).to(device)
    h1_adapter = RFDETRNASAdapter(h1_raw_model, paper_config=paper_config).to(device)
    h1_opt = build_paper_optimizer(
        h1_adapter,
        base_lr=float(paper_config["lr"]),
        layer_decay=float(paper_config["layerwise_lr_decay"]),
        weight_decay=float(paper_config["weight_decay"]),
    )
    h1_scaler = torch.amp.GradScaler(device.type, enabled=(is_cuda and amp_dtype == torch.float16))

    h1_logs: list[dict[str, Any]] = []
    h1_start_ep = 1
    conv_csv = paths.diagnostics_output_dir / "hypo1_convergence.csv"

    def log_probes(ep: int) -> None:
        row: dict[str, Any] = {"epoch": ep}
        for name, cfg in probes:
            row[name] = evaluate_subnet_val_loss(
                h1_ema_adapter,
                criterion,
                cfg,
                val_loader,
                device=device,
                amp_dtype=amp_dtype,
                max_batches=max_val_batches,
            )
        h1_logs.append(row)
        save_dataframe(pd.DataFrame(h1_logs), conv_csv)
        logger.info(
            "[Hypo 1 EMA | Epoch %02d] %s",
            ep,
            " | ".join(f"{k}={v:.3f}" for k, v in row.items() if k != "epoch"),
        )

    if resume and paths.hypo1_state_path.exists():
        h1_start_ep, h1_logs = load_hypo1_state(
            paths.hypo1_state_path, h1_adapter.model, h1_opt, h1_scaler, ema_tracker=h1_ema
        )
    else:
        log_probes(0)

    for ep in range(h1_start_ep, total_epochs + 1):
        train_one_nas_epoch(
            nas_model=h1_adapter,
            criterion=criterion,
            optimizer=h1_opt,
            train_loader=train_loader,
            valid_train_configs=valid_train_configs,
            device=device,
            amp_dtype=amp_dtype,
            scaler=h1_scaler,
            accum_steps=accum_steps,
            grad_clip_norm=float(paper_config["grad_clip_norm"]),
            epoch_idx=ep,
            total_epochs=total_epochs,
            ema_tracker=h1_ema,
        )
        if ep % eval_interval == 0 or ep == total_epochs:
            log_probes(ep)

        save_hypo1_state(
            paths.hypo1_state_path,
            epoch=ep,
            model=h1_adapter.model,
            optimizer=h1_opt,
            scaler=h1_scaler,
            logs=h1_logs,
            ema_tracker=h1_ema,
        )
        if is_cuda:
            torch.cuda.empty_cache()

    df_h1 = pd.DataFrame(h1_logs).sort_values("epoch").reset_index(drop=True)
    h1_summary = compute_hypo1_t90_table(df_h1, probes, total_epochs)
    summary_csv = paths.diagnostics_output_dir / "hypo1_t90_summary.csv"
    save_dataframe(h1_summary, summary_csv)

    fig_path = plot_hypo1_convergence_proof(
        df_h1, h1_summary, paths.diagnostics_output_dir / "hypo1_convergence.png"
    )
    logger.info("Hypo 1 T90 Summary:\n%s", h1_summary.round(4).to_string(index=False))

    if backup_manager is not None:
        backup_manager.sync_files([conv_csv, summary_csv, fig_path], subdir="diagnostics")
    return df_h1, h1_summary
