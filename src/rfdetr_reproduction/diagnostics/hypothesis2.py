"""Hypothesis 2: Weight Drift / Interference on small subnets when oversampling large subnet A (Section 5e)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from configs.experiment_config import HYPO2_CONFIG
from configs.nas_config import NAS_CONFIG
from configs.paper_config import NUM_CLASSES, PAPER
from rfdetr_reproduction.utils.backup import BackupManager, save_dataframe
from rfdetr_reproduction.utils.logging import get_logger
from rfdetr_reproduction.utils.paths import ProjectPaths
from rfdetr_reproduction.utils.plotting import plt, save_figure
from rfdetr_reproduction.utils.seed import seed_everything

logger = get_logger(__name__)

_PROB_STYLES = {
    0.0: ("Uniform", "#3b82f6"),
    0.3: ("p(A) = 0.3", "#f59e0b"),
    0.7: ("p(A) = 0.7", "#22c55e"),
    1.0: ("p(A) = 1.0", "#ef4444"),
}


def _extract_res_label(watch_name: str) -> str:
    """Extract resolution number (e.g. '640' from 'big_A_640_p16_w2') for clean X-axis ticks."""
    match = re.search(r"(\d{3,4})", watch_name)
    return match.group(1) if match else watch_name


def plot_hypo2_loss_drift_bar(
    df_h2: pd.DataFrame,
    watch_names: Sequence[str],
    out_path: Path,
    base_epoch: int = 20,
    highlight_probs: Sequence[float] | None = (0.0, 0.7, 1.0),
) -> Path:
    """Render the clean grouped bar chart of Loss Drift (Delta Val Loss) at final epoch by Resolution.

    Matches the clear visual layout comparing `Uniform`, `p(A) = 0.7`, and `p(A) = 1.0`
    across `640 -> 512 -> 384 -> 320` (with horizontal dashed baseline at y=0.0).
    """
    max_ex_ep = int(df_h2["extra_epoch"].max())
    final_ep = int(base_epoch) + max_ex_ep
    final_df = df_h2[df_h2["extra_epoch"] == max_ex_ep].copy()
    final_df["_p_round"] = final_df["p_big"].round(2)

    available_probs = sorted(final_df["_p_round"].unique().tolist())
    if highlight_probs is not None:
        selected_probs = [round(float(p), 2) for p in highlight_probs if round(float(p), 2) in available_probs]
        if not selected_probs:
            selected_probs = available_probs
    else:
        selected_probs = available_probs

    x = np.arange(len(watch_names))
    n_bars = len(selected_probs)
    group_width = 0.72
    bar_width = group_width / max(1, n_bars)

    fig, ax = plt.subplots(figsize=(10.0, 5.4))

    all_vals: list[float] = []
    for b_idx, p_val in enumerate(selected_probs):
        sub = final_df[final_df["_p_round"] == p_val]
        vals = [float(sub.iloc[0][f"delta_{name}"]) if len(sub) else 0.0 for name in watch_names]
        all_vals.extend(vals)

        label, color = _PROB_STYLES.get(p_val, (f"p(A) = {p_val:.1f}", "#6b7280"))
        offset = (b_idx - (n_bars - 1) / 2.0) * bar_width
        bars = ax.bar(
            x + offset,
            vals,
            width=bar_width * 0.86,
            color=color,
            label=label,
            zorder=3,
            edgecolor="none",
        )
        for bar, v in zip(bars, vals):
            y_pos = v + 0.04 if v >= 0 else v - 0.05
            va = "bottom" if v >= 0 else "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{v:+.2f}",
                ha="center",
                va=va,
                fontsize=8.8,
                fontweight="bold",
                color="#1f2937",
            )

    ax.axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.3, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([_extract_res_label(n) for n in watch_names], fontsize=11, fontweight="bold")
    ax.set_xlabel("Resolution", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Loss Drift (Δ Val Loss, + = worse)", fontsize=11)
    ax.set_title(
        f"So sánh Loss Drift tại epoch {final_ep}",
        fontsize=13,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    if all_vals:
        y_min = min(min(all_vals) - 0.25, -0.25)
        y_max = max(max(all_vals) + 0.35, 0.6)
        ax.set_ylim(y_min, y_max)

    ax.grid(axis="y", linestyle="-", alpha=0.28, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=n_bars,
        frameon=False,
        fontsize=10.5,
    )
    return save_figure(fig, out_path, dpi=220)


def plot_hypo2_interference_curves(
    df_h2: pd.DataFrame,
    watch_names: Sequence[str],
    probs: Sequence[float],
    out_path: Path,
    base_epoch: int = 20,
) -> Path:
    """Render the supplementary 4-panel epoch-by-epoch Delta Val Loss drift curves."""
    fig, axes = plt.subplots(1, len(watch_names), figsize=(16, 4.0), sharey=False)
    if len(watch_names) == 1:
        axes = [axes]
    for ax, name in zip(axes, watch_names):
        for p_big in probs:
            sub = df_h2[np.isclose(df_h2["p_big"], p_big)].sort_values("extra_epoch")
            if len(sub):
                ax.plot(sub["extra_epoch"], sub[f"delta_{name}"], marker="o", label=f"p(A)={p_big:.2f}")
        ax.axhline(0.0, color="black", linestyle="--", alpha=0.5)
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel(f"Extra Epochs (from Ep {base_epoch})")
        ax.set_ylabel("Delta Val Loss (+ = worse)")
        ax.grid(True, alpha=0.4)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Hypo 2 (Supplementary): Validation Loss Drift (Delta L) across Extra Epochs",
        fontweight="bold",
    )
    return save_figure(fig, out_path, dpi=200)


def replot_hypothesis2_from_csv(
    paths: ProjectPaths,
    hypo2_config: dict[str, Any] = HYPO2_CONFIG,
    highlight_probs: Sequence[float] | None = (0.0, 0.7, 1.0),
    backup_manager: BackupManager | None = None,
) -> tuple[pd.DataFrame, Path, Path]:
    """Regenerate both Hypothesis 2 figures (main grouped bar + supplementary curves) from existing CSV."""
    h2_csv = paths.diagnostics_output_dir / "hypo2_interference.csv"
    if not h2_csv.exists():
        raise FileNotFoundError(f"Hypothesis 2 CSV not found at {h2_csv}")

    df_h2 = pd.read_csv(h2_csv)
    watch_names = [name for name, _ in hypo2_config["watch"] if f"delta_{name}" in df_h2.columns]
    if not watch_names:
        watch_names = [c[len("delta_") :] for c in df_h2.columns if c.startswith("delta_")]

    probs = sorted(df_h2["p_big"].unique().tolist())
    base_ep = int(hypo2_config.get("expected_base_epoch", 20))

    bar_path = plot_hypo2_loss_drift_bar(
        df_h2=df_h2,
        watch_names=watch_names,
        out_path=paths.diagnostics_output_dir / "hypo2_loss_drift_bar.png",
        base_epoch=base_ep,
        highlight_probs=highlight_probs,
    )
    curves_path = plot_hypo2_interference_curves(
        df_h2=df_h2,
        watch_names=watch_names,
        probs=probs,
        out_path=paths.diagnostics_output_dir / "hypo2_interference.png",
        base_epoch=base_ep,
    )
    logger.info("Replotted Hypo 2 bar chart -> %s & curves -> %s", bar_path, curves_path)
    if backup_manager is not None:
        backup_manager.sync_files([h2_csv, bar_path, curves_path], subdir="diagnostics")
    return df_h2, bar_path, curves_path


def run_hypothesis2_experiment(
    paths: ProjectPaths,
    paper_config: dict[str, Any] = PAPER,
    nas_config: dict[str, Any] = NAS_CONFIG,
    hypo2_config: dict[str, Any] = HYPO2_CONFIG,
    checkpoint_path: Path | None = None,
    extra_epochs: int | None = None,
    device_str: str | None = None,
    max_val_batches: int | None = None,
    highlight_probs: Sequence[float] | None = (0.0, 0.7, 1.0),
    backup_manager: BackupManager | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Continue training from `nas_supernet_latest.pth` under varying p(A) and measure weight drift."""
    import torch

    from rfdetr_reproduction.data.dataset import build_dataloader
    from rfdetr_reproduction.nas.adapter import RFDETRNASAdapter, build_official_rfdetr_supernet
    from rfdetr_reproduction.nas.sampling import get_train_cfg, sample_biased_subnet
    from rfdetr_reproduction.nas.search_space import build_train_search_space
    from rfdetr_reproduction.training.evaluator import evaluate_subnet_val_loss
    from rfdetr_reproduction.training.train_utils import build_paper_optimizer, resolve_device_and_amp
    from rfdetr_reproduction.training.trainer import train_one_nas_epoch

    paths.ensure_dirs()
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else paths.nas_latest_ckpt
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Base NAS checkpoint not found at {ckpt_path}. Run scripts/train_nas.py first."
        )

    device, amp_dtype, is_cuda = resolve_device_and_amp(device_str)
    n_extra = int(extra_epochs if extra_epochs is not None else hypo2_config["extra_epochs"])
    probs = [float(p) for p in hypo2_config["probs"]]
    micro_batch = int(nas_config["micro_batch"])
    accum_steps = int(nas_config["accum_steps"])

    _, valid_train_configs, _ = build_train_search_space(
        paper_config=paper_config,
        min_grid_size=int(nas_config["min_grid_size"]),
        max_tokens=int(nas_config["train_max_tokens_l4"]),
    )
    target_big_a = get_train_cfg(valid_train_configs, *hypo2_config["target_big_a"])
    other_configs = [c for c in valid_train_configs if c["config_id"] != target_big_a["config_id"]]
    watch_list = [
        (name, get_train_cfg(valid_train_configs, *spec)) for name, spec in hypo2_config["watch"]
    ]
    watch_names = [name for name, _ in watch_list]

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

    official_model, criterion, _, _ = build_official_rfdetr_supernet(
        dataset_root=paths.dataset_root,
        num_classes=NUM_CLASSES,
        device=device,
        paper_config=paper_config,
    )
    nas_model = RFDETRNASAdapter(official_model, paper_config=paper_config).to(device)

    base_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    base_ep = int(base_ckpt["epoch"])
    if base_ep != int(hypo2_config["expected_base_epoch"]):
        logger.warning(
            "Checkpoint is at epoch %d (expected %d).",
            base_ep,
            hypo2_config["expected_base_epoch"],
        )
    if base_ckpt.get("optimizer") is None:
        logger.warning("Checkpoint has no optimizer state; AdamW moments will restart.")

    h2_csv = paths.diagnostics_output_dir / "hypo2_interference.csv"
    h2_rows: list[dict[str, Any]] = []
    done_probs: set[float] = set()
    if h2_csv.exists():
        prev = pd.read_csv(h2_csv)
        for p_val, grp in prev.groupby("p_big"):
            if grp["extra_epoch"].max() >= n_extra:
                done_probs.add(round(float(p_val), 4))
                h2_rows.extend(grp.to_dict("records"))
        if done_probs:
            logger.info("[Hypo 2] Skipping completed branches: %s", sorted(done_probs))

    try:
        for p_big in probs:
            if round(p_big, 4) in done_probs:
                continue
            logger.info("=== [Hypo 2] Branch p(A=640/p16/w2) = %.2f from Epoch %d ===", p_big, base_ep)
            seed_everything(int(hypo2_config["seed"]))

            nas_model.model.load_state_dict(base_ckpt["model"])
            nas_model.restore_supernet()
            h2_opt = build_paper_optimizer(
                nas_model,
                base_lr=float(paper_config["lr"]),
                layer_decay=float(paper_config["layerwise_lr_decay"]),
                weight_decay=float(paper_config["weight_decay"]),
            )
            if base_ckpt.get("optimizer") is not None:
                h2_opt.load_state_dict(base_ckpt["optimizer"])
            h2_scaler = torch.amp.GradScaler(
                device.type, enabled=(is_cuda and amp_dtype == torch.float16)
            )

            branch_rows: list[dict[str, Any]] = []
            base_losses: dict[str, float] = {}
            row0: dict[str, Any] = {"p_big": p_big, "extra_epoch": 0, "frac_steps_A": np.nan}
            for name, cfg in watch_list:
                base_losses[name] = evaluate_subnet_val_loss(
                    nas_model, criterion, cfg, val_loader, device, amp_dtype, max_val_batches
                )
                row0[name] = base_losses[name]
                row0[f"delta_{name}"] = 0.0
            branch_rows.append(row0)

            for ex_ep in range(1, n_extra + 1):
                step_counts = {"total": 0, "target_a": 0}

                def _sampler() -> dict[str, Any]:
                    cfg = sample_biased_subnet(
                        valid_train_configs, target_big_a, other_configs, p_big
                    )
                    step_counts["total"] += 1
                    step_counts["target_a"] += int(cfg["config_id"] == target_big_a["config_id"])
                    return cfg

                train_one_nas_epoch(
                    nas_model=nas_model,
                    criterion=criterion,
                    optimizer=h2_opt,
                    train_loader=train_loader,
                    valid_train_configs=valid_train_configs,
                    device=device,
                    amp_dtype=amp_dtype,
                    scaler=h2_scaler,
                    accum_steps=accum_steps,
                    grad_clip_norm=float(paper_config["grad_clip_norm"]),
                    epoch_idx=ex_ep,
                    total_epochs=n_extra,
                    ema_tracker=None,
                    subnet_sampler=_sampler,
                )

                row: dict[str, Any] = {
                    "p_big": p_big,
                    "extra_epoch": ex_ep,
                    "frac_steps_A": step_counts["target_a"] / max(1, step_counts["total"]),
                }
                for name, cfg in watch_list:
                    val_l = evaluate_subnet_val_loss(
                        nas_model, criterion, cfg, val_loader, device, amp_dtype, max_val_batches
                    )
                    row[name] = val_l
                    row[f"delta_{name}"] = val_l - base_losses[name]
                branch_rows.append(row)
                logger.info(
                    "  [pA=%.2f | +%d ep | A-steps=%.2f] %s",
                    p_big,
                    ex_ep,
                    row["frac_steps_A"],
                    " | ".join(
                        f"{n}: {row[n]:.3f} ({row[f'delta_{n}']:+.3f})" for n, _ in watch_list
                    ),
                )

            h2_rows.extend(branch_rows)
            save_dataframe(pd.DataFrame(h2_rows), h2_csv)
            del h2_opt
            if is_cuda:
                torch.cuda.empty_cache()
    finally:
        nas_model.model.load_state_dict(base_ckpt["model"])
        nas_model.restore_supernet()

    df_h2 = pd.DataFrame(h2_rows)
    final = df_h2[df_h2["extra_epoch"] == n_extra].set_index("p_big")
    delta_cols = [f"delta_{n}" for n in watch_names]
    h2_summary = final[["frac_steps_A"] + delta_cols].copy()
    if 0.0 in h2_summary.index:
        for col in delta_cols:
            h2_summary[f"{col}_vs_uniform"] = h2_summary[col] - h2_summary.loc[0.0, col]
    summary_csv = paths.diagnostics_output_dir / "hypo2_summary.csv"
    save_dataframe(h2_summary, summary_csv, index=True)

    bar_path = plot_hypo2_loss_drift_bar(
        df_h2=df_h2,
        watch_names=watch_names,
        out_path=paths.diagnostics_output_dir / "hypo2_loss_drift_bar.png",
        base_epoch=base_ep,
        highlight_probs=highlight_probs,
    )
    curves_path = plot_hypo2_interference_curves(
        df_h2=df_h2,
        watch_names=watch_names,
        probs=probs,
        out_path=paths.diagnostics_output_dir / "hypo2_interference.png",
        base_epoch=base_ep,
    )
    logger.info("Hypo 2 Summary:\n%s", h2_summary.round(4).to_string())

    if backup_manager is not None:
        backup_manager.sync_files([h2_csv, summary_csv, bar_path, curves_path], subdir="diagnostics")
    return df_h2, h2_summary
