"""Evaluation metrics and output generation utilities for radar nowcasting."""

# -----------------------------------------------------------------------------
# File role
# - Centralizes evaluation and output artifact generation.
#
# What happens here
# - Computes model metrics in log space and rainfall (mm/h) space.
# - Computes the same metrics for a persistence baseline.
# - Exports metrics to JSON for experiment tracking.
# - Produces loss plots and forecast example images/GIF.
#
# Notes
# - This module focuses on metrics/reporting, not dataset setup or training.
# -----------------------------------------------------------------------------

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nowcasting_core import Config, RadarSeqLazy, fmt_dt, fmt_rel, log_to_rr_torch
from nowcasting_model import ConvLSTMNowcaster


def eval_loader_loss(model: ConvLSTMNowcaster, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> float:
    model.eval()
    total = 0.0
    n = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb, yb=None, teacher_forcing=0.0)
            loss = loss_fn(pred, yb)
            total += float(loss.item()) * xb.size(0)
            n += xb.size(0)

    return total / max(n, 1)


def eval_mse_mae_log_all(model: ConvLSTMNowcaster, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    mse_sum, mae_sum, n = 0.0, 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb, yb=None, teacher_forcing=0.0)

            mse_sum += torch.mean((pred - yb) ** 2).item() * xb.size(0)
            mae_sum += torch.mean(torch.abs(pred - yb)).item() * xb.size(0)
            n += xb.size(0)

    return mse_sum / max(n, 1), mae_sum / max(n, 1)


def eval_mae_mm_all(model: ConvLSTMNowcaster, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    mae_sum, n = 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred_mm = log_to_rr_torch(model(xb, yb=None, teacher_forcing=0.0))
            yb_mm = log_to_rr_torch(yb)

            mae_sum += torch.mean(torch.abs(pred_mm - yb_mm)).item() * xb.size(0)
            n += xb.size(0)

    return mae_sum / max(n, 1)


def eval_mse_mae_log_rain_only(
    model: ConvLSTMNowcaster,
    loader: DataLoader,
    device: torch.device,
    rain_thresh_log: torch.Tensor,
) -> Tuple[float, float]:
    model.eval()
    mse_sum, mae_sum, n_pix = 0.0, 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb, yb=None, teacher_forcing=0.0)

            mask = yb > rain_thresh_log
            if mask.sum() == 0:
                continue

            diff = pred[mask] - yb[mask]
            mse_sum += torch.sum(diff ** 2).item()
            mae_sum += torch.sum(torch.abs(diff)).item()
            n_pix += mask.sum().item()

    return mse_sum / max(n_pix, 1), mae_sum / max(n_pix, 1)


def eval_mse_mae_mm_rain_only(
    model: ConvLSTMNowcaster,
    loader: DataLoader,
    device: torch.device,
    rain_thresh_mm: float,
) -> Tuple[float, float]:
    model.eval()
    mse_sum, mae_sum, n_pix = 0.0, 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred_mm = log_to_rr_torch(model(xb, yb=None, teacher_forcing=0.0))
            yb_mm = log_to_rr_torch(yb)

            mask = yb_mm > rain_thresh_mm
            if mask.sum() == 0:
                continue

            diff = pred_mm[mask] - yb_mm[mask]
            mse_sum += torch.sum(diff ** 2).item()
            mae_sum += torch.sum(torch.abs(diff)).item()
            n_pix += mask.sum().item()

    return mse_sum / max(n_pix, 1), mae_sum / max(n_pix, 1)


def persistence_pred_log(xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
    last = xb[:, -1:]
    return last.repeat(1, yb.size(1), 1, 1, 1)


def eval_persistence_mse_mae_log_all(loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    mse_sum, mae_sum, n = 0.0, 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = persistence_pred_log(xb, yb)

            mse_sum += torch.mean((pred - yb) ** 2).item() * xb.size(0)
            mae_sum += torch.mean(torch.abs(pred - yb)).item() * xb.size(0)
            n += xb.size(0)

    return mse_sum / max(n, 1), mae_sum / max(n, 1)


def eval_persistence_mae_mm_all(loader: DataLoader, device: torch.device) -> float:
    mae_sum, n = 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred_mm = log_to_rr_torch(persistence_pred_log(xb, yb))
            yb_mm = log_to_rr_torch(yb)

            mae_sum += torch.mean(torch.abs(pred_mm - yb_mm)).item() * xb.size(0)
            n += xb.size(0)

    return mae_sum / max(n, 1)


def eval_persistence_mse_mae_log_rain_only(
    loader: DataLoader,
    device: torch.device,
    rain_thresh_log: torch.Tensor,
) -> Tuple[float, float]:
    mse_sum, mae_sum, n_pix = 0.0, 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred = persistence_pred_log(xb, yb)
            mask = yb > rain_thresh_log
            if mask.sum() == 0:
                continue

            diff = pred[mask] - yb[mask]
            mse_sum += torch.sum(diff ** 2).item()
            mae_sum += torch.sum(torch.abs(diff)).item()
            n_pix += mask.sum().item()

    return mse_sum / max(n_pix, 1), mae_sum / max(n_pix, 1)


def eval_persistence_mse_mae_mm_rain_only(
    loader: DataLoader,
    device: torch.device,
    rain_thresh_mm: float,
) -> Tuple[float, float]:
    mse_sum, mae_sum, n_pix = 0.0, 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred_mm = log_to_rr_torch(persistence_pred_log(xb, yb))
            yb_mm = log_to_rr_torch(yb)
            mask = yb_mm > rain_thresh_mm
            if mask.sum() == 0:
                continue

            diff = pred_mm[mask] - yb_mm[mask]
            mse_sum += torch.sum(diff ** 2).item()
            mae_sum += torch.sum(torch.abs(diff)).item()
            n_pix += mask.sum().item()

    return mse_sum / max(n_pix, 1), mae_sum / max(n_pix, 1)


def save_loss_curve(train_losses: list, val_losses: list, out_path: Path) -> None:
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, train_losses, marker="o", label="train")
    ax.plot(epochs, val_losses, marker="o", label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss (log)")
    ax.set_title("Loss vs Epoch")
    ax.set_xticks(list(epochs))
    ax.legend()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("[INFO] Salvato loss curve:", out_path.resolve())


def save_metrics_json(results: Dict[str, float], metrics_path: Path) -> None:
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print("[INFO] Metriche salvate in:", metrics_path.resolve())


def plot_latlon_imshow(
    ax: plt.Axes,
    field2d: np.ndarray,
    title: str,
    extent: list,
    vmin: float,
    vmax: float,
    cmap: str = "turbo",
):
    im = ax.imshow(
        field2d,
        extent=extent,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
    )
    ax.set_title(title)
    ax.set_xlabel("lon")
    ax.set_ylabel("lat")
    ax.set_aspect("auto")
    return im


def save_forecast_example(
    model: ConvLSTMNowcaster,
    test_ds: RadarSeqLazy,
    test_raw,
    ds_small,
    cfg: Config,
    device: torch.device,
) -> None:
    seq_idx = cfg.example_seq_idx
    if seq_idx >= len(test_ds):
        print(f"[WARN] example_seq_idx={seq_idx} fuori range, uso l'ultimo indice disponibile.")
        seq_idx = len(test_ds) - 1

    lat2d = ds_small["lat"].values
    lon2d = ds_small["lon"].values

    x, y = test_ds[seq_idx]
    xb = x.unsqueeze(0).to(device)
    yb = y.unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        pred_log = model(xb, yb=None, teacher_forcing=0.0)

    xb_mm = log_to_rr_torch(xb)
    yb_mm = log_to_rr_torch(yb)
    pred_mm = log_to_rr_torch(pred_log)

    n_in = test_ds.n_in
    n_out = test_ds.n_out
    times_in = test_raw["time"].isel(time=slice(seq_idx, seq_idx + n_in)).values
    times_out = test_raw["time"].isel(time=slice(seq_idx + n_in, seq_idx + n_in + n_out)).values
    t0_time = times_in[-1]

    last_obs = xb_mm[0, -1, 0].detach().cpu().numpy()
    gt_all = yb_mm[0, :, 0].detach().cpu().numpy()
    pr_all = pred_mm[0, :, 0].detach().cpu().numpy()

    vmin = 0.0
    vmax = float(max(last_obs.max(), gt_all.max(), pr_all.max(), 1.0))
    extent = [
        float(lon2d.min()), float(lon2d.max()),
        float(lat2d.min()), float(lat2d.max()),
    ]

    fig, ax = plt.subplots(1, 1, figsize=(6, 5), constrained_layout=True)
    im = plot_latlon_imshow(
        ax=ax,
        field2d=last_obs,
        title=f"Last obs {fmt_dt(t0_time)}",
        extent=extent,
        vmin=vmin,
        vmax=vmax,
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("mm/h")
    fig.savefig(cfg.example_dir / "input_last.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    frames = []
    for step in range(n_out):
        gt = gt_all[step]
        pr = pr_all[step]
        tk = times_out[step]

        title_gt = f"OBS {fmt_dt(tk)} ({fmt_rel(tk, t0_time)})"
        title_pr = f"PRED {fmt_dt(tk)} ({fmt_rel(tk, t0_time)})"

        fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        plot_latlon_imshow(ax[0], gt, title_gt, extent, vmin, vmax)
        im1 = plot_latlon_imshow(ax[1], pr, title_pr, extent, vmin, vmax)

        cbar = fig.colorbar(im1, ax=ax.ravel().tolist(), shrink=0.95)
        cbar.set_label("mm/h")

        out_png = cfg.example_dir / f"forecast_t{step + 1:02d}.png"
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        frames.append(imageio.imread(out_png))

    gif_path = cfg.example_dir / "forecast.gif"
    imageio.mimsave(gif_path, frames, duration=6)
    print("[INFO] Immagini salvate in:", cfg.example_dir.resolve())
    print("[INFO] GIF salvata in:", gif_path.resolve())