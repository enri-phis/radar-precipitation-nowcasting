"""Entry point for the radar rainfall nowcasting pipeline."""

# -----------------------------------------------------------------------------
# File role
# - Orchestrates the full nowcasting workflow end to end.
#
# What happens here
# - Builds runtime configuration and output folders.
# - Loads radar data and creates train/validation/test temporal datasets.
# - Instantiates and trains the ConvLSTM model.
# - Runs evaluation against both model predictions and persistence baseline.
# - Saves metrics, loss curves, and forecast visualization artifacts.
#
# Typical usage
# - Run this file directly to execute the complete pipeline.
# -----------------------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn as nn

from nowcasting_core import (
    Config,
    RadarSeqLazy,
    ensure_dirs,
    get_device,
    load_local_dataset,
    make_dataloaders,
    temporal_split,
    train_model,
)
from nowcasting_eval import (
    eval_loader_loss,
    eval_mae_mm_all,
    eval_mse_mae_log_all,
    eval_mse_mae_log_rain_only,
    eval_mse_mae_mm_rain_only,
    eval_persistence_mae_mm_all,
    eval_persistence_mse_mae_log_all,
    eval_persistence_mse_mae_log_rain_only,
    eval_persistence_mse_mae_mm_rain_only,
    save_forecast_example,
    save_loss_curve,
    save_metrics_json,
)
from nowcasting_model import ConvLSTMNowcaster


def main() -> None:
    cfg = Config()
    ensure_dirs(cfg)
    device = get_device(cfg)
    print("[INFO] Device:", device)

    ds_small = load_local_dataset(cfg)
    rr_log = ds_small["RR_log"]

    train_raw, val_raw, test_raw = temporal_split(rr_log, cfg)
    train_ds = RadarSeqLazy(train_raw, n_in=cfg.n_in, n_out=cfg.n_out)
    val_ds = RadarSeqLazy(val_raw, n_in=cfg.n_in, n_out=cfg.n_out)
    test_ds = RadarSeqLazy(test_raw, n_in=cfg.n_in, n_out=cfg.n_out)

    print("[INFO] train len:", len(train_ds))
    print("[INFO] val len:", len(val_ds))
    print("[INFO] test len:", len(test_ds))

    train_loader, val_loader, test_loader = make_dataloaders(train_ds, val_ds, test_ds, cfg)

    model = ConvLSTMNowcaster(
        in_ch=1,
        hidden_channels=cfg.hidden_channels,
        kernel_size=cfg.kernel_size,
        n_out=cfg.n_out,
    ).to(device)

    history, best_ckpt_path = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
    )
    save_loss_curve(history["train_losses"], history["val_losses"], cfg.loss_curve_path)

    loss_fn = nn.MSELoss()
    rain_thresh_log = torch.log1p(torch.tensor(cfg.rain_thresh_mm, device=device))

    test_loss = eval_loader_loss(model, test_loader, loss_fn, device)
    test_mse_log, test_mae_log = eval_mse_mae_log_all(model, test_loader, device)
    test_mae_mm = eval_mae_mm_all(model, test_loader, device)
    test_mse_log_rain, test_mae_log_rain = eval_mse_mae_log_rain_only(
        model, test_loader, device, rain_thresh_log
    )
    test_mse_mm_rain, test_mae_mm_rain = eval_mse_mae_mm_rain_only(
        model, test_loader, device, cfg.rain_thresh_mm
    )

    print(f"[RESULT] TEST loss (log MSE): {test_loss:.6f}")
    print(f"[RESULT] TEST MSE (log, all): {test_mse_log:.6f}")
    print(f"[RESULT] TEST MAE (log, all): {test_mae_log:.6f}")
    print(f"[RESULT] TEST MAE (mm/h, all): {test_mae_mm:.4f}")
    print(f"[RESULT] TEST MSE (log, rain only): {test_mse_log_rain:.6f}")
    print(f"[RESULT] TEST MAE (log, rain only): {test_mae_log_rain:.6f}")
    print(f"[RESULT] TEST MSE (mm/h, rain only): {test_mse_mm_rain:.6f}")
    print(f"[RESULT] TEST MAE (mm/h, rain only): {test_mae_mm_rain:.6f}")

    p_mse_log, p_mae_log = eval_persistence_mse_mae_log_all(test_loader, device)
    p_mae_mm = eval_persistence_mae_mm_all(test_loader, device)
    p_mse_log_rain, p_mae_log_rain = eval_persistence_mse_mae_log_rain_only(
        test_loader, device, rain_thresh_log
    )
    p_mse_mm_rain, p_mae_mm_rain = eval_persistence_mse_mae_mm_rain_only(
        test_loader, device, cfg.rain_thresh_mm
    )

    print(f"[RESULT] PERSISTENCE MSE (log, all): {p_mse_log:.6f}")
    print(f"[RESULT] PERSISTENCE MAE (log, all): {p_mae_log:.6f}")
    print(f"[RESULT] PERSISTENCE MAE (mm/h, all): {p_mae_mm:.4f}")
    print(f"[RESULT] PERSISTENCE MSE (log, rain only): {p_mse_log_rain:.6f}")
    print(f"[RESULT] PERSISTENCE MAE (log, rain only): {p_mae_log_rain:.6f}")
    print(f"[RESULT] PERSISTENCE MSE (mm/h, rain only): {p_mse_mm_rain:.6f}")
    print(f"[RESULT] PERSISTENCE MAE (mm/h, rain only): {p_mae_mm_rain:.6f}")

    results = {
        "best_checkpoint": str(best_ckpt_path),
        "test_loss_log_mse": float(test_loss),
        "test_mse_log_all": float(test_mse_log),
        "test_mae_log_all": float(test_mae_log),
        "test_mae_mm_h_all": float(test_mae_mm),
        "test_mse_log_rain_only": float(test_mse_log_rain),
        "test_mae_log_rain_only": float(test_mae_log_rain),
        "test_mse_mm_h_rain_only": float(test_mse_mm_rain),
        "test_mae_mm_h_rain_only": float(test_mae_mm_rain),
        "persistence_mse_log_all": float(p_mse_log),
        "persistence_mae_log_all": float(p_mae_log),
        "persistence_mae_mm_h_all": float(p_mae_mm),
        "persistence_mse_log_rain_only": float(p_mse_log_rain),
        "persistence_mae_log_rain_only": float(p_mae_log_rain),
        "persistence_mse_mm_h_rain_only": float(p_mse_mm_rain),
        "persistence_mae_mm_h_rain_only": float(p_mae_mm_rain),
    }
    save_metrics_json(results, cfg.metrics_path)

    save_forecast_example(
        model=model,
        test_ds=test_ds,
        test_raw=test_raw,
        ds_small=ds_small,
        cfg=cfg,
        device=device,
    )


if __name__ == "__main__":
    main()