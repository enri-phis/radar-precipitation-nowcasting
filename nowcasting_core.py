"""Core data loading, configuration, dataset, and training utilities for radar nowcasting."""

# -----------------------------------------------------------------------------
# File role
# - Provides the core building blocks used by the training pipeline.
#
# What happens here
# - Defines the central configuration dataclass used across the project.
# - Handles local and remote dataset preparation/loading with Zarr + Xarray.
# - Creates temporal sequence datasets and PyTorch dataloaders.
# - Provides utility conversions between rainfall space and log space.
# - Implements training epoch logic and best-checkpoint training loop.
#
# Notes
# - This module does not define model architecture or visualization logic.
# -----------------------------------------------------------------------------

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import xarray as xr
from torch.utils.data import DataLoader, Dataset

from nowcasting_model import ConvLSTMNowcaster


@dataclass
class Config:
    project_dir: Path = Path(".")
    local_zarr_path: Path = Path("data/radar_dataset.zarr")
    output_dir: Path = Path("outputs/radar_nowcasting")
    checkpoint_dir: Path = Path("outputs/radar_nowcasting/checkpoints")
    metrics_path: Path = Path("outputs/radar_nowcasting/metrics.json")
    loss_curve_path: Path = Path("outputs/radar_nowcasting/loss_curve.png")
    example_dir: Path = Path("outputs/radar_nowcasting/example_forecast")

    arco_username_env: str = "ARCO_USERNAME"
    arco_access_key_env: str = "ARCO_ACCESS_KEY"
    remote_dataset_base: str = "api.arcodatahub.com/S3/italian-radar-dpc-sri.zarr"

    start: str = "2024-04-01"
    end: str = "2024-07-01"
    lat_min: float = 44.6
    lat_max: float = 46.7
    lon_min: float = 8.4
    lon_max: float = 11.5
    coarsen_factor: int = 2

    n_in: int = 6
    n_out: int = 6

    train_start: str = "2024-04-01"
    train_end: str = "2024-06-01"
    val_start: str = "2024-06-01"
    val_end: str = "2024-06-15"
    test_start: str = "2024-06-15"
    test_end: str = "2024-06-30"

    batch_size: int = 4
    num_workers: int = 0
    hidden_channels: int = 8
    kernel_size: int = 3
    epochs: int = 6
    lr: float = 1e-3
    weight_decay: float = 1e-4
    teacher_forcing: float = 0.5
    grad_clip_norm: float = 1.0
    print_every: int = 100
    device: str = "cpu"

    rain_thresh_mm: float = 0.1
    example_seq_idx: int = 2654


def ensure_dirs(cfg: Config) -> None:
    cfg.local_zarr_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cfg.example_dir.mkdir(parents=True, exist_ok=True)


def get_device(cfg: Config) -> torch.device:
    if cfg.device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def rr_to_log_xr(da: xr.DataArray) -> xr.DataArray:
    da = da.astype(np.float32)
    da = da.where(xr.ufuncs.isfinite(da), 0.0)
    da = da.clip(min=0.0)
    da = da.clip(max=120.0)

    return xr.apply_ufunc(
        np.log1p,
        da,
        dask="parallelized",
        output_dtypes=[np.float32],
    )


def log_to_rr_torch(x_log: torch.Tensor) -> torch.Tensor:
    return torch.expm1(torch.clamp(x_log, min=0.0))


def fmt_dt(dt64: np.datetime64) -> str:
    return np.datetime_as_string(dt64, unit="m")


def fmt_rel(dt64: np.datetime64, t0: np.datetime64) -> str:
    delta_minutes = int((dt64 - t0) / np.timedelta64(1, "m"))
    return f"+{delta_minutes} min" if delta_minutes >= 0 else f"{delta_minutes} min"


def build_remote_dataset_url(cfg: Config) -> Optional[str]:
    username = os.getenv(cfg.arco_username_env)
    access_key = os.getenv(cfg.arco_access_key_env)

    if not username or not access_key:
        return None

    return f"https://{username}:{access_key}@{cfg.remote_dataset_base}"


def prepare_local_dataset_from_remote(cfg: Config) -> Path:
    dataset_url = build_remote_dataset_url(cfg)
    if dataset_url is None:
        raise RuntimeError(
            f"Dataset locale non trovato e credenziali remote mancanti. "
            f"Imposta {cfg.arco_username_env} e {cfg.arco_access_key_env}, "
            f"oppure crea localmente {cfg.local_zarr_path}."
        )

    print(f"[INFO] Apro dataset remoto: {cfg.remote_dataset_base}")
    ds = xr.open_dataset(dataset_url, engine="zarr", chunks={"time": 24})

    lat = ds["lat"]
    lon = ds["lon"]

    mask = (
        (lat >= cfg.lat_min) & (lat <= cfg.lat_max) &
        (lon >= cfg.lon_min) & (lon <= cfg.lon_max)
    )

    ys, xs = np.where(mask.values)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    ds_lomb = ds.isel(y=slice(y0, y1 + 1), x=slice(x0, x1 + 1))
    ds_lomb_3m = ds_lomb.sel(time=slice(cfg.start, cfg.end))
    ds_lomb_3m = ds_lomb_3m.coarsen(
        y=cfg.coarsen_factor,
        x=cfg.coarsen_factor,
        boundary="trim",
    ).mean()

    ds_out = ds_lomb_3m[["RR", "lat", "lon"]].set_coords(["lat", "lon"])
    ds_out = ds_out.chunk({"time": 24})
    ds_out["RR_log"] = rr_to_log_xr(ds_out["RR"])
    ds_out["RR"] = ds_out["RR"].astype("float32")

    try:
        ds_out.to_zarr(cfg.local_zarr_path, mode="w", zarr_format=2)
    except TypeError:
        ds_out.to_zarr(cfg.local_zarr_path, mode="w", zarr_version=2)

    print("[INFO] Salvato dataset locale in:", cfg.local_zarr_path)
    return cfg.local_zarr_path


def load_local_dataset(cfg: Config) -> xr.Dataset:
    if not cfg.local_zarr_path.exists():
        print("[INFO] Dataset locale assente, provo a costruirlo dal dataset remoto.")
        prepare_local_dataset_from_remote(cfg)

    return xr.open_zarr(cfg.local_zarr_path, chunks={"time": 24})


class RadarSeqLazy(Dataset):
    def __init__(self, rr_log: xr.DataArray, n_in: int = 6, n_out: int = 6):
        self.rr = rr_log
        self.n_in = n_in
        self.n_out = n_out
        self.T = rr_log.sizes["time"]

    def __len__(self) -> int:
        return self.T - self.n_in - self.n_out

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        block = self.rr.isel(time=slice(idx, idx + self.n_in + self.n_out)).values
        block = np.asarray(block, dtype=np.float32, order="C")

        x = block[:self.n_in]
        y = block[self.n_in:]

        return torch.from_numpy(x).unsqueeze(1), torch.from_numpy(y).unsqueeze(1)


def temporal_split(rr_log: xr.DataArray, cfg: Config) -> Tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    train_raw = rr_log.sel(time=slice(cfg.train_start, cfg.train_end))
    val_raw = rr_log.sel(time=slice(cfg.val_start, cfg.val_end))
    test_raw = rr_log.sel(time=slice(cfg.test_start, cfg.test_end))
    return train_raw, val_raw, test_raw


def make_dataloaders(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    cfg: Config,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    return train_loader, val_loader, test_loader


def run_epoch(
    model: ConvLSTMNowcaster,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    train: bool = True,
    teacher_forcing: float = 0.5,
    print_every: int = 100,
    grad_clip_norm: float = 1.0,
) -> float:
    del print_every

    if train:
        model.train()
    else:
        model.eval()

    total = 0.0
    n = 0

    for batch_idx, (xb, yb) in enumerate(loader):
        xb = xb.to(device)
        yb = yb.to(device)

        if not torch.isfinite(xb).all():
            print("[WARN] NaN/Inf in xb al batch", batch_idx)
            return float("nan")

        if not torch.isfinite(yb).all():
            print("[WARN] NaN/Inf in yb al batch", batch_idx)
            return float("nan")

        if train:
            pred = model(xb, yb=yb, teacher_forcing=teacher_forcing)
            loss = loss_fn(pred, yb)

            if not torch.isfinite(loss):
                print("[WARN] loss non finita, salto batch", batch_idx)
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        else:
            with torch.no_grad():
                pred = model(xb, yb=None, teacher_forcing=0.0)
                loss = loss_fn(pred, yb)

        total += float(loss.item()) * xb.size(0)
        n += xb.size(0)

    return total / max(n, 1)


def train_model(
    model: ConvLSTMNowcaster,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    device: torch.device,
) -> Tuple[Dict[str, list], Path]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    train_losses = []
    val_losses = []
    best_ckpt_path = cfg.checkpoint_dir / "best.pt"

    for epoch in range(1, cfg.epochs + 1):
        tr = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            train=True,
            teacher_forcing=cfg.teacher_forcing,
            print_every=cfg.print_every,
            grad_clip_norm=cfg.grad_clip_norm,
        )

        va = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            train=False,
            teacher_forcing=0.0,
            print_every=cfg.print_every,
            grad_clip_norm=cfg.grad_clip_norm,
        )

        if va < best_val:
            best_val = va
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val": best_val,
                    "config": cfg.__dict__,
                },
                best_ckpt_path,
            )

        train_losses.append(tr)
        val_losses.append(va)
        print(f"[INFO] epoch {epoch}: train={tr:.6f} val={va:.6f}")
        gc.collect()

    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print("[INFO] Loaded best model from epoch", ckpt["epoch"], "best_val", ckpt["best_val"])

    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
    return history, best_ckpt_path