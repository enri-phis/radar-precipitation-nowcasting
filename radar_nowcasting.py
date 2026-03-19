
from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import xarray as xr
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# CONFIG
# =============================================================================

@dataclass
class Config:
    # ---------------- Paths ----------------
    project_dir: Path = Path(".")
    local_zarr_path: Path = Path("data/lombardia2024_coarsen2.zarr")
    output_dir: Path = Path("outputs/radar_nowcasting")
    checkpoint_dir: Path = Path("outputs/radar_nowcasting/checkpoints")
    metrics_path: Path = Path("outputs/radar_nowcasting/metrics.json")
    loss_curve_path: Path = Path("outputs/radar_nowcasting/loss_curve.png")
    example_dir: Path = Path("outputs/radar_nowcasting/example_forecast")

    # ---------------- Remote dataset ----------------
    arco_username_env: str = "ARCO_USERNAME"
    arco_access_key_env: str = "ARCO_ACCESS_KEY"
    remote_dataset_base: str = "api.arcodatahub.com/S3/italian-radar-dpc-sri.zarr"

    # ---------------- Spatial / temporal extraction ----------------
    start: str = "2024-04-01"
    end: str = "2024-07-01"
    lat_min: float = 44.6
    lat_max: float = 46.7
    lon_min: float = 8.4
    lon_max: float = 11.5
    coarsen_factor: int = 2

    # ---------------- Sequence setup ----------------
    n_in: int = 6
    n_out: int = 6

    # ---------------- Temporal split ----------------
    train_start: str = "2024-04-01"
    train_end: str = "2024-06-01"
    val_start: str = "2024-06-01"
    val_end: str = "2024-06-15"
    test_start: str = "2024-06-15"
    test_end: str = "2024-06-30"

    # ---------------- Training ----------------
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

    # ---------------- Evaluation ----------------
    rain_thresh_mm: float = 0.1

    # ---------------- Example plot ----------------
    example_seq_idx: int = 2654


# =============================================================================
# UTILITIES
# =============================================================================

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

    da_log = xr.apply_ufunc(
        np.log1p,
        da,
        dask="parallelized",
        output_dtypes=[np.float32],
    )
    return da_log


def log_to_rr_torch(x_log: torch.Tensor) -> torch.Tensor:
    return torch.expm1(torch.clamp(x_log, min=0.0))


def fmt_dt(dt64: np.datetime64) -> str:
    return np.datetime_as_string(dt64, unit="m")


def fmt_rel(dt64: np.datetime64, t0: np.datetime64) -> str:
    dm = int((dt64 - t0) / np.timedelta64(1, "m"))
    return f"+{dm} min" if dm >= 0 else f"{dm} min"


# =============================================================================
# DATA PREPARATION
# =============================================================================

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
        boundary="trim"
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

    ds_small = xr.open_zarr(cfg.local_zarr_path, chunks={"time": 24})

    return ds_small


# =============================================================================
# PYTORCH DATASET
# =============================================================================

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

        x = torch.from_numpy(x).unsqueeze(1)  # (n_in, 1, H, W)
        y = torch.from_numpy(y).unsqueeze(1)  # (n_out, 1, H, W)

        return x, y


def temporal_split(rr_log: xr.DataArray, cfg: Config) -> Tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    train_raw = rr_log.sel(time=slice(cfg.train_start, cfg.train_end))
    val_raw = rr_log.sel(time=slice(cfg.val_start, cfg.val_end))
    test_raw = rr_log.sel(time=slice(cfg.test_start, cfg.test_end))
    return train_raw, val_raw, test_raw


def make_dataloaders(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    cfg: Config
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


# =============================================================================
# MODEL
# =============================================================================

class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, k: int = 3):
        super().__init__()
        p = k // 2
        self.hid_ch = hid_ch
        self.conv = nn.Conv2d(
            in_ch + hid_ch,
            4 * hid_ch,
            kernel_size=k,
            padding=p,
        )

    def forward(self, x: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]):
        h, c = state
        z = torch.cat([x, h], dim=1)
        gates = self.conv(z)

        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c = f * c + i * g
        h = o * torch.tanh(c)

        return h, (h, c)

    def init_state(self, b: int, h: int, w: int, device: torch.device):
        h0 = torch.zeros(b, self.hid_ch, h, w, device=device)
        c0 = torch.zeros(b, self.hid_ch, h, w, device=device)
        return h0, c0


class ConvLSTMNowcaster(nn.Module):
    def __init__(self, in_ch: int = 1, hidden_channels: int = 8, kernel_size: int = 3, n_out: int = 6):
        super().__init__()
        self.n_out = n_out
        self.cell = ConvLSTMCell(in_ch=in_ch, hid_ch=hidden_channels, k=kernel_size)
        self.head = nn.Conv2d(in_channels=hidden_channels, out_channels=1, kernel_size=1)

    def forward(
        self,
        xb: torch.Tensor,
        yb: Optional[torch.Tensor] = None,
        teacher_forcing: float = 0.0
    ) -> torch.Tensor:
        b, t, c, h, w = xb.shape
        state = self.cell.init_state(b, h, w, xb.device)

        # Encoder
        for step in range(t):
            hidden, state = self.cell(xb[:, step], state)

        # Decoder autoregressivo
        preds = []
        prev = xb[:, -1]

        for step in range(self.n_out):
            hidden, state = self.cell(prev, state)
            y_pred = self.head(hidden)
            preds.append(y_pred)

            if (yb is not None) and (torch.rand((), device=xb.device) < teacher_forcing):
                prev = yb[:, step].detach()
            else:
                prev = y_pred.detach()

        return torch.stack(preds, dim=1)


# =============================================================================
# TRAINING
# =============================================================================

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


# =============================================================================
# EVALUATION - MODEL
# =============================================================================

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

            mse = torch.mean((pred - yb) ** 2).item()
            mae = torch.mean(torch.abs(pred - yb)).item()

            mse_sum += mse * xb.size(0)
            mae_sum += mae * xb.size(0)
            n += xb.size(0)

    return mse_sum / max(n, 1), mae_sum / max(n, 1)


def eval_mae_mm_all(model: ConvLSTMNowcaster, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    mae_sum, n = 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred_log = model(xb, yb=None, teacher_forcing=0.0)

            pred_mm = log_to_rr_torch(pred_log)
            yb_mm = log_to_rr_torch(yb)

            mae = torch.mean(torch.abs(pred_mm - yb_mm)).item()
            mae_sum += mae * xb.size(0)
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

            pred_log = model(xb, yb=None, teacher_forcing=0.0)
            pred_mm = log_to_rr_torch(pred_log)
            yb_mm = log_to_rr_torch(yb)

            mask = yb_mm > rain_thresh_mm
            if mask.sum() == 0:
                continue

            diff = pred_mm[mask] - yb_mm[mask]
            mse_sum += torch.sum(diff ** 2).item()
            mae_sum += torch.sum(torch.abs(diff)).item()
            n_pix += mask.sum().item()

    return mse_sum / max(n_pix, 1), mae_sum / max(n_pix, 1)


# =============================================================================
# EVALUATION - PERSISTENCE BASELINE
# =============================================================================

def persistence_pred_log(xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
    last = xb[:, -1:]  # (B,1,C,H,W)
    return last.repeat(1, yb.size(1), 1, 1, 1)


def eval_persistence_mse_mae_log_all(loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    mse_sum, mae_sum, n = 0.0, 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred = persistence_pred_log(xb, yb)

            mse = torch.mean((pred - yb) ** 2).item()
            mae = torch.mean(torch.abs(pred - yb)).item()

            mse_sum += mse * xb.size(0)
            mae_sum += mae * xb.size(0)
            n += xb.size(0)

    return mse_sum / max(n, 1), mae_sum / max(n, 1)


def eval_persistence_mae_mm_all(loader: DataLoader, device: torch.device) -> float:
    mae_sum, n = 0.0, 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            pred_log = persistence_pred_log(xb, yb)
            pred_mm = log_to_rr_torch(pred_log)
            yb_mm = log_to_rr_torch(yb)

            mae = torch.mean(torch.abs(pred_mm - yb_mm)).item()
            mae_sum += mae * xb.size(0)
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

            pred_log = persistence_pred_log(xb, yb)
            pred_mm = log_to_rr_torch(pred_log)
            yb_mm = log_to_rr_torch(yb)

            mask = yb_mm > rain_thresh_mm
            if mask.sum() == 0:
                continue

            diff = pred_mm[mask] - yb_mm[mask]
            mse_sum += torch.sum(diff ** 2).item()
            mae_sum += torch.sum(torch.abs(diff)).item()
            n_pix += mask.sum().item()

    return mse_sum / max(n_pix, 1), mae_sum / max(n_pix, 1)


# =============================================================================
# PLOTS / OUTPUTS
# =============================================================================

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
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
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
    test_raw: xr.DataArray,
    ds_small: xr.Dataset,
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
        float(lat2d.min()), float(lat2d.max())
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

    for k in range(n_out):
        gt = gt_all[k]
        pr = pr_all[k]
        tk = times_out[k]

        title_gt = f"OBS {fmt_dt(tk)} ({fmt_rel(tk, t0_time)})"
        title_pr = f"PRED {fmt_dt(tk)} ({fmt_rel(tk, t0_time)})"

        fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        im0 = plot_latlon_imshow(ax[0], gt, title_gt, extent, vmin, vmax)
        im1 = plot_latlon_imshow(ax[1], pr, title_pr, extent, vmin, vmax)

        cbar = fig.colorbar(im1, ax=ax.ravel().tolist(), shrink=0.95)
        cbar.set_label("mm/h")

        out_png = cfg.example_dir / f"forecast_t{k+1:02d}.png"
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)

        frames.append(imageio.imread(out_png))

    gif_path = cfg.example_dir / "forecast.gif"
    imageio.mimsave(gif_path, frames, duration=6)

    print("[INFO] Immagini salvate in:", cfg.example_dir.resolve())
    print("[INFO] GIF salvata in:", gif_path.resolve())


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    cfg = Config()
    ensure_dirs(cfg)
    device = get_device(cfg)
    print("[INFO] Device:", device)

    ds_small = load_local_dataset(cfg)
    rr_log = ds_small["RR_log"]

    # dataset temporali
    train_raw, val_raw, test_raw = temporal_split(rr_log, cfg)

    train_ds = RadarSeqLazy(train_raw, n_in=cfg.n_in, n_out=cfg.n_out)
    val_ds = RadarSeqLazy(val_raw, n_in=cfg.n_in, n_out=cfg.n_out)
    test_ds = RadarSeqLazy(test_raw, n_in=cfg.n_in, n_out=cfg.n_out)

    print("[INFO] train len:", len(train_ds))
    print("[INFO] val len:", len(val_ds))
    print("[INFO] test len:", len(test_ds))

    train_loader, val_loader, test_loader = make_dataloaders(train_ds, val_ds, test_ds, cfg)

    # modello
    model = ConvLSTMNowcaster(
        in_ch=1,
        hidden_channels=cfg.hidden_channels,
        kernel_size=cfg.kernel_size,
        n_out=cfg.n_out,
    ).to(device)

    # training
    history, best_ckpt_path = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
    )

    save_loss_curve(history["train_losses"], history["val_losses"], cfg.loss_curve_path)

    # evaluation model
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

    # evaluation persistence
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

    # example forecast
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
