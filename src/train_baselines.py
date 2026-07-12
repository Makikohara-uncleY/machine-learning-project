import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


TARGET = "Global_active_power"
POWER_FEATURES = [
    "Global_active_power",
    "Global_reactive_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "Sub_metering_remainder",
    "Voltage",
    "Global_intensity",
    "minute_records",
]
WEATHER_FEATURES = ["RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]
FEATURES = POWER_FEATURES + WEATHER_FEATURES


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_daily_frame(data_dir: Path) -> pd.DataFrame:
    daily = pd.read_csv(data_dir / "processed" / "household_daily.csv")
    daily["date"] = pd.to_datetime(daily["date"])
    daily["month"] = daily["date"].dt.to_period("M").astype(str)

    weather_path = data_dir / "processed" / "weather_92_2006_2010_relevant.csv"
    weather = pd.read_csv(weather_path)
    weather_monthly = (
        weather.groupby("month", as_index=False)[WEATHER_FEATURES]
        .mean(numeric_only=True)
        .sort_values("month")
    )

    frame = daily.merge(weather_monthly, how="left", on="month")
    for col in WEATHER_FEATURES:
        frame[col] = frame[col].ffill().bfill().fillna(0.0)
    for col in FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame[FEATURES] = frame[FEATURES].interpolate(limit_direction="both").fillna(0.0)
    return frame.sort_values("date").reset_index(drop=True)


def make_windows(values: np.ndarray, input_len: int, horizon: int):
    xs, ys, starts = [], [], []
    target_idx = FEATURES.index(TARGET)
    max_start = len(values) - input_len - horizon + 1
    for start in range(max_start):
        mid = start + input_len
        end = mid + horizon
        xs.append(values[start:mid])
        ys.append(values[mid:end, target_idx])
        starts.append(start)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(starts)


def split_and_scale(x, y, train_ratio: float):
    n_train = int(len(x) * train_ratio)
    x_train, x_test = x[:n_train], x[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    x_mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0, keepdims=True)
    x_std = x_train.reshape(-1, x_train.shape[-1]).std(axis=0, keepdims=True)
    x_std[x_std < 1e-6] = 1.0

    y_mean = float(y_train.mean())
    y_std = float(y_train.std())
    if y_std < 1e-6:
        y_std = 1.0

    x_train = (x_train - x_mean) / x_std
    x_test = (x_test - x_mean) / x_std
    y_train = (y_train - y_mean) / y_std
    y_test_scaled = (y_test - y_mean) / y_std
    return x_train, x_test, y_train, y_test_scaled, y_test, y_mean, y_std


class LSTMForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden_dim: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, horizon),
        )

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, d_model: int = 64, nhead: int = 4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, horizon),
        )

    def forward(self, x):
        z = self.pos(self.input_proj(x))
        z = self.encoder(z)
        return self.head(z[:, -1])


class MovingAverageDecomposition(nn.Module):
    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1)

    def forward(self, x):
        # x: [batch, time, features]. Replicate padding keeps the trend length unchanged.
        left = (self.kernel_size - 1) // 2
        right = self.kernel_size - 1 - left
        x_t = x.transpose(1, 2)
        padded = nn.functional.pad(x_t, (left, right), mode="replicate")
        trend = self.pool(padded).transpose(1, 2)
        residual = x - trend
        return trend, residual


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        padding = dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):
        return self.norm(x + self.net(x))


class DecompositionTCNTransformerForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, d_model: int = 64, nhead: int = 4):
        super().__init__()
        self.decomp = MovingAverageDecomposition(kernel_size=25)
        self.trend_proj = nn.Linear(input_dim, d_model)
        self.residual_proj = nn.Conv1d(input_dim, d_model, kernel_size=1)
        self.tcn = nn.Sequential(
            TemporalBlock(d_model, dilation=1),
            TemporalBlock(d_model, dilation=2),
            TemporalBlock(d_model, dilation=4),
        )
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, horizon),
        )

    def forward(self, x):
        trend, residual = self.decomp(x)
        trend_tokens = self.trend_proj(trend)
        residual_tokens = self.residual_proj(residual.transpose(1, 2))
        residual_tokens = self.tcn(residual_tokens).transpose(1, 2)
        z = self.pos(trend_tokens + residual_tokens)
        z = self.encoder(z)
        return self.head(z[:, -1])


def build_model(name: str, input_dim: int, horizon: int) -> nn.Module:
    if name == "lstm":
        return LSTMForecaster(input_dim, horizon)
    if name == "transformer":
        return TransformerForecaster(input_dim, horizon)
    if name in {"dtt", "decomp_tcn_transformer"}:
        return DecompositionTCNTransformerForecaster(input_dim, horizon)
    raise ValueError(f"unknown model: {name}")


def train_one(model_name, horizon, seed, x, y, args, device):
    set_seed(seed)
    x_train, x_test, y_train, y_test_scaled, y_test, y_mean, y_std = split_and_scale(x, y, args.train_ratio)

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    model = build_model(model_name, x.shape[-1], horizon).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    best_state = None
    best_loss = float("inf")
    for _ in range(args.epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item()) * len(xb)
        epoch_loss = running / len(train_ds)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(x_test).to(device)).cpu().numpy()
    pred = pred_scaled * y_std + y_mean
    mse = float(np.mean((pred - y_test) ** 2))
    mae = float(np.mean(np.abs(pred - y_test)))
    return {
        "model": model_name,
        "horizon": horizon,
        "seed": seed,
        "mse": mse,
        "mae": mae,
        "prediction": pred[-1].tolist(),
        "ground_truth": y_test[-1].tolist(),
    }


def plot_curves(result, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = np.asarray(result["prediction"])
    truth = np.asarray(result["ground_truth"])
    x = np.arange(1, len(pred) + 1)
    plt.figure(figsize=(10, 4.8), dpi=160)
    plt.plot(x, truth, label="Ground Truth", linewidth=1.8)
    plt.plot(x, pred, label="Prediction", linewidth=1.8)
    plt.xlabel("Forecast day")
    plt.ylabel("Daily global active power")
    plt.title(f"{result['model'].upper()} horizon={result['horizon']} days")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--input-len", type=int, default=90)
    parser.add_argument("--horizons", type=int, nargs="+", default=[90, 365])
    parser.add_argument("--models", nargs="+", default=["lstm", "transformer", "dtt"])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "figures").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = load_daily_frame(args.data_dir)
    values = frame[FEATURES].to_numpy(dtype=np.float32)

    all_results = []
    for horizon in args.horizons:
        x, y, starts = make_windows(values, args.input_len, horizon)
        if len(x) < 10:
            raise RuntimeError(f"too few windows for horizon {horizon}: {len(x)}")
        for model_name in args.models:
            for seed in range(args.runs):
                result = train_one(model_name, horizon, seed, x, y, args, device)
                all_results.append(result)
                print(
                    f"{model_name} horizon={horizon} seed={seed} "
                    f"MSE={result['mse']:.4f} MAE={result['mae']:.4f}",
                    flush=True,
                )

    rows = [
        {k: v for k, v in r.items() if k not in {"prediction", "ground_truth"}}
        for r in all_results
    ]
    pd.DataFrame(rows).to_csv(args.out_dir / "metrics_by_run.csv", index=False)
    summary = (
        pd.DataFrame(rows)
        .groupby(["model", "horizon"])
        .agg(mse_mean=("mse", "mean"), mse_std=("mse", "std"), mae_mean=("mae", "mean"), mae_std=("mae", "std"))
        .reset_index()
    )
    summary.to_csv(args.out_dir / "metrics_summary.csv", index=False)

    best_for_plot = {}
    for result in all_results:
        key = (result["model"], result["horizon"])
        if key not in best_for_plot or result["mae"] < best_for_plot[key]["mae"]:
            best_for_plot[key] = result
    for (model_name, horizon), result in best_for_plot.items():
        fig_path = args.out_dir / "figures" / f"{model_name}_horizon_{horizon}.png"
        plot_curves(result, fig_path)

    with open(args.out_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"device={device}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
