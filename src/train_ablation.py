import argparse
import json
import math
import os
import random
from dataclasses import dataclass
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
POWER_DIM = len(POWER_FEATURES)
WEATHER_DIM = len(WEATHER_FEATURES)
TOTAL_DIM = len(FEATURES)

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplcache").resolve()))


@dataclass(frozen=True)
class ExperimentConfig:
    model: str
    token_dim: int
    decode_mode: str
    horizon: int
    seed: int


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


def make_windows(frame: pd.DataFrame, input_len: int, horizon: int):
    values = frame[FEATURES].to_numpy(dtype=np.float32)
    xs, future_tokens, future_weather, future_power, starts = [], [], [], [], []
    max_start = len(values) - input_len - horizon + 1
    for start in range(max_start):
        mid = start + input_len
        end = mid + horizon
        hist = values[start:mid]
        fut = values[mid:end]
        xs.append(hist)
        future_tokens.append(fut)
        future_power.append(fut[:, :POWER_DIM])
        future_weather.append(fut[:, POWER_DIM:])
        starts.append(start)
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(future_tokens, dtype=np.float32),
        np.asarray(future_weather, dtype=np.float32),
        np.asarray(future_power, dtype=np.float32),
        np.asarray(starts, dtype=np.int64),
    )


def split_and_scale(x_hist, x_future, y_power, train_ratio: float):
    n_train = int(len(x_hist) * train_ratio)
    x_hist_train, x_hist_test = x_hist[:n_train], x_hist[n_train:]
    x_future_train, x_future_test = x_future[:n_train], x_future[n_train:]
    y_train, y_test = y_power[:n_train], y_power[n_train:]

    x_mean = x_hist_train.reshape(-1, x_hist_train.shape[-1]).mean(axis=0, keepdims=True)
    x_std = x_hist_train.reshape(-1, x_hist_train.shape[-1]).std(axis=0, keepdims=True)
    x_std[x_std < 1e-6] = 1.0

    y_mean = y_train.reshape(-1, y_train.shape[-1]).mean(axis=0, keepdims=True)
    y_std = y_train.reshape(-1, y_train.shape[-1]).std(axis=0, keepdims=True)
    y_std[y_std < 1e-6] = 1.0

    def scale_x(arr):
        return (arr - x_mean) / x_std

    def scale_y(arr):
        return (arr - y_mean) / y_std

    x_hist_train = scale_x(x_hist_train)
    x_hist_test = scale_x(x_hist_test)
    x_future_train = scale_x(x_future_train)
    x_future_test = scale_x(x_future_test)
    y_train = scale_y(y_train)
    y_test_scaled = scale_y(y_test)

    return (
        x_hist_train,
        x_hist_test,
        x_future_train,
        x_future_test,
        y_train,
        y_test_scaled,
        y_test,
        x_mean,
        x_std,
        y_mean,
        y_std,
    )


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


class LSTMEncoder(nn.Module):
    def __init__(self, input_dim: int, token_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, token_dim, num_layers=1, batch_first=True)

    def forward(self, x):
        seq, (h, _) = self.lstm(x)
        last = h[-1]
        pooled = seq.mean(dim=1)
        return seq, last, pooled


class TransformerEncoder(nn.Module):
    def __init__(self, input_dim: int, token_dim: int):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, token_dim)
        self.pos = PositionalEncoding(token_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=4,
            dim_feedforward=token_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, x):
        seq = self.encoder(self.pos(self.input_proj(x)))
        last = seq[:, -1]
        pooled = seq.mean(dim=1)
        return seq, last, pooled


class MovingAverageDecomposition(nn.Module):
    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.kernel_size = kernel_size
        self.pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1)

    def forward(self, x):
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
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):
        return self.norm(x + self.net(x))


class DTTEncoder(nn.Module):
    def __init__(self, input_dim: int, token_dim: int):
        super().__init__()
        self.decomp = MovingAverageDecomposition(kernel_size=25)
        self.trend_proj = nn.Linear(input_dim, token_dim)
        self.residual_proj = nn.Conv1d(input_dim, token_dim, kernel_size=1)
        self.tcn = nn.Sequential(
            TemporalBlock(token_dim, dilation=1),
            TemporalBlock(token_dim, dilation=2),
            TemporalBlock(token_dim, dilation=4),
        )
        self.pos = PositionalEncoding(token_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=4,
            dim_feedforward=token_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, x):
        trend, residual = self.decomp(x)
        trend_tokens = self.trend_proj(trend)
        residual_tokens = self.residual_proj(residual.transpose(1, 2))
        residual_tokens = self.tcn(residual_tokens).transpose(1, 2)
        seq = self.encoder(self.pos(trend_tokens + residual_tokens))
        last = seq[:, -1]
        pooled = seq.mean(dim=1)
        return seq, last, pooled


class DirectHead(nn.Module):
    def __init__(self, token_dim: int, horizon: int):
        super().__init__()
        self.horizon = horizon
        self.out_dim = POWER_DIM
        self.net = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, horizon * self.out_dim),
        )

    def forward(self, context):
        out = self.net(context)
        return out.view(out.size(0), self.horizon, self.out_dim)


class AutoregressiveDecoder(nn.Module):
    def __init__(self, token_dim: int, horizon: int):
        super().__init__()
        self.horizon = horizon
        self.token_dim = token_dim
        self.cell = nn.LSTMCell(token_dim, token_dim)
        self.context_proj = nn.Linear(token_dim, token_dim * 2)
        self.step_proj = nn.Sequential(
            nn.Linear(token_dim + POWER_DIM + WEATHER_DIM, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
        )
        self.out = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, POWER_DIM),
        )

    def forward(self, context, last_power, future_weather, future_power=None, teacher_forcing: bool = False):
        batch = context.size(0)
        h0, c0 = self.context_proj(context).chunk(2, dim=-1)
        h, c = torch.tanh(h0), torch.tanh(c0)
        prev_power = last_power
        outputs = []
        for t in range(self.horizon):
            step_input = torch.cat([prev_power, future_weather[:, t], context], dim=-1)
            step_hidden = self.step_proj(step_input)
            h, c = self.cell(step_hidden, (h, c))
            pred = self.out(h)
            outputs.append(pred)
            if teacher_forcing and future_power is not None:
                prev_power = future_power[:, t]
            else:
                prev_power = pred
        return torch.stack(outputs, dim=1)


class ForecastModel(nn.Module):
    def __init__(self, model_name: str, input_dim: int, token_dim: int, horizon: int, decode_mode: str):
        super().__init__()
        self.model_name = model_name
        self.decode_mode = decode_mode
        self.horizon = horizon
        self.token_dim = token_dim
        if model_name == "lstm":
            self.encoder = LSTMEncoder(input_dim, token_dim)
        elif model_name == "transformer":
            self.encoder = TransformerEncoder(input_dim, token_dim)
        elif model_name == "dtt":
            self.encoder = DTTEncoder(input_dim, token_dim)
        else:
            raise ValueError(f"unknown model: {model_name}")

        if decode_mode in {"last", "pool"}:
            self.head = DirectHead(token_dim, horizon)
        elif decode_mode == "ar":
            self.decoder = AutoregressiveDecoder(token_dim, horizon)
        else:
            raise ValueError(f"unknown decode mode: {decode_mode}")

    def encode(self, x):
        seq, last, pooled = self.encoder(x)
        if self.decode_mode == "pool":
            context = pooled
        else:
            context = last
        return seq, context

    def forward(self, x, future_weather=None, future_power=None, teacher_forcing: bool = False):
        _, context = self.encode(x)
        if self.decode_mode in {"last", "pool"}:
            return self.head(context)
        last_power = x[:, -1, :POWER_DIM]
        if future_weather is None:
            raise ValueError("future_weather is required for autoregressive decoding")
        return self.decoder(
            context=context,
            last_power=last_power,
            future_weather=future_weather,
            future_power=future_power,
            teacher_forcing=teacher_forcing,
        )


def invert_power(power_scaled, mean, std):
    return power_scaled * std + mean


def run_one(config: ExperimentConfig, args, device):
    set_seed(config.seed)
    frame = load_daily_frame(args.data_dir)
    x_hist, x_future, future_weather, future_power, starts = make_windows(frame, args.input_len, config.horizon)
    (
        x_hist_train,
        x_hist_test,
        x_future_train,
        x_future_test,
        y_train,
        y_test_scaled,
        y_test,
        x_mean,
        x_std,
        y_mean,
        y_std,
    ) = split_and_scale(x_hist, x_future, future_power, args.train_ratio)

    future_weather_train = x_future_train[:, :, POWER_DIM:]
    future_weather_test = x_future_test[:, :, POWER_DIM:]

    train_ds = TensorDataset(
        torch.from_numpy(x_hist_train),
        torch.from_numpy(future_weather_train),
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    model = ForecastModel(
        model_name=config.model,
        input_dim=TOTAL_DIM,
        token_dim=config.token_dim,
        horizon=config.horizon,
        decode_mode=config.decode_mode,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    best_state = None
    best_loss = float("inf")
    for _ in range(args.epochs):
        model.train()
        running = 0.0
        for xb, weatherb, yb in train_loader:
            xb = xb.to(device)
            weatherb = weatherb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            if config.decode_mode == "ar":
                pred = model(xb, future_weather=weatherb, future_power=yb, teacher_forcing=True)
            else:
                pred = model(xb)
            loss = loss_fn(pred, yb)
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
        x_test_tensor = torch.from_numpy(x_hist_test).to(device)
        future_weather_tensor = torch.from_numpy(future_weather_test).to(device)
        if config.decode_mode == "ar":
            pred_scaled = model(x_test_tensor, future_weather=future_weather_tensor, teacher_forcing=False).cpu().numpy()
        else:
            pred_scaled = model(x_test_tensor).cpu().numpy()

    pred = invert_power(pred_scaled, y_mean, y_std)
    truth = y_test
    pred_active = pred[:, :, 0]
    truth_active = truth[:, :, 0]
    mse = float(np.mean((pred_active - truth_active) ** 2))
    mae = float(np.mean(np.abs(pred_active - truth_active)))

    token_mse = float(np.mean((pred - truth) ** 2))
    token_mae = float(np.mean(np.abs(pred - truth)))

    return {
        "model": config.model,
        "token_dim": config.token_dim,
        "decode_mode": config.decode_mode,
        "horizon": config.horizon,
        "seed": config.seed,
        "mse": mse,
        "mae": mae,
        "token_mse": token_mse,
        "token_mae": token_mae,
        "prediction": pred_active[-1].tolist(),
        "ground_truth": truth_active[-1].tolist(),
        "prediction_token": pred[-1].tolist(),
        "ground_truth_token": truth[-1].tolist(),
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
    plt.title(
        f"{result['model'].upper()} token={result['token_dim']} "
        f"decode={result['decode_mode']} horizon={result['horizon']}"
    )
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def build_configs(models, token_dims, decode_modes, horizons, runs):
    for model in models:
        for token_dim in token_dims:
            for decode_mode in decode_modes:
                for horizon in horizons:
                    for seed in range(runs):
                        yield ExperimentConfig(
                            model=model,
                            token_dim=token_dim,
                            decode_mode=decode_mode,
                            horizon=horizon,
                            seed=seed,
                        )


def save_outputs(all_results, out_dir: Path):
    rows = [
        {k: v for k, v in r.items() if k not in {"prediction", "ground_truth", "prediction_token", "ground_truth_token"}}
        for r in all_results
    ]
    pd.DataFrame(rows).to_csv(out_dir / "metrics_by_run.csv", index=False)

    if rows:
        summary = (
            pd.DataFrame(rows)
            .groupby(["model", "token_dim", "decode_mode", "horizon"])
            .agg(
                mse_mean=("mse", "mean"),
                mse_std=("mse", "std"),
                mae_mean=("mae", "mean"),
                mae_std=("mae", "std"),
                token_mse_mean=("token_mse", "mean"),
                token_mse_std=("token_mse", "std"),
                token_mae_mean=("token_mae", "mean"),
                token_mae_std=("token_mae", "std"),
            )
            .reset_index()
            .sort_values(["model", "horizon", "token_dim", "decode_mode"])
        )
    else:
        summary = pd.DataFrame()
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)

    best_for_plot = {}
    for result in all_results:
        key = (result["model"], result["token_dim"], result["decode_mode"], result["horizon"])
        if key not in best_for_plot or result["mae"] < best_for_plot[key]["mae"]:
            best_for_plot[key] = result
    for (model, token_dim, decode_mode, horizon), result in best_for_plot.items():
        fig_path = out_dir / "figures" / f"{model}_td{token_dim}_{decode_mode}_h{horizon}.png"
        plot_curves(result, fig_path)

    with open(out_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_ablation"))
    parser.add_argument("--input-len", type=int, default=90)
    parser.add_argument("--horizons", type=int, nargs="+", default=[90, 365])
    parser.add_argument("--models", nargs="+", default=["lstm", "transformer", "dtt"])
    parser.add_argument("--token-dims", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--decode-modes", nargs="+", default=["last", "pool", "ar"])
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
    print(f"device={device}")

    all_results = []
    for config in build_configs(args.models, args.token_dims, args.decode_modes, args.horizons, args.runs):
        result = run_one(config, args, device)
        all_results.append(result)
        save_outputs(all_results, args.out_dir)
        print(
            f"{config.model} token={config.token_dim} decode={config.decode_mode} "
            f"horizon={config.horizon} seed={config.seed} "
            f"MSE={result['mse']:.4f} MAE={result['mae']:.4f}",
            flush=True,
        )
    summary = save_outputs(all_results, args.out_dir)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
