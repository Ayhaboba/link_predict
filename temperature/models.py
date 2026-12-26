"""Walk-forward RJTT models, target-space checks and feature-group ablations."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forecast_models import SEED
from temperature.features import ABLATIONS, ALL_FIELDS

LINEAR_MODELS = ("OLS", "RidgeCV", "Lasso", "ElasticNet")
BOOST_MODELS = ("XGBoost", "CatBoost")
ABLATION_MODELS = ("RidgeCV", "XGBoost", "CatBoost")


def training_mask(frame: pd.DataFrame, origin: pd.Timestamp) -> pd.Series:
    return frame["target_date"].le(origin) & frame["actual_tmax"].notna()


def _xy(frame: pd.DataFrame, fields, target_space: str):
    target = frame["actual_tmax"] if target_space == "tmax" else frame["actual_anomaly"]
    return frame.loc[:, list(fields)], target


def fit_linear(name: str, x, y):
    if name == "OLS":
        model = make_pipeline(StandardScaler(), LinearRegression())
    elif name == "RidgeCV":
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)))
    elif name == "Lasso":
        model = make_pipeline(StandardScaler(), Lasso(alpha=0.01, max_iter=5000, random_state=SEED))
    elif name == "ElasticNet":
        model = make_pipeline(StandardScaler(), ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=SEED))
    else:
        raise ValueError(name)
    model.fit(x, y)
    return model


def fit_boost(name: str, x, y):
    if name == "XGBoost":
        from xgboost import XGBRegressor

        model = XGBRegressor(
            max_depth=2, n_estimators=80, learning_rate=0.035, n_jobs=1,
            tree_method="hist", random_state=SEED,
        )
    else:
        from catboost import CatBoostRegressor

        model = CatBoostRegressor(
            depth=3, iterations=100, learning_rate=0.035, thread_count=1,
            random_seed=SEED, verbose=False, allow_writing_files=False,
        )
    model.fit(x, y)
    return model


def reconstruct(frame: pd.DataFrame, raw_pred: np.ndarray, target_space: str) -> np.ndarray:
    if target_space == "tmax":
        return raw_pred
    return frame["clim_tmax_h"].to_numpy() + raw_pred


def baseline_predictions(frame: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "persistence": frame["tmax"],
        "climatology": frame["clim_tmax_h"],
        "anomaly_persistence": frame["clim_tmax_h"] + frame["tmax_anomaly"],
        "kalman": frame["clim_tmax_h"] + frame["kalman_level"] + frame["horizon"] * frame["kalman_velocity"],
    }


def walk_forward_model(
    frame: pd.DataFrame,
    test_index: pd.DatetimeIndex,
    *,
    model_name: str,
    fields,
    target_space: str,
    refit_every: str = "Q",
) -> pd.Series:
    predictions = pd.Series(np.nan, index=test_index, name="predicted_tmax")
    fitted = None
    current_period = None
    usable = frame.dropna(subset=list(fields) + ["actual_tmax", "clim_tmax_h"])
    for origin in test_index:
        period = origin.to_period(refit_every)
        if fitted is None or period != current_period:
            train = usable.loc[training_mask(usable, origin)]
            if len(train) < 80:
                continue
            x, y = _xy(train, fields, target_space)
            if model_name in LINEAR_MODELS:
                fitted = fit_linear(model_name, x, y)
            else:
                fitted = fit_boost(model_name, x, y)
            current_period = period
        row = frame.loc[[origin], list(fields)]
        if row.isna().any().any() or fitted is None:
            continue
        raw = float(fitted.predict(row)[0])
        predictions.loc[origin] = reconstruct(frame.loc[[origin]], np.array([raw]), target_space)[0]
    return predictions


def walk_forward_xlstm(frame: pd.DataFrame, test_index: pd.DatetimeIndex, fields, target_space: str) -> pd.Series:
    import torch
    from torch import nn
    from third_party.xlstm_mixer.models.xlstm_mixer import xLSTMMixer

    predictions = pd.Series(np.nan, index=test_index)
    lookback = 14
    usable = frame.dropna(subset=list(fields) + ["actual_tmax", "clim_tmax_h"])
    values = usable[list(fields)].to_numpy(dtype=np.float32)
    target = (usable["actual_tmax"] if target_space == "tmax" else usable["actual_anomaly"]).to_numpy(dtype=np.float32)
    index = usable.index
    fitted = None
    current_period = None
    mean = scale = y_mean = y_scale = None

    def make_windows(end_positions):
        xs, ys = [], []
        for pos in end_positions:
            if pos < lookback - 1:
                continue
            xs.append(values[pos - lookback + 1:pos + 1])
            ys.append(target[pos])
        if not xs:
            return None, None
        return np.stack(xs), np.asarray(ys)

    for origin in test_index:
        period = origin.to_period("Q")
        if fitted is None or period != current_period:
            train_origins = usable.index[training_mask(usable, origin)]
            positions = [usable.index.get_loc(date) for date in train_origins]
            x, y = make_windows(positions)
            if x is None or len(x) < 80:
                continue
            torch.manual_seed(SEED)
            mean = x.mean(axis=(0, 1))
            scale = np.maximum(x.std(axis=(0, 1)), 1e-6)
            y_mean = float(y.mean())
            y_scale = max(float(y.std()), 1e-6)
            model = xLSTMMixer(
                pred_len=1, seq_len=lookback, enc_in=x.shape[-1],
                xlstm_embedding_dim=16, xlstm_num_heads=4, num_mem_tokens=1,
            )
            readout = nn.Linear(x.shape[-1], 1)
            optimizer = torch.optim.Adam(list(model.parameters()) + list(readout.parameters()), lr=0.01)
            tensor_x = torch.tensor((x - mean) / scale)
            tensor_y = torch.tensor((y - y_mean) / y_scale)
            model.train()
            for _ in range(6):
                optimizer.zero_grad()
                forecast = model.forecast(tensor_x, None)[:, 0, :]
                loss = nn.functional.mse_loss(readout(forecast).squeeze(-1), tensor_y)
                loss.backward()
                optimizer.step()
            fitted = (model, readout)
            current_period = period
        if origin not in usable.index or fitted is None:
            continue
        pos = usable.index.get_loc(origin)
        x, _ = make_windows([pos])
        if x is None:
            continue
        model, readout = fitted
        model.eval()
        with torch.inference_mode():
            forecast = model.forecast(torch.tensor((x - mean) / scale), None)[:, 0, :]
            raw = float(readout(forecast).squeeze() * y_scale + y_mean)
        predictions.loc[origin] = reconstruct(frame.loc[[origin]], np.array([raw]), target_space)[0]
    return predictions
