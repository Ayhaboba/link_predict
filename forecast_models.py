"""Small, fixed model grids. Input variants share the chosen parameters."""
import numpy as np

MODEL_GRIDS = {
    "XGBoost": ({"max_depth": 2, "n_estimators": 80}, {"max_depth": 4, "n_estimators": 160}),
    "CatBoost": ({"depth": 3, "iterations": 100}, {"depth": 5, "iterations": 200}),
    "Ridge": ({"alpha": 10.0}, {"alpha": 100.0}),
    "Random Forest": ({"min_samples_leaf": 15}, {"min_samples_leaf": 40}),
    "LSTM": ({"width": 16, "epochs": 10}, {"width": 32, "epochs": 20}),
    "xLSTM-Mixer": ({"width": 16, "epochs": 10}, {"width": 32, "epochs": 20}),
}
SEED = 419


def _fit_sequence(name, params, x_train, y_train, x_test):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    width = params["width"]
    _, lookback, channels = x_train.shape
    if name == "xLSTM-Mixer":
        from third_party.xlstm_mixer.models.xlstm_mixer import xLSTMMixer

        model = xLSTMMixer(pred_len=1, seq_len=lookback, enc_in=channels,
                          xlstm_embedding_dim=width, xlstm_num_heads=4,
                          num_mem_tokens=1)
        # LINK is the last token. Only that output contributes to training.
        def prediction(batch):
            return model.forecast(batch, None)[:, 0, -1]
    else:
        model = nn.ModuleDict({"lstm": nn.LSTM(channels, width, batch_first=True),
                               "readout": nn.Linear(width, 1)})

        def prediction(batch):
            _, (hidden, _) = model["lstm"](batch)
            return model["readout"](hidden[-1]).squeeze(-1)

    mean = x_train.mean(axis=(0, 1))
    scale = np.maximum(x_train.std(axis=(0, 1)), 1e-8)
    y_mean = y_train.mean()
    y_scale = max(y_train.std(), 1e-8)
    x = torch.tensor((x_train - mean) / scale, dtype=torch.float32)
    y = torch.tensor((y_train - y_mean) / y_scale, dtype=torch.float32)
    future = torch.tensor((x_test - mean) / scale, dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    generator = torch.Generator().manual_seed(SEED)
    model.train()
    for _ in range(params["epochs"]):
        for indices in torch.randperm(len(x), generator=generator).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(prediction(x[indices]), y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        forecasts = [prediction(block).numpy() for block in future.split(256)]
    return np.concatenate(forecasts).astype(np.float64) * y_scale + y_mean


def sequence_with_regime(values, regime):
    # Add only the current value. Broadcasting a constant across time would
    # erase it when xLSTM-Mixer applies per-window instance normalization.
    current = np.zeros((*values.shape[:2], 1), dtype=values.dtype)
    current[:, -1, 0] = regime
    # The causal mixer must see the regime before the LINK output channel.
    return np.concatenate([current, values], axis=2)


def append_garch_feature(values, garch_vol):
    """Append a causal GARCH volatility column to a 2-D or 3-D feature block."""
    vol = np.asarray(garch_vol, dtype=float).reshape(len(values), 1)
    if values.ndim == 3:
        extra = np.zeros((values.shape[0], values.shape[1], 1), dtype=values.dtype)
        extra[:, -1, 0] = vol[:, 0]
        return np.concatenate([values, extra], axis=2)
    return np.column_stack([np.asarray(values).reshape(len(values), -1), vol])


def fit_predict(name, params, x_train, y_train, x_test, *, regimes=None, garch=None):
    if garch is not None:
        x_train = append_garch_feature(x_train, garch[0])
        x_test = append_garch_feature(x_test, garch[1])
        if x_train.ndim == 2 and name in ("LSTM", "xLSTM-Mixer"):
            raise ValueError("Sequence models need a 3-D tensor before GARCH attachment")
    if name in ("LSTM", "xLSTM-Mixer"):
        if regimes is not None:
            x_train = sequence_with_regime(x_train, regimes[0])
            x_test = sequence_with_regime(x_test, regimes[1])
        return _fit_sequence(name, params, x_train, y_train, x_test)
    if name == "XGBoost":
        from xgboost import XGBRegressor

        model = XGBRegressor(**params, learning_rate=0.035, n_jobs=1,
                             tree_method="hist", random_state=SEED)
    elif name == "CatBoost":
        from catboost import CatBoostRegressor

        model = CatBoostRegressor(**params, learning_rate=0.035, thread_count=1,
                                  random_seed=SEED, verbose=False, allow_writing_files=False)
    elif name == "Random Forest":
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(**params, n_estimators=100, max_features=0.7,
                                      n_jobs=1, random_state=SEED)
    elif name == "Ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(StandardScaler(), Ridge(**params))
    else:
        raise ValueError(f"Unknown model: {name}")
    x_train = x_train.reshape(len(x_train), -1)
    x_test = x_test.reshape(len(x_test), -1)
    if regimes is not None:
        x_train = np.column_stack([x_train, regimes[0]])
        x_test = np.column_stack([x_test, regimes[1]])
    model.fit(x_train, y_train)
    return model.predict(x_test)
