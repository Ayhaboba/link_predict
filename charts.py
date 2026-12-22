"""Generate an interactive report and a compact image of the paired effect."""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from forecast_models import MODEL_GRIDS

LINK = "#147d83"
BTC = "#7554b6"
ZERO = "#64748b"
ACTUAL = "#111827"
LABELS = {"mae_link_bps": "LINK", "mae_link_btc_bps": "LINK + BTC", "mae_zero_bps": "Нулевой прогноз"}


def _layout(fig, height, legend=True):
    fig.update_layout(
        template="plotly_white", height=height, showlegend=legend,
        margin=dict(l=65, r=24, t=54, b=49),
        font=dict(family="system-ui, sans-serif", size=13, color="#26344a"),
        legend=dict(orientation="h", x=0, y=1.09),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e8edf4")


def _mae_trace(rows, field, name, color, legend=True, dash=None):
    labels = [[quarter, n, " · неполный" if partial else ""]
              for quarter, n, partial in zip(rows.quarter, rows.n, rows.partial_quarter)]
    return go.Scatter(x=rows.quarter_date, y=rows[field],
                      mode="lines+markers", name=name, legendgroup=name, showlegend=legend,
                      line=dict(color=color, width=2, dash=dash), marker=dict(size=5),
                      customdata=labels,
                      hovertemplate="%{customdata[0]}%{customdata[2]}<br>%{y:.2f} б.п."
                                    "<br>Дней %{customdata[1]}<extra>%{fullData.name}</extra>")


def _models_grid(metrics, delta=False):
    names = list(MODEL_GRIDS)
    titles = [name if name in set(metrics.model) else f"{name} · расчёт отсутствует" for name in names]
    fig = make_subplots(rows=3, cols=2, subplot_titles=titles,
                        shared_xaxes=True, shared_yaxes="all",
                        horizontal_spacing=0.08, vertical_spacing=0.115)
    for position, name in enumerate(names):
        rows = metrics.loc[metrics.model.eq(name)]
        row, col = position // 2 + 1, position % 2 + 1
        if rows.empty:
            continue
        if delta:
            for marker in (True, False):
                data = rows.loc[rows.partial_quarter.eq(marker)]
                if data.empty:
                    continue
                custom = [[quarter, count, lo, hi] for quarter, count, lo, hi in
                          zip(data.quarter, data.n, data.delta_p025_bps, data.delta_p975_bps)]
                fig.add_trace(go.Scatter(
                    x=data.quarter_date, y=data.delta_mae_bps, customdata=custom,
                    mode="markers", marker=dict(color=BTC, size=6, symbol="circle-open" if marker else "circle"),
                    hovertemplate="%{customdata[0]}<br>Δ %{y:+.2f} б.п.<br>95% [%{customdata[2]:+.2f}, "
                                  "%{customdata[3]:+.2f}]<br>Дней %{customdata[1]}<extra></extra>",
                ), row=row, col=col)
            x_ci, y_ci = [], []
            for item in rows.dropna(subset=["delta_p025_bps", "delta_p975_bps"]).itertuples():
                x_ci += [item.quarter_date, item.quarter_date, None]
                y_ci += [item.delta_p025_bps, item.delta_p975_bps, None]
            fig.add_trace(go.Scatter(x=x_ci, y=y_ci, mode="lines",
                                     line=dict(color="#a99bc8", width=1.4),
                                     hoverinfo="skip"), row=row, col=col)
            fig.add_hline(y=0, line=dict(color="#526071", width=1, dash="dot"), row=row, col=col)
        else:
            for field, color, dash in (("mae_zero_bps", ZERO, "dot"),
                                       ("mae_link_bps", LINK, None),
                                       ("mae_link_btc_bps", BTC, None)):
                fig.add_trace(_mae_trace(rows, field, LABELS[field], color,
                                         name == metrics.model.iloc[0], dash), row=row, col=col)
        if col == 1:
            fig.update_yaxes(title_text="Δ MAE, б.п." if delta else "MAE, б.п.", row=row, col=col)
    if delta:
        extent = float(np.nanmax(np.abs(metrics[["delta_mae_bps", "delta_p025_bps", "delta_p975_bps"]])))
        fig.update_yaxes(range=[-max(1, extent * 1.06), max(1, extent * 1.06)])
    fig.update_xaxes(dtick="M24", tickformat="%Y")
    _layout(fig, 760, legend=not delta)
    return fig


def _head_to_head(metrics):
    fig = go.Figure()
    for model, shades, dash in (("XGBoost", (LINK, BTC), None),
                                ("CatBoost", ("#27969f", "#9d75d5"), "dash")):
        rows = metrics.loc[metrics.model.eq(model)]
        for field, color in zip(("mae_link_bps", "mae_link_btc_bps"), shades):
            fig.add_trace(_mae_trace(rows, field, f"{model} · {LABELS[field]}", color, dash=dash))
    if len(metrics):
        baseline = metrics.loc[metrics.model.eq(metrics.model.iloc[0])]
        fig.add_trace(_mae_trace(baseline, "mae_zero_bps", "Нулевой прогноз", ZERO, dash="dot"))
    fig.update_yaxes(title_text="MAE, б.п.")
    fig.update_xaxes(tickformat="%Y")
    _layout(fig, 420)
    return fig


def _daily(predictions):
    fig = go.Figure()
    dates = predictions.target_candle_date
    available = predictions.model.drop_duplicates().tolist()
    actual = predictions.loc[predictions.model.eq(available[0])]
    fig.add_trace(go.Scattergl(x=actual.target_candle_date, y=actual.actual_bps,
                              name="Факт LINK", line=dict(color=ACTUAL, width=1), opacity=0.7,
                              hovertemplate="%{y:+.2f} б.п.<extra>Факт LINK</extra>"))
    for name in available:
        rows = predictions.loc[predictions.model.eq(name)]
        for field, label, color in (("pred_link_bps", "LINK", LINK),
                                     ("pred_link_btc_bps", "LINK + BTC", BTC)):
            fig.add_trace(go.Scattergl(x=rows.target_candle_date, y=rows[field], name=label,
                                      visible=name == available[0], line=dict(color=color, width=1.3),
                                      hovertemplate="%{y:+.2f} б.п.<extra>" + label + "</extra>"))
    choices = [dict(label=name, method="update", args=[
        {"visible": [True] + [other == name for other in available for _ in range(2)]}
    ]) for name in available]
    _layout(fig, 530)
    fig.update_layout(updatemenus=[dict(buttons=choices, x=1, xanchor="right", y=1.15)],
                      hovermode="x unified", margin=dict(l=65, r=24, t=87, b=49))
    fig.update_yaxes(title_text="Доходность, б.п.")
    fig.update_xaxes(
        type="date", range=[max(dates.min(), dates.max() - pd.Timedelta(days=89)), dates.max()],
        rangeselector=dict(buttons=[dict(count=3, step="month", stepmode="backward", label="3 мес."),
                                   dict(count=1, step="year", stepmode="backward", label="1 год"),
                                   dict(step="all", label="Всё")], y=1.035),
        rangeslider=dict(visible=True, thickness=0.1))
    return fig


def delta_image(metrics, metadata, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, sharex=True, sharey=True, figsize=(13.5, 8.3), dpi=135)
    fig.patch.set_facecolor("#f6f8fc")
    for ax, name in zip(axes.flat, MODEL_GRIDS):
        rows = metrics.loc[metrics.model.eq(name)]
        x = rows.quarter_date
        ax.set_title(name, loc="left", fontsize=12, color="#17233b", fontweight="semibold", pad=6)
        ax.axhline(0, color=ZERO, linestyle=(0, (3, 3)), linewidth=1)
        ax.vlines(x, rows.delta_p025_bps, rows.delta_p975_bps, color="#a99bc8", linewidth=1.6)
        full = ~rows.partial_quarter
        ax.scatter(x[full], rows.delta_mae_bps[full], color=BTC, s=22, zorder=3)
        ax.scatter(x[~full], rows.delta_mae_bps[~full], facecolors="white", edgecolors=BTC, s=27, zorder=3)
        if rows.empty:
            ax.text(0.5, 0.6, "Расчёт отсутствует", ha="center", transform=ax.transAxes)
        ax.grid(axis="y", color="#e8edf4", linewidth=0.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0, labelcolor="#526071")
    for ax in axes[:, 0]:
        ax.set_ylabel("б.п.", color="#526071")
    extent = float(np.nanmax(np.abs(metrics[["delta_mae_bps", "delta_p025_bps", "delta_p975_bps"]])))
    axes[0, 0].set_ylim(-max(1, extent * 1.08), max(1, extent * 1.08))
    for ax in axes[-1, :]:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.text(0.065, 0.95, "Разница ошибки прогноза LINK с историей BTC",
             fontsize=21, color="#17233b", fontweight="semibold")
    fig.text(0.065, 0.906, "ΔMAE = MAE(LINK + BTC) − MAE(LINK)   ·   точка за квартал и парный 95% интервал",
             fontsize=11, color="#526071")
    fig.text(0.065, 0.045, f"{metadata['forecast_start']} — {metadata['forecast_end']} UTC   ·   "
             "Пустая точка — неполный квартал   ·   Прогноз доходности на следующий день",
             fontsize=10, color="#526071")
    fig.subplots_adjust(left=0.07, right=0.978, bottom=0.105, top=0.843, hspace=0.40, wspace=0.12)
    fig.savefig(destination)
    plt.close(fig)


def render(predictions, metrics, metadata, destination: Path):
    metrics = metrics.copy()
    # Plot each marker inside the quarter it summarizes.
    metrics["quarter_date"] = pd.PeriodIndex(metrics.quarter, freq="Q").start_time + pd.Timedelta(days=44)
    delta_image(metrics, metadata, destination / "link-btc-delta.png")
    charts = [
        ("Δ MAE по кварталам", "MAE(LINK + BTC) минус MAE(LINK). Точка ниже нуля означает меньшую "
         "ошибку при добавлении BTC. Вертикальный отрезок показывает парный 95% интервал "
         "блочного бутстрэпа. Пустая точка обозначает неполный квартал.", _models_grid(metrics, delta=True)),
        ("XGBoost и CatBoost", "Четыре варианта на одних датах. Нулевой прогноз предполагает "
         "нулевую доходность LINK на следующий день.", _head_to_head(metrics)),
        ("MAE для шести моделей", "Средняя абсолютная ошибка по кварталам в базисных пунктах. "
         "При наведении видны квартал и число тестовых дней.", _models_grid(metrics)),
        ("Дневная доходность LINK", "Выберите модель и диапазон дат. На графике видны факт и два прогноза.", _daily(predictions)),
    ]
    sections = []
    for title, description, figure in charts:
        component = figure.to_html(full_html=False, include_plotlyjs=False, config={
            "responsive": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        })
        sections.append(f"<section><h2>{escape(title)}</h2><p>{escape(description)}</p>{component}</section>")
    failures = ", ".join(metadata["failures"])
    status = f"<p>Расчёт отсутствует для {escape(failures)}.</p>" if failures else ""
    style = """body{margin:0;background:#f6f8fc;color:#17233b;font-family:system-ui,sans-serif}
main{width:min(1260px,calc(100% - 32px));margin:34px auto 55px}
header{margin:0 6px 24px} h1{font-size:clamp(25px,4vw,36px);line-height:1.13;margin:0 0 12px}
h2{font-size:20px;margin:0 0 6px} p{color:#526071;margin:0;line-height:1.5}
section{padding:18px 20px 8px;border:1px solid #e0e7f2;border-radius:12px;background:white;margin:16px 0}
@media(max-width:600px){main{width:calc(100% - 16px);margin-top:24px}section{padding:12px 6px 5px}}
"""
    html = (
        '<!doctype html><html lang="ru"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Прогноз LINK с историей BTC</title>'
        f'<style>{style}</style><script>{get_plotlyjs()}</script></head><body><main>'
        '<header><h1>Прогноз LINK с историей BTC</h1>'
        f'<p>{metadata["forecast_start"]} — {metadata["forecast_end"]} UTC · '
        f'{metadata["test_days"]:,} тестовых дней · дневная лог-доходность LINK · Coin Metrics PriceUSD</p>'
        f'{status}</header>{"".join(sections)}</main></body></html>'
    )
    (destination / "link-btc-forecast.html").write_text(html, encoding="utf-8")
