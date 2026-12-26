"""Offline LINK 20-day report with feature groups and current model explanations."""

from html import escape

from plotly import graph_objects as go
from plotly.offline import get_plotlyjs

NAMES = {
    "base": "14 дневных изменений",
    "regime": "+ 20-дневный режим",
    "momentum": "+ тренд 5/20/60 дней",
    "risk": "+ волатильность и просадка",
    "garch": "+ GARCH(1,1)-t волатильность",
    "all": "Все признаки",
    "frequency": "Историческая частота роста",
    "regime_frequency": "Историческая частота по режиму",
    "zero": "50% роста и нулевой прогноз",
}
FEATURES = {
    "regime_20d": "Режим за 20 дней",
    "roc_5d": "Доходность за 5 дней",
    "roc_20d": "Доходность за 20 дней",
    "roc_60d": "Доходность за 60 дней",
    "volatility_20d": "Дневная волатильность за 20 дней",
    "volatility_ratio_5_20": "Волатильность 5 дней / 20 дней",
    "drawdown_60d": "Отклонение от максимума за 60 дней",
    "garch_vol_1d": "GARCH прогноз волатильности на 1 день",
    "garch_vol_20d": "GARCH прогноз волатильности на 20 дней",
}


def decimal(value, digits=2, sign=False):
    return f"{value:{'+' if sign else ''}.{digits}f}".replace(".", ",").replace("-", "−")


def sequence_table(header, records):
    head = "".join(f"<th scope='col'>{escape(str(value))}</th>" for value in header)
    lines = []
    for record in records:
        label, *values = record
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in values)
        lines.append(f"<tr><th scope='row'>{escape(str(label))}</th>{cells}</tr>")
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(lines)}</tbody></table></div>"


def feature_name(field):
    if field in FEATURES:
        return FEATURES[field]
    lag = int(field.split("_")[-1])
    return "Изменение за последний закрытый день" if lag == 0 else f"Дневное изменение {lag} дн. назад"


def feature_value(field, value):
    if field == "regime_20d":
        return {-1: "падение", 0: "боковик", 1: "рост"}[int(value)]
    suffix = "×" if field == "volatility_ratio_5_20" else "%"
    return decimal(value, 2) + suffix


def ablation_chart(comparison):
    entries = comparison.loc[comparison.reference_model.eq(comparison.model)].reset_index(drop=True)
    y = [f"{item.model} · {NAMES[item.variant]}" for item in entries.itertuples(index=False)]
    fig = go.Figure(go.Scatter(
        x=entries.delta_brier, y=y, mode="markers", marker=dict(color="#7250a1", size=9),
        error_x=dict(
            type="data", symmetric=False, color="#8366ab",
            array=(entries.high - entries.delta_brier).clip(lower=0),
            arrayminus=(entries.delta_brier - entries.low).clip(lower=0),
        ),
        hovertemplate="%{y}<br>Изменение Брайера %{x:+.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_width=1, line_color="#475569")
    fig.update_layout(
        template="plotly_white", height=395, yaxis=dict(autorange="reversed"),
        xaxis_title="Разница Брайера относительно модели на 14 дневных изменениях",
        margin=dict(l=255, r=24, t=16, b=58),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})


def render(metrics, comparison, latest, destination):
    now = [
        [f"{p['model']} · все признаки" if p["model"] != "Baseline" else NAMES[p["variant"]],
         decimal(p["p_up"] * 100, 1) + "%", decimal(p["estimate_pct"], 2, sign=True) + "%"]
        for p in latest["latest_predictions"]
        if p["variant"] in ("frequency", "regime_frequency", "all")
    ]
    table = sequence_table(
        ["Модель", "Шанс закрыться выше", "Средний прогноз изменения цены"], now
    )
    scores = metrics.loc[metrics.period.eq("all")]
    score_table = sequence_table(
        ["Модель и признаки", "Угадано направлений", "Брайер", "MAE доходности"],
        [[(f"{item.model} · " if item.model != "Baseline" else "") + NAMES[item.variant],
          decimal(100 * item.accuracy, 1) + "%", decimal(item.brier, 4), decimal(item.mae_pp) + " п.п."]
         for item in scores.itertuples(index=False)],
    )
    effect_cards = []
    for model, detail in latest["full_explanations"].items():
        ordered = sorted(detail["features"], key=lambda item: abs(item["allocated_pp"]), reverse=True)
        rows = [[feature_name(f["name"]), feature_value(f["name"], f["value"]),
                 decimal(f["allocated_pp"], 2, sign=True) + " п.п."] for f in ordered]
        effect_cards.append(
            f"<div><h3>{escape(model)}</h3><p>Базовый прогноз {decimal(detail['base_p'] * 100, 1)}% · "
            f"с признаками {decimal(detail['p_up'] * 100, 1)}%</p>"
            f"{sequence_table(['Признак', 'Значение сейчас', 'Вклад'], rows[:5])}"
            f"<details><summary>Все признаки</summary>"
            f"{sequence_table(['Признак', 'Значение сейчас', 'Вклад'], rows)}</details></div>"
        )
    style = """body{font:16px/1.48 system-ui,sans-serif;background:#f4f7fb;color:#14243a;margin:0}
main{width:min(1120px,calc(100% - 24px));margin:28px auto 42px}
h1{font-size:clamp(25px,4vw,36px);margin:0 0 6px}h2{font-size:20px;margin:0 0 7px}h3{margin:8px 0}
p{margin:8px 0}.help{color:#4b5e76}section{margin:14px 0;padding:16px 18px;background:white;border:1px solid #dfe7f3;border-radius:10px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:10px 0}
th,td{text-align:right;border-bottom:1px solid #e6edf6;padding:8px 6px}th:first-child{text-align:left}
tbody th{font-weight:550}thead th{font-size:13px;color:#40546c}td{white-space:nowrap}summary{cursor:pointer}
.scroll{overflow:auto}.effects{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
@media(max-width:850px){.effects{display:block}section{padding:12px}.chart-wrap{overflow:auto}.chart-wrap>div{min-width:650px}}
"""
    destination.write_text(f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LINK на 20 дней · XGBoost и CatBoost</title>
<style>{style}</style><script>{get_plotlyjs()}</script></head><body><main>
<header><h1>LINK на 20 дней · XGBoost и CatBoost</h1>
<p class="help">Дневные закрытия LINK/USD от Coin Metrics.</p></header>
<section><h2>Прогноз до закрытия {latest['target_date_utc']} UTC</h2>
<p>Точка отсчёта — USD {decimal(latest['reference_price_usd'])} на закрытии {latest['forecast_date_utc']} UTC.</p>
{table}</section>
<section><h2>Что сдвинуло текущий прогноз</h2>
<p class="help">Вклад SHAP указан в процентных пунктах. Вклад со знаком плюс сдвигает вероятность роста вверх. Пересчёт распределяет изменение вероятности пропорционально вкладам в лог-шансы.</p>
<div class="effects">{''.join(effect_cards)}</div></section>
<section><h2>Что меняется при добавлении признаков</h2>
<p class="help">Каждая строка сравнивается с той же моделью на 14 дневных изменениях LINK. Точка левее нуля означает меньшую ошибку вероятностей. Горизонтальные отрезки показывают 95% интервалы парного блочного бутстрэпа.</p>
<div class="chart-wrap">{ablation_chart(comparison)}</div></section>
<section><h2>Проверка на {latest['test_origins']} исторических входах</h2>
<p class="help">Входы {latest['first_test_origin']} — {latest['last_test_origin']} UTC. В обучении доступны только закрытые 20-дневные исходы. Окна расчёта исторических исходов перекрываются.</p>
{score_table}
<p class="help">Брайер — средняя квадратичная ошибка вероятности роста. MAE — средний абсолютный промах прогноза 20-дневной доходности в процентных пунктах. Прогноз ровно 50% даёт половину попадания при подсчёте направлений.</p>
</section>
</main></body></html>""", encoding="utf-8")
