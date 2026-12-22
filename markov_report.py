"""Readable offline report for the daily LINK-only Markov run."""

from html import escape

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

NAMES = {"bear": "Падение", "sideways": "Боковик", "bull": "Рост"}
MODELS = {
    "markov": "Матрица переходов",
    "hmm": "Скрытая модель Маркова",
    "persistence": "Сохранить текущий режим",
    "frequency": "Исторические частоты",
}
COLORS = ("#a2462d", "#60748b", "#167268")


def number(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def pct(value):
    return number(100 * value) + "%"


def row(columns, *, heading=False):
    first = "th scope=\"col\"" if heading else "th scope=\"row\""
    remaining = "th scope=\"col\"" if heading else "td"
    cells = [f"<{first}>{escape(str(columns[0]))}</th>"]
    cells += [
        f"<{remaining}>{escape(str(value))}</{'th' if heading else 'td'}>"
        for value in columns[1:]
    ]
    return "<tr>" + "".join(cells) + "</tr>"


def table(head, records):
    return f"<table><thead>{row(head, heading=True)}</thead><tbody>" + "".join(map(row, records)) + "</tbody></table>"


def history_chart(predictions):
    chart = go.Figure()
    for model in ("markov", "hmm"):
        recent = predictions.loc[predictions.model.eq(model)].tail(121)
        for state, color in zip(NAMES, COLORS):
            chart.add_trace(go.Scatter(
                x=recent.target_date_utc, y=recent[f"p_{state}"] * 100,
                name=NAMES[state], visible=model == "markov", line=dict(color=color, width=2),
                hovertemplate="%{y:.1f}%<extra>%{fullData.name}</extra>",
            ))
    buttons = [
        dict(label=MODELS[model], method="update", args=[{"visible": [model == other for other in
                                                                      ("markov", "hmm") for _ in NAMES]}])
        for model in ("markov", "hmm")
    ]
    chart.update_layout(
        template="plotly_white", height=395, margin=dict(l=58, r=18, t=66, b=35),
        legend=dict(orientation="h", x=0, y=1.14),
        updatemenus=[dict(buttons=buttons, x=1, xanchor="right", y=1.18)],
        hovermode="x unified",
    )
    chart.update_yaxes(range=[0, 100], ticksuffix="%")
    return chart.to_html(full_html=False, include_plotlyjs=False,
                         config={"displaylogo": False, "responsive": True})


def render(predictions, metrics, latest, destination):
    fresh = predictions.loc[predictions.actual_state.isna()
                            & predictions.model.isin(("markov", "hmm"))].groupby("model").tail(1)
    forecast = []
    for item in fresh.itertuples(index=False):
        forecast.append([MODELS[item.model], pct(item.p_bear), pct(item.p_sideways), pct(item.p_bull),
                         pct(item.p_price_up), number(item.expected_daily_return_pct, 2) + "%"])
    figures = table(["Модель", "Режим падения", "Боковик", "Режим роста", "Цена вырастет за день",
                     "Средний прогноз на день"],
                    forecast)
    base_probs = latest["horizons"]["1"]["markov"]
    balance = number(100 * (base_probs[2] - base_probs[0])) + " п.п."
    matrix = table(["Режим сегодня", *NAMES.values()], [
        [label, *[pct(p) for p in probs]]
        for label, probs in zip(NAMES.values(), latest["transition_matrix"])
    ])
    projections = table(["Горизонт от последнего закрытия", *NAMES.values()], [
        [f"{h} д.", *[pct(p) for p in entry["markov"]]]
        for h, entry in latest["horizons"].items()
    ] + [["Долгосрочное распределение", *[pct(p) for p in latest["stationary_markov_bands"]]]])
    scores = metrics.loc[metrics.period.eq("all")]
    backtest = table(["Модель", "Угадан режим", "Ошибка вероятностей режима (Брайер)",
                      "Средний промах дневного прогноза"], [
        [MODELS[item.model], pct(item.regime_accuracy), number(item.regime_brier, 3),
         (number(item.return_mae_pp, 3) + " п.п.") if item.return_mae_pp == item.return_mae_pp else "—"]
        for item in scores.itertuples(index=False)
    ])

    style = """body{margin:0;background:#f4f7fb;color:#14243a;font:16px/1.48 system-ui,sans-serif}
main{width:min(1080px,calc(100% - 32px));margin:28px auto 42px}
h1{font-size:clamp(25px,4vw,36px);margin:0 0 5px}h2{font-size:20px;margin:0 0 8px}p{margin:7px 0}
p.help{color:#4b5e76}section,details{margin:14px 0;padding:16px 18px;background:white;border:1px solid #dfe7f3;border-radius:10px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:12px 0}
th,td{text-align:right;border-bottom:1px solid #e6edf6;padding:8px 6px}
th:first-child{text-align:left}tbody th{font-weight:550}thead th{font-size:13px;color:#40546c}
td{white-space:nowrap}summary{cursor:pointer;font-weight:650}.table-wrap{overflow:auto}
.side{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
@media(max-width:770px){.side{display:block}main{width:calc(100% - 18px)}section,details{padding:12px}}
"""
    current = NAMES[latest["current_state"]].lower()
    html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LINK · прогноз режима по цепи Маркова</title>
<style>{style}</style><script>{get_plotlyjs()}</script></head><body><main>
<header><h1>LINK · прогноз по цепи Маркова</h1>
<p class="help">Дневные закрытия LINK/USD от Coin Metrics. Прогноз на {latest['target_date_utc']} UTC,
рассчитан после закрытия {latest['forecast_date_utc']} UTC.</p></header>
<section><h2>Что ожидает модель на следующий день</h2>
<p>Последний режим LINK — <strong>{current}</strong>. Сумма изменений за 20 дней —
<strong>{number(latest['current_20d_sum_pct'], 2)}%</strong>.</p>
<div class="table-wrap">{figures}</div>
<p class="help">Первые три вероятности относятся к 20-дневному режиму. «Цена вырастет за день» — вероятность положительной доходности отдельного дня. Средний прогноз — оценка дневного изменения цены.</p>
<p>Баланс режимов по формуле из ролика, вероятность роста минус вероятность падения — <strong>{balance}</strong>.</p>
</section>
<div class="side">
<section><h2>Матрица переходов на один день</h2>
<p class="help">Выберите строку текущего режима. Три числа в строке дают вероятности режимов завтра.</p>
<div class="table-wrap">{matrix}</div></section>
<section><h2>Как меняется прогноз по горизонту</h2>
<p class="help">Матрица в степени горизонта даёт вероятности 20-дневных режимов через несколько дней.</p>
<div class="table-wrap">{projections}</div></section>
</div>
<section><h2>Проверка на новых днях</h2>
<p>{latest['backtest_start_utc']} — {latest['backtest_end_utc']} UTC · {latest['backtest_days']} прогнозов на модель.</p>
<div class="table-wrap">{backtest}</div>
<p class="help">Режим определяется по сумме дневных доходностей за 20 дней. От +5% — рост, до −5% включительно — падение, между ними — боковик. Два соседних режима используют 19 общих дней. «Сохранить текущий режим» даёт контрольную долю попаданий. Последняя строка использует прошлые частоты для режима и нулевой прогноз для дневной доходности.</p>
</section>
<details><summary>График вероятностей за последние 120 закрытий</summary>{history_chart(predictions)}</details>
<script>document.querySelector('details').addEventListener('toggle', event => {{
if (event.currentTarget.open) window.dispatchEvent(new Event('resize'));
}});</script>
</main></body></html>"""
    destination.write_text(html, encoding="utf-8")
