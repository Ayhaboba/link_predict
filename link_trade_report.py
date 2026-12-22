"""Offline LINK/USD action-value backtest report."""

from html import escape

from plotly import graph_objects as go
from plotly.offline import get_plotlyjs

STRATEGY = {
    "fixed": "выбор входа, срок 20 дней",
    "actions": "выбор входа и выхода",
    "video_actions": "действия + индикаторы ролика",
    "always_fixed": "Вход каждые 20 дней",
    "always_atr": "Каждый доступный вход, ATR 2 / 4",
    "buy_hold": "Купить и удерживать весь тест",
    "cash": "Без сделок",
}
ACTION = {"fixed": "Вход на 20 дней", "atr_1_2": "Вход, стоп 1 ATR / тейк 2 ATR",
          "atr_2_4": "Вход, стоп 2 ATR / тейк 4 ATR"}
EXIT = {
    "time": "Конец срока", "stop_gap": "Стоп на открытии", "take_gap": "Тейк на открытии",
    "stop": "Стоп", "take": "Тейк", "both_stop_first": "Оба уровня, учтён стоп",
}


def name(key):
    model, slash, policy = key.partition("/")
    return f"{model} · {STRATEGY[policy]}" if slash else STRATEGY[key]


def percent(value, signed=False):
    return f"{value:{'+' if signed else ''}.2f}%".replace(".", ",").replace("-", "−")


def table(head, records):
    labels = "".join(f"<th scope='col'>{escape(str(value))}</th>" for value in head)
    rows = []
    for label, *values in records:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in values)
        rows.append(f"<tr><th scope='row'>{escape(str(label))}</th>{cells}</tr>")
    return f"<div class='table'><table><thead><tr>{labels}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def curve(equity):
    fig = go.Figure()
    for key in equity:
        visible = True if key in ("XGBoost/video_actions", "CatBoost/video_actions",
                                  "always_fixed", "buy_hold") else "legendonly"
        fig.add_trace(go.Scatter(x=equity.index, y=equity[key], name=name(key),
                                 mode="lines", visible=visible, hovertemplate="%{y:.1f}<extra>%{fullData.name}</extra>"))
    fig.update_layout(
        template="plotly_white", height=440, yaxis_title="Индекс счёта, старт 100",
        margin=dict(l=70, r=20,t=75,b=45), legend=dict(orientation="h"),
        hovermode="x unified",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})


def render(metrics, equity, example, data, destination):
    results = table(
        ["Стратегия", "Доходность", "Макс. просадка", "Сделок"],
        [[name(item.strategy), percent(item.return_pct, True), percent(item.max_drawdown_pct), item.trades]
         for item in metrics.itertuples(index=False)],
    )
    choices = table(
        ["Действие", "Выход UTC", "Причина", "Доходность после издержек"],
        [[ACTION[item.action], str(item.exit.date()), EXIT[item.reason], percent(item.net_return_pct, True)]
         for item in example.itertuples(index=False)] + [["Ждать", "—", "Сделки нет", "0,00%"]],
    )
    example_entry = example.entry.iloc[0].date()
    css = """body{font:16px/1.48 system-ui,sans-serif;background:#f4f7fb;color:#14243a;margin:0}
main{width:min(1080px,calc(100% - 24px));margin:28px auto 42px}
h1{font-size:clamp(24px,4vw,36px);margin:0 0 6px}h2{font-size:20px;margin:0 0 7px}
p{margin:8px 0}.help{color:#4b5e76}section{margin:14px 0;padding:16px 18px;background:white;border:1px solid #dfe7f3;border-radius:10px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:10px 0}
th,td{text-align:right;border-bottom:1px solid #e6edf6;padding:8px 6px}th:first-child{text-align:left}
tbody th{font-weight:550}thead th{font-size:13px;color:#40546c}td{white-space:nowrap}.table{overflow:auto}
details summary{cursor:pointer;font-weight:600}
"""
    html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LINK/USD · бустинг выбирает действие</title>
<style>{css}</style><script>{get_plotlyjs()}</script></head><body><main>
<header><h1>LINK/USD · бустинг выбирает действие</h1>
<p class="help">Симуляция на дневных свечах Coinbase. Тест {data['first_test_entry']} — {data['price_end']} UTC.
Издержки {data['cost_bps_per_side']:g} б.п. на каждую сторону сделки.</p></header>
<section><h2>Что получает модель на обучении</h2>
<p>Пример для свечи входа {example_entry} UTC. Для каждого доступного действия заранее задаётся правило выхода, а по следующим свечам считается фактический результат. Бустинг учится прогнозировать этот результат по данным до открытия сделки.</p>
{choices}
<p class="help">ATR — средний диапазон дневной свечи за 14 дней по формуле Уайлдера. Пара ATR 1 / 2 означает стоп на расстоянии одного ATR и тейк на расстоянии двух ATR от цены входа.</p>
</section>
<section><h2>Результаты симуляции на следующих периодах</h2>
{results}
<p class="help">На каждой дате модель сравнивает ожидаемый результат действий с нулём для ожидания. На счёте допускается одна длинная позиция. Если дневная свеча коснулась обоих уровней, первым считается стоп. Таких кандидатов в тесте: {data['ambiguous_candidates']}. Решения используют только информацию после закрытия свечи, вход моделируется на следующем открытии.</p>
</section>
<section><h2>Как менялся счёт</h2>{curve(equity)}</section>
</main></body></html>"""
    destination.write_text(html, encoding="utf-8")
