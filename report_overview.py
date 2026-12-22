"""Plain-language summary and one-day inspection for the HTML report."""
import json


OVERVIEW_STYLE = """
.overview-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:16px 0}
.overview-grid section{margin:0;padding:20px;min-width:0}
.controls{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}
.controls label,.date-control{display:flex;flex-direction:column;gap:5px;font-size:14px;font-weight:600}
select{display:block;box-sizing:border-box;height:40px;padding:6px 10px;max-width:100%;
font:inherit;line-height:normal;color:#17233b;background:#fff;border:1px solid #aebbd0;border-radius:6px}
.overview-grid table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:12px 0}
.overview-grid th,.overview-grid td{text-align:left;padding:9px 5px;border-bottom:1px solid #e8edf4}
.overview-grid thead th{color:#526071;font-size:13px;font-weight:600}
.overview-grid tbody th{font-weight:500}
.overview-grid .number{text-align:right;white-space:nowrap}
.overview-grid .change{margin:10px 0;color:#17233b;font-size:15px}
.overview-grid .quarter-info,.overview-grid .metric-note{font-size:13px}
.actual{margin-top:12px;color:#17233b}
.charts-details>summary{cursor:pointer;list-style:none;border:1px solid #e0e7f2;border-radius:10px;padding:13px 16px;
background:#fff;font-weight:600}
.charts-details>summary::before{content:'▸';margin-right:8px}
.charts-details[open]>summary::before{content:'▾'}
@media(max-width:900px){.overview-grid{grid-template-columns:1fr}}
"""

OVERVIEW_SCRIPT = """
(() => {
    const {models, calendar} = JSON.parse(document.getElementById('overview-data').textContent);
    const model = document.getElementById('overview-model');
    const quarter = document.getElementById('overview-quarter');
    const day = document.getElementById('overview-day');
    const number = new Intl.NumberFormat('ru-RU', {minimumFractionDigits: 2, maximumFractionDigits: 2});
    const signed = new Intl.NumberFormat('ru-RU', {
        minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: 'exceptZero'
    });
    const dateFormat = new Intl.DateTimeFormat('ru-RU', {
        year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC'
    });
    const count = new Intl.NumberFormat('ru-RU');
    const quarterNames = ['I', 'II', 'III', 'IV'];
    const set = (id, value) => { document.getElementById(id).textContent = value; };
    const points = bps => number.format(bps / 100) + ' п.п.';
    const percent = bps => signed.format(bps / 100) + '%';

    function change(before, after) {
        const diff = after - before;
        if (Math.abs(diff) < 1e-8) return 'средний промах совпал.';
        const direction = diff > 0 ? 'вырос' : 'снизился';
        const amount = Math.abs(diff) < 0.5 ? 'меньше чем на 0,01 п.п.' : 'на ' + points(Math.abs(diff));
        return 'средний промах ' + direction + ' ' + amount;
    }

    function showDay() {
        const index = Number(day.value);
        const [date, fact] = calendar[quarter.value][index];
        const forecasts = models[model.value][quarter.value].predictions[index];
        const dateLabel = dateFormat.format(new Date(date + 'T00:00:00Z'));
        set('overview-day-fact', percent(fact));
        set('overview-day-label', dateLabel);
        forecasts.forEach((forecast, index) => {
            set('overview-prediction-' + index, percent(forecast));
            set('overview-miss-' + index, points(Math.abs(forecast - fact)));
        });
    }

    function showQuarter() {
        const current = models[model.value][quarter.value];
        const days = calendar[quarter.value];
        const [link, btc, regime] = current.mae;
        current.mae.forEach((value, index) => set('overview-mae-' + index, points(value)));
        set('overview-btc-change', change(link, btc));
        set('overview-regime-change', change(btc, regime));
        set('overview-quarter-info', count.format(days.length) + ' дней с прогнозами'
            + (current.partial ? ' · неполный квартал' : ''));
        const previouslySelected = day.selectedOptions[0]?.dataset.date;
        const options = days.map(([date], index) => {
            const option = new Option(dateFormat.format(new Date(date + 'T00:00:00Z')), index);
            option.dataset.date = date;
            return option;
        });
        day.replaceChildren(...options);
        const previousIndex = days.findIndex(([date]) => date === previouslySelected);
        day.selectedIndex = previousIndex < 0 ? options.length - 1 : previousIndex;
        showDay();
    }

    function showModel() {
        const previousQuarter = quarter.value;
        quarter.replaceChildren(...Object.keys(models[model.value]).map(key =>
            new Option(quarterNames[Number(key.at(-1)) - 1] + ' квартал ' + key.slice(0, 4), key)
        ));
        if (previousQuarter && previousQuarter in models[model.value]) {
            quarter.value = previousQuarter;
        } else {
            quarter.selectedIndex = quarter.options.length - 1;
        }
        showQuarter();
    }

    model.replaceChildren(...Object.keys(models).map(name => new Option(name, name)));
    model.addEventListener('change', showModel);
    quarter.addEventListener('change', showQuarter);
    day.addEventListener('change', showDay);
    showModel();
})();
"""


def overview_html(predictions, metrics):
    fields = ["pred_link_bps", "pred_link_btc_bps", "pred_link_btc_regime_bps"]
    dates = predictions.assign(day=predictions.target_candle_date.dt.strftime("%Y-%m-%d")).sort_values("day")
    calendar = {
        quarter: frame[["day", "actual_bps"]].values.tolist()
        for quarter, frame in dates.drop_duplicates("day").groupby("quarter", sort=False)
    }
    groups = dates.groupby(["model", "quarter"], sort=False)
    models = {}
    for row in metrics.itertuples(index=False):
        forecasts = groups.get_group((row.model, row.quarter))
        if forecasts["day"].tolist() != [date for date, _ in calendar[row.quarter]]:
            raise ValueError(f"Different dates in {row.model} and {row.quarter}")
        models.setdefault(row.model, {})[row.quarter] = {
            "mae": [row.mae_link_bps, row.mae_link_btc_bps, row.mae_link_btc_regime_bps],
            "partial": bool(row.partial_quarter),
            "predictions": forecasts[fields].round(6).values.tolist(),
        }
    # Keep one offline HTML file. Escape characters that can end the data script.
    payload = json.dumps({"models": models, "calendar": calendar}, separators=(",", ":"),
                         allow_nan=False).replace("<", "\\u003c")
    labels = ["Только LINK", "LINK + история BTC", "LINK + история BTC + режим BTC"]
    quarter_rows = "".join(
        f'<tr><th scope="row">{label}</th><td class="number" id="overview-mae-{index}"></td></tr>'
        for index, label in enumerate(labels)
    )
    day_rows = "".join(
        f'<tr><th scope="row">{label}</th><td class="number" id="overview-prediction-{index}"></td>'
        f'<td class="number" id="overview-miss-{index}"></td></tr>'
        for index, label in enumerate(labels)
    )
    return f"""
<div class="controls">
  <label>Модель<select id="overview-model"></select></label>
  <label>Квартал<select id="overview-quarter"></select></label>
</div>
<div class="overview-grid">
  <section aria-labelledby="quarter-heading">
    <h2 id="quarter-heading">Насколько модель промахивалась за квартал</h2>
    <p class="quarter-info" id="overview-quarter-info"></p>
    <table aria-labelledby="quarter-heading">
      <thead><tr><th scope="col">Что видела модель</th><th scope="col" class="number">Средний промах</th></tr></thead>
      <tbody>{quarter_rows}</tbody>
    </table>
    <p class="change"><strong>Добавили историю BTC</strong> — <span id="overview-btc-change"></span></p>
    <p class="change"><strong>Затем добавили режим BTC</strong> — <span id="overview-regime-change"></span></p>
    <p class="metric-note">Средний промах — среднее расстояние между дневным прогнозом и фактом.</p>
  </section>
  <section aria-labelledby="day-heading">
    <h2 id="day-heading">Что модель предсказала на один день</h2>
    <label class="date-control">Дата<select id="overview-day"></select></label>
    <p class="actual">Факт за <span id="overview-day-label"></span> · LINK <strong id="overview-day-fact"></strong></p>
    <table aria-labelledby="day-heading">
      <thead><tr><th scope="col">Что видела модель</th><th scope="col" class="number">Прогноз</th><th scope="col" class="number">Промах</th></tr></thead>
      <tbody>{day_rows}</tbody>
    </table>
    <p class="metric-note">Промах — расстояние от прогноза до факта. Например, между +1% и −3% четыре процентных пункта (п.п.). Все расчёты здесь по лог-доходности.</p>
  </section>
</div>
<script type="application/json" id="overview-data">{payload}</script>
<script>{OVERVIEW_SCRIPT}</script>
"""
