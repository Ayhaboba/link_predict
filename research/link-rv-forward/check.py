"""Reproduce the frozen LINK volatility comparison or extend it with complete UTC days.

Python 3.10+ standard library. Default mode uses only the committed files.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "comparison.json"
AUDIT = HERE.parent / "link-method-audit" / "audit.json"
PREDICTIONS = ROOT / "results" / "predictions.csv"
LOCK = HERE / "frozen.json"
LOCK_SHA = "dbc7864912a0f5b04412fe4e967bfe99ebbef820247a0e4b7fd01f518f5b86b7"
BARS = "https://data.binance.vision/data/futures/um/daily/klines/LINKUSDT/1m/"
PRICES = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
ONE = timedelta(days=1)
START = date(2026, 12, 1)
WARM = START - 2*ONE
BTC_START = START - 21*ONE
FIRST_END = date(2026, 12, 23)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dates(first, last):
    return [first + i*ONE for i in range((last-first).days + 1)]


def positive(x):
    v = float(x)
    require(math.isfinite(v) and v > 0, "missing or invalid price / volatility")
    return v


def forecasts(lock, rv, state):
    x = math.log(positive(rv))
    a, b = lock["basic"]
    c, d, down, up = lock["augmented"]
    require(state in (-1, 0, 1), "unknown BTC state")
    return math.exp(a + b*x), math.exp(c + d*x + down*(state == -1) + up*(state == 1))


def training():
    """Check training snapshot and normal equations. Never estimate from evaluation labels."""
    require(digest(LOCK) == LOCK_SHA, "frozen parameters changed")
    lock = json.loads(LOCK.read_text())
    require(digest(AUDIT) == lock["audit_sha256"], "training RV snapshot changed")
    require(digest(PREDICTIONS) == lock["predictions_sha256"], "regime snapshot changed")
    snapshot = json.loads(AUDIT.read_text())
    rv = snapshot["daily_rv_bps"]
    with PREDICTIONS.open(newline="") as stream:
        states = {row["target_candle_date"]: int(row["btc_regime"])
                  for row in csv.DictReader(stream) if row["model"] == "XGBoost"}
    targets = dates(date.fromisoformat(lock["train_target_first"]), START-ONE)
    require(len(targets) == lock["train_count"] and max(rv) == lock["train_target_last"], "training span")
    sums = [0.] * 6
    spreads = []
    for day in targets:
        z = states[str(day)]
        previous = rv[str(day-ONE)]
        a, b = forecasts(lock, previous, z)
        y, x = math.log(rv[str(day)]), math.log(previous)
        for k, basis in enumerate((1, x, 1, x, z == -1, z == 1)):
            sums[k] += basis * (y - math.log(a if k < 2 else b))
        spreads.append((a-b)**2)
    require(max(map(abs, sums)) < 1e-8, "stored estimates fail least squares check")
    require(math.isclose(20*math.fsum(spreads)/len(spreads), lock["rho_bps2"], rel_tol=1e-10),
            "confidence sequence parameter changed")
    return lock, rv[str(START-ONE)], states


def fetch(url, path):
    if path.exists():
        return path.read_bytes()
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "link-rv-frozen/1.0"}), timeout=40) as response:
                raw = response.read()
            require(raw, f"empty response for {path.name}")
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(raw)
            Path(tmp.name).replace(path)
            return raw
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def read_minutes(day, cache):
    name = f"LINKUSDT-1m-{day}.zip"
    check = fetch(BARS+name+".CHECKSUM", cache/(name+".CHECKSUM")).decode().split()
    raw = fetch(BARS+name, cache/name)
    require(len(check) == 2 and check[1].lstrip("*") == name and sha256(raw).hexdigest() == check[0],
            f"invalid archive checksum for {day}")
    start = (day - date(1970, 1, 1)).days * 86400000
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(archive.namelist() == [name[:-4]+".csv"], f"archive layout changed on {day}")
        payload = archive.read(archive.namelist()[0]).decode("utf-8-sig")
    close = []
    for i, row in enumerate(csv.DictReader(io.StringIO(payload))):
        stamp = start + i*60000
        require(int(row["open_time"]) == stamp and int(row["close_time"]) == stamp+59999,
                f"minute missing, duplicate or wrong time on {day}, row {i}")
        close.append(positive(row["close"]))
    require(len(close) == 1440, f"incomplete UTC day {day}")
    return close, check[0]


def realized(prior_close, prices):
    require(len(prices) == 1440, "incomplete minute grid")
    logs = [math.log(prior_close)] + [math.log(v) for v in prices]
    return positive(math.sqrt(math.fsum(((b-a)*10000)**2 for a, b in zip(logs, logs[1:]))))


def btc_history(cache, end):
    params = dict(assets="btc", metrics="PriceUSD", frequency="1d", start_time=str(BTC_START),
                  end_time=str(end), page_size=10000, format="csv")
    raw = fetch(PRICES+"?"+urlencode(params), cache/f"btc-{BTC_START}-{end}.csv")
    values = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        ts = datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
        require(row["asset"] == "btc" and ts.utcoffset() == timedelta(0) and
                ts.time() == datetime.min.time() and str(ts.date()) not in values, "bad BTC date")
        values[str(ts.date())] = positive(row["PriceUSD"])
    return values


def check_btc(values, end):
    require(set(values) == {str(d) for d in dates(BTC_START, end)}, "incomplete BTC calendar")
    with (ROOT / "data" / "coinmetrics-tail.csv").open(newline="") as stream:
        reference = {row["time"][:10]: positive(row["PriceUSD"]) for row in csv.DictReader(stream)
                     if row["asset"] == "btc"}
    common = set(values) & set(reference)
    require(len(common) >= 42, "short BTC overlap")
    for day in common:
        require(math.isclose(positive(values[day]), reference[day], rel_tol=1e-10),
                f"BTC history changed on {day}")


def day_input(day, values, lock, states):
    origin = day - ONE
    ratio = positive(values[str(origin)]) / positive(values[str(origin - lock["lookback_btc"]*ONE)])
    state = int(ratio >= 1 + lock["btc_up"]) - int(ratio <= 1 + lock["btc_down"])
    if str(day) in states:
        require(state == states[str(day)], f"regime differs from daily archive on {day}")
    return ratio-1, state


def summarize(rows, lock):
    """Two-sided normal mixture boundary for predictable ranges, see protocol.md."""
    n = len(rows)
    base = math.fsum(r["loss_link"] for r in rows) / n
    both = math.fsum(r["loss_link_btc"] for r in rows) / n
    diffs = [r["link_btc"] - r["link"] for r in rows]
    s = math.fsum(r["gain"] for r in rows)
    v = math.fsum(d*d for d in diffs)
    rho, alpha = lock["rho_bps2"], lock["alpha"]
    width = math.sqrt((v+rho)*(math.log1p(v/rho)-2*math.log(alpha)))
    low, high = (s-width)/n, (s+width)/n
    p = math.exp(min(0., .5*math.log1p(v/rho) - .5*s*s/(v+rho)))
    return dict(n=n, n_minutes=n*1440, mae_link=base, mae_link_btc=both, mean_gain=s/n,
                reduction_pct=100*(1-both/base) if base > 0 else None,
                smaller_with_btc=sum(r["gain"] > 0 for r in rows),
                smaller_without_btc=sum(r["gain"] < 0 for r in rows),
                ties=sum(r["gain"] == 0 for r in rows),
                states={str(i): sum(r["state"] == i for r in rows) for i in (-1, 0, 1)},
                state_switches=sum(a["state"] != b["state"] for a, b in zip(rows, rows[1:])),
                mean_forecast_shift=math.fsum(diffs)/n, n_raised=sum(d > 0 for d in diffs),
                cumulative_gain=s, V=v, cs95=[low, high], p=p,
                decision="smaller" if low > 0 else "larger" if high < 0 else "inconclusive")


def compare(end, lock, boundary, states, btc, anchors, observed):
    """The callback reveals the target only after both forecasts have been issued."""
    check_btc(btc, end-ONE)
    rows = []
    previous = boundary
    for day in dates(START, end):
        change, z = day_input(day, btc, lock, states)
        a, b = forecasts(lock, previous, z)
        actual, checksum = observed(day)
        require(len(checksum) == 64 and int(checksum, 16) >= 0, "missing archive checksum")
        positive(actual)
        ea, eb = abs(actual-a), abs(actual-b)
        require(abs(ea-eb) <= abs(a-b)+1e-10, "loss difference outside predictable bounds")
        rows.append(dict(origin=str(day-ONE), target=str(day), prior_rv=previous,
                         btc_change_20d=change, state=z, link=a, link_btc=b, actual=actual,
                         loss_link=ea, loss_link_btc=eb, gain=ea-eb, zip_sha256=checksum))
        previous = actual
    return dict(design=lock["design"], frozen_sha256=LOCK_SHA, unit="bps", first=str(START),
                last=str(end), retrospective_through=str(FIRST_END),
                summary=summarize(rows, lock), days=rows,
                inputs=dict(binance_url=BARS, anchor_sha256=anchors, coinmetrics_url=PRICES,
                            btc_usd=btc))


def rebuild(cache, end, inputs):
    cache.mkdir(parents=True, exist_ok=True)
    btc = btc_history(cache, end-ONE)
    days = dates(WARM, end)
    with ThreadPoolExecutor(max_workers=4) as pool:
        # Files can arrive in any order. Prices are released to the comparison in date order.
        data = dict(zip(days, pool.map(lambda day: read_minutes(day, cache), days)))
    anchors = {str(d): data[d][1] for d in days[:2]}

    def actual(day):
        prices, checksum = data[day]
        return realized(data[day-ONE][0][-1], prices), checksum

    require(math.isclose(actual(START-ONE)[0], inputs[1], abs_tol=1e-8, rel_tol=0),
            "RV disagrees across November/December boundary")
    return compare(end, *inputs, btc, anchors, actual)


def verify(a, b, where="report"):
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), where)
        for key in a:
            verify(a[key], b[key], where+"."+key)
    elif isinstance(a, list):
        require(len(a) == len(b), where)
        for i, item in enumerate(a):
            verify(item, b[i], f"{where}[{i}]")
    elif isinstance(a, float):
        require(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-10), where)
    else:
        require(a == b, where)


def ticket(result, inputs, btc_close, recorded_utc):
    """Reconstruct a dated forecast from inputs ending before its target day."""
    ts = datetime.fromisoformat(recorded_utc)
    require(ts.utcoffset() == timedelta(0), "forecast time must be UTC")
    target = ts.date()
    origin = target - ONE
    index = (origin - START).days
    require(0 <= index < len(result["days"]), "missing prior RV for registered forecast")
    row = result["days"][index]
    require(row["target"] == str(origin), "incorrect RV date")
    lock, _, states = inputs
    btc = result["inputs"]["btc_usd"]
    if str(origin) in btc:
        verify(float(btc[str(origin)]), btc_close, "BTC close changed after forecast")
    # Limit the input calendar to the two closes used by this forecast.
    base = str(origin - lock["lookback_btc"]*ONE)
    pair = {base: btc[base], str(origin): positive(btc_close)}
    change, state = day_input(target, pair, lock, states)
    a, b = forecasts(lock, row["actual"], state)
    return dict(recorded_utc=recorded_utc, origin=str(origin), target=str(target),
                btc_close=positive(btc_close), prior_rv=row["actual"],
                btc_change_20d=change, state=state, link=a, link_btc=b)


def restore_tickets(result, inputs, saved):
    if not saved:
        return
    seen = set()
    scored = {d["target"]: d for d in result["days"]}
    for item in saved:
        verify(ticket(result, inputs, item["btc_close"], item["recorded_utc"]), item, "ticket")
        target = item["target"]
        require(target not in seen, "duplicate registered date")
        seen.add(target)
        if target in scored:
            for field in ("origin", "prior_rv", "btc_change_20d", "state", "link", "link_btc"):
                verify(item[field], scored[target][field], f"{target} forecast mismatch for {field}")
    result["registered"] = list(saved)


def record_next(result, inputs, cache):
    origin = date.fromisoformat(result["last"])
    target = origin + ONE
    require(target == datetime.now(timezone.utc).date(), "record only the current open UTC day")
    values = btc_history(cache, origin)
    check_btc(values, origin)
    for day, close in result["inputs"]["btc_usd"].items():
        verify(close, values[day], day)
    now = datetime.now(timezone.utc)
    require(target == now.date(), "UTC day changed during download")
    close = values[str(origin)]
    saved = result.get("registered", [])
    for item in saved:
        if item["target"] == str(target):
            verify(item["btc_close"], close, "BTC close changed")
            return
    saved = saved + [ticket(result, inputs, close, now.isoformat(timespec="seconds"))]
    restore_tickets(result, inputs, saved)


def replay(saved, inputs):
    rows = {r["target"]: r for r in saved["days"]}

    def actual(day):
        r = rows[str(day)]
        return r["actual"], r["zip_sha256"]

    result = compare(date.fromisoformat(saved["last"]), *inputs,
                     saved["inputs"]["btc_usd"], saved["inputs"]["anchor_sha256"], actual)
    restore_tickets(result, inputs, saved.get("registered", []))
    verify(result, saved)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="rebuild from the primary archives")
    parser.add_argument("--through", type=date.fromisoformat, help="extend through closed UTC date YYYY-MM-DD")
    parser.add_argument("--record-next", action="store_true",
                        help="save a timestamped estimate for the open UTC day without seeing its outcome")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "link-rv")
    args = parser.parse_args()
    inputs = training()
    prior = replay(json.loads(OUT.read_text()), inputs) if OUT.exists() else None
    if args.fetch or args.through or args.record_next:
        previous_end = date.fromisoformat(prior["last"]) if prior else FIRST_END
        end = args.through or previous_end
        require(FIRST_END <= previous_end <= end < datetime.now(timezone.utc).date(),
                "cannot shorten the run or include an unfinished UTC day")
        result = rebuild(args.cache, end, inputs)
        if prior:
            verify(prior["days"], result["days"][:len(prior["days"])])
            verify(prior["inputs"]["anchor_sha256"], result["inputs"]["anchor_sha256"])
            for day, close in prior["inputs"]["btc_usd"].items():
                verify(close, result["inputs"]["btc_usd"][day], day)
            restore_tickets(result, inputs, prior.get("registered", []))
        if args.record_next:
            record_next(result, inputs, args.cache)
        if not prior or end > previous_end or len(result.get("registered", [])) > len(prior.get("registered", [])):
            payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
            replay(json.loads(payload), inputs)
            with tempfile.NamedTemporaryFile("w", dir=HERE, delete=False, encoding="utf-8") as tmp:
                tmp.write(payload)
            Path(tmp.name).replace(OUT)
    else:
        require(prior is not None, "no local report, run with --fetch")
        result = prior
    print(result["first"], "to", result["last"], "UTC")
    print(json.dumps(result["summary"], indent=2))
    for item in result.get("registered", []):
        if item["target"] > result["last"]:
            print("Pending (excluded from scores)", json.dumps(item, indent=2))


if __name__ == "__main__":
    main()
