"""Проверка календарей по сохранённым прогнозам. Запуск python3 verify.py."""
from collections import defaultdict
import csv
from datetime import date, timedelta
from math import floor, inf, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def near(a, b, label):
    check(isclose(float(a), float(b), abs_tol=1e-8, rel_tol=0), f"{label} {a} != {b}")


def decide(r):
    if r["lot_available"] != "True":
        return 0
    votes = {int(r[n]) for n in ("FR", "REV1", "MOM7")}
    long = float(r["muL"]) - float(r["bufferL"]) if 1 in votes else -inf
    short = float(r["muS"]) - float(r["bufferS"]) if -1 in votes else -inf
    if max(long, short) <= 0 or long == short:
        return 0
    return 1 if long > short else -1


def resized(r, budget):
    # Three account-constrained orders in the reverse calendar. All three are DOGE.
    ref, opening, closing = (float(r[k + "_for_resize"]) for k in ("ref", "open", "close"))
    qty = 10 * floor(budget / ref / 10 + 1e-11)
    check(r["asset"] == "DOGE" and qty >= 100 and qty * opening <= budget + 1e-10, r["date"])
    near(qty, r["qty_for_resize"], "lot")
    entry, exit_ = qty * opening, qty * closing
    fees = sum(floor(v * .00035 * 1e6 + 1e-10) / 1e6 for v in (entry, exit_))
    for k, v in (("gross", exit_ - entry), ("fees", fees), ("spread", (entry + exit_) / 10000)):
        near(v, r[k], k)


def key(r):
    return r["period"], r["model"], r["calendar"]


details = defaultdict(list)
for row in read("daily.csv"):
    details[key(row)].append(row)
summary = read("summary.csv")
check(len(details) == len(summary) == 8 and details.keys() == set(map(key, summary)), "accounts")
for record in summary:
    rows = sorted(details[key(record)], key=lambda r: r["date"])
    when, model, cal = key(record)
    start, count = (date(2026, 1, 1), 151) if when == "JanMay" else (date(2026, 6, 6), 198)
    check(len(rows) == count == int(record["days"]), "session count")
    balance = 10.0
    attempts = wins = closed = 0
    for i, row in enumerate(rows):
        day = start + timedelta(days=i)
        check(row["date"] == day.isoformat(), "day")
        for field in ("features_through", "fit_end"):
            check(date.fromisoformat(row[field]) <= day - timedelta(days=2), field)
        asset = "DOGE" if ((i % 2 == 0) == (cal == "DOGE_first")) else "BNB"
        check(row["asset"] == asset, "asset")
        signal = decide(row)
        check(signal == int(row["signal"]) and signal in (0, 1), "signal " + str(day))
        check((signal == 0) == (row["status"] == "WAIT"), "WAIT")
        near(balance, row["cash_start"], "start")
        budget = min(9.90, balance / 1.0009)
        near(budget, row["budget"], "budget")
        if cal == "BNB_first" and signal and budget < 9.9:
            resized(row, budget)
        profit = float(row["gross"]) - float(row["fees"]) - float(row["spread"])
        if row["status"] != "closed":
            near(profit, 0, "unfilled")
        if budget == 9.9:
            near(profit, row["net_with_daily_reset"], "full budget")
        near(profit, row["net"], "net")
        balance += profit
        near(balance, row["cash_end"], "end")
        attempts += int(signal == 1)
        closed += int(row["status"] == "closed")
        wins += int(profit > 0)
    for k, v in (("attempts", attempts), ("closed", closed), ("wins", wins),
                 ("balance", balance), ("net", balance - 10)):
        near(v, record[k], k)
    for k in ("gross", "fees", "spread", "net_with_daily_reset"):
        near(sum(float(x[k]) for x in rows), record[k], k)
    print(f"{when:7} {model:8} {cal:10}  {closed:2} closed   P&L {balance - 10:+.6f}")
print("OK —", sum(map(len, details.values())), "daily rows")

