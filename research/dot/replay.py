"""Reproduce the 2026 DOGE/BNB diagnostics from the published simulation logs."""

import argparse
import csv
import gzip
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
WINDOWS = {
    "JanMay": ("2026-01-01", "2026-05-31"),
    "late": ("2026-06-06", "2026-12-20"),
}
MODELS = ("cat", "xgb")


def read_table(filename):
    opener = gzip.open if filename.endswith(".gz") else open
    with opener(DATA / filename, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    if not math.isclose(actual, float(expected), abs_tol=1e-8, rel_tol=0):
        raise ValueError(f"{label}: {actual} != {expected}")


def verify_legacy():
    summary = {row["line_id"]: row for row in read_table("legacy.csv")}
    paths = {}
    for row in read_table("legacy-daily.csv.gz"):
        key = row.pop("line_id")
        daily = np.array(list(row.values()), dtype=float)
        check(len(daily) == 198 and key not in paths, key)
        close(daily.sum(), summary[key]["net"], key)
        paths[key] = daily
    check(len(paths) == 694 and paths.keys() == summary.keys(), "Legacy coverage")
    profits = [float(row["net"]) for row in summary.values()]
    covered = [key for key, row in summary.items() if row["block14_family_lo"]]

    # Each resample uses the same dates for every strategy, including correlated ones.
    matrix = np.stack([paths[key] for key in covered]).T
    rng = np.random.default_rng(20261222)
    starts = rng.integers(198, size=(4000, 15, 1))
    days = ((starts + np.arange(14)) % 198).reshape(4000, -1)[:, :198]
    counts = np.zeros((4000, 198))
    np.add.at(counts, (np.arange(4000)[:, None], days), 1)
    totals = matrix.sum(axis=0)
    sampled = counts @ matrix
    errors = sampled.std(axis=0, ddof=1)
    critical = np.quantile(np.max(np.abs((sampled - totals) / errors), axis=1), 0.95)
    lower = totals - critical * errors
    for key, bound in zip(covered, lower):
        close(bound, summary[key]["block14_family_lo"], key)
    unique = len({summary[key]["unique_path"] for key in covered})
    print(f"Архив: {len(paths)} строк, плюс {sum(x > 0 for x in profits)}, "
          f"минус {sum(x < 0 for x in profits)}, ноль {profits.count(0)}.")
    print(f"Полное покрытие: {len(covered)} строк, {unique} траекторий, "
          f"положительная общая нижняя граница у {sum(lower > 0)} строк.")


def verify_rules():
    # Map the original period names to the corresponding columns without pooling accounts.
    for bank, early_period, late_period, early_col, late_col in [
        ("h", "hard151", "known198", "стресс_доллары", "поздние_198_стресс"),
        ("u", "JanMay", "late", "Янв–май PnL $", "Июн–дек PnL $"),
    ]:
        totals = defaultdict(list)
        for row in read_table(f"{bank}-daily.csv.gz"):
            if row["case"] == "stress":
                totals[row["method"], row["period"]].append(float(row["net"]))
        positive = []
        for row in read_table(f"{bank}-rules.csv"):
            rule = row["ID"]
            if not rule.startswith(bank.upper()):
                continue
            early = totals[rule, early_period]
            late = totals[rule, late_period]
            check((len(early), len(late)) == (151, 198), rule)
            close(sum(early), row[early_col], rule)
            close(sum(late), row[late_col], rule)
            if sum(early) > 0 and sum(late) > 0:
                positive.append(rule)
        print(f"Плюс в обоих стресс-окнах, банк {bank.upper()}: {', '.join(positive)}")


def check_first_five():
    paired = {row["method"]: row for row in read_table("paired.csv")}
    check(len(paired) == 13, "Expected 13 paired replacements")
    trades = defaultdict(list)
    for row in read_table("paired-daily.csv.gz"):
        if row["closed"] == "1":
            key = row["method"], row["period"], row["arch"]
            trades[key].append((row["date"], float(row["net"])))
    for period in ("hard", "late"):
        positive = 0
        reversed_sign = 0
        for method, row in paired.items():
            for model in MODELS:
                path = sorted(trades[method, period, model])
                check(len(path) >= 5, f"{method} {period} {model}")
                total = sum(net for _, net in path)
                close(total, row[f"{period} base {model}"], method)
                if sum(net for _, net in path[:5]) > 0:
                    positive += 1
                    reversed_sign += total < 0
        print(f"{period}: из {2 * len(paired)} вариантов после пяти закрытий "
              f"в плюсе {positive}, из них к концу в минусе {reversed_sign}.")


def gate(row, model):
    """Apply the original admission threshold to the archived directional forecasts."""
    if row["lot_available"] != "True":
        return 0
    votes = {int(row[name]) for name in ("FR", "REV1", "MOM7")}
    margins = {}
    for direction, side in [(1, "L"), (-1, "S")]:
        value = float(row[f"{model}_mu{side}"])
        buffer = float(row[f"{model}_buffer{side}"])
        margins[direction] = value - buffer if direction in votes else -math.inf
    if margins[1] == margins[-1] or max(margins.values()) <= 0:
        return 0
    return max(margins, key=margins.get)


def verify_dispatcher(rows, period):
    start, end = (date.fromisoformat(d) for d in WINDOWS[period])
    expected_dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    check([date.fromisoformat(r["date"]) for r in rows] == expected_dates, period)
    balances = {model: 10.0 for model in MODELS}
    for row, day in zip(rows, expected_dates):
        for field in ("features_through", "fit_end"):
            check(date.fromisoformat(row[field]) <= day - timedelta(days=2), str(day))
        for model in MODELS:
            action = int(row[f"{model}_signal"])
            check(action == gate(row, model), f"{model} gate on {day}")
            # The matched timing comparison below has a LONG payoff only.
            check(action in (0, 1), f"Unsupported direction on {day}")
            status = row[f"{model}_status"]
            check((status == "WAIT") == (action == 0), f"{model} status on {day}")
            net = float(row[f"{model}_net"])
            if status != "closed":
                close(net, 0, f"{model} unfilled on {day}")
            balances[model] += net
            close(balances[model], row[f"{model}_cash_end"], f"{model} on {day}")


def verify_ledgers(daily):
    """Reconcile both training schedules and all cost cases, including rejected orders."""
    reference = {row["date"]: row for row in daily}
    ledgers = defaultdict(list)
    for row in read_table("dispatcher-daily.csv.gz"):
        key = row["epoch"], row["period"], row["case"], row["arch"]
        ledgers[key].append(row)
    schedules = ("legacy_quarterly_then_May31", "Dec30_fixed")
    expected = {(e, p, c, m) for e in schedules for p in WINDOWS
                for c in ("base", "stress", "native") for m in MODELS}
    check(ledgers.keys() == expected, "Missing or unexpected ledgers")
    for (epoch, period, case, model), rows in ledgers.items():
        dates = [r["date"] for r in daily if r["period"] == period]
        check([r["date"] for r in rows] == dates, f"Ledger dates {period}")
        cash = 10.0
        for r in rows:
            day = r["date"]
            ref = reference[day]
            check(ref["asset"] == r["asset"], f"Asset on {day}")
            close(cash, r["cash_start"], f"Cash at open {day}")
            net = float(r["gross"]) - float(r["fees"]) - float(r["spread"]) + float(r["funding"])
            close(net, r["net"], f"Costs on {day}")
            if r["status"] != "closed":
                close(net, 0, f"Unfilled on {day}")
            cash += net
            close(cash, r["cash_end"], f"Cash at close {day}")
            if epoch == schedules[0] and case == "base":
                for field in ("signal", "status"):
                    check(r[field] == ref[f"{model}_{field}"], f"{field} on {day}")
                close(net, ref[f"{model}_net"], f"Daily result {day}")
    print(f"Сверены счета диспетчера по журналам ({len(ledgers)}), "
          f"{sum(map(len, ledgers.values()))} дневных записей.")
    for epoch, case in [(schedules[0], "stress"), (schedules[1], "base")]:
        for model in MODELS:
            rows = ledgers[epoch, "late", case, model]
            trades = [float(r["net"]) for r in rows if r["status"] == "closed"]
            print(f"late {epoch} {case} {model} — {len(trades)} сделок, итог {sum(trades):+.4f}")


def timing_control(rows, model, draws, seed):
    """Randomize attempted entries in matched groups. Cancellations still count."""
    groups = defaultdict(list)
    for row in rows:
        votes = {row[name] for name in ("FR", "REV1", "MOM7")}
        key = (row["date"][:7], row["asset"], "1" in votes, "-1" in votes,
               row["lot_available"])
        groups[key].append(row)

    rng = np.random.default_rng(seed)
    random_net = np.zeros(draws)
    fixed_net = 0.0
    for _, group in sorted(groups.items()):
        selected = [r for r in group if r[f"{model}_signal"] == "1"]
        count = len(selected)
        if count == 0:
            continue
        fixed_net += sum(float(r["long_fixed_net"]) for r in selected)
        values = np.array([float(r["long_fixed_net"]) for r in group])
        # Select a uniform subset of dates without replacement in each schedule.
        ranks = rng.random((draws, len(group)))
        indices = np.argpartition(ranks, count - 1, axis=1)[:, :count]
        random_net += values[indices].sum(axis=1)

    share = (1 + np.count_nonzero(random_net >= fixed_net - 1e-8)) / (draws + 1)
    return fixed_net, np.median(random_net), share


def show_dispatcher(draws, seed):
    daily = list(read_table("dispatcher.csv"))
    check(len(daily) == 349, "Dispatcher coverage")
    verify_ledgers(daily)
    for period in WINDOWS:
        rows = [r for r in daily if r["period"] == period]
        verify_dispatcher(rows, period)
        print(f"\n{period} [{len(rows)} дней]")
        for model in MODELS:
            trades = [float(r[f"{model}_net"]) for r in rows if r[f"{model}_status"] == "closed"]
            first = sum(trades[:5]) if len(trades) >= 5 else None
            start = (f"первые 5 {first:+.4f} ({sum(t > 0 for t in trades[:5])}/5 в плюс)"
                     if first is not None else "серия из пяти ещё не набрана")
            trimmed = f", без трёх лучших {sum(sorted(trades)[:-3]):+.4f}" if len(trades) > 3 else ""
            print(f"{model}: сделок {len(trades)}, {start}, итог {sum(trades):+.4f}{trimmed}")
            fixed, median, share = timing_control(rows, model, draws, seed)
            print(f"  Отдельный бюджет на день: {fixed:+.4f}, медиана {median:+.4f}, "
                  f"доля расписаний не хуже {share:.2%}")
        common = [r for r in rows if r["cat_status"] == r["xgb_status"] == "closed"]
        gap = {r["date"]: float(r["cat_net"]) - float(r["xgb_net"]) for r in rows}
        best_day = max(gap, key=gap.get)
        print(f"Совместных закрытий {len(common)}, разница Cat − XGB {sum(gap.values()):+.4f}, "
              f"наибольшая прибавка {best_day} ({gap[best_day]:+.4f}), "
              f"разница без неё {sum(gap.values()) - gap[best_day]:+.4f}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=50_000, help="Random schedules per model and period")
    parser.add_argument("--seed", type=int, default=20261222, help="Timing simulation seed")
    args = parser.parse_args()
    if args.draws < 1 or args.seed < 0:
        parser.error("--draws must be positive and --seed must be nonnegative")
    verify_legacy()
    verify_rules()
    check_first_five()
    show_dispatcher(args.draws, args.seed)


if __name__ == "__main__":
    main()
