"""One-at-a-time sensitivity tests (SPEC.md, "Sensitivity tests", Changes #24, #31).

    python3 sensitivity.py

Each case moves one Section 3 value to one end of its range (or, for h, to a tested value),
refits every sector (or only the sectors ONLY_IN names), starting from the current fit, and
records what the law costs the employer and who gets hired. Every (case, sector) runs in its own
task in a process pool; the config changes are made inside the task, so each worker process sees
them. Writes RESULTS_PATH, appends a readable table to LOG_PATH, and saves each case as a run in
the run index (runs.py), labeled <setting>_<end> ("baseline" for the current fit).
"""

import contextlib
import copy
import datetime
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import calibration
import config
import outcomes
import reward
import runs

RESULTS_PATH = "results/sensitivity.json"
LOG_PATH = "results/sensitivity_runs.txt"
HEALTH = "Health care and social assistance"
CASES = [
    ("ramp_last_day", "low", {"RAMP_LAST_DAY": 42}),
    ("ramp_last_day", "high", {"RAMP_LAST_DAY": 340, "RAMP_SHAPE": "linear"}),
    ("ramp_1", "low", {"RAMP_1": 0.53}),
    ("ramp_1", "high", {"RAMP_1": 0.80}),
    ("quit_rate", "low", {"QUIT_RATE_MONTHLY": 0.020}),
    ("quit_rate", "high", {"QUIT_RATE_MONTHLY": 0.042}),
    ("days_to_offer", "low", {"DAYS_TO_OFFER": 1}),
    ("days_to_offer", "high", {"DAYS_TO_OFFER": 7}),
    ("check_cost", "low", {"CHECK_COST": 30}),
    ("check_cost", "high", {"CHECK_COST": 95}),
    ("record_rate_ratio", "low", {"RECORD_RATE_RATIO_B_TO_A": {"minor_misd": 2.0, "serious_misd": 2.0, "felony": 1.2}}),
    ("record_rate_ratio", "high", {"RECORD_RATE_RATIO_B_TO_A": {"minor_misd": 4.0, "serious_misd": 4.0, "felony": 6.0}}),
    ("penalty_spread", "low", {"PENALTY_SPREAD": 0.1}),                  # Change #26: no study, so both ends
    ("penalty_spread", "high", {"PENALTY_SPREAD": 0.4}),
    ("fire_multiplier_bad", "low", {"FIRE_MULTIPLIER_BAD_BY_SECTOR": {HEALTH: 1.0}}),   # 1.5, the top, is the base
    ("admit_rate", "0.8", {"ADMIT_RATE": 0.8}),     # h: no data anchors it; truthful (1.0) is the base (Change #31)
    ("admit_rate", "0.5", {"ADMIT_RATE": 0.5}),
    ("days_to_interview", "7", {"DAYS_TO_INTERVIEW": 7}),      # t_int: 3 is the base, the fast end (Change #39)
    ("days_to_interview", "14", {"DAYS_TO_INTERVIEW": 14}),
    ("screen_fixed", "0.67", {"SCREEN_LOGIT_SCALE": 0.67}),    # tau_screen fixed, not fitted (Change #39):
    ("screen_fixed", "1.11", {"SCREEN_LOGIT_SCALE": 1.11}),    # the lowest and highest sector fits
    ("check_false_alarm", "0.01", {"CHECK_FALSE_ALARM_RATE": 0.01}),   # phi: 0.03 is the base (Change #40)
    ("check_false_alarm", "0.05", {"CHECK_FALSE_ALARM_RATE": 0.05}),
    ("check_false_alarm", "0.10", {"CHECK_FALSE_ALARM_RATE": 0.10}),   # stress case: breaks Weiss's 6.7% flagged
]
ONLY_IN = {"fire_multiplier_bad": (HEALTH,)}       # the other sectors are at 1.0 already
NOT_FITTED = {"screen_fixed": ("screen_logit_scale",)}   # held at the case's value; its target becomes a check


def sectors():
    return list(pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"])


@contextlib.contextmanager
def override(changes):
    """Set config values (a dict value updates the dict's keys in place) and restore them afterwards."""
    saved = {k: copy.deepcopy(getattr(config, k)) for k in changes}
    try:
        for k, v in changes.items():
            if isinstance(v, dict):
                getattr(config, k).update(v)
            else:
                setattr(config, k, v)
        yield
    finally:
        for k, v in saved.items():
            current = getattr(config, k)
            if isinstance(v, dict):
                current.clear()
                current.update(v)
            else:
                setattr(config, k, v)


def summary(sector):
    """The costs and hires of one sector, R0 to R2, with config's current values."""
    rewards = reward.sector_rewards(reward.load_sector(sector))
    res = {regime: outcomes.regime_results(rewards, regime) for regime in ("R0", "R1", "R2")}
    row = {}
    for regime in ("R1", "R2"):
        row[f"cost_first_year_{regime}"] = (res["R0"]["J_eval"] - res[regime]["J_eval"]) * rewards["s"]
        row[f"cost_long_run_{regime}"] = (res["R0"]["outputs"]["long_run_per_year"]
                                          - res[regime]["outputs"]["long_run_per_year"]) * rewards["s"]
        row[f"group_b_hires_change_{regime}"] = outcomes.ratio(res[regime]["calibration"]["group_b_hires"],
                                                               res["R0"]["calibration"]["group_b_hires"]) - 1
    for regime, r in res.items():
        row[f"hires_with_record_{regime}"] = sum(r["outputs"]["hires_with_record_true"].values())
    row["long_run_surplus_R0"] = res["R0"]["outputs"]["long_run_per_year"] * rewards["s"]
    row["record_effect_R0"] = res["R0"]["calibration"]["record_effect"]     # a check when tau_screen is fixed
    return row


def run_case(setting, end, changes, sector, start):
    """Refit one sector with the changes made, then summarize it. The values NOT_FITTED names for
    this setting stay at the case's value (dropped from the start and from the fit)."""
    fixed = NOT_FITTED.get(setting, ())
    names = [n for n in calibration.SPEC if n not in fixed]
    start = {k: v for k, v in start.items() if k not in fixed}
    with override(changes):
        settings = {k: copy.deepcopy(getattr(config, k)) for k in changes}
        fitted = calibration.fit(sector, start=start, names=names, verbose=False, with_checks=False)
        with calibration.use(sector, fitted["values"]):
            row = summary(sector)
    misses = fitted["misses"]
    return {"setting": setting, "end": end, "sector": sector, "settings": settings,
            "values": fitted["values"], "rounds": fitted["rounds"], **row,
            "met": [t for t, m in misses.items() if m["met"]],
            "unreachable": [t for t, m in misses.items() if m["unreachable"]],
            "missed": [t for t, m in misses.items() if not (m["met"] or m["unreachable"])],
            "outside_error": [t for t, m in misses.items() if not m["within_error"]]}


def run_base(sector, start):
    """The current fit, summarized (no refit)."""
    with calibration.use(sector, start):
        row = summary(sector)
    return {"setting": "base", "end": "", "sector": sector, "settings": {}, "values": start,
            "rounds": 0, **row, "met": [], "unreachable": [], "missed": []}


def start_values(path=None):
    """Each sector's fitted values in the results file. Exits if the file is missing or stale: the
    base row and every refit start from it, so placeholders would make the whole run meaningless."""
    path = path or config.CALIBRATION_PATH
    if not os.path.exists(path):
        sys.exit(f"{path} is missing: run python3 calibration.py first")
    with open(path) as f:
        record = json.load(f)
    if record["inputs"] != calibration.inputs_fingerprint():
        sys.exit(f"{path} is stale (fitted with other inputs): rerun python3 calibration.py")
    return {name: res["values"] for name, res in record["sectors"].items()}


def attempt(f, args):
    """Run one task; a failure becomes an error row, so one bad case does not lose the run."""
    try:
        return f(*args)
    except Exception as error:                                   # recorded, then reported in the table
        sector = args[-2] if f is run_case else args[0]
        setting, end = (args[0], args[1]) if f is run_case else ("base", "")
        return {"setting": setting, "end": end, "sector": sector, "error": f"{type(error).__name__}: {error}"}


def label(setting, end):
    """A case's label in the run index: "baseline" for the base, else <setting>_<end>."""
    return "baseline" if setting == "base" else f"{setting}_{end}"


def format_run(rows, heading):
    lines = ["=" * 100, f"Sensitivity {heading} (SPEC.md, \"Sensitivity tests\")",
             "Dollars per opening: first year, and per year in the long run (R0 minus the regime). "
             "Hires with a true record, and the change in group B hires vs. R0, in percent.", ""]
    for sector in dict.fromkeys(r["sector"] for r in rows):
        table = [{"setting": r["setting"], "end": r["end"], "error": r["error"]} if "error" in r else
                 {"setting": r["setting"], "end": r["end"],
                  "1st yr R1 $": r["cost_first_year_R1"], "1st yr R2 $": r["cost_first_year_R2"],
                  "long run R1 $": r["cost_long_run_R1"], "long run R2 $": r["cost_long_run_R2"],
                  "record hires R0/R1/R2 %": "/".join(f"{100 * r[f'hires_with_record_{g}']:.1f}"
                                                     for g in ("R0", "R1", "R2")),
                  "B hires R1/R2 %": "/".join(f"{100 * r[f'group_b_hires_change_{g}']:+.0f}" for g in ("R1", "R2")),
                  "record effect R0 %": f"{100 * r['record_effect_R0']:+.0f}",
                  "targets met": f"{len(r['met'])}/{len(r['met']) + len(r['unreachable']) + len(r['missed'])}"
                                 if r["setting"] != "base" else "",
                  "unreachable or missed": ", ".join(r["unreachable"] + r["missed"]),
                  "outside study error": ", ".join(r.get("outside_error", []))}
                 for r in rows if r["sector"] == sector]
        lines.append(sector)
        lines.append(pd.DataFrame(table).to_string(index=False, float_format=lambda f: f"{f:,.0f}"))
        lines.append("")
    return "\n".join(lines)


def main(results_path=RESULTS_PATH, log_path=LOG_PATH, workers=None, calibration_path=None, runs_root=None):
    """Every case. workers 0 runs the tasks in this process (tests)."""
    names = sectors()
    order = {("base", ""): 0, **{(s, e): i + 1 for i, (s, e, _) in enumerate(CASES)}}
    start = start_values(calibration_path)
    tasks = [(run_base, (name, start.get(name, {}))) for name in names]
    tasks += [(run_case, (setting, end, changes, name, start.get(name, {})))
              for setting, end, changes in CASES for name in names if name in ONLY_IN.get(setting, names)]
    rows = []
    if workers == 0:
        rows = [attempt(f, args) for f, args in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 1)) as pool:
            futures = [pool.submit(attempt, f, args) for f, args in tasks]
            for done, future in enumerate(as_completed(futures), 1):
                row = future.result()
                rows.append(row)
                print(f"[{done}/{len(tasks)}] {row['sector']} {row['setting']} {row['end']}: "
                      + (row["error"] if "error" in row else
                         f"R2 costs ${row['cost_first_year_R2']:,.0f} first year, "
                         f"${row['cost_long_run_R2']:,.0f} a year long run"), flush=True)
    when = datetime.datetime.now()
    rows = sorted(rows, key=lambda r: (names.index(r["sector"]), order[(r["setting"], r["end"])]))
    run_ids = []
    for setting, end in order:                                   # one run in the index per case
        mine = [r for r in rows if (r["setting"], r["end"]) == (setting, end)]
        run = runs.start("sensitivity", label(setting, end), root=runs_root, when=when)
        runs.save(run, {"sensitivity.json": {"date": f"{when:%Y-%m-%d %H:%M:%S}", "rows": mine},
                        "summary.txt": format_run(mine, run["run_id"])})
        run_ids.append(run["run_id"])
    os.makedirs(os.path.dirname(results_path) or ".", exist_ok=True)
    with open(results_path, "w") as f:
        json.dump({"date": f"{when:%Y-%m-%d %H:%M:%S}", "runs": run_ids, "rows": rows}, f, indent=2, default=float)
    text = format_run(rows, f"{when:%Y-%m-%d %H:%M:%S}, runs {run_ids[0]} to {run_ids[-1]}")
    with open(log_path, "a") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
