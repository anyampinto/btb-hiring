"""One-at-a-time sensitivity tests (SPEC.md, "Sensitivity tests", Changes #24, #31, #39-#42).

    python3 sensitivity.py                 # here, in a process pool
    modal run modal_sensitivity.py         # on Modal, one container per task

Each case changes one value (or, for apply_rate, fits alpha_apply to Weiss's offer shares), refits
every sector (or only the sectors ONLY_IN names), starting from the current fit, and records what the
law costs the employer and who gets hired. Every (case, sector) is its own task; the config changes
are made inside the task, so each worker process sees them. Writes RESULTS_PATH, appends a readable
table to LOG_PATH, and saves each case as a run in the run index (runs.py), labeled <setting>_<end>
("baseline" for the current fit).
"""

import contextlib
import copy
import datetime
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import calibration
import config
import outcomes
import reward
import runs

RESULTS_PATH = "results/sensitivity.json"
LOG_PATH = "results/sensitivity_runs.txt"
PARTIAL_PATH = "results/sensitivity_partial.json"   # the rows so far, rewritten as each task ends (Change #45)
HEALTH = "Health care and social assistance"
CASES = [
    ("apply_rate", "weiss", {}),          # alpha_apply fitted to Weiss's R2 offer shares (Change #41)
    ("screen_fixed", "0.67", {"SCREEN_LOGIT_SCALE": 0.67}),    # tau_screen fixed, not fitted (Change #39):
    ("screen_fixed", "1.11", {"SCREEN_LOGIT_SCALE": 1.11}),    # the lowest and highest sector fits
    ("days_to_interview", "7", {"DAYS_TO_INTERVIEW": 7}),      # t_int: 3 is the base, the fast end (Change #39)
    ("check_false_alarm", "0.05", {"CHECK_FALSE_ALARM_RATE": 0.05}),   # phi: 0.03 is the base; 0.05 is the
                                                                       # most Weiss's 6.7% flagged allows (#40)
    ("admit_rate", "0.5", {"ADMIT_RATE": 0.5}),     # h: no data anchors it; truthful (1.0) is the base (Change #31)
    ("record_rate_ratio", "nj_low", {"RECORD_RATE_RATIO_B_TO_A":     # the low end of New Jersey's ratios
                                     {"minor_misd": 2.0, "serious_misd": 2.0, "felony": 4.0}}),
]
ONLY_IN = {}                                        # setting: the only sectors it runs in (none at present)
NOT_FITTED = {"screen_fixed": ("screen_logit_scale",)}   # held at the case's value; its target becomes a check
EXTRA_FITTED = {"apply_rate": tuple(f"apply_rate_{level}" for level in calibration.LEVELS)}   # beyond SPEC

def _tau_starts(start):
    """The polish starts around the saved tau_screen (Change #45): the saved value times each of
    config.SENSITIVITY_START_FACTORS, in its bounds. The saved value itself is added by the fit when the
    rounds are skipped, and here when they are not. tau_screen is searched on a log scale, so the starts
    sit evenly on either side of each sector's own fit. Without a saved value, 0.5 and 1.0 (Change #42)."""
    tau = start.get("screen_logit_scale")
    if not tau:
        return (0.5, 1.0)
    low, high = calibration.bounds("screen_logit_scale")
    return tuple(min(max(tau * f, low), high) for f in config.SENSITIVITY_START_FACTORS)


def _lambda_cap():
    low, _ = config.CALIBRATION_BOUNDS["applicants_per_day"]
    return {"CALIBRATION_BOUNDS": {"applicants_per_day": (low, config.SENSITIVITY_MAX_APPLICANTS_PER_DAY)}}


def refit_settings(start):
    """Every refit's settings (Changes #42, #45): the polish starts around the saved tau_screen, and
    lambda capped at config.SENSITIVITY_MAX_APPLICANTS_PER_DAY (far starts stall at the calibration's cap
    of 40, where every solve is slowest)."""
    return {"CALIBRATION_POLISH_STARTS": {"screen_logit_scale": _tau_starts(start)}, **_lambda_cap()}


def rounds_first_settings(start):
    """A second try (Change #43): the rounds run from the current fit, as for a fixed tau_screen, then the
    polish from the current fit's tau_screen and the starts around it. For a refit that met fewer targets
    than the base fit: going straight to the polish from the base fit fails when a case moves the fit far."""
    tau = start.get("screen_logit_scale")
    starts = tuple(dict.fromkeys([*([tau] if tau else []), *_tau_starts(start)]))
    return {"CALIBRATION_SKIP_ROUNDS_FROM_SAVED": False,
            "CALIBRATION_POLISH_STARTS": {"screen_logit_scale": starts}, **_lambda_cap()}


def starts_agreeing(starts, names):
    """How many polish starts agree with the best one (Change #45): no error, as many targets met, and
    every fitted value within config.SENSITIVITY_AGREE_TOLERANCE of its search range (calibration._scale:
    log values on a log scale). Returns (agreeing, finished), or None without polish starts."""
    done = [s for s in starts if "error" not in s]
    if not done:
        return None
    best = done[0]                                               # starts come best first

    def position(n, v):
        forward, _, low, high = calibration._scale(n)
        return (forward(max(v, calibration.bounds(n)[0])) - low) / (high - low)

    same = lambda s: s["met"] == best["met"] and all(
        abs(position(n, s["values"][n]) - position(n, best["values"][n])) <= config.SENSITIVITY_AGREE_TOLERANCE
        for n in names)
    return sum(same(s) for s in done), len(done)


def machine():
    """Where a task ran, for reading its time: the platform, its cores and the polish start processes."""
    return {"platform": platform.platform(), "cores": os.cpu_count(),
            "start_workers": config.CALIBRATION_START_WORKERS}


def sectors():
    """The sectors the tests run in (config.SENSITIVITY_SECTORS, in the sector table's order; Change #45)."""
    return [n for n in pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"] if n in config.SENSITIVITY_SECTORS]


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


def run_case(setting, end, changes, sector, start, rounds_first=False):
    """Refit one sector with the changes made, then summarize it. The values NOT_FITTED names for
    this setting stay at the case's value (dropped from the start and from the fit). The values
    EXTRA_FITTED names are fitted first on their own, the rest held at the current fit; then
    everything is refitted together from there, so the rounds are skipped as for a saved fit.
    rounds_first: the second try's settings (rounds_first_settings) instead of refit_settings. The fit's
    best so far is kept in a progress file as it goes, and the row records the seconds the task and each
    polish start took, and how many starts agree (Change #45)."""
    began = time.time()
    fixed = NOT_FITTED.get(setting, ())
    extra = list(EXTRA_FITTED.get(setting, ()))
    names = [n for n in calibration.SPEC if n not in fixed] + extra
    start = {k: v for k, v in start.items() if k not in fixed}
    changes = {**(rounds_first_settings(start) if rounds_first else refit_settings(start)), **changes}
    progress = calibration.progress_path(sector, os.path.join(
        "sensitivity", label(setting, end) + ("_rounds_first" if rounds_first else "")))
    with override(changes):
        settings = {k: copy.deepcopy(getattr(config, k)) for k in changes}
        first_rounds = 0
        if extra:
            first = calibration.fit(sector, start=start, names=extra, verbose=False, with_checks=False)
            start, first_rounds = {**start, **{n: first["values"][n] for n in extra}}, first["rounds"]
        fitted = calibration.fit(sector, start=start, names=names, verbose=False, with_checks=False,
                                 progress=progress)
        with calibration.use(sector, fitted["values"]):
            row = summary(sector)
    misses = fitted["misses"]
    agree = starts_agreeing(fitted.get("starts", []), names)
    return {"setting": setting, "end": end, "sector": sector, "settings": settings,
            "values": fitted["values"], "rounds": fitted["rounds"], "first_rounds": first_rounds,
            "rounds_first": rounds_first,
            "starts": [{"start": s["start"], "met": s["met"], "seconds": s.get("seconds"),
                        **({"error": s["error"]} if "error" in s else {})} for s in fitted.get("starts", [])],
            "starts_agreeing": agree[0] if agree else None, "starts_finished": agree[1] if agree else None,
            "seconds": round(time.time() - began, 1), "fit_seconds": fitted.get("seconds"), "machine": machine(),
            **row,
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
        return failed(f, args, error)


def failed(f, args, error):
    """The error row of a task that raised (here, or on Modal when its container failed)."""
    sector = args[3] if f is run_case else args[0]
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
                  "starts agree": f"{r['starts_agreeing']}/{r['starts_finished']}"
                                  if r.get("starts_finished") else "",
                  "min": r["seconds"] / 60 if r.get("seconds") is not None else float("nan"),
                  "targets met": f"{len(r['met'])}/{len(r['met']) + len(r['unreachable']) + len(r['missed'])}"
                                 if r["setting"] != "base" else "",
                  "unreachable or missed": ", ".join(r["unreachable"] + r["missed"]),
                  "outside study error": ", ".join(r.get("outside_error", []))}
                 for r in rows if r["sector"] == sector]
        lines.append(sector)
        lines.append(pd.DataFrame(table).to_string(index=False, float_format=lambda f: f"{f:,.0f}"))
        lines.append("")
    return "\n".join(lines)


def tasks(calibration_path=None):
    """Every (function, args) to run: the base row of each sector, then each case in each sector."""
    names = sectors()
    start = start_values(calibration_path)
    jobs = [(run_base, (name, start.get(name, {}))) for name in names]
    jobs += [(run_case, (setting, end, changes, name, start.get(name, {})))
             for setting, end, changes in CASES for name in names if name in ONLY_IN.get(setting, names)]
    return jobs


def report(row, done, total):
    print(f"[{done}/{total}] {row['sector']} {row['setting']} {row['end']}: "
          + (row["error"] if "error" in row else
             f"R2 costs ${row['cost_first_year_R2']:,.0f} first year, "
             f"${row['cost_long_run_R2']:,.0f} a year long run"), flush=True)


def save(rows, results_path=RESULTS_PATH, log_path=LOG_PATH, runs_root=None):
    """Sort the rows, save each case as a run in the index, write results_path and append to log_path."""
    names = sectors()
    order = {("base", ""): 0, **{(s, e): i + 1 for i, (s, e, _) in enumerate(CASES)}}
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


def main(results_path=RESULTS_PATH, log_path=LOG_PATH, workers=None, calibration_path=None, runs_root=None):
    """Every case. workers 0 runs the tasks in this process (tests)."""
    jobs = tasks(calibration_path)
    rows = []
    if workers == 0:
        rows = [attempt(f, args) for f, args in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 1)) as pool:
            futures = [pool.submit(attempt, f, args) for f, args in jobs]
            for done, future in enumerate(as_completed(futures), 1):
                rows.append(future.result())
                report(rows[-1], done, len(jobs))
                calibration.save_progress(PARTIAL_PATH, {"final": False, "rows": rows})   # the rows so far
    save(rows, results_path, log_path, runs_root)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--rows":           # rows from modal_sensitivity.py
        with open(sys.argv[2]) as f:
            save(json.load(f))
    else:
        main()
