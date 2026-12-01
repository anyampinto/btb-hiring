"""Fit the Calibrated values, one sector at a time (SPEC.md, Section 4, "How the calibration
runs"; Changes #15, #19, #22).

    python3 calibration.py     # fits every sector in parallel; writes config.CALIBRATION_PATH
                               # and appends a table to config.CALIBRATION_LOG_PATH

Each value is paired with the one target it moves most (SPECS). Bisection fits one value at
a time, holding the others, in rounds, until every target is met or CALIBRATION_MAX_ROUNDS
pass. lambda and d_x move the same two targets, so they are solved together: for each
lambda tried, d_x is bisected to hit the interview rate, and lambda to hit applicants per
hire. A target that cannot be met within its value's bounds leaves the value at the nearest
bound and is reported as unreachable; no target is traded against another.
"""

import contextlib
import copy
import datetime
import hashlib
import inspect
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import config
import outcomes
import reward
import simulate

LEVELS = ["minor_misd", "serious_misd", "felony"]
FUNNEL = ("applicants_per_day", "resume_separation")        # solved together


def _spec(name, attribute, target, regime, direction, key=None, measure=None, log=False,
          integer=False, bound=None):
    return {"name": name, "attribute": attribute, "key": key, "target": target, "measure": measure or target,
            "regime": regime, "direction": direction, "log": log, "integer": integer, "bound": bound or name}


# The spec's pairing table: value -> (config attribute, its target, the run that measures it,
# and the direction raising the value moves the target; None = found numerically).
SPECS = [
    _spec("applicants_per_day", "APPLICANTS_PER_DAY", "applicants_per_hire", "R1", None, key="sector", log=True),
    _spec("resume_separation", "RESUME_SEPARATION", "applicant_to_interview", "R1", -1),
    _spec("offer_accept_rate", "OFFER_ACCEPT_RATE", "start_rate_no_record", "R2", +1),
    *[_spec(f"apply_rate_{level}", "APPLY_RATE", f"offer_share_{level}", "R2", +1, key=level, log=True,
            bound="apply_rate") for level in LEVELS],
    *[_spec(f"record_penalty_{level}", "RECORD_PENALTY", f"start_ratio_{level}", "R2", -1, key=level,
            bound="record_penalty") for level in LEVELS],
    _spec("screen_logit_scale", "SCREEN_LOGIT_SCALE", "record_effect", "R0", -1, log=True),
    _spec("group_b_penalty", "GROUP_B_PENALTY", "race_gap_R0", "R0", +1, measure="race_gap"),
    _spec("bias_kappa", "BIAS_KAPPA", "race_gap_R1", "R1", +1, measure="race_gap", log=True),
    _spec("days_to_interview", "DAYS_TO_INTERVIEW", "vacant_days_per_hire", "R1", +1, integer=True),
]
SPEC = {s["name"]: s for s in SPECS}
ATTRIBUTES = sorted({s["attribute"] for s in SPECS})


# --- Values in config ---------------------------------------------------------------------

def _key(spec, sector):
    return sector if spec["key"] == "sector" else spec["key"]


def _get(spec, sector):
    value = getattr(config, spec["attribute"])
    key = _key(spec, sector)
    return value[key] if key is not None else value


def _set(spec, sector, value):
    value = int(round(value)) if spec["integer"] else float(value)
    key = _key(spec, sector)
    if key is None:
        setattr(config, spec["attribute"], value)
    else:
        getattr(config, spec["attribute"])[key] = value


def current(sector):
    """Every calibrated value for one sector, as config holds it now."""
    return {s["name"]: _get(s, sector) for s in SPECS}


@contextlib.contextmanager
def use(sector, values):
    """Set the given values in config for one sector, and restore config afterwards."""
    originals = {attribute: getattr(config, attribute) for attribute in ATTRIBUTES}
    saved = {attribute: copy.deepcopy(value) for attribute, value in originals.items()}
    try:
        for name, value in values.items():
            _set(SPEC[name], sector, value)
        yield
    finally:
        for attribute, value in saved.items():
            original = originals[attribute]
            if isinstance(original, dict):            # restore in place: the same dict object
                original.clear()
                original.update(value)
                value = original
            setattr(config, attribute, value)


def bounds(name):
    """A value's bounds; "tau" stands for config.LOGIT_SCALE and "d" for the score separation."""
    low, high = config.CALIBRATION_BOUNDS[SPEC[name]["bound"]]
    low = config.LOGIT_SCALE if low == "tau" else low
    return low, simulate.score_separation() if high == "d" else high


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = [os.path.join(HERE, name) for name in
               ["simulate.py", "beliefs.py", "reward.py", "solver.py", "flows.py"]]
MODEL_FUNCTIONS = [outcomes.ratio, outcomes.audit, outcomes.regime_results, outcomes.funnel_targets]
# Settings the fit never reads: report-only outputs, the benchmark (not run in lean
# measurements), and the raw target tables, which enter through targets(sector) instead.
FINGERPRINT_IGNORES = {"INTERVIEW_HOURS", "BENCHMARK_LOGIT_SCALE", "CALIBRATION_TARGETS", "CAREERPLUG",
                       "QUALIFIED_CALLBACK_RATE"}


def _unfitted_keys():
    """The parts of fitted dicts that no value fits, e.g. APPLY_RATE["none"]."""
    out = {}
    for attribute in ATTRIBUTES:
        value = getattr(config, attribute)
        keys = {s["key"] for s in SPECS if s["attribute"] == attribute}
        if isinstance(value, dict) and "sector" not in keys:
            out[attribute] = {k: v for k, v in value.items() if k not in keys}
    return out


def inputs_fingerprint():
    """Everything a fit depends on besides the fitted values: the rest of config (paths and
    FINGERPRINT_IGNORES aside), the unfitted keys of fitted dicts, each sector's targets, the
    sector table, and the model code the measurement runs (MODEL_FILES, and the outcomes
    functions in MODEL_FUNCTIONS; the report's formatting is left out). A fit made with other
    inputs, or by a changed model, is stale."""
    settings = {k: getattr(config, k) for k in dir(config)
                if k.isupper() and k not in ATTRIBUTES and k not in FINGERPRINT_IGNORES
                and not k.endswith("_PATH")}
    settings["unfitted keys"] = _unfitted_keys()
    settings["targets"] = {name: targets(name) for name in pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"]}
    with open(config.SECTOR_OUTPUT_PATH) as f:
        sectors = f.read()
    code = []
    for path in MODEL_FILES:
        with open(path) as f:
            code.append(f.read())
    code += [inspect.getsource(function) for function in MODEL_FUNCTIONS]
    text = json.dumps(settings, sort_keys=True, default=str) + sectors + "".join(code)
    return hashlib.sha256(text.encode()).hexdigest()


# --- Targets and measurements -----------------------------------------------------------------

def targets(sector):
    """The published targets for one sector (SPEC.md Section 4), keyed by SPECS' target names."""
    t = config.CALIBRATION_TARGETS
    funnel = outcomes.funnel_targets(sector)
    goal = {"applicants_per_hire": funnel["applicants_per_hire"],
            "applicant_to_interview": funnel["applicant_to_interview"],
            "start_rate_no_record": t["start_rate_no_record"]["R2"],
            "record_effect": t["record_effect"]["R0"],
            "race_gap_R0": t["race_gap"]["R0"], "race_gap_R1": t["race_gap"]["R1"],
            "vacant_days_per_hire": reward.load_sector(sector)["time_to_fill_days"]}
    for level in LEVELS:
        goal[f"offer_share_{level}"] = t[f"offer_share_{level}"]["R2"]
        goal[f"start_ratio_{level}"] = t[f"start_ratio_{level}"]["R2"]
    return goal


_sector_targets = targets           # fit() takes a `targets` argument


def tolerance(target, goal):
    base = next((p for p in ("offer_share", "start_ratio", "race_gap") if target.startswith(p)), target)
    return max(config.CALIBRATION_TOLERANCE[base], config.CALIBRATION_RELATIVE_TOLERANCE * abs(goal))


_cache = {}


def measure(sector, values, regime):
    """The calibration numbers of one run, with these values (outcomes' lean path). Cached;
    the key holds every calibrated value, the ones not passed read from config."""
    values = {**current(sector), **values}
    key = (sector, regime, inputs_fingerprint(), tuple(sorted((k, float(v)) for k, v in values.items())))
    if key not in _cache:
        with use(sector, values):
            rewards = reward.sector_rewards(reward.load_sector(sector))
            _cache[key] = outcomes.regime_results(rewards, regime, lean=True)["calibration"]
    return _cache[key]


# --- Search -------------------------------------------------------------------------------------

def bisect(f, target, low, high, tol, log=False, max_iter=40):
    """Find v in [low, high] with f(v) within tol of target, for a monotone f (either way).

    A NaN measurement counts as overshooting: past the target, on the far side from the
    finite end. If the target lies outside [f(low), f(high)], the closer end is returned as
    unreachable; so it is when an end is NaN and no finite value ever crosses the target.
    Returns value, reached (f there), gap (reached - target), unreachable.
    """
    if log and low <= 0:
        raise ValueError(f"a log-scale search needs a positive lower bound, not {low}")
    to_x = math.log if log else (lambda v: v)
    to_v = math.exp if log else (lambda x: x)
    side = lambda fv, nan_side: nan_side if math.isnan(fv) else (1 if fv > target else -1)
    result = lambda v, fv, unreachable=False: {"value": v, "reached": fv, "gap": fv - target,
                                               "unreachable": unreachable}
    f_low, f_high = f(low), f(high)
    for v, fv in ((low, f_low), (high, f_high)):
        if not math.isnan(fv) and abs(fv - target) <= tol:
            return result(v, fv)
    finite_side = side(f_low, 0) if not math.isnan(f_low) else side(f_high, 0)
    nan_side = -finite_side if (math.isnan(f_low) or math.isnan(f_high)) else 1
    s_low, s_high = side(f_low, nan_side), side(f_high, nan_side)
    if s_low == s_high:                                     # the target is not inside the bracket
        ends = [(v, fv) for v, fv in ((low, f_low), (high, f_high)) if not math.isnan(fv)]
        v, fv = min(ends, key=lambda e: abs(e[1] - target)) if ends else (low, f_low)
        return result(v, fv, unreachable=True)
    best = min(((low, f_low), (high, f_high)), key=lambda e: abs(e[1] - target) if not math.isnan(e[1]) else math.inf)
    has_nan_end = math.isnan(f_low) or math.isnan(f_high)
    crossed = False                                         # a finite value past the target
    x_low, x_high = to_x(low), to_x(high)
    for _ in range(max_iter):
        v = to_v((x_low + x_high) / 2)
        fv = f(v)
        if not math.isnan(fv) and abs(fv - target) < abs(best[1] - target if not math.isnan(best[1]) else math.inf):
            best = (v, fv)
        if not math.isnan(fv) and abs(fv - target) <= tol:
            return result(v, fv)
        crossed = crossed or (not math.isnan(fv) and side(fv, nan_side) != finite_side)
        if side(fv, nan_side) == s_low:
            x_low = to_x(v)
        else:
            x_high = to_x(v)
    return result(*best, unreachable=has_nan_end and not crossed)


def _bracket(name, value, first_round):
    """The full bounds in the first round; later, a narrow bracket around the current value."""
    low, high = bounds(name)
    if first_round:
        return low, high
    if SPEC[name]["log"]:
        return max(low, value / 1.5), min(high, value * 1.5)
    width = 0.1 * (high - low)
    return max(low, value - width), min(high, value + width)


def _fit_one(sector, name, values, goal, first_round):
    spec = SPEC[name]
    f = lambda v: measure(sector, {**values, name: v}, spec["regime"])[spec["measure"]]
    target = goal[spec["target"]]
    if spec["integer"]:
        low, high = bounds(name)
        results = {v: f(v) for v in range(int(low), int(high) + 1)}
        finite = {v: r for v, r in results.items() if not math.isnan(r)}
        v = min(finite, key=lambda k: abs(finite[k] - target)) if finite else values[name]
        unreachable = bool(finite) and not (min(finite.values()) <= target <= max(finite.values()))
        return v, unreachable
    tol = tolerance(spec["target"], target)
    r = bisect(f, target, *_bracket(name, values[name], first_round), tol, log=spec["log"])
    if r["unreachable"] and not first_round:                 # the narrow bracket missed: widen
        r = bisect(f, target, *bounds(name), tol, log=spec["log"])
    return r["value"], r["unreachable"]


def _fit_funnel(sector, values, goal, first_round):
    """lambda and d_x together: for each lambda, d_x hits the interview rate; lambda hits
    applicants per hire."""
    lam, dx = SPEC["applicants_per_day"], SPEC["resume_separation"]
    inner = {}

    def per_hire(lam_value):
        g = lambda d: measure(sector, {**values, lam["name"]: lam_value, dx["name"]: d}, "R1")[dx["measure"]]
        target = goal[dx["target"]]
        r = bisect(g, target, *_bracket(dx["name"], values[dx["name"]], first_round),
                   tolerance(dx["target"], target), log=dx["log"])
        if r["unreachable"] and not first_round:
            r = bisect(g, target, *bounds(dx["name"]), tolerance(dx["target"], target), log=dx["log"])
        inner[lam_value] = (r["value"], r["unreachable"])
        return measure(sector, {**values, lam["name"]: lam_value, dx["name"]: r["value"]}, "R1")[lam["measure"]]

    target = goal[lam["target"]]
    tol = tolerance(lam["target"], target)
    r = bisect(per_hire, target, *_bracket(lam["name"], values[lam["name"]], first_round), tol, log=True)
    if r["unreachable"] and not first_round:
        r = bisect(per_hire, target, *bounds(lam["name"]), tol, log=True)
    return {lam["name"]: (r["value"], r["unreachable"]), dx["name"]: inner[r["value"]]}


def _best_round(history):
    """The index of the round with the fewest targets neither met nor unreachable; ties go
    to the later round."""
    open_targets = [sum(not (m["met"] or m["unreachable"]) for m in h["misses"].values()) for h in history]
    return max(range(len(history)), key=lambda i: (-open_targets[i], i))


def fit(sector, start=None, targets=None, names=None, max_rounds=None, verbose=True):
    """Fit the named values (all of them by default) for one sector. targets overrides
    published targets (e.g. synthetic ones in tests). Returns values, reached, targets,
    misses ({target: gap, met, unreachable}), rounds, and best_round. If the rounds run out
    before every target is met or unreachable, the best round's values are kept
    (_best_round), not the last round's."""
    names = list(names or SPEC)
    max_rounds = max_rounds or config.CALIBRATION_MAX_ROUNDS
    values = {**current(sector), **(start or {})}
    goal = {**_sector_targets(sector), **(targets or {})}
    fitted = [SPEC[n]["target"] for n in names]
    unreachable = {}
    misses = {}
    history = []
    for round_number in range(1, max_rounds + 1):
        first = round_number == 1
        if all(n in names for n in FUNNEL):
            for n, (v, flag) in _fit_funnel(sector, values, goal, first).items():
                values[n], unreachable[SPEC[n]["target"]] = v, flag
        for n in names:
            if n in FUNNEL and all(m in names for m in FUNNEL):
                continue
            values[n], unreachable[SPEC[n]["target"]] = _fit_one(sector, n, values, goal, first)
        misses = {}
        for target in fitted:
            spec = next(s for s in SPECS if s["target"] == target)
            reached = measure(sector, values, spec["regime"])[spec["measure"]]
            gap = reached - goal[target]
            met = (not math.isnan(gap)) and (abs(gap) <= tolerance(target, goal[target]) or
                                             (spec["integer"] and not unreachable[target]))
            misses[target] = {"reached": reached, "gap": gap, "met": bool(met),
                              "unreachable": bool(unreachable[target]) and not met}
        if verbose:
            missed = [t for t, m in misses.items() if not m["met"]]
            print(f"[{sector}] round {round_number}: {len(fitted) - len(missed)}/{len(fitted)} targets met"
                  + (f"; missing {', '.join(missed)}" if missed else ""), flush=True)
        history.append({"values": dict(values), "misses": misses})
        if all(m["met"] or m["unreachable"] for m in misses.values()):
            break
    best = _best_round(history)
    values, misses = history[best]["values"], history[best]["misses"]
    return {"values": values, "reached": {t: m["reached"] for t, m in misses.items()},
            "targets": {t: goal[t] for t in fitted}, "misses": misses, "rounds": round_number,
            "best_round": best + 1}


# --- All sectors, the results file, and the log ------------------------------------------------

def fit_sector(name):
    """One sector's fit (a top-level function, so sectors can run in parallel processes)."""
    return name, fit(name)


def format_run(record):
    lines = ["=" * 100, f"Calibration {record['date']}  (inputs {record['inputs'][:12]})",
             "Values fitted per sector (SPEC.md Section 4). Status: met, missed, or unreachable within the bounds.", ""]
    for name, res in record["sectors"].items():
        best = res.get("best_round", res["rounds"])
        lines.append(f"{name}: {res['rounds']} round(s)" + (f"; kept round {best}, the best" if best != res["rounds"] else ""))
        # "at bound": pinned at a bound with its target not met (a met value can sit on a bound)
        rows = [{"value": n, "fitted": v, "bounds": "{} to {}".format(*bounds(n)),
                 "at bound": v in bounds(n) and not res["misses"].get(SPEC[n]["target"], {"met": True})["met"]}
                for n, v in res["values"].items()]
        lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        rows = [{"target": t, "goal": res["targets"][t], "reached": m["reached"], "gap": m["gap"],
                 "status": "met" if m["met"] else ("unreachable" if m["unreachable"] else "missed")}
                for t, m in res["misses"].items()]
        lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        lines.append("")
    return "\n".join(lines)


def main(path=None, log_path=None):
    path, log_path = path or config.CALIBRATION_PATH, log_path or config.CALIBRATION_LOG_PATH
    names = list(pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"])
    with ProcessPoolExecutor(max_workers=len(names)) as pool:
        sectors = dict(pool.map(fit_sector, names))
    record = {"date": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "inputs": inputs_fingerprint(),
              "window_days": config.WINDOW_DAYS, "sectors": sectors}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=2, default=float)
    text = format_run(record)
    with open(log_path, "a") as f:
        f.write(text + "\n")
    print(text)
    print(f"Wrote {path}; appended to {log_path}")


if __name__ == "__main__":
    main()
