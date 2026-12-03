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

Two worlds (SPEC.md, Changes #24, #25): `audit` fits omega and kappa to Agan and Starr's audit
numbers; `hiring_max` fits them to the top of the 95% interval of Weiss's R0 -> R2 offer change and
to Doleac and Hansen's R0 -> R1 change in group B hires. (Weiss's best guess, a small fall, needs
omega = 0, where the box is never read and every cost is $0, so it is not fitted.)

If a target is still missed after the rounds, a joint polish (Levenberg-Marquardt) moves the
continuous values together; a value it pins at a bound with its own target missed is frozen there
and its target reported as unreachable, so no target is traded against another (Change #27).

Each target is also judged against the study's own margin of error (within_error), which never
changes a fit.

    python3 calibration.py hiring_max     # one world; the default is audit
"""

import contextlib
import copy
import datetime
import hashlib
import inspect
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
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
            "regime": regime, "direction": direction, "log": log, "integer": integer, "bound": bound or name,
            "change": None}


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
    _spec("box_attention", "BOX_ATTENTION", "record_effect", "R0", +1),                    # Change #24
    _spec("group_b_penalty", "GROUP_B_PENALTY", "race_gap_R0", "R0", +1, measure="race_gap"),
    _spec("bias_kappa", "BIAS_KAPPA", "race_gap_R1", "R1", +1, measure="race_gap", log=True),
    _spec("days_to_interview", "DAYS_TO_INTERVIEW", "vacant_days_per_hire", "R1", +1, integer=True),
]
SPEC = {s["name"]: s for s in SPECS}
ATTRIBUTES = sorted({s["attribute"] for s in SPECS})

# The worlds (SPEC.md, Change #24): the same values, two of them paired with other targets. A
# target over two regimes is the change from the first to the second: a difference, or a ratio - 1.
WORLDS = ("audit", "hiring_max")
WEISS = {"target": "offer_change_any_record", "measure": "offer_share_any_record", "regime": ("R0", "R2"),
          "change": "difference", "direction": +1}
DOLEAC_HANSEN = {"target": "group_b_hires_change", "measure": "group_b_hires", "regime": ("R0", "R1"),
                  "change": "ratio", "direction": -1}
WORLD_SPECS = {
    "audit": {},
    "hiring_max": {"box_attention": {**WEISS, "target": "offer_change_any_record_max"},
                   "bias_kappa": DOLEAC_HANSEN},
}
FLAT = 1e-9          # a target that moves less than this across a value's bounds is flat


def spec(name, world="audit"):
    """One value's pairing in a world."""
    return {**SPEC[name], **WORLD_SPECS[world].get(name, {})}


def path(world="audit"):
    """The world's results file."""
    return {"audit": config.CALIBRATION_PATH, "hiring_max": config.CALIBRATION_HIRING_MAX_PATH}[world]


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
    """A value's bounds; "d" stands for the score separation."""
    low, high = config.CALIBRATION_BOUNDS[SPEC[name]["bound"]]
    return low, simulate.score_separation() if high == "d" else high


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = [os.path.join(HERE, name) for name in
               ["simulate.py", "beliefs.py", "reward.py", "solver.py", "flows.py"]]
MODEL_FUNCTIONS = [outcomes.ratio, outcomes.audit, outcomes.regime_results, outcomes.funnel_targets]
# Settings the fit never reads: report-only outputs, the benchmark (not run in lean
# measurements), and the raw target tables, which enter through targets(sector) instead.
FINGERPRINT_IGNORES = {"INTERVIEW_HOURS", "BENCHMARK_LOGIT_SCALE", "CALIBRATION_TARGETS", "CAREERPLUG",
                       "QUALIFIED_CALLBACK_RATE", "CALIBRATION_STANDARD_ERRORS"}   # the last only judges a fit


def _unfitted_keys():
    """The parts of fitted dicts that no value fits, e.g. APPLY_RATE["none"]."""
    out = {}
    for attribute in ATTRIBUTES:
        value = getattr(config, attribute)
        keys = {s["key"] for s in SPECS if s["attribute"] == attribute}
        if isinstance(value, dict) and "sector" not in keys:
            out[attribute] = {k: v for k, v in value.items() if k not in keys}
    return out


def inputs_fingerprint(world="audit"):
    """Everything a fit depends on besides the fitted values: the rest of config (paths and
    FINGERPRINT_IGNORES aside), the unfitted keys of fitted dicts, each sector's targets, the
    sector table, and the model code the measurement runs (MODEL_FILES, and the outcomes
    functions in MODEL_FUNCTIONS; the report's formatting is left out). A fit made with other
    inputs, or by a changed model, or for another world, is stale."""
    settings = {k: getattr(config, k) for k in dir(config)
                if k.isupper() and k not in ATTRIBUTES and k not in FINGERPRINT_IGNORES
                and not k.endswith("_PATH")}
    settings["unfitted keys"] = _unfitted_keys()
    settings["targets"] = {name: targets(name) for name in pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"]}
    if world != "audit":                     # the audit world's pairings are SPECS themselves
        settings["world"] = {"name": world, "specs": WORLD_SPECS[world]}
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
            "vacant_days_per_hire": reward.load_sector(sector)["time_to_fill_days"],
            "offer_change_any_record": t["offer_change_any_record"]["R0->R2"],
            "offer_change_any_record_max": t["offer_change_any_record_max"]["R0->R2"],
            "group_b_hires_change": t["group_b_hires_change"]["R1"]}
    for level in LEVELS:
        goal[f"offer_share_{level}"] = t[f"offer_share_{level}"]["R2"]
        goal[f"start_ratio_{level}"] = t[f"start_ratio_{level}"]["R2"]
    return goal


_sector_targets = targets           # fit() takes a `targets` argument


def tolerance(target, goal):
    base = next((p for p in ("offer_share", "offer_change", "start_ratio", "race_gap") if target.startswith(p)),
                target)
    return max(config.CALIBRATION_TOLERANCE[base], config.CALIBRATION_RELATIVE_TOLERANCE * abs(goal))


def within_error(target, goal, got):
    """Whether a reached number is inside the study's own margin of error: within 2 standard errors
    where the study reports one (config.CALIBRATION_STANDARD_ERRORS), else within the tolerance."""
    if math.isnan(got):
        return False
    se = config.CALIBRATION_STANDARD_ERRORS.get(target)
    return abs(got - goal) <= (2 * se if se is not None else tolerance(target, goal))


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


def reached(sector, values, s):
    """The number a pairing s measures: one run's, or the change between two regimes' runs."""
    if isinstance(s["regime"], tuple):
        before, after = (measure(sector, values, r)[s["measure"]] for r in s["regime"])
        return after - before if s["change"] == "difference" else outcomes.ratio(after, before) - 1
    return measure(sector, values, s["regime"])[s["measure"]]


# --- Search -------------------------------------------------------------------------------------

def bisect(f, target, low, high, tol, log=False, max_iter=40):
    """Find v in [low, high] with f(v) within tol of target, for a monotone f (either way).

    A NaN measurement counts as overshooting: past the target, on the far side from the
    finite end. If the target lies outside [f(low), f(high)], the closer end is returned as
    unreachable; so it is when an end is NaN and no finite value ever crosses the target. A flat
    f (the ends within FLAT of each other) is unreachable and flagged flat: the caller keeps its value.
    Returns value, reached (f there), gap (reached - target), unreachable, flat.
    """
    if log and low <= 0:
        raise ValueError(f"a log-scale search needs a positive lower bound, not {low}")
    to_x = math.log if log else (lambda v: v)
    to_v = math.exp if log else (lambda x: x)
    side = lambda fv, nan_side: nan_side if math.isnan(fv) else (1 if fv > target else -1)
    result = lambda v, fv, unreachable=False, flat=False: {"value": v, "reached": fv, "gap": fv - target,
                                                           "unreachable": unreachable, "flat": flat}
    f_low, f_high = f(low), f(high)
    for v, fv in ((low, f_low), (high, f_high)):
        if not math.isnan(fv) and abs(fv - target) <= tol:
            return result(v, fv)
    if not (math.isnan(f_low) or math.isnan(f_high)) and abs(f_high - f_low) <= FLAT:
        return result(low, f_low, unreachable=True, flat=True)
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


def _fit_one(sector, name, values, goal, first_round, world="audit"):
    spec_ = spec(name, world)
    f = lambda v: reached(sector, {**values, name: v}, spec_)
    target = goal[spec_["target"]]
    if spec_["integer"]:
        low, high = bounds(name)
        results = {v: f(v) for v in range(int(low), int(high) + 1)}
        finite = {v: r for v, r in results.items() if not math.isnan(r)}
        v = min(finite, key=lambda k: abs(finite[k] - target)) if finite else values[name]
        unreachable = bool(finite) and not (min(finite.values()) <= target <= max(finite.values()))
        return v, unreachable
    tol = tolerance(spec_["target"], target)
    r = bisect(f, target, *_bracket(name, values[name], first_round), tol, log=spec_["log"])
    if r["unreachable"] and not first_round:                 # the narrow bracket missed: widen
        r = bisect(f, target, *bounds(name), tol, log=spec_["log"])
    if r["flat"]:                                            # nothing in the bounds moves it
        return values[name], True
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


POLISH_PASSES = 3          # freeze the values pinned at a bound, then solve the rest again
POLISH_STEP = 0.01         # finite-difference step: 1% of a value's range, or of its log


def _misses(sector, values, goal, pairing, unreachable):
    """Each target's reached value, gap, and whether it is met, unreachable, and within the
    study's own margin of error."""
    out = {}
    for target, s in pairing.items():
        got = reached(sector, values, s)
        gap = got - goal[target]
        met = (not math.isnan(gap)) and (abs(gap) <= tolerance(target, goal[target]) or
                                         (s["integer"] and not unreachable[target]))
        out[target] = {"reached": got, "gap": gap, "met": bool(met),
                       "unreachable": bool(unreachable[target]) and not met,
                       "within_error": within_error(target, goal[target], got)}
    return out


def _scale(name):
    """A value's position on its search scale (log or linear over its bounds), and back."""
    low, high = bounds(name)
    if SPEC[name]["log"]:
        return math.log, math.exp, math.log(low), math.log(high)
    return (lambda v: (v - low) / (high - low)), (lambda z: low + z * (high - low)), 0.0, 1.0


def _solve_together(sector, values, goal, specs):
    """Levenberg-Marquardt on these values at once, each residual in units of its target's
    tolerance, clipped to the bounds. Stops when every residual is within half a tolerance."""
    scales = [_scale(s["name"]) for s in specs]
    low = np.array([sc[2] for sc in scales])
    high = np.array([sc[3] for sc in scales])
    to_values = lambda z: {**values, **{s["name"]: sc[1](zi) for s, sc, zi in zip(specs, scales, z)}}
    def residuals(z):
        v = to_values(z)
        return np.array([(reached(sector, v, s) - goal[s["target"]]) / tolerance(s["target"], goal[s["target"]])
                         for s in specs])
    z = np.clip([sc[0](values[s["name"]]) for s, sc in zip(specs, scales)], low, high)
    r, damping = residuals(z), 1e-2
    for _ in range(config.CALIBRATION_POLISH_STEPS):
        if not np.all(np.isfinite(r)) or np.max(np.abs(r)) <= 0.5:
            break
        jac = np.zeros((len(specs), len(specs)))
        for j in range(len(specs)):
            h = POLISH_STEP if z[j] + POLISH_STEP <= high[j] else -POLISH_STEP
            moved = z.copy()
            moved[j] += h
            jac[:, j] = (residuals(moved) - r) / h
        normal = jac.T @ jac
        for _ in range(6):                                    # raise the damping until a step helps
            step = np.linalg.solve(normal + damping * np.diag(np.diag(normal)) + 1e-9 * np.eye(len(specs)),
                                   -jac.T @ r)
            tried = np.clip(z + step, low, high)
            r_tried = residuals(tried)
            if np.all(np.isfinite(r_tried)) and np.linalg.norm(r_tried) < np.linalg.norm(r):
                z, r, damping = tried, r_tried, max(damping / 3, 1e-6)
                break
            damping *= 4
        else:
            break
    at_bound = {s["name"] for s, zi, lo, hi in zip(specs, z, low, high) if min(zi - lo, hi - zi) <= 1e-9}
    return to_values(z), {s["name"] for s, ri in zip(specs, r) if s["name"] in at_bound and abs(ri) > 1}


def _out_of_reach(sector, values, goal, s):
    """Whether s's own value cannot meet its target anywhere in its bounds, the others held."""
    target, tol = goal[s["target"]], tolerance(s["target"], goal[s["target"]])
    ends = [reached(sector, {**values, s["name"]: v}, s) for v in bounds(s["name"])]
    return not (min(ends) - tol <= target <= max(ends) + tol)


def _polish(sector, values, goal, pairing):
    """The joint polish (SPEC.md, Change #27): the continuous values solved together. A value left
    at a bound with its own target missed is frozen there, but only if it cannot reach that target
    on its own (an out-of-reach target can drag other values to their bounds too); the rest are
    solved again. Returns the values and the frozen values' names."""
    continuous = [s for s in pairing.values() if not s["integer"]]
    frozen = set()
    for _ in range(POLISH_PASSES):
        free = [s for s in continuous if s["name"] not in frozen]
        if not free:
            break
        values, pinned = _solve_together(sector, values, goal, free)
        stuck = {s["name"] for s in free if s["name"] in pinned and _out_of_reach(sector, values, goal, s)}
        if not stuck:
            break
        frozen |= stuck
    return values, frozen


def _best_round(history):
    """The index of the round with the fewest targets neither met nor unreachable; ties go
    to the later round."""
    open_targets = [sum(not (m["met"] or m["unreachable"]) for m in h["misses"].values()) for h in history]
    return max(range(len(history)), key=lambda i: (-open_targets[i], i))


def fit(sector, start=None, targets=None, names=None, max_rounds=None, verbose=True, world="audit"):
    """Fit the named values (all of them by default) for one sector. targets overrides
    published targets (e.g. synthetic ones in tests). Returns values, reached, targets,
    misses ({target: gap, met, unreachable}), rounds, and best_round. If the rounds run out
    before every target is met or unreachable, the best round's values are kept
    (_best_round), not the last round's."""
    names = list(names or SPEC)
    max_rounds = max_rounds or config.CALIBRATION_MAX_ROUNDS
    values = {**current(sector), **(start or {})}
    goal = {**_sector_targets(sector), **(targets or {})}
    pairing = {spec(n, world)["target"]: spec(n, world) for n in names}
    fitted = list(pairing)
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
            values[n], unreachable[spec(n, world)["target"]] = _fit_one(sector, n, values, goal, first, world)
        misses = _misses(sector, values, goal, pairing, unreachable)
        if verbose:
            missed = [t for t, m in misses.items() if not m["met"]]
            print(f"[{sector}] round {round_number}: {len(fitted) - len(missed)}/{len(fitted)} targets met"
                  + (f"; missing {', '.join(missed)}" if missed else ""), flush=True)
        history.append({"values": dict(values), "misses": misses})
        if all(m["met"] or m["unreachable"] for m in misses.values()):
            break
    best = _best_round(history)
    values, misses = history[best]["values"], history[best]["misses"]
    polished = False
    if config.CALIBRATION_POLISH_STEPS and any(not m["met"] and not pairing[t]["integer"] for t, m in misses.items()):
        joint, frozen = _polish(sector, dict(values), goal, pairing)
        flags = {t: s["name"] in frozen or (s["integer"] and misses[t]["unreachable"]) for t, s in pairing.items()}
        joint_misses = _misses(sector, joint, goal, pairing, flags)
        if sum(m["met"] for m in joint_misses.values()) > sum(m["met"] for m in misses.values()):
            values, misses, polished = joint, joint_misses, True
        if verbose:
            print(f"[{sector}] joint polish: {sum(m['met'] for m in joint_misses.values())}/{len(fitted)} targets met"
                  + ("" if polished else "; kept the rounds' fit"), flush=True)
    return {"values": values, "reached": {t: m["reached"] for t, m in misses.items()},
            "targets": {t: goal[t] for t in fitted}, "misses": misses, "rounds": round_number,
            "best_round": best + 1, "polished": polished}


# --- All sectors, the results file, and the log ------------------------------------------------

def fit_sector(name, world="audit"):
    """One sector's fit (a top-level function, so sectors can run in parallel processes)."""
    return name, fit(name, world=world)


def format_run(record):
    lines = ["=" * 100, f"Calibration {record['date']}, {record.get('world', 'audit')} world  "
             f"(inputs {record['inputs'][:12]})",
             "Values fitted per sector (SPEC.md Section 4). Status: met, missed, or unreachable within the bounds.", ""]
    for name, res in record["sectors"].items():
        best = res.get("best_round", res["rounds"])
        lines.append(f"{name}: {res['rounds']} round(s)" + (f"; kept round {best}, the best" if best != res["rounds"] else ""))
        # "at bound": pinned at a bound with its target not met (a met value can sit on a bound)
        rows = [{"value": n, "fitted": v, "bounds": "{} to {}".format(*bounds(n)),
                 "at bound": v in bounds(n) and not res["misses"].get(
                     spec(n, record.get("world", "audit"))["target"], {"met": True})["met"]}
                for n, v in res["values"].items()]
        lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        rows = [{"target": t, "goal": res["targets"][t], "reached": m["reached"], "gap": m["gap"],
                 "status": "met" if m["met"] else ("unreachable" if m["unreachable"] else "missed"),
                 "within study error": "yes" if m.get("within_error", within_error(t, res["targets"][t], m["reached"]))
                                       else "no"}
                for t, m in res["misses"].items()]
        lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        lines.append("")
    return "\n".join(lines)


def main(world="audit", results_path=None, log_path=None):
    results_path, log_path = results_path or path(world), log_path or config.CALIBRATION_LOG_PATH
    names = list(pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"])
    with ProcessPoolExecutor(max_workers=len(names)) as pool:
        sectors = dict(pool.map(fit_sector, names, [world] * len(names)))
    record = {"date": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "world": world,
              "inputs": inputs_fingerprint(world), "window_days": config.WINDOW_DAYS, "sectors": sectors}
    os.makedirs(os.path.dirname(results_path) or ".", exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(record, f, indent=2, default=float)
    text = format_run(record)
    with open(log_path, "a") as f:
        f.write(text + "\n")
    print(text)
    print(f"Wrote {results_path}; appended to {log_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "audit")
