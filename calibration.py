"""Fit the Calibrated values, one sector at a time (SPEC.md, Section 4, "How the calibration
runs"; Changes #15, #19, #22, #32).

    python3 calibration.py     # fits every sector in parallel; writes config.CALIBRATION_PATH,
                               # appends a table to config.CALIBRATION_LOG_PATH, and saves the run
                               # in the run index (runs.py)

Each value is paired with the one target it moves most (SPECS). Bisection fits one value at
a time, holding the others, in rounds, until every target is met or CALIBRATION_MAX_ROUNDS
pass. lambda and d_x move the same two targets, so they are solved together: for each
lambda tried, d_x is bisected to hit the interview rate, and lambda to hit the sector's JOLTS
time to fill (vacant days per hire). A target that cannot be met within its value's bounds
leaves the value at the nearest bound and is reported as unreachable; no target is traded
against another.

If a target is still missed after the rounds, a joint polish (Levenberg-Marquardt) moves the
values together; a value it pins at a bound with its own target missed is frozen there and its
target reported as unreachable, so no target is traded against another (Change #27).

Each target is also judged against the study's own margin of error (within_error), which never
changes a fit. The CHECKS (Doleac and Hansen's and Weiss's measured effects of the law, Weiss's
offer shares, and more) are computed and reported, never fitted (Change #32).
"""

import contextlib
import copy
import datetime
import hashlib
import inspect
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import config
import outcomes
import reward
import runs
import simulate

LEVELS = ["minor_misd", "serious_misd", "felony"]
FUNNEL = ("applicants_per_day", "resume_separation")        # solved together


def _spec(name, attribute, target, regime, direction, key=None, measure=None, log=False, bound=None):
    return {"name": name, "attribute": attribute, "key": key, "target": target, "measure": measure or target,
            "regime": regime, "direction": direction, "log": log, "bound": bound or name, "change": None}


# The spec's pairing table: value -> (config attribute, its target, the run that measures it,
# and the direction raising the value moves the target). Fixed, not fitted: t_int = 3, alpha_apply
# = 1, h = 1, t_off, tau, phi, sigma (Changes #30, #32). tau_screen is fitted to the +63% (Change #36).
SPECS = [
    _spec("applicants_per_day", "APPLICANTS_PER_DAY", "vacant_days_per_hire", "R1", -1, key="sector", log=True),
    _spec("resume_separation", "RESUME_SEPARATION", "applicant_to_interview", "R1", -1),
    _spec("offer_accept_rate", "OFFER_ACCEPT_RATE", "start_rate_no_record", "R2", +1),
    *[_spec(f"record_penalty_{level}", "RECORD_PENALTY", f"start_ratio_{level}", "R2", -1, key=level,
            bound="record_penalty") for level in LEVELS],
    _spec("group_b_penalty", "GROUP_B_PENALTY", "race_gap_R0", "R0", +1, measure="race_gap"),
    _spec("bias_kappa", "BIAS_KAPPA", "race_gap_R1", "R1", +1, measure="race_gap", log=True),
    _spec("screen_logit_scale", "SCREEN_LOGIT_SCALE", "record_effect", "R0", -1, log=True),   # Change #36
]
SPEC = {s["name"]: s for s in SPECS}
ATTRIBUTES = sorted({s["attribute"] for s in SPECS})

# Optional pairings (Change #41), fitted only when a caller names them: the sensitivity case that
# matches Weiss's applicant pool fits alpha_apply at each level to Weiss's R2 offer share of that
# level, the pairing used before Change #30. They are not in SPEC, so the default fit, the saved
# results and inputs_fingerprint() never see them. Their bounds live here, not in config's
# CALIBRATION_BOUNDS: config is part of the fingerprint, and adding to it would make every saved
# fit stale.
OPTIONAL_SPECS = [
    *[_spec(f"apply_rate_{level}", "APPLY_RATE", f"offer_share_{level}", "R2", +1, key=level, log=True,
            bound="apply_rate") for level in LEVELS],
]
OPTIONAL_BOUNDS = {"apply_rate": (1e-4, 1.0)}
ALL_SPEC = {**SPEC, **{s["name"]: s for s in OPTIONAL_SPECS}}


def _check(target, measure, regime, change=None, full=False):
    return {"target": target, "measure": measure, "regime": regime, "change": change, "full": full}


# Checks: computed after the fit and reported, never fitted (SPEC.md, Change #32). A check over two
# regimes is the change from the first to the second: a difference, or a ratio - 1. Doleac and
# Hansen's and Weiss's changes are measured effects of the law itself, so fitting them would build
# the answer into the model. full: needs the first-fill pass, which the fit's lean runs skip.
CHECKS = [
    _check("group_b_hires_change", "group_b_hires", ("R0", "R1"), "ratio"),               # Doleac and Hansen
    _check("group_b_hires_change_northeast", "group_b_hires", ("R0", "R1"), "ratio"),
    _check("offer_change_any_record", "offer_share_any_record", ("R0", "R2"), "difference"),   # Weiss Table 3
    *[_check(f"offer_share_{level}", f"offer_share_{level}", "R2") for level in LEVELS],    # Weiss Table 1
    _check("hires_with_record", "hires_with_record", "R2"),
    _check("applicants_per_hire", "applicants_per_hire", "R1"),                            # CareerPlug-derived
    _check("days_to_fill", "days_to_fill", "R1", full=True),                               # SHRM
    _check("employer_belief_b", "employer_belief_b", "R1"),                                # Agan and Starr's 87%
]
FLAT = 1e-9          # a target that moves less than this across a value's bounds is flat


# --- Values in config ---------------------------------------------------------------------

def _key(spec, sector):
    return sector if spec["key"] == "sector" else spec["key"]


def _get(spec, sector):
    value = getattr(config, spec["attribute"])
    key = _key(spec, sector)
    return value[key] if key is not None else value


def _set(spec, sector, value):
    value = float(value)
    key = _key(spec, sector)
    if key is None:
        setattr(config, spec["attribute"], value)
    else:
        getattr(config, spec["attribute"])[key] = value


def current(sector, names=None):
    """Every calibrated value for one sector (or the named ones, optional pairings included), as
    config holds it now."""
    return {n: _get(ALL_SPEC[n], sector) for n in (names or SPEC)}


@contextlib.contextmanager
def use(sector, values):
    """Set the given values in config for one sector, and restore config afterwards (an optional
    pairing's attribute too, when values name one)."""
    attributes = sorted(set(ATTRIBUTES) | {ALL_SPEC[n]["attribute"] for n in values})
    originals = {attribute: getattr(config, attribute) for attribute in attributes}
    saved = {attribute: copy.deepcopy(value) for attribute, value in originals.items()}
    try:
        for name, value in values.items():
            _set(ALL_SPEC[name], sector, value)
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
    bound = ALL_SPEC[name]["bound"]
    low, high = OPTIONAL_BOUNDS[bound] if bound in OPTIONAL_BOUNDS else config.CALIBRATION_BOUNDS[bound]
    return low, simulate.score_separation() if high == "d" else high


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = [os.path.join(HERE, name) for name in
               ["simulate.py", "beliefs.py", "reward.py", "solver.py", "flows.py"]]
MODEL_FUNCTIONS = [outcomes.ratio, outcomes.audit, outcomes.regime_results, outcomes.funnel_targets]
# Settings the fit never reads: report-only outputs, the benchmark (not run in lean
# measurements), and the raw target tables, which enter through targets(sector) instead.
FINGERPRINT_IGNORES = {"INTERVIEW_HOURS", "BENCHMARK_LOGIT_SCALE", "CALIBRATION_TARGETS", "CAREERPLUG",
                       "QUALIFIED_CALLBACK_RATE", "CALIBRATION_STANDARD_ERRORS",   # the last only judges a fit
                       "RUNS_DIR", "RUNS_INDEX", "CALIBRATION_START_WORKERS",   # how many processes, not what they fit
                       "SENSITIVITY_SECTORS", "SENSITIVITY_START_FACTORS",     # the sensitivity refits only (Change #45)
                       "SENSITIVITY_MAX_APPLICANTS_PER_DAY", "SENSITIVITY_AGREE_TOLERANCE"}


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
    FINGERPRINT_IGNORES aside), the unfitted keys of fitted dicts, each sector's fitted targets, the
    sector table, and the model code the measurement runs (MODEL_FILES, and the outcomes
    functions in MODEL_FUNCTIONS; the report's formatting is left out). A fit made with other
    inputs, or by a changed model, is stale."""
    settings = {k: getattr(config, k) for k in dir(config)
                if k.isupper() and k not in ATTRIBUTES and k not in FINGERPRINT_IGNORES
                and not k.endswith("_PATH")}
    settings["unfitted keys"] = _unfitted_keys()
    fitted = {s["target"] for s in SPECS}                     # a check's published value never changes a fit
    settings["targets"] = {name: {t: v for t, v in targets(name).items() if t in fitted}
                           for name in pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"]}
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
    """The published numbers for one sector (SPEC.md Section 4), keyed by the target names of
    SPECS (fitted) and CHECKS (reported)."""
    t = config.CALIBRATION_TARGETS
    funnel = outcomes.funnel_targets(sector)
    goal = {"applicants_per_hire": funnel["applicants_per_hire"],
            "applicant_to_interview": funnel["applicant_to_interview"],
            "start_rate_no_record": t["start_rate_no_record"]["R2"],
            "record_effect": t["record_effect"]["R0"],
            "race_gap_R0": t["race_gap"]["R0"], "race_gap_R1": t["race_gap"]["R1"],
            "vacant_days_per_hire": reward.load_sector(sector)["time_to_fill_days"],
            "offer_change_any_record": t["offer_change_any_record"]["R0->R2"],
            "group_b_hires_change": t["group_b_hires_change"]["R1"],
            "group_b_hires_change_northeast": t["group_b_hires_change"]["R1 Northeast"],
            "hires_with_record": t["hires_with_record"]["R2"],
            "days_to_fill": t["days_to_fill"]["check"],
            "employer_belief_b": t["employer_belief_b"]["R1"]}
    for level in LEVELS:
        goal[f"offer_share_{level}"] = t[f"offer_share_{level}"]["R2"]
        goal[f"start_ratio_{level}"] = t[f"start_ratio_{level}"]["R2"]
    return goal


_sector_targets = targets           # fit() takes a `targets` argument


def tolerance(target, goal):
    base = next((p for p in ("offer_share", "offer_change", "start_ratio", "race_gap", "group_b_hires_change")
                 if target.startswith(p)), target)
    return max(config.CALIBRATION_TOLERANCE[base], config.CALIBRATION_RELATIVE_TOLERANCE * abs(goal))


def within_error(target, goal, got):
    """Whether a reached number is inside the study's own margin of error: within 2 standard errors
    where the study reports one (config.CALIBRATION_STANDARD_ERRORS), else within the tolerance."""
    if math.isnan(got):
        return False
    se = config.CALIBRATION_STANDARD_ERRORS.get(target)
    return abs(got - goal) <= (2 * se if se is not None else tolerance(target, goal))


_cache = {}


class _Unsolved(dict):
    """The numbers of a run whose long-run solve did not settle: every one is NaN, which the
    searches treat as too far (bisect) or as a step to refuse (the polish)."""
    def __missing__(self, key):
        return float("nan")


def measure(sector, values, regime, full=False):
    """The calibration numbers of one run, with these values (outcomes' lean path, or the full one
    with full). Cached; the key holds every calibrated value, the ones not passed read from config.
    A search can try values where the long-run solve does not settle; those give NaN numbers."""
    values = {**current(sector), **values}
    key = (sector, regime, full, inputs_fingerprint(), tuple(sorted((k, float(v)) for k, v in values.items())))
    if key not in _cache:
        with use(sector, values):
            rewards = reward.sector_rewards(reward.load_sector(sector))
            try:
                _cache[key] = outcomes.regime_results(rewards, regime, lean=not full)["calibration"]
            except RuntimeError:                      # solver.solve_long_run found no answer here
                _cache[key] = _Unsolved()
    return _cache[key]


def reached(sector, values, s):
    """The number a pairing or check s measures: one run's, or the change between two regimes' runs."""
    full = s.get("full", False)
    if isinstance(s["regime"], tuple):
        before, after = (measure(sector, values, r, full)[s["measure"]] for r in s["regime"])
        return after - before if s["change"] == "difference" else outcomes.ratio(after, before) - 1
    return measure(sector, values, s["regime"], full)[s["measure"]]


def checks(sector, values, goal):
    """Every check's number with these values, beside its published value (never fitted)."""
    out = {}
    for c in CHECKS:
        got, target = reached(sector, values, c), goal[c["target"]]
        out[c["target"]] = {"goal": target, "reached": got, "gap": got - target,
                            "within_error": within_error(c["target"], target, got)}
    return out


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
    if ALL_SPEC[name]["log"]:
        return max(low, value / 1.5), min(high, value * 1.5)
    width = 0.1 * (high - low)
    return max(low, value - width), min(high, value + width)


def _fit_one(sector, name, values, goal, first_round):
    spec_ = ALL_SPEC[name]
    f = lambda v: reached(sector, {**values, name: v}, spec_)
    target = goal[spec_["target"]]
    tol = tolerance(spec_["target"], target)
    r = bisect(f, target, *_bracket(name, values[name], first_round), tol, log=spec_["log"])
    if r["unreachable"] and not first_round:                 # the narrow bracket missed: widen
        r = bisect(f, target, *bounds(name), tol, log=spec_["log"])
    if r["flat"]:                                            # nothing in the bounds moves it
        return values[name], True
    return r["value"], r["unreachable"]


def _fit_funnel(sector, values, goal, first_round):
    """lambda and d_x together: for each lambda, d_x hits the interview rate; lambda hits
    the time to fill (vacant days per hire; Change #32)."""
    lam, dx = SPEC["applicants_per_day"], SPEC["resume_separation"]
    inner = {}

    def time_to_fill(lam_value):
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
    r = bisect(time_to_fill, target, *_bracket(lam["name"], values[lam["name"]], first_round), tol, log=True)
    if r["unreachable"] and not first_round:
        r = bisect(time_to_fill, target, *bounds(lam["name"]), tol, log=True)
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
        met = (not math.isnan(gap)) and abs(gap) <= tolerance(target, goal[target])
        out[target] = {"reached": got, "gap": gap, "met": bool(met),
                       "unreachable": bool(unreachable[target]) and not met,
                       "within_error": within_error(target, goal[target], got)}
    return out


def _scale(name):
    """A value's position on its search scale (log or linear over its bounds), and back."""
    low, high = bounds(name)
    if ALL_SPEC[name]["log"]:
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
        jac = np.nan_to_num(jac, nan=0.0, posinf=0.0, neginf=0.0)   # an unsolved neighbour says nothing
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
    """The joint polish (SPEC.md, Change #27): the values solved together. A value left at a bound
    with its own target missed is frozen there, but only if it cannot reach that target on its own
    (an out-of-reach target can drag other values to their bounds too); the rest are solved again.
    Returns the values and the frozen values' names."""
    frozen = set()
    for _ in range(POLISH_PASSES):
        free = [s for s in pairing.values() if s["name"] not in frozen]
        if not free:
            break
        values, pinned = _solve_together(sector, values, goal, free)
        stuck = {s["name"] for s in free if s["name"] in pinned and _out_of_reach(sector, values, goal, s)}
        if not stuck:
            break
        frozen |= stuck
    return values, frozen


def _score(misses, goal):
    """How good a solution is: targets met, then the smaller summed squared gap in tolerances."""
    err = sum((m["gap"] / tolerance(t, goal[t])) ** 2 for t, m in misses.items() if not math.isnan(m["gap"]))
    return sum(m["met"] for m in misses.values()), -err


def save_progress(path, record):
    """Write a fit's best-so-far record to path (Change #45): to a temporary file first, then renamed,
    so a run stopped mid-write never leaves a broken file. No path, no file."""
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(record, f, indent=2, default=float)
    os.replace(path + ".tmp", path)


def progress_path(sector, label="calibration"):
    """Where a fit's best-so-far record goes: config.CALIBRATION_PROGRESS_PATH/<label>/<sector>.json."""
    return os.path.join(config.CALIBRATION_PROGRESS_PATH, label, sector.lower().replace(" ", "_") + ".json")


def _progress(sector, stage, began, values, misses, starts=None, final=False):
    return {"sector": sector, "final": final, "stage": stage, "seconds": round(time.time() - began, 1),
            "met": sum(m["met"] for m in misses.values()), "of": len(misses),
            "missed": [t for t, m in misses.items() if not m["met"]], "values": values,
            **({"starts": [{"start": s["start"], "met": s["met"], "seconds": s.get("seconds"),
                            **({"error": s["error"]} if "error" in s else {})} for s in starts]}
               if starts is not None else {})}


def _polish_start(sector, values, goal, pairing, start, unreachable):
    """The joint polish from one start of the held values; returns its solution, with the seconds it took."""
    began = time.time()
    joint, frozen = _polish(sector, {**values, **start}, goal, pairing)
    flags = {t: s["name"] in frozen or unreachable.get(t, False) for t, s in pairing.items()}
    misses = _misses(sector, joint, goal, pairing, flags)
    return {"start": start, "values": joint, "misses": misses, "met": sum(m["met"] for m in misses.values()),
            "seconds": round(time.time() - began, 1)}


def _polish_start_in_process(settings, *args):
    """_polish_start in a worker process, with config as the parent had it (a new process reads
    config.py afresh, which would lose a sensitivity case's changes)."""
    for k, v in settings.items():
        setattr(config, k, v)
    return _polish_start(*args)


def _polish_from_starts(sector, values, goal, pairing, held, unreachable, verbose, saved=None,
                        progress=None, began=None):
    """The joint polish once from each start of the held values (config.CALIBRATION_POLISH_STARTS),
    the others at the rounds' values (Change #37), and first from saved (a saved fit's held values,
    Change #38) when given. The starts run in parallel processes (config.CALIBRATION_START_WORKERS;
    0 runs them here). After each start, the best solution so far is written to progress (Change #45).
    Returns every solution, best first."""
    grid = [dict(zip(held, combo)) for combo in
            itertools.product(*(config.CALIBRATION_POLISH_STARTS[n] for n in held))]
    if saved and saved not in grid:
        grid.insert(0, saved)
    args = [(sector, values, goal, pairing, start, unreachable) for start in grid]
    began = began or time.time()
    rank = lambda s: (-1, 0) if "error" in s else _score(s["misses"], goal)

    def report(sol):
        if verbose:
            print(f"[{sector}] joint polish from {sol['start']}: {sol['met']}/{len(pairing)} targets met", flush=True)
        best = max(solutions, key=rank)
        if "error" not in best:
            save_progress(progress, _progress(sector, f"polish, {len(solutions)} of {len(grid)} starts done",
                                              began, best["values"], best["misses"], solutions))
    failed = lambda a, error: {"start": a[4], "values": {**values, **a[4]}, "misses": {}, "met": 0,
                               "error": f"{type(error).__name__}: {error}"}
    solutions = []
    if config.CALIBRATION_START_WORKERS and len(grid) > 1:
        settings = {k: copy.deepcopy(getattr(config, k)) for k in dir(config) if k.isupper()}
        with ProcessPoolExecutor(max_workers=min(config.CALIBRATION_START_WORKERS, len(grid))) as pool:
            futures = {pool.submit(_polish_start_in_process, settings, *a): a for a in args}
            for done in as_completed(futures):
                try:
                    solutions.append(done.result())
                except Exception as error:            # one failed start is recorded; the others are kept
                    solutions.append(failed(futures[done], error))
                report(solutions[-1])
    else:
        for a in args:
            try:
                solutions.append(_polish_start(*a))
            except Exception as error:
                solutions.append(failed(a, error))
            report(solutions[-1])
    if all("error" in s for s in solutions):
        raise RuntimeError(f"[{sector}] every polish start failed: {solutions[0]['error']}")
    return sorted(solutions, key=rank, reverse=True)


def _best_round(history):
    """The index of the round with the fewest targets neither met nor unreachable; ties go
    to the later round."""
    open_targets = [sum(not (m["met"] or m["unreachable"]) for m in h["misses"].values()) for h in history]
    return max(range(len(history)), key=lambda i: (-open_targets[i], i))


def fit(sector, start=None, targets=None, names=None, max_rounds=None, verbose=True, with_checks=True,
        progress=None):
    """Fit the named values (all of them by default) for one sector. targets overrides
    published targets (e.g. synthetic ones in tests). Returns values, reached, targets,
    misses ({target: gap, met, unreachable}), rounds, best_round, polished, and checks (each
    check's number beside its published value; empty without with_checks). If the rounds run out
    before every target is met or unreachable, the best round's values are kept
    (_best_round), not the last round's. names may include OPTIONAL_SPECS (Change #41). progress: a
    file that holds the best fit so far after every round and polish start, marked final at the end,
    and the result's "seconds" is the fit's wall-clock time (Change #45)."""
    began = time.time()
    names = list(names or SPEC)
    max_rounds = max_rounds or config.CALIBRATION_MAX_ROUNDS
    values = {**current(sector, list(dict.fromkeys([*SPEC, *names]))), **(start or {})}
    goal = {**_sector_targets(sector), **(targets or {})}
    pairing = {ALL_SPEC[n]["target"]: ALL_SPEC[n] for n in names}
    held = [n for n in names if n in config.CALIBRATION_POLISH_STARTS]      # fitted only in the polish
    in_rounds = [n for n in names if n not in held]
    round_pairing = {ALL_SPEC[n]["target"]: ALL_SPEC[n] for n in in_rounds}
    fitted = list(round_pairing)
    unreachable = {}
    misses = {}
    history = []
    from_saved = bool(held) and config.CALIBRATION_SKIP_ROUNDS_FROM_SAVED and set(names) <= set(start or {})
    if from_saved:                        # a saved fit: no rounds, straight to the polish (Change #38)
        round_number = 0
        unreachable = {t: False for t in round_pairing}
        history.append({"values": dict(values), "misses": _misses(sector, values, goal, round_pairing, unreachable)})
        if verbose:
            print(f"[{sector}] starting from a saved fit: skipping the rounds", flush=True)
    for round_number in range(1, 0 if from_saved else max_rounds + 1):
        first = round_number == 1
        if all(n in in_rounds for n in FUNNEL):
            for n, (v, flag) in _fit_funnel(sector, values, goal, first).items():
                values[n], unreachable[ALL_SPEC[n]["target"]] = v, flag
        for n in in_rounds:
            if n in FUNNEL and all(m in in_rounds for m in FUNNEL):
                continue
            values[n], unreachable[ALL_SPEC[n]["target"]] = _fit_one(sector, n, values, goal, first)
        misses = _misses(sector, values, goal, round_pairing, unreachable)
        if verbose:
            missed = [t for t, m in misses.items() if not m["met"]]
            print(f"[{sector}] round {round_number}: {len(fitted) - len(missed)}/{len(fitted)} targets met"
                  + (f"; missing {', '.join(missed)}" if missed else ""), flush=True)
        history.append({"values": dict(values), "misses": misses})
        save_progress(progress, _progress(sector, f"round {round_number}", began, dict(values), misses))
        if all(m["met"] or m["unreachable"] for m in misses.values()):
            break
    best = _best_round(history)
    values, misses = history[best]["values"], history[best]["misses"]
    polished, solutions = False, []
    if held:
        saved = {n: values[n] for n in held} if from_saved else None
        solutions = _polish_from_starts(sector, values, goal, pairing, held, unreachable, verbose, saved,
                                        progress, began)
        values, misses, polished = solutions[0]["values"], solutions[0]["misses"], True
    elif config.CALIBRATION_POLISH_STEPS and any(not m["met"] for m in misses.values()):
        joint, frozen = _polish(sector, dict(values), goal, pairing)
        flags = {t: s["name"] in frozen for t, s in pairing.items()}
        joint_misses = _misses(sector, joint, goal, pairing, flags)
        if sum(m["met"] for m in joint_misses.values()) > sum(m["met"] for m in misses.values()):
            values, misses, polished = joint, joint_misses, True
        if verbose:
            print(f"[{sector}] joint polish: {sum(m['met'] for m in joint_misses.values())}/{len(fitted)} targets met"
                  + ("" if polished else "; kept the rounds' fit"), flush=True)
    save_progress(progress, _progress(sector, "done", began, values, misses, solutions or None, final=True))
    return {"values": values, "reached": {t: m["reached"] for t, m in misses.items()},
            "targets": {t: goal[t] for t in pairing}, "misses": misses, "rounds": round_number,
            "best_round": 0 if from_saved else best + 1, "polished": polished, "starts": solutions,
            "seconds": round(time.time() - began, 1),
            "checks": checks(sector, values, goal) if with_checks else {}}


# --- All sectors, the results file, and the log ------------------------------------------------

def fit_sector(name):
    """One sector's fit (a top-level function, so sectors can run in parallel processes)."""
    return name, fit(name, progress=progress_path(name))


def format_run(record):
    lines = ["=" * 100, f"Calibration run {record.get('run_id', record['date'])}  (inputs {record['inputs'][:12]})",
             "Values fitted per sector (SPEC.md Section 4). Status: met, missed, or unreachable within the bounds.",
             "Checks are computed with the fitted values and never fitted (Change #32).", ""]
    for name, res in record["sectors"].items():
        best = res.get("best_round", res["rounds"])
        lines.append(f"{name}: {res['rounds']} round(s)" + (f"; kept round {best}, the best" if best != res["rounds"] else "")
                     + ("; joint polish kept" if res.get("polished") else "")
                     + (f"; {res['seconds'] / 60:.1f} min" if "seconds" in res else ""))
        # "at bound": pinned at a bound with its target not met (a met value can sit on a bound)
        rows = [{"value": n, "fitted": v, "bounds": "{} to {}".format(*bounds(n)),
                 "at bound": v in bounds(n) and not res["misses"].get(SPEC[n]["target"], {"met": True})["met"]}
                for n, v in res["values"].items() if n in SPEC]
        lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        rows = [{"target": t, "goal": res["targets"][t], "reached": m["reached"], "gap": m["gap"],
                 "status": "met" if m["met"] else ("unreachable" if m["unreachable"] else "missed"),
                 "within study error": "yes" if m.get("within_error", within_error(t, res["targets"][t], m["reached"]))
                                       else "no"}
                for t, m in res["misses"].items()]
        lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        if res.get("starts"):
            lines.append("Joint polish from each start (best first; Change #37):")
            rows = [{"start": ", ".join(f"{k} {v:g}" for k, v in s["start"].items()), "met": s["met"],
                     "min": s["seconds"] / 60 if s.get("seconds") is not None else float("nan"),
                     **{n: v for n, v in s["values"].items() if n in s["start"] or n in ("bias_kappa", "resume_separation")},
                     "missed": s.get("error") or ", ".join(t for t, m in s["misses"].items() if not m["met"])}
                    for s in res["starts"]]
            lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        if res.get("checks"):
            rows = [{"check": t, "published": c["goal"], "model": c["reached"], "gap": c["gap"],
                     "within study error": "yes" if c["within_error"] else "no"} for t, c in res["checks"].items()]
            lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        lines.append("")
    return "\n".join(lines)


def main(results_path=None, log_path=None, runs_root=None):
    results_path, log_path = results_path or config.CALIBRATION_PATH, log_path or config.CALIBRATION_LOG_PATH
    names = list(pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"])
    with ProcessPoolExecutor(max_workers=len(names)) as pool:
        sectors = dict(pool.map(fit_sector, names))
    run = runs.start("calibration", root=runs_root)
    record = {"run_id": run["run_id"], "date": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
              "inputs": inputs_fingerprint(), "window_days": config.WINDOW_DAYS, "sectors": sectors}
    os.makedirs(os.path.dirname(results_path) or ".", exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(record, f, indent=2, default=float)
    text = format_run(record)
    with open(log_path, "a") as f:
        f.write(text + "\n")
    runs.save(run, {"calibration.json": record, "summary.txt": text})
    print(text)
    print(f"Wrote {results_path}; appended to {log_path}; saved run {run['run_id']}")


if __name__ == "__main__":
    main()
