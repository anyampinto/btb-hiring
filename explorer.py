"""A local page for turning the model's knobs and seeing what the real model says.

    python3 explorer.py          # then open http://127.0.0.1:8765

Every knob is a setting in config.py, a value calibration.py fits ("learned"), or a number in
data/sector_inputs.csv ("data"). Moving one re-runs the model for one sector under all three
rules (outcomes.regime_results, the same path calibration and sensitivity use) and shows what
the laws cost, who gets hired, and how far the model now sits from each study it was tuned to.
Learned knobs are not re-tuned when an assumption moves. Nothing is written to disk.
"""

import json
import math
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd

import calibration
import config
import outcomes
import reward
import sensitivity
import solver

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "explorer.html")
PORT = 8765
REGIMES = ("R0", "R1", "R2")


def _knob(id, label, hint, kind, low, high, fmt, attr=None, key=None, step=None, log=False, integer=False,
          choices=None):
    if attr is None and kind != "data":
        attr = id.split(".")[0]
    return {"id": id, "label": label, "hint": hint, "kind": kind, "min": low, "max": high, "fmt": fmt,
            "attr": attr, "key": key, "step": step or (1 if integer else None), "log": log, "integer": integer,
            "choices": choices, "target": None}


def _learned(name, label, hint, fmt, step=None):
    low, high = calibration.bounds(name)
    s = calibration.SPEC[name]
    k = _knob(name, label, hint, "learned", low, high, fmt, attr=s["attribute"], step=step, log=s["log"])
    k["target"] = s["target"]
    return k


def _data(column, label, hint, low, high, fmt):
    return _knob(f"sector.{column}", label, hint, "data", low, high, fmt)


def groups():
    """The knobs, in the order the page shows them."""
    return [
        {"id": "employer", "title": "The employer",
         "blurb": "What the manager dislikes and believes. Tastes steer choices but never count as money.",
         "knobs": [
             _learned("record_penalty_minor_misd", "Dislike of a minor misdemeanor", "Days of profit they act as if it costs", "days"),
             _learned("record_penalty_serious_misd", "Dislike of a serious misdemeanor", "Days of profit they act as if it costs", "days"),
             _learned("record_penalty_felony", "Dislike of a felony", "Days of profit they act as if it costs", "days"),
             _learned("bias_kappa", "Race bias", "Times the true odds they think a Black applicant has a record", "times"),
             _learned("group_b_penalty", "Direct penalty on Black applicants", "Days of profit, record or not", "days"),
             _knob("PENALTY_SPREAD", "How much managers differ", "Spread of the dislike when a check flags a record", "assumed", 0.0, 0.6, "pct", step=0.01),
             _knob("LOGIT_SCALE", "Randomness in offers and hires", "Bigger means sloppier choices", "assumed", 0.05, 0.5, "num", step=0.01),
             _learned("screen_logit_scale", "Randomness in the resume screen", "Bigger means sloppier screening", "num"),
         ]},
        {"id": "applicants", "title": "The applicants",
         "blurb": "Who applies, how many, and who says yes to an offer.",
         "knobs": [
             _learned("applicants_per_day", "Applications per day", "Qualified applications while the job is open", "num"),
             _knob("APPLY_RATE.minor_misd", "Applying with a minor misdemeanor", "How often, compared with no record (1 = as often)", "assumed", 0.05, 1.0, "rel", key="minor_misd", step=0.01),
             _knob("APPLY_RATE.serious_misd", "Applying with a serious misdemeanor", "How often, compared with no record", "assumed", 0.05, 1.0, "rel", key="serious_misd", step=0.01),
             _knob("APPLY_RATE.felony", "Applying with a felony", "How often, compared with no record", "assumed", 0.05, 1.0, "rel", key="felony", step=0.01),
             _learned("offer_accept_rate", "Offers accepted", "Share of offers that turn into a start", "pct"),
             _knob("SHARE_GROUP_B", "Black share of applicants", "New Jersey population share", "assumed", 0.05, 0.5, "pct", step=0.001),
             _knob("FELONY_SHARE", "Adults with a felony", "New Jersey, all groups", "assumed", 0.06, 0.09, "pct", step=0.001),
             _knob("MISDEMEANOR_SHARE", "Adults with a misdemeanor", "New Jersey, all groups", "assumed", 0.08, 0.23, "pct", step=0.001),
             _knob("MINOR_SHARE_OF_MISDEMEANORS", "Misdemeanors that are minor", "The rest are serious", "assumed", 0.1, 0.9, "pct", step=0.01),
             _knob("RECORD_RATE_RATIO_B_TO_A.minor_misd", "Minor misdemeanor rate, Black vs. white", "Times as common", "assumed", 1.0, 5.0, "times", key="minor_misd", step=0.1),
             _knob("RECORD_RATE_RATIO_B_TO_A.serious_misd", "Serious misdemeanor rate, Black vs. white", "Times as common", "assumed", 1.0, 5.0, "times", key="serious_misd", step=0.1),
             _knob("RECORD_RATE_RATIO_B_TO_A.felony", "Felony rate, Black vs. white", "Times as common", "assumed", 1.0, 8.0, "times", key="felony", step=0.1),
             _knob("ADMIT_RATE", "Honest answers to the box", "Chance someone with a record says yes", "assumed", 0.5, 1.0, "pct", step=0.01),
         ]},
        {"id": "screening", "title": "Telling good from bad workers",
         "blurb": "How much the resume, the interview, and the background check reveal.",
         "knobs": [
             _knob("SHARE_GOOD_WORKERS", "Applicants who'd be good workers", "The rest would be bad workers", "assumed", 0.3, 0.7, "pct", step=0.01),
             _learned("resume_separation", "How much a resume reveals", "0 = nothing; the top = as much as an interview", "num", step=0.005),
             _knob("INTERVIEW_VALIDITY", "How well an interview predicts", "Unstructured 0.19, structured 0.42", "assumed", 0.19, 0.42, "num", step=0.01),
             _knob("CHECK_HIT_RATE", "Check finds a real record", "Share of real convictions it turns up", "assumed", 0.5, 0.8, "pct", step=0.01),
             _knob("CHECK_FALSE_ALARM_RATE", "Check flags a clean applicant", "False alarms", "assumed", 0.01, 0.067, "pct", step=0.001),
         ]},
        {"id": "process", "title": "The hiring process",
         "blurb": "The days and dollars each step takes.",
         "knobs": [
             _knob("DAYS_TO_INTERVIEW", "Days from application to interview", "Whole days", "assumed", 3, 14, "days", integer=True),
             _knob("DAYS_TO_OFFER", "Days from interview to offer", "Whole days", "assumed", 1, 7, "days", integer=True),
             _knob("DAYS_FOR_CHECK", "Days for the background check", "Whole days", "assumed", 1, 10, "days", integer=True),
             _knob("INTERVIEW_COST", "Cost of an interview", "Staff time", "assumed", 20, 150, "usd", step=1),
             _knob("CHECK_COST", "Price of a background check", "Per check", "assumed", 20, 120, "usd", step=1),
         ]},
        {"id": "job", "title": "The job",
         "blurb": "What a worker earns and produces, how fast they get up to speed, and how long they stay.",
         "knobs": [
             _data("w_per_day", "Pay per day, with benefits", "BLS wages and benefits", 40, 250, "usd"),
             _data("omega", "Pay as a share of output", "BEA; profit per day = pay × (1 − share) ÷ share", 0.3, 0.95, "pct"),
             _data("perf_bad", "Output of a bad worker", "Compared with a good one", 0.5, 0.95, "pct"),
             _data("quit_rate_monthly", "Quit rate", "Per month, BLS JOLTS", 0.01, 0.06, "pct"),
             _data("fire_rate_monthly", "Firing rate", "Per month, BLS JOLTS", 0.002, 0.02, "pct"),
             _knob("RAMP_1", "New-hire output, first two weeks", "Compared with a settled worker", "assumed", 0.53, 0.80, "pct", step=0.01),
             _knob("RAMP_2", "New-hire output, after that", "Until fully up to speed", "assumed", 0.65, 0.90, "pct", step=0.01),
             _knob("RAMP_1_LAST_DAY", "Last day of the first stage", "Day number", "assumed", 7, 28, "days", integer=True),
             _knob("RAMP_LAST_DAY", "Days until fully up to speed", "Day number", "assumed", 42, 340, "days", integer=True),
             _knob("RAMP_SHAPE", "Shape of the ramp", "Step: jumps to full output; linear: climbs steadily", "assumed", None, None, "choice", choices=["step", "linear"]),
             _knob("QUIT_MULTIPLIER_RECORD", "Quitting, with a record", "Times the rate without one", "assumed", 0.76, 0.93, "times", step=0.01),
             _knob("FIRE_MULTIPLIER.minor_misd", "Firing, minor misdemeanor", "Times the rate without a record", "assumed", 1.0, 1.4, "times", key="minor_misd", step=0.01),
             _knob("FIRE_MULTIPLIER.serious_misd", "Firing, serious misdemeanor", "Times the rate without a record", "assumed", 1.0, 1.4, "times", key="serious_misd", step=0.01),
             _knob("FIRE_MULTIPLIER.felony", "Firing, felony", "Times the rate without a record", "assumed", 0.8, 1.2, "times", key="felony", step=0.01),
             _knob("FIRE_MULTIPLIER_BAD", "Firing, bad workers", "Times the rate for good workers", "assumed", 1.0, 1.5, "times", step=0.05),
             _knob("COVERAGE_SHARE", "Work coworkers cover", "Share of an empty job's work picked up", "assumed", 0.0, 1.0, "pct", step=0.05),
             _knob("OVERTIME_PREMIUM", "Overtime pay for covering", "Times normal pay", "assumed", 1.0, 2.0, "times", step=0.05),
         ]},
        {"id": "model", "title": "Model settings",
         "blurb": "How long the first year counts for. It changes the totals, not the model.",
         "knobs": [
             _knob("WINDOW_DAYS", "Days counted as the first year", "Longer windows run slower", "assumed", 180, 730, "days", integer=True),
         ]},
    ]


def all_knobs():
    return [k for g in groups() for k in g["knobs"]]


# Settings in config.py that are not knobs, and why.
NOT_KNOBS = {
    "N_APPLICANTS": "simulate.py's sample size, not used by the solved model",
    "SEED": "simulate.py's random seed",
    "OUTPUT_PATH": "a file path",
    "RECORD_LEVELS": "the model's structure",
    "RESUME_GROUPS": "the model's structure (read when modules load)",
    "ASK_ALLOWED": "the three rules themselves",
    "APPLY_RATE": "one knob per record level; no record is always 1",
    "RECORD_PENALTY": "learned (one knob per record level; no record is always 0)",
    "APPLICANTS_PER_DAY": "learned",
    "SERIOUS_SHARE_OF_MISDEMEANORS": "set to 1 minus the minor share",
    "FIRE_MULTIPLIER_BAD_BY_SECTOR": "set through the bad-worker firing knob",
    "QUIT_RATE_MONTHLY": "set through each sector's quit rate",
    "PERF_BAD": "set through each sector's bad-worker output",
    "DAYS_PER_SEPARATION_MONTH": "a unit conversion",
    "DAYS_PER_WEEK": "a unit conversion",
    "DAYS_PER_MONTH": "a unit conversion",
    "PILE_TAIL": "numerical precision",
    "SCORE_CUT_LOW": "a scale setting: moving it only rescales the interview and breaks the fit",
    "SCORE_CUT_HIGH": "a scale setting: moving it only rescales the interview and breaks the fit",
    "RESUME_SD": "a scale setting: the resume's strength is the learned separation",
    "INTERVIEW_SCORE_SD": "a scale setting: the interview's strength is its validity",
    "SECTORS": "pull_sector_inputs.py's download list",
    "SECTOR_OUTPUT_PATH": "a file path",
    "BEA_KEY_FILE": "a file path",
    "BLS_KEY_FILE": "a file path",
    "BEA_ATTEMPTS": "download retries",
    "BEA_RETRY_WAIT_SECONDS": "download retries",
    "NJ_STATE_CODE": "download settings",
    "DATA_YEAR": "download settings",
    "ECEC_YEAR": "download settings",
    "ECEC_QUARTER": "download settings",
    "BENCHMARK_LOGIT_SCALE": "the benchmark employer, not shown here",
    "BENCHMARK_PATH": "a file path",
    "SOLVER_LOG_PATH": "a file path",
    "OUTCOME_LOG_PATH": "a file path",
    "INTERVIEW_HOURS": "reports only",
    "AUDIT_GROUP_B_SHARE": "how Agan and Starr's experiment is reproduced (part of the target)",
    "AUDIT_FELONY_SHARE": "how Agan and Starr's experiment is reproduced (part of the target)",
    "CALIBRATION_TARGETS": "the studies' numbers (targets, not inputs)",
    "QUALIFIED_CALLBACK_RATE": "a study's number (target)",
    "CAREERPLUG": "a study's numbers (targets)",
    "CALIBRATION_PATH": "a file path",
    "RUNS_DIR": "a file path",
    "RUNS_INDEX": "a file path",
    "CALIBRATION_LOG_PATH": "a file path",
    "CALIBRATION_MAX_ROUNDS": "the tuner's settings",
    "CALIBRATION_POLISH_STARTS": "the tuner's settings",
    "CALIBRATION_START_WORKERS": "the tuner's settings",
    "CALIBRATION_SKIP_ROUNDS_FROM_SAVED": "the tuner's settings",
    "CALIBRATION_PROGRESS_PATH": "a file path",
    "SENSITIVITY_SECTORS": "the sensitivity tests' settings",
    "SENSITIVITY_START_FACTORS": "the sensitivity tests' settings",
    "SENSITIVITY_MAX_APPLICANTS_PER_DAY": "the sensitivity tests' settings",
    "SENSITIVITY_AGREE_TOLERANCE": "the sensitivity tests' settings",
    "CALIBRATION_POLISH_STEPS": "the tuner's settings",
    "CALIBRATION_BOUNDS": "the tuner's settings (the learned knobs' slider ends)",
    "CALIBRATION_RELATIVE_TOLERANCE": "the tuner's settings",
    "CALIBRATION_TOLERANCE": "the tuner's settings",
    "CALIBRATION_STANDARD_ERRORS": "the studies' own error bars (they judge a fit, they are not inputs)",
}

SECTOR_LABELS = {"Retail trade": "Retail", "Accommodation and food services": "Food service",
                 "Health care and social assistance": "Health care"}

# Each target in plain words: label, how to show it, and where it comes from.
TARGETS = {
    "applicants_per_hire": ("Applicants per hire", "num", "Agan & Starr × CareerPlug"),
    "applicant_to_interview": ("Callback rate", "pct", "Agan & Starr"),
    "start_rate_no_record": ("Offers that start work, no record", "pct", "Weiss"),
    "offer_share_minor_misd": ("Offers to minor misdemeanor", "pct2", "Weiss"),
    "offer_share_serious_misd": ("Offers to serious misdemeanor", "pct2", "Weiss"),
    "offer_share_felony": ("Offers to felony", "pct2", "Weiss"),
    "start_ratio_minor_misd": ("Starts, minor misd. vs. none", "ratio", "Weiss"),
    "start_ratio_serious_misd": ("Starts, serious misd. vs. none", "ratio", "Weiss"),
    "start_ratio_felony": ("Starts, felony vs. none", "ratio", "Weiss"),
    "record_effect": ("Callback boost, no felony", "pctchange", "Agan & Starr"),
    "race_gap_R0": ("Race callback gap, box on form", "pct", "Agan & Starr"),
    "race_gap_R1": ("Race callback gap, box removed", "pct", "Agan & Starr"),
    "vacant_days_per_hire": ("Days empty per hire", "d", "BLS JOLTS"),
    "offer_change_any_record": ("Offers to records, strict vs. none", "points", "Weiss"),
    "group_b_hires_change": ("Black hires, NJ law vs. none", "pctchange", "Doleac & Hansen"),
    "group_b_hires_change_northeast": ("Black hires, NJ law vs. none", "pctchange", "Doleac & Hansen, Northeast"),
    "hires_with_record": ("Hires with a record (flagged)", "pct", "Weiss"),
    "days_to_fill": ("Days to the first hire", "d", "SHRM"),
    "employer_belief_b": ("Belief a Black applicant has a record", "pct", "Agan & Starr"),
}
# Outside checks: calibration's CHECKS, never tuned (SPEC.md, Change #32). Days to fill needs the
# first-fill pass, which the page's quick runs skip.
CHECKS = [c for c in calibration.CHECKS if not c["full"]]


# --- Defaults ---------------------------------------------------------------------------

def _fit(sector):
    """The sector's fitted values in the current fit file (only values calibration still fits)."""
    path = config.CALIBRATION_PATH
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        values = json.load(f).get("sectors", {}).get(sector, {}).get("values", {})
    return {name: v for name, v in values.items() if name in calibration.SPEC}


def _config_value(knob, sector):
    if knob["id"] == "FIRE_MULTIPLIER_BAD":
        return config.FIRE_MULTIPLIER_BAD_BY_SECTOR.get(sector, config.FIRE_MULTIPLIER_BAD)
    value = getattr(config, knob["attr"])
    return value[knob["key"]] if knob["key"] else value


def defaults(sector):
    """Every knob's starting value: the fit for learned knobs, config and the sector table otherwise."""
    fit = {**calibration.current(sector), **_fit(sector)}
    row = reward.load_sector(sector)
    out = {}
    for k in all_knobs():
        if k["kind"] == "learned":
            out[k["id"]] = fit[k["id"]]
        elif k["kind"] == "data":
            out[k["id"]] = float(row[k["id"].split(".", 1)[1]])
        else:
            out[k["id"]] = _config_value(k, sector)
    return out


def catalogue():
    sectors = list(pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"])
    return {"groups": groups(),
            "sectors": [{"id": s, "label": SECTOR_LABELS.get(s, s)} for s in sectors],
            "defaults": {s: defaults(s) for s in sectors},
            "targets": {t: {"label": label, "fmt": fmt, "source": source} for t, (label, fmt, source) in TARGETS.items()}}


# --- Running the model ------------------------------------------------------------------

def _check(knobs, settings):
    for id, value in settings.items():
        if id not in knobs:
            raise ValueError(f"no knob called {id!r}")
        k = knobs[id]
        if k["choices"]:
            if value not in k["choices"]:
                raise ValueError(f"{id} must be one of {k['choices']}, not {value!r}")
        elif not isinstance(value, (int, float)) or not (k["min"] <= value <= k["max"]):
            raise ValueError(f"{id} must be between {k['min']} and {k['max']}, not {value!r}")


def _split(knobs, settings, sector):
    """The settings as calibration values, config changes, and sector-table columns."""
    learned, changes, columns = {}, {}, {}
    for id, value in settings.items():
        k = knobs[id]
        if k["kind"] == "learned":
            learned[id] = value
        elif k["kind"] == "data":
            columns[id.split(".", 1)[1]] = float(value)
        elif id == "FIRE_MULTIPLIER_BAD":
            changes["FIRE_MULTIPLIER_BAD_BY_SECTOR"] = {sector: float(value)}
        elif k["key"]:
            changes.setdefault(k["attr"], {})[k["key"]] = float(value)
        else:
            changes[k["attr"]] = value if k["choices"] else int(round(value)) if k["integer"] else float(value)
    if "MINOR_SHARE_OF_MISDEMEANORS" in changes:
        changes["SERIOUS_SHARE_OF_MISDEMEANORS"] = 1 - changes["MINOR_SHARE_OF_MISDEMEANORS"]
    return learned, changes, columns


def _reached(results, s):
    if isinstance(s["regime"], tuple):
        before, after = (results[r]["calibration"][s["measure"]] for r in s["regime"])
        return after - before if s["change"] == "difference" else outcomes.ratio(after, before) - 1
    return results[s["regime"]]["calibration"][s["measure"]]


def _row(s, results, goal):
    """One target: met means within the study's own margin of error (2 standard errors, or the
    tolerance when the study gives none); gap is in units of that margin."""
    t = s["target"]
    reached = float(_reached(results, s))
    se = config.CALIBRATION_STANDARD_ERRORS.get(t)
    scale = 2 * se if se else calibration.tolerance(t, goal[t])
    label, fmt, source = TARGETS[t]
    return {"target": t, "label": label, "fmt": fmt, "source": source, "knob": s.get("name"), "goal": goal[t],
            "reached": reached, "scale": scale, "has_se": bool(se), "gap": (reached - goal[t]) / scale,
            "met": calibration.within_error(t, goal[t], reached)}


def run(sector, settings):
    """The model for one sector with these knob values, under all three rules. Learned values not
    given come from the fit (config's untuned ones only when there is no fit); the rest as config
    and the sector table hold them."""
    if sector not in list(pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"]):
        raise ValueError(f"no sector called {sector!r}")
    knobs = {k["id"]: k for k in all_knobs()}
    _check(knobs, settings)
    learned, changes, columns = _split(knobs, settings, sector)
    learned = {**_fit(sector), **learned}
    with sensitivity.override(changes), calibration.use(sector, learned):
        row = {**reward.load_sector(sector), **columns}
        rewards = reward.sector_rewards(row)
        s = rewards["s"]
        res = {g: outcomes.regime_results(rewards, g, lean=True) for g in REGIMES}
        per_year = {g: solver.solve_long_run(rewards, g, solver.make_view(1.0, planning=False), None,
                                             policy=res[g]["plan"]["policy"])["per_year"]
                    for g in REGIMES}
        goal = calibration.targets(sector)
        return _clean({
            "sector": sector, "surplus_per_day": s, "surplus_per_year": per_year["R0"] * s,
            "costs": {g: {"first_year": (res["R0"]["J_eval"] - res[g]["J_eval"]) * s,
                          "long_run": (per_year["R0"] - per_year[g]) * s} for g in ("R1", "R2")},
            "hires": {g: {"with_record": sum(res[g]["outputs"]["hires_with_record_true"].values()),
                          "black_hires_change": outcomes.ratio(res[g]["calibration"]["group_b_hires"],
                                                               res["R0"]["calibration"]["group_b_hires"]) - 1,
                          "days_empty_per_hire": res[g]["outputs"]["vacant_days_per_hire"]} for g in REGIMES},
            "targets": [_row(p, res, goal) for p in calibration.SPECS],
            "checks": [_row(c, res, goal) for c in CHECKS],
        })


def _clean(value):
    """Plain floats for JSON; NaN becomes None."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, bool) or isinstance(value, str) or value is None:
        return value
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    return None if math.isnan(f) else f


# --- The server ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, kind="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(PAGE) as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/api/catalogue":
            self._send(200, catalogue())
        else:
            self._send(404, {"error": f"nothing at {self.path}"})

    def do_POST(self):
        if self.path != "/api/run":
            return self._send(404, {"error": f"nothing at {self.path}"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            out = run(body.get("sector"), body.get("settings", {}))
        except ValueError as error:
            return self._send(400, {"error": str(error)})
        except Exception as error:                       # the page shows it instead of hanging
            return self._send(500, {"error": f"{type(error).__name__}: {error}"})
        self._send(200, out)

    def log_message(self, *args):
        pass


def make_server(port=PORT):
    """One request at a time: runs change config while they work."""
    return HTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    server = make_server(int(sys.argv[1]) if len(sys.argv) > 1 else PORT)
    print(f"Open http://127.0.0.1:{server.server_address[1]}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
