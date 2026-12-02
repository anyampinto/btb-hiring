"""Tests for calibration.py (SPEC.md Section 4, "How the calibration runs"). Short windows
keep the fitting tests fast."""

import math
import os

import pytest

import calibration
import config
import outcomes

SECTOR = "Retail trade"


@pytest.fixture
def short_window(monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 40)


# --- Bisection ---------------------------------------------------------------------------------

def test_bisect_hits_an_increasing_target():
    r = calibration.bisect(lambda v: v ** 2, 4.0, 0.0, 10.0, tol=1e-6)
    assert r["value"] == pytest.approx(2.0, abs=1e-3) and not r["unreachable"]


def test_bisect_hits_a_decreasing_target():
    r = calibration.bisect(lambda v: -v, -3.0, 0.0, 10.0, tol=1e-6)
    assert r["value"] == pytest.approx(3.0, abs=1e-3)


def test_bisect_on_a_log_scale():
    r = calibration.bisect(math.log, math.log(5.0), 0.1, 50.0, tol=1e-6, log=True)
    assert r["value"] == pytest.approx(5.0, rel=1e-3)


def test_bisect_reports_an_unreachable_target():
    r = calibration.bisect(lambda v: v, 5.0, 0.0, 1.0, tol=1e-6)
    assert r["unreachable"] and r["value"] == 1.0 and r["gap"] == pytest.approx(-4.0)


def test_nan_measurement_counts_as_too_far():
    """e.g. a ratio with no hires at an extreme trial value."""
    r = calibration.bisect(lambda v: v if v < 3 else float("nan"), 2.0, 0.0, 10.0, tol=1e-6)
    assert r["value"] == pytest.approx(2.0, abs=1e-3)


# --- Values, targets, and config -----------------------------------------------------------------

def test_use_sets_and_restores_config():
    before = (config.BIAS_KAPPA, dict(config.RECORD_PENALTY), dict(config.APPLICANTS_PER_DAY))
    with calibration.use(SECTOR, {"bias_kappa": 3.0, "record_penalty_felony": 40.0, "applicants_per_day": 7.0}):
        assert config.BIAS_KAPPA == 3.0 and config.RECORD_PENALTY["felony"] == 40.0
        assert config.APPLICANTS_PER_DAY[SECTOR] == 7.0
    assert (config.BIAS_KAPPA, dict(config.RECORD_PENALTY), dict(config.APPLICANTS_PER_DAY)) == before


def test_targets_follow_the_spec():
    t = calibration.targets(SECTOR)
    assert t["start_ratio_felony"] == 0.74 and t["offer_share_felony"] == 0.006
    assert t["race_gap_R0"] == 0.07 and t["race_gap_R1"] == 0.43 and t["record_effect"] == 0.63
    assert t["applicant_to_interview"] == 0.147 and t["applicants_per_hire"] == pytest.approx(17.44, abs=0.01)
    assert t["vacant_days_per_hire"] == pytest.approx(29.84, abs=0.01)


@pytest.mark.parametrize("name, low, high", [
    ("offer_accept_rate", 0.6, 0.9), ("apply_rate_felony", 0.05, 0.8), ("record_penalty_felony", 5.0, 60.0),
    ("box_attention", 0.2, 1.0), ("group_b_penalty", 0.0, 5.0), ("bias_kappa", 1.0, 4.0),
    ("resume_separation", 0.1, 0.6), ("days_to_interview", 4, 12)])
def test_values_move_targets_in_their_directions(short_window, name, low, high):
    spec = calibration.SPEC[name]
    start = {"record_penalty_felony": 20.0} if name in ("box_attention", "bias_kappa") else {}
    def at(v):
        return calibration.measure(SECTOR, {**calibration.current(SECTOR), **start, name: v},
                                   spec["regime"])[spec["measure"]]
    assert math.copysign(1, at(high) - at(low)) == spec["direction"]


# --- Fitting -------------------------------------------------------------------------------------

def test_recovery_from_synthetic_targets(monkeypatch):
    """Pick values, compute the targets they produce, fit from elsewhere, get the values back.
    A felony penalty of 60 days keeps the start ratio on its responsive stretch. The long-run
    employer (Change #23) hires flagged felons regardless below about 20 days, since a good
    worker is worth far more; and with truthful answers flagged false alarms are always hired,
    so above about 100 days the ratio sits on a floor (about 0.17)."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 120)
    truth = {"offer_accept_rate": 0.7, "record_penalty_felony": 60.0, "group_b_penalty": 2.0}
    names = list(truth)
    base = calibration.current(SECTOR)
    synthetic = {calibration.SPEC[n]["target"]: calibration.measure(SECTOR, {**base, **truth},
                                                                      calibration.SPEC[n]["regime"])[calibration.SPEC[n]["measure"]]
                 for n in names}
    fit = calibration.fit(SECTOR, targets=synthetic, names=names, start={"offer_accept_rate": 0.56,
                          "record_penalty_felony": 0.0, "group_b_penalty": 0.0}, max_rounds=4, verbose=False)
    for target in synthetic:
        assert fit["misses"][target]["met"], (target, fit["misses"][target])
    for n, v in truth.items():
        assert fit["values"][n] == pytest.approx(v, rel=0.1), n


def test_unreachable_target_is_reported_and_the_rest_still_fit(short_window):
    """With a felony penalty the record effect is positive and falls to 0 as omega falls to 0
    (no box is read), so an impossible -0.5 leaves omega at its lower bound."""
    base = {**calibration.current(SECTOR), "record_penalty_felony": 20.0}
    gap_target = calibration.measure(SECTOR, {**base, "box_attention": 0.0, "group_b_penalty": 2.0},
                                     "R0")["race_gap"]
    fit = calibration.fit(SECTOR, targets={"record_effect": -0.5, "race_gap_R0": gap_target},
                          names=["box_attention", "group_b_penalty"], start={"record_penalty_felony": 20.0},
                          max_rounds=3, verbose=False)
    miss = fit["misses"]["record_effect"]
    assert miss["unreachable"] and not miss["met"]
    assert fit["values"]["box_attention"] == 0.0
    assert fit["misses"]["race_gap_R0"]["met"]


# --- Stale fits: the model code is an input too ---------------------------------------------

def test_fingerprint_changes_when_the_model_code_changes(tmp_path, monkeypatch):
    model = tmp_path / "model.py"
    model.write_text("x = 1\n")
    monkeypatch.setattr(calibration, "MODEL_FILES", [str(model)])
    before = calibration.inputs_fingerprint()
    model.write_text("x = 2\n")
    assert calibration.inputs_fingerprint() != before


def test_fingerprint_covers_the_code_the_measurement_runs():
    names = {os.path.basename(path) for path in calibration.MODEL_FILES}
    assert {"simulate.py", "beliefs.py", "reward.py", "solver.py", "flows.py"} <= names
    assert outcomes.regime_results in calibration.MODEL_FUNCTIONS
    assert outcomes.audit in calibration.MODEL_FUNCTIONS


# --- Review fixes (final review of the calibration branch) ---------------------------------------

def test_bisect_flags_unreachable_when_no_finite_value_crosses_the_target():
    """A NaN end is assumed to lie past the target. If no finite value ever gets there,
    the target is unreachable, not just missed."""
    nan = float("nan")
    r = calibration.bisect(lambda v: nan if v < 1 else 10 - v, 0.5, 0.0, 9.0, tol=1e-3)
    assert r["unreachable"] and r["value"] == 9.0 and r["reached"] == 1.0
    r = calibration.bisect(lambda v: nan if v > 5 else 2 + v, 0.5, 0.0, 9.0, tol=1e-3)
    assert r["unreachable"] and r["value"] == 0.0 and r["reached"] == 2.0


def test_bisect_on_a_log_scale_needs_a_positive_lower_bound():
    with pytest.raises(ValueError):
        calibration.bisect(lambda v: v, 0.5, 0.0, 2.0, tol=1e-6, log=True)


def test_log_marks_at_bound_only_for_targets_not_met():
    """Retail's offer_accept_rate sat on its lower bound with its target met (within
    tolerance); the log called it 'at bound', which reads like an unreachable case."""
    low = calibration.bounds("offer_accept_rate")[0]
    miss = {"reached": 0.538, "gap": -0.004, "met": True, "unreachable": False}
    record = {"date": "d", "inputs": "0" * 12, "sectors": {SECTOR: {
        "rounds": 1, "values": {"offer_accept_rate": low},
        "targets": {"start_rate_no_record": 0.542}, "misses": {"start_rate_no_record": miss}}}}
    row = next(line for line in calibration.format_run(record).splitlines() if "offer_accept_rate" in line)
    assert row.split()[-1] == "False"


def test_measure_cache_sees_config_values_that_are_not_passed(short_window, monkeypatch):
    first = calibration.measure(SECTOR, {}, "R0")["race_gap"]
    monkeypatch.setattr(config, "GROUP_B_PENALTY", 10.0)
    assert calibration.measure(SECTOR, {}, "R0")["race_gap"] != first


def test_use_restores_the_original_dicts_in_place():
    original, before = config.RECORD_PENALTY, dict(config.RECORD_PENALTY)
    with calibration.use(SECTOR, {"record_penalty_felony": 40.0}):
        pass
    assert config.RECORD_PENALTY is original and original == before


@pytest.mark.parametrize("attribute", ["APPLY_RATE", "RECORD_PENALTY"])
def test_fingerprint_covers_the_unfitted_keys_of_fitted_values(monkeypatch, attribute):
    before = calibration.inputs_fingerprint()
    monkeypatch.setitem(getattr(config, attribute), "none", 0.5)
    assert calibration.inputs_fingerprint() != before


def test_fingerprint_ignores_settings_the_fit_never_reads(monkeypatch):
    before = calibration.inputs_fingerprint()
    monkeypatch.setattr(config, "INTERVIEW_HOURS", 2.0)
    monkeypatch.setitem(config.CALIBRATION_TARGETS, "employer_belief_b", {"R1": 0.5})
    monkeypatch.setitem(config.CALIBRATION_TARGETS, "days_to_fill", {"check": 50})
    assert calibration.inputs_fingerprint() == before


def test_fingerprint_covers_the_targets_the_fit_uses(monkeypatch):
    before = calibration.inputs_fingerprint()
    monkeypatch.setitem(config.CALIBRATION_TARGETS, "record_effect", {"R0": 0.5})
    assert calibration.inputs_fingerprint() != before


def test_coupled_values_that_swing_still_settle(monkeypatch):
    """The sensitivity refits (food, Dec 1 2026) swung between two answers: kappa 1.2 <-> 2.4,
    omega 0.39 <-> 0.58, each round hitting its own target and undoing the other's. A two-value
    model with the same swing (record effect = omega + a, start rate = a - omega): one value at
    a time, the values trade places every round and never settle (SPEC.md, "The search")."""
    def reached(sector, values, s):
        omega, a = values["box_attention"], values["offer_accept_rate"]
        return {"record_effect": omega + a, "start_rate_no_record": a - omega}[s["target"]]
    monkeypatch.setattr(calibration, "reached", reached)
    fit = calibration.fit(SECTOR, targets={"record_effect": 1.3, "start_rate_no_record": 0.3},
                          names=["box_attention", "offer_accept_rate"],
                          start={"box_attention": 0.2, "offer_accept_rate": 0.65}, verbose=False)
    assert all(m["met"] for m in fit["misses"].values()), fit["misses"]
    assert fit["values"]["box_attention"] == pytest.approx(0.5, abs=0.01)
    assert fit["values"]["offer_accept_rate"] == pytest.approx(0.8, abs=0.01)


def test_each_value_aims_well_inside_its_tolerance(monkeypatch):
    """Bisection stopped anywhere inside a target's tolerance, and coupled values then pushed
    each other's targets just past it: the damped food refit ended 1.2 and 1.7 tolerances off
    (start ratio, felony; race gap, R1). Each value now aims within CALIBRATION_AIM of it."""
    monkeypatch.setattr(calibration, "reached", lambda sector, values, s: values["box_attention"])
    goal = {"record_effect": 0.537}
    v, unreachable = calibration._fit_one(SECTOR, "box_attention", calibration.current(SECTOR), goal, True)
    tol = calibration.tolerance("record_effect", 0.537)
    assert not unreachable and abs(v - 0.537) <= config.CALIBRATION_AIM * tol


def test_best_round_has_the_fewest_misses_and_ties_go_to_the_later_round():
    def round_(*met):
        return {"values": {}, "misses": {f"t{i}": {"met": m, "unreachable": False, "gap": 0.0 if m else 1.0}
                                         for i, m in enumerate(met)}}
    assert calibration._best_round([round_(False, False, True), round_(True, False, True),
                                    round_(False, True, False)]) == 1
    assert calibration._best_round([round_(True, False), round_(False, True)]) == 1


def test_funnel_search_meets_both_targets(monkeypatch):
    """The joint lambda / d_x search, at a 120-day window with a noisy screen (tau_screen = 1).
    The two targets barely separate lambda from d_x (more applications and clearer resumes
    both make the screen pickier), so only the targets are checked, not the values."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 120)
    monkeypatch.setattr(config, "SCREEN_LOGIT_SCALE", 1.0)
    base = calibration.current(SECTOR)
    truth = {"applicants_per_day": 3.0, "resume_separation": 0.4}
    m = calibration.measure(SECTOR, {**base, **truth}, "R1")
    synthetic = {"applicants_per_hire": m["applicants_per_hire"], "applicant_to_interview": m["applicant_to_interview"]}
    fit = calibration.fit(SECTOR, targets=synthetic, names=list(calibration.FUNNEL),
                          start={"applicants_per_day": 1.0, "resume_separation": 0.2},
                          max_rounds=3, verbose=False)
    for target in synthetic:
        assert fit["misses"][target]["met"], (target, fit["misses"][target])


# --- Box attention and the two worlds (SPEC.md, Change #24) ------------------------------------

def test_attention_replaces_the_screen_scale():
    assert "screen_logit_scale" not in calibration.SPEC
    s = calibration.spec("box_attention")
    assert (s["attribute"], s["target"], s["regime"], s["direction"]) == ("BOX_ATTENTION", "record_effect", "R0", +1)
    assert calibration.bounds("box_attention") == (0.0, 1.0)


def test_hiring_world_pairs_attention_with_weiss_and_kappa_with_doleac_hansen():
    w, k = calibration.spec("box_attention", "hiring"), calibration.spec("bias_kappa", "hiring")
    assert (w["target"], w["measure"], w["regime"], w["change"]) == (
        "offer_change_any_record", "offer_share_any_record", ("R0", "R2"), "difference")
    assert (k["target"], k["measure"], k["regime"], k["change"]) == (
        "group_b_hires_change", "group_b_hires", ("R0", "R1"), "ratio")
    assert calibration.spec("box_attention", "hiring_max")["target"] == "offer_change_any_record_max"
    assert calibration.spec("group_b_penalty", "hiring") == calibration.spec("group_b_penalty")
    t = calibration.targets(SECTOR)
    assert (t["offer_change_any_record"], t["offer_change_any_record_max"], t["group_b_hires_change"]) == (
        -0.0053, 0.0121, -0.07)


def test_cross_regime_targets_are_changes(short_window, monkeypatch):
    monkeypatch.setitem(config.RECORD_PENALTY, "felony", 20.0)
    values = {**calibration.current(SECTOR), "box_attention": 0.5, "bias_kappa": 2.0}
    m = {r: calibration.measure(SECTOR, values, r) for r in ("R0", "R1", "R2")}
    offers = calibration.reached(SECTOR, values, calibration.spec("box_attention", "hiring"))
    assert offers == pytest.approx(m["R2"]["offer_share_any_record"] - m["R0"]["offer_share_any_record"])
    hires = calibration.reached(SECTOR, values, calibration.spec("bias_kappa", "hiring"))
    assert hires == pytest.approx(m["R1"]["group_b_hires"] / m["R0"]["group_b_hires"] - 1)


def test_bisect_reports_a_flat_target():
    r = calibration.bisect(lambda v: 0.25, 1.0, 0.0, 10.0, tol=1e-6)
    assert r["flat"] and r["unreachable"]
    assert not calibration.bisect(lambda v: v, 5.0, 0.0, 10.0, tol=1e-6)["flat"]


def test_a_flat_target_keeps_its_value(short_window, monkeypatch):
    """At omega = 0 every regime is the same, so kappa cannot move the change in group B hires."""
    monkeypatch.setitem(config.RECORD_PENALTY, "felony", 20.0)
    fit = calibration.fit(SECTOR, names=["bias_kappa"], start={"box_attention": 0.0, "bias_kappa": 1.7},
                          max_rounds=1, verbose=False, world="hiring")
    assert fit["values"]["bias_kappa"] == 1.7
    assert fit["misses"]["group_b_hires_change"]["unreachable"]


def test_fingerprint_differs_by_world():
    prints = {w: calibration.inputs_fingerprint(w) for w in calibration.WORLDS}
    assert len(set(prints.values())) == len(calibration.WORLDS)
    assert prints["audit"] == calibration.inputs_fingerprint()


def test_each_world_has_its_own_results_file():
    paths = {w: calibration.path(w) for w in calibration.WORLDS}
    assert paths["audit"] == config.CALIBRATION_PATH and len(set(paths.values())) == len(paths)
