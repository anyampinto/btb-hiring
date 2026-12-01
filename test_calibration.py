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
    ("screen_logit_scale", 0.3, 5.0), ("group_b_penalty", 0.0, 5.0), ("bias_kappa", 1.0, 4.0),
    ("resume_separation", 0.1, 0.6), ("days_to_interview", 4, 12)])
def test_values_move_targets_in_their_directions(short_window, name, low, high):
    spec = calibration.SPEC[name]
    start = {"record_penalty_felony": 20.0} if name in ("screen_logit_scale", "bias_kappa") else {}
    def at(v):
        return calibration.measure(SECTOR, {**calibration.current(SECTOR), **start, name: v},
                                   spec["regime"])[spec["measure"]]
    assert math.copysign(1, at(high) - at(low)) == spec["direction"]


# --- Fitting -------------------------------------------------------------------------------------

def test_recovery_from_synthetic_targets(monkeypatch):
    """Pick values, compute the targets they produce, fit from elsewhere, get the values back.
    A 120-day window and a felony penalty of 15 days keep the start ratio on its responsive
    stretch: with truthful answers, flagged felons who are really false alarms are always
    hired, so the ratio has a floor (about 0.22) that a short window or a large penalty sits on."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 120)
    truth = {"offer_accept_rate": 0.7, "record_penalty_felony": 15.0, "group_b_penalty": 2.0}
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
    """With a felony penalty the record effect is positive and falls toward 0 as tau_screen
    rises, so an impossible -0.5 leaves tau_screen at its upper bound."""
    base = {**calibration.current(SECTOR), "record_penalty_felony": 20.0}
    top = calibration.bounds("screen_logit_scale")[1]        # where tau_screen will end up
    gap_target = calibration.measure(SECTOR, {**base, "screen_logit_scale": top, "group_b_penalty": 2.0},
                                     "R0")["race_gap"]
    fit = calibration.fit(SECTOR, targets={"record_effect": -0.5, "race_gap_R0": gap_target},
                          names=["screen_logit_scale", "group_b_penalty"], start={"record_penalty_felony": 20.0},
                          max_rounds=3, verbose=False)
    miss = fit["misses"]["record_effect"]
    assert miss["unreachable"] and not miss["met"]
    assert fit["values"]["screen_logit_scale"] == calibration.bounds("screen_logit_scale")[1]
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
