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


def test_hiring_max_world_pairs_attention_with_weiss_and_kappa_with_doleac_hansen():
    w, k = calibration.spec("box_attention", "hiring_max"), calibration.spec("bias_kappa", "hiring_max")
    assert (w["target"], w["measure"], w["regime"], w["change"]) == (
        "offer_change_any_record_max", "offer_share_any_record", ("R0", "R2"), "difference")
    assert (k["target"], k["measure"], k["regime"], k["change"]) == (
        "group_b_hires_change", "group_b_hires", ("R0", "R1"), "ratio")
    assert calibration.spec("group_b_penalty", "hiring_max") == calibration.spec("group_b_penalty")
    assert calibration.WORLDS == ("audit", "hiring_max")      # Weiss's best guess gives omega = 0: every cost is $0
    t = calibration.targets(SECTOR)
    assert (t["offer_change_any_record"], t["offer_change_any_record_max"], t["group_b_hires_change"]) == (
        -0.0053, 0.0121, -0.07)


def test_cross_regime_targets_are_changes(short_window, monkeypatch):
    monkeypatch.setitem(config.RECORD_PENALTY, "felony", 20.0)
    values = {**calibration.current(SECTOR), "box_attention": 0.5, "bias_kappa": 2.0}
    m = {r: calibration.measure(SECTOR, values, r) for r in ("R0", "R1", "R2")}
    offers = calibration.reached(SECTOR, values, calibration.spec("box_attention", "hiring_max"))
    assert offers == pytest.approx(m["R2"]["offer_share_any_record"] - m["R0"]["offer_share_any_record"])
    hires = calibration.reached(SECTOR, values, calibration.spec("bias_kappa", "hiring_max"))
    assert hires == pytest.approx(m["R1"]["group_b_hires"] / m["R0"]["group_b_hires"] - 1)


def test_bisect_reports_a_flat_target():
    r = calibration.bisect(lambda v: 0.25, 1.0, 0.0, 10.0, tol=1e-6)
    assert r["flat"] and r["unreachable"]
    assert not calibration.bisect(lambda v: v, 5.0, 0.0, 10.0, tol=1e-6)["flat"]


def test_a_flat_target_keeps_its_value(short_window, monkeypatch):
    """At omega = 0 every regime is the same, so kappa cannot move the change in group B hires."""
    monkeypatch.setitem(config.RECORD_PENALTY, "felony", 20.0)
    fit = calibration.fit(SECTOR, names=["bias_kappa"], start={"box_attention": 0.0, "bias_kappa": 1.7},
                          max_rounds=1, verbose=False, world="hiring_max")
    assert fit["values"]["bias_kappa"] == 1.7
    assert fit["misses"]["group_b_hires_change"]["unreachable"]


def test_fingerprint_differs_by_world():
    prints = {w: calibration.inputs_fingerprint(w) for w in calibration.WORLDS}
    assert len(set(prints.values())) == len(calibration.WORLDS)
    assert prints["audit"] == calibration.inputs_fingerprint()


def test_each_world_has_its_own_results_file():
    paths = {w: calibration.path(w) for w in calibration.WORLDS}
    assert paths["audit"] == config.CALIBRATION_PATH and len(set(paths.values())) == len(paths)


# --- Judging a fit against the study's own margin of error (SPEC.md, Change #25) -------------------

def test_a_fit_is_judged_against_the_studys_margin_of_error():
    se = config.CALIBRATION_STANDARD_ERRORS["start_ratio_felony"]
    assert calibration.within_error("start_ratio_felony", 0.74, 0.74 - 1.9 * se)
    assert not calibration.within_error("start_ratio_felony", 0.74, 0.74 - 2.1 * se)
    tol = calibration.tolerance("applicants_per_hire", 17.4)       # no published error: the tolerance
    assert calibration.within_error("applicants_per_hire", 17.4, 17.4 + 0.9 * tol)
    assert not calibration.within_error("applicants_per_hire", 17.4, 17.4 + 1.1 * tol)
    assert not calibration.within_error("start_ratio_felony", 0.74, float("nan"))


def test_standard_errors_come_from_the_studies():
    se = config.CALIBRATION_STANDARD_ERRORS
    offers = 21_399 / (1 - 0.067)                                   # Weiss Table 1
    for level, share, ratio in (("minor_misd", 0.019, 0.83), ("serious_misd", 0.042, 0.86), ("felony", 0.006, 0.74)):
        p = ratio * 0.542
        assert se[f"offer_share_{level}"] == pytest.approx(math.sqrt(share * (1 - share) / offers), rel=0.03)
        assert se[f"start_ratio_{level}"] == pytest.approx(math.sqrt(p * (1 - p) / (share * offers)) / 0.542, rel=0.03)
    assert se["start_rate_no_record"] == pytest.approx(math.sqrt(0.542 * 0.458 / 21_399), rel=0.03)
    assert se["applicant_to_interview"] == pytest.approx(math.sqrt(0.147 * 0.853 / 6_401), rel=0.03)   # A&S, 6,401 NJ applications
    assert se["record_effect"] == pytest.approx(0.012 / 0.082, rel=0.03)          # Agan & Starr Table III
    assert se["race_gap_R1"] == pytest.approx(0.013 / 0.104, rel=0.03)            # Table IV
    assert se["race_gap_R0"] == pytest.approx(0.014 / 0.107, rel=0.03)
    assert se["group_b_hires_change"] == pytest.approx(0.07 * 0.0149 / 0.0342, rel=0.03)   # Doleac & Hansen
    assert se["offer_change_any_record_max"] == se["offer_change_any_record"] == 0.0089     # Weiss Table 3
    assert set(se) <= set(calibration.targets(SECTOR))


def test_each_miss_says_whether_it_is_within_the_studys_error(monkeypatch):
    monkeypatch.setattr(calibration, "reached", lambda sector, values, s: values["box_attention"])
    out = calibration.fit(SECTOR, names=["box_attention"], targets={"record_effect": 1.5}, max_rounds=1, verbose=False)
    m = out["misses"]["record_effect"]                      # omega stops at 1: 0.5 short, over 2 standard errors
    assert m["unreachable"] and not m["within_error"]
    out = calibration.fit(SECTOR, names=["box_attention"], targets={"record_effect": 0.63}, max_rounds=1, verbose=False)
    assert out["misses"]["record_effect"]["within_error"]
    assert "within study error" in calibration.format_run({"date": "today", "inputs": "x" * 12, "sectors": {SECTOR: out}})


def test_judging_never_changes_a_fit():
    assert "CALIBRATION_STANDARD_ERRORS" in calibration.FINGERPRINT_IGNORES


# --- The joint polish after the rounds (SPEC.md, Change #27) ----------------------------------------

PAIR = ["record_penalty_minor_misd", "record_penalty_serious_misd"]


def stub_pair(monkeypatch, minor, serious):
    """Measurements of the two start-work ratios as functions of the two penalties (p1, p2)."""
    def fake(sector, values, s):
        p1, p2 = values["record_penalty_minor_misd"], values["record_penalty_serious_misd"]
        return {"start_ratio_minor_misd": minor, "start_ratio_serious_misd": serious}[s["target"]](p1, p2)
    monkeypatch.setattr(calibration, "reached", fake)


def coupled(monkeypatch):
    """Each penalty moves the other's ratio twice as much as its own pairing expects, so one value
    at a time runs into a bound; together they are solved by p1 = 30, p2 = 60."""
    stub_pair(monkeypatch, lambda p1, p2: 1 - (p1 + 2 * p2) / 300, lambda p1, p2: 1 - (p1 + p2) / 300)
    return {"start_ratio_minor_misd": 0.5, "start_ratio_serious_misd": 0.7}


def test_one_value_at_a_time_cannot_solve_a_strongly_coupled_pair(monkeypatch):
    goal = coupled(monkeypatch)
    monkeypatch.setattr(config, "CALIBRATION_POLISH_STEPS", 0)
    out = calibration.fit(SECTOR, names=PAIR, targets=goal, max_rounds=4, verbose=False)
    assert not all(m["met"] for m in out["misses"].values()) and not out["polished"]


def test_the_joint_polish_solves_a_coupled_pair(monkeypatch):
    goal = coupled(monkeypatch)
    out = calibration.fit(SECTOR, names=PAIR, targets=goal, max_rounds=4, verbose=False)
    assert all(m["met"] for m in out["misses"].values()) and out["polished"]
    assert out["values"]["record_penalty_minor_misd"] == pytest.approx(30, abs=2)
    assert out["values"]["record_penalty_serious_misd"] == pytest.approx(60, abs=2)


def test_an_unreachable_target_is_dropped_not_traded_against_the_others(monkeypatch):
    """The serious ratio cannot fall to 0.7 inside the bounds; it must not drag p1 off the minor ratio."""
    stub_pair(monkeypatch, lambda p1, p2: 1 - (p1 + 2 * p2) / 300, lambda p1, p2: 0.95 - p1 / 3000 + p2 / 3000)
    goal = {"start_ratio_minor_misd": 0.5, "start_ratio_serious_misd": 0.7}
    out = calibration.fit(SECTOR, names=PAIR, targets=goal, max_rounds=4, verbose=False,
                          start={"record_penalty_minor_misd": 200.0, "record_penalty_serious_misd": 40.0})
    assert out["misses"]["start_ratio_minor_misd"]["met"]
    assert out["misses"]["start_ratio_serious_misd"]["unreachable"]
    assert out["values"]["record_penalty_minor_misd"] == pytest.approx(150, abs=3)


def test_a_settled_fit_is_not_polished(monkeypatch):
    monkeypatch.setattr(calibration, "reached", lambda sector, values, s: values["box_attention"])
    out = calibration.fit(SECTOR, names=["box_attention"], targets={"record_effect": 0.63}, max_rounds=2, verbose=False)
    assert out["misses"]["record_effect"]["met"] and not out["polished"]


def test_the_polish_freezes_only_the_value_whose_own_target_is_out_of_reach(monkeypatch):
    """The unreachable serious ratio leans on p1 far harder than p1's own ratio does, so solving both
    at once drags p1 to its bound. p1 can still reach its own target, so only p2 is frozen, and p1
    goes back to the minor ratio."""
    stub_pair(monkeypatch, lambda p1, p2: 1 - 0.03 * p1 / 300 - 0.01 * p2 / 300,
              lambda p1, p2: 0.9 - 0.15 * p1 / 300 + 0.01 * p2 / 300)
    goal = {"start_ratio_minor_misd": 0.985, "start_ratio_serious_misd": 0.7}
    pairing = {calibration.spec(n)["target"]: calibration.spec(n) for n in PAIR}
    values, frozen = calibration._polish(SECTOR, {"record_penalty_minor_misd": 200.0,
                                                  "record_penalty_serious_misd": 40.0}, goal, pairing)
    assert frozen == {"record_penalty_serious_misd"}
    assert values["record_penalty_minor_misd"] == pytest.approx(150, abs=3)
