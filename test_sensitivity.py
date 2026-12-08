"""Tests for sensitivity.py (SPEC.md, "Sensitivity tests", Changes #24, #31, #39-#45)."""

import json

import pytest

import calibration
import config
import runs
import sensitivity

SECTOR = "Retail trade"
HEALTH = "Health care and social assistance"


def test_cases_are_the_six_agreed_tests():
    """Change #42: the six tests agreed with Anya (tau_screen fixed at both ends is one test)."""
    cases = {(setting, end): changes for setting, end, changes in sensitivity.CASES}
    assert cases == {
        ("apply_rate", "weiss"): {},
        ("screen_fixed", "0.67"): {"SCREEN_LOGIT_SCALE": 0.67},
        ("screen_fixed", "1.11"): {"SCREEN_LOGIT_SCALE": 1.11},
        ("days_to_interview", "7"): {"DAYS_TO_INTERVIEW": 7},
        ("check_false_alarm", "0.05"): {"CHECK_FALSE_ALARM_RATE": 0.05},
        ("admit_rate", "0.5"): {"ADMIT_RATE": 0.5},
        ("record_rate_ratio", "nj_low"): {"RECORD_RATE_RATIO_B_TO_A": {"minor_misd": 2.0, "serious_misd": 2.0,
                                                                        "felony": 4.0}}}
    assert len(sensitivity.CASES) == len(cases)                      # no case listed twice
    assert sensitivity.ONLY_IN == {}
    assert sensitivity.NOT_FITTED == {"screen_fixed": ("screen_logit_scale",)}
    assert sensitivity.EXTRA_FITTED == {"apply_rate": ("apply_rate_minor_misd", "apply_rate_serious_misd",
                                                       "apply_rate_felony")}


def test_the_tests_run_in_health_care_and_food_services_only():
    """Change #45: retail's best fit is not reproduced by a second polish start."""
    assert sensitivity.sectors() == ["Accommodation and food services", HEALTH]


def test_refits_start_around_the_saved_tau_screen_with_lambda_capped():
    """Change #45: polish starts at the saved tau_screen times 0.7 and 1.4 (the saved one is added by the
    fit), lambda capped at 20; without a saved tau_screen, 0.5 and 1.0."""
    got = sensitivity.refit_settings({"screen_logit_scale": 1.0})
    assert got["CALIBRATION_POLISH_STARTS"] == {"screen_logit_scale": (0.7, 1.4)}
    assert got["CALIBRATION_BOUNDS"] == {"applicants_per_day": (config.CALIBRATION_BOUNDS["applicants_per_day"][0], 20.0)}
    assert sensitivity.refit_settings({})["CALIBRATION_POLISH_STARTS"] == {"screen_logit_scale": (0.5, 1.0)}
    second = sensitivity.rounds_first_settings({"screen_logit_scale": 1.0})
    assert second["CALIBRATION_POLISH_STARTS"] == {"screen_logit_scale": (1.0, 0.7, 1.4)}
    assert second["CALIBRATION_SKIP_ROUNDS_FROM_SAVED"] is False and "CALIBRATION_BOUNDS" in second


def test_starts_agree_when_they_meet_as_many_targets_at_nearly_the_same_values():
    names = ["bias_kappa", "screen_logit_scale"]
    best = {"met": 8, "values": {"bias_kappa": 1.69, "screen_logit_scale": 0.741}}
    near = {"met": 8, "values": {"bias_kappa": 1.685, "screen_logit_scale": 0.738}}      # food's two good starts
    ridge = {"met": 8, "values": {"bias_kappa": 1.69, "screen_logit_scale": 0.98}}       # same count, elsewhere
    worse = {"met": 6, "values": dict(best["values"])}
    assert sensitivity.starts_agreeing([best, near, ridge, worse, {"error": "x"}], names) == (2, 4)
    assert sensitivity.starts_agreeing([], names) is None


def test_the_false_alarm_case_stays_inside_weiss_flagged_share():
    """phi = 0.05 is the most Weiss's 6.7% flagged allows: flagged = delta p + phi (1 - p) with p >= 0."""
    phi = sensitivity.CASES[[c[0] for c in sensitivity.CASES].index("check_false_alarm")][2]["CHECK_FALSE_ALARM_RATE"]
    assert phi <= 0.067


def test_override_restores_config_including_dicts_in_place():
    ratios, before = config.RECORD_RATE_RATIO_B_TO_A, dict(config.RECORD_RATE_RATIO_B_TO_A)
    k = config.RAMP_LAST_DAY
    with sensitivity.override({"RAMP_LAST_DAY": 340, "RECORD_RATE_RATIO_B_TO_A": {"felony": 1.2}}):
        assert config.RAMP_LAST_DAY == 340
        assert config.RECORD_RATE_RATIO_B_TO_A["felony"] == 1.2
        assert config.RECORD_RATE_RATIO_B_TO_A["minor_misd"] == before["minor_misd"]   # other keys kept
    assert config.RAMP_LAST_DAY == k
    assert config.RECORD_RATE_RATIO_B_TO_A is ratios and ratios == before


def stub_fit(monkeypatch, seen):
    def fit(sector, start=None, verbose=True, **kwargs):
        seen.append({"sector": sector, "K": config.RAMP_LAST_DAY, "start": start,
                     "starts": dict(config.CALIBRATION_POLISH_STARTS)})
        return {"values": {**calibration.current(sector), **(start or {})}, "rounds": 1, "best_round": 1,
                "misses": {"record_effect": {"met": True, "unreachable": False, "gap": 0.0, "reached": 0.63,
                                             "within_error": True},
                           "applicant_to_interview": {"met": False, "unreachable": True, "gap": 0.1,
                                                      "reached": 0.25, "within_error": False}}}
    monkeypatch.setattr(calibration, "fit", fit)


def test_run_case_refits_inside_the_override(monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    seen = []
    stub_fit(monkeypatch, seen)
    row = sensitivity.run_case("ramp_last_day", "high", {"RAMP_LAST_DAY": 340, "RAMP_SHAPE": "linear"},
                               SECTOR, {"bias_kappa": 2.0})
    assert seen == [{"sector": SECTOR, "K": 340, "start": {"bias_kappa": 2.0},
                     "starts": {"screen_logit_scale": (0.5, 1.0)}}]             # the refit's polish starts
    assert config.CALIBRATION_POLISH_STARTS == {"screen_logit_scale": (0.5, 1.0, 2.0)}   # restored
    assert {k: row["settings"][k] for k in ("RAMP_LAST_DAY", "RAMP_SHAPE", "CALIBRATION_POLISH_STARTS")} == \
        {"RAMP_LAST_DAY": 340, "RAMP_SHAPE": "linear", "CALIBRATION_POLISH_STARTS": {"screen_logit_scale": (0.5, 1.0)}}
    assert row["settings"]["CALIBRATION_BOUNDS"]["applicants_per_day"][1] == 20.0          # lambda capped
    assert config.CALIBRATION_BOUNDS["applicants_per_day"][1] == 40.0                     # restored
    assert row["seconds"] >= 0 and row["machine"]["cores"] and row["starts_agreeing"] is None
    assert row["values"]["bias_kappa"] == 2.0
    assert row["met"] == ["record_effect"] and row["unreachable"] == ["applicant_to_interview"] and row["missed"] == []
    assert row["outside_error"] == ["applicant_to_interview"]          # beyond the study's own margin of error
    assert config.RAMP_LAST_DAY == 84 and config.RAMP_SHAPE == "step"
    for key in ("cost_first_year_R1", "cost_first_year_R2", "cost_long_run_R1", "cost_long_run_R2",
                "hires_with_record_R0", "hires_with_record_R2", "group_b_hires_change_R1", "group_b_hires_change_R2",
                "record_effect_R0"):
        assert key in row and row[key] == row[key], key                 # present and not NaN


def test_the_fixed_screen_case_holds_tau_screen_and_fits_the_rest(monkeypatch):
    """tau_screen stays at the case's value: it is dropped from the start and from the fitted names."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    seen = []
    def fit(sector, start=None, names=None, verbose=True, **kwargs):
        seen.append({"names": names, "start": start, "tau": config.SCREEN_LOGIT_SCALE})
        return {"values": {**calibration.current(sector), **(start or {})}, "rounds": 1, "best_round": 1,
                "misses": {}}
    monkeypatch.setattr(calibration, "fit", fit)
    row = sensitivity.run_case("screen_fixed", "0.67", {"SCREEN_LOGIT_SCALE": 0.67}, SECTOR,
                               {"bias_kappa": 2.0, "screen_logit_scale": 1.11})
    assert seen[0]["tau"] == 0.67 and seen[0]["start"] == {"bias_kappa": 2.0}
    assert "screen_logit_scale" not in seen[0]["names"] and len(seen[0]["names"]) == len(calibration.SPEC) - 1
    assert row["values"]["screen_logit_scale"] == 0.67


def current_fit(tmp_path, monkeypatch):
    """A results file made with today's inputs."""
    fit_path = tmp_path / "calibration.json"
    fit_path.write_text(json.dumps({"inputs": calibration.inputs_fingerprint(),
                                    "sectors": {SECTOR: {"values": calibration.current(SECTOR)}}}))
    monkeypatch.setattr(config, "CALIBRATION_PATH", str(fit_path))
    return fit_path


def test_main_writes_results_a_readable_table_and_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    monkeypatch.setattr(sensitivity, "CASES", [("check_cost", "low", {"CHECK_COST": 30})])
    monkeypatch.setattr(sensitivity, "sectors", lambda: [SECTOR])
    stub_fit(monkeypatch, [])
    current_fit(tmp_path, monkeypatch)
    out, log = str(tmp_path / "sensitivity.json"), str(tmp_path / "runs.txt")
    sensitivity.main(results_path=out, log_path=log, workers=0, runs_root=str(tmp_path / "runs"))
    rows = json.load(open(out))["rows"]
    assert [(r["setting"], r["end"]) for r in rows] == [("base", ""), ("check_cost", "low")]
    text = open(log).read()
    assert "check_cost" in text and SECTOR in text and "outside study error" in text
    index = runs.read_index(str(tmp_path / "runs"))
    assert [(r["type"], r["label"]) for r in index] == [("sensitivity", "baseline"), ("sensitivity", "check_cost_low")]


def test_only_in_limits_a_case_to_the_sectors_it_names(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    monkeypatch.setattr(sensitivity, "CASES", [("fire_multiplier_bad", "low",
                                                {"FIRE_MULTIPLIER_BAD_BY_SECTOR": {HEALTH: 1.0}})])
    monkeypatch.setattr(sensitivity, "ONLY_IN", {"fire_multiplier_bad": (HEALTH,)})
    monkeypatch.setattr(sensitivity, "sectors", lambda: [SECTOR, HEALTH])
    stub_fit(monkeypatch, [])
    stubbed, seen = calibration.fit, []
    def fit(sector, **kwargs):
        seen.append((sector, config.FIRE_MULTIPLIER_BAD_BY_SECTOR[HEALTH]))
        return stubbed(sector, **kwargs)
    monkeypatch.setattr(calibration, "fit", fit)
    current_fit(tmp_path, monkeypatch)
    out, log = str(tmp_path / "s.json"), str(tmp_path / "runs.txt")
    sensitivity.main(results_path=out, log_path=log, workers=0, runs_root=str(tmp_path / "runs"))
    rows = [(r["sector"], r["setting"]) for r in json.load(open(out))["rows"]]
    assert rows == [(SECTOR, "base"), (HEALTH, "base"), (HEALTH, "fire_multiplier_bad")]
    assert seen == [(HEALTH, 1.0)] and config.FIRE_MULTIPLIER_BAD_BY_SECTOR[HEALTH] == 1.5


def test_the_apply_rate_case_fits_alpha_first_then_everything_from_there(monkeypatch):
    """Change #41: alpha_apply alone first (the rest at the current fit), then all values together
    from there, so the second fit starts from a full saved fit; APPLY_RATE is restored afterwards."""
    alpha = {"apply_rate_minor_misd": 0.6, "apply_rate_serious_misd": 0.7, "apply_rate_felony": 0.1}
    before, seen, used = dict(config.APPLY_RATE), [], []
    def fit(sector, start=None, names=None, verbose=True, **kwargs):
        seen.append({"names": list(names), "start": dict(start)})
        found = alpha if len(seen) == 1 else {}
        return {"values": {**calibration.current(sector, names), **start, **found}, "rounds": 2,
                "misses": {}, "starts": []}
    monkeypatch.setattr(calibration, "fit", fit)
    monkeypatch.setattr(sensitivity, "summary", lambda sector: used.append(dict(config.APPLY_RATE)) or {})
    base = calibration.current(SECTOR)
    row = sensitivity.run_case("apply_rate", "weiss", {}, SECTOR, base)
    assert seen[0] == {"names": list(alpha), "start": base}
    assert seen[1]["names"] == [*calibration.SPEC, *alpha] and seen[1]["start"] == {**base, **alpha}
    assert used == [{**before, "minor_misd": 0.6, "serious_misd": 0.7, "felony": 0.1}]   # summarized with alpha
    assert row["values"]["apply_rate_felony"] == 0.1 and row["first_rounds"] == 2
    assert config.APPLY_RATE == before


@pytest.mark.parametrize("problem", ["missing", "stale"])
def test_main_refuses_to_start_without_a_current_fit(tmp_path, monkeypatch, problem):
    """Final review: a stale or missing fit made the base row and every refit start from placeholders."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    monkeypatch.setattr(sensitivity, "CASES", [])
    monkeypatch.setattr(sensitivity, "sectors", lambda: [SECTOR])
    stub_fit(monkeypatch, [])
    fit_path = current_fit(tmp_path, monkeypatch)
    if problem == "missing":
        fit_path.unlink()
    else:
        fit_path.write_text(json.dumps({"inputs": "fitted-with-other-inputs", "sectors": {}}))
    with pytest.raises(SystemExit, match=problem):
        sensitivity.main(results_path=str(tmp_path / "s.json"),
                         log_path=str(tmp_path / "runs.txt"), workers=0, runs_root=str(tmp_path / "runs"))


def test_one_failed_refit_is_recorded_and_the_rest_are_kept(tmp_path, monkeypatch):
    """Final review: one task raising lost the whole run."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    monkeypatch.setattr(sensitivity, "CASES", [("check_cost", "low", {"CHECK_COST": 30}),
                                               ("check_cost", "high", {"CHECK_COST": 95})])
    monkeypatch.setattr(sensitivity, "sectors", lambda: [SECTOR])
    current_fit(tmp_path, monkeypatch)
    stub_fit(monkeypatch, [])
    working = calibration.fit
    def fit(sector, **kwargs):
        if config.CHECK_COST == 95:
            raise RuntimeError("no long-run gain found")
        return working(sector, **kwargs)
    monkeypatch.setattr(calibration, "fit", fit)
    out, log = str(tmp_path / "s.json"), str(tmp_path / "runs.txt")
    sensitivity.main(results_path=out, log_path=log, workers=0, runs_root=str(tmp_path / "runs"))
    rows = {(r["setting"], r["end"]): r for r in json.load(open(out))["rows"]}
    assert "no long-run gain found" in rows[("check_cost", "high")]["error"]
    assert "error" not in rows[("check_cost", "low")] and "cost_first_year_R2" in rows[("check_cost", "low")]
    assert "no long-run gain found" in open(log).read()


def test_a_second_try_runs_the_rounds_and_starts_the_polish_from_the_current_tau(monkeypatch):
    """Change #43: rounds first, then the polish from the current fit's tau_screen, 0.5 and 1.0."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    seen = []
    def fit(sector, start=None, names=None, verbose=True, **kwargs):
        seen.append((config.CALIBRATION_SKIP_ROUNDS_FROM_SAVED, dict(config.CALIBRATION_POLISH_STARTS)))
        return {"values": {**calibration.current(sector), **start}, "rounds": 3, "misses": {}, "starts": []}
    monkeypatch.setattr(calibration, "fit", fit)
    start = {**calibration.current(SECTOR), "screen_logit_scale": 1.107}
    row = sensitivity.run_case("days_to_interview", "7", {"DAYS_TO_INTERVIEW": 7}, SECTOR, start, True)
    assert seen == [(False, {"screen_logit_scale": pytest.approx((1.107, 1.107 * 0.7, 1.107 * 1.4))})]
    assert row["rounds_first"] is True
    assert config.CALIBRATION_SKIP_ROUNDS_FROM_SAVED is True
    assert config.CALIBRATION_POLISH_STARTS == {"screen_logit_scale": (0.5, 1.0, 2.0)}
    error = sensitivity.failed(sensitivity.run_case, ("x", "y", {}, SECTOR, {}, True), ValueError("boom"))
    assert error == {"setting": "x", "end": "y", "sector": SECTOR, "error": "ValueError: boom"}   # with the flag too
