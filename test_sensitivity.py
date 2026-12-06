"""Tests for sensitivity.py (SPEC.md, "Sensitivity tests", Changes #24, #31)."""

import json

import pytest

import calibration
import config
import runs
import sensitivity

SECTOR = "Retail trade"
HEALTH = "Health care and social assistance"


def test_cases_match_the_spec_ranges():
    cases = {(setting, end): changes for setting, end, changes in sensitivity.CASES}
    assert len(cases) == 24
    assert cases[("ramp_last_day", "low")] == {"RAMP_LAST_DAY": 42}
    assert cases[("ramp_last_day", "high")] == {"RAMP_LAST_DAY": 340, "RAMP_SHAPE": "linear"}
    assert cases[("ramp_1", "low")] == {"RAMP_1": 0.53} and cases[("ramp_1", "high")] == {"RAMP_1": 0.80}
    assert cases[("quit_rate", "low")] == {"QUIT_RATE_MONTHLY": 0.020}
    assert cases[("quit_rate", "high")] == {"QUIT_RATE_MONTHLY": 0.042}
    assert cases[("days_to_offer", "low")] == {"DAYS_TO_OFFER": 1}
    assert cases[("days_to_offer", "high")] == {"DAYS_TO_OFFER": 7}
    assert cases[("check_cost", "low")] == {"CHECK_COST": 30} and cases[("check_cost", "high")] == {"CHECK_COST": 95}
    assert cases[("record_rate_ratio", "low")] == {
        "RECORD_RATE_RATIO_B_TO_A": {"minor_misd": 2.0, "serious_misd": 2.0, "felony": 1.2}}
    assert cases[("record_rate_ratio", "high")] == {
        "RECORD_RATE_RATIO_B_TO_A": {"minor_misd": 4.0, "serious_misd": 4.0, "felony": 6.0}}
    assert cases[("penalty_spread", "low")] == {"PENALTY_SPREAD": 0.1}
    assert cases[("penalty_spread", "high")] == {"PENALTY_SPREAD": 0.4}
    assert cases[("fire_multiplier_bad", "low")] == {"FIRE_MULTIPLIER_BAD_BY_SECTOR": {HEALTH: 1.0}}
    assert sensitivity.ONLY_IN == {"fire_multiplier_bad": (HEALTH,)}
    assert cases[("admit_rate", "0.8")] == {"ADMIT_RATE": 0.8}
    assert cases[("admit_rate", "0.5")] == {"ADMIT_RATE": 0.5}
    assert cases[("days_to_interview", "7")] == {"DAYS_TO_INTERVIEW": 7}
    assert cases[("days_to_interview", "14")] == {"DAYS_TO_INTERVIEW": 14}
    assert cases[("screen_fixed", "0.67")] == {"SCREEN_LOGIT_SCALE": 0.67}
    assert cases[("screen_fixed", "1.11")] == {"SCREEN_LOGIT_SCALE": 1.11}
    assert sensitivity.NOT_FITTED == {"screen_fixed": ("screen_logit_scale",)}
    assert cases[("check_false_alarm", "0.01")] == {"CHECK_FALSE_ALARM_RATE": 0.01}
    assert cases[("check_false_alarm", "0.05")] == {"CHECK_FALSE_ALARM_RATE": 0.05}
    assert cases[("check_false_alarm", "0.10")] == {"CHECK_FALSE_ALARM_RATE": 0.10}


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
        seen.append({"sector": sector, "K": config.RAMP_LAST_DAY, "start": start})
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
    assert seen == [{"sector": SECTOR, "K": 340, "start": {"bias_kappa": 2.0}}]
    assert row["settings"] == {"RAMP_LAST_DAY": 340, "RAMP_SHAPE": "linear"}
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


def test_the_firing_case_runs_only_in_health_care(tmp_path, monkeypatch):
    """1.5 is health care's value and the top of its range; the other sectors are at 1.0 already."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    case = next(c for c in sensitivity.CASES if c[0] == "fire_multiplier_bad")
    monkeypatch.setattr(sensitivity, "CASES", [case])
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
