"""Tests for sensitivity.py (SPEC.md, "Sensitivity tests", Change #24)."""

import json

import pytest

import calibration
import config
import sensitivity

SECTOR = "Retail trade"


def test_cases_match_the_spec_ranges():
    cases = {(setting, end): changes for setting, end, changes in sensitivity.CASES}
    assert len(cases) == 12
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
    assert sensitivity.WORLDS == ("audit", "hiring_max")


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
    def fit(sector, start=None, world="audit", verbose=True, **kwargs):
        seen.append({"sector": sector, "world": world, "K": config.RAMP_LAST_DAY, "start": start})
        return {"values": {**calibration.current(sector), **(start or {})}, "rounds": 1, "best_round": 1,
                "misses": {"record_effect": {"met": True, "unreachable": False, "gap": 0.0, "reached": 0.63},
                           "applicant_to_interview": {"met": False, "unreachable": True, "gap": 0.1,
                                                      "reached": 0.25}}}
    monkeypatch.setattr(calibration, "fit", fit)


def test_run_case_refits_inside_the_override(monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    seen = []
    stub_fit(monkeypatch, seen)
    row = sensitivity.run_case("hiring_max", "ramp_last_day", "high", {"RAMP_LAST_DAY": 340, "RAMP_SHAPE": "linear"},
                               SECTOR, {"bias_kappa": 2.0})
    assert seen == [{"sector": SECTOR, "world": "hiring_max", "K": 340, "start": {"bias_kappa": 2.0}}]
    assert row["settings"] == {"RAMP_LAST_DAY": 340, "RAMP_SHAPE": "linear"}
    assert row["values"]["bias_kappa"] == 2.0
    assert row["met"] == ["record_effect"] and row["unreachable"] == ["applicant_to_interview"] and row["missed"] == []
    assert config.RAMP_LAST_DAY == 84 and config.RAMP_SHAPE == "step"
    for key in ("cost_first_year_R1", "cost_first_year_R2", "cost_long_run_R1", "cost_long_run_R2",
                "hires_with_record_R0", "hires_with_record_R2", "group_b_hires_change_R1", "group_b_hires_change_R2"):
        assert key in row and row[key] == row[key], key                 # present and not NaN


def test_main_writes_each_world_and_a_readable_table(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    monkeypatch.setattr(sensitivity, "CASES", [("check_cost", "low", {"CHECK_COST": 30})])
    monkeypatch.setattr(sensitivity, "sectors", lambda: [SECTOR])
    stub_fit(monkeypatch, [])
    out, log = str(tmp_path / "sensitivity_{world}.json"), str(tmp_path / "runs.txt")
    sensitivity.main(["audit"], results_path=out, log_path=log, workers=0)
    rows = json.load(open(out.format(world="audit")))["rows"]
    assert [(r["setting"], r["end"]) for r in rows] == [("base", ""), ("check_cost", "low")]
    text = open(log).read()
    assert "audit world" in text and "check_cost" in text and SECTOR in text
