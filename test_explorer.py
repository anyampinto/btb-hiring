"""Tests for explorer.py, the local page for turning the model's knobs."""

import copy
import json
import threading
import urllib.error
import urllib.request

import pytest

import calibration
import config
import explorer
import reward
import sensitivity

SECTOR = "Retail trade"
HEALTH = "Health care and social assistance"


def config_snapshot():
    return {k: copy.deepcopy(getattr(config, k)) for k in dir(config) if k.isupper()}


def test_every_config_setting_is_a_knob_or_left_out_for_a_reason():
    covered = {k["attr"] for k in explorer.all_knobs() if k["attr"]}
    names = {k for k in dir(config) if k.isupper()}
    assert names - covered - set(explorer.NOT_KNOBS) == set()
    assert set(explorer.NOT_KNOBS) <= names                     # no stale entries
    assert all(reason for reason in explorer.NOT_KNOBS.values())


def test_every_learned_value_is_a_knob_paired_with_its_target_in_each_world():
    knobs = {k["id"]: k for k in explorer.all_knobs()}
    for name in calibration.SPEC:
        assert knobs[name]["kind"] == "learned"
        for world in calibration.WORLDS:
            assert knobs[name]["targets"][world] == calibration.spec(name, world)["target"]
    assert len({k["id"] for k in explorer.all_knobs()}) == len(explorer.all_knobs())


def test_learned_defaults_come_from_the_worlds_fit_and_the_rest_from_config(tmp_path, monkeypatch):
    fit = {**calibration.current(SECTOR), "bias_kappa": 2.5}
    path = tmp_path / "fit.json"
    path.write_text(json.dumps({"sectors": {SECTOR: {"values": fit}}}))
    monkeypatch.setattr(calibration, "path", lambda world: str(path))
    d = explorer.defaults("audit", SECTOR)
    assert d["bias_kappa"] == 2.5
    assert d["CHECK_COST"] == config.CHECK_COST
    assert d["RECORD_RATE_RATIO_B_TO_A.felony"] == config.RECORD_RATE_RATIO_B_TO_A["felony"]
    assert d["sector.quit_rate_monthly"] == reward.load_sector(SECTOR)["quit_rate_monthly"]
    assert d["FIRE_MULTIPLIER_BAD"] == 1.0
    assert explorer.defaults("audit", HEALTH)["FIRE_MULTIPLIER_BAD"] == 1.5      # the health care override
    path.unlink()                                                               # no fit: config's values
    assert explorer.defaults("audit", SECTOR)["bias_kappa"] == calibration.current(SECTOR)["bias_kappa"]


def test_a_run_without_learned_values_uses_the_worlds_fit(tmp_path, monkeypatch):
    """Not config's untuned starting values: a bare API call ran a model no study matched."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    fit = {**calibration.current(SECTOR), "bias_kappa": 2.5, "record_penalty_felony": 40.0, "box_attention": 0.5}
    path = tmp_path / "fit.json"
    path.write_text(json.dumps({"sectors": {SECTOR: {"values": fit}}}))
    monkeypatch.setattr(calibration, "path", lambda world: str(path))
    assert explorer.run("audit", SECTOR, {"CHECK_COST": 60}) == explorer.run("audit", SECTOR, {**fit, "CHECK_COST": 60})


def test_run_gives_the_same_numbers_as_the_sensitivity_summary(monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    values = {**calibration.current(SECTOR), "bias_kappa": 2.0, "box_attention": 0.5, "record_penalty_felony": 40.0}
    out = explorer.run("audit", SECTOR, values)
    with calibration.use(SECTOR, values):
        want = sensitivity.summary(SECTOR)
    for regime in ("R1", "R2"):
        assert out["costs"][regime]["first_year"] == pytest.approx(want[f"cost_first_year_{regime}"])
        assert out["costs"][regime]["long_run"] == pytest.approx(want[f"cost_long_run_{regime}"])
        assert out["hires"][regime]["black_hires_change"] == pytest.approx(want[f"group_b_hires_change_{regime}"])
    for regime in ("R0", "R1", "R2"):
        assert out["hires"][regime]["with_record"] == pytest.approx(want[f"hires_with_record_{regime}"])
    assert out["surplus_per_year"] == pytest.approx(want["long_run_surplus_R0"])


def test_assumptions_and_sector_data_move_the_model_like_the_config_does(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    monkeypatch.setattr(calibration, "path", lambda world: str(tmp_path / "no_fit.json"))   # config's values
    out = explorer.run("audit", SECTOR, {"CHECK_COST": 95, "sector.quit_rate_monthly": 0.042,
                                         "RECORD_RATE_RATIO_B_TO_A.felony": 1.2})
    with sensitivity.override({"CHECK_COST": 95, "QUIT_RATE_MONTHLY": 0.042,
                               "RECORD_RATE_RATIO_B_TO_A": {"felony": 1.2}}):
        want = sensitivity.summary(SECTOR)
    assert out["costs"]["R2"]["first_year"] == pytest.approx(want["cost_first_year_R2"])
    assert out["costs"]["R1"]["long_run"] == pytest.approx(want["cost_long_run_R1"])


def test_run_keeps_the_misdemeanor_split_whole_and_restores_config(monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    before = config_snapshot()
    seen = []
    working = reward.sector_rewards
    def spy(sector):
        seen.append((config.MINOR_SHARE_OF_MISDEMEANORS, config.SERIOUS_SHARE_OF_MISDEMEANORS,
                     config.FIRE_MULTIPLIER_BAD_BY_SECTOR.get(SECTOR), sector["omega"]))
        return working(sector)
    monkeypatch.setattr(reward, "sector_rewards", spy)
    explorer.run("audit", SECTOR, {"MINOR_SHARE_OF_MISDEMEANORS": 0.4, "FIRE_MULTIPLIER_BAD": 1.3,
                                   "sector.omega": 0.6, "bias_kappa": 3.0})
    assert seen[0] == pytest.approx((0.4, 0.6, 1.3, 0.6))
    after = config_snapshot()
    after["WINDOW_DAYS"] = before["WINDOW_DAYS"]
    assert after == before


@pytest.mark.parametrize("settings, problem", [({"no_such_knob": 1.0}, "no_such_knob"),
                                               ({"CHECK_COST": -5}, "CHECK_COST"),
                                               ({"RAMP_SHAPE": "wiggly"}, "RAMP_SHAPE"),
                                               ({"CHECK_FALSE_ALARM_RATE": 0.0}, "CHECK_FALSE_ALARM_RATE")])
def test_run_refuses_unknown_knobs_and_values_off_the_slider(settings, problem):
    with pytest.raises(ValueError, match=problem):
        explorer.run("audit", SECTOR, settings)


def test_targets_follow_each_worlds_pairings_and_say_whether_each_is_met(monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    values = calibration.current(SECTOR)
    out = explorer.run("hiring_max", SECTOR, values)
    pairing = {calibration.spec(n, "hiring_max")["target"]: calibration.spec(n, "hiring_max") for n in calibration.SPEC}
    assert [r["target"] for r in out["targets"]] == list(pairing)
    goal = calibration.targets(SECTOR)
    for row in out["targets"]:
        t = row["target"]
        want = calibration.reached(SECTOR, values, pairing[t])
        assert row["goal"] == goal[t] and row["reached"] == pytest.approx(want)
        assert row["met"] == calibration.within_error(t, goal[t], want)          # the study's own margin of error
        se = config.CALIBRATION_STANDARD_ERRORS.get(t)
        assert row["scale"] == (2 * se if se else calibration.tolerance(t, goal[t]))
        assert row["gap"] == pytest.approx((want - goal[t]) / row["scale"])
        assert row["knob"] == pairing[t]["name"] and row["label"]
    assert {c["target"] for c in out["checks"]} == {"record_effect", "race_gap_R1"}
    audit = explorer.run("audit", SECTOR, values)
    assert {c["target"] for c in audit["checks"]} == {"offer_change_any_record", "group_b_hires_change"}


def test_the_server_answers_the_page_the_catalogue_and_a_run(monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    server = explorer.make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    post = lambda body: urllib.request.Request(base + "/api/run", data=json.dumps(body).encode(),
                                               headers={"Content-Type": "application/json"})
    try:
        assert "<title>" in urllib.request.urlopen(base + "/").read().decode()
        catalogue = json.load(urllib.request.urlopen(base + "/api/catalogue"))
        assert [g["id"] for g in catalogue["groups"]] == ["employer", "applicants", "screening", "process",
                                                          "job", "model"]
        assert set(catalogue["defaults"]) == set(calibration.WORLDS)
        out = json.load(urllib.request.urlopen(post({"world": "audit", "sector": SECTOR, "settings": {}})))
        assert len(out["targets"]) == 13 and "first_year" in out["costs"]["R2"]
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(post({"world": "nowhere", "sector": SECTOR, "settings": {}}))
        assert error.value.code == 400 and "nowhere" in json.load(error.value)["error"]
    finally:
        server.shutdown()
        server.server_close()


def test_sliders_that_only_break_the_fit_are_left_out():
    """Score cuts and noise spreads only rescale the interview and resume."""
    ids = {k["id"] for k in explorer.all_knobs()}
    gone = {"SCORE_CUT_LOW", "SCORE_CUT_HIGH", "RESUME_SD", "INTERVIEW_SCORE_SD"}
    assert not ids & gone and gone <= set(explorer.NOT_KNOBS)
    assert {"COVERAGE_SHARE", "OVERTIME_PREMIUM", "PENALTY_SPREAD"} <= ids
    false_alarm = next(k for k in explorer.all_knobs() if k["id"] == "CHECK_FALSE_ALARM_RATE")
    assert false_alarm["min"] == 0.01                          # at 0 the long-run solve finds no answer


def test_coworker_coverage_moves_the_model(monkeypatch):
    """It was read once at import, so the slider did nothing (SPEC.md, Change #26)."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    start = {k: v for k, v in explorer.defaults("audit", SECTOR).items() if k != "WINDOW_DAYS"}   # 20 is off its slider
    none = explorer.run("audit", SECTOR, start)
    half = explorer.run("audit", SECTOR, {**start, "COVERAGE_SHARE": 0.5})
    assert half["costs"]["R2"]["first_year"] != pytest.approx(none["costs"]["R2"]["first_year"])
