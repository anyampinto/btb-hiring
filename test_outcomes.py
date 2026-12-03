"""Tests for outcomes.py (SPEC.md, "Outcomes and value of asking"). A 60-day
window keeps them fast."""

import numpy as np
import pytest

import config
import flows
import outcomes
import reward
import solver

SECTOR = "Retail trade"
LEVELS = ["minor_misd", "serious_misd", "felony"]


@pytest.fixture(autouse=True)
def short_window(monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 60)


@pytest.fixture(scope="module")
def rewards():
    return reward.sector_rewards(reward.load_sector(SECTOR))


def penalize_records(monkeypatch, days=20.0):
    for level in LEVELS:
        monkeypatch.setitem(config.RECORD_PENALTY, level, days)


def pooled_b(audit):
    f = config.AUDIT_FELONY_SHARE
    return (1 - f) * audit["callback"][("B", "none")] + f * audit["callback"][("B", "felony")]


# --- The audit -------------------------------------------------------------------------------

def test_audit_callback_matches_policy_by_hand(rewards):
    """R1: no ASK at application, so the callback is P(INTERVIEW | not asked)."""
    results = outcomes.regime_results(rewards, "R1")
    p = results["plan"]["policy"]["applied"]                             # long run: no t axis
    w = results["flow"]["arrivals_by_tn"].sum(axis=0) / results["flow"]["arrivals_by_tn"].sum()
    px = flows.truth_tables()["resume"]
    by_hand = sum(w[n] * px @ p[0, 1, :, n, 0] for n in range(len(w)))
    assert results["audit"]["callback"][("B", "felony")] == pytest.approx(by_hand)


def test_audit_under_r0_uses_the_truthful_answer(rewards):
    """R0: the employer asks on the application; a clean applicant answers "no"."""
    results = outcomes.regime_results(rewards, "R0")
    p = results["plan"]["policy"]["applied"]                             # long run: no t axis
    w = results["flow"]["arrivals_by_tn"].sum(axis=0) / results["flow"]["arrivals_by_tn"].sum()
    px = flows.truth_tables()["resume"]
    no = solver.ANSWER_STATES.index("no")
    by_hand = sum(w[n] * px @ p[no, 0, :, n, 0] for n in range(len(w)))
    assert results["audit"]["callback"][("A", "none")] == pytest.approx(by_hand)


def test_audit_mixes_read_and_skipped_boxes(rewards, monkeypatch):
    """R0 with box attention omega (SPEC.md, Change #24): after asking, the callback is
    omega P(INTERVIEW | answer) + (1 - omega) P(INTERVIEW | skipped)."""
    penalize_records(monkeypatch)
    monkeypatch.setattr(config, "BOX_ATTENTION", 0.3)
    results = outcomes.regime_results(rewards, "R0")
    p = results["plan"]["policy"]["applied"]
    w = results["flow"]["arrivals_by_tn"].sum(axis=0) / results["flow"]["arrivals_by_tn"].sum()
    px = flows.truth_tables()["resume"]
    yes = solver.ANSWER_STATES.index("yes")
    after = 0.3 * p[yes, 1, :, :, 0] + 0.7 * p[solver.SKIPPED, 1, :, :, 0]
    by_hand = sum(w[n] * px @ after[:, n] for n in range(len(w)))
    assert results["audit"]["callback"][("B", "felony")] == pytest.approx(by_hand)
    assert results["audit"]["record_effect"] < outcomes.regime_results(
        rewards, "R0", attention=1.0)["audit"]["record_effect"]


def test_offer_share_with_any_record_is_the_flagged_share(rewards):
    c = outcomes.regime_results(rewards, "R2")["calibration"]
    assert c["offer_share_any_record"] == pytest.approx(sum(c[f"offer_share_{l}"] for l in LEVELS))


# --- Definitions -----------------------------------------------------------------------------

def test_every_spec_row_is_reported(rewards):
    results = outcomes.regime_results(rewards, "R2")
    assert set(results["outputs"]) == {
        "days_to_fill", "p_no_hire", "vacant_days_per_hire", "quits", "firings", "refills",
        "ramp_loss", "hires_with_record_true", "hires_with_record_flagged", "group_gap_good",
        "legal_exposure_per_1000", "wrongful_per_1000", "interview_hours_per_hire", "value_of_asking",
        "long_run_per_year"}                                            # Change #23
    assert set(results["calibration"]) == (
        {f"offer_share_{l}" for l in LEVELS} | {f"start_ratio_{l}" for l in LEVELS}
        | {"start_rate_no_record", "hires_with_record", "applicants_per_hire", "applicant_to_interview",
           "interview_to_hire", "race_gap", "record_effect",
           "days_to_fill", "vacant_days_per_hire", "group_b_hires", "employer_belief_b",
           "offer_share_any_record"})                                   # Change #24


def test_hires_with_a_record_by_check_result_at_each_level(rewards):
    """SPEC.md Outputs: share of hires at each record level, by true record and by check result."""
    results = outcomes.regime_results(rewards, "R2")
    flagged = results["outputs"]["hires_with_record_flagged"]
    assert set(flagged) == set(LEVELS)
    assert sum(flagged.values()) == pytest.approx(results["calibration"]["hires_with_record"])

def test_funnel_numbers_multiply_out(rewards):
    """SPEC.md Change #19: applicants per hire = 1 / (applicant -> interview x interview -> hire)."""
    c = outcomes.regime_results(rewards, "R1")["calibration"]
    assert c["applicants_per_hire"] == pytest.approx(1 / (c["applicant_to_interview"] * c["interview_to_hire"]))


def test_lean_results_match_the_full_ones(rewards):
    full = outcomes.regime_results(rewards, "R2")["calibration"]
    lean = outcomes.regime_results(rewards, "R2", lean=True)["calibration"]
    for key in ["start_ratio_felony", "offer_share_felony", "applicants_per_hire", "race_gap"]:
        assert lean[key] == pytest.approx(full[key])


def test_j_eval_comes_from_the_books(rewards):
    results = outcomes.regime_results(rewards, "R1")
    assert results["J_eval"] == pytest.approx(solver.first_year(rewards, "R1", results["plan"]["policy"]), rel=1e-9)


def test_long_run_surplus_is_reported_beside_the_first_year(rewards):
    """SPEC.md Change #23: 365 g of the employer's policy under the truth."""
    results = outcomes.regime_results(rewards, "R1")
    _, evaluation = solver.solve_employer(rewards, "R1")
    assert results["outputs"]["long_run_per_year"] == pytest.approx(evaluation["per_year"], rel=1e-12)
    tables = outcomes.sector_tables("Retail trade")["outputs"]
    assert "long_run_per_year" in tables.index and "long_run_delay_cost_days" in tables.index


def test_without_penalties_nobody_is_rescinded_for_a_record(rewards):
    out = outcomes.regime_results(rewards, "R2")["calibration"]
    for level in LEVELS:
        assert out[f"start_ratio_{level}"] == pytest.approx(1.0, abs=0.05)
    assert out["start_rate_no_record"] == pytest.approx(config.OFFER_ACCEPT_RATE, abs=0.03)


def test_value_of_asking_is_none_where_never_reached(rewards):
    voi = outcomes.regime_results(rewards, "R0")["outputs"]["value_of_asking"]
    assert voi["interviewed"]["employer"] is None and voi["interviewed"]["true"] is None
    assert voi["applied"]["true"] >= -1e-9


def test_no_hire_gives_nan_not_a_crash(rewards, monkeypatch):
    monkeypatch.setattr(config, "GROUP_B_PENALTY", 1e6)
    for level in config.RECORD_LEVELS:
        monkeypatch.setitem(config.RECORD_PENALTY, level, 1e6)    # includes "none": nobody is worth hiring
    out = outcomes.regime_results(rewards, "R0")["outputs"]
    assert np.isnan(out["interview_hours_per_hire"]) and np.isnan(out["days_to_fill"])
    assert out["p_no_hire"] == pytest.approx(1.0)


# --- Directions ------------------------------------------------------------------------------

def test_record_penalty_raises_rescissions_of_flagged(rewards, monkeypatch):
    before = outcomes.regime_results(rewards, "R2")["flow"]["rescinds"][:, 1:].sum()
    penalize_records(monkeypatch)
    after = outcomes.regime_results(rewards, "R2")["flow"]["rescinds"][:, 1:].sum()
    assert after > before


def test_group_penalty_lowers_group_b_callbacks(rewards, monkeypatch):
    before = pooled_b(outcomes.regime_results(rewards, "R1")["audit"])
    monkeypatch.setattr(config, "GROUP_B_PENALTY", 10.0)
    assert pooled_b(outcomes.regime_results(rewards, "R1")["audit"]) < before


def test_bias_widens_the_gap_once_records_matter(rewards, monkeypatch):
    penalize_records(monkeypatch)
    monkeypatch.setattr(config, "BIAS_KAPPA", 2.0)
    r0 = outcomes.regime_results(rewards, "R0")["audit"]["race_gap"]
    r1 = outcomes.regime_results(rewards, "R1")["audit"]["race_gap"]
    assert r1 > r0


def test_log_shows_a_dash_where_value_of_asking_is_never_reached():
    """SPEC.md: a stage never reached not-asked shows "—", not nan."""
    outputs = outcomes.sector_tables(SECTOR)["outputs"]
    assert outputs.loc["value_of_asking_interviewed_true", "R0"] == "—"
    assert outputs.loc["value_of_asking_offered_employer", "R1"] == "—"

# --- Run log ---------------------------------------------------------------------------------

def test_outcome_log_appends(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    log = str(tmp_path / "outcomes.txt")
    outcomes.main(log)
    outcomes.main(log)
    text = open(log).read()
    assert text.count("Run ") == 2 and text.count("Retail trade") == 2 and "target" in text
    assert "delay_cost_days" in text and "value_of_asking_applied_true" in text


def test_funnel_targets_are_for_qualified_applicants():
    """SPEC.md Change #22: 14.7% interviewed; applicants per hire = 1 / (0.147 x CareerPlug's interview -> hire)."""
    t = outcomes.funnel_targets("Retail trade")
    assert t["applicant_to_interview"] == 0.147
    assert t["interview_to_hire"] == 0.39
    assert t["applicants_per_hire"] == pytest.approx(17.44, abs=0.01)
    assert outcomes.funnel_targets("Accommodation and food services")["applicants_per_hire"] == pytest.approx(27.21, abs=0.01)


# --- Using the calibration ---------------------------------------------------------------------

def write_fit(path, inputs, values):
    import json
    with open(path, "w") as f:
        json.dump({"date": "test", "inputs": inputs, "sectors": {SECTOR: {"values": values}}}, f)


def test_current_calibration_is_used(tmp_path, monkeypatch):
    import calibration
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    fit, log = str(tmp_path / "calibration.json"), str(tmp_path / "outcomes.txt")
    write_fit(fit, calibration.inputs_fingerprint(), {"bias_kappa": 2.5})
    outcomes.main(log, fit)
    retail = open(log).read().split("Retail trade")[1].split("Accommodation")[0]
    assert "fitted" in retail and "kappa 2.5" in retail
    assert config.BIAS_KAPPA == 1.0                        # restored afterwards


def test_stale_calibration_is_not_used(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    fit, log = str(tmp_path / "calibration.json"), str(tmp_path / "outcomes.txt")
    write_fit(fit, "fitted-with-other-inputs", {"bias_kappa": 2.5})
    outcomes.main(log, fit)
    assert "stale" in capsys.readouterr().out
    retail = open(log).read().split("Retail trade")[1].split("Accommodation")[0]
    assert "config placeholders" in retail and "kappa 1 |" in retail


def test_each_world_reads_its_own_fit(tmp_path, monkeypatch):
    """SPEC.md Change #24: a hiring_max fit is current only for the hiring_max world."""
    import calibration
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    fit, log = str(tmp_path / "calibration_hiring_max.json"), str(tmp_path / "outcomes.txt")
    write_fit(fit, calibration.inputs_fingerprint("hiring_max"), {"box_attention": 0.25})
    outcomes.main(log, fit, world="hiring_max")
    text = open(log).read()
    assert "hiring_max world" in text and "omega 0.25" in text.split("Retail trade")[1].split("Accommodation")[0]
    outcomes.main(log, fit, world="audit")
    assert "config placeholders" in open(log).read().split("Run ")[-1].split("Accommodation")[0]


def test_the_offer_change_row_shows_both_worlds_targets(monkeypatch):
    """Final review: the hiring_max log showed only the point estimate as the row's target."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    table = outcomes.sector_tables(SECTOR)["calibration"]
    target = table.loc["offer_change_any_record", "target"]
    assert "-0.005" in target and "0.012" in target


def test_the_employer_plans_with_the_spread_of_tastes(monkeypatch):
    """SPEC.md Change #26: only the employer's own plan has the spread; its evaluation and the
    strict benchmark do not."""
    import solver
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    monkeypatch.setattr(config, "PENALTY_SPREAD", 0.25)
    seen = []
    working = solver.solve_long_run
    def spy(*args, **kwargs):
        seen.append((args[3], kwargs.get("spread", 0.0)))
        return working(*args, **kwargs)
    monkeypatch.setattr(solver, "solve_long_run", spy)
    outcomes.regime_results(reward.sector_rewards(reward.load_sector("Retail trade")), "R2")
    assert seen[0] == (config.LOGIT_SCALE, 0.25)
    assert all(spread == 0.0 for _, spread in seen[1:]) and len(seen) == 3
