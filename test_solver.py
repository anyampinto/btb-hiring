"""Tests for solver.py. Short windows keep them fast."""

import numpy as np
import pytest

import beliefs
import config
import flows
import reward
import solver

SECTOR = "Retail trade"
SHORT = 60                       # days; long enough for hires, refills, and the ramp
NONE = config.RECORD_LEVELS.index("none")


@pytest.fixture(scope="module")
def rewards():
    return reward.sector_rewards(reward.load_sector(SECTOR))


def truth():
    return solver.make_view(1.0, planning=False)


def employer(kappa=1.0):
    return solver.make_view(kappa, planning=True)


def restarts(rewards, result):
    """The value of going back to the pile after each restart's delay, at days left t (Change #33)."""
    piles = reward.restart_piles(rewards["applicants_per_day"])
    return lambda t, name: piles[name] @ result["pile"][t]


# --- Hand checks of the recursion ---------------------------------------------------

def test_one_day_left_hire_is_worth_one_day_of_surplus(rewards):
    """t = 1: HIRE earns day 1's surplus; RESCIND earns the vacancy value (0)."""
    result = solver.solve(rewards, "R1", truth(), tau=0, horizon=1)
    for x in beliefs.RESUME_GROUPS:
        for y_i, y in enumerate(beliefs.SCORES):
            b_q = beliefs.quality_belief(x, y)
            for z_i, z in enumerate(beliefs.CHECK_RESULTS):
                b_r = beliefs.record_belief("B", 1.0, "no", z)
                hire = b_q @ rewards["surplus"][:, 0] * b_r.sum()
                assert result["values"]["offered"][1][2, 1, x - 1, y_i, z_i] == pytest.approx(max(hire, 0.0))


@pytest.mark.parametrize("t", [5, 20, SHORT])
def test_interviewed_value_is_best_of_its_action_values(rewards, t):
    """Rebuild OFFER, REJECT, and ASK by hand for one interviewed state (group B,
    x = 3, score medium, not asked) from the solver's own stored values."""
    view = truth()
    result = solver.solve(rewards, "R1", view, tau=0, horizon=SHORT)
    off, restart = result["values"]["offered"], restarts(rewards, result)
    g, x, y = 1, 2, 1
    d = config.DAYS_TO_OFFER + config.DAYS_FOR_CHECK
    back = lambda s: max(s, 0)

    accepted = -rewards["check_cost"] + view["check_forecast"][0, g] @ off[back(t - d)][0, g, x, y]
    declined = restart(back(t - config.DAYS_TO_OFFER), "declined")
    offer = config.OFFER_ACCEPT_RATE * accepted + (1 - config.OFFER_ACCEPT_RATE) * declined
    reject = restart(t, "reject")
    ask = view["answer_forecast"][g] @ result["values"]["interviewed"][t][solver.KNOWN, g, x, y]
    assert result["values"]["interviewed"][t][0, g, x, y] == pytest.approx(max(offer, reject, ask))
    assert result["no_ask_value"]["interviewed"][t][g, x, y] == pytest.approx(max(offer, reject))


def test_solver_returns_ask_and_no_ask_values(rewards):
    """SPEC.md, "Outcomes and value of asking": Q(ASK) and V_no-ask at not-asked states."""
    t, g, x, y = SHORT, 1, 2, 1
    result = solver.solve(rewards, "R1", truth(), tau=0, horizon=SHORT)
    view, off, restart = truth(), result["values"]["offered"], restarts(rewards, result)
    d = config.DAYS_TO_OFFER + config.DAYS_FOR_CHECK
    accepted = -rewards["check_cost"] + view["check_forecast"][0, g] @ off[t - d][0, g, x, y]
    offer = (config.OFFER_ACCEPT_RATE * accepted
             + (1 - config.OFFER_ACCEPT_RATE) * restart(t - config.DAYS_TO_OFFER, "declined"))
    assert result["no_ask_value"]["interviewed"][t][g, x, y] == pytest.approx(max(offer, restart(t, "reject")))
    ask = view["answer_forecast"][g] @ result["values"]["interviewed"][t][solver.KNOWN, g, x, y]
    assert result["ask_value"]["interviewed"][t][g, x, y] == pytest.approx(ask)


def test_asking_is_never_worth_less_under_the_truth(rewards):
    result = solver.solve(rewards, "R2", truth(), tau=0, horizon=SHORT)
    for stage in solver.STAGES:
        assert np.all(result["ask_value"][stage][1:] >= result["no_ask_value"][stage][1:] - 1e-9)


def test_forced_ask_value_equals_state_value(rewards):
    result = solver.solve(rewards, "R0", employer(), tau=0.1, horizon=SHORT)
    np.testing.assert_allclose(result["values"]["applied"][1:, 0], result["ask_value"]["applied"][1:])


def test_empty_pile_waits_a_day(rewards):
    """SPEC.md Change #17: W(t, 0) = v min(1, t) + V_new(t - 1)."""
    r = solver.solve(dict(rewards, vacancy=0.3), "R1", truth(), 0, horizon=SHORT)
    assert r["pile"][SHORT, 0] == pytest.approx(0.3 + r["new_opening"][SHORT - 1])


def test_next_application_averages_the_applied_values(rewards):
    """W(t, n) = sum over g, x of P(g) P(x) V((g, applied, x, n - 1), t)."""
    r = solver.solve(rewards, "R1", truth(), 0, horizon=SHORT)
    n, weights = 2, flows.truth_tables()["arrival"].sum(axis=(2, 3))      # [g, x]
    by_hand = (weights * r["values"]["applied"][SHORT][0, :, :, n - 1]).sum()
    assert r["pile"][SHORT, n] == pytest.approx(by_hand)


def test_new_opening_averages_over_pile_sizes(rewards):
    r = solver.solve(rewards, "R1", truth(), 0, horizon=SHORT)
    p = reward.pile_probs(rewards["applicants_per_day"])
    assert r["new_opening"][SHORT] == pytest.approx(p @ r["pile"][SHORT, :len(p)])


def test_a_fuller_pile_makes_the_screen_pickier(rewards):
    r = solver.solve(dict(rewards, applicants_per_day=10.0), "R1", truth(), 0.1, horizon=SHORT)
    p = r["policy"]["applied"][SHORT, 0, 0, :, :, 0].mean(axis=0)        # P(interview) by n left
    assert p[-1] < p[0]


def test_regime_blocks_ask(rewards):
    result = solver.solve(rewards, "R2", employer(), tau=0.1, horizon=SHORT)
    assert np.all(result["policy"]["applied"][1:, 0, ..., solver.ASK] == 0)
    assert np.all(result["policy"]["interviewed"][1:, 0, ..., solver.ASK] == 0)


@pytest.mark.parametrize("regime", ["R0", "R1", "R2"])
def test_employer_asks_wherever_the_law_allows(rewards, regime):
    """SPEC.md Change #10: asking is free, so where the regime allows ASK and it
    hasn't been asked, the employer asks (no coin flip); where it's banned, never."""
    result = solver.solve(rewards, regime, employer(), tau=0.1, horizon=SHORT)
    for stage in solver.STAGES:
        p_ask = result["policy"][stage][1:, 0, ..., solver.ASK]     # t >= 1, not asked
        expected = 1.0 if config.ASK_ALLOWED[regime][stage] else 0.0
        np.testing.assert_allclose(p_ask, expected, err_msg=f"{regime} {stage}")


def test_screen_scale_defaults_to_tau(rewards):
    a = solver.solve(rewards, "R1", employer(), 0.1, horizon=SHORT)
    b = solver.solve(rewards, "R1", employer(), 0.1, horizon=SHORT, screen_tau=0.1)
    assert a["J"] == b["J"]


def test_screen_scale_acts_only_on_the_resume_screen(rewards):
    """SPEC.md Change #18: tau_screen for INTERVIEW / REJECT at the applied stage only."""
    r = solver.solve(rewards, "R1", employer(), 0.0, horizon=SHORT, screen_tau=1.0)
    for stage in ["interviewed", "offered"]:                 # strict: 0, 1, or an exact tie
        p = r["policy"][stage][1:]
        assert np.all(np.isin(np.round(p, 12), [0.0, 0.5, 1.0]))
    p = r["policy"]["applied"][1:, 0, ..., 0]
    assert np.any((p > 0.01) & (p < 0.99))

def test_probabilities_sum_to_one(rewards):
    result = solver.solve(rewards, "R0", employer(), tau=0.1, horizon=SHORT)
    for stage in solver.STAGES:
        np.testing.assert_allclose(result["policy"][stage][1:].sum(-1), 1.0)


# --- Planning, evaluation, and the benchmark ------------------------------------------------

def test_small_tau_approaches_strict_choice(rewards):
    strict = solver.solve(rewards, "R1", truth(), tau=0, horizon=SHORT)
    nearly = solver.solve(rewards, "R1", truth(), tau=1e-4, horizon=SHORT)
    assert nearly["J"] == pytest.approx(strict["J"], abs=1e-2)


def test_evaluation_equals_planning_without_bias_or_randomness(rewards):
    plan = solver.solve(rewards, "R1", truth(), tau=0, horizon=SHORT)
    evaluation = solver.solve(rewards, "R1", truth(), tau=None, policy=plan["policy"], horizon=SHORT)
    assert evaluation["J"] == pytest.approx(plan["J"])


@pytest.mark.parametrize("tau", [0, 0.1])
def test_more_ask_never_lowers_planning_value(rewards, tau):
    j = {r: solver.solve(rewards, r, employer(), tau, horizon=SHORT)["J"] for r in solver.REGIMES}
    assert j["R0"] >= j["R1"] - 1e-9 and j["R1"] >= j["R2"] - 1e-9


def test_benchmark_beats_employer(rewards, monkeypatch):
    monkeypatch.setattr(config, "BIAS_KAPPA", 1.5)
    monkeypatch.setattr(config, "GROUP_B_PENALTY", 5.0)
    for regime in solver.REGIMES:
        _, evaluation = solver.solve_employer(rewards, regime)
        assert solver.solve_benchmark(rewards, regime)["g"] >= evaluation["g"] - 1e-12


# --- Moving tau and kappa ----------------------------------------------------------------

def test_randomness_is_mistakes_not_value(rewards):
    """SPEC.md Change #21: a choice's value is the average of what its noisy choices get, so
    with the true beliefs and no tastes, planning equals evaluation at any noise level, and
    more noise lowers it."""
    js = []
    for tau, screen in [(0.01, 0.01), (0.1, 0.1), (0.1, 3.0)]:
        plan = solver.solve(rewards, "R1", truth(), tau, horizon=SHORT, screen_tau=screen)
        ev = solver.solve(rewards, "R1", truth(), None, policy=plan["policy"], horizon=SHORT)
        assert plan["J"] == pytest.approx(ev["J"], rel=1e-9)
        js.append(plan["J"])
    assert js[0] > js[1] > js[2]


def test_a_noisy_screener_with_a_busy_pile_still_hires(rewards, monkeypatch):
    """The finding behind Change #21: with log-sum-exp values a noisy screener never hired."""
    for level in ["minor_misd", "serious_misd", "felony"]:
        monkeypatch.setitem(config.RECORD_PENALTY, level, 20.0)
    rw = dict(rewards, applicants_per_day=3.0)
    plan = solver.solve(rw, "R2", employer(), 0.1, screen_tau=3.0)
    assert flows.run(rw, "R2", plan["policy"])["hires"].sum() > 0.5


def interview_chance(rewards, regime, kappa, group):
    """Chance a not-asked applicant in resume group 3 is interviewed, with the whole window left,
    as the day's last application (n = 0 left in the pile)."""
    result = solver.solve(rewards, regime, employer(kappa), tau=1.0, horizon=SHORT)
    return result["policy"]["applied"][SHORT][0, solver.GROUPS.index(group), 2, 0, 0]


def test_more_bias_means_fewer_group_b_interviews(rewards, monkeypatch):
    """Needs a record penalty: with pi_r = 0 the employer barely cares about records."""
    for level in ["minor_misd", "serious_misd", "felony"]:
        monkeypatch.setitem(config.RECORD_PENALTY, level, 20.0)
    unbiased = interview_chance(rewards, "R1", 1.0, "B")
    biased = interview_chance(rewards, "R1", 2.0, "B")
    assert biased < unbiased
    # (Group A's chance moves only slightly, in a direction the model does not pin down: a
    # lower value of starting over makes both rejecting and interviewing look worse.)


def test_group_penalty_means_fewer_group_b_interviews(rewards, monkeypatch):
    before = interview_chance(rewards, "R1", 1.0, "B")
    monkeypatch.setattr(config, "GROUP_B_PENALTY", 10.0)
    assert interview_chance(rewards, "R1", 1.0, "B") < before


def test_record_penalty_matters_less_when_employer_can_ask(rewards, monkeypatch):
    """With a record penalty, ASK is worth more, so delaying it costs real output."""
    for level in ["minor_misd", "serious_misd", "felony"]:
        monkeypatch.setitem(config.RECORD_PENALTY, level, 20.0)
    j = {r: solver.solve(rewards, r, employer(), 0.1, horizon=SHORT)["J"] for r in solver.REGIMES}
    assert j["R0"] > j["R2"]


# --- Saved benchmark and run log ------------------------------------------------------------

def test_benchmark_is_saved_then_loaded_then_resolved(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)        # quick
    path = str(tmp_path / "benchmark.npz")
    sectors = [SECTOR]
    first, status = solver.load_or_solve_benchmark(sectors, path)
    assert "re-solved" in status
    second, status = solver.load_or_solve_benchmark(sectors, path)
    assert "loaded" in status and second == pytest.approx(first)

    monkeypatch.setattr(config, "BIAS_KAPPA", 3.0)        # the employer's inputs don't matter
    assert "loaded" in solver.load_or_solve_benchmark(sectors, path)[1]
    monkeypatch.setattr(config, "CHECK_COST", 80)         # other inputs do
    assert "re-solved" in solver.load_or_solve_benchmark(sectors, path)[1]


def test_run_log_appends(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 20)
    log, bench = str(tmp_path / "runs.txt"), str(tmp_path / "benchmark.npz")
    solver.main(log, bench)
    solver.main(log, bench)
    text = open(log).read()
    assert text.count("Run ") == 2
    assert text.count(SECTOR) == 2
    assert "per year in the long run" in text


# --- The long-run solver (SPEC.md, Change #23) -------------------------------------------------

LONG_PLAN = 8 * 365              # with fast turnover, a plan this long is the long run to ~1e-5


def fast_turnover(rewards):
    """Five times the separation rate, so a long days-left plan reaches the long run sooner."""
    return dict(rewards, separation=5 * rewards["separation"])


@pytest.mark.parametrize("regime", solver.REGIMES)
def test_a_fresh_opening_is_worth_zero_at_the_root(rewards, regime):
    r = solver.solve_long_run(rewards, regime, employer(), 0.1)
    assert abs(r["new_opening"]) < 1e-9
    assert r["per_year"] == pytest.approx(365 * r["g"])


def test_long_run_planning_equals_evaluation_when_beliefs_and_tastes_are_true(rewards):
    plan = solver.solve_long_run(rewards, "R1", truth(), 0.1)
    evaluation = solver.solve_long_run(rewards, "R1", truth(), None, policy=plan["policy"])
    assert evaluation["g"] == pytest.approx(plan["g"], abs=1e-9)


def test_long_run_gain_is_the_limit_of_a_long_plan(rewards):
    """The fixed long-run policy, valued day by day over eight years: each extra day adds g."""
    rw = fast_turnover(rewards)
    lr = solver.solve_long_run(rw, "R1", truth(), 0.1)
    H = LONG_PLAN
    days = solver.solve(rw, "R1", truth(), None, policy=lr["policy"], horizon=H)
    assert (days["new_opening"][H] - days["new_opening"][H - 365]) / 365 == pytest.approx(lr["g"], abs=1e-8)


def test_long_run_policy_is_a_long_plan_far_from_its_end(rewards):
    rw = fast_turnover(rewards)
    lr = solver.solve_long_run(rw, "R1", employer(), 0.1)
    H = LONG_PLAN
    days = solver.solve(rw, "R1", employer(), 0.1, horizon=H)
    for stage in solver.STAGES:
        assert np.abs(days["policy"][stage][H] - lr["policy"][stage]).max() < 1e-4, stage


def test_when_hiring_never_pays_the_gain_is_the_vacancy_value(rewards):
    losing = dict(rewards, surplus=rewards["surplus"] - 5)
    r = solver.solve_long_run(losing, "R1", truth(), 0)
    assert r["g"] == pytest.approx(rewards["vacancy"], abs=1e-9)


def test_a_solve_that_does_not_settle_raises_instead_of_searching_forever(rewards, monkeypatch):
    monkeypatch.setattr(solver, "LONG_RUN_MAX_STEPS", 0)
    with pytest.raises(RuntimeError):
        solver.solve_long_run(rewards, "R1", truth(), 0.1)


def test_long_run_employer_asks_where_allowed(rewards):
    r = solver.solve_long_run(rewards, "R0", employer(), 0.1)
    assert np.all(r["policy"]["applied"][0, ..., solver.ASK] == 1)
    r = solver.solve_long_run(rewards, "R2", employer(), 0.1)
    assert np.all(r["policy"]["applied"][0, ..., solver.ASK] == 0)
    assert np.all(r["policy"]["offered"][0, ..., solver.ASK] == 0)          # never at the offer (Change #29)


def test_policy_at_reads_both_kinds_of_policy(rewards):
    lr = solver.solve_long_run(rewards, "R1", employer(), 0.1)
    days = solver.solve(rewards, "R1", employer(), 0.1, horizon=5)
    for stage in solver.STAGES:
        assert solver.policy_at(lr["policy"], stage, 3) is lr["policy"][stage]
        assert np.array_equal(solver.policy_at(days["policy"], stage, 3), days["policy"][stage][3])



# --- Planning, evaluation, and the benchmark plan for the long run (Change #23) ---------------------

def test_solve_employer_plans_for_the_long_run(rewards):
    plan, evaluation = solver.solve_employer(rewards, "R1")
    assert plan["policy"]["applied"].ndim == solver.STATIONARY_NDIM["applied"]
    assert evaluation["g"] == pytest.approx(plan["g"], abs=1e-9)       # placeholders: no bias, no tastes


def test_earlier_asking_never_hurts_the_benchmark(rewards):
    g = {r: solver.solve_benchmark(rewards, r)["g"] for r in solver.REGIMES}
    assert g["R0"] >= g["R1"] - 1e-12 and g["R1"] >= g["R2"] - 1e-12


def test_first_year_values_a_fixed_policy_over_the_window(rewards, monkeypatch):
    monkeypatch.setattr(config, "WINDOW_DAYS", 30)
    plan, _ = solver.solve_employer(rewards, "R1")
    direct = solver.solve(rewards, "R1", truth(), None, policy=plan["policy"], horizon=30)["J"]
    assert solver.first_year(rewards, "R1", plan["policy"]) == pytest.approx(direct, rel=1e-12)


def test_benchmark_file_is_stale_when_the_solver_code_changes(tmp_path, monkeypatch):
    code = tmp_path / "code.py"
    code.write_text("x = 1\n")
    monkeypatch.setattr(solver, "BENCHMARK_CODE_FILES", [str(code)])
    path = str(tmp_path / "benchmark.npz")
    solver.load_or_solve_benchmark([SECTOR], path)
    assert "loaded" in solver.load_or_solve_benchmark([SECTOR], path)[1]
    code.write_text("x = 2\n")
    assert "re-solved" in solver.load_or_solve_benchmark([SECTOR], path)[1]


# --- No ASK at the offered stage (SPEC.md, Change #29) ----------------------------------------

def felony_penalty(monkeypatch, days=20.0):
    monkeypatch.setitem(config.RECORD_PENALTY, "felony", days)


def test_no_regime_asks_at_the_offered_stage():
    assert not any(config.ASK_ALLOWED[r]["offered"] for r in solver.REGIMES)
    assert config.ASK_ALLOWED["R1"] == {"applied": False, "interviewed": True, "offered": False}
    assert not any(config.ASK_ALLOWED["R2"].values())                    # R2 learns only from the check


def test_r2_learns_the_record_only_from_the_check(rewards, monkeypatch):
    """With a felony penalty, the R2 employer rescinds more after a felony flag than after a clean check."""
    felony_penalty(monkeypatch)
    p = solver.solve_long_run(rewards, "R2", employer(), 0.1)["policy"]["offered"][solver.NOT_ASKED]
    hire_clean, hire_felony = p[..., 0, 0], p[..., beliefs.CHECK_RESULTS.index("felony"), 0]
    assert hire_felony.mean() < hire_clean.mean()


# --- Applications pile up while the employer is busy (SPEC.md, Change #33) ---------------------

def one_day_delays(monkeypatch):
    monkeypatch.setattr(reward, "restart_delays",
                        lambda: {"fresh": 1, "reject": 1, "declined": 1, "rescind": 1})


@pytest.mark.parametrize("regime", solver.REGIMES)
def test_each_restart_is_worth_its_pile_at_the_solution(rewards, regime):
    r = solver.solve_long_run(rewards, regime, employer(), 0.1)
    piles = reward.restart_piles(rewards["applicants_per_day"])
    for name in solver.RESTARTS:
        assert r["restart"][name] == pytest.approx(piles[name] @ r["pile"], abs=1e-9)
    assert np.max(np.abs(r["error"])) <= solver.LONG_RUN_TOLERANCE


def test_with_one_day_delays_every_restart_is_a_fresh_opening(rewards, monkeypatch):
    """d = 1 everywhere is the model before Change #33: every restart is worth 0, and g is the root
    of V_new(g) with restarts at 0, found here by bisection."""
    one_day_delays(monkeypatch)
    r = solver.solve_long_run(rewards, "R1", employer(), 0.1)
    assert all(abs(r["restart"][name]) < 1e-8 for name in solver.RESTARTS)
    piles = reward.restart_piles(rewards["applicants_per_day"])
    zero = dict.fromkeys(solver.RESTARTS, 0.0)
    v_new = lambda g: solver._long_run_pass(g, zero, rewards, "R1", employer(), 0.1, 0.1, None, piles)["new_opening"]
    low, high = rewards["vacancy"] - 1, rewards["vacancy"] + 1
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if v_new(mid) > 0 else (low, mid)
    assert r["g"] == pytest.approx((low + high) / 2, abs=1e-10)


def test_with_one_day_delays_the_days_left_restarts_are_fresh_openings(rewards, monkeypatch):
    one_day_delays(monkeypatch)
    r = solver.solve(rewards, "R1", truth(), 0, horizon=SHORT)
    restart = restarts(rewards, r)
    for name in solver.RESTARTS:
        assert restart(SHORT, name) == pytest.approx(r["new_opening"][SHORT])


def test_longer_delays_find_bigger_piles_and_are_worth_more(rewards):
    """A strict employer can always toss an application, so a bigger pile is never worth less:
    W(N) rises with N, and each later restart finds a bigger pile than the one before."""
    r = solver.solve_benchmark(rewards, "R1")
    assert np.all(np.diff(r["pile"]) >= -1e-12)
    values = [0.0] + [r["restart"][name] for name in solver.RESTARTS]         # fresh first, worth 0
    assert all(later >= earlier - 1e-12 for earlier, later in zip(values, values[1:]))
    assert values[-1] > 0


def test_the_pile_covers_the_biggest_restart(rewards):
    r = solver.solve_long_run(rewards, "R1", employer(), 0.1)
    biggest = rewards["applicants_per_day"] * max(reward.restart_delays().values())
    assert len(r["pile"]) == len(reward.pile_probs(biggest))


def test_long_run_gain_is_the_limit_of_a_long_plan_with_a_record_penalty(rewards, monkeypatch):
    """The days-left recursion and the long run agree on the restarts after a busy stretch."""
    felony_penalty(monkeypatch)
    rw = fast_turnover(rewards)
    lr = solver.solve_long_run(rw, "R2", employer(), 0.1)
    H = LONG_PLAN
    days = solver.solve(rw, "R2", truth(), None, policy=lr["policy"], horizon=H)
    evaluation = solver.solve_long_run(rw, "R2", truth(), None, policy=lr["policy"])
    assert (days["new_opening"][H] - days["new_opening"][H - 365]) / 365 == pytest.approx(evaluation["g"], abs=1e-8)


def test_days_left_plan_matches_the_long_run_far_from_its_end_with_a_record_penalty(rewards, monkeypatch):
    felony_penalty(monkeypatch)
    rw = fast_turnover(rewards)
    lr = solver.solve_long_run(rw, "R2", employer(), 0.1)
    days = solver.solve(rw, "R2", employer(), 0.1, horizon=LONG_PLAN)
    for stage in solver.STAGES:
        assert np.max(np.abs(days["policy"][stage][LONG_PLAN] - lr["policy"][stage])) < 1e-4, stage


def test_first_year_as_the_employer_sees_it_includes_its_tastes(rewards, monkeypatch):
    """SPEC.md, Change #34: the perceived first-year value counts the employer's penalties."""
    monkeypatch.setattr(config, "WINDOW_DAYS", 60)
    felony_penalty(monkeypatch)
    plan, _ = solver.solve_employer(rewards, "R2")
    real = solver.first_year(rewards, "R2", plan["policy"])
    perceived = solver.first_year(rewards, "R2", plan["policy"], planning=True)
    direct = solver.solve(rewards, "R2", employer(), None, policy=plan["policy"], horizon=60)["J"]
    assert perceived == pytest.approx(direct, rel=1e-12) and perceived < real


# --- A spread of tastes at the cancel-or-keep choice (SPEC.md, Change #26) ---------------------

def test_the_spread_scales_with_the_dislike_at_stake():
    penalty = np.zeros((3, 2, 4))
    penalty[:, :, 3] = 60.0                                  # [u, g, z]: only a felony flag carries a dislike
    scale = solver.offered_scale(0.1, 0.2, penalty)
    assert scale.shape == (3, 2, 1, 1, 4, 1)
    assert np.all(scale[..., :3, :] == 0.1) and np.allclose(scale[..., 3, :], 12.0)
    assert solver.offered_scale(0.1, 0.0, penalty) == 0.1    # no spread: one manager, as before
    assert solver.offered_scale(0, 0.2, penalty) == 0        # a strict employer (the benchmark) has none


def hire_after_felony_flag(rewards, monkeypatch, dislike, spread):
    """P(HIRE) for a group A applicant with the strongest resume and interview, who said yes
    and whose check found a felony."""
    monkeypatch.setitem(config.RECORD_PENALTY, "felony", dislike)
    plan = solver.solve_long_run(rewards, "R2", employer(), 0.1, spread=spread)
    yes = 1 + beliefs.ANSWERS.index("yes")
    return plan["policy"]["offered"][yes, 0, -1, -1, beliefs.CHECK_RESULTS.index("felony"), 0]


def test_a_spread_of_tastes_turns_the_cancel_cliff_into_a_slope(rewards, monkeypatch):
    low, high = 0.0, 300.0                                   # find where one manager flips from keep to cancel
    for _ in range(12):
        mid = (low + high) / 2
        low, high = (mid, high) if hire_after_felony_flag(rewards, monkeypatch, mid, 0.0) > 0.5 else (low, mid)
    edge = (low + high) / 2
    cliff = [hire_after_felony_flag(rewards, monkeypatch, edge + d, 0.0) for d in (-3, 3)]
    slope = [hire_after_felony_flag(rewards, monkeypatch, edge + d, 0.2) for d in (-3, 3)]
    assert cliff[0] > 0.95 and cliff[1] < 0.05               # one manager: all or nothing within 6 days
    assert 0.2 < slope[1] < slope[0] < 0.8                   # many managers: a gentle slide


def test_solve_employer_uses_the_configured_spread(rewards, monkeypatch):
    monkeypatch.setattr(config, "PENALTY_SPREAD", 0.25)
    seen = []
    working = solver.solve_long_run
    def spy(*args, **kwargs):
        seen.append(kwargs.get("spread", 0.0))
        return working(*args, **kwargs)
    monkeypatch.setattr(solver, "solve_long_run", spy)
    solver.solve_employer(rewards, "R2")
    assert seen == [0.25, 0.0]                               # the plan has it; the evaluation of that plan does not
