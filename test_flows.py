"""Tests for flows.py: the exact forward pass through the employer's policy
(SPEC.md, "Outcomes and value of asking")."""

import numpy as np
import pytest

import beliefs
import config
import flows
import reward
import simulate
import solver

SECTOR = "Retail trade"


@pytest.fixture(scope="module")
def rewards():
    return reward.sector_rewards(reward.load_sector(SECTOR))


# --- A Monte Carlo of openings, for the cross-check -------------------------------------------

def applicant_batches(rng, size=100_000):
    """Endless applicants from simulate.simulate, as integer indexes into the solver's axes."""
    while True:
        df = simulate.simulate(size, rng)
        cols = {
            "g": df["group"].map({g: i for i, g in enumerate(solver.GROUPS)}).to_numpy(),
            "r": df["record"].map({r: i for i, r in enumerate(config.RECORD_LEVELS)}).to_numpy(),
            "q": df["quality"].map({q: i for i, q in enumerate(reward.QUALITIES)}).to_numpy(),
            "x": df["resume_signal"].to_numpy() - 1,
            "y": df["interview_score"].map({y: i for i, y in enumerate(beliefs.SCORES)}).to_numpy(),
            "u": df["ask_answer"].map({u: i for i, u in enumerate(solver.ANSWER_STATES)}).to_numpy(),
            "z": df["check_result"].map({z: i for i, z in enumerate(beliefs.CHECK_RESULTS)}).to_numpy(),
            "acc": df["offer_accepted"].to_numpy(),
        }
        for i in range(size):
            yield {k: v[i] for k, v in cols.items()}


def simulate_openings(rewards, policy, n_openings, horizon, rng):
    """Walk n_openings openings through the policy, one application at a time, using each
    applicant's own potential observations. Each restart finds a pile of
    min(Poisson(lambda b), N_max) applications, read in turn at no time cost, where b is the days
    since the pile was last read: t_int after REJECT at the interviewed stage, t_int + t_off after a
    declined offer, t_int + t_off + t_chk after RESCIND, and 1 otherwise (SPEC.md, Changes #17,
    #33). An empty pile is a vacant day, then tomorrow's pile. Returns the mean and standard error
    per opening of everything flows.run counts that the outputs use."""
    choose = lambda p: min(int(np.searchsorted(np.cumsum(p), rng.random())), len(p) - 1)
    t_int, t_off = config.DAYS_TO_INTERVIEW, config.DAYS_TO_OFFER
    d = t_off + config.DAYS_FOR_CHECK
    K = reward.tenure_states() - 1
    n_max = len(reward.restart_piles(rewards["applicants_per_day"])["fresh"]) - 1
    yes, none, clean = solver.ANSWER_STATES.index("yes"), config.RECORD_LEVELS.index("none"), 0
    days = np.arange(horizon + 1)
    earned = np.array([np.concatenate([[0.0], np.cumsum(rewards["surplus"][q, np.minimum(days[1:] - 1, K)])])
                       for q in range(len(reward.QUALITIES))])        # earned[q, n]: first n days on the job
    people = applicant_batches(rng)
    keys = ["books", "applications", "hires", "interviews", "rescinds", "wrongful", "rejects_after_yes",
            "quits", "fires", "first_hire", "first_hire_days"] + [
        f"{k}_{z}" for k in ("checked", "hires_by_check") for z in range(len(beliefs.CHECK_RESULTS))]
    totals = {k: np.zeros(n_openings) for k in keys}
    for i in range(n_openings):
        t, value, vacant = horizon, 0.0, 0.0
        left, busy = None, 1                            # None: the job goes back to its pile today,
        while t >= 1:                                   # with `busy` days of applications in it
            if left is None:
                left = min(rng.poisson(rewards["applicants_per_day"] * busy), n_max) - 1
            if left < 0:                                # empty pile: a vacant day
                vacant += min(1, t)
                t, left, busy = t - 1, None, 1
                continue
            a, u, stage, restart = next(people), 0, "applied", True
            totals["applications"][i] += 1
            while True:
                idx = {"applied": (u, a["g"], a["x"], left),
                       "interviewed": (u, a["g"], a["x"], a["y"]),
                       "offered": (u, a["g"], a["x"], a["y"], a["z"])}[stage]
                action = choose(solver.policy_at(policy, stage, t)[idx])
                if action == solver.ASK:
                    u = a["u"]
                    continue
                if action == 1:                                         # REJECT or RESCIND
                    if stage == "offered":
                        totals["rescinds"][i] += 1
                        totals["wrongful"][i] += a["r"] == none and a["z"] != clean
                        busy = t_int + d
                    else:
                        totals["rejects_after_yes"][i] += u == yes
                        busy = t_int
                    if stage == "applied":                              # next application, same day
                        left -= 1
                        restart = False
                    break
                if stage == "applied":                                  # INTERVIEW
                    totals["interviews"][i] += 1
                    value -= rewards["interview_cost"]
                    vacant += min(t_int, t)
                    t, stage = t - t_int, "interviewed"
                elif stage == "interviewed":                            # OFFER
                    if a["acc"]:
                        value -= rewards["check_cost"]
                        vacant += min(d, t)
                        t, stage = t - d, "offered"
                        if t >= 1:
                            totals[f"checked_{a['z']}"][i] += 1
                    else:
                        vacant += min(t_off, t)
                        t, busy = t - t_off, t_int + t_off
                        break
                else:                                                   # HIRE: a spell of L days
                    totals["hires"][i] += 1
                    totals[f"hires_by_check_{a['z']}"][i] += 1
                    if not totals["first_hire"][i]:
                        totals["first_hire"][i], totals["first_hire_days"][i] = 1, horizon - t
                    lam = rewards["separation"][a["q"], a["r"]]
                    spell = rng.geometric(lam)
                    value += earned[a["q"], min(spell, t)]
                    if spell <= t - 1:                                  # leaves with a day still left
                        quit = rng.random() < rewards["quit"][a["q"], a["r"]] / lam
                        totals["quits" if quit else "fires"][i] += 1
                    t, busy = t - spell, 1
                    break
                if t < 1:
                    break
            if restart:
                left = None
        totals["books"][i] = value + rewards["vacancy"] * vacant
    return {k: {"mean": v.mean(), "se": v.std(ddof=1) / np.sqrt(n_openings)} for k, v in totals.items()}


# --- The books balance: flows forward == solver's evaluation backward ----------------------

@pytest.mark.parametrize("sector", ["Retail trade", "Health care and social assistance"])
@pytest.mark.parametrize("regime", ["R0", "R1", "R2"])
def test_books_balance_matches_solver_evaluation(sector, regime):
    rewards = reward.sector_rewards(reward.load_sector(sector))
    plan, _ = solver.solve_employer(rewards, regime)
    flow = flows.run(rewards, regime, plan["policy"])
    assert flows.books(flow, rewards) == pytest.approx(solver.first_year(rewards, regime, plan["policy"]), rel=1e-9)


@pytest.mark.parametrize("regime", ["R0", "R1", "R2"])
def test_books_balance_when_vacant_days_count(rewards, regime):
    """With coverage (v != 0), vacant days enter the books, so their counting is checked too."""
    covered = dict(rewards, vacancy=0.3)
    plan = solver.solve_long_run(covered, regime, solver.make_view(1.0, True), 0.1)
    assert flows.books(flows.run(covered, regime, plan["policy"]), covered) == pytest.approx(
        solver.first_year(covered, regime, plan["policy"]), rel=1e-9)

@pytest.mark.parametrize("lam", [0.2, 10.0, 40.0])
def test_books_balance_for_any_pile_size(rewards, lam):
    """SPEC.md Change #17: from a pile that is usually empty to one of about 80 applications."""
    rw = dict(rewards, applicants_per_day=lam, vacancy=0.3)
    plan = solver.solve_long_run(rw, "R1", solver.make_view(1.0, True), 0.1, screen_tau=1.0)
    assert flows.books(flows.run(rw, "R1", plan["policy"], 60), rw) == pytest.approx(
        solver.first_year(rw, "R1", plan["policy"], horizon=60), rel=1e-9)


def test_books_balance_for_a_biased_penalized_employer(rewards, monkeypatch):
    monkeypatch.setattr(config, "BIAS_KAPPA", 2.0)
    monkeypatch.setattr(config, "GROUP_B_PENALTY", 5.0)
    for level in ["minor_misd", "serious_misd", "felony"]:
        monkeypatch.setitem(config.RECORD_PENALTY, level, 20.0)
    plan, _ = solver.solve_employer(rewards, "R1")
    flow = flows.run(rewards, "R1", plan["policy"])
    assert flows.books(flow, rewards) == pytest.approx(solver.first_year(rewards, "R1", plan["policy"]), rel=1e-9)


def test_books_balance_for_the_strict_benchmark(rewards):
    bench = solver.solve_benchmark(rewards, "R2")
    flow = flows.run(rewards, "R2", bench["policy"])
    assert flows.books(flow, rewards) == pytest.approx(solver.first_year(rewards, "R2", bench["policy"]), rel=1e-9)


@pytest.mark.parametrize("horizon", [3, 8, 12])
def test_books_balance_in_very_short_windows(rewards, horizon):
    plan = solver.solve(rewards, "R1", solver.make_view(1.0, True), 0.1, horizon=horizon)
    evaluation = solver.solve(rewards, "R1", solver.make_view(1.0, False), None,
                              policy=plan["policy"], horizon=horizon)
    flow = flows.run(rewards, "R1", plan["policy"], horizon)
    assert flows.books(flow, rewards) == pytest.approx(evaluation["J"], rel=1e-9)


# --- Nothing leaks ----------------------------------------------------------------------------

@pytest.mark.parametrize("first_fill", [False, True])
def test_probability_is_conserved(rewards, first_fill):
    """Every path ends by leaving the window, or (first fill) at the first hire."""
    plan, _ = solver.solve_employer(rewards, "R2")
    flow = flows.run(rewards, "R2", plan["policy"], first_fill=first_fill)
    hired = flow["hire_t"].sum() if first_fill else 0.0
    assert flow["left_window"] + hired == pytest.approx(1.0, abs=1e-12)


# --- The simulation agrees (an independent code path) ----------------------------------------

@pytest.mark.parametrize("regime", ["R0", "R2"])
def test_simulation_agrees_with_flows(rewards, monkeypatch, regime):
    """With a record penalty, so rescissions (and ASK) actually happen, and with coverage
    (v = 0.3) so vacant days enter the books. R0 asks on the application, so rejections
    after a "yes" happen; R2 never asks and learns records from the check (Change #29)."""
    for level in ["minor_misd", "serious_misd", "felony"]:
        monkeypatch.setitem(config.RECORD_PENALTY, level, 20.0)
    covered = dict(rewards, vacancy=0.3, applicants_per_day=3.0)
    horizon, n = 120, 20_000
    plan = solver.solve_long_run(covered, regime, solver.make_view(1.0, True), config.LOGIT_SCALE, screen_tau=1.0)
    flow = flows.run(covered, regime, plan["policy"], horizon)
    first = flows.run(covered, regime, plan["policy"], horizon, first_fill=True)
    sim = simulate_openings(covered, plan["policy"], n, horizon, np.random.default_rng(7))
    hires_by_check = flow["hires"].sum(axis=(0, 1))
    exact = {"books": flows.books(flow, covered), "applications": flow["arrivals"].sum(),
             "hires": flow["hires"].sum(),
             "interviews": flow["interviews"].sum(), "rescinds": flow["rescinds"].sum(),
             "wrongful": flow["rescinds"][0, 1:].sum(), "rejects_after_yes": flow["rejects_after_yes"],
             "quits": flow["quits"], "fires": flow["fires"], "first_hire": first["hire_t"].sum(),
             "first_hire_days": first["hire_t"] @ (horizon - np.arange(horizon + 1)),
             **{f"checked_{z}": flow["checked"][z] for z in range(len(flow["checked"]))},
             **{f"hires_by_check_{z}": hires_by_check[z] for z in range(len(hires_by_check))}}
    if regime == "R2":                       # learns from the check, so the penalty shows up as rescissions
        assert exact["rescinds"] > 0.002     # about 90 of the 20,000 simulated openings
    else:                                    # asks on the application (truthful), so as rejections there
        assert exact["rejects_after_yes"] > 0.01
    for key, value in exact.items():
        se = max(sim[key]["se"], np.sqrt(abs(value) / n))               # Poisson floor for rare counts
        assert abs(sim[key]["mean"] - value) <= 4 * se, (key, sim[key], value)



# --- No end-of-window rescissions (SPEC.md, Change #23) ------------------------------------------

def test_no_end_of_window_rescissions_in_health_care():
    """The old 365-day employer in health care stopped hiring in its last weeks, since no hire
    could pay back its ramp-up before the world ended: it rescinded any offer that reached the
    check, and mostly stopped offering. The long-run employer keeps hiring to the end of the
    counted year, and does not rescind clean applicants."""
    health = reward.sector_rewards(reward.load_sector("Health care and social assistance"))
    plan, _ = solver.solve_employer(health, "R2")
    flow = flows.run(health, "R2", plan["policy"])
    none, clean = config.RECORD_LEVELS.index("none"), beliefs.CHECK_RESULTS.index("clean")
    assert flow["rescinds"][none, clean] < 0.01 * flow["hires"].sum()
    reaching_the_check_late = flow["not_asked"]["offered"][1:87].sum()      # the last 86 days
    assert reaching_the_check_late > 0.05



# --- Applications pile up while the employer is busy (SPEC.md, Change #33) ---------------------

def penalties(monkeypatch):
    for level in ["minor_misd", "serious_misd", "felony"]:
        monkeypatch.setitem(config.RECORD_PENALTY, level, 20.0)


@pytest.mark.parametrize("sector", ["Retail trade", "Health care and social assistance"])
@pytest.mark.parametrize("t_int", [3, 9])
def test_books_balance_with_long_busy_stretches(sector, t_int, monkeypatch):
    """Rescissions (R2, with penalties) send the job back to a pile of t_int + t_off + t_chk days."""
    penalties(monkeypatch)
    monkeypatch.setattr(config, "DAYS_TO_INTERVIEW", t_int)
    rewards = reward.sector_rewards(reward.load_sector(sector))
    plan, _ = solver.solve_employer(rewards, "R2")
    flow = flows.run(rewards, "R2", plan["policy"])
    assert flow["rescinds"].sum() > 0
    assert flows.books(flow, rewards) == pytest.approx(solver.first_year(rewards, "R2", plan["policy"]), rel=1e-9)
    assert flow["left_window"] == pytest.approx(1.0, abs=1e-12)


def read_the_whole_pile_then_reject(n_pile):
    """A long-run policy that reads every application in a pile, interviews the last one, and
    rejects it after the interview: so each restart's whole pile is read."""
    n_u, n_g, n_x = len(solver.ANSWER_STATES), len(solver.GROUPS), len(beliefs.RESUME_GROUPS)
    n_y, n_z = len(beliefs.SCORES), len(beliefs.CHECK_RESULTS)
    applied = np.zeros((n_u, n_g, n_x, n_pile, 3))
    applied[..., 0, 0] = 1.0                          # INTERVIEW the last one (none left)
    applied[..., 1:, 1] = 1.0                         # REJECT while others are waiting
    interviewed = np.zeros((n_u, n_g, n_x, n_y, 3))
    interviewed[..., 1] = 1.0                         # REJECT after the interview
    offered = np.zeros((n_u, n_g, n_x, n_y, n_z, 3))
    offered[..., 0] = 1.0
    return {"applied": applied, "interviewed": interviewed, "offered": offered}


@pytest.mark.parametrize("delays", ["busy", "one day"])
def test_after_an_interview_the_pile_holds_t_int_days_of_applications(rewards, monkeypatch, delays):
    """With lambda = 5 and t_int = 3, each restart after an interview finds about 15 applications
    (one day's 5 with one-day delays, the model before Change #33)."""
    if delays == "one day":
        monkeypatch.setattr(reward, "restart_delays",
                            lambda: {"fresh": 1, "reject": 1, "declined": 1, "rescind": 1})
    rw = dict(rewards, applicants_per_day=5.0)
    n_pile = len(reward.restart_piles(5.0)["fresh"]) - 1
    flow = flows.run(rw, "R2", read_the_whole_pile_then_reject(n_pile), 300)
    per_interview = flow["arrivals"].sum() / flow["interviews"].sum()
    expected = 5.0 * (config.DAYS_TO_INTERVIEW if delays == "busy" else 1)
    assert per_interview == pytest.approx(expected, rel=0.03)


def test_simulation_agrees_with_flows_after_rejections_and_rescissions(rewards, monkeypatch):
    """R1 with penalties and noisy later choices: rejections after a "yes" restart from a pile of
    t_int days, declined offers from one of t_int + t_off days."""
    penalties(monkeypatch)
    covered = dict(rewards, vacancy=0.3, applicants_per_day=3.0)
    horizon, n = 120, 20_000
    plan = solver.solve_long_run(covered, "R1", solver.make_view(1.0, True), 1.0, screen_tau=1.0)
    flow = flows.run(covered, "R1", plan["policy"], horizon)
    sim = simulate_openings(covered, plan["policy"], n, horizon, np.random.default_rng(11))
    exact = {"books": flows.books(flow, covered), "applications": flow["arrivals"].sum(),
             "hires": flow["hires"].sum(), "interviews": flow["interviews"].sum(),
             "rescinds": flow["rescinds"].sum(), "rejects_after_yes": flow["rejects_after_yes"]}
    assert exact["rescinds"] > 0.002 and exact["rejects_after_yes"] > 0.01
    for key, value in exact.items():
        se = max(sim[key]["se"], np.sqrt(abs(value) / n))
        assert abs(sim[key]["mean"] - value) <= 4 * se, (key, sim[key], value)
