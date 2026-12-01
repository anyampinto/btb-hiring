"""Tests for flows.py: the exact forward pass through the employer's policy
(SPEC.md, "Outcomes and value of asking")."""

import numpy as np
import pytest

import config
import flows
import reward
import solver

SECTOR = "Retail trade"


@pytest.fixture(scope="module")
def rewards():
    return reward.sector_rewards(reward.load_sector(SECTOR))


# --- The books balance: flows forward == solver's evaluation backward ----------------------

@pytest.mark.parametrize("sector", ["Retail trade", "Health care and social assistance"])
@pytest.mark.parametrize("regime", ["R0", "R1", "R2"])
def test_books_balance_matches_solver_evaluation(sector, regime):
    rewards = reward.sector_rewards(reward.load_sector(sector))
    plan, evaluation = solver.solve_employer(rewards, regime)
    flow = flows.run(rewards, regime, plan["policy"])
    assert flows.books(flow, rewards) == pytest.approx(evaluation["J"], rel=1e-9)


def test_books_balance_for_a_biased_penalized_employer(rewards, monkeypatch):
    monkeypatch.setattr(config, "BIAS_KAPPA", 2.0)
    monkeypatch.setattr(config, "GROUP_B_PENALTY", 5.0)
    for level in ["minor_misd", "serious_misd", "felony"]:
        monkeypatch.setitem(config.RECORD_PENALTY, level, 20.0)
    plan, evaluation = solver.solve_employer(rewards, "R1")
    flow = flows.run(rewards, "R1", plan["policy"])
    assert flows.books(flow, rewards) == pytest.approx(evaluation["J"], rel=1e-9)


def test_books_balance_for_the_strict_benchmark(rewards):
    bench = solver.solve_benchmark(rewards, "R2")
    flow = flows.run(rewards, "R2", bench["policy"])
    assert flows.books(flow, rewards) == pytest.approx(bench["J"], rel=1e-9)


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
