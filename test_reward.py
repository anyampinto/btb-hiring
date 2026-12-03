"""Tests for reward.py against the numbers in SPEC.md (v4)."""

import numpy as np
import pytest

import config
import reward

# Spec Section 5, worked example: omega = 0.6, w = $120, so s = $80.
EXAMPLE_OMEGA = 0.6
EXAMPLE_W = 120
PERF_BAD = 0.74
EXAMPLE_QUIT = 0.020
EXAMPLE_FIRE = 0.005


def test_surplus_unit_matches_worked_example():
    assert reward.surplus_per_day(EXAMPLE_W, EXAMPLE_OMEGA) == pytest.approx(80)


@pytest.mark.parametrize("omega, good, bad", [
    # Spec Section 3, "Daily surplus by days on the job": days 1-14 / 15-84 / after
    (0.50, [0.30, 0.58, 1.00], [-0.04, 0.17, 0.48]),
    (0.62, [0.08, 0.45, 1.00], [-0.37, -0.09, 0.32]),
    (0.78, [-0.59, 0.05, 1.00], [-1.36, -0.89, -0.18]),
])
def test_daily_surplus_matches_spec_ramp_table(omega, good, bad):
    table = reward.daily_surplus_table(omega, PERF_BAD)
    days = [0, config.RAMP_1_LAST_DAY, config.RAMP_LAST_DAY]   # k = 1, 15, K + 1
    np.testing.assert_allclose(table[0, days], good, atol=0.005)
    np.testing.assert_allclose(table[1, days], bad, atol=0.005)


@pytest.mark.parametrize("omega, days", [(0.50, 39), (0.62, 52), (0.78, 89)])
def test_ramp_loss_matches_spec(omega, days):
    assert reward.ramp_loss_per_hire(omega) == pytest.approx(19.6 / (1 - omega))
    assert round(reward.ramp_loss_per_hire(omega)) == days


def test_vacancy_value():
    assert reward.vacancy_value(0.5, coverage=0.0) == 0.0
    assert reward.vacancy_value(0.5, coverage=1.0) == pytest.approx(0.5)
    assert reward.vacancy_value(0.7, coverage=1.0) < 0     # covering loses money when omega > 2/3


def test_vacancy_value_reads_coverage_and_overtime_when_called(monkeypatch):
    """The coverage default used to be read once, when the module loaded, so a later change did nothing."""
    monkeypatch.setattr(config, "COVERAGE_SHARE", 0.5)
    assert reward.vacancy_value(0.5) == pytest.approx(0.5 * (1 - 0.5 * 0.5 / 0.5))
    monkeypatch.setattr(config, "OVERTIME_PREMIUM", 2.0)
    assert reward.vacancy_value(0.5) == pytest.approx(0.5 * (1 - 1.0 * 0.5 / 0.5))
    sector = reward.load_sector("Retail trade")
    assert reward.sector_rewards(sector)["vacancy"] == pytest.approx(reward.vacancy_value(sector["omega"])) != 0


def test_daily_separation_uses_multipliers():
    assert reward.daily_separation("none", "good", 0.03, 0.01) == pytest.approx(0.04 / 30)
    expected = (0.03 * config.QUIT_MULTIPLIER_RECORD
                + 0.01 * config.FIRE_MULTIPLIER["felony"] * config.FIRE_MULTIPLIER_BAD) / 30
    assert reward.daily_separation("felony", "bad", 0.03, 0.01) == pytest.approx(expected)


def test_bad_fire_multiplier_raised_only_in_health_care():
    # SPEC.md Change #9: m_bad = 1.5 in health care (omega > perf_bad), 1.0 elsewhere.
    assert reward.bad_fire_multiplier("Health care and social assistance") == 1.5
    assert reward.bad_fire_multiplier("Retail trade") == config.FIRE_MULTIPLIER_BAD == 1.0
    sector = reward.load_sector("Health care and social assistance")
    table = reward.sector_rewards(sector)["separation"]          # [quality, record]
    quit, fire = sector["quit_rate_monthly"], sector["fire_rate_monthly"]
    assert table[0, 0] == pytest.approx((quit + fire) / 30)          # good, no record
    assert table[1, 0] == pytest.approx((quit + 1.5 * fire) / 30)    # bad, no record


def test_hire_penalty_only_in_planning(monkeypatch):
    monkeypatch.setitem(config.RECORD_PENALTY, "felony", 5.0)
    monkeypatch.setattr(config, "GROUP_B_PENALTY", 2.0)
    assert reward.hire_penalty("felony", "B", planning=True) == 7.0
    assert reward.hire_penalty("felony", "A", planning=True) == 5.0
    assert reward.hire_penalty("felony", "B", planning=False) == 0.0


def test_employed_value_matches_worked_example():
    """With no refill (V_new = 0), a hire with 351 days left earns about 257
    days of surplus if good and about 71 if bad (spec Section 5, step 5)."""
    surplus = reward.daily_surplus_table(EXAMPLE_OMEGA, PERF_BAD)
    separation = reward.daily_separation_table(EXAMPLE_QUIT, EXAMPLE_FIRE)
    values = reward.employed_values(np.zeros(352), surplus, separation)
    none = config.RECORD_LEVELS.index("none")
    assert values[351, 0, none, 0] == pytest.approx(257, abs=2)
    assert values[351, 1, none, 0] == pytest.approx(71, abs=2)


def test_employed_value_adds_refill_value():
    """A constant V_new is worth its value times the chance of leaving."""
    surplus = np.zeros((2, reward.tenure_states()))
    separation = np.full((2, len(config.RECORD_LEVELS)), 0.01)
    values = reward.employed_values(np.full(101, 10.0), surplus, separation)
    assert values[100, 0, 0, 0] == pytest.approx(10 * (1 - 0.99**100))


@pytest.mark.parametrize("lam", [0.2, 3.0, 40.0])
def test_pile_probs_are_poisson_with_the_tail_folded_in(lam):
    """SPEC.md Change #17: N ~ Poisson(lambda), the tail beyond N_max added to N_max."""
    p = reward.pile_probs(lam)
    assert p.sum() == pytest.approx(1.0)
    assert p @ np.arange(len(p)) == pytest.approx(lam, rel=1e-6)
    assert p[0] == pytest.approx(np.exp(-lam))


def test_sector_rewards_carry_applications_per_day():
    sector = reward.load_sector("Retail trade")
    assert reward.sector_rewards(sector)["applicants_per_day"] == config.APPLICANTS_PER_DAY["Retail trade"]


def test_sector_rewards_include_daily_quit_chance():
    """flows.py splits separations into quits and firings."""
    sector = reward.load_sector("Retail trade")
    r = reward.sector_rewards(sector)
    q = sector["quit_rate_monthly"] / 30
    np.testing.assert_allclose(r["quit"][:, 0], q)
    np.testing.assert_allclose(r["quit"][:, 3], q * config.QUIT_MULTIPLIER_RECORD)
    assert np.all(r["quit"] <= r["separation"])


# --- Sensitivity settings (SPEC.md, "Sensitivity tests", Change #24) ---------------------------

def test_linear_ramp_rises_from_rho_2_to_one(monkeypatch):
    """K = 340 with a straight line from rho_2 (day 15) to 1 (day K + 1)."""
    monkeypatch.setattr(config, "RAMP_LAST_DAY", 340)
    monkeypatch.setattr(config, "RAMP_SHAPE", "linear")
    k1 = config.RAMP_1_LAST_DAY
    assert reward.ramp(k1) == config.RAMP_1
    assert reward.ramp(k1 + 1) == pytest.approx(config.RAMP_2)
    assert reward.ramp(341) == 1.0
    rises = np.diff([reward.ramp(k) for k in range(k1 + 1, 342)])
    assert np.all(rises > 0)


def test_tenure_states_follow_the_last_ramp_day(monkeypatch):
    monkeypatch.setattr(config, "RAMP_LAST_DAY", 42)
    assert reward.tenure_states() == 43
    assert reward.daily_surplus_table(0.6, PERF_BAD).shape == (2, 43)


def test_quit_override_sets_every_sector(monkeypatch):
    monkeypatch.setattr(config, "QUIT_RATE_MONTHLY", 0.02)
    for name in ["Retail trade", "Accommodation and food services"]:
        r = reward.sector_rewards(reward.load_sector(name))
        assert r["quit"][0, 0] == pytest.approx(0.02 / config.DAYS_PER_SEPARATION_MONTH)
