"""Tests for beliefs.py.

At kappa = 1 the employer's beliefs are the true posteriors, so they must match
how often records and good workers show up in simulated data. At kappa != 1
the record belief is biased on purpose, so it is checked against a direct
calculation instead.
"""

import numpy as np
import pytest

import beliefs
import config
import simulate

N = 400_000
MIN_CELL = 2_000      # only compare cells with enough applicants
TOLERANCE_SE = 4      # allowed gap, in standard errors

NONE = config.RECORD_LEVELS.index("none")


@pytest.fixture(scope="module")
def data():
    return simulate.simulate(N, np.random.default_rng(1))


def assert_matches(belief, observed, n):
    se = np.sqrt(np.maximum(belief * (1 - belief), 1e-4) / n)
    assert np.all(np.abs(belief - observed) < TOLERANCE_SE * se), (belief, observed, n)


# --- Record prior and kappa -----------------------------------------------------------

def test_prior_is_true_rate_at_kappa_one():
    for g in ["A", "B"]:
        np.testing.assert_allclose(beliefs.record_prior(g, 1.0), simulate.record_probs_by_group()[g])


@pytest.mark.parametrize("kappa", [0.5, 1.5, 2.0, 5.0])
def test_kappa_multiplies_group_b_odds(kappa):
    true = beliefs.record_prior("B", 1.0)
    biased = beliefs.record_prior("B", kappa)
    true_odds = (1 - true[NONE]) / true[NONE]
    biased_odds = (1 - biased[NONE]) / biased[NONE]
    assert biased_odds == pytest.approx(kappa * true_odds)
    assert biased.sum() == pytest.approx(1)
    # the mix of record levels among record holders is unchanged
    records = beliefs.HAS_RECORD
    np.testing.assert_allclose(biased[records] / biased[records].sum(), true[records] / true[records].sum())


def test_kappa_leaves_group_a_alone():
    np.testing.assert_allclose(beliefs.record_prior("A", 3.0), beliefs.record_prior("A", 1.0))


def test_spec_examples_of_odds_scaling():
    """SPEC.md, Change #7 (with Change #12's ratios): group B's 63% any-record
    rate becomes 72% at kappa = 1.5, 77.5% at 2."""
    assert 1 - beliefs.record_prior("B", 1.0)[NONE] == pytest.approx(0.633, abs=0.0005)
    assert 1 - beliefs.record_prior("B", 1.5)[NONE] == pytest.approx(0.721, abs=0.0005)
    assert 1 - beliefs.record_prior("B", 2.0)[NONE] == pytest.approx(0.775, abs=0.0005)


# --- Record belief against the data (kappa = 1) -------------------------------------------

@pytest.mark.parametrize("group", ["A", "B"])
@pytest.mark.parametrize("answer", [None, "yes", "no"])
@pytest.mark.parametrize("check", [None] + beliefs.CHECK_RESULTS)
def test_record_belief_matches_data(data, group, answer, check):
    rows = data[data["group"] == group]
    if answer is not None:
        rows = rows[rows["ask_answer"] == answer]
    if check is not None:
        rows = rows[rows["check_result"] == check]
    if len(rows) < MIN_CELL:
        pytest.skip(f"only {len(rows)} applicants")
    observed = rows["record"].value_counts(normalize=True).reindex(config.RECORD_LEVELS, fill_value=0)
    assert_matches(beliefs.record_belief(group, 1.0, answer, check), observed.to_numpy(), len(rows))


def test_biased_record_belief_matches_direct_calculation():
    """Group B, kappa = 1.5, answered no, check clean: Bayes' rule by hand."""
    kappa, h, delta, phi = 1.5, config.ADMIT_RATE, config.CHECK_HIT_RATE, config.CHECK_FALSE_ALARM_RATE
    true = simulate.record_probs_by_group()["B"]
    weights = np.array([true[i] * (1 if r == "none" else kappa * (1 - h) * (1 - delta))
                        for i, r in enumerate(config.RECORD_LEVELS)])
    weights[NONE] *= 1 - phi
    np.testing.assert_allclose(beliefs.record_belief("B", kappa, "no", "clean"), weights / weights.sum())


def test_spec_worked_example_record_beliefs():
    """SPEC.md Section 5: true 15%, kappa 1.5 -> 21%; no -> 0 (h = 1, Change #20); clean -> 0."""
    true_odds = 0.15 / 0.85
    prior = odds_to_prob(1.5 * true_odds)
    after_no = prior * (1 - config.ADMIT_RATE)
    after_no = after_no / (after_no + (1 - prior))
    after_clean = after_no * (1 - config.CHECK_HIT_RATE)
    after_clean = after_clean / (after_clean + (1 - after_no) * (1 - config.CHECK_FALSE_ALARM_RATE))
    assert prior == pytest.approx(0.209, abs=0.001)
    assert after_no == pytest.approx(0.0, abs=1e-12)
    assert after_clean == pytest.approx(0.0, abs=1e-12)


def odds_to_prob(odds):
    return odds / (1 + odds)


# --- Quality belief against the data ------------------------------------------------------

@pytest.mark.parametrize("x", beliefs.RESUME_GROUPS)
@pytest.mark.parametrize("y", [None] + beliefs.SCORES)
def test_quality_belief_matches_data(data, x, y):
    rows = data[data["resume_signal"] == x]
    if y is not None:
        rows = rows[rows["interview_score"] == y]
    observed = np.array([(rows["quality"] == q).mean() for q in beliefs.QUALITIES])
    assert_matches(beliefs.quality_belief(x, y), observed, len(rows))


def test_resume_groups_are_equal_sized():
    prior = np.array([config.SHARE_GOOD_WORKERS, 1 - config.SHARE_GOOD_WORKERS])
    for x in beliefs.RESUME_GROUPS:
        assert prior @ beliefs.resume_likelihood(x) == pytest.approx(1 / config.RESUME_GROUPS)


# --- Forecasts ----------------------------------------------------------------------------

def test_answer_forecast_matches_spec_formula():
    b = beliefs.record_belief("B", 1.5)
    assert beliefs.answer_probs(b)[0] == pytest.approx(config.ADMIT_RATE * (1 - b[NONE]))
    assert beliefs.answer_probs(b).sum() == pytest.approx(1)


def test_check_forecast_sums_to_one():
    for answer in [None, "yes", "no"]:
        assert beliefs.check_probs(beliefs.record_belief("B", 1.5, answer)).sum() == pytest.approx(1)


@pytest.mark.parametrize("x", beliefs.RESUME_GROUPS)
def test_score_forecast_matches_data(data, x):
    rows = data[data["resume_signal"] == x]
    observed = rows["interview_score"].value_counts(normalize=True).reindex(beliefs.SCORES).to_numpy()
    assert_matches(beliefs.score_probs(beliefs.quality_belief(x)), observed, len(rows))


@pytest.mark.parametrize("group", ["A", "B"])
def test_check_forecast_matches_data_at_kappa_one(data, group):
    rows = data[data["group"] == group]
    observed = rows["check_result"].value_counts(normalize=True).reindex(beliefs.CHECK_RESULTS, fill_value=0)
    assert_matches(beliefs.check_probs(beliefs.record_belief(group, 1.0)), observed.to_numpy(), len(rows))


def test_a_no_means_no_record():
    """SPEC.md Change #20: everyone answers truthfully (h = 1)."""
    assert beliefs.record_belief("B", 2.0, "no")[NONE] == pytest.approx(1.0)
