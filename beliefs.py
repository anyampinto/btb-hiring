"""The employer's beliefs about an applicant (spec Section 2, "What the
employer believes vs. what is true").

Record and quality are independent, so the belief splits in two:

    b_r(r) ∝ P_emp(r | group) P(u | r) P(z | r)     record: prior, ASK answer u, check result z
    b_q(q) ∝ P(q) P(x | q) P(y | q)                 quality: resume group x, interview score y

The only bias is in the record prior: the employer multiplies group B's odds
of a record by kappa (SPEC.md, Change #7). kappa = 1 gives the true belief,
which the evaluation run uses. The employer knows every other probability.

Beliefs are numpy arrays ordered like config.RECORD_LEVELS and QUALITIES.
An observation not yet seen is None.
"""

import numpy as np

import config
import simulate

QUALITIES = ["good", "bad"]
SCORES = ["low", "medium", "high"]
ANSWERS = ["yes", "no"]
CHECK_RESULTS = ["clean"] + [r for r in config.RECORD_LEVELS if r != "none"]
RESUME_GROUPS = list(range(1, config.RESUME_GROUPS + 1))

HAS_RECORD = np.array([r != "none" for r in config.RECORD_LEVELS])


# --- Record ---------------------------------------------------------------------

def record_prior(group, kappa):
    """P_emp(r | group, applied): group B's record weights times kappa, rescaled."""
    probs = simulate.record_probs_by_group()[group]
    if group == "B":
        probs = probs * np.where(HAS_RECORD, kappa, 1.0)
    return probs / probs.sum()


def answer_likelihood(answer):
    """P(u | r) for each record level. Record holders say yes with chance h; others never."""
    if answer is None:
        return np.ones(len(config.RECORD_LEVELS))
    p_yes = np.where(HAS_RECORD, config.ADMIT_RATE, 0.0)
    return p_yes if answer == "yes" else 1 - p_yes


def check_likelihood(result):
    """P(z | r) for each record level.

    A real record is found with chance delta and reported at its true level.
    A clean applicant is flagged with chance phi, at a level drawn from the
    pool's mix of records.
    """
    if result is None:
        return np.ones(len(config.RECORD_LEVELS))
    if result == "clean":
        return np.where(HAS_RECORD, 1 - config.CHECK_HIT_RATE, 1 - config.CHECK_FALSE_ALARM_RATE)
    levels, level_probs = simulate.false_alarm_level_probs()
    false_alarm = config.CHECK_FALSE_ALARM_RATE * level_probs[levels.index(result)]
    return np.array([false_alarm if r == "none" else config.CHECK_HIT_RATE * (r == result)
                     for r in config.RECORD_LEVELS])


def record_belief(group, kappa, answer=None, check=None):
    """b_r: the employer's belief over record levels."""
    weights = record_prior(group, kappa) * answer_likelihood(answer) * check_likelihood(check)
    return weights / weights.sum()


# --- Quality --------------------------------------------------------------------

def resume_likelihood(x):
    """P(x | q) for q = good, bad: the chance the resume lands in group x."""
    edges = np.concatenate([[-np.inf], simulate.resume_cut_points(), [np.inf]])
    lo, hi = edges[x - 1], edges[x]
    half = config.RESUME_SEPARATION / 2
    return np.array([simulate.normal_cdf((hi - mean) / config.RESUME_SD)
                     - simulate.normal_cdf((lo - mean) / config.RESUME_SD)
                     for mean in (half, -half)])


def score_likelihood(y):
    """P(y | q) for q = good, bad: the chance of interview score y."""
    if y is None:
        return np.ones(len(QUALITIES))
    lo, hi = {"low": (-np.inf, config.SCORE_CUT_LOW),
              "medium": (config.SCORE_CUT_LOW, config.SCORE_CUT_HIGH),
              "high": (config.SCORE_CUT_HIGH, np.inf)}[y]
    half = simulate.score_separation() / 2
    return np.array([simulate.normal_cdf((hi - mean) / config.INTERVIEW_SCORE_SD)
                     - simulate.normal_cdf((lo - mean) / config.INTERVIEW_SCORE_SD)
                     for mean in (half, -half)])


def quality_belief(x, y=None):
    """b_q: the employer's belief over quality (good, bad)."""
    prior = np.array([config.SHARE_GOOD_WORKERS, 1 - config.SHARE_GOOD_WORKERS])
    weights = prior * resume_likelihood(x) * score_likelihood(y)
    return weights / weights.sum()


# --- Forecasts of the next observation ----------------------------------------------
# What the employer expects to see if it acts now, given its current belief.
# The solver uses these for the sums over u, z, and y in the action values.

def answer_probs(record_b):
    """P(u | belief) for u in ANSWERS. P(yes) = h (1 - b_r(none))."""
    return np.array([record_b @ answer_likelihood(u) for u in ANSWERS])


def check_probs(record_b):
    """P(z | belief) for z in CHECK_RESULTS."""
    return np.array([record_b @ check_likelihood(z) for z in CHECK_RESULTS])


def score_probs(quality_b):
    """P(y | belief) for y in SCORES."""
    return np.array([quality_b @ score_likelihood(y) for y in SCORES])
