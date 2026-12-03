"""Simulate applicants from the Bayes net in the spec.

Each row is one applicant. The net is:

    group ──> record ──> ask_answer
                    └──> check_result
    quality ──> resume_signal
           └──> interview_score
    offer_accepted  (independent)

The resume signal is seen at application. Every other value is a *potential*
observation: the employer only sees ask_answer, interview_score, or
check_result if its policy (solved later) chooses to ask, interview, or offer.
All numbers live in config.py.
"""

import math
import os

import numpy as np
import pandas as pd

import config


def population_record_shares():
    """NJ population share at each record level, averaged over groups."""
    minor = config.MISDEMEANOR_SHARE * config.MINOR_SHARE_OF_MISDEMEANORS
    serious = config.MISDEMEANOR_SHARE * config.SERIOUS_SHARE_OF_MISDEMEANORS
    felony = config.FELONY_SHARE
    return {
        "none": 1 - minor - serious - felony,
        "minor_misd": minor,
        "serious_misd": serious,
        "felony": felony,
    }


def record_probs_by_group():
    """P(record level | group) among applicants.

    At each level r, group B's rate is RECORD_RATE_RATIO_B_TO_A[r] times group
    A's, and the two average (weighted by SHARE_GROUP_B) to the population share:
        pop(r) = (1 - share_B) * rate_A(r) + share_B * ratio(r) * rate_A(r)
    Then each level is weighted by APPLY_RATE and renormalized.
    """
    pop = population_record_shares()
    share_b = config.SHARE_GROUP_B
    ratio = config.RECORD_RATE_RATIO_B_TO_A
    levels = [r for r in config.RECORD_LEVELS if r != "none"]
    rate_a = {r: pop[r] / ((1 - share_b) + share_b * ratio[r]) for r in levels}

    probs = {}
    for group in ["A", "B"]:
        rates = {r: rate_a[r] * (ratio[r] if group == "B" else 1.0) for r in levels}
        rates["none"] = 1 - sum(rates.values())
        weighted = np.array([rates[r] * config.APPLY_RATE[r] for r in config.RECORD_LEVELS])
        probs[group] = weighted / weighted.sum()
    return probs


def false_alarm_level_probs():
    """Record levels a false alarm reports, and the chance of each.

    The spec draws the level from the applicant pool's mix: the share of each
    record level among record holders in the pool, with both groups combined.
    """
    by_group = record_probs_by_group()
    share_b = config.SHARE_GROUP_B
    pool = (1 - share_b) * by_group["A"] + share_b * by_group["B"]
    levels = [r for r in config.RECORD_LEVELS if r != "none"]
    weights = np.array([pool[config.RECORD_LEVELS.index(r)] for r in levels])
    return levels, weights / weights.sum()


def score_separation():
    """d, the gap in mean interview score between good and bad workers."""
    rho = config.INTERVIEW_VALIDITY
    return 2 * rho / np.sqrt(1 - rho**2)


def normal_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def resume_cut_points():
    """Cut points that split applicants into RESUME_GROUPS equal-sized groups.

    Applicants' raw resume signals are a mix of N(+d_x/2, SD) for good workers
    and N(-d_x/2, SD) for bad ones, so the cuts are quantiles of that mixture.
    They are fixed numbers, not sample quantiles, so P(x | quality) is known
    exactly when the POMDP is solved.
    """
    half = config.RESUME_SEPARATION / 2
    sd = config.RESUME_SD
    p_good = config.SHARE_GOOD_WORKERS

    def mixture_cdf(x):
        return p_good * normal_cdf((x - half) / sd) + (1 - p_good) * normal_cdf((x + half) / sd)

    cuts = []
    for k in range(1, config.RESUME_GROUPS):
        target = k / config.RESUME_GROUPS
        lo, hi = -half - 10 * sd, half + 10 * sd
        for _ in range(100):  # bisection
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if mixture_cdf(mid) < target else (lo, mid)
        cuts.append((lo + hi) / 2)
    return np.array(cuts)


def simulate(n, rng):
    # Group
    is_b = rng.random(n) < config.SHARE_GROUP_B
    group = np.where(is_b, "B", "A")

    # Record | group
    record = np.empty(n, dtype=object)
    for g, probs in record_probs_by_group().items():
        in_group = group == g
        record[in_group] = rng.choice(config.RECORD_LEVELS, size=in_group.sum(), p=probs)
    has_record = record != "none"

    # Quality
    is_good = rng.random(n) < config.SHARE_GOOD_WORKERS
    quality = np.where(is_good, "good", "bad")

    # Resume signal | quality: 1 (weakest) to RESUME_GROUPS (strongest)
    half_dx = config.RESUME_SEPARATION / 2
    raw_resume = rng.normal(np.where(is_good, half_dx, -half_dx), config.RESUME_SD)
    resume_signal = np.digitize(raw_resume, resume_cut_points()) + 1

    # Interview score | quality
    d = score_separation()
    mean = np.where(is_good, d / 2, -d / 2)
    raw_score = rng.normal(mean, config.INTERVIEW_SCORE_SD)
    interview_score = np.select(
        [raw_score < config.SCORE_CUT_LOW, raw_score > config.SCORE_CUT_HIGH],
        ["low", "high"],
        default="medium",
    )

    # ASK answer | record: record holders admit with chance h; others say no
    admits = rng.random(n) < config.ADMIT_RATE
    ask_answer = np.where(has_record & admits, "yes", "no")

    # Check result | record. A real record is found with chance delta and
    # reported at its true level. A clean applicant is flagged with chance phi,
    # at a level drawn from the applicant pool's mix of records.
    u = rng.random(n)
    found = has_record & (u < config.CHECK_HIT_RATE)
    false_alarm = ~has_record & (u < config.CHECK_FALSE_ALARM_RATE)
    check_result = np.full(n, "clean", dtype=object)
    check_result[found] = record[found]
    levels, level_probs = false_alarm_level_probs()
    check_result[false_alarm] = rng.choice(levels, size=false_alarm.sum(), p=level_probs)

    # Would accept an offer
    offer_accepted = rng.random(n) < config.OFFER_ACCEPT_RATE

    return pd.DataFrame({
        "group": group,
        "record": record,
        "quality": quality,
        "resume_signal": resume_signal,
        "interview_score": interview_score,
        "ask_answer": ask_answer,
        "check_result": check_result,
        "offer_accepted": offer_accepted,
    })


def print_summary(df):
    print(f"{len(df):,} applicants\n")
    print("Record level by group (row shares):")
    print(pd.crosstab(df["group"], df["record"], normalize="index").round(4)[config.RECORD_LEVELS], "\n")
    print("Resume signal by quality (row shares):")
    print(pd.crosstab(df["quality"], df["resume_signal"], normalize="index").round(3), "\n")
    print("Interview score by quality (row shares):")
    print(pd.crosstab(df["quality"], df["interview_score"], normalize="index").round(3), "\n")
    print("Check result by record level (row shares):")
    check_levels = ["clean"] + [r for r in config.RECORD_LEVELS if r != "none"]
    print(pd.crosstab(df["record"], df["check_result"], normalize="index")
          .reindex(index=config.RECORD_LEVELS, columns=check_levels).round(3))


def main():
    rng = np.random.default_rng(config.SEED)
    df = simulate(config.N_APPLICANTS, rng)
    os.makedirs(os.path.dirname(config.OUTPUT_PATH), exist_ok=True)
    df.to_csv(config.OUTPUT_PATH, index=False)
    print_summary(df)
    print(f"\nWrote {config.OUTPUT_PATH}")


if __name__ == "__main__":
    main()
