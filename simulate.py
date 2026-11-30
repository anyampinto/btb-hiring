"""Simulate applicants from the Bayes net in the spec.

Each row is one applicant. The net is:

    group ──> record ──> ask_answer
                    └──> check_result
    quality ──> interview_score
    offer_accepted  (independent)

Every value is a *potential* observation: the employer only sees ask_answer,
interview_score, or check_result if its policy (solved later) chooses to ask,
interview, or offer. All numbers live in config.py.
"""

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

    Group B's rate is RECORD_RATE_RATIO_B_TO_A times group A's, and the two
    average (weighted by SHARE_GROUP_B) to the population share:
        pop = (1 - share_B) * rate_A + share_B * ratio * rate_A
    Then each level is weighted by APPLY_RATE and renormalized.
    """
    pop = population_record_shares()
    share_b = config.SHARE_GROUP_B
    ratio = config.RECORD_RATE_RATIO_B_TO_A
    group_a_scale = 1 / ((1 - share_b) + share_b * ratio)

    probs = {}
    for group, group_ratio in [("A", 1.0), ("B", ratio)]:
        rates = {r: pop[r] * group_a_scale * group_ratio for r in config.RECORD_LEVELS if r != "none"}
        rates["none"] = 1 - sum(rates.values())
        weighted = np.array([rates[r] * config.APPLY_RATE[r] for r in config.RECORD_LEVELS])
        probs[group] = weighted / weighted.sum()
    return probs


def score_separation():
    """d, the gap in mean interview score between good and bad workers."""
    rho = config.INTERVIEW_VALIDITY
    return 2 * rho / np.sqrt(1 - rho**2)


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

    # Check result | record
    flag_chance = np.where(has_record, config.CHECK_HIT_RATE, config.CHECK_FALSE_ALARM_RATE)
    check_result = np.where(rng.random(n) < flag_chance, "flagged", "clean")

    # Would accept an offer
    offer_accepted = rng.random(n) < config.OFFER_ACCEPT_RATE

    return pd.DataFrame({
        "group": group,
        "record": record,
        "quality": quality,
        "interview_score": interview_score,
        "ask_answer": ask_answer,
        "check_result": check_result,
        "offer_accepted": offer_accepted,
    })


def print_summary(df):
    print(f"{len(df):,} applicants\n")
    print("Record level by group (row shares):")
    print(pd.crosstab(df["group"], df["record"], normalize="index").round(4)[config.RECORD_LEVELS], "\n")
    print("Interview score by quality (row shares):")
    print(pd.crosstab(df["quality"], df["interview_score"], normalize="index").round(3), "\n")
    print("Check result by any record (row shares):")
    print(pd.crosstab(df["record"] != "none", df["check_result"], normalize="index").round(3))


def main():
    rng = np.random.default_rng(config.SEED)
    df = simulate(config.N_APPLICANTS, rng)
    os.makedirs(os.path.dirname(config.OUTPUT_PATH), exist_ok=True)
    df.to_csv(config.OUTPUT_PATH, index=False)
    print_summary(df)
    print(f"\nWrote {config.OUTPUT_PATH}")


if __name__ == "__main__":
    main()
