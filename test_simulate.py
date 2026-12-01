"""Tests for the applicant simulator. Run with: python3 -m pytest"""

import numpy as np

import config
import simulate

N = 200_000
RECORD_LEVELS_ONLY = ["minor_misd", "serious_misd", "felony"]


def run(n=N):
    return simulate.simulate(n, np.random.default_rng(0))


# --- Resume signal x --------------------------------------------------------

def test_resume_signal_splits_applicants_into_equal_groups(monkeypatch):
    # A strong, lopsided signal: cut points that ignored the good/bad mixture
    # (e.g. plain N(0,1) quantiles) would give visibly unequal groups.
    monkeypatch.setattr(config, "RESUME_SEPARATION", 2.0)
    monkeypatch.setattr(config, "SHARE_GOOD_WORKERS", 0.3)
    shares = run()["resume_signal"].value_counts(normalize=True).sort_index()
    assert list(shares.index) == list(range(1, config.RESUME_GROUPS + 1))
    assert np.allclose(shares.to_numpy(), 1 / config.RESUME_GROUPS, atol=0.005)


# --- Record rates by group --------------------------------------------------

def test_group_b_record_ratio_is_six_for_felonies_and_three_for_misdemeanors(monkeypatch):
    """SPEC.md Change #12: felony ratio from Shannon et al. Table S9 (NJ Black
    adults 23-29% vs. 7-8% overall); misdemeanors keep RR_g = 3."""
    monkeypatch.setattr(config, "APPLY_RATE", {r: 1.0 for r in config.RECORD_LEVELS})
    probs = simulate.record_probs_by_group()
    pop = simulate.population_record_shares()
    for level, ratio in [("minor_misd", 3.0), ("serious_misd", 3.0), ("felony", 6.0)]:
        i = config.RECORD_LEVELS.index(level)
        assert abs(probs["B"][i] / probs["A"][i] - ratio) < 1e-9
        # The two groups still average to the NJ population share
        average = (1 - config.SHARE_GROUP_B) * probs["A"][i] + config.SHARE_GROUP_B * probs["B"][i]
        assert abs(average - pop[level]) < 1e-12


def test_resume_signal_is_higher_for_good_workers():
    df = run()
    good = df.loc[df["quality"] == "good", "resume_signal"].mean()
    bad = df.loc[df["quality"] == "bad", "resume_signal"].mean()
    assert good > bad + 0.1


# --- Check result z ---------------------------------------------------------

def test_check_reports_the_true_level_of_a_found_record():
    df = run()
    for level in RECORD_LEVELS_ONLY:
        results = df.loc[df["record"] == level, "check_result"]
        assert set(results.unique()) <= {"clean", level}
        assert abs((results == level).mean() - config.CHECK_HIT_RATE) < 0.02


def test_false_alarms_report_a_level_drawn_from_the_applicant_pool_mix(monkeypatch):
    # Thin felony applicants so the applicant pool's mix differs from the
    # population's. Pool mix among record holders, by hand:
    #   minor 4.65, serious 10.35, felony 7.5 * 0.2 = 1.5  (total 16.5)
    #   -> 0.2818, 0.6273, 0.0909
    monkeypatch.setattr(config, "CHECK_FALSE_ALARM_RATE", 0.5)
    monkeypatch.setitem(config.APPLY_RATE, "felony", 0.2)
    df = run()
    clean_applicants = df.loc[df["record"] == "none", "check_result"]
    flagged = clean_applicants[clean_applicants != "clean"]

    assert abs(len(flagged) / len(clean_applicants) - 0.5) < 0.01
    mix = flagged.value_counts(normalize=True)
    assert abs(mix["minor_misd"] - 0.2818) < 0.01
    assert abs(mix["serious_misd"] - 0.6273) < 0.01
    assert abs(mix["felony"] - 0.0909) < 0.01
