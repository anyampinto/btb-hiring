"""All numbers used to simulate applicants.

Values come from the spec "Ban-the-Box Hiring Model: Question, Parameters,
and POMDP" (Section 3) unless noted. Places where we depart from the spec are
listed in SPEC_CHANGES.md.
"""

# --- Simulation run ---------------------------------------------------------
N_APPLICANTS = 100_000
SEED = 238
OUTPUT_PATH = "data/applicants.csv"

# --- Groups -----------------------------------------------------------------
# Share of applicants in group B (Black). NJ population share, NIH HDPulse
# (Census ACS). The spec uses 0.5; see SPEC_CHANGES.md.
SHARE_GROUP_B = 0.128

# Record rate in group B / group A, applied to every record level.
# Shannon et al. 2017. Range 2.0-4.0.
RECORD_RATE_RATIO_B_TO_A = 3.0

# --- Record levels ----------------------------------------------------------
RECORD_LEVELS = ["none", "minor_misd", "serious_misd", "felony"]

# NJ adult population shares, averaged over both groups.
FELONY_SHARE = 0.075             # Shannon et al. 2017, range 0.06-0.09
MISDEMEANOR_SHARE = 0.15         # NJ municipal courts, 1.94 x 7.5%, range 0.08-0.23 (+/-50%)
MINOR_SHARE_OF_MISDEMEANORS = 0.31    # Weiss et al. Table 1 (1.9% : 4.2%)
SERIOUS_SHARE_OF_MISDEMEANORS = 0.69

# Relative chance a record holder applies, by level (none is always 1).
# Spec: calibrated later. Set to 1 for now, so applicants match the population.
APPLY_RATE = {
    "none": 1.0,
    "minor_misd": 1.0,
    "serious_misd": 1.0,
    "felony": 1.0,
}

# --- Quality, resume, and interview -----------------------------------------
SHARE_GOOD_WORKERS = 0.5         # Assumption, range 0.3-0.7

# Resume signal x ~ N(+/- d_x/2, SD), cut into RESUME_GROUPS equal-sized groups
# of applicants (1 = weakest, 5 = strongest). d_x must be below the interview's
# d (0.63). Spec: calibrated later to the 4.7% of applications that reach an
# interview (Ashby). Placeholder for now: half of d. See SPEC_CHANGES.md.
RESUME_SEPARATION = 0.31         # d_x, range 0 to d
RESUME_SD = 1.0
RESUME_GROUPS = 5

INTERVIEW_VALIDITY = 0.30        # rho, Sackett et al. 2022, range 0.19-0.42
INTERVIEW_SCORE_SD = 1.0         # score ~ N(+/- d/2, SD)
SCORE_CUT_LOW = -0.5             # below this -> "low"
SCORE_CUT_HIGH = 0.5             # above this -> "high", otherwise "medium"

# --- ASK and the background check -------------------------------------------
ADMIT_RATE = 0.8                 # h, chance a record holder says "yes", range 0.5-1.0
CHECK_HIT_RATE = 0.64            # delta, flags a real record, Lageson & Stewart 2024
CHECK_FALSE_ALARM_RATE = 0.03    # phi, flags a clean applicant, range 0.01-0.08

# --- Offer ------------------------------------------------------------------
# a, chance an offer is accepted, range 0.5-0.9. Spec: calibrated later to
# UTMB's 54.2% start-work rate for offer recipients without a record (Weiss et
# al. 2025). Starting work requires accepting, so a is at least 0.542.
# Placeholder for now: 0.56. Ashby's 82% (tech-heavy) is the high end.
OFFER_ACCEPT_RATE = 0.56
