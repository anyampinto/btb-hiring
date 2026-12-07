"""All numbers used to simulate applicants.

Values come from the spec "Ban-the-Box Hiring Model: Question, Parameters,
and POMDP" (Section 3) unless noted. Places where we depart from the spec are
listed in SPEC.md, "Changes from the PDF".
"""

# --- Simulation run ---------------------------------------------------------
N_APPLICANTS = 100_000
SEED = 238
OUTPUT_PATH = "data/applicants.csv"

# --- Groups -----------------------------------------------------------------
# Share of applicants in group B (Black). NJ population share, NIH HDPulse
# (Census ACS). The PDF uses 0.5; see SPEC.md, Change #1.
SHARE_GROUP_B = 0.128

# Record rate in group B / group A, by record level (SPEC.md, Change #12).
# Felony: Shannon et al. 2017 Table S9, NJ Black adults 23-29% vs. 7-8% overall,
# a Black : non-Black ratio of about 6. Test 1.2 (NLSY97 young men by age 22,
# cited by Agan & Starr 2018) up to 6.
# Misdemeanors: no source measures the ratio as a share of people; 3.0 kept
# (Shannon et al.'s felony ratio for men), range 2.0-4.0.
RECORD_RATE_RATIO_B_TO_A = {
    "minor_misd": 3.0,
    "serious_misd": 3.0,
    "felony": 6.0,
}

# --- Record levels ----------------------------------------------------------
RECORD_LEVELS = ["none", "minor_misd", "serious_misd", "felony"]

# NJ adult population shares, averaged over both groups.
FELONY_SHARE = 0.075             # Shannon et al. 2017, range 0.06-0.09
MISDEMEANOR_SHARE = 0.15         # NJ municipal courts, 1.94 x 7.5%, range 0.08-0.23 (+/-50%)
MINOR_SHARE_OF_MISDEMEANORS = 0.31    # Weiss et al. Table 1 (1.9% : 4.2%)
SERIOUS_SHARE_OF_MISDEMEANORS = 0.69

# Relative chance a record holder applies, by level (none is always 1). Fixed at 1, not fitted:
# applicants match NJ's population (SPEC.md, Change #30). Weiss's offer-stage shares are checks,
# since his health-system workforce is far less likely to have records than entry-level applicants.
APPLY_RATE = {
    "none": 1.0,
    "minor_misd": 1.0,
    "serious_misd": 1.0,
    "felony": 1.0,
}

# --- Quality, resume, and interview -----------------------------------------
SHARE_GOOD_WORKERS = 0.5         # Assumption, range 0.3-0.7

# Resume signal x ~ N(+/- d_x/2, SD), cut into RESUME_GROUPS equal-sized groups
# of applicants (1 = weakest, RESUME_GROUPS = strongest). d_x must be below the
# interview's d (0.63). Spec: calibrated later to Agan & Starr's 14.7% NJ
# callback rate (SPEC.md, Change #13). Placeholder for now: half of d. See
# SPEC.md, Change #4.
RESUME_SEPARATION = 0.31         # d_x, range 0 to d
RESUME_SD = 1.0
RESUME_GROUPS = 20               # 5% of applicants each, so rates move smoothly
                                 # instead of in 20-point jumps (SPEC.md, Change #11)

INTERVIEW_VALIDITY = 0.30        # rho, Sackett et al. 2022, range 0.19-0.42
INTERVIEW_SCORE_SD = 1.0         # score ~ N(+/- d/2, SD)
SCORE_CUT_LOW = -0.5             # below this -> "low"
SCORE_CUT_HIGH = 0.5             # above this -> "high", otherwise "medium"

# --- ASK and the background check -------------------------------------------
ADMIT_RATE = 1.0                 # h, chance a record holder says "yes". 1.0: everyone answers
                                 # truthfully (SPEC.md, Change #20); 0.8 and 0.5 are sensitivity tests
                                 # (no data anchors it; Change #31)
CHECK_HIT_RATE = 0.64            # delta, flags a real record, Lageson & Stewart 2024
CHECK_FALSE_ALARM_RATE = 0.03    # phi, flags a clean applicant, range 0.01-0.05. Above
                                 # about 0.067, false alarms alone would exceed Weiss's
                                 # 6.7% flagged offer recipients (SPEC.md, Change #14)

# --- Offer ------------------------------------------------------------------
# a, chance an offer is accepted, range 0.5-0.9. Spec: calibrated later to
# UTMB's 54.2% start-work rate for offer recipients without a record (Weiss et
# al. 2025). Starting work requires accepting, so a is at least 0.542.
# Placeholder for now: 0.56. Ashby's 82% (tech-heavy) is the high end.
OFFER_ACCEPT_RATE = 0.56

# --- Sector inputs (pull_sector_inputs.py) ------------------------------------
# Spec Section 3, "Sectors simulated". BLS series are built from the codes
# below; BEA values come from the Regional dataset. BEA needs a free API key
# (https://apps.bea.gov/API/signup/), pasted into BEA_KEY_FILE.
SECTOR_OUTPUT_PATH = "data/sector_inputs.csv"
BEA_KEY_FILE = ".bea_api_key"  # git-ignored; holds only the key
BLS_KEY_FILE = ".bls_api_key"  # git-ignored, optional; without it the BLS v1 API is used
                               # (free key: https://data.bls.gov/registrationEngine/)
BEA_ATTEMPTS = 5               # tries per BEA request (its server often answers 503)
BEA_RETRY_WAIT_SECONDS = 2

NJ_STATE_CODE = "34"           # FIPS code for New Jersey
DATA_YEAR = 2025               # OEWS May 2025, JOLTS and CES 2025, BEA 2025
ECEC_YEAR = 2026               # ECEC quarter used for every sector's benefit load
ECEC_QUARTER = "Q02"           # June 2026. See SPEC.md, Change #6.

DAYS_PER_WEEK = 7              # w = hourly wage x benefit load x weekly hours / 7
DAYS_PER_MONTH = 365 / 12      # time to fill = openings / hires x days per month;
                               # 365/12 reproduces the spec's 30, 33, and 59 days

# Output of a bad worker / a good one, by job complexity. Hunter et al. 1990.
PERF_BAD = {"low": 0.74, "medium": 0.59}

SECTORS = [
    {
        "sector": "Retail trade",
        "job": "Cashiers",
        "soc_code": "412011",          # OEWS occupation
        "ces_industry": "42000000",    # CES average weekly hours
        "jolts_industry": "440000",    # JOLTS quits, openings, hires
        "ecec_owner": "2",             # ECEC: 1 = civilian, 2 = private industry
        "ecec_industry": "412000",
        "bea_line_code": 35,           # SAGDP2 / SAGDP4 line
        "complexity": "low",
    },
    {
        "sector": "Accommodation and food services",
        "job": "Fast food and counter workers",
        "soc_code": "353023",
        "ces_industry": "70720000",
        "jolts_industry": "720000",
        "ecec_owner": "2",
        "ecec_industry": "700000",     # leisure and hospitality (no narrower ECEC series)
        "bea_line_code": 79,
        "complexity": "low",
    },
    {
        "sector": "Health care and social assistance",
        "job": "Nursing assistants",
        "soc_code": "311131",
        "ces_industry": "65620000",
        "jolts_industry": "620000",
        "ecec_owner": "1",             # civilian, as in the spec (ECEC Table 2)
        "ecec_industry": "620000",
        "bea_line_code": 70,
        "complexity": "low",
    },
]

# --- Reward (reward.py) -------------------------------------------------------
# Spec v4, Section 2 "Reward" and Section 3. All rewards are in days of a good,
# fully ramped worker's surplus, s dollars.
WINDOW_DAYS = 365              # H, range 180-730

# Days each step takes (spec Section 3, "Time and offer acceptance")
DAYS_TO_INTERVIEW = 3          # t_int, range 3-14. Fixed, not fitted (SPEC.md, Change #32)
DAYS_TO_OFFER = 3              # t_off, range 1-7
DAYS_FOR_CHECK = 4             # t_chk, range 3-5
# The daily pile of applications (SPEC.md, Change #17): while the job is open, N ~ Poisson(lambda)
# applications wait each day; the employer reads them one at a time. After d days busy with one
# applicant (an interview, an offer, a check), the next pile is Poisson(lambda x d) (Change #33).
# lambda is calibrated by sector to its JOLTS time to fill (Change #32); 0.5 a day until then.
# Each pile is cut at N_max, the smallest N with P(N >= N_max) < PILE_TAIL.
APPLICANTS_PER_DAY = {s["sector"]: 0.5 for s in SECTORS}
PILE_TAIL = 1e-9

# Hiring costs in dollars (divided by s in reward.py)
INTERVIEW_COST = 66            # c_int
CHECK_COST = 49                # c_chk, range 30-95

# Vacancy coverage
COVERAGE_SHARE = 0.0           # c, share of a vacancy's work covered by coworkers, range 0-1
OVERTIME_PREMIUM = 1.5         # coworkers are paid 1.5x (FLSA)

# Ramp-up: output of a new hire relative to a settled worker (Bishop 1991, EOPP)
RAMP_1 = 0.65                  # rho_1, days 1 to RAMP_1_LAST_DAY, range 0.53-0.80
RAMP_2 = 0.79                  # rho_2, days after that through RAMP_LAST_DAY, range 0.65-0.90
RAMP_1_LAST_DAY = 14           # end of weeks 1-2
RAMP_LAST_DAY = 84             # K, end of weeks 3-12, range 42-340
RAMP_SHAPE = "step"            # "step": rho_2 through day K, then 1. "linear": a straight line from rho_2
                               # (day RAMP_1_LAST_DAY + 1) to 1 (day K + 1), for the K = 340 sensitivity

# Separations. Monthly rates come from data/sector_inputs.csv (JOLTS).
DAYS_PER_SEPARATION_MONTH = 30           # daily chance = monthly rate / 30
QUIT_RATE_MONTHLY = None                 # None: each sector's JOLTS quit rate; a number replaces every
                                         # sector's (the sensitivity's 2.0% and 4.2%; SPEC.md, Change #24)
QUIT_MULTIPLIER_RECORD = 0.84            # m_quit, any record, range 0.76-0.93
FIRE_MULTIPLIER = {                      # m_fire,r, Lundquist et al. 2018
    "none": 1.0,
    "minor_misd": 1.21,                  # range 1.18-1.24
    "serious_misd": 1.21,                # range 1.18-1.24
    "felony": 0.94,                      # range 0.89-1.00
}
FIRE_MULTIPLIER_BAD = 1.0                # m_bad, range 1.0-1.5. No source, so 1.0 by default
FIRE_MULTIPLIER_BAD_BY_SECTOR = {        # sectors where omega > perf_bad, so a bad worker
    "Health care and social assistance": 1.5,  # loses money every day. Top of the range, a
}                                        # placeholder (SPEC.md, Change #9)

# Employer tastes, in days of surplus. Used in planning only, never in
# evaluation. Calibrated later (Section 4); 0 until then (SPEC.md, Change #8).
RECORD_PENALTY = {                       # pi_r
    "none": 0.0,
    "minor_misd": 0.0,
    "serious_misd": 0.0,
    "felony": 0.0,
}
GROUP_B_PENALTY = 0.0                    # beta_B

# --- Employer behavior and the law (solver) ---------------------------------------
# Spec Section 2 "What the employer believes vs. what is true" and "Solving".
# Placeholders until calibration (Section 4); see SPEC.md, Change #8.
BIAS_KAPPA = 1.0               # kappa: multiplies group B's odds of a record (Change #7); 1 = no bias
LOGIT_SCALE = 0.1              # tau, in days of surplus, for OFFER, HIRE, REJECT, RESCIND; near 0 = strict
SCREEN_LOGIT_SCALE = 0.1       # tau_screen, the resume screen (INTERVIEW / REJECT at the applied stage;
                               # SPEC.md, Change #18). Calibrated per sector to Agan & Starr's +63% record
                               # effect (Change #36); this is the starting value
PENALTY_SPREAD = 0.2           # sigma: at the cancel-or-keep choice after the check, managers' dislike varies
                               # around the fitted one, a logistic spread of sigma x the dislike at stake
                               # (SPEC.md, Change #26). 0 = one manager, all or nothing. No study: an
                               # assumption, tested at 0.1 and 0.4

# Where each regime allows ASK (the action mask). Only ASK is restricted. Never at the offered
# stage (SPEC.md, Change #29): R2 never asks and learns records only from the check.
ASK_ALLOWED = {
    "R0": {"applied": True, "interviewed": True, "offered": False},
    "R1": {"applied": False, "interviewed": True, "offered": False},
    "R2": {"applied": False, "interviewed": False, "offered": False},
}

# --- Run index (runs.py) -----------------------------------------------------------------
# Every run of solver.py, outcomes.py, calibration.py and sensitivity.py writes its files to
# RUNS_DIR/<YYYYmmdd-HHMMSS>_<type>_<label>/ and adds a row to RUNS_INDEX (SPEC.md, Change #35).
RUNS_DIR = "results/runs"
RUNS_INDEX = "index.csv"

# --- Solver runs (solver.py) --------------------------------------------------------
# The benchmark is an unbiased employer (kappa = 1, no penalties) making strict
# best choices. It is saved to BENCHMARK_PATH and re-solved only when the inputs
# it depends on change. Every run of solver.py appends a table to SOLVER_LOG_PATH.
BENCHMARK_LOGIT_SCALE = 0.0    # tau for the benchmark; 0 = plain maximum
BENCHMARK_PATH = "results/benchmark_policy.npz"
SOLVER_LOG_PATH = "results/solver_runs.txt"

# --- Outcomes (outcomes.py) ---------------------------------------------------------
# SPEC.md, "Outcomes and value of asking". Every run of outcomes.py appends to
# OUTCOME_LOG_PATH.
OUTCOME_LOG_PATH = "results/outcome_runs.txt"
INTERVIEW_HOURS = 1.05         # interviewer hours per interview, behind INTERVIEW_COST

# Agan & Starr's audit: fictitious applicants, half group B, half with a felony,
# answering ASK truthfully. Only their callbacks count.
AUDIT_GROUP_B_SHARE = 0.5
AUDIT_FELONY_SHARE = 0.5

# Calibration targets and checks (SPEC.md, Section 4), by the regime they apply to. Time to fill
# by sector (vacant days per hire) is each sector's JOLTS value in data/sector_inputs.csv. Which
# are fitted and which are only checks is set in calibration.py (SPECS and CHECKS).
CALIBRATION_TARGETS = {
    "offer_share_minor_misd": {"R2": 0.019},      # Weiss et al. 2025, Table 1 (checks: Change #30)
    "offer_share_serious_misd": {"R2": 0.042},
    "offer_share_felony": {"R2": 0.006},
    "start_rate_no_record": {"R2": 0.542},        # Weiss Table 1 (11,597 of 21,399)
    "start_ratio_minor_misd": {"R2": 0.83},       # Weiss Table 7 / 0.542
    "start_ratio_serious_misd": {"R2": 0.86},
    "start_ratio_felony": {"R2": 0.74},
    "hires_with_record": {"R2": 0.054},           # Weiss Table 1
    "applicant_to_interview": {"R1": 0.147},      # Agan & Starr 2018, NJ callbacks for qualified
                                                  # applicants (SPEC.md, Change #22)
    "race_gap": {"R0": 0.07, "R1": 0.43},         # Agan & Starr, box removers
    "record_effect": {"R0": 0.63},                # Agan & Starr, +63%
    "days_to_fill": {"check": 39},                # SHRM 2026, first fill
    "group_b_hires_change": {"R1": -0.07,         # Doleac & Hansen 2020: -5.1% employment, which their fn. 35
                             "R1 Northeast": -0.10},   # turns into 7% fewer hires (Northeast -7.4%, about -10%)
    "offer_change_any_record": {"R0->R2": -0.0053},      # Weiss Table 3, col. 1 (SE 0.0089): R2 minus R0
    "employer_belief_b": {"R1": 0.87},            # Agan & Starr's backed-out prior (a check)
}

# CareerPlug 2025 Recruiting Metrics Report (2024 data, 60,000+ small businesses; summary
# tables). Raw numbers count every application, unqualified ones included. The model's
# applicants are qualified (SPEC.md, Change #22): its interview rate is fitted to
# QUALIFIED_CALLBACK_RATE, and its applicants per hire are checked against 1 /
# (QUALIFIED_CALLBACK_RATE x CareerPlug's interview -> hire) (a check since Change #32).
QUALIFIED_CALLBACK_RATE = 0.147  # Agan & Starr 2018, NJ
CAREERPLUG = {
    "Retail trade": {"applicants_per_hire": 153, "applicant_to_interview": 0.017, "interview_to_hire": 0.39},
    "Accommodation and food services": {"applicants_per_hire": 166, "applicant_to_interview": 0.024,
                                        "interview_to_hire": 0.25},
    "Health care and social assistance": {"applicants_per_hire": 139, "applicant_to_interview": 0.027,
                                          "interview_to_hire": 0.26},
}

# --- Calibration (calibration.py) ------------------------------------------------------
# SPEC.md, Section 4, "How the calibration runs". Each sector is fitted separately; the
# result goes to CALIBRATION_PATH (with the inputs it was fitted with) and a readable table
# is appended to CALIBRATION_LOG_PATH.
CALIBRATION_PATH = "results/calibration.json"     # the current fit (one world since Change #32)
CALIBRATION_LOG_PATH = "results/calibration_runs.txt"
CALIBRATION_PROGRESS_PATH = "results/progress"   # each fit's best so far, rewritten as it goes (Change #45)
CALIBRATION_POLISH_STEPS = 16         # Jacobians per pass of the joint polish after the rounds (SPEC.md,
                                      # Changes #27, #37: 8 left a far start short); 0 turns it off
CALIBRATION_MAX_ROUNDS = 10
# Values fitted only in the joint polish, which starts once from each value here (Change #37). tau_screen
# moves the funnel, both race gaps and the record effect at once, so one-at-a-time rounds circle; the
# rounds fit the rest with it held, and the polish from each start shows whether the fit is unique.
CALIBRATION_POLISH_STARTS = {"screen_logit_scale": (0.5, 1.0, 2.0)}   # around the first fits' 0.67-0.98
CALIBRATION_START_WORKERS = 3          # the starts run in parallel processes; 0 runs them one after another
# A start that gives every fitted value (a saved fit) skips the rounds and goes straight to the polish,
# from the saved tau_screen as well as the starts above (Change #38): the one-at-a-time rounds can walk
# off a point where the values fit together. False runs the rounds anyway.
CALIBRATION_SKIP_ROUNDS_FROM_SAVED = True
# Sensitivity refits (sensitivity.py, Change #45); none of these touch the saved fit or its fingerprint.
# Only the sectors whose polish starts agree at the base fit: retail's best fit is not reproduced by a
# second start, so its refits could not be told apart from landing on another near-fit.
SENSITIVITY_SECTORS = ("Health care and social assistance", "Accommodation and food services")
SENSITIVITY_START_FACTORS = (0.7, 1.4)    # polish starts: the saved tau_screen times each, and the saved one
SENSITIVITY_MAX_APPLICANTS_PER_DAY = 20.0   # lambda's cap in a refit (40 in the calibration): the best fits
                                            # are 1.3-8.1, and far starts stall at the cap, where solves are slowest
SENSITIVITY_AGREE_TOLERANCE = 0.01        # two starts agree if they meet as many targets and every value is
                                          # within this share of its search range (log range for log values)
CALIBRATION_BOUNDS = {                 # "d": the interview's score separation (d_x must stay below it)
    "applicants_per_day": (0.2, 40.0),
    "resume_separation": (0.0, "d"),
    "offer_accept_rate": (0.542, 1.0),
    "record_penalty": (0.0, 300.0),
    "group_b_penalty": (0.0, 100.0),
    "bias_kappa": (0.05, 50.0),
    "screen_logit_scale": (0.05, 300.0),   # days of surplus; the top matches the record penalty's
}
# A target is met within CALIBRATION_RELATIVE_TOLERANCE of its value or this absolute tolerance.
CALIBRATION_RELATIVE_TOLERANCE = 0.01
CALIBRATION_TOLERANCE = {
    "offer_share": 0.0002,             # 0.02 points
    "start_rate_no_record": 0.002,
    "start_ratio": 0.005,
    "race_gap": 0.005,
    "record_effect": 0.01,
    "applicants_per_hire": 1.0,
    "applicant_to_interview": 0.0005,
    "vacant_days_per_hire": 0.5,
    "offer_change": 0.0002,            # Weiss's R0 -> R2 change, 0.02 points
    "group_b_hires_change": 0.002,     # Doleac and Hansen's R0 -> R1 change, 0.2 points
    "hires_with_record": 0.002,
    "days_to_fill": 0.5,
    "employer_belief_b": 0.01,
}
# The studies' own standard errors (SPEC.md, Change #25). A fit is judged consistent with a study
# when it is within 2 of these; targets with no published error are judged by the tolerance above.
# These only judge a fit; the search still aims at each target within its tolerance.
#   Weiss et al. 2025, Table 1: 21,399 offers with no record, 6.7% of offers flagged, so about
#     22,936 offers. Binomial errors for the start rate (11,597 of 21,399), each level's share of
#     offers, and each level's start rate (divided by 0.542 for the ratio). Table 3: SE 0.0089.
#   Agan and Starr 2018: record effect 5.2 points (SE 1.2) over 8.2% (Table III, col. 2); the race
#     gap after BTB 4.4 points (SE 1.3) over 10.4% (Table IV, col. 2); before BTB, the Box x White
#     SE (1.4) over 10.7%, an approximation since the paper gives no separate SE for that gap.
#   Agan and Starr's NJ callback rate: 14.7% of 6,401 applications, a binomial error (it ignores
#     clustering by chain, so if anything it is too small).
#   Doleac and Hansen 2020, Table 2: -3.4 points (SE 1.49), scaled to the -7% hires target.
CALIBRATION_STANDARD_ERRORS = {
    "start_rate_no_record": 0.0034,
    "offer_share_minor_misd": 0.00090,
    "offer_share_serious_misd": 0.00132,
    "offer_share_felony": 0.00051,
    "start_ratio_minor_misd": 0.044,
    "start_ratio_serious_misd": 0.0297,
    "start_ratio_felony": 0.077,
    "applicant_to_interview": 0.0044,
    "record_effect": 0.146,
    "race_gap_R1": 0.125,
    "race_gap_R0": 0.131,
    "group_b_hires_change": 0.0305,
    "offer_change_any_record": 0.0089,
}
