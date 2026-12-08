"""Reward pieces of the POMDP (spec v4, Section 2, "Reward").

Everything is in days of surplus: one day of a good, fully ramped worker's
output minus pay, s dollars. Dollar costs are divided by s.

    1. Surplus unit, vacancy, and the ramp:  surplus_per_day, vacancy_value, daily_surplus
    2. Separations:                          daily_separation
    3. Value of an employed worker:          employed_value_step
    4. Value of a fresh opening:             pile_probs, restart_piles (the pile; the solver counts it down)

Parts 3 and 4 are one-day steps of the backward induction. The solver
(next step) calls them for t = 1, ..., H, together with the hiring-stage
values V(x, t). All numbers live in config.py and data/sector_inputs.csv.
"""

import math

import numpy as np
import pandas as pd

import config

QUALITIES = ["good", "bad"]


def tenure_states():
    """Days on the job k = 1, ..., K, then K + 1 = fully ramped (read from config at call time,
    so the sensitivity runs can change K)."""
    return config.RAMP_LAST_DAY + 1


# --- Sector inputs ----------------------------------------------------------------

def load_sector(name, path=config.SECTOR_OUTPUT_PATH):
    """One row of the sector table (made by pull_sector_inputs.py), as a dict."""
    table = pd.read_csv(path)
    rows = table[table["sector"] == name]
    if len(rows) != 1:
        raise ValueError(f"Sector {name!r} not found in {path}")
    return rows.iloc[0].to_dict()


def sector_rewards(sector):
    """Every reward term for one sector, ready for the solver."""
    s = surplus_per_day(sector["w_per_day"], sector["omega"])
    quit_rate = sector["quit_rate_monthly"] if config.QUIT_RATE_MONTHLY is None else config.QUIT_RATE_MONTHLY
    return {
        "s": s,
        "vacancy": vacancy_value(sector["omega"]),
        "interview_cost": config.INTERVIEW_COST / s,
        "check_cost": config.CHECK_COST / s,
        "surplus": daily_surplus_table(sector["omega"], sector["perf_bad"]),
        "separation": daily_separation_table(quit_rate, sector["fire_rate_monthly"],
                                             bad_fire_multiplier(sector["sector"])),
        "quit": daily_quit_table(quit_rate),
        "applicants_per_day": config.APPLICANTS_PER_DAY[sector["sector"]],
    }


# --- 1. Surplus unit, vacancy, and the ramp -----------------------------------------

def surplus_per_day(w, omega):
    """s = w (1 - omega) / omega: output w / omega minus pay w, in dollars."""
    return w * (1 - omega) / omega


def vacancy_value(omega, coverage=None):
    """v: covered work keeps its output but costs OVERTIME_PREMIUM x pay. coverage None: config's,
    read when called (a default argument would be read once, when the module loads)."""
    coverage = config.COVERAGE_SHARE if coverage is None else coverage
    return coverage * (1 - (config.OVERTIME_PREMIUM - 1) * omega / (1 - omega))


def ramp(k):
    """rho(k): output on day k of the job, relative to a settled worker."""
    if k <= config.RAMP_1_LAST_DAY:
        return config.RAMP_1
    if k <= config.RAMP_LAST_DAY:
        if config.RAMP_SHAPE == "linear":
            k1 = config.RAMP_1_LAST_DAY
            return config.RAMP_2 + (1 - config.RAMP_2) * (k - k1 - 1) / (config.RAMP_LAST_DAY - k1)
        return config.RAMP_2
    return 1.0


def daily_surplus(quality, k, omega, perf_bad):
    """u(q, k) = (rho(k) perf_q - omega) / (1 - omega)."""
    perf = 1.0 if quality == "good" else perf_bad
    return (ramp(k) * perf - omega) / (1 - omega)


def daily_surplus_table(omega, perf_bad):
    """u as an array [quality, k - 1] for k = 1, ..., K + 1."""
    return np.array([[daily_surplus(q, k, omega, perf_bad) for k in range(1, tenure_states() + 1)]
                     for q in QUALITIES])


# --- 2. Separations -----------------------------------------------------------------

def bad_fire_multiplier(sector_name):
    """m_bad for one sector: FIRE_MULTIPLIER_BAD unless FIRE_MULTIPLIER_BAD_BY_SECTOR raises it."""
    return config.FIRE_MULTIPLIER_BAD_BY_SECTOR.get(sector_name, config.FIRE_MULTIPLIER_BAD)


def daily_separation(record, quality, quit_rate, fire_rate, bad_multiplier=None):
    """Chance a worker quits or is fired on a given day, from monthly rates.

    bad_multiplier: m_bad; None uses config.FIRE_MULTIPLIER_BAD.
    """
    m_bad = config.FIRE_MULTIPLIER_BAD if bad_multiplier is None else bad_multiplier
    quit = quit_rate * (config.QUIT_MULTIPLIER_RECORD if record != "none" else 1.0)
    fire = fire_rate * config.FIRE_MULTIPLIER[record] * (m_bad if quality == "bad" else 1.0)
    return (quit + fire) / config.DAYS_PER_SEPARATION_MONTH


def daily_quit_table(quit_rate):
    """The quit part of daily_separation, as an array [quality, record]."""
    return np.array([[quit_rate * (config.QUIT_MULTIPLIER_RECORD if r != "none" else 1.0)
                      / config.DAYS_PER_SEPARATION_MONTH for r in config.RECORD_LEVELS]
                     for q in QUALITIES])


def daily_separation_table(quit_rate, fire_rate, bad_multiplier=None):
    """Daily separation chance as an array [quality, record]."""
    return np.array([[daily_separation(r, q, quit_rate, fire_rate, bad_multiplier) for r in config.RECORD_LEVELS]
                     for q in QUALITIES])


# --- Hiring costs and employer tastes --------------------------------------------------

def hire_penalty(record, group, planning):
    """pi_r plus beta_B for a group B hire. Employer tastes, so planning only."""
    if not planning:
        return 0.0
    return config.RECORD_PENALTY[record] + (config.GROUP_B_PENALTY if group == "B" else 0.0)


# --- 3. Value of an employed worker -------------------------------------------------

def employed_value_step(employed_prev, new_opening_prev, surplus, separation):
    """V_E(q, r, k, t) for every q, r, k, from day t - 1.

    employed_prev:     V_E(q, r, k, t - 1), array [quality, record, k - 1] (zeros at t - 1 = 0)
    new_opening_prev:  V_new(t - 1)
    surplus:           daily_surplus_table, [quality, k - 1]
    separation:        daily_separation_table, [quality, record]

    V_E(q,r,k,t) = u(q,k) + (1 - lam) V_E(q,r,k+,t-1) + lam V_new(t-1),  k+ = min(k + 1, K + 1)
    """
    next_day = np.concatenate([employed_prev[:, :, 1:], employed_prev[:, :, -1:]], axis=2)
    lam = separation[:, :, None]
    return surplus[:, None, :] + (1 - lam) * next_day + lam * new_opening_prev


def employed_values(new_opening, surplus, separation):
    """V_E for t = 0, ..., T - 1 given V_new(t) for each t. Array [t, quality, record, k - 1].

    For checks with a known V_new; the solver interleaves the steps instead.
    """
    values = np.zeros((len(new_opening), len(QUALITIES), len(config.RECORD_LEVELS), tenure_states()))
    for t in range(1, len(new_opening)):
        values[t] = employed_value_step(values[t - 1], new_opening[t - 1], surplus, separation)
    return values


# --- 4. Value of a fresh opening: the daily pile -----------------------------------------

def pile_probs(lam):
    """P(N) for a pile of applications, N ~ Poisson(lam), N = 0, ..., N_max, where N_max
    is the smallest N with P(N >= N_max) < config.PILE_TAIL; that tail is put on N_max.
    (SPEC.md, Change #17.) The solver counts the pile down: W(t, n), n applications unread."""
    probs = [math.exp(-lam)]
    total = probs[0]
    while 1 - total >= config.PILE_TAIL:
        probs.append(probs[-1] * lam / len(probs))
        total += probs[-1]
    probs.append(max(1 - total, 0.0))
    return np.array(probs)


def restart_delays():
    """Days since the pile was last read when the job goes back to it (SPEC.md, Change #33).
    A fresh opening (the first, after a quit or firing, or after a day with no pile left) finds one
    day's applications; after REJECT at the interviewed stage, a declined offer, or RESCIND, the
    applications that came in while the employer was busy with one applicant have piled up.
    Read from config when called, so sensitivity runs can change the days."""
    t_int, t_off, t_chk = config.DAYS_TO_INTERVIEW, config.DAYS_TO_OFFER, config.DAYS_FOR_CHECK
    return {"fresh": 1, "reject": t_int, "declined": t_int + t_off, "rescind": t_int + t_off + t_chk}


def restart_piles(lam):
    """P(N) of each restart's pile, Poisson(lam x d) for its delay d, all padded with zeros to one
    length: N_max + 1 for the largest pile, so its tail is below config.PILE_TAIL."""
    probs = {name: pile_probs(lam * d) for name, d in restart_delays().items()}
    size = max(len(p) for p in probs.values())
    return {name: np.pad(p, (0, size - len(p))) for name, p in probs.items()}


# --- Summary --------------------------------------------------------------------------

def ramp_loss_per_hire(omega):
    """Surplus a good worker loses while ramping up: sum over k <= K of (1 - rho(k)) / (1 - omega)."""
    return sum((1 - ramp(k)) / (1 - omega) for k in range(1, config.RAMP_LAST_DAY + 1))


def main():
    """Print the spec's 'daily surplus by days on the job' table for each sector."""
    first_ramp_day, second_ramp_day, ramped_day = 1, config.RAMP_1_LAST_DAY + 1, tenure_states()
    for name in pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"]:
        sector = load_sector(name)
        r = sector_rewards(sector)
        print(f"{name} (omega {sector['omega']:.2f}, s ${r['s']:.2f})")
        for i, q in enumerate(QUALITIES):
            days = [r["surplus"][i, k - 1] for k in (first_ramp_day, second_ramp_day, ramped_day)]
            print(f"  {q:4} worker, days 1-{config.RAMP_1_LAST_DAY} / {second_ramp_day}-{config.RAMP_LAST_DAY} / after: "
                  + " / ".join(f"{d:.2f}" for d in days))
        print(f"  ramp loss per hire: {ramp_loss_per_hire(sector['omega']):.0f} days; "
              f"interview {r['interview_cost']:.2f} days, check {r['check_cost']:.2f} days")


if __name__ == "__main__":
    main()
