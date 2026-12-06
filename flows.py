"""Push probability forward through the employer's policy (SPEC.md, "Outcomes
and value of asking", "The flow calculation").

One opening over the window: start with probability 1 on an empty job with
`horizon` days left and move forward one day at a time (t = horizon, ..., 1).
The policy is the employer's planning policy, so kappa, pi_r, beta_B, and tau
shape it: a long-run policy, the same every day (SPEC.md, Change #23), or a days-left one.
Everything else uses the truth. Hidden record r and quality q travel
with the flow:

    applied      [t, u, g, x, n, r, q]    n = applications left in today's pile
    interviewed  [t, u, g, x, y, r, q]
    offered      [t, u, g, x, y, z, r, q]
    employed     [t, q, r, k]          k = 0, ..., K (index K = fully ramped)
    empty        [t]

Within one t: offered, interviewed (not-asked states split by ASK first), then
the empty job opens today's pile, then the applied stage from the most
applications left down to none, then the employed (SPEC.md, Change #17). Arrows that land at t <= 0 have
left the window. Every count is an expectation per opening.

Box attention omega (SPEC.md, Change #24): before the offer, (1 - omega) of the mass that asks
moves to u = skipped instead of yes / no; after the offer, skipped mass asks like not-asked mass.
"""

import numpy as np

import beliefs
import config
import reward
import simulate
import solver

FIRST, SECOND, ASK = 0, 1, solver.ASK     # INTERVIEW / OFFER / HIRE, then REJECT / RESCIND, then ASK
YES = solver.ANSWER_STATES.index("yes")


def truth_tables():
    """The true probabilities the flows use (no employer bias)."""
    groups = np.array([1 - config.SHARE_GROUP_B, config.SHARE_GROUP_B])
    record = np.array([simulate.record_probs_by_group()[g] for g in solver.GROUPS])        # [g, r]
    quality = np.array([config.SHARE_GOOD_WORKERS, 1 - config.SHARE_GOOD_WORKERS])          # [q]
    resume = np.array([beliefs.resume_likelihood(x) for x in beliefs.RESUME_GROUPS])         # [x, q]
    return {
        "arrival": np.einsum("g,gr,q,xq->gxrq", groups, record, quality, resume),
        "resume": resume @ quality,                                                          # P(x)
        "score": np.array([beliefs.score_likelihood(y) for y in beliefs.SCORES]),            # [y, q]
        "answer": np.array([beliefs.answer_likelihood(u) for u in beliefs.ANSWERS]),         # [u', r]
        "check": np.array([beliefs.check_likelihood(z) for z in beliefs.CHECK_RESULTS]),     # [z, r]
    }


def split(mass, p, answer, attention=1.0):
    """ASK at one stage and t: of the not-asked mass (u index 0) that asks, `attention` moves to
    yes / no by P(u' | r) and the rest to skipped (SPEC.md, Change #24); skipped mass that asks
    (after the offer) moves to yes / no. Then the flows of the stage's other two actions, for
    every u. mass is [u, ..., r, q]; p is the policy [u, ..., action]."""
    asked = mass[solver.NOT_ASKED] * p[solver.NOT_ASKED, ..., ASK][..., None, None]
    asked_again = mass[solver.SKIPPED] * p[solver.SKIPPED, ..., ASK][..., None, None]
    told = attention * asked + asked_again
    mass[solver.KNOWN] += told[None] * answer.reshape((2,) + (1,) * (asked.ndim - 2) + (-1, 1))
    mass[solver.SKIPPED] += (1 - attention) * asked
    first = mass * p[..., FIRST][..., None, None]
    second = mass * p[..., SECOND][..., None, None]
    return first, second


def run(rewards, regime, policy, horizon=None, first_fill=False, attention=None):
    """The flows of one opening. With first_fill, HIRE ends the flow (for days to fill).

    regime is not used by the arithmetic (the law already shaped the policy); it is
    kept so callers name the run they push through. horizon None: config.WINDOW_DAYS.
    attention: box attention omega (None: config.BOX_ATTENTION).
    """
    horizon = config.WINDOW_DAYS if horizon is None else horizon
    attention = config.BOX_ATTENTION if attention is None else attention
    tab = truth_tables()
    pile_p = reward.pile_probs(rewards["applicants_per_day"])        # P(N), N = 0, ..., N_max
    n_u, n_g, n_x = len(solver.ANSWER_STATES), len(solver.GROUPS), len(beliefs.RESUME_GROUPS)
    n_y, n_z, n_pile = len(beliefs.SCORES), len(beliefs.CHECK_RESULTS), len(pile_p) - 1
    n_r, n_q, n_k = len(config.RECORD_LEVELS), len(reward.QUALITIES), reward.tenure_states()
    H = horizon
    applied = np.zeros((H + 1, n_u, n_g, n_x, n_pile, n_r, n_q))
    interviewed = np.zeros((H + 1, n_u, n_g, n_x, n_y, n_r, n_q))
    offered = np.zeros((H + 1, n_u, n_g, n_x, n_y, n_z, n_r, n_q))
    employed = np.zeros((H + 1, n_q, n_r, n_k))
    empty = np.zeros(H + 1)
    empty[H] = 1.0

    out = {
        "arrivals_by_tn": np.zeros((H + 1, n_pile)), "arrivals": np.zeros((n_g, n_q)),
        "interviews": np.zeros((n_g, n_q)), "offers": np.zeros((n_g, n_q)), "accepted": 0.0,
        "checked": np.zeros(n_z), "hires": np.zeros((n_g, n_r, n_z)), "rescinds": np.zeros((n_r, n_z)),
        "rejects_after_yes": 0.0, "quits": 0.0, "fires": 0.0, "surplus": 0.0, "ramp_loss": 0.0,
        "vacant_days": 0.0, "employed_days": 0.0, "hire_t": np.zeros(H + 1), "left_window": 0.0,
        "not_asked": {"applied": np.zeros((H + 1, n_g, n_x, n_pile)),
                      "interviewed": np.zeros((H + 1, n_g, n_x, n_y)),
                      "offered": np.zeros((H + 1, n_g, n_x, n_y, n_z))},
    }
    a = config.OFFER_ACCEPT_RATE
    t_int, t_off = config.DAYS_TO_INTERVIEW, config.DAYS_TO_OFFER
    d = t_off + config.DAYS_FOR_CHECK
    surplus, sep, quit = rewards["surplus"], rewards["separation"], rewards["quit"]
    ramp_loss = surplus[:, -1:] - surplus                       # [q, k]: lost vs. fully ramped
    arrival_gq = tab["arrival"].sum(axis=(1, 2))                # [g, q]

    def wait_a_day(t, mass):
        """No application left today: one vacant day, then a fresh pile tomorrow."""
        out["vacant_days"] += mass * min(1, t)
        if t - 1 >= 1:
            empty[t - 1] += mass
        else:
            out["left_window"] += mass

    def read_next(t, n, mass):
        """The next application is read at t with n left in the pile."""
        applied[t, 0, :, :, n] += mass * tab["arrival"]
        out["arrivals_by_tn"][t, n] += mass
        out["arrivals"] += mass * arrival_gq

    for t in range(H, 0, -1):
        # Offered (accepted, check done): HIRE, RESCIND, ASK
        out["checked"] += np.einsum("ugxyzrq->z", offered[t])
        out["not_asked"]["offered"][t] = (offered[t, solver.NOT_ASKED]                # after the offer a
                                           + offered[t, solver.SKIPPED]).sum(axis=(-2, -1))  # skipped answer asks
        hire, rescind = split(offered[t], solver.policy_at(policy, "offered", t), tab["answer"])
        out["hires"] += np.einsum("ugxyzrq->grz", hire)
        if first_fill:
            out["hire_t"][t] += hire.sum()
        else:
            employed[t, :, :, 0] += np.einsum("ugxyzrq->qr", hire)
        out["rescinds"] += np.einsum("ugxyzrq->rz", rescind)
        empty[t] += rescind.sum()

        # Interviewed: OFFER, REJECT, ASK
        out["not_asked"]["interviewed"][t] = interviewed[t, 0].sum(axis=(-2, -1))
        offer, reject = split(interviewed[t], solver.policy_at(policy, "interviewed", t), tab["answer"], attention)
        made = offer.sum()
        out["offers"] += offer.sum(axis=(0, 2, 3, 4))
        out["accepted"] += a * made
        out["vacant_days"] += a * made * min(d, t) + (1 - a) * made * min(t_off, t)
        if t - d >= 1:
            offered[t - d] += a * np.einsum("ugxyrq,zr->ugxyzrq", offer, tab["check"])
        else:
            out["left_window"] += a * made
        if t - t_off >= 1:
            empty[t - t_off] += (1 - a) * made
        else:
            out["left_window"] += (1 - a) * made
        empty[t] += reject.sum()
        out["rejects_after_yes"] += reject[YES].sum()

        # Empty job: today's fresh pile of N ~ Poisson(lambda) applications (SPEC.md, Change #17)
        wait_a_day(t, empty[t] * pile_p[0])
        for size in range(1, n_pile + 1):
            read_next(t, size - 1, empty[t] * pile_p[size])

        # Applied, from the most applications left down to none: INTERVIEW, REJECT, ASK
        applied_policy = solver.policy_at(policy, "applied", t)
        for n in range(n_pile - 1, -1, -1):
            mass = applied[t][:, :, :, n]                       # [u, g, x, r, q], a view
            out["not_asked"]["applied"][t][..., n] = mass[0].sum(axis=(-2, -1))
            interview, reject = split(mass, applied_policy[..., n, :], tab["answer"], attention)
            out["interviews"] += interview.sum(axis=(0, 2, 3))
            out["vacant_days"] += interview.sum() * min(t_int, t)
            if t - t_int >= 1:
                interviewed[t - t_int] += np.einsum("ugxrq,yq->ugxyrq", interview, tab["score"])
            else:
                out["left_window"] += interview.sum()
            out["rejects_after_yes"] += reject[YES].sum()
            if n >= 1:
                read_next(t, n - 1, reject.sum())
            else:
                wait_a_day(t, reject.sum())

        # Employed (including today's hires): earn, then stay or leave
        m = employed[t]
        out["employed_days"] += m.sum()
        out["surplus"] += np.einsum("qrk,qk->", m, surplus)
        out["ramp_loss"] += np.einsum("qrk,qk->", m, ramp_loss)
        if t - 1 >= 1:
            leaving = m * sep[:, :, None]
            quitting = (m * quit[:, :, None]).sum()
            out["quits"] += quitting
            out["fires"] += leaving.sum() - quitting
            empty[t - 1] += leaving.sum()
            staying = m - leaving
            employed[t - 1, :, :, 1:] += staying[:, :, :-1]
            employed[t - 1, :, :, -1] += staying[:, :, -1]
        else:
            out["left_window"] += m.sum()
    return out


def books(flow, rewards):
    """Total surplus of the opening from the flows, in days: employed days' u(q, k),
    v per vacant day, minus interviews and checks. Equals the solver's J_eval."""
    return (flow["surplus"] + rewards["vacancy"] * flow["vacant_days"]
            - rewards["interview_cost"] * flow["interviews"].sum()
            - rewards["check_cost"] * flow["accepted"])
