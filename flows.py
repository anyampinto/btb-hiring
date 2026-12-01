"""Push probability forward through the employer's policy (SPEC.md, "Outcomes
and value of asking", "The flow calculation").

One opening over the window: start with probability 1 on an empty job with
`horizon` days left and move forward one day at a time (t = horizon, ..., 1).
The policy is the employer's planning policy, so kappa, pi_r, beta_B, and tau
shape it; everything else uses the truth. Hidden record r and quality q travel
with the flow:

    applied      [t, u, g, x, r, q]
    interviewed  [t, u, g, x, y, r, q]
    offered      [t, u, g, x, y, z, r, q]
    employed     [t, q, r, k]          k = 0, ..., K (index K = fully ramped)
    empty        [t]

Within one t: applied, interviewed, offered (not-asked states split by ASK
first), then the empty job, then the employed. Arrows that land at t <= 0 have
left the window. Every count is an expectation per opening.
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


def split(mass, p, answer):
    """ASK at one stage and t: the not-asked mass (u index 0) that asks moves to
    yes / no by P(u' | r). Then the flows of the stage's other two actions, for
    every u. mass is [u, ..., r, q]; p is the policy [u, ..., action]."""
    asked = mass[0] * p[0, ..., ASK][..., None, None]
    mass[1:] += asked[None] * answer.reshape((2,) + (1,) * (asked.ndim - 2) + (-1, 1))
    first = mass * p[..., FIRST][..., None, None]
    second = mass * p[..., SECOND][..., None, None]
    return first, second


def run(rewards, regime, policy, horizon=None, first_fill=False):
    """The flows of one opening. With first_fill, HIRE ends the flow (for days to fill).

    regime is not used by the arithmetic (the law already shaped the policy); it is
    kept so callers name the run they push through.
    """
    horizon = config.WINDOW_DAYS if horizon is None else horizon
    tab = truth_tables()
    n_u, n_g, n_x = len(solver.ANSWER_STATES), len(solver.GROUPS), len(beliefs.RESUME_GROUPS)
    n_y, n_z = len(beliefs.SCORES), len(beliefs.CHECK_RESULTS)
    n_r, n_q, n_k = len(config.RECORD_LEVELS), len(reward.QUALITIES), reward.TENURE_STATES
    H = horizon
    applied = np.zeros((H + 1, n_u, n_g, n_x, n_r, n_q))
    interviewed = np.zeros((H + 1, n_u, n_g, n_x, n_y, n_r, n_q))
    offered = np.zeros((H + 1, n_u, n_g, n_x, n_y, n_z, n_r, n_q))
    employed = np.zeros((H + 1, n_q, n_r, n_k))
    empty = np.zeros(H + 1)
    empty[H] = 1.0

    out = {
        "arrivals_by_t": np.zeros(H + 1), "arrivals": np.zeros((n_g, n_q)),
        "interviews": np.zeros((n_g, n_q)), "offers": np.zeros((n_g, n_q)), "accepted": 0.0,
        "checked": np.zeros(n_z), "hires": np.zeros((n_g, n_r, n_z)), "rescinds": np.zeros((n_r, n_z)),
        "rejects_after_yes": 0.0, "quits": 0.0, "fires": 0.0, "surplus": 0.0, "ramp_loss": 0.0,
        "vacant_days": 0.0, "employed_days": 0.0, "hire_t": np.zeros(H + 1), "left_window": 0.0,
        "not_asked": {"applied": np.zeros((H + 1, n_g, n_x)),
                      "interviewed": np.zeros((H + 1, n_g, n_x, n_y)),
                      "offered": np.zeros((H + 1, n_g, n_x, n_y, n_z))},
    }
    a = config.OFFER_ACCEPT_RATE
    t_int, t_off, t_new = config.DAYS_TO_INTERVIEW, config.DAYS_TO_OFFER, config.DAYS_TO_NEXT_APPLICANT
    d = t_off + config.DAYS_FOR_CHECK
    surplus, sep, quit = rewards["surplus"], rewards["separation"], rewards["quit"]
    ramp_loss = surplus[:, -1:] - surplus                       # [q, k]: lost vs. fully ramped

    for t in range(H, 0, -1):
        # Applied: INTERVIEW, REJECT, ASK
        out["not_asked"]["applied"][t] = applied[t, 0].sum(axis=(-2, -1))
        interview, reject = split(applied[t], policy["applied"][t], tab["answer"])
        out["interviews"] += interview.sum(axis=(0, 2, 3))
        out["vacant_days"] += interview.sum() * min(t_int, t)
        if t - t_int >= 1:
            interviewed[t - t_int] += np.einsum("ugxrq,yq->ugxyrq", interview, tab["score"])
        else:
            out["left_window"] += interview.sum()
        empty[t] += reject.sum()
        out["rejects_after_yes"] += reject[YES].sum()

        # Interviewed: OFFER, REJECT, ASK
        out["not_asked"]["interviewed"][t] = interviewed[t, 0].sum(axis=(-2, -1))
        offer, reject = split(interviewed[t], policy["interviewed"][t], tab["answer"])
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

        # Offered (accepted, check done): HIRE, RESCIND, ASK
        out["checked"] += np.einsum("ugxyzrq->z", offered[t])
        out["not_asked"]["offered"][t] = offered[t, 0].sum(axis=(-2, -1))
        hire, rescind = split(offered[t], policy["offered"][t], tab["answer"])
        out["hires"] += np.einsum("ugxyzrq->grz", hire)
        if first_fill:
            out["hire_t"][t] += hire.sum()
        else:
            employed[t, :, :, 0] += np.einsum("ugxyzrq->qr", hire)
        out["rescinds"] += np.einsum("ugxyzrq->rz", rescind)
        empty[t] += rescind.sum()

        # Empty job: t_new vacant days, then the next applicant arrives
        out["vacant_days"] += empty[t] * min(t_new, t)
        if t - t_new >= 1:
            applied[t - t_new, 0] += empty[t] * tab["arrival"]
            out["arrivals_by_t"][t - t_new] += empty[t]
            out["arrivals"] += empty[t] * tab["arrival"].sum(axis=(1, 2))
        else:
            out["left_window"] += empty[t]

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
