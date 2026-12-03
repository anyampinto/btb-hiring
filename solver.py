"""Solve the hiring POMDP by backward induction (spec Section 2, "Solving").

Three runs per sector and regime:

    planning     the employer's view: beliefs with kappa, penalties pi_r and
                 beta_B, logit choices with scale tau. Gives the policy and J.
    evaluation   follows the planning policy, but scores it with the true
                 record rates and no penalties. Gives J_eval, the real value.
    benchmark    an unbiased employer (kappa = 1, no penalties) making strict
                 best choices. Gives J*. Saved to config.BENCHMARK_PATH.

    python3 solver.py      # appends a table of results to config.SOLVER_LOG_PATH

Visible states. u (ASK answer) is the first axis of every array:
    applied       [u, group, x, n]            u: not asked, yes, no, skipped; n: applications left in the pile
    interviewed   [u, group, x, y]            y: low, medium, high
    offered       [u, group, x, y, z]         z: the check result (5 values)
All values are in days of surplus. Arrays are indexed by days left, t = 0, ..., H,
and are 0 at t = 0.
"""

import datetime
import json
import os

import numpy as np
import pandas as pd

import beliefs
import config
import reward

GROUPS = ["A", "B"]
ANSWER_STATES = [None] + beliefs.ANSWERS + ["skipped"]   # u index 0 = not asked (SPEC.md, Change #24)
NOT_ASKED, KNOWN, SKIPPED = 0, slice(1, 3), 3   # skipped: asked before the offer, answer not acted on
STAGES = ["applied", "interviewed", "offered"]
ACTIONS = {                                       # the last action at every stage is ASK
    "applied": ["INTERVIEW", "REJECT", "ASK"],
    "interviewed": ["OFFER", "REJECT", "ASK"],
    "offered": ["HIRE", "RESCIND", "ASK"],
}
ASK = 2
REGIMES = list(config.ASK_ALLOWED)
EMPLOYER_INPUTS = ["BIAS_KAPPA", "LOGIT_SCALE", "SCREEN_LOGIT_SCALE", "RECORD_PENALTY", "GROUP_B_PENALTY",
                   "BOX_ATTENTION", "PENALTY_SPREAD"]


# --- What the employer believes ------------------------------------------------------

def make_view(kappa, planning):
    """Everything the recursion needs from beliefs: the record and quality
    beliefs, forecasts of the next observation, and the expected hiring penalty.

    kappa = 1 and planning = False give the truth (evaluation and benchmark).
    """
    checks = [None] + beliefs.CHECK_RESULTS
    seen = lambda u: None if u == "skipped" else u      # a skipped answer tells the employer nothing
    record = np.array([[[beliefs.record_belief(g, kappa, seen(u), z) for z in checks]
                        for g in GROUPS] for u in ANSWER_STATES])          # [u, g, z (6), r]
    quality = np.array([[beliefs.quality_belief(x, y) for y in [None] + beliefs.SCORES]
                        for x in beliefs.RESUME_GROUPS])                    # [x, y (4), q]
    penalty = np.array([[reward.hire_penalty(r, g, planning) for r in config.RECORD_LEVELS]
                        for g in GROUPS])                                   # [g, r]
    return {
        "record_after_check": record[:, :, 1:],                             # [u, g, z, r]
        "quality_after_interview": quality[:, 1:],                          # [x, y, q]
        "check_forecast": np.array([[beliefs.check_probs(record[u, g, 0]) for g in range(len(GROUPS))]
                                    for u in range(len(ANSWER_STATES))]),   # [u, g, z]
        "answer_forecast": np.array([beliefs.answer_probs(record[0, g, 0])
                                     for g in range(len(GROUPS))]),         # [g, u'], before the check
        "answer_forecast_after_check": np.array([[beliefs.answer_probs(record[0, g, 1 + z])
                                                  for z in range(len(beliefs.CHECK_RESULTS))]
                                                 for g in range(len(GROUPS))]),  # [g, z, u']
        "score_forecast": np.array([beliefs.score_probs(quality[x, 0])
                                    for x in range(len(beliefs.RESUME_GROUPS))]),  # [x, y]
        "hire_penalty": np.einsum("ugzr,gr->ugz", record[:, :, 1:], penalty),   # [u, g, z]
    }


# --- Choosing --------------------------------------------------------------------------

def settle(q, allowed, tau, policy=None):
    """Value and action probabilities for states with action values q[..., action].

    Planning (policy is None): logit choice with scale tau, P(a) = exp(Q / tau) / sum; tau = 0 is
    the plain maximum, with ties split evenly. The value is what the noisy choice gets on
    average, V = sum over actions of P(a) Q(a): the randomness is mistakes, not extra value
    (SPEC.md, Change #21). (Log-sum-exp would count each draw's noise as a bonus, so with a
    pile of free applications a noisy screener would keep drawing and never hire.)
    Evaluation (policy given): V = sum over actions of P(a) Q(a), with the given P.
    """
    if policy is None:
        masked = np.where(allowed, q, -np.inf)
        best = masked.max(-1, keepdims=True)
        if np.ndim(tau) == 0 and tau == 0:
            policy = (masked == best).astype(float)
        else:
            policy = np.exp((masked - best) / tau)
        policy = policy / policy.sum(-1, keepdims=True)
    return (policy * np.where(allowed, q, 0.0)).sum(-1), policy


def settle_stage(q, ask_value, ask_allowed, tau, policy, attention=1.0, before_offer=True):
    """Settle one stage at one t. States where ASK was already answered (u = yes, no)
    come first, since ASK's value for the other states (ask_value) is built from them.

    Where the regime allows ASK, a not-asked employer asks: the answer is free, so
    it is never worth less than acting without it (SPEC.md, Change #10). The logit
    choice applies only to the other actions.

    Box attention (SPEC.md, Change #24): before the offer, an answer is acted on with chance
    `attention`; otherwise it is skipped (u = skipped), and the employer cannot ask again until
    the offer, so Q(ASK) = attention * sum_u P(u) V(u) + (1 - attention) * V(skipped). After the
    offer (before_offer False) every answer is acted on, and a skipped state asks like a
    not-asked one."""
    allowed = np.ones(q.shape, dtype=bool)
    allowed[..., ASK] = False
    given = lambda u: None if policy is None else policy[u]
    scale = lambda u: tau[u] if np.ndim(tau) else tau          # a scale per state (offered_scale) or one for all
    known, known_policy = settle(q[KNOWN], allowed[KNOWN], scale(KNOWN), given(KNOWN))
    told = ask_value(known)
    if ask_allowed and not before_offer:
        q[SKIPPED, ..., ASK] = told
        allowed[SKIPPED] = False
        allowed[SKIPPED, ..., ASK] = True
    skipped, skipped_policy = settle(q[SKIPPED], allowed[SKIPPED], scale(SKIPPED), given(SKIPPED))
    q[NOT_ASKED, ..., ASK] = attention * told + (1 - attention) * skipped if before_offer else told
    if ask_allowed:
        allowed[NOT_ASKED] = False
        allowed[NOT_ASKED, ..., ASK] = True
    unknown, unknown_policy = settle(q[NOT_ASKED], allowed[NOT_ASKED], scale(NOT_ASKED), given(NOT_ASKED))

    # For the value of asking (SPEC.md, "Outcomes and value of asking"): Q(ASK) and the
    # value of choosing among the other actions without the answer. Planning runs only.
    no_ask = np.zeros(q.shape[1:-1])
    if policy is None:
        without_ask = np.ones(q.shape[1:], dtype=bool)
        without_ask[..., ASK] = False
        no_ask = settle(q[NOT_ASKED], without_ask, scale(NOT_ASKED))[0]
    return (np.concatenate([unknown[None], known, skipped[None]]),
            np.concatenate([unknown_policy[None], known_policy, skipped_policy[None]]),
            q[NOT_ASKED, ..., ASK].copy(), no_ask)


def offered_scale(tau, spread, hire_penalty):
    """The logit scale of the cancel-or-keep choice after the check (SPEC.md, Change #26).

    Managers differ: if one manager's dislike is m times the employer's, with m logistic around 1
    with scale `spread`, then P(keep) is a logit with scale spread x the dislike at stake (the
    expected penalty in that state). Where nothing is at stake (a clean check after a "no") it
    stays tau. A strict employer (tau 0, the benchmark) and spread 0 keep the one scale tau.
    Shaped [u, g, 1, 1, z, 1] to match the offered stage's action values."""
    if not spread or not tau:
        return tau
    return np.maximum(tau, spread * np.abs(hire_penalty))[:, :, None, None, :, None]


# --- The recursion -------------------------------------------------------------------------

def solve(rewards, regime, view, tau, policy=None, horizon=None, screen_tau=None, attention=None, spread=0.0):
    """Backward induction over days left t = 1, ..., horizon.

    rewards: reward.sector_rewards(sector). view: make_view(...).
    policy: None to plan (choose actions), or a planning run's policy to evaluate it.
    Returns J = V_new(horizon), the values, and the policy at every t. Planning runs also
    return, for not-asked states, ask_value = Q(ASK) and no_ask_value = the value of
    choosing among the other actions (zeros in evaluation runs).
    tau is the logit scale of the later decisions; screen_tau that of the resume screen at the
    applied stage (None: the same as tau; SPEC.md, Change #18). horizon None: config.WINDOW_DAYS.
    attention: box attention omega (None: config.BOX_ATTENTION; SPEC.md, Change #24).
    spread: how much managers' dislike varies at the cancel-or-keep choice (offered_scale; Change #26).
    """
    horizon = config.WINDOW_DAYS if horizon is None else horizon
    attention = config.BOX_ATTENTION if attention is None else attention
    screen_tau = tau if screen_tau is None else screen_tau
    pile_p = reward.pile_probs(rewards["applicants_per_day"])        # P(N), N = 0, ..., N_max
    n_pile = len(pile_p) - 1                                          # applied: n = 0, ..., N_max - 1 left
    n_u, n_g, n_x = len(ANSWER_STATES), len(GROUPS), len(beliefs.RESUME_GROUPS)
    n_y, n_z = len(beliefs.SCORES), len(beliefs.CHECK_RESULTS)
    shapes = {"applied": (n_u, n_g, n_x, n_pile), "interviewed": (n_u, n_g, n_x, n_y),
              "offered": (n_u, n_g, n_x, n_y, n_z)}
    values = {stage: np.zeros((horizon + 1,) + shapes[stage]) for stage in STAGES}
    probs = {stage: np.zeros((horizon + 1,) + shapes[stage] + (len(ACTIONS[stage]),)) for stage in STAGES}
    ask_value = {stage: np.zeros((horizon + 1,) + shapes[stage][1:]) for stage in STAGES}
    no_ask_value = {stage: np.zeros((horizon + 1,) + shapes[stage][1:]) for stage in STAGES}
    new_opening = np.zeros(horizon + 1)
    pile = np.zeros((horizon + 1, n_pile + 1))                        # W(t, n): n applications unread
    employed = np.zeros((horizon + 1, len(reward.QUALITIES), len(config.RECORD_LEVELS), reward.tenure_states()))

    a, v = config.OFFER_ACCEPT_RATE, rewards["vacancy"]
    t_int, t_off = config.DAYS_TO_INTERVIEW, config.DAYS_TO_OFFER
    t_offer_and_check = t_off + config.DAYS_FOR_CHECK
    ask = config.ASK_ALLOWED[regime]
    back = lambda t: max(t, 0)                    # values at t <= 0 are 0, stored at index 0
    group_probs = np.array([1 - config.SHARE_GROUP_B, config.SHARE_GROUP_B])
    arrival = np.outer(group_probs, np.full(n_x, 1 / n_x))           # P(g) P(x) of the next application

    for t in range(1, horizon + 1):
        stage_policy = (lambda stage: None) if policy is None else (lambda stage: policy_at(policy, stage, t))

        # Each employed worker's value
        employed[t] = reward.employed_value_step(employed[t - 1], new_opening[t - 1],
                                                 rewards["surplus"], rewards["separation"])

        # The day's pile (SPEC.md, Change #17), counted down: an empty pile waits a vacant
        # day; with n unread, the next application is read, and REJECT moves on to W(t, n).
        pile[t, 0] = v * min(1, t) + new_opening[t - 1]
        interview = (-rewards["interview_cost"] + v * min(t_int, t)
                     + np.einsum("xy,ugxy->ugx", view["score_forecast"],
                                 values["interviewed"][back(t - t_int)]))
        for n in range(n_pile):
            # Applied with n left: INTERVIEW, REJECT, ASK
            q = np.stack([interview, np.full_like(interview, pile[t, n]), np.zeros_like(interview)], axis=-1)
            settled = settle_stage(q, lambda known: np.einsum("gu,ugx->gx", view["answer_forecast"], known),
                                   ask["applied"], screen_tau,
                                   None if policy is None else policy_at(policy, "applied", t)[..., n, :],
                                   attention)
            (values["applied"][t][..., n], probs["applied"][t][..., n, :],
             ask_value["applied"][t][..., n], no_ask_value["applied"][t][..., n]) = settled
            pile[t, n + 1] = (arrival * values["applied"][t][0, :, :, n]).sum()
        new_opening[t] = pile_p @ pile[t]

        # Offered (accepted, check done): HIRE, RESCIND, ASK
        hire = (np.einsum("xyq,ugzr,qr->ugxyz", view["quality_after_interview"],
                          view["record_after_check"], employed[t][:, :, 0])
                - view["hire_penalty"][:, :, None, None, :])
        q = np.stack([hire, np.full_like(hire, new_opening[t]), np.zeros_like(hire)], axis=-1)
        (values["offered"][t], probs["offered"][t],
         ask_value["offered"][t], no_ask_value["offered"][t]) = settle_stage(
            q, lambda known: np.einsum("gzu,ugxyz->gxyz", view["answer_forecast_after_check"], known),
            ask["offered"], offered_scale(tau, spread, view["hire_penalty"]), stage_policy("offered"),
            before_offer=False)

        # Interviewed: OFFER, REJECT, ASK
        accepted = (-rewards["check_cost"] + v * min(t_offer_and_check, t)
                    + np.einsum("ugz,ugxyz->ugxy", view["check_forecast"],
                                values["offered"][back(t - t_offer_and_check)]))
        declined = v * min(t_off, t) + new_opening[back(t - t_off)]
        offer = a * accepted + (1 - a) * declined
        q = np.stack([offer, np.full_like(offer, new_opening[t]), np.zeros_like(offer)], axis=-1)
        (values["interviewed"][t], probs["interviewed"][t],
         ask_value["interviewed"][t], no_ask_value["interviewed"][t]) = settle_stage(
            q, lambda known: np.einsum("gu,ugxy->gxy", view["answer_forecast"], known),
            ask["interviewed"], tau, stage_policy("interviewed"), attention)

    return {"J": new_opening[horizon], "values": values, "policy": probs,
            "ask_value": ask_value, "no_ask_value": no_ask_value,
            "new_opening": new_opening, "pile": pile, "employed": employed}


# --- The long run (SPEC.md, Change #23) ------------------------------------------------------

LONG_RUN_HALF_WIDTH = 1.0         # days: the first bracket for g is the vacancy value v +- this
LONG_RUN_MAX_EXPANSIONS = 60      # times the bracket may double before giving up
LONG_RUN_TOLERANCE = 1e-12        # days: bisection stops when the bracket for g is this narrow
STATIONARY_NDIM = {"applied": 5, "interviewed": 5, "offered": 6}     # a long-run policy has no t axis


def policy_at(policy, stage, t):
    """The stage's policy at days left t: a days-left policy is indexed by t, a long-run
    policy (no t axis) is the same every day."""
    p = policy[stage]
    return p if p.ndim == STATIONARY_NDIM[stage] else p[t]


def _long_run_pass(g, rewards, regime, view, tau, screen_tau, policy, pile_p, attention, spread=0.0):
    """Every value for a given g, in one pass (SPEC.md, "Order within a pass"): a fresh
    opening is worth 0 and each day costs g. Returns the values, with new_opening = V_new,
    which is 0 only at the right g."""
    n_pile = len(pile_p) - 1
    n_u, n_g, n_x = len(ANSWER_STATES), len(GROUPS), len(beliefs.RESUME_GROUPS)
    a, v = config.OFFER_ACCEPT_RATE, rewards["vacancy"]
    t_int, t_off = config.DAYS_TO_INTERVIEW, config.DAYS_TO_OFFER
    d = t_off + config.DAYS_FOR_CHECK
    ask = config.ASK_ALLOWED[regime]
    fixed = (lambda stage: None) if policy is None else (lambda stage: policy[stage])
    group_probs = np.array([1 - config.SHARE_GROUP_B, config.SHARE_GROUP_B])
    arrival = np.outer(group_probs, np.full(n_x, 1 / n_x))           # P(g) P(x) of the next application

    # Employed: V_E(k) = u(k) - g + (1 - lam) V_E(k+), fully ramped V_E = (u - g) / lam
    surplus, lam = rewards["surplus"], rewards["separation"]           # [q, k], [q, r]
    employed = np.zeros(lam.shape + (surplus.shape[1],))
    employed[:, :, -1] = (surplus[:, None, -1] - g) / lam
    for k in range(surplus.shape[1] - 2, -1, -1):
        employed[:, :, k] = surplus[:, None, k] - g + (1 - lam) * employed[:, :, k + 1]

    values, probs, ask_value, no_ask_value = {}, {}, {}, {}

    # Offered (accepted, check done): HIRE, RESCIND (a fresh opening, 0), ASK
    hire = (np.einsum("xyq,ugzr,qr->ugxyz", view["quality_after_interview"],
                      view["record_after_check"], employed[:, :, 0])
            - view["hire_penalty"][:, :, None, None, :])
    q = np.stack([hire, np.zeros_like(hire), np.zeros_like(hire)], axis=-1)
    (values["offered"], probs["offered"], ask_value["offered"], no_ask_value["offered"]) = settle_stage(
        q, lambda known: np.einsum("gzu,ugxyz->gxyz", view["answer_forecast_after_check"], known),
        ask["offered"], offered_scale(tau, spread, view["hire_penalty"]), fixed("offered"), before_offer=False)

    # Interviewed: OFFER, REJECT (0), ASK
    accepted = (-rewards["check_cost"] + (v - g) * d
                + np.einsum("ugz,ugxyz->ugxy", view["check_forecast"], values["offered"]))
    offer = a * accepted + (1 - a) * (v - g) * t_off
    q = np.stack([offer, np.zeros_like(offer), np.zeros_like(offer)], axis=-1)
    (values["interviewed"], probs["interviewed"], ask_value["interviewed"],
     no_ask_value["interviewed"]) = settle_stage(
        q, lambda known: np.einsum("gu,ugxy->gxy", view["answer_forecast"], known),
        ask["interviewed"], tau, fixed("interviewed"), attention)

    # The pile: an empty pile waits a vacant day; with n unread, REJECT reads the next one
    interview = (-rewards["interview_cost"] + (v - g) * t_int
                 + np.einsum("xy,ugxy->ugx", view["score_forecast"], values["interviewed"]))
    pile = np.zeros(n_pile + 1)
    pile[0] = v - g
    values["applied"] = np.zeros((n_u, n_g, n_x, n_pile))
    probs["applied"] = np.zeros((n_u, n_g, n_x, n_pile, len(ACTIONS["applied"])))
    ask_value["applied"] = np.zeros((n_g, n_x, n_pile))
    no_ask_value["applied"] = np.zeros((n_g, n_x, n_pile))
    for n in range(n_pile):
        q = np.stack([interview, np.full_like(interview, pile[n]), np.zeros_like(interview)], axis=-1)
        (values["applied"][..., n], probs["applied"][..., n, :], ask_value["applied"][..., n],
         no_ask_value["applied"][..., n]) = settle_stage(
            q, lambda known: np.einsum("gu,ugx->gx", view["answer_forecast"], known),
            ask["applied"], screen_tau, None if policy is None else policy["applied"][..., n, :], attention)
        pile[n + 1] = (arrival * values["applied"][0, :, :, n]).sum()
    return {"values": values, "policy": probs, "ask_value": ask_value, "no_ask_value": no_ask_value,
            "new_opening": float(pile_p @ pile), "pile": pile, "employed": employed}


def solve_long_run(rewards, regime, view, tau, policy=None, screen_tau=None, attention=None, spread=0.0):
    """The employer's long run (SPEC.md, Change #23): surplus per day g, values relative to a
    fresh opening (worth 0), the policy the same every day. g is bisected until V_new = 0.

    Same arguments as solve (attention None: config.BOX_ATTENTION), without a horizon. Returns g, per_year = 365 g, and the values,
    policy, ask_value, and no_ask_value of every stage (no t axis), new_opening (about 0),
    pile W(n), and employed V_E [q, r, k]. Raises RuntimeError if no bracket for g is found.
    """
    screen_tau = tau if screen_tau is None else screen_tau
    attention = config.BOX_ATTENTION if attention is None else attention
    pile_p = reward.pile_probs(rewards["applicants_per_day"])
    run = lambda g: _long_run_pass(g, rewards, regime, view, tau, screen_tau, policy, pile_p, attention, spread)
    v, width = rewards["vacancy"], LONG_RUN_HALF_WIDTH
    for expansion in range(LONG_RUN_MAX_EXPANSIONS + 1):
        low, high = v - width, v + width
        if run(low)["new_opening"] >= 0 >= run(high)["new_opening"]:
            break
        width *= 2
    else:
        raise RuntimeError(f"no long-run gain found within v +- {width / 2} days ({regime})")
    while high - low > LONG_RUN_TOLERANCE:
        mid = (low + high) / 2
        if run(mid)["new_opening"] > 0:
            low = mid
        else:
            high = mid
    g = (low + high) / 2
    return {"g": g, "per_year": 365 * g, **run(g)}


def solve_employer(rewards, regime):
    """The employer's long-run planning run (config's kappa, penalties, and tau), then its
    long-run evaluation under the truth (SPEC.md, Change #23)."""
    plan = solve_long_run(rewards, regime, make_view(config.BIAS_KAPPA, planning=True), config.LOGIT_SCALE,
                          screen_tau=config.SCREEN_LOGIT_SCALE, spread=config.PENALTY_SPREAD)
    evaluation = solve_long_run(rewards, regime, make_view(1.0, planning=False), tau=None, policy=plan["policy"])
    return plan, evaluation


def solve_benchmark(rewards, regime):
    """An unbiased employer making strict best choices, acting on every answer (omega = 1)."""
    return solve_long_run(rewards, regime, make_view(1.0, planning=False), config.BENCHMARK_LOGIT_SCALE,
                          screen_tau=config.BENCHMARK_LOGIT_SCALE, attention=1.0)


def first_year(rewards, regime, policy, horizon=None, attention=None):
    """The true value of a fixed policy over the first H days of a new opening (the days-left
    recursion with the policy held fixed; H = config.WINDOW_DAYS by default)."""
    horizon = config.WINDOW_DAYS if horizon is None else horizon
    return solve(rewards, regime, make_view(1.0, planning=False), None, policy=policy, horizon=horizon,
                 attention=attention)["J"]


# --- The saved benchmark ----------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_CODE_FILES = [os.path.join(HERE, name) for name in ["solver.py", "reward.py", "beliefs.py", "simulate.py"]]


def benchmark_inputs():
    """Every input the benchmark depends on: config (minus the employer's kappa,
    penalties, and tau), the sector table, and the code that solves it. Stored with the benchmark."""
    settings = {k: getattr(config, k) for k in dir(config) if k.isupper() and k not in EMPLOYER_INPUTS}
    with open(config.SECTOR_OUTPUT_PATH) as f:
        sectors = f.read()
    code = []
    for path in BENCHMARK_CODE_FILES:
        with open(path) as f:
            code.append(f.read())
    return json.dumps(settings, sort_keys=True, default=str) + sectors + "".join(code)


def load_or_solve_benchmark(sectors, path=config.BENCHMARK_PATH):
    """g* for each sector and regime, from path if its inputs still match, else re-solved
    and saved. The saved policy is the best action at every state, the same every day
    (the index into ACTIONS[stage]). Returns ({(sector, regime): g*}, status)."""
    inputs = benchmark_inputs()
    if os.path.exists(path):
        saved = np.load(path)
        if str(saved["inputs"]) == inputs:
            return {(s, r): float(saved[f"g_{i}_{r}"]) for i, s in enumerate(sectors) for r in REGIMES}, \
                f"loaded from {path}"
    arrays, best = {"inputs": np.array(inputs), "sectors": np.array(sectors)}, {}
    for i, sector in enumerate(sectors):
        rewards = reward.sector_rewards(reward.load_sector(sector))
        for regime in REGIMES:
            result = solve_benchmark(rewards, regime)
            best[(sector, regime)] = result["g"]
            arrays[f"g_{i}_{regime}"] = np.array(result["g"])
            for stage in STAGES:
                arrays[f"policy_{i}_{regime}_{stage}"] = result["policy"][stage].argmax(-1).astype(np.int8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)
    return best, f"re-solved and saved to {path} (inputs changed or no file)"


# --- One run: every sector and regime, appended to the log -------------------------------

def results_table(sectors, benchmark):
    """Long-run surplus per opening per year, 365 g: planning, evaluation, and benchmark."""
    rows = []
    for sector in sectors:
        rewards = reward.sector_rewards(reward.load_sector(sector))
        for regime in REGIMES:
            plan, evaluation = solve_employer(rewards, regime)
            rows.append({"sector": sector, "regime": regime, "s": rewards["s"],
                         "plan": plan["per_year"], "eval": evaluation["per_year"],
                         "star": 365 * benchmark[(sector, regime)]})
    table = pd.DataFrame(rows)
    table["gap"] = table["star"] - table["eval"]
    r0 = table[table["regime"] == REGIMES[0]].set_index("sector")["eval"]
    table["delay_cost"] = table["sector"].map(r0) - table["eval"]
    table["delay_cost_dollars"] = table["delay_cost"] * table["s"]
    return table


def format_run(table, benchmark_status, when):
    lines = [
        "=" * 100,
        f"Run {when:%Y-%m-%d %H:%M:%S}",
        f"kappa {config.BIAS_KAPPA} | tau {config.LOGIT_SCALE} | beta_B {config.GROUP_B_PENALTY} | "
        "pi_r " + ", ".join(f"{r} {p}" for r, p in config.RECORD_PENALTY.items()),
        f"Benchmark (kappa 1, no penalties, tau {config.BENCHMARK_LOGIT_SCALE}): {benchmark_status}",
        "Surplus per opening per year in the long run, 365 g, in days of surplus (SPEC.md, Change #23); "
        "the first-year numbers are in outcomes.py's log.",
        "plan = employer's own view; eval = real value of its policy; star = benchmark; gap = star - eval; "
        "delay cost = eval under R0 minus this regime (days, then dollars).",
        "",
    ]
    for sector, rows in table.groupby("sector", sort=False):
        lines.append(f"{sector} (s = ${rows['s'].iloc[0]:.2f} a day)")
        shown = rows[["regime", "plan", "eval", "star", "gap", "delay_cost", "delay_cost_dollars"]]
        lines.append(shown.to_string(index=False, float_format=lambda f: f"{f:,.2f}"))
        lines.append("")
    return "\n".join(lines)


def main(log_path=config.SOLVER_LOG_PATH, benchmark_path=config.BENCHMARK_PATH):
    sectors = list(pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"])
    benchmark, status = load_or_solve_benchmark(sectors, benchmark_path)
    text = format_run(results_table(sectors, benchmark), status, datetime.datetime.now())
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write(text + "\n")
    print(text)
    print(f"Appended to {log_path}")


if __name__ == "__main__":
    main()
