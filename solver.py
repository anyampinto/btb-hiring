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
    applied       [u, group, x, n]            u: not asked, yes, no; n: applications left in the pile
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
ANSWER_STATES = [None] + beliefs.ANSWERS         # u index 0 = not asked
STAGES = ["applied", "interviewed", "offered"]
ACTIONS = {                                       # the last action at every stage is ASK
    "applied": ["INTERVIEW", "REJECT", "ASK"],
    "interviewed": ["OFFER", "REJECT", "ASK"],
    "offered": ["HIRE", "RESCIND", "ASK"],
}
ASK = 2
REGIMES = list(config.ASK_ALLOWED)
EMPLOYER_INPUTS = ["BIAS_KAPPA", "LOGIT_SCALE", "SCREEN_LOGIT_SCALE", "RECORD_PENALTY", "GROUP_B_PENALTY"]


# --- What the employer believes ------------------------------------------------------

def make_view(kappa, planning):
    """Everything the recursion needs from beliefs: the record and quality
    beliefs, forecasts of the next observation, and the expected hiring penalty.

    kappa = 1 and planning = False give the truth (evaluation and benchmark).
    """
    checks = [None] + beliefs.CHECK_RESULTS
    record = np.array([[[beliefs.record_belief(g, kappa, u, z) for z in checks]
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
        if tau == 0:
            policy = (masked == best).astype(float)
        else:
            policy = np.exp((masked - best) / tau)
        policy = policy / policy.sum(-1, keepdims=True)
    return (policy * np.where(allowed, q, 0.0)).sum(-1), policy


def settle_stage(q, ask_value, ask_allowed, tau, policy):
    """Settle one stage at one t. States where ASK was already answered (u = yes, no)
    come first, since ASK's value for not-asked states (ask_value) is built from them.

    Where the regime allows ASK, a not-asked employer asks: the answer is free, so
    it is never worth less than acting without it (SPEC.md, Change #10). The logit
    choice applies only to the other actions."""
    allowed = np.ones(q.shape, dtype=bool)
    allowed[..., ASK] = False
    known, known_policy = settle(q[1:], allowed[1:], tau, None if policy is None else policy[1:])
    q[0, ..., ASK] = ask_value(known)
    if ask_allowed:
        allowed[0] = False
        allowed[0, ..., ASK] = True
    unknown, unknown_policy = settle(q[0], allowed[0], tau, None if policy is None else policy[0])

    # For the value of asking (SPEC.md, "Outcomes and value of asking"): Q(ASK) and the
    # value of choosing among the other actions without the answer. Planning runs only.
    no_ask = np.zeros(q.shape[1:-1])
    if policy is None:
        without_ask = np.ones(q.shape[1:], dtype=bool)
        without_ask[..., ASK] = False
        no_ask = settle(q[0], without_ask, tau)[0]
    return (np.concatenate([unknown[None], known]), np.concatenate([unknown_policy[None], known_policy]),
            q[0, ..., ASK].copy(), no_ask)


# --- The recursion -------------------------------------------------------------------------

def solve(rewards, regime, view, tau, policy=None, horizon=None, screen_tau=None):
    """Backward induction over days left t = 1, ..., horizon.

    rewards: reward.sector_rewards(sector). view: make_view(...).
    policy: None to plan (choose actions), or a planning run's policy to evaluate it.
    Returns J = V_new(horizon), the values, and the policy at every t. Planning runs also
    return, for not-asked states, ask_value = Q(ASK) and no_ask_value = the value of
    choosing among the other actions (zeros in evaluation runs).
    tau is the logit scale of the later decisions; screen_tau that of the resume screen at the
    applied stage (None: the same as tau; SPEC.md, Change #18). horizon None: config.WINDOW_DAYS.
    """
    horizon = config.WINDOW_DAYS if horizon is None else horizon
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
    employed = np.zeros((horizon + 1, len(reward.QUALITIES), len(config.RECORD_LEVELS), reward.TENURE_STATES))

    a, v = config.OFFER_ACCEPT_RATE, rewards["vacancy"]
    t_int, t_off = config.DAYS_TO_INTERVIEW, config.DAYS_TO_OFFER
    t_offer_and_check = t_off + config.DAYS_FOR_CHECK
    ask = config.ASK_ALLOWED[regime]
    back = lambda t: max(t, 0)                    # values at t <= 0 are 0, stored at index 0
    group_probs = np.array([1 - config.SHARE_GROUP_B, config.SHARE_GROUP_B])
    arrival = np.outer(group_probs, np.full(n_x, 1 / n_x))           # P(g) P(x) of the next application

    for t in range(1, horizon + 1):
        policy_at = (lambda stage: None) if policy is None else (lambda stage: policy[stage][t])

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
                                   None if policy is None else policy["applied"][t][..., n, :])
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
            ask["offered"], tau, policy_at("offered"))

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
            ask["interviewed"], tau, policy_at("interviewed"))

    return {"J": new_opening[horizon], "values": values, "policy": probs,
            "ask_value": ask_value, "no_ask_value": no_ask_value,
            "new_opening": new_opening, "pile": pile, "employed": employed}


def solve_employer(rewards, regime):
    """The planning run with config's kappa, penalties, and tau, then its evaluation."""
    plan = solve(rewards, regime, make_view(config.BIAS_KAPPA, planning=True), config.LOGIT_SCALE,
                 screen_tau=config.SCREEN_LOGIT_SCALE)
    evaluation = solve(rewards, regime, make_view(1.0, planning=False), tau=None, policy=plan["policy"])
    return plan, evaluation


def solve_benchmark(rewards, regime):
    return solve(rewards, regime, make_view(1.0, planning=False), config.BENCHMARK_LOGIT_SCALE,
                 screen_tau=config.BENCHMARK_LOGIT_SCALE)


# --- The saved benchmark ----------------------------------------------------------------

def benchmark_inputs():
    """Every input the benchmark depends on: config (minus the employer's kappa,
    penalties, and tau) and the sector table. Stored with the benchmark."""
    settings = {k: getattr(config, k) for k in dir(config) if k.isupper() and k not in EMPLOYER_INPUTS}
    with open(config.SECTOR_OUTPUT_PATH) as f:
        sectors = f.read()
    return json.dumps(settings, sort_keys=True, default=str) + sectors


def load_or_solve_benchmark(sectors, path=config.BENCHMARK_PATH):
    """J* for each sector and regime, from path if its inputs still match, else
    re-solved and saved. The saved policy is the best action at every state and t
    (the index into ACTIONS[stage]). Returns ({(sector, regime): J*}, status)."""
    inputs = benchmark_inputs()
    if os.path.exists(path):
        saved = np.load(path)
        if str(saved["inputs"]) == inputs:
            return {(s, r): float(saved[f"J_{i}_{r}"]) for i, s in enumerate(sectors) for r in REGIMES}, \
                f"loaded from {path}"

    arrays, best = {"inputs": np.array(inputs), "sectors": np.array(sectors)}, {}
    for i, sector in enumerate(sectors):
        rewards = reward.sector_rewards(reward.load_sector(sector))
        for regime in REGIMES:
            result = solve_benchmark(rewards, regime)
            best[(sector, regime)] = result["J"]
            arrays[f"J_{i}_{regime}"] = np.array(result["J"])
            for stage in STAGES:
                arrays[f"policy_{i}_{regime}_{stage}"] = result["policy"][stage].argmax(-1).astype(np.int8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)
    return best, f"re-solved and saved to {path} (inputs changed or no file)"


# --- One run: every sector and regime, appended to the log -------------------------------

def results_table(sectors, benchmark):
    rows = []
    for sector in sectors:
        rewards = reward.sector_rewards(reward.load_sector(sector))
        for regime in REGIMES:
            plan, evaluation = solve_employer(rewards, regime)
            rows.append({"sector": sector, "regime": regime, "s": rewards["s"],
                         "J_plan": plan["J"], "J_eval": evaluation["J"],
                         "J_star": benchmark[(sector, regime)]})
    table = pd.DataFrame(rows)
    table["gap"] = table["J_star"] - table["J_eval"]
    r0 = table[table["regime"] == REGIMES[0]].set_index("sector")["J_eval"]
    table["delay_cost"] = table["sector"].map(r0) - table["J_eval"]
    table["delay_cost_dollars"] = table["delay_cost"] * table["s"]
    return table


def format_run(table, benchmark_status, when):
    lines = [
        "=" * 100,
        f"Run {when:%Y-%m-%d %H:%M:%S}",
        f"kappa {config.BIAS_KAPPA} | tau {config.LOGIT_SCALE} | beta_B {config.GROUP_B_PENALTY} | "
        "pi_r " + ", ".join(f"{r} {p}" for r, p in config.RECORD_PENALTY.items()),
        f"Benchmark (kappa 1, no penalties, tau {config.BENCHMARK_LOGIT_SCALE}): {benchmark_status}",
        f"Days of surplus over a {config.WINDOW_DAYS}-day window. J_plan = employer's own view; "
        "J_eval = real value of its policy; J* = benchmark;",
        "gap = J* - J_eval; delay cost = J_eval under R0 minus this regime (days, then dollars).",
        "",
    ]
    for sector, rows in table.groupby("sector", sort=False):
        lines.append(f"{sector} (s = ${rows['s'].iloc[0]:.2f} a day)")
        shown = rows[["regime", "J_plan", "J_eval", "J_star", "gap", "delay_cost", "delay_cost_dollars"]]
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
