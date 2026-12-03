"""What happens under the employer's policy (SPEC.md, "Outcomes and value of
asking"): the Section 1 outputs, the Section 4 calibration numbers, Agan and
Starr's audit, and the value of asking, for each sector and regime.

    python3 outcomes.py          # appends tables to config.OUTCOME_LOG_PATH (the audit world's fit)
    python3 outcomes.py hiring_max   # with another world's fit (SPEC.md, Change #24)

Everything comes from flows.py (exact; no sampling). Values are per opening
(one job over config.WINDOW_DAYS days) and in days of surplus unless named
otherwise.
"""

import datetime
import json
import os
import sys

import numpy as np
import pandas as pd

import beliefs
import config
import flows
import reward
import solver

LEVELS = [r for r in config.RECORD_LEVELS if r != "none"]
NONE = config.RECORD_LEVELS.index("none")
CLEAN = beliefs.CHECK_RESULTS.index("clean")
GOOD = 0                                       # reward.QUALITIES = good, bad
INTERVIEW = 0
ANSWER = {"none": solver.ANSWER_STATES.index("no"), "felony": solver.ANSWER_STATES.index("yes")}


def ratio(top, bottom):
    """top / bottom, or NaN when bottom is 0 (e.g. per-hire values with no hire)."""
    return top / bottom if bottom > 0 else float("nan")


# --- Agan and Starr's audit ------------------------------------------------------------

def audit(policy, arrivals_by_tn, attention=None):
    """Callbacks of fictitious applicants who meet the employer's policy.

    Each has a group and either a felony or no record, answers ASK truthfully, draws
    quality from P(q) and a resume group from P(x | q), and arrives on a day and at a
    place in the pile drawn from the real applications read (arrivals_by_tn [t, n]).
    Callback = P(INTERVIEW) at the applied stage: directly, or after asking where the
    regime allows it, where the box is read with chance omega and skipped otherwise (SPEC.md,
    Change #24; attention None: config.BOX_ATTENTION). Answers are truthful (h = 1, Change #20).
    """
    w = config.BOX_ATTENTION if attention is None else attention
    p = policy["applied"]                                  # [t, u, g, x, n, action], or no t (long run)
    total = arrivals_by_tn.sum()
    weights = arrivals_by_tn / total if total > 0 else arrivals_by_tn
    if p.ndim == solver.STATIONARY_NDIM["applied"]:        # the same policy every day: weight by n only
        p, weights = p[None], weights.sum(axis=0, keepdims=True)
    px = flows.truth_tables()["resume"]
    callback = {}
    for g_i, g in enumerate(solver.GROUPS):
        for record, u in ANSWER.items():
            direct = p[:, 0, g_i, :, :, INTERVIEW]                              # [t, x, n]
            after_asking = p[:, 0, g_i, :, :, solver.ASK] * (w * p[:, u, g_i, :, :, INTERVIEW]
                                                             + (1 - w) * p[:, solver.SKIPPED, g_i, :, :, INTERVIEW])
            callback[(g, record)] = float(np.einsum("tn,x,txn->", weights, px, direct + after_asking))
    f, b = config.AUDIT_FELONY_SHARE, config.AUDIT_GROUP_B_SHARE
    by_group = {g: (1 - f) * callback[(g, "none")] + f * callback[(g, "felony")] for g in solver.GROUPS}
    by_record = {r: (1 - b) * callback[("A", r)] + b * callback[("B", r)] for r in ANSWER}
    return {"callback": callback,
            "race_gap": ratio(by_group["A"], by_group["B"]) - 1,
            "record_effect": ratio(by_record["none"], by_record["felony"]) - 1}


# --- Value of asking ---------------------------------------------------------------------

def value_of_asking(plan, benchmark, flow):
    """Q(ASK) - V_no-ask, averaged over the not-asked situations the employer reaches
    (weighted by the flows), per stage: the employer's view (planning run) and the
    true value (benchmark). None where the flows never reach the stage not-asked."""
    result = {}
    for stage in solver.STAGES:
        weight = flow["not_asked"][stage]                     # [t, ...]
        total = weight.sum()
        result[stage] = {}
        for name, run in [("employer", plan), ("true", benchmark)]:
            gain = run["ask_value"][stage] - run["no_ask_value"][stage]
            w = weight.sum(axis=0) if gain.ndim == weight.ndim - 1 else weight      # long run: no t
            result[stage][name] = float((w * gain).sum() / total) if total > 0 else None
    return result


# --- One sector and regime ---------------------------------------------------------------

def regime_results(rewards, regime, lean=False, attention=None):
    """Every output and calibration number for one sector (its rewards) and regime.

    lean: skip the benchmark, the first-fill pass, and the value of asking (calibration's
    fast path); days to fill, P(no hire), refills, and value of asking are then NaN / None.
    attention: box attention omega (None: config.BOX_ATTENTION; SPEC.md, Change #24).
    """
    attention = config.BOX_ATTENTION if attention is None else attention
    horizon = config.WINDOW_DAYS                     # outputs count the first year of a new opening
    plan = solver.solve_long_run(rewards, regime, solver.make_view(config.BIAS_KAPPA, planning=True),
                                 config.LOGIT_SCALE, screen_tau=config.SCREEN_LOGIT_SCALE,   # Change #23
                                 attention=attention, spread=config.PENALTY_SPREAD)          # Change #26
    flow = flows.run(rewards, regime, plan["policy"], horizon, attention=attention)
    the_audit = audit(plan["policy"], flow["arrivals_by_tn"], attention)
    benchmark = first = evaluation = None
    if not lean:
        evaluation = solver.solve_long_run(rewards, regime, solver.make_view(1.0, planning=False), None,
                                           policy=plan["policy"], attention=attention)
        benchmark = solver.solve_benchmark(rewards, regime)
        first = flows.run(rewards, regime, plan["policy"], horizon, first_fill=True, attention=attention)

    hires = flow["hires"].sum()
    p_hire = first["hire_t"].sum() if first is not None else float("nan")
    days_to_fill = (ratio(first["hire_t"] @ (horizon - np.arange(horizon + 1)), p_hire)
                    if first is not None else float("nan"))
    hires_by_check = flow["hires"].sum(axis=(0, 1))                     # [z]
    keep = {z: ratio(hires_by_check[i], flow["checked"][i]) for i, z in enumerate(beliefs.CHECK_RESULTS)}
    offers_good = flow["offers"][:, GOOD] / np.where(flow["arrivals"][:, GOOD] > 0, flow["arrivals"][:, GOOD], np.nan)

    outputs = {
        "long_run_per_year": evaluation["per_year"] if evaluation is not None else float("nan"),
        "days_to_fill": days_to_fill,
        "p_no_hire": 1 - p_hire,
        "vacant_days_per_hire": ratio(flow["vacant_days"], hires),
        "quits": flow["quits"],
        "firings": flow["fires"],
        "refills": hires - p_hire,
        "ramp_loss": flow["ramp_loss"],
        "hires_with_record_true": {r: ratio(flow["hires"].sum(axis=(0, 2))[i], hires)
                                   for i, r in enumerate(config.RECORD_LEVELS) if r != "none"},
        "hires_with_record_flagged": {z: ratio(hires_by_check[i], hires)
                                      for i, z in enumerate(beliefs.CHECK_RESULTS) if z != "clean"},
        "group_gap_good": ratio(offers_good[0], offers_good[1]),
        "legal_exposure_per_1000": 1000 * (flow["rescinds"].sum() + flow["rejects_after_yes"]),
        "wrongful_per_1000": 1000 * flow["rescinds"][NONE, CLEAN + 1:].sum(),
        "interview_hours_per_hire": ratio(config.INTERVIEW_HOURS * flow["interviews"].sum(), hires),
        "value_of_asking": (value_of_asking(plan, benchmark, flow) if not lean else
                            {stage: {"employer": None, "true": None} for stage in solver.STAGES}),
    }
    calibration = {
        **{f"offer_share_{z}": ratio(flow["checked"][i], flow["checked"].sum())
           for i, z in enumerate(beliefs.CHECK_RESULTS) if z != "clean"},
        "offer_share_any_record": 1 - ratio(flow["checked"][CLEAN], flow["checked"].sum()),   # Weiss's change
        "start_rate_no_record": config.OFFER_ACCEPT_RATE * keep["clean"],
        **{f"start_ratio_{z}": ratio(keep[z], keep["clean"]) for z in LEVELS},
        "hires_with_record": ratio(hires - hires_by_check[CLEAN], hires),
        "applicants_per_hire": ratio(flow["arrivals"].sum(), hires),
        "applicant_to_interview": ratio(flow["interviews"].sum(), flow["arrivals"].sum()),
        "interview_to_hire": ratio(hires, flow["interviews"].sum()),
        "race_gap": the_audit["race_gap"],
        "record_effect": the_audit["record_effect"],
        "days_to_fill": days_to_fill,
        "vacant_days_per_hire": outputs["vacant_days_per_hire"],
        "group_b_hires": flow["hires"][solver.GROUPS.index("B")].sum(),
        "employer_belief_b": 1 - beliefs.record_prior("B", config.BIAS_KAPPA)[NONE],
    }
    return {"J_eval": flows.books(flow, rewards), "outputs": outputs, "calibration": calibration,
            "audit": the_audit, "plan": plan, "benchmark": benchmark, "flow": flow, "first_fill": first}


# --- Targets ------------------------------------------------------------------------------

def funnel_targets(name):
    """The hiring-funnel targets for one sector, for qualified applicants (SPEC.md, Change #22)."""
    callback = config.QUALIFIED_CALLBACK_RATE
    to_hire = config.CAREERPLUG[name]["interview_to_hire"]
    return {"applicants_per_hire": 1 / (callback * to_hire), "applicant_to_interview": callback,
            "interview_to_hire": to_hire}


# --- All regimes for a sector, and the run log --------------------------------------------

def show(value):
    """A table cell: '—' for None, enough digits for shares and for days."""
    if value is None:
        return "—"
    if np.isnan(value):
        return "nan"
    if abs(value) >= 100:
        return f"{value:,.1f}"
    return f"{value:.2f}" if abs(value) >= 1 else f"{value:.3f}"


def sector_tables(name):
    """Two tables for one sector: the outputs and the calibration numbers, by regime."""
    sector = reward.load_sector(name)
    rewards = reward.sector_rewards(sector)
    by_regime = {regime: regime_results(rewards, regime) for regime in solver.REGIMES}
    base = by_regime[solver.REGIMES[0]]

    output_rows = {}
    for regime, res in by_regime.items():
        out = res["outputs"]
        long_run = base["outputs"]["long_run_per_year"] - out["long_run_per_year"]
        rows = {"J_eval": res["J_eval"],
                "delay_cost_days": base["J_eval"] - res["J_eval"],
                "delay_cost_dollars": (base["J_eval"] - res["J_eval"]) * rewards["s"],
                "long_run_delay_cost_days": long_run,
                "long_run_delay_cost_dollars": long_run * rewards["s"]}
        for key, value in out.items():
            if key in ("hires_with_record_true", "hires_with_record_flagged"):
                rows.update({f"{key}_{r}": v for r, v in value.items()})
            elif key == "value_of_asking":
                rows.update({f"value_of_asking_{stage}_{view}": v
                             for stage, views in value.items() for view, v in views.items()})
            else:
                rows[key] = value
        output_rows[regime] = {k: show(v) for k, v in rows.items()}     # before pandas turns None into NaN
    outputs = pd.DataFrame(output_rows)

    base_b, base_offers = base["calibration"]["group_b_hires"], base["calibration"]["offer_share_any_record"]
    calibration_rows = {regime: {k: show(v) for k, v in {
                            **res["calibration"],
                            "group_b_hires_change": ratio(res["calibration"]["group_b_hires"], base_b) - 1,
                            "offer_change_any_record": res["calibration"]["offer_share_any_record"] - base_offers,
                        }.items()} for regime, res in by_regime.items()}
    calibration = pd.DataFrame(calibration_rows)
    by_sector = {**{k: {"R1": v} for k, v in funnel_targets(name).items()},
                 "vacant_days_per_hire": {"R1": sector["time_to_fill_days"]}}
    targets = {k: {**config.CALIBRATION_TARGETS.get(k, {}), **by_sector.get(k, {})}
               for k in set(config.CALIBRATION_TARGETS) | set(by_sector)}
    targets["offer_change_any_record"] = {**targets["offer_change_any_record"],        # hiring_max fits the
                                          "R0->R2 max": config.CALIBRATION_TARGETS[      # top of Weiss's interval
                                              "offer_change_any_record_max"]["R0->R2"]}
    calibration["target"] = [", ".join(f"{show(v)} ({r})" for r, v in targets[row].items())
                             if row in targets else "" for row in calibration.index]
    import calibration as fitting                          # calibration.py imports this module
    return {"sector": name, "s": rewards["s"], "outputs": outputs, "calibration": calibration,
            "values": fitting.current(name)}


def format_run(tables, when, world="audit"):
    lines = [
        "=" * 100,
        f"Run {when:%Y-%m-%d %H:%M:%S}, {world} world",
        f"tau (later decisions) {config.LOGIT_SCALE} | tau_screen {config.SCREEN_LOGIT_SCALE} | h {config.ADMIT_RATE}; "
        "each sector's other values are listed below",
        f"Per opening over a {config.WINDOW_DAYS}-day window, in days of surplus unless named. "
        "See SPEC.md, \"Outcomes and value of asking\".",
        "",
    ]
    for table in tables:
        lines.append(f"{table['sector']} (s = ${table['s']:.2f} a day)")
        v = table["values"]
        lines.append(f"Values: {table.get('source', 'config placeholders')}: kappa {v['bias_kappa']:.4g} | "
                     f"beta_B {v['group_b_penalty']:.4g} | omega {v['box_attention']:.4g} | "
                     f"lambda {v['applicants_per_day']:.4g} | d_x {v['resume_separation']:.4g} | "
                     f"t_int {v['days_to_interview']} | a {v['offer_accept_rate']:.4g} | pi_r "
                     + ", ".join(f"{l} {v['record_penalty_' + l]:.4g}" for l in ("minor_misd", "serious_misd", "felony"))
                     + " | alpha " + ", ".join(f"{l} {v['apply_rate_' + l]:.4g}" for l in ("minor_misd", "serious_misd", "felony")))
        lines.append("Outputs")
        lines.append(table["outputs"].to_string())
        lines.append("Calibration numbers (target, with the regime it applies to)")
        lines.append(table["calibration"].to_string())
        lines.append("")
    return "\n".join(lines)


def main(log_path=None, calibration_path=None, world="audit"):
    """Every sector's tables, each run with its fitted values from calibration_path (the world's
    results file by default) when that fit is current (made with today's inputs, for this world),
    else with config's placeholders."""
    import calibration as fitting                          # calibration.py imports this module
    log_path = log_path or config.OUTCOME_LOG_PATH
    calibration_path = calibration_path or fitting.path(world)
    fitted, source = {}, "config placeholders"
    if os.path.exists(calibration_path):
        with open(calibration_path) as f:
            record = json.load(f)
        if record["inputs"] == fitting.inputs_fingerprint(world):
            fitted = {name: res["values"] for name, res in record["sectors"].items()}
            source = f"fitted ({calibration_path}, {record['date']})"
        else:
            print(f"Warning: {calibration_path} is stale (fitted with other inputs); "
                  "using config placeholders. Rerun calibration.py.")
    names = list(pd.read_csv(config.SECTOR_OUTPUT_PATH)["sector"])
    tables = []
    for name in names:
        with fitting.use(name, fitted.get(name, {})):
            tables.append({**sector_tables(name), "source": source if name in fitted else "config placeholders"})
    text = format_run(tables, datetime.datetime.now(), world)
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "a") as f:
        f.write(text + "\n")
    print(text)
    print(f"Appended to {log_path}")


if __name__ == "__main__":
    main(world=sys.argv[1] if len(sys.argv) > 1 else "audit")
