# btb-hiring

Ban-the-box hiring model. Step 1: simulate applicants from the spec's Bayes net.

```
pip install -r requirements.txt
python3 simulate.py        # writes data/applicants.csv and prints sanity checks
python3 -m pytest          # all tests
python3 pull_sector_inputs.py   # writes data/sector_inputs.csv (spec's sector table)
python3 reward.py          # prints each sector's daily surplus by days on the job (needs data/sector_inputs.csv)
python3 solver.py          # solves every sector and regime for the long run; appends 365 g by sector and regime to results/solver_runs.txt
python3 calibration.py     # fits every sector's calibrated values (in parallel) in the audit world; writes results/calibration.json, appends results/calibration_runs.txt
python3 calibration.py hiring_max   # the real hiring world at the top of Weiss's interval (results/calibration_hiring_max.json)
python3 outcomes.py        # what happens under each policy (each sector with its fitted values when the fit is current); appends outputs and calibration numbers to results/outcome_runs.txt
python3 outcomes.py hiring          # the same with a world's own fit
python3 sensitivity.py     # one-at-a-time refits in the audit and hiring_max worlds; writes results/sensitivity_<world>.json, appends results/sensitivity_runs.txt
python3 explorer.py        # a local page (http://127.0.0.1:8765) with a slider for every knob; re-runs the model for one sector as you move them
```

- `config.py`: every number, with its source.
- `simulate.py`: samples group, record, quality, resume signal, interview score, ASK answer, check result (with record level), offer acceptance.
- `pull_sector_inputs.py`: pulls sector wages, benefit loads, hours, wage shares, quit rates, and time to fill from the BLS and BEA APIs. Needs a free BEA key (https://apps.bea.gov/API/signup/) pasted into `.bea_api_key` (git-ignored). A free BLS key (https://data.bls.gov/registrationEngine/) in `.bls_api_key` (git-ignored) is optional and raises the BLS limit from 25 to 500 requests a day.
- `reward.py`: the spec's reward in days of surplus: surplus unit s, vacancy value, ramp-up u(q, k), daily separation chance, hiring costs, employer penalties (planning only), and one-day steps for V_E and V_new used by the solver.
- `beliefs.py`: the employer's beliefs about record (with bias κ on group B's odds) and quality, and forecasts of the next ASK answer, check result, and interview score.
- `solver.py`: the employer plans for the long run (SPEC.md, Change #23), acting on a record answer asked before the offer with chance ω, the box attention (Change #24; a skipped answer is a fourth answer state): `solve_long_run` finds the surplus per day g with a fresh opening worth 0. Planning (the employer's view; after a flagged check, managers' dislike varies by `PENALTY_SPREAD`, Change #26), evaluation (its policy scored with the truth), and the benchmark (unbiased, strict best choices; saved to `results/benchmark_policy.npz`, re-solved only when its inputs or code change). The days-left recursion `solve` is kept to value a fixed policy over the first year (`first_year`). Each run appends to `results/solver_runs.txt`.
- `flows.py`: pushes probability forward through the employer's policy, day by day (including the daily pile of applications), carrying hidden record and quality; counts interviews, offers, hires, rescissions, separations, vacant days, and surplus exactly (no sampling).
- `outcomes.py`: turns the flows into the spec's Section 1 outputs and Section 4 calibration numbers (with targets), runs Agan and Starr's audit, and reports the value of asking. Outputs count the first 365 days of a new opening under the long-run policy, with the long-run 365 g beside them. Each run appends to `results/outcome_runs.txt`.
- `calibration.py`: fits each sector's calibrated values (λ, d_x, a, α_apply, π_r, ω, β_B, κ, t_int) to the published targets, one value at a time by bisection, in rounds, then (if a target is still missed) all the continuous values together (Change #27); reports any target that can't be reached within its bounds (SPEC.md Section 4, "How the calibration runs"). Two worlds (Changes #24, #25): `audit` fits box attention ω to Agan and Starr's +63% and κ to their 43% race gap; `hiring_max` fits ω to the top of Weiss's interval for the R0 → R2 offer change and κ to Doleac and Hansen's −7% group B hires. Every target is also judged against the study's own margin of error (2 standard errors), which never changes a fit.
- `sensitivity.py`: moves one Section 3 value at a time to each end of its range (K, ρ₁, quit rate, t_off, check price, RR_g, the spread of managers' dislike), refits every sector in a world, and records the delay costs and who gets hired (SPEC.md, "Sensitivity tests").
- `explorer.py`, `explorer.html`: a local page for turning the knobs, grouped as the employer, the applicants, telling good from bad workers, the hiring process, the job, and model settings. Learned knobs start at the chosen world's fit; assumptions at config.py's values; sector data at data/sector_inputs.csv. Each move re-runs the real model (the same path as calibration and sensitivity) and shows the cost of each law, who gets hired, and whether each study number is still within that study's margin of error. Learned knobs are not re-tuned when an assumption moves, so the page greys out the dollar figures when that breaks study matches. Nothing is written to disk.
- `CALIBRATION_PLAIN_ENGLISH.md`: the calibration design in plain language.
- `test_flows.py`: the flows' books equal the first-year value of the same policy for every sector and regime; probability is conserved; a Monte Carlo of openings agrees; no end-of-window rescissions.
- `test_calibration.py`: bisection, unreachable and flat targets reported, each value moving its target the right way, recovering known values from their own targets, and the worlds' pairings and cross-regime targets.
- `test_explorer.py`: every config setting is a knob or listed with a reason, learned knobs follow each world's pairings, the page's numbers equal the sensitivity summary's, config is restored, and the server answers.
- `test_sensitivity.py`: the cases match the spec's ranges, config overrides are undone, and each refit runs with its override in place.
- `test_outcomes.py`: audit and definitions against hand calculations, expected directions as π_r, β_B, and κ move, and the run log.
- `test_beliefs.py`, `test_solver.py`: checks against simulated data, hand calculations, and expected directions as τ, κ, and β_B move.
- `test_reward.py`: checks reward.py against the spec's ramp table and worked example.
- `test_simulate.py`: tests for the resume signal, record rates by group, and the check result.
- `SPEC.md`: the current spec (v4), including where it departs from the PDF ("Changes from the PDF") and open Action items.
