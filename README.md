# btb-hiring

Ban-the-box hiring model. Step 1: simulate applicants from the spec's Bayes net.

```
pip install -r requirements.txt
python3 simulate.py        # writes data/applicants.csv and prints sanity checks
python3 -m pytest          # all tests
python3 pull_sector_inputs.py   # writes data/sector_inputs.csv (spec's sector table)
python3 reward.py          # prints each sector's daily surplus by days on the job (needs data/sector_inputs.csv)
python3 solver.py          # solves every sector and regime for the long run; appends 365 g by sector and regime to results/solver_runs.txt
python3 calibration.py     # fits every sector's calibrated values (in parallel); writes results/calibration.json, appends results/calibration_runs.txt
python3 outcomes.py        # what happens under each policy (each sector with its fitted values when the fit is current); appends outputs and calibration numbers to results/outcome_runs.txt
```

- `config.py`: every number, with its source.
- `simulate.py`: samples group, record, quality, resume signal, interview score, ASK answer, check result (with record level), offer acceptance.
- `pull_sector_inputs.py`: pulls sector wages, benefit loads, hours, wage shares, quit rates, and time to fill from the BLS and BEA APIs. Needs a free BEA key (https://apps.bea.gov/API/signup/) pasted into `.bea_api_key` (git-ignored). A free BLS key (https://data.bls.gov/registrationEngine/) in `.bls_api_key` (git-ignored) is optional and raises the BLS limit from 25 to 500 requests a day.
- `reward.py`: the spec's reward in days of surplus: surplus unit s, vacancy value, ramp-up u(q, k), daily separation chance, hiring costs, employer penalties (planning only), and one-day steps for V_E and V_new used by the solver.
- `beliefs.py`: the employer's beliefs about record (with bias κ on group B's odds) and quality, and forecasts of the next ASK answer, check result, and interview score.
- `solver.py`: the employer plans for the long run (SPEC.md, Change #23): `solve_long_run` finds the surplus per day g with a fresh opening worth 0. Planning (the employer's view), evaluation (its policy scored with the truth), and the benchmark (unbiased, strict best choices; saved to `results/benchmark_policy.npz`, re-solved only when its inputs or code change). The days-left recursion `solve` is kept to value a fixed policy over the first year (`first_year`). Each run appends to `results/solver_runs.txt`.
- `flows.py`: pushes probability forward through the employer's policy, day by day (including the daily pile of applications), carrying hidden record and quality; counts interviews, offers, hires, rescissions, separations, vacant days, and surplus exactly (no sampling).
- `outcomes.py`: turns the flows into the spec's Section 1 outputs and Section 4 calibration numbers (with targets), runs Agan and Starr's audit, and reports the value of asking. Outputs count the first 365 days of a new opening under the long-run policy, with the long-run 365 g beside them. Each run appends to `results/outcome_runs.txt`.
- `calibration.py`: fits each sector's calibrated values (λ, d_x, a, α_apply, π_r, τ_screen, β_B, κ, t_int) to the published targets, one value at a time by bisection, in rounds; reports any target that can't be reached within its bounds (SPEC.md Section 4, "How the calibration runs").
- `CALIBRATION_PLAIN_ENGLISH.md`: the calibration design in plain language.
- `test_flows.py`: the flows' books equal the first-year value of the same policy for every sector and regime; probability is conserved; a Monte Carlo of openings agrees; no end-of-window rescissions.
- `test_calibration.py`: bisection, unreachable targets reported, each value moving its target the right way, and recovering known values from their own targets.
- `test_outcomes.py`: audit and definitions against hand calculations, expected directions as π_r, β_B, and κ move, and the run log.
- `test_beliefs.py`, `test_solver.py`: checks against simulated data, hand calculations, and expected directions as τ, κ, and β_B move.
- `test_reward.py`: checks reward.py against the spec's ramp table and worked example.
- `test_simulate.py`: tests for the resume signal, record rates by group, and the check result.
- `SPEC.md`: the current spec (v4), including where it departs from the PDF ("Changes from the PDF") and open Action items.
