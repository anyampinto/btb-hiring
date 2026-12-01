# btb-hiring

Ban-the-box hiring model. Step 1: simulate applicants from the spec's Bayes net.

```
pip install -r requirements.txt
python3 simulate.py        # writes data/applicants.csv and prints sanity checks
python3 -m pytest          # all tests
python3 pull_sector_inputs.py   # writes data/sector_inputs.csv (spec's sector table)
python3 reward.py          # prints each sector's daily surplus by days on the job (needs data/sector_inputs.csv)
python3 solver.py          # solves every sector and regime; appends a results table to results/solver_runs.txt
```

- `config.py`: every number, with its source.
- `simulate.py`: samples group, record, quality, resume signal, interview score, ASK answer, check result (with record level), offer acceptance.
- `pull_sector_inputs.py`: pulls sector wages, benefit loads, hours, wage shares, quit rates, and time to fill from the BLS and BEA APIs. Needs a free BEA key (https://apps.bea.gov/API/signup/) pasted into `.bea_api_key` (git-ignored). A free BLS key (https://data.bls.gov/registrationEngine/) in `.bls_api_key` (git-ignored) is optional and raises the BLS limit from 25 to 500 requests a day.
- `reward.py`: the spec's reward in days of surplus: surplus unit s, vacancy value, ramp-up u(q, k), daily separation chance, hiring costs, employer penalties (planning only), and one-day steps for V_E and V_new used by the solver.
- `beliefs.py`: the employer's beliefs about record (with bias κ on group B's odds) and quality, and forecasts of the next ASK answer, check result, and interview score.
- `solver.py`: backward induction over days left. Planning (the employer's view), evaluation (its policy scored with the truth), and the benchmark (unbiased, strict best choices; saved to `results/benchmark_policy.npz`, re-solved only when its inputs change). Each run appends to `results/solver_runs.txt`.
- `test_beliefs.py`, `test_solver.py`: checks against simulated data, hand calculations, and expected directions as τ, κ, and β_B move.
- `test_reward.py`: checks reward.py against the spec's ramp table and worked example.
- `test_simulate.py`: tests for the resume signal, record rates by group, and the check result.
- `SPEC.md`: the current spec (v4), including where it departs from the PDF ("Changes from the PDF") and open Action items.
