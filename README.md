# btb-hiring

Ban-the-box hiring model. Step 1: simulate applicants from the spec's Bayes net.

```
pip install -r requirements.txt
python3 simulate.py        # writes data/applicants.csv and prints sanity checks
python3 -m pytest          # tests for the simulator
python3 pull_sector_inputs.py   # writes data/sector_inputs.csv (spec's sector table)
python3 reward.py          # prints each sector's daily surplus by days on the job (needs data/sector_inputs.csv)
```

- `config.py`: every number, with its source.
- `simulate.py`: samples group, record, quality, resume signal, interview score, ASK answer, check result (with record level), offer acceptance.
- `pull_sector_inputs.py`: pulls sector wages, benefit loads, hours, wage shares, quit rates, and time to fill from the BLS and BEA APIs. Needs a free BEA key (https://apps.bea.gov/API/signup/) pasted into `.bea_api_key` (git-ignored). A free BLS key (https://data.bls.gov/registrationEngine/) in `.bls_api_key` (git-ignored) is optional and raises the BLS limit from 25 to 500 requests a day.
- `reward.py`: the spec's reward in days of surplus: surplus unit s, vacancy value, ramp-up u(q, k), daily separation chance, hiring costs, employer penalties (planning only), and one-day steps for V_E and V_new used by the solver.
- `test_reward.py`: checks reward.py against the spec's ramp table and worked example.
- `test_simulate.py`: tests for the resume signal and the check result.
- `SPEC.md`: the current spec (PDF v3 with SPEC_CHANGES applied).
- `SPEC_CHANGES.md`: where the code departs from the spec.
