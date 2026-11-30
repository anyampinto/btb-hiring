# btb-hiring

Ban-the-box hiring model. Step 1: simulate applicants from the spec's Bayes net.

```
pip install -r requirements.txt
python3 simulate.py        # writes data/applicants.csv and prints sanity checks
python3 -m pytest          # tests for the simulator
```

- `config.py`: every number, with its source.
- `simulate.py`: samples group, record, quality, resume signal, interview score, ASK answer, check result (with record level), offer acceptance.
- `test_simulate.py`: tests for the resume signal and the check result.
- `SPEC_CHANGES.md`: where the code departs from the spec.
