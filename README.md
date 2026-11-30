# btb-hiring

Ban-the-box hiring model. Step 1: simulate applicants from the spec's Bayes net.

```
pip install -r requirements.txt
python3 simulate.py        # writes data/applicants.csv and prints sanity checks
```

- `config.py`: every number, with its source.
- `simulate.py`: samples group, record, quality, interview score, ASK answer, check result, offer acceptance.
- `SPEC_CHANGES.md`: where the code departs from the spec.
