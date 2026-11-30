# Changes from the spec

Places where the code departs from, or fills a gap in, "Ban-the-Box Hiring
Model: Question, Parameters, and POMDP" (Nov 29, 2026). Every value lives in
`config.py`.

| # | Parameter | Spec | Code | Why |
|---|-----------|------|------|-----|
| 1 | Share of applicants in group B (`SHARE_GROUP_B`) | 0.5 (Design: matches the audit-study setup) | 0.128 | Group B = Black. NJ Black population share, [NIH HDPulse](https://hdpulse.nimhd.nih.gov/data-portal/social/table?demo=00022&demo_options=pop_12&race=00&race_options=race_1_all&sex=0&sex_options=sexboth_1&socialtopic=070&socialtopic_options=social_6&statefips=34&statefips_options=area_states) (Census ACS). The NJ record rates are averages over NJ's real makeup, so splitting them by a 50/50 pool would give the wrong rate for each group. Status: Proxy (adult population, not the entry-level applicant pool). |
| 2 | How the population record rate is split by group | Not stated | The NJ shares (7.5% felony, 4.65% minor, 10.35% serious misdemeanor) are the average over both groups: rate_A = pop / ((1 − π_B) + π_B · RR_g), rate_B = RR_g · rate_A | Keeps the overall applicant pool at the NJ rates the spec cites. With π_B = 0.128 and RR_g = 3: group A felony ≈ 6.0%, group B ≈ 17.9%. |
| 3 | Relative chance a record holder applies (`APPLY_RATE`) | Tuned (Calibrated) | 1.0 at every level for now | Not yet calibrated, so applicants match the NJ population. Calibration (Section 4) will change these values. |
| 4 | Resume signal strength d_x (`RESUME_SEPARATION`) | Tuned (Calibrated) to the 4.7% of applications that reach an interview; range 0 to d | 0.31 for now (half of d = 0.63) | Not yet calibrated; fitting it needs the solved policy. |
| 5 | Chance an offer is accepted, a (`OFFER_ACCEPT_RATE`) | Tuned (Calibrated) to UTMB's 54.2% start-work rate for offer recipients without a record; range 0.5–0.9 | 0.56 for now | Not yet calibrated. Starting work requires accepting, so a is at least 0.542; 0.56 sits just above. Earlier code used Ashby's 0.82, which the spec calls the high end. |
| 6 | Benefit load period (`ECEC_QUARTER`) | Retail from March 2026 ($26.41 ÷ $20.27 = 1.30); leisure and hospitality and health care from June 2026 | June 2026 for every sector. Retail = $27.07 ÷ $20.71 = 1.31, so retail w = $92.72 and s = $93.32 (spec $92.42 and $93.02) | One quarter for all sectors. The spec's March retail figures can't be reproduced anyway: the BLS API's March 2026 private retail series (CMU2014120000000D / CMU2024120000000D) gives $26.64 ÷ $20.41. |

## Notes on interpretation (not changes)

- **Group A** is everyone not in group B (white, Hispanic, Asian, and others),
  not only white applicants. Shannon et al.'s 33% vs. 13% compares Black men
  with *all* men, so Black vs. non-Black is a bit higher than that ratio of
  2.5. We keep RR_g = 3.0, which is within the spec's 2.0–4.0 range.
- **Simulated data holds potential observations.** Each applicant has an
  `ask_answer`, `interview_score`, `check_result`, and `offer_accepted`
  whether or not the employer's policy ever reveals them. The spec's
  "not asked / not yet / not run" values come from the policy, not the net.
- **Misdemeanor share.** The spec gives "about 15%" (1.94 × 7.5% = 14.55%).
  We use 15%, as in the spec's share table. The tested range is 8–23%.
- **Resume groups.** "Five equal-sized groups of applicants" uses fixed cut
  points: the quintiles of the applicant mixture of N(+d_x/2, 1) and
  N(−d_x/2, 1), not sample quantiles. That keeps P(x | quality) exact for
  the solver.
- **Check result levels.** `check_result` is `clean`, `minor_misd`,
  `serious_misd`, or `felony`. A found record is reported at its true level.
  A false alarm's level is drawn from the applicant pool's mix: the share of
  each level among record holders in the pool, both groups combined. Because
  RR_g applies to every level, this is also each group's own mix.
- **Sector table.** `pull_sector_inputs.py` (named in the spec but never
  written until now) builds it from the BLS API (OEWS, CES, JOLTS, ECEC) and
  the BEA Regional API (SAGDP2, SAGDP4; needs `BEA_API_KEY`). Series codes
  are built from the codes in `config.py`. Weekly hours, quit rates, and
  openings and hires are the means of the 12 monthly 2025 values (not
  seasonally adjusted).
- **Time to fill** = openings ÷ hires × 365/12 days. Average calendar months
  (not the 30 days used for λ/30) reproduce the spec's 30, 33, and 59 days.
- Apart from change #6, every sector value matches the spec.
- **Firing rate λ_fire** (spec v4) is the national JOLTS layoffs-and-discharges
  rate, the mean of the 12 monthly 2025 values (not seasonally adjusted):
  1.05% retail, 1.10% accommodation and food, 0.70% health care. That is the
  annual Table 24 rate ÷ 12. It includes layoffs, so it is an upper bound;
  0.5% is the low sensitivity.
- **Ramp table rounding.** `reward.py` uses unrounded ω (0.498, 0.616,
  0.779), so a few cells differ from the spec's table, which uses ω rounded
  to 0.50, 0.62, 0.78: retail bad worker days 1–14 is −0.03 (spec −0.04);
  accommodation is 0.09 / −0.35 / −0.08 (spec 0.08 / −0.37 / −0.09) with a
  51-day ramp loss (spec 52); health care bad worker is −1.35 / −0.88 (spec
  −1.36 / −0.89).

## Open checks

- **Shannon et al. NJ felony share.** The spec asks for a re-check of the NJ
  cell in Table S9 (7–8%) against Larson's 2–3% before coding. Not done yet:
  Online Resource 1 is behind a Springer login.
- **Group B's record rate.** Group B's any-record rate is 54% (group A
  18%). About two-thirds of it is misdemeanors, where the spec applies
  RR_g = 3 without a source. Worth checking against a source before
  calibrating κ.
- **Applicant share sensitivity (change 1).** Once the model runs, rerun
  it with the spec's 0.5 share of applicants in group B and see how much
  the results move.
