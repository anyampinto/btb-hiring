# Changes from the spec

Places where the code departs from, or fills a gap in, "Ban-the-Box Hiring
Model: Question, Parameters, and POMDP" (Nov 29, 2026). Every value lives in
`config.py`.

| # | Parameter | Spec | Code | Why |
|---|-----------|------|------|-----|
| 1 | Share of applicants in group B (`SHARE_GROUP_B`) | 0.5 (Design: matches the audit-study setup) | 0.128 | Group B = Black. NJ Black population share, [NIH HDPulse](https://hdpulse.nimhd.nih.gov/data-portal/social/table?demo=00022&demo_options=pop_12&race=00&race_options=race_1_all&sex=0&sex_options=sexboth_1&socialtopic=070&socialtopic_options=social_6&statefips=34&statefips_options=area_states) (Census ACS). The NJ record rates are averages over NJ's real makeup, so splitting them by a 50/50 pool would give the wrong rate for each group. Status: Proxy (adult population, not the entry-level applicant pool). |
| 2 | How the population record rate is split by group | Not stated | The NJ shares (7.5% felony, 4.65% minor, 10.35% serious misdemeanor) are the average over both groups: rate_A = pop / ((1 − π_B) + π_B · RR_g), rate_B = RR_g · rate_A | Keeps the overall applicant pool at the NJ rates the spec cites. With π_B = 0.128 and RR_g = 3: group A felony ≈ 6.0%, group B ≈ 17.9%. |
| 3 | Relative chance a record holder applies (`APPLY_RATE`) | Tuned (Calibrated) | 1.0 at every level for now | Not yet calibrated, so applicants match the NJ population. Calibration (Section 4) will change these values. |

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
  We use 15%, as in the spec's share table.
