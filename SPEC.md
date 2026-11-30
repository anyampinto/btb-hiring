# Ban-the-Box Hiring Model: Question, Parameters, and POMDP

*Current spec.* This is "Ban-the-Box Hiring Model: Question, Parameters, and
POMDP" (version 3, Nov 29, 2026) with every change in
[SPEC_CHANGES.md](SPEC_CHANGES.md) applied. Changed items are marked
**[Change #n]**. All values used in code live in `config.py`.

A POMDP of one New Jersey employer filling one entry-level job, where the law
sets when it may ask about criminal records. Every reward term is in days of a
good worker's surplus (output minus pay), and every number below has a source,
a calibration target, or is labeled as an assumption.

---

## 1. Question and scope

**Research question.** In New Jersey, how much does delaying when an employer
may ask about criminal history cost it in lost output, and how does the delay
change who gets hired?

**Scope.** One entry-level, hourly opening at an employer covered by NJ's
Opportunity to Compete Act (15+ employees). One episode is keeping that opening
filled for H days, including refilling it when a worker quits or is fired. The
employer always follows the law: the paper measures the cost of complying, so
fines and legal costs from violating the Act (up to $1,000, $5,000, and $10,000
under N.J.S.A. 34:6B-19) are out of scope. The model is run separately for
several sectors, each with its own wage share, pay, quit rate, and job
complexity (Section 3).

**Regimes.** The law only changes when the employer may ask about a record
(ASK). A background check runs after every accepted conditional offer in all
three regimes, as in practice.

| Regime | ASK allowed | Real-world version |
|---|---|---|
| R0 Unrestricted | Any time, including on the application | NJ before March 2015; UTMB before September 2014 |
| R1 New Jersey | After the first interview | NJ Opportunity to Compete Act |
| R2 Strict | After a conditional offer | UTMB after September 2014 |

**What the paper reports**, under each regime:

| Output | Measured as |
|---|---|
| Cost of delaying ASK | Expected surplus per opening under R0 minus R1, R0 minus R2, and R1 minus R2, in days of surplus (× s for dollars) |
| Value of asking | How much knowing the ASK answer is worth at each stage, in days of surplus |
| Days to fill | Average vacant days until a hire |
| Turnover | Quits, firings, misconduct discharges (if the module is on), and refills per opening |
| Hires with a record | Share of hires at each record level |
| Group gap | Offer rate of group A ÷ group B among equally qualified applicants |
| Legal exposure | Rescissions and record-based rejections per 1,000 openings |
| Wrongful screen-outs | People with no record rejected after a false alarm, per 1,000 openings |
| Interviewer time | Interview hours per hire |

**Hypothesis.** Delaying ASK costs the employer interviews spent on people it
later rejects and restarts after rescissions. It lets more people with records
reach the offer stage unless the employer guesses by group, as Agan and Starr
found. Weiss et al. saw almost no change at UTMB when the box was removed, so a
small effect is possible.

---

## 2. The model

The employer's problem is a POMDP (S, A, O, T, Z, R, γ): it cares about the
applicant's record and quality but only sees noisy clues. There are about a
thousand visible situations for each day left in the window, so it can be
solved exactly.

### States

**Hidden.** Record level r, the most serious conviction (Weiss et al.'s
coding): none, minor misdemeanor (fine only), serious misdemeanor (jail
possible), or felony. Quality q: good or bad. Neither changes during an
episode.

**Visible.** Group g ∈ {A, B}; stage ∈ {applied, interviewed, offered,
employed}; resume signal x ∈ {1, …, 5}, seen at application; interview score
y ∈ {not yet, low, medium, high}; ASK answer u ∈ {not asked, yes, no}; check
result z ∈ {not run, clean, minor misdemeanor, serious misdemeanor, felony};
and days left in the window, t.

**Groups.** Group B is Black applicants; group A is everyone else (white,
Hispanic, Asian, and others), not only white applicants. **[Change #1]**

### Actions

| Action | Allowed at | What happens | Days |
|---|---|---|---|
| ASK | Whenever the regime allows; once | Applicant says whether they have a record | 0 |
| INTERVIEW | Applied | Score y comes back; stage becomes interviewed | t_int |
| OFFER | Interviewed | Accepted with chance a, else a new applicant; if accepted, the check runs and z comes back | t_off, plus t_chk if accepted |
| HIRE | Offered | Worker starts; stage becomes employed | 0 |
| RESCIND | Offered | Offer withdrawn; new applicant | t_new |
| REJECT | Applied or interviewed | New applicant | t_new |
| (none) | Employed | Each day the worker may quit or be fired; if so, the job is vacant again and a new applicant arrives | 1 |

**Action mask (the law).** Only ASK is restricted.

| Regime | ASK at applied | ASK at interviewed | ASK at offered |
|---|---|---|---|
| R0 | Yes | Yes | Yes |
| R1 | No | Yes | Yes |
| R2 | No | No | Yes |

### Observations and transitions

The resume signal and the interview score both depend only on quality; the
resume is the weaker clue (d_x < d). Each is drawn as below. The resume is cut
into five equal-sized groups of applicants, and the interview score at −0.5
and +0.5 into low, medium, and high:

$$x \sim \mathcal{N}(\pm d_x/2,\ 1), \qquad y \sim \mathcal{N}(\pm d/2,\ 1), \qquad + \text{ if good},\ - \text{ if bad}$$

"Five equal-sized groups" uses fixed cut points: the quintiles of the
applicant mixture of N(+d_x/2, 1) and N(−d_x/2, 1), not sample quantiles. That
keeps P(x | q) exact for the solver.

ASK returns "yes" with chance h if the applicant has a record, and never
otherwise. The check finds a real record with chance δ and reports its true
level, as real background checks do. It flags a clean applicant with chance φ,
reporting a level drawn from the applicant pool's mix: the share of each level
among record holders in the pool, both groups combined. Because RR_g applies
to every level, this is also each group's own mix. A "no" to ASK followed by a
flag gets no special lying rule: the employer treats it like any flagged case,
using its updated belief. Hidden states never change. Each day of waiting, the
applicant withdraws with chance w, which sends the employer to a new
applicant.

In the simulated data, each applicant carries a *potential* value of every
observation (resume signal, interview score, ASK answer, check result, offer
acceptance), whether or not the employer's policy ever reveals it. The "not
asked / not yet / not run" values come from the policy, not the Bayes net.

### Reward (in days of surplus)

The employer maximizes expected surplus (what workers produce minus what they
cost) from the opening over the first H days. The unit is one day of a good
worker's surplus, s dollars, so every sector's results are in comparable days
and convert to dollars by multiplying by s. Dollar costs are divided by s.

| Event | Reward (days of surplus) | Backing |
|---|---|---|
| Each day a good worker is employed | +1 | The unit |
| Each day a bad worker is employed | +σ_bad | Hunter et al. 1990 output spread; sector wage share ω |
| Each vacant day | +v (0 with no coverage) | Coworkers covered at time-and-a-half, per the FLSA |
| INTERVIEW | −c_int / s | Interviewer hours × interviewer compensation |
| OFFER, if accepted | −c_chk / s | Check price |
| HIRE | −π_r, the employer's record penalty, and −β_B for a group B hire | Calibrated to employer behavior |
| Quit or firing | Job becomes vacant; a new applicant arrives | BLS JOLTS, Minor et al., Lundquist et al. |
| Misconduct incident (optional module) | −C_mis / s, and the worker is discharged, so the job becomes vacant | Minor et al. 2018, Lundquist et al. 2018, sector loss data |
| RESCIND or REJECT | A new applicant arrives; vacant days keep accruing | — |

$$s = w\,\frac{1-\omega}{\omega}, \qquad \sigma_{bad} = \frac{perf_{bad} - \omega}{1-\omega}, \qquad v = c\left(1 - \frac{0.5\,\omega}{1-\omega}\right)$$

$$\lambda_{r,q} = \lambda_{quit}\, m_{quit}^{[r \ne none]} + \lambda_{fire}\, m_{fire,r}\, m_{bad}^{[q = bad]} + \underbrace{\lambda_{mis}\, m_{mis}^{[r \ne none]}}_{\text{optional module}}$$

ω is the wage share of output and w is a worker's daily pay including
benefits. λ is the monthly chance of a separation, so each employed day's
chance is λ/30. The cost of a vacancy is the surplus it forgoes: a good worker
earns 1 a day, and an uncovered vacant day earns 0. Two limits to watch: if ω
is above 2/3, covering at overtime loses money, so set c = 0; if ω is above
perf_bad, a bad worker loses money every day, so raise m_bad, since an
employer would fire them. Rescissions and record-based rejections stay as
counts, because nothing sources their dollar cost. γ = 1, since the window is
finite.

**The optional misconduct module.** When it is on, each employed day also
carries a chance of a misconduct incident, such as theft, which costs C_mis
and ends in discharge. Turn it on per sector when there is a sourced loss
figure. With the module on, π_r is recalibrated and means something sharper:
the penalty employers apply on top of the measured misconduct risk. Comparing
π_r with and without the module shows how much of employers' aversion to
records the misconduct data can explain.

### What the employer believes vs. what is true

The employer is a Bayesian with a possibly biased prior. Before learning
anything about an applicant, it believes group B's chance of each record level
among *applicants* (the pool after thinning by α_apply) is the true rate
multiplied by one bias parameter κ. ASK and the check are the evidence that
update this prior. The law only controls when the ASK update can happen. Under
R0 the employer can ask on the application, so the prior is replaced by
evidence almost immediately. Under R1 and R2 the update is delayed, so the
interview decision (and under R2 the offer too) rests on the biased prior
alone, and group B is screened out more often. Separately, the employer may
hold a direct group preference β_B, a penalty in days for hiring a group B
worker.

$$P_{emp}(r \mid B, \text{applied}) = \kappa\, P(r \mid B, \text{applied}) \ \text{for } r \ne none, \qquad P_{emp}(none \mid B, \text{applied}) = 1 - \kappa\, P(\text{any record} \mid B, \text{applied})$$

Even with κ = 1 the employer uses group as a clue when it cannot ask, because
true record rates differ by group (RR_g = 3). κ measures the exaggeration on
top of that. β_B is different: it applies even when the record is known, which
is what Agan and Starr's 7% gap with the box in place requires. The employer
also applies its record penalty π_r. The simulator draws applicants and
outcomes from the true rates, and the results report output both with and
without π_r and β_B, so the paper can show how much real output the
employer's beliefs and preferences give up.

Because record and quality are independent, the belief splits into two small
pieces:

$$b(r, q) = b_r(r)\, b_q(q), \quad b_r(r) \propto P_{emp}(r \mid g, \text{applied})\, P(u \mid r)\, P(z \mid r), \quad b_q(q) \propto P(q)\, P(x \mid q)\, P(y \mid q)$$

So the visible state fully determines the belief, and every situation can be
listed.

### Solving

Work backward from the offered stage, using only actions the regime's mask
allows. Each choice includes a small random factor (a logit choice with scale
τ), so employers facing the same situation do not all act alike. This lets
callback and rescission rates take any value instead of only 0% or 100%. As τ
goes to 0, it becomes the strict best choice:

$$Q(s,a) = \mathbb{E}_{b}\big[R(s,a)\big] + \sum_{s'} P_b(s' \mid s, a)\, V(s'), \qquad V(s) = \tau \log \sum_{a \in M_R(s)} e^{Q(s,a)/\tau}, \qquad P(a \mid s) = \frac{e^{Q(s,a)/\tau}}{\sum_{a' \in M_R(s)} e^{Q(s,a')/\tau}}$$

Because a quit or firing reopens the job, values depend on days left, t. Solve
by backward induction from t = 0 up to t = H: every exit (reject, rescind,
declined offer, withdrawal, quit, firing) leads to a fresh opening's value
V_new(t′) for the days left, so no guessing loop is needed. About a thousand
situations times 365 days is still small enough to solve exactly.

- **Cost of delaying ASK:** V_new(H) under R0 minus V_new(H) under R1 or R2,
  in days of surplus.
- **Value of asking** at a state: how much the best expected value rises if
  the ASK answer were known there.
- **Policy:** the best action at each visible state. The simulator runs fake
  applicants through it to produce the outputs in Section 1.

---

## 3. Parameters

Status: **Strong** = direct NJ source. **Proxy** = real source from another
setting. **Derived** = computed from a source. **Calibrated** = tuned to match
a target in Section 4. **Gap** = no source, so a range is tested.
**Assumption** or **Design** = a modeling choice.

### Sector inputs (one set per simulated sector)

| Parameter | Symbol | Where to pull it | Geography | Status |
|---|---|---|---|---|
| Wage share of output | ω | BEA Regional Data: compensation by industry (SAGDP4) ÷ GDP by industry (SAGDP2), NJ, 2025. National alternative: BEA GDP by Industry, components of value added | NJ | Proxy |
| Hourly wage of the sector's entry-level occupation | — | BLS OEWS May 2025 NJ state table, or NJDOL occupational statistics (NJ and its 7 metro areas). NJ estimates are by occupation across all industries | NJ | Strong |
| Benefit load | — | BLS ECEC Table 4: total compensation ÷ wages by industry group. Retail trade, March 2026: $26.41 ÷ $20.27 = 1.30 | National | Proxy |
| Average weekly hours | — | BLS Current Employment Statistics, average weekly hours of all employees by industry | National | Proxy |
| Pay per calendar day, including benefits | w | Hourly wage × benefit load × weekly hours ÷ 7 | — | Derived |
| Surplus per calendar day of a good worker | s | w(1 − ω)/ω | — | Derived |
| Job complexity | — | Hunter et al. 1990: low complexity gives perf_bad = 0.74, medium gives 0.59 | — | Derived |
| Monthly quit rate | λ_quit | BLS JOLTS industry tables, national or Northeast-region columns. No NJ-by-industry series exists; use NJ total nonfarm as a state check | National or Northeast | Proxy |
| Share of a vacancy's work covered by coworkers | c | None found. A parameter from 0 to 1; main runs use 0 | — | Gap |

Days are calendar days throughout, so vacant days, employed days, and the
365-day window all use the same unit. Output per worker-day is not needed,
because s comes from w and ω alone. Two cautions for ω: BEA value added
includes returns to capital, and it is an industry average rather than one
entry-level worker's contribution, so it is a rough stand-in.

**Sectors simulated.** Values pulled by `pull_sector_inputs.py` from the BLS
and BEA APIs (series codes are in the script). Wages and ω are NJ; weekly
hours, quit rates, and time to fill are national. Time to fill here is JOLTS
openings ÷ hires for 2025.

| Sector | Entry-level job | NJ median wage | Benefit load | Weekly hours | w per day | ω (NJ, 2025) | s per day | perf_bad | σ_bad | Quit rate (monthly) | Time to fill |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Retail trade | Cashiers | $16.63 | 1.31 **[Change #6]** | 29.9 | $92.72 | 0.50 | $93.32 | 0.74 | 0.48 | 2.57% | 30 days |
| Accommodation and food services | Fast food and counter workers | $16.42 | 1.24 | 25.8 | $74.91 | 0.62 | $46.71 | 0.74 | 0.32 | 4.23% | 33 days |
| Health care and social assistance | Nursing assistants | $22.52 | 1.44 | 32.8 | $151.63 | 0.78 | $42.93 | 0.74 | −0.18 | 2.02% | 59 days |

Benefit loads, all from ECEC June 2026 **[Change #6]**: retail from private
industry ($27.07 ÷ $20.71); leisure and hospitality from private industry
($21.33 ÷ $17.25); health care from civilian ($50.68 ÷ $35.26). Time to fill
is openings ÷ hires × 365/12 days.

In health care, ω (0.78) is above perf_bad, so a bad worker loses money every
day: σ_bad is negative, m_bad must be raised for this sector, and overtime
coverage also loses money, so c = 0. Part of the reason is that many health
care providers are nonprofits with little operating surplus, so the
industry's ω likely overstates the share for an entry-level aide. The health
care benefit load also includes nurses and doctors; for low-wage private
workers ECEC's load is about 1.21 (10th wage percentile, March 2026), so test
1.21 there. Say both things when reporting health care results.

In surplus days, a check costs 0.53 days in retail, 1.05 in accommodation and
food, and 1.14 in health care, and an interview costs 0.71, 1.41, and 1.54
days. Hiring costs weigh about twice as much in the two lower-surplus sectors.

### Applicant pool

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Share of applicants in group B | π_B | **0.128** **[Change #1]** | test 0.5 (the audit-study setup) | NJ Black population share, [NIH HDPulse](https://hdpulse.nimhd.nih.gov/data-portal/social/table?demo=00022&demo_options=pop_12&race=00&race_options=race_1_all&sex=0&sex_options=sexboth_1&socialtopic=070&socialtopic_options=social_6&statefips=34&statefips_options=area_states) (Census ACS). The NJ record rates are averages over NJ's real makeup, so splitting them by a 50/50 pool would give the wrong rate for each group | Proxy (adult population, not the entry-level applicant pool) |
| NJ adults with a felony | — | 7–8% (438,000–533,000 in 2010); code uses 7.5% | 6–9% | Shannon et al. 2017, Online Resource 1, Table S9 | Strong |
| NJ adults whose most serious conviction is a misdemeanor | — | About 15% (1.94 × 7.5% = 14.55%); code uses 15% | 8–23% | NJ municipal courts, July 2023–June 2024: 340,972 disorderly persons and petty disorderly persons charges vs. 175,677 indictable charges, a ratio of 1.94. Treats the charge ratio as a ratio of people. The ±50% range (8–23%) covers turning charges into people, the one-year window, and misdemeanor records clearing sooner | Derived |
| Split within misdemeanors (minor / serious) | — | 31% / 69% | ±50% | Weiss et al. Table 1 ratio, 1.9% : 4.2%. NJ court data combine both in one column | Proxy |
| Relative chance a record holder applies, by level | α_apply,r | Tuned; **1.0 at every level until calibrated** **[Change #3]** | — | Matches UTMB's offer-stage shares by level | Calibrated |
| Record rate in group B ÷ group A | RR_g | 3.0 | 2.0–4.0 | Shannon et al. 2017: 33% of Black adult men vs. about 13% of all men have a felony. This reflects differences in punishment, not behavior. Applied to all levels, since no NJ source splits misdemeanors by group | Proxy |
| Share of good workers | P(q = good) | 0.5 | 0.3–0.7 | Centered so the interview has real sorting to do | Assumption |
| Quality independent of record and group | — | Yes | test a 0.1 correlation | Supported for screened felons by Lundquist et al. 2018 (felony waivers promoted faster) | Assumption |

**Splitting the population rate by group. [Change #2]** The NJ shares above
(7.5% felony, 4.65% minor, 10.35% serious misdemeanor) are the average over
both groups. For each record level r:

$$rate_A(r) = \frac{pop(r)}{(1 - \pi_B) + \pi_B \cdot RR_g}, \qquad rate_B(r) = RR_g \cdot rate_A(r)$$

With π_B = 0.128 and RR_g = 3, group A's felony rate is about 6.0% and group
B's about 17.9%. Each level is then weighted by α_apply,r and renormalized
within each group.

**Group A and RR_g.** Shannon et al.'s 33% vs. 13% compares Black men with
*all* men, a ratio of about 2.5; Black vs. non-Black is a bit higher. RR_g =
3.0 is kept, within the 2.0–4.0 range.

NJ law uses different names. Disorderly persons offenses (up to 6 months in
jail) and petty disorderly persons offenses (up to 30 days) are
misdemeanor-level, and indictable crimes are felony-level. The court data
combine the two misdemeanor-level types in one column; "Other criminal" and
ordinance violations are left out. The main limitation is treating charges as
people: one person can carry several charges, "added" includes remanded and
transferred charges, "resolved" includes dismissals, and the data cover one
year rather than everyone ever convicted.

**Checks before calibrating.**

- Re-check the NJ cell in Shannon et al.'s Table S9 (7–8%): Larson's map puts
  the Northeast at 2–3%, though it likely measures something narrower, such as
  people currently under supervision. *Not done yet: Online Resource 1 is
  behind a Springer login.*
- α_apply is held fixed across regimes, even though the box may keep some
  record holders from applying; this is a stated limitation, tested by
  lowering record holders' applications under R0.
- Group B's any-record rate is 54% (group A 18%). About two-thirds of it is
  misdemeanors, where RR_g = 3 is applied without a source. Check against a
  source before calibrating κ.
- Once the model runs, rerun it with π_B = 0.5 and see how much the results
  move.

### ASK and the check

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Chance a record holder admits it when asked | h | 0.8 | 0.5–1.0 | 1.0 matches audit studies; 0.5 allows for hiding records | Gap |
| Chance the check finds a real conviction | δ | 0.64 | Beta(60, 34) | Lageson and Stewart 2024: 59 of 92, NJ | Strong |
| Chance the check flags someone with no record | φ | 0.03 | 0.01–0.08 | No study tested clean applicants; low end = strong identifiers, high end = name-only matching | Gap |
| Days for the check | t_chk | 4 | 3–5 | Vendor data: full reports take 3–5 business days | Proxy |

### Resume and interview

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Strength of the resume signal | d_x | Tuned; **0.31 until calibrated** (half of d) **[Change #4]** | 0 to d | Matches the 4.7% of applications that reach an interview (Ashby, tech-heavy). Fitting needs the solved policy | Calibrated |
| Number of resume groups | — | 5 | fixed | Equal-sized groups of applicants | Design |
| Interview validity | ρ | 0.30 | 0.19–0.42 | Sackett et al. 2022: unstructured 0.19, structured 0.42 | Proxy |
| Score separation, good vs. bad | d | 0.63 | 0.39–0.93 | From ρ with the formula below | Derived |

$$d = \frac{2\rho}{\sqrt{1 - \rho^2}}$$

### Time and dropouts

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Days from application to interview | t_int | 7 | 3–14 | Tuned toward SHRM's 39-day time to fill, measured from application to acceptance for the first fill only | Calibrated |
| Days from interview to offer | t_off | 3 | 1–7 | Tuned with t_int, as above | Calibrated |
| Days to find the next applicant | t_new | 2 | 1–5 | Entry-level roles get a steady flow of applicants | Assumption |
| Chance an applicant withdraws per day of waiting | w | 0.8% | 0.5–2% | Sterling 2022: 26% withdrew; spread over 39 days, about 0.8% a day | Derived |
| Chance an offer is accepted | a | **0.56 until calibrated** **[Change #5]** | 0.5–0.9 | Calibrated to UTMB's 54.2% start-work rate for offer recipients without a record (Weiss et al. 2025). Starting work requires accepting, so a ≥ 0.542; 0.56 sits just above. Ashby Q1 2026's 82% (tech-heavy vendor data) is the high end | Calibrated |

> ⚠️ **Unresolved conflict on a.** The version 3 PDF keeps a = 0.82 (Proxy,
> Ashby) and says explicitly *not* to tune it to UTMB: UTMB's 54.2% start rate
> also counts drug tests, credential checks, and other drop-off in a skilled
> health workforce, and a cancels out of the start-work ratios, so it does not
> affect π_r. SPEC_CHANGES.md #5 (and `config.py`) use 0.56 tuned to UTMB.
> This document follows SPEC_CHANGES.md; confirm which is intended.

### Hiring costs

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Cost of one interview | c_int | $66 | — | Tech-heavy vendor data: 1.05 interviewer hours (Greenhouse's 12.3 hours per hire ÷ 11.7 interviews per hire, from Ashby's 10.4% offer rate and 82% acceptance) × $43 an hour (BLS OEWS May 2025, HR specialists, New York–Newark–Jersey City) ÷ 0.685 (BLS ECEC, Northeast) | Derived |
| Price of one check | c_chk | $49 | $30–$95 | Lageson and Stewart's regulated check averaged $49.32; Checkr tiers $29.99–$94.99 | Proxy |
| Overtime premium for covering a vacancy | — | 1.5× | fixed | Fair Labor Standards Act | Strong |

### Output and retention

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Output of a bad worker ÷ a good one | perf_bad | Set by sector complexity: 0.74 low, 0.59 medium | — | Hunter, Schmidt and Judiesch 1990: output varies by 19% of the mean in low-complexity jobs, 32% in medium. Bottom ÷ top half = 0.85 ÷ 1.15 | Derived |
| Monthly quit rate, no record | λ_quit | Set by sector | 2.0–4.2% | BLS JOLTS 2025 by industry | Proxy |
| Monthly firing rate, no record | λ_fire | 0.5% | 0.5–1.0% | Lundquist et al. 2018: about 20% dismissed for poor performance in 4 years. JOLTS layoffs and discharges (about 1.0%) is an upper bound | Proxy |
| Quit multiplier, any record | m_quit | 0.84 | 0.76–0.93 | Minor, Persico and Weiss 2018, Table 5: Cox coefficient −0.178 (t = −3.47); 0.81 customer service, 0.85 sales | Proxy |
| Firing multiplier (minor / serious / felony) | m_fire,r | 1.21 / 1.21 / 0.94 | 1.18–1.24 / 1.18–1.24 / 0.89–1.00 | Lundquist et al. 2018, appendix model 1, military waivers | Proxy |
| Firing multiplier, bad worker | m_bad | 1.0 | 1.0–1.5 | No source, so no difference by default; raise it if ω > perf_bad | Assumption |
| Window | H | 365 days | 180–730 | Tested at 6 months and 2 years | Design |

### Optional: misconduct incidents

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Monthly misconduct-discharge rate, no record | λ_mis | About 0.13% | — | Lundquist et al. 2018: 5.0% of non-felony enlistees discharged for legal infractions over an average 3.2 years of service. Minor et al. 2018 report 4.5% of civilian hires (5.9% sales, 3.1% customer service); converting that to a monthly rate needs their average tenure (Table 2) | Derived |
| Misconduct multiplier, any record | m_mis | 1.31 | 95% interval 1.15–1.50; by sector, 1.36 sales and 1.17 customer service | Minor et al. 2018, Table 7: Cox coefficient 0.271 (t = 4.02) overall, 0.309 for sales, 0.160 for customer service (not significant). Lundquist et al.: 6.6% vs. 5.0% for felony waivers, a ratio of 1.32 | Proxy |
| Loss per incident, retail | C_mis | $2,180 | $1,137–$2,180 | NRF National Retail Security Survey: average internal-theft loss per investigation, 2022. Jack L. Hayes 2022: $1,137 per dishonest-employee case | Proxy |
| Loss per incident, other sectors | C_mis | Set per sector | — | Needs a sector source. Without one, an incident still costs the vacancy and the refill | Gap |

Neither study splits misconduct by record level, so one multiplier applies to
every level.

### Employer behavior

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Record penalty (minor / serious / felony), in days | π_r | Tuned | — | Matches the start-work ratios by level in Section 4 | Calibrated |
| Employer's overestimate of group B's record rate, all levels | κ | Tuned | 1.0 to tuned | Matches the rise in Agan and Starr's callback gap from 7% (R0) to 43% (R1). Doleac and Hansen 2020 held out as a check. Sensitivity: felonies only | Calibrated |
| Group preference against group B, in days | β_B | Tuned | — | Matches Agan and Starr's 7% gap under R0, where the record is known, so it cannot come from κ | Calibrated |
| Logit scale of each decision | τ | Tuned | small | Lets rates match targets smoothly; tuned with the others | Calibrated |

(d_x, also Calibrated, is listed under Resume and interview.)

---

## 4. Calibration

The model is believable only if, run under each real regime, it reproduces
these published numbers.

| Target | Value | Regime | Fits | Source |
|---|---|---|---|---|
| Offer recipients with a record | 1.9% minor misd., 4.2% serious misd., 0.6% felony | R2 | α_apply,r | Weiss et al. 2025, Table 1 |
| Start-work rate, offer recipients without a record | 54.2% (11,597 of 21,399) | R2 | baseline for the ratios below; also a **[Change #5]** | Weiss et al. 2025, Table 1 and Section 2 |
| Start-work ratio, record ÷ no record | 0.83 minor misd., 0.86 serious misd., 0.74 felony (0.79 overall) | R2 | π_r | Weiss et al. 2025, Table 7 coefficients ÷ the 54.2% baseline |
| Race gap in callbacks | 7% under R0, rising to 43% under R1 | R0, R1 | β_B, then κ | Agan and Starr 2018 |
| Applications reaching interview | 4.7% | any | d_x | Ashby Q1 2026 (tech-heavy) |
| Time to fill, application to acceptance, first fill | 39 days overall; by sector, JOLTS openings ÷ hires (Section 3) | any | t_int, t_off | SHRM 2026; BLS JOLTS |
| Callback advantage for no felony | +63% | R0 | check | Agan and Starr 2018 |
| Callback drop for a misdemeanor arrest | About −4 pts (a floor) | R0 | check | Uggen et al. 2014 |
| Hires with a record | 5.4% | R2 | check | Weiss et al. 2025, Table 1 |
| Employment of young, low-skilled Black men after BTB | −5.1% nationally, −7.4% in the Northeast | R0 → R1 | check | Doleac and Hansen 2020 |
| Change in offer recipients with a record when the box was removed | −0.5 pts, not significant (95% interval about −2.3 to +1.2) | R0 → R2 | check | Weiss et al. 2025, Table 3 |

Ratios replace Weiss's absolute drops (−9.2, −7.8, −14.2 points), because
absolute points depend on UTMB's 54.2% baseline, and the acceptance rate a
cancels out of a ratio, since it multiplies both groups' start rates.

UTMB ran its check after the offer both before and after its 2014 policy, so
Weiss et al.'s before/after comparison is close to R0 vs. R2 in this model,
with two differences. UTMB also added "job-related only" limits on rescinding
offers, and the box may have kept some record holders from applying. The model
holds π_r and α_apply fixed across regimes. Weiss Table 5 found no change in
record holders' survival after the offer (+2.0 points, not significant), which
supports one π_r; the fixed α_apply is a stated limitation. If the model
predicts a big jump in record holders reaching the offer when ASK moves, it
overstates how much the box matters.

**Fitting β_B and κ.** Callbacks are the INTERVIEW decision at the applied
stage, which now depends on the resume signal, so callback rates vary
smoothly. Under R0 with h = 1, as in Agan and Starr's experiment, the employer
knows each applicant's record, so the 7% gap there must come from β_B. Under
R1 the employer cannot ask before the interview, so the rise to 43% fits κ.
Then, without changing either, check the drop in group B hires from R0 to R1
against Doleac and Hansen's 5.1%, or 7.4% for the Northeast, which includes
NJ.

### From the NJ population to UTMB's offer stage

UTMB's offer recipients had felonies at 0.6%, far below the 7–8% of NJ adults.
Each stage multiplies the odds of having a record by how much less likely
record holders are to get through it:

$$\text{odds}(\text{offer}) = \text{odds}(\text{population}) \times \alpha_{apply} \times \rho_{screen} \times \rho_{interview}$$

1. Start from the NJ population shares in Section 3: 7–8% felony, and about
   15% misdemeanor, split 31% minor and 69% serious.
2. Thin each level by α_apply,r, the relative chance someone with that record
   applies.
3. Let the model's employer do the screening. ρ_screen and ρ_interview come
   out of its policy, which is driven by π_r, so they are not set from audit
   studies; doing both would count the same behavior twice.
4. Tune α_apply,r and π_r together so that under R2 the offer-stage shares and
   the start-work ratios match Weiss et al. That is two targets for two
   unknowns at each level.
5. Report results across the range of population shares, because the value of
   asking depends on how common records are.

### The share calculation

For each level, the filter f_r is how much less likely (in odds, compared with
no record) a record holder is to go from the NJ population to UTMB's offer
stage. It is the product the calibration must reproduce:

$$f_r = \frac{s^{offer}_r \,/\, s^{offer}_{none}}{s^{pop}_r \,/\, s^{pop}_{none}} = \alpha_{apply,r} \times \rho_{screen,r} \times \rho_{interview,r}$$

| Level | NJ population share | UTMB offer-stage share | Filter f_r | Range (felony share 7–8%) |
|---|---|---|---|---|
| None | 77.5% | 93.3% | — | — |
| Minor misdemeanor | 4.65% (15% × 31%) | 1.9% | 0.34 | 0.32–0.38 |
| Serious misdemeanor | 10.35% (15% × 69%) | 4.2% | 0.34 | 0.32–0.38 |
| Felony | 7.5% | 0.6% | 0.066 | 0.06–0.07 |

In words: getting from the NJ population to a conditional offer, someone with
a misdemeanor has about a third the odds of someone with no record, and
someone with a felony about a fifteenth. The two misdemeanor filters match by
construction, because their split comes from Weiss's own ratio. Weiss saw only
records the vendor check found, so the simulator compares these targets to the
shares its own check flags, not to true shares.

**Cross-check with the NJ ratio.** At UTMB's offer stage, misdemeanor-level
records outnumber felonies 9.8 to 1 (1,404 vs. 143 people, Weiss et al. Table
1). In NJ court data the ratio is 1.94 to 1. So between the population and the
offer, felony holders are filtered out about 5 times more than misdemeanor
holders (9.8 ÷ 1.94 = 5.1). The calibrated model reproduces this
automatically, and the paper can report how it splits between applying and
employer screening.

One caution: Weiss's education rates (9.8% high school, 5.2% college)
describe employees who already passed screening, so they cannot convert UTMB
rates into population rates.

---

## 5. Worked example

One group B applicant under R1 (NJ), in an illustrative sector with ω = 0.6
and w = $120 a day, so s = $80 and σ_bad = 0.35 (real runs use the sector
inputs). Suppose the true chance of a record is 15% and the employer believes
22.5% (κ = 1.5). The applicant has no record and is a good worker. No
coverage, so vacant days earn 0. For simplicity, the example skips the resume
signal and β_B and uses a = 0.82 (the code now uses 0.56; see [Change #5]).

1. **Applied.** ASK is not allowed yet. Belief: 22.5% record, 50% good worker.
   The employer interviews: $66, or 0.8 days of surplus, plus 7 vacant days
   that earn nothing.
2. **Interviewed, score high.** A good worker scores high 43% of the time and
   a bad one 21%, so the belief in a good worker rises to 67%.
3. **ASK, answer no.** A record holder would admit it 80% of the time, so the
   record belief drops to 5.5%.
4. **OFFER.** Accepted with chance 0.82. The check costs $49, or 0.6 days, and
   the job stays vacant 7 more days. The check is clean, so the record belief
   drops to about 2%.
5. **HIRE.** Expected daily surplus is 0.67 × 1 + 0.33 × 0.35 = 0.79. The
   worker starts with 351 days left, and at 2.5% a month (2.0% quits plus 0.5%
   firings) works about 304 of them before a first separation: about 240 days
   of surplus, plus the value of refilling the job if they leave. Net: about
   +239 days, or roughly $19,000 at s = $80, minus a small record penalty on
   the 2% chance of a record.

**What delaying ASK changes.** Under R0, a "yes" at step 1 lets the employer
reject before spending $66 and 7 vacant days on an interview. Under R2, step 3
moves after the offer, so the employer decides whether to offer while still
believing 22.5%. A group A applicant with the same score carries a lower
believed risk, so near the cutoff group B is rejected more often, which is the
Agan and Starr mechanism. And when a record first surfaces at the check, the
employer rescinds and loses the 14 days already spent.

---

## Sources

- Agan, A., and S. Starr. 2018. Ban the Box, Criminal Records, and Racial
  Discrimination: A Field Experiment. *Quarterly Journal of Economics* 133(1).
- Doleac, J., and B. Hansen. 2020. The Unintended Consequences of "Ban the
  Box": Statistical Discrimination and Employment Outcomes When Criminal
  Histories Are Hidden. *Journal of Labor Economics* 38(2).
- Hunter, J., F. Schmidt, and M. Judiesch. 1990. Individual Differences in
  Output Variability as a Function of Job Complexity. *Journal of Applied
  Psychology* 75(1).
- Lageson, S., and R. Stewart. 2024. Background-check accuracy study, New
  Jersey (replication data).
- Lundquist, J., D. Pager, and E. Strader. 2018. Does a Criminal Past Predict
  Worker Performance? *Social Forces* 96(3).
- Minor, D., N. Persico, and D. Weiss. 2018. Criminal Background and Job
  Performance. *IZA Journal of Labor Policy* 7(8).
- New Jersey Courts. Municipal court statistics, July 2023–June 2024:
  statewide report (definitions p. iii, counts p. 59) and
  municipality-by-municipality report with county tables. njcourts.gov.
- NIH HDPulse (NIMHD). New Jersey population by race, Census ACS.
  **[Change #1]**
- Sackett, P., C. Zhang, C. Berry, and F. Lievens. 2022. Revisiting
  Meta-Analytic Estimates of Validity in Personnel Selection. *Journal of
  Applied Psychology* 107(11).
- Shannon, S., et al. 2017. The Growth, Scope, and Spatial Distribution of
  People With Felony Records in the United States, 1948–2010. *Demography*
  54(5).
- Uggen, C., et al. 2014. The Edge of Stigma. *Criminology* 52(4).
- Weiss, D., W. Dawson, R. McKinley, and L. Webster. 2025. Do Ban-the-Box
  Policies Increase the Hiring of Applicants with Criminal Records? *PLOS ONE*
  20(4).
- BEA GDP by industry, components of value added (compensation share by
  industry).
- BLS Employer Costs for Employee Compensation, June 2026.
- BLS JOLTS, 2025 annual quits and separations rates by industry.
- BLS OEWS, May 2025 wages (HR specialists, New York–Newark–Jersey City;
  sector entry-level occupations for NJ).
- Fair Labor Standards Act, 29 U.S.C. §207 (overtime at 1.5× pay).
- N.J.S.A. 34:6B-11 to -19, Opportunity to Compete Act.
- SHRM 2026 benchmarks (time to fill); Ashby Q1 2026 (offer and acceptance
  rates); Greenhouse (interview hours per hire); Sterling 2022 (candidate
  withdrawal); Checkr pricing; vendor data on check turnaround; NRF National
  Retail Security Survey 2023 (fiscal 2022 internal theft); Jack L. Hayes
  International, 35th Annual Retail Theft Survey (2022); BEA Regional Data,
  SAGDP2 and SAGDP4 (2025); BLS Current Employment Statistics (weekly hours by
  industry); NJDOL occupational wage statistics; Pinpoint time-to-fill by
  industry.
