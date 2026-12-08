# Ban-the-Box Hiring Model: Question, Parameters, and POMDP

*Current spec.* This is "Ban-the-Box Hiring Model: Question, Parameters, and
POMDP" (version 4, Nov 30, 2026), with every change we have made to it
applied. Changed items are marked **[v4]** (the v4 changes below) or
**[Change #n]** (our departures from the PDF, listed in "Changes from the PDF"
at the end). All values used in code live in `config.py`. Open questions are
marked **Action item**.

A POMDP of one New Jersey employer filling one entry-level job, where the law
sets when it may ask about criminal records. Every reward term is in days of a
good worker's surplus (output minus pay), and every number below has a source,
a calibration target, or is labeled as an assumption.

**Changes in v4**

1. **[v4]** The reward is rewritten in surplus units, with a day-by-day
   ramp-up for new hires (a worker's output is below normal for their first
   weeks but their pay is not). The value of an employed worker now depends on
   days on the job. This replaces the earlier lump-sum training-cost idea.
2. **[v4]** Daily applicant withdrawal (w) is removed. The chance an offer is
   accepted, a, covers all dropout after the offer. a = 0.56.
3. **[v4]** The misconduct module is removed (λ_mis, m_mis, C_mis).
4. **[v4]** Every exit (reject, rescind, declined offer, quit, firing) leads to
   V_new, which includes the wait for the next applicant (now the daily pile
   of applications, Change #17).
5. **[v4]** V_new averages over group and the resume signal.
6. **[v4]** Firing rates come from JOLTS layoffs and discharges by sector
   (now pulled; see "Sectors simulated"); Lundquist et al.'s 0.5% is the low
   sensitivity.
7. **[v4]** A prior-conviction cost constant is deliberately *not* added yet.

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
| R0 Unrestricted | On the application or after the interview | NJ before March 2015; UTMB before September 2014 |
| R1 New Jersey | After the first interview | NJ Opportunity to Compete Act |
| R2 Strict | Never: records come only from the check after the offer **[Change #29]** | UTMB after September 2014 |

**What the paper reports**, under each regime:

| Output | Measured as |
|---|---|
| Cost of delaying ASK | Expected surplus per opening under R0 minus R1, R0 minus R2, and R1 minus R2, in days of surplus (× s for dollars): over the first year of a new opening, and per year in the long run **[Change #23]**; real (the policy scored with the truth) and as the employer perceives it (with its beliefs and tastes) **[Change #34]** |
| Value of asking | How much knowing the ASK answer is worth at each stage, in days of surplus |
| Days to fill | Average vacant days until a hire |
| Turnover | Quits, firings, and refills per opening **[v4]** |
| Ramp-up loss | Surplus lost while new hires ramp up, per opening, in days of surplus **[v4]** |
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
applicant's record and quality but only sees noisy clues. There are about
1,900 visible situations at the hiring stages, and the employer plans for
the long run (Change #23), so it can be solved exactly.

### States

**Hidden.** Record level r, the most serious conviction (Weiss et al.'s
coding): none, minor misdemeanor (fine only), serious misdemeanor (jail
possible), or felony. Quality q: good or bad. Neither changes during an
episode.

**Visible.** Group g ∈ {A, B}; stage ∈ {applied, interviewed, offered,
employed}; resume signal x ∈ {1, …, 20}, seen at application **[Change #11]**; interview score
y ∈ {not yet, low, medium, high}; ASK answer u ∈ {not asked, yes, no}; check
result z ∈ {not run, clean, minor misdemeanor, serious misdemeanor, felony};
days left in the window, t; at the applied stage, the number of applications
still waiting in today's pile, n **[Change #17]**; and, once a worker is
employed, days on the job, k. **[v4]**

**Groups.** Group B is Black applicants; group A is everyone else (white,
Hispanic, Asian, and others), not only white applicants. **[Change #1]**

### Actions

| Action | Allowed at | What happens | Days |
|---|---|---|---|
| ASK | Automatically, at the first stage the regime allows **[Change #10]**; once | Applicant says whether they have a record | 0 |
| INTERVIEW | Applied | Score y comes back; stage becomes interviewed | t_int |
| OFFER | Interviewed | Accepted with chance a, else the applicant is gone; if accepted, the check runs and z comes back | t_off, plus t_chk if accepted |
| HIRE | Offered | Worker starts; stage becomes employed, k = 1 | 0 |
| RESCIND | Offered | Offer withdrawn; the job restarts with a fresh pile of applications | 0 **[Change #17]** |
| REJECT | Applied | The employer moves to the next application in today's pile; if the pile is empty, it waits for tomorrow's | 0, or 1 if the pile is empty **[Change #17]** |
| REJECT | Interviewed | The job restarts with a fresh pile of applications | 0 **[Change #17]** |
| (none) | Employed | Each day the worker may quit or be fired; if so, the job is vacant again and the job restarts | 1 |

**Action mask (the law).** Only ASK is restricted.

| Regime | ASK at applied | ASK at interviewed | ASK at offered |
|---|---|---|---|
| R0 | Yes | Yes | Yes |
| R1 | No | Yes | Yes |
| R2 | No | No | Yes |

**Where ASK is allowed, the employer asks. [Change #10]** The answer is free
and instant, so with strict choices it is never worth less than acting
without it. (With noisy choices valued as averages, Change #21, the
employer's own value of asking can dip just below zero at some states, by
at most about 0.03 days in the fitted retail runs: knowing the record
changes which mistakes the noise makes, not what the answer says. The
employer still asks wherever the law allows.) The employer
therefore asks at the first stage its regime allows, instead of treating
"ask or not" as one more random choice (the logit below applies only to
INTERVIEW, OFFER, HIRE, REJECT, and RESCIND). The regimes still differ in
*when* the employer learns: R0 at application, R1 after the interview, R2
after the offer. This matches the employers the law changes: in Agan and
Starr's study only 36% of employers had the box before the law, and those
employers saw every applicant's answer; the rest never asked on the
application, so the law did not change them.

**No ASK at the offered stage. [Change #29] Action item (Anya decided; ask Spurti).** ASK and
the background check are separate. ASK is the employer asking the applicant
whether they have a record: the answer is instant and free. The check is a
vendor search of court records that runs after every accepted offer in every
regime, costing c_chk and t_chk days (charged in OFFER). The law in each
regime limits only *when the employer may ask*, not the check:

- **R0** (NJ before March 2015; UTMB before September 2014): the employer may
  ask on the application or after the interview.
- **R1** (NJ's Opportunity to Compete Act, N.J.S.A. 34:6B-11 to -19): no
  questions about records during the initial application process, which
  ends after the first interview. ASK is allowed at the interviewed stage.
- **R2** (UTMB after September 2014): no questions until a conditional offer
  is made. The employer never asks; it learns about a record only from the
  check.

ASK is never allowed at the offered stage, in any regime. By then the check
is about to run, so the question adds little, and R2 now means what the law
targets: no record question before the offer, the check only. R0 and R1 do
not change, since the employer always asks earlier there (ASK is forced
where allowed, Change #10).

Everyone answers truthfully (h = 1, Change #20), so a "yes" or "no" settles
the record exactly. Wherever the employer has asked (R0 and R1), the check
adds nothing to its decision (it still costs c_chk and t_chk days), so a
false alarm does not change its mind about a clean applicant there. Under
R2 the check is the only record information, so false alarms (φ) and missed
records (1 − δ) now matter: a clean applicant flagged by mistake can lose the
offer, and wrongful screen-outs under R2 are no longer near zero. h = 0.5 is a
sensitivity test (Changes #31, #42).

### Observations and transitions

The resume signal and the interview score both depend only on quality; the
resume is the weaker clue (d_x < d). Each is drawn as below. The resume is cut
into 20 equal-sized groups of applicants **[Change #11]**, and the interview
score at −0.5 and +0.5 into low, medium, and high:

$$x \sim \mathcal{N}(\pm d_x/2,\ 1), \qquad y \sim \mathcal{N}(\pm d/2,\ 1), \qquad + \text{ if good},\ - \text{ if bad}$$

"20 equal-sized groups" uses fixed cut points: the 5%, 10%, …, 95% quantiles
of the applicant mixture of N(+d_x/2, 1) and N(−d_x/2, 1), not sample
quantiles. That keeps P(x | q) exact for the solver, and gives every value of
x probability 0.05 in the applicant mixture. Twenty groups rather than five
keep the employer's rates smooth: it decides group by group, so with five
groups (20% of applicants each) callback rates and gaps jumped in big steps
as its tastes changed, which made targets such as a 7% gap hard to hit.

ASK returns "yes" with chance h if the applicant has a record, and never
otherwise. The check finds a real record with chance δ and reports its true
level, as real background checks do. It flags a clean applicant with chance φ,
reporting a level drawn from the applicant pool's mix: the share of each level
among record holders in the pool, both groups combined. Because RR_g applies
to every level, this is also each group's own mix. A "no" to ASK followed by a
flag gets no special lying rule: the employer treats it like any flagged case,
using its updated belief. Hidden states never change. **[v4]** There is no
daily dropout while an applicant waits: the only dropout is the chance 1 − a
that an offered applicant does not start, which covers withdrawals, declined
offers, and other drop-off after the offer.

In the simulated data, each applicant carries a *potential* value of every
observation (resume signal, interview score, ASK answer, check result, offer
acceptance), whether or not the employer's policy ever reveals it. The "not
asked / not yet / not run" values come from the policy, not the Bayes net.

### Reward (in days of surplus) **[v4]**

The employer maximizes expected surplus (what workers produce minus what they
cost) from the opening over the first H days. The unit is one day of a good,
fully ramped worker's surplus, s dollars, so every sector's results are in
comparable days and convert to dollars by multiplying by s. Dollar costs are
divided by s. Throughout, t is the days left, V is zero when t ≤ 0, and an
action that lasts d days also earns v for each of its vacant days, v·min(d, t).

| Event | Reward (days of surplus) | In planning | In evaluation | Backing |
|---|---|---|---|---|
| Each day a worker is employed | u(q, k), defined below | ✓ | ✓ | Hunter et al. 1990 (perf_bad); sector wage share ω; Bishop 1991 and NBER WP 2782 (ramp-up) |
| Each vacant day | +v (0 with no coverage) | ✓ | ✓ | Coworkers covered at time-and-a-half, per the FLSA |
| INTERVIEW | −c_int / s | ✓ | ✓ | Interviewer hours × interviewer compensation |
| OFFER, if accepted | −c_chk / s | ✓ | ✓ | Check price |
| HIRE | −π_r, the employer's record penalty, and −β_B for a group B hire | ✓ | ✗ | Calibrated to employer behavior |
| Quit or firing | The job becomes vacant; value V_new | ✓ | ✓ | BLS JOLTS, Minor et al., Lundquist et al. |
| REJECT, RESCIND, declined offer | Value V_new | ✓ | ✓ | — |

**The planning reward** is what the employer maximizes, including its own
tastes (π_r and β_B) and its possibly biased beliefs (κ). **The evaluation
reward** is how the paper scores what actually happens: it drops π_r and β_B
and uses the true rates. π_r and β_B are the employer's tastes, not real money,
so they appear only in planning. The gap between the two shows how much real
surplus the employer's beliefs and preferences give up.

**1. Surplus unit, vacancy, and the ramp.**

$$s = w\,\frac{1-\omega}{\omega}, \qquad v = c\left(1 - \frac{0.5\,\omega}{1-\omega}\right)$$

$$u(q,k)=\frac{\rho(k)\,\text{perf}_q-\omega}{1-\omega}, \qquad \text{perf}_{good}=1,\ \text{perf}_{bad}=perf_{bad}, \qquad \rho(k)=\begin{cases}\rho_1 & 1\le k\le 14\\ \rho_2 & 15\le k\le K\\ 1 & k>K\end{cases}$$

**2. Separations.**

$$\bar\lambda_{r,q}=\frac{1}{30}\Big(\lambda_{quit}\,m_{quit}^{[r\ne none]}+\lambda_{fire}\,m_{fire,r}\,m_{bad}^{[q=bad]}\Big)$$

**3. The value of an employed worker.** Let k⁺ = min(k + 1, K + 1), so state K + 1 means fully ramped.

$$V_E(q,r,k,t)=u(q,k)+\big(1-\bar\lambda_{r,q}\big)\,V_E(q,r,k^+,\,t-1)+\bar\lambda_{r,q}\,V_{new}(t-1)$$

**4. The value of a fresh opening: the daily pile of applications.**
**[Change #17]** Each day the job is open, a pile of N new applications is
waiting, N ~ Poisson(λ), with λ the sector's applications per day. The
employer reads them one at a time. Let W(t, n) be the value of the job on a
day with t days left when n applications are still unread:

$$W(t,0)=v\,\min(1,t)+V_{new}(t-1), \qquad W(t,n)=\sum_{g}P(g)\sum_{x=1}^{20}0.05\;V\big((g,\text{applied},x,\,n-1),\ t\big)\quad(n\ge 1)$$

$$V_{new}(t)=\sum_{N\ge 0}P(N;\lambda)\;W(t,N)$$

REJECT at the applied stage with n applications left is worth W(t, n): the
next application, the same day. With none left it waits a vacant day for
tomorrow's pile. A restart (REJECT at the interviewed stage, RESCIND, a
declined offer, a quit, or a firing) finds a fresh pile, V_new.

**Where each piece comes from.**

- **Surplus unit s.** A wage share ω = w/y means a worker's output is
  y = w/ω, so the surplus of a good, fully ramped worker is
  s = y − w = w(1 − ω)/ω. Dividing any dollar amount by s puts it in days of
  that worker's surplus. A good worker's day is therefore +1.
- **Quality and the ramp, u(q, k).** A worker of quality q on day k of the job
  produces ρ(k)·perf_q·y, but is paid w every day. Their surplus is
  ρ(k)·perf_q·y − w, and dividing by s, with y/s = 1/(1 − ω) and
  w/s = ω/(1 − ω), gives u(q, k). A fully ramped good worker earns
  (1 − ω)/(1 − ω) = 1. The ramp lowers output but not pay, so the surplus lost
  on a ramp day is (1 − ρ)·y/s = (1 − ρ)/(1 − ω). Because ρ multiplies output,
  the same ramp applies to good and bad workers.
- **Where the ramp factors come from.** In the EOPP employer survey,
  employers rated the productivity of the last worker hired on a 0–100 scale
  (100 = maximum feasible output): about 52.7 in the first two weeks, 64.6 over
  the next 11 weeks, and 81.4 at the time of the survey, when the average
  worker had been on the job a little under a year (Bishop 1991; NBER WP 2782).
  Our "good worker = 1" is a typical settled worker, who already scores about
  81, so dividing by 81.4 avoids counting that shortfall twice:
  ρ₁ = 52.7 ÷ 81.4 = 0.65 and ρ₂ = 64.6 ÷ 81.4 = 0.79. Weeks 1–2 are 14 days
  and weeks 3–12 are 70 more, so the second window ends at K = 84 days.
- **Vacant days, v.** An uncovered vacancy produces nothing and saves the wage,
  so its surplus is 0. If coworkers cover a share c of the work at time-and-a-
  half, that work keeps its output y but costs 1.5w, so its surplus is
  y − 1.5w = s − 0.5w. Dividing by s gives 1 − 0.5·ω/(1 − ω), and weighting by
  c gives v. Covering loses money when ω > 2/3.
- **Separation chance.** Quits and firings are monthly rates, so the chance on
  any employed day is the monthly rate ÷ 30. Records raise or lower each by
  the multipliers m_quit and m_fire,r; a bad worker is fired m_bad times as
  often.
- **V_E.** On each day the worker earns u(q, k). Then with chance 1 − λ̄ they
  stay (one more day on the job, one fewer day left), and with chance λ̄ they
  leave and the employer restarts at V_new. This is the only place a refill
  happens, so no separate "rehiring cost" is needed: a refill pays for itself
  through the vacant days, the new interview and check, and a new ramp.
- **V_new.** A fresh opening has a pile of Poisson(λ) applications. Each
  application has a group drawn from P(g) and a resume signal that is each of
  1–20 with chance 0.05. Reading one takes no time, so tossing an application
  costs nothing while the pile lasts; that is what lets the employer be picky,
  as real screeners are. An empty pile costs a vacant day (earning v).
  **[Change #17]** **Piles after busy days. [Change #33]** When the employer
  takes an applicant to interview, the rest of the day's pile is dropped
  (those applicants move on). Applications keep arriving while it is busy
  with that applicant, so going back to the pile after d busy days finds
  Poisson(λ × d) applications: d = t_int after REJECT at the interviewed
  stage, t_int + t_off after a declined offer, and t_int + t_off + t_chk
  after RESCIND. A fresh opening (the first, after a quit or a firing, or the
  day after an empty pile) finds one day's pile, Poisson(λ). The long-run
  solve finds g and the three restart values together (Newton's method).
  Claude's call; Anya agreed, to revisit if needed.
- **Costs.** An interview and a check cost dollars, and dividing by s converts
  them to days of surplus. The check is paid only if the offer is accepted,
  because it runs only then.

### What the employer believes vs. what is true

The employer is a Bayesian with a possibly biased prior. Before learning
anything about an applicant, it believes group B's chance of each record level
among *applicants* (the pool after thinning by α_apply) has the true odds
multiplied by one bias parameter κ. **[Change #7]** ASK and the check are the evidence that
update this prior. The law only controls when the ASK update can happen. Under
R0 the employer asks on the application (Change #10), so the prior is replaced
by evidence almost immediately. Under R1 and R2 the update is delayed, so the
interview decision (and under R2 the offer too) rests on the biased prior
alone, and group B is screened out more often. Separately, the employer may
hold a direct group preference β_B, a penalty in days for hiring a group B
worker.

$$P_{emp}(r \mid B, \text{applied}) \propto \begin{cases} \kappa\, P(r \mid B, \text{applied}) & r \ne none \\ P(none \mid B, \text{applied}) & r = none \end{cases}$$

**Odds, not rates. [Change #7]** Each record level's weight is multiplied by
κ, "no record" keeps its true weight, and the weights are rescaled to sum to 1.
This multiplies the odds of having any record (record holders per clean
applicant) by κ and keeps the true mix of record levels. The PDF scaled the
rate instead, κ · P(r | B, applied), which breaks for κ above about 1.58:
group B's any-record rate is about 63% (Change #12), so the belief would pass
100%. With odds, any κ ≥ 0 gives a valid belief (κ = 1.5: 63% → 72%; κ = 2:
77.5%). Group A's prior is unbiased. **Decided (Anya and Spurti, Nov 30,
2026):** κ multiplies the odds. A calibrated κ means "κ times the odds," not
"κ times the rate," and should be reported that way.

**A check on κ from Agan and Starr.** From their callback rates they back out
employer priors: an 87% chance that a Black applicant has a felony
conviction, versus 16% for a white applicant (their Section V.B and Online
Appendix A8). Only the odds version can reach a belief that high. Their
16% is close to group A's true any-record rate (16.5%), and a calibrated
κ should put group B's belief in that region: with group B's true 63%, a
belief of 87% needs κ ≈ 3.9. Their priors are about felonies (the only
record in their study), so this is a rough check, not a target.

Even with κ = 1 the employer uses group as a clue when it cannot ask, because
true record rates differ by group (RR_g = 6 for felonies and 3 for
misdemeanors, Change #12). κ measures the exaggeration on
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

### Solving **[v4]**

**Action values.** With d = t_off + t_chk, and expectations taken with the
employer's belief in the planning run:

$$Q(x,\text{INT},t)=-\frac{c_{int}}{s}+v\min(t_{int},t)+\sum_{y}P(y\mid x)\,V\big(x_y,\ t-t_{int}\big)$$

$$Q(x,\text{ASK},t)=\sum_{u}P(u\mid x)\,V\big(x_u,\ t\big), \qquad P(\text{yes}\mid x)=h\,\big(1-b_r(none)\big)$$

$$Q(x,\text{OFFER},t)=a\Big[-\frac{c_{chk}}{s}+v\min(d,t)+\sum_{z}P(z\mid x)\,V\big(x_z,\ t-d\big)\Big]+(1-a)\Big[v\min(t_{off},t)+V_{new}(t-t_{off})\Big]$$

$$Q(x,\text{HIRE},t)=\sum_{r,q}b_r(r\mid x)\,b_q(q\mid x)\Big[V_E(q,r,1,t)-\pi_r-\beta_B\,\mathbf 1[g=B]\Big]$$

$$Q(x,\text{REJECT},t)=Q(x,\text{RESCIND},t)=V_{new}(t)\ \text{(interviewed, offered)}, \qquad Q\big((\cdot,\text{applied},\cdot,n),\text{REJECT},t\big)=W(t,n)$$

**Choice.** Each choice except ASK includes a small random factor (a logit
choice), so employers facing the same situation do not all act alike. This
lets callback and rescission rates take any value instead of only 0% or 100%.
As the scale goes to 0, it becomes the strict best choice. There are two
scales **[Change #18]**: τ_screen for the resume screen (INTERVIEW or REJECT
at the applied stage) and τ for the later decisions (OFFER, HIRE, REJECT,
RESCIND). Reading a resume is quick and noisy, so τ_screen is calibrated to
how much a record moves callbacks in Agan and Starr's experiment (+63%,
Change #36);
rescinding an offer is deliberate, so τ stays small. Below, τ means the
scale of the decision's stage. The law acts
through M_R(x), the actions that appear in the sums. Where the regime allows
ASK and it has not been asked, M_R(x) = {ASK}: the employer asks, so
V(x, t) = Q(x, ASK, t) **[Change #10]**. Everywhere else M_R(x) holds the
stage's other actions:

$$P(a\mid x,t)=\frac{e^{Q(x,a,t)/\tau}}{\sum_{a'\in M_R(x)} e^{Q(x,a',t)/\tau}}, \qquad V(x,t)=\sum_{a\in M_R(x)} P(a\mid x,t)\,Q(x,a,t), \qquad V(x,t\le 0)=0$$

**The randomness is mistakes, not extra value. [Change #21]** A choice is
worth what the noisy choice gets on average, Σ P(a) Q(a). The usual logit
value, τ ln Σ e^{Q/τ}, counts each draw's noise as a bonus. With a pile of
free applications that bonus piles up: a screener with τ_screen around 3
valued starting over above hiring anyone, and hired no one (its own value
rose from 232 to 448 days as τ_screen went from 0.1 to 3). With the
average instead, planning and evaluation differ only in the employer's
beliefs and tastes (κ, π_r, β_B), and more noise always costs.

**Objective: the employer plans for the long run. [Change #23]** The job goes
on indefinitely, and the employer maximizes its long-run surplus per day, g.
The formulas above, with days left t, describe an employer whose world ends
after t days (V(x, t ≤ 0) = 0). That employer stops hiring once no hire can
pay back its ramp-up before the end (in health care, the last 86 days of a
365-day window), and how picky it is depends on how far ahead it looks
(retail: 2.4 interviews per hire planning one year ahead, 4.6 planning six).
So planning drops t. Values are relative to a fresh opening, which is worth
0, and every day costs g, the surplus an average day brings:

$$Q(x,\text{INT})=-\frac{c_{int}}{s}+(v-g)\,t_{int}+\sum_{y}P(y\mid x)\,V(x_y)$$

$$Q(x,\text{OFFER})=a\Big[-\frac{c_{chk}}{s}+(v-g)\,d+\sum_{z}P(z\mid x)\,V(x_z)\Big]+(1-a)\,(v-g)\,t_{off}$$

$$Q(x,\text{HIRE})=\sum_{r,q}b_r(r\mid x)\,b_q(q\mid x)\Big[V_E(q,r,1)-\pi_r-\beta_B\,\mathbf 1[g=B]\Big], \qquad Q(x,\text{REJECT})=Q(x,\text{RESCIND})=0$$

$$V_E(q,r,k)=u(q,k)-g+(1-\bar\lambda_{r,q})\,V_E(q,r,k^+), \qquad V_E(q,r,K{+}1)=\frac{u(q,K{+}1)-g}{\bar\lambda_{r,q}}$$

$$W(0)=v-g, \qquad W(n)=\sum_{g',x}P(g')\,P(x)\,V\big((\text{applied},g',x,n-1)\big), \qquad V_{new}=\sum_N P(N;\lambda)\,W(N)$$

ASK, the choice rule (P(a | x) and V(x) = Σ P(a | x) Q(x, a)), and the
regimes are as above, without t. **g is the number that makes V_new = 0**: a
fresh opening, valued with these formulas, must be worth exactly what it was
set to. For a given g every value follows in one pass (below), and V_new
falls as g rises, so g is found by bisection, to 10⁻¹² days. The long-run
surplus per opening per year is 365 g.

**What is reported: the first year. [Change #23]** Every output in Section 1
counts the first H = 365 days of a new opening, which starts empty, with the
employer following its long-run policy every day. So the employer never acts
as if the job ends. J (first year) is the surplus over those days from the
flows ("Outcomes and value of asking"); it equals the days-left recursion
above run for H days with the long-run policy held fixed. The long-run 365 g
is reported beside it. The two differ: the first year starts with an empty
job and includes the first fill and the hire's ramp-up, which pay off later.
365 g is a typical year once things have settled.

**Evaluation.** The evaluation uses the same formulas with π_r = β_B = 0 and
the true record rates (κ = 1) in every expectation, and follows the action
probabilities P(a | x) found in the planning run. That gives g^eval, the true
long-run surplus of the employer's policy, and the true first-year J^eval
(from the flows). So the biases reach the evaluation only through the
actions the employer chose. Its expectations use the truth.

**Benchmark.** A third run: planning with κ = 1, π_r = β_B = 0, and strict
best choices (τ and τ_screen → 0, the plain maximum). It gives g* and the
first-year J* by sector and regime.

- **Cost of the employer's beliefs, tastes, and randomness:** J* − J^eval.
  With the placeholders (κ = 1, π_r = β_B = 0) this gap is only the cost of
  τ's randomness.

**Action item (Anya decided; ask Spurti):** **save the benchmark policy.** The
benchmark does not depend on κ, β_B, π_r, or τ, so solve it once per sector
and regime and write its policy and J* to a file
(`results/benchmark_policy.npz`; the policy is stored as the index of the
best action at every state, the same every day, Change #23), so the optimal policy is on record and is
not recomputed for each comparison. Then re-solve only the employer's
planning and evaluation runs as κ, β_B, π_r, and τ are varied, and compare
with the saved benchmark. The file stores the other `config.py` inputs it
was solved with, and is re-made automatically when any of them change. Each
run's J* is also written into the run log (below).

**Order of computation. [Change #23]** Every exit (reject, rescind, declined
offer, quit, firing) leads to a fresh opening, worth 0, so for a given g
nothing loops back: one pass computes every value. Then g is moved until
V_new = 0. There are 1,920 hiring-stage situations (below, with the applied
stage repeated for each pile size n), plus the employed values (2 qualities ×
4 record levels × 85 tenure values), and a pass is about one day's work of
the old days-left recursion, so a solve (about 50 passes) is small. The
days-left recursion (backward induction from t = 0 up to t = H, the pile
counted down within each day **[Change #17]**) is kept for one job: valuing
a fixed policy over the first H days, which checks the flows' books.

**How `solver.py` does it.**

- **Visible states** (t is tracked separately): applied = group × resume
  group (20) × ASK answer (not asked / yes / no), 120 states; interviewed =
  also × score (low / medium / high), 360; offered = also × check result
  (clean or one of three levels, since the check has always run by then),
  1,440. Total 1,920 **[Change #11]**.
- **Pile size.** The applied stage carries n = 0, …, N_max − 1 applications
  left, where N_max is the smallest pile size with P(N ≥ N_max; λ) below
  10⁻⁹; that tail probability is added to N_max.
- **Order within a pass, for a given g** **[Change #23]**: V_E, from the
  fully ramped value (u − g) / λ̄ back to k = 1; the offered stage (HIRE uses
  V_E(k = 1), RESCIND is 0); the interviewed stage (OFFER uses the offered
  values; REJECT is 0); then W(0) = v − g and the applied stage for n = 0,
  1, … (INTERVIEW uses the interviewed values; REJECT uses W(n)), each giving
  W(n + 1); then V_new = Σ P(N) W(N). ASK takes 0 days, so within a stage the states where
  the answer is known are settled before the not-asked states. Where the
  regime allows ASK, a not-asked state takes ASK with probability 1
  (Change #10). The days-left recursion keeps its old order within each day
  t (Change #17).
- **τ = 0** means the plain maximum, with exact ties split evenly between the
  tied actions (the benchmark uses this).
- **Cost of delaying ASK** is computed from the real value of the
  employer's policy: the first-year J^eval(R0) − J^eval(R1 or R2), and beside
  it the long-run 365 (g^eval(R0) − g^eval(R1 or R2)) per year **[Change
  #23]**. **The perceived cost [Change #34]** is the same difference in the
  employer's own planning values (J^plan and g^plan: its beliefs, κ, and its
  tastes, π_r and β_B). The gap between the two is what the employer *feels*
  the law costs beyond any real loss of output. **Key assumption:** π_r and
  β_B are pure tastes, not hidden productivity: a record holder or a group B
  worker produces exactly as much as anyone else of the same quality. If
  they stood in for real costs the model leaves out (theft, legal exposure),
  part of the perceived cost would be real.
- **Runtime:** to be measured after Change #23; a solve is about 50 passes,
  each about one day's work of the old 365-day recursion.

**First results with the placeholders.** With κ = 1, π_r = β_B = 0, and τ =
0.1, every gap is a few hundredths of a day (log of Nov 30, 2026, after
Changes #10–#12). The cost of delaying ASK is zero or slightly positive in
every sector (at most 0.03 days, about $1 per opening): without penalties
the employer gets almost nothing from asking. An earlier run showed slightly
*negative* costs, because the R0 employer treated asking as one more random
choice and so skipped it about half the time; Change #10 removed that. The
benchmark (τ = 0) has J*(R0) ≥ J*(R1) ≥ J*(R2), as it must. Meaningful
results need calibrated π_r, β_B, κ, and τ.

- **Cost of delaying ASK:** J under R0 minus J under R1 or R2, in days of
  surplus.
- **Value of asking** at a state: how much the best expected value rises if
  the ASK answer were known there. Reported by `outcomes.py` (see "Outcomes
  and value of asking" below); it is a report on the solved model, not part
  of it.
- **Policy:** P(a | x, t), the chance of each action at each visible state.
  `outcomes.py` pushes probability through it to produce the outputs in
  Section 1 and the calibration numbers in Section 4.

**Run log.** Each run of `solver.py` appends to one running text file,
`results/solver_runs.txt`: a header identifying the run (date and time, and
the κ, β_B, π_r, and τ used), then a table by sector and regime of the
long-run surplus per year, 365 g (planning, evaluation, and the benchmark's
365 g*), the gap 365 (g* − g^eval), and the long-run cost of delaying ASK
**[Change #23]**; the first-year numbers are in `outcomes.py`'s log. Earlier runs are kept, so results can be
compared without scrolling the terminal.

**Run index. [Change #35]** Every run of `solver.py`, `outcomes.py`,
`calibration.py`, and `sensitivity.py` also saves its files (JSON and a
readable summary) to `results/runs/<YYYYmmdd-HHMMSS>_<type>_<label>/` and adds
a row to `results/runs/index.csv`: run id, time, type, label ("baseline", or
a sensitivity case like `admit_rate_0.5`), git commit (with "-dirty" when
tracked code has uncommitted changes), a short hash of `config.py`, and a
status ("current" for the newest run of each type and label made with
today's config, else "superseded"). Nothing is overwritten, so any earlier
result can be found again. {AI}.

### Outcomes and value of asking **[Change #16]**

`outcomes.py` turns the employer's policy into what happens: the outputs in
Section 1 and the calibration numbers in Section 4, for each sector and
regime. It computes them exactly, by pushing probability forward through the
policy, rather than by simulating applicants, so the numbers have no
sampling noise and calibration can rerun them thousands of times. A
simulation of fake applicants is kept in the tests as a cross-check.

**The flow calculation.** Think of the opening as water in pipes. Start with
probability 1 on an empty job with the whole window left, t = H, and move
forward one day at a time (t = H, H − 1, …, 1). The policy is the employer's
long-run planning policy P(a | x), the same every day **[Change #23]**, so κ, π_r, β_B, and τ shape it; everything else
in the flows uses the truth (true record rates, κ = 1). Hidden record and
quality travel with the flow, so each situation carries (r, q):

| Situation at days left t | Carries | Where its probability goes |
|---|---|---|
| Empty job (a fresh pile) **[Change #17]** | — | With chance P(N; λ), N applications are waiting today. N = 0: one vacant day, then an empty job at t − 1. N ≥ 1: the first applicant arrives at the applied stage at t with n = N − 1 left, split by P(g) P(r ∣ g) P(q) P(x ∣ q) (true rates, after α_apply) |
| Applied (u, g, x, n) | r, q | ASK: u = yes with chance h if r ≠ none, else no, same t. INTERVIEW: interviewed at t − t_int with y drawn from P(y ∣ q). REJECT: n ≥ 1, the next applicant at t with n − 1 left (split as above); n = 0, one vacant day, then an empty job at t − 1 |
| Interviewed (u, g, x, y) | r, q | ASK as above (R0, R1). OFFER: with chance a, offered at t − t_off − t_chk with z drawn from P(z ∣ r); with chance 1 − a, back to a pile of Poisson(λ (t_int + t_off)) at t − t_off. REJECT: back to a pile of Poisson(λ t_int) at t **[Change #33]** |
| Offered (u, g, x, y, z) | r, q | No ASK **[Change #29]**. HIRE: employed at t with k = 1. RESCIND: back to a pile of Poisson(λ (t_int + t_off + t_chk)) at t |
| Employed (k) | r, q | Earns u(q, k) for day t. With chance λ̄_{r,q} the job is empty at t − 1 (split into quits and firings in proportion to their rates); otherwise employed at t − 1 with k⁺ |

Probability that reaches t ≤ 0 has left the window. Within one t
**[Change #17]**: the offered and interviewed stages first, each settling
not-asked states before answered ones (ASK takes 0 days); then the empty job
(which collects that day's rejections at the interviewed stage and
rescissions) opens today's pile; then the applied stage, from the most
applications left down to none (each rejection passes to the next
application); then the employed (who include that day's hires). ASK, HIRE,
REJECT, and RESCIND stay within the same t (a rejection at the applied stage
moves to a smaller n), and every other arrow points to a smaller t, so with
this order one pass forward is enough.
Counting the probability through each arrow gives every output. Days left t
and days on the job k are as in the solver.

**Vacant days** are counted as the solver charges v: a day with no
applications left (an empty pile), the t_int wait for an interview, and the
wait after an offer (t_off + t_chk if accepted, t_off if declined), each
capped at the days left. Reading applications takes no time.

**Outputs, per opening** (one job over the H-day window; Section 1):

| Output | Computed as |
|---|---|
| Cost of delaying ASK | From the solver: J^eval(R0) − J^eval(R1 or R2), in days and dollars; the perceived cost, J^plan(R0) − J^plan(R1 or R2), beside it, and both long-run versions **[Change #34]** |
| Days to fill (first fill) | A second pass in which HIRE ends the flow: the expected days from the start of the window to the first hire, given a hire within the window, and the chance of no hire |
| Vacant days per hire | Total vacant days ÷ hires: the JOLTS openings ÷ hires comparison |
| Turnover | Quits, firings, and refills (hires after the first) per opening |
| Ramp-up loss | Surplus lost while new hires ramp up: the sum over employed days with k ≤ K of (1 − ρ(k))·perf_q / (1 − ω), in days of surplus |
| Hires with a record | Share of hires at each record level, by true record and by check result |
| Group gap | Offers per arriving applicant, group A ÷ group B, among good-quality applicants |
| Legal exposure | Rescissions, plus rejections at the applied or interviewed stage after a "yes" to ASK, per 1,000 openings |
| Wrongful screen-outs | Rescissions of applicants with no record after the check flagged them (a false alarm), per 1,000 openings |
| Interviewer time | Interview hours per hire: interviews × 1.05 hours ÷ hires (the 1.05 interviewer hours behind c_int) |

**Calibration numbers** (Section 4), each shown next to its target:

| Number | Computed as | Regime |
|---|---|---|
| Offer recipients with a record, by level | Share of accepted offers whose check reports each level. Acceptance happens before the check and does not depend on record, so this equals the share among all offer recipients | R2 |
| Start-work rate, no record | a × P(HIRE ∣ check clean): accept, then not rescinded | R2 |
| Start-work ratio, by level | P(HIRE ∣ check reports the level) ÷ P(HIRE ∣ check clean) | R2 |
| Hires with a record | Share of hires whose check flagged a record | R2 |
| Applicants per hire **[Change #19]** | Applications read ÷ hires | R1 |
| Applicant → interview **[Change #19]** | Interviews ÷ applications read (the callback rate) | R1 |
| Interview → hire **[Change #19]** | Hires ÷ interviews (a check) | R1 |
| Agan and Starr's race gap and record effect | The audit below | R0, R1 |
| Time to fill | Days to fill (first fill), and vacant days per hire for the JOLTS values | each |
| Change in group B hires | Group B hires per opening, R1 vs. R0, in percent (Doleac and Hansen check) | R0 → R1 |
| Employer's belief that a group B applicant has a record | 1 − b_r(none) for group B at the applied stage, before any evidence | — |

**The audit (Agan and Starr).** Fictitious applicants meet the same employer
policy; only their callbacks count, so they do not enter the flows. Half are
group A and half group B; within each group, half have a felony and half no
record; quality is drawn from P(q) and the resume group from P(x ∣ q); they
answer ASK truthfully, as everyone in the model does (h = 1, Change #20),
so the audit uses the same planning run as the flows. Each arrives at a day t and a place in the pile
n drawn from the real applicants' arrivals in that run's flows. Under R0 the
employer asks on the application and then chooses; under R1 it chooses
without asking. The callback chance is P(INTERVIEW) at the applied stage.
Race gap = callbacks of group A ÷ callbacks of group B − 1, each pooled over
felony and no record. Record effect = callbacks with no record ÷ callbacks
with a felony − 1, under R0, pooled over groups (target +63%).

**Value of asking.** At a not-asked state, the value of asking is
Q(ASK) − V_no-ask, where V_no-ask is the value of choosing among the stage's
other actions without the answer. It is computed whether or not the regime
allows ASK there; where the law bans it, it is what the ban costs at that
state. Two versions: the employer's view (its planning run: its beliefs,
tastes, and noisy choices) and the true value (the benchmark run: truth,
strict best choices). The employer's view includes the effect of its noise
on what it does with the answer, so it can be slightly negative at a
state (Change #21); the true value never is. Each is reported per stage as the average over the
not-asked situations the employer actually reaches, weighted by the flows,
in days of surplus. A stage the flows never reach not-asked (e.g. the
interviewed stage under R0, where the employer has already asked) shows "—".
`solver.solve` returns Q(ASK) and V_no-ask at every not-asked state for this.

**Checks that the flows are right** (`test_flows.py`; the definitions and directions in `test_outcomes.py`):

- **The books balance.** From the flows, add up each employed day's u(q, k),
  v for each vacant day, minus c_int/s per interview and c_chk/s per accepted
  offer. With π_r = β_B = 0 in the sum, this must equal J^eval from the
  days-left recursion run for H days with the long-run policy held fixed, for
  every sector and regime. The solver works backward and the flows work
  forward, so this is an independent check.
- **The long run is the limit of a long plan [Change #23].** Valuing the fixed
  long-run policy with the days-left recursion over a long horizon, the value
  added per extra day, V_new(t) − V_new(t − 1), approaches g; and the planning
  policy of a long days-left plan, far from its end, approaches the long-run
  policy.
- **No end-of-window rescissions [Change #23].** In health care, where the
  old 365-day employer rescinded every offer in its last 86 days, the
  first-year rescissions of applicants with no record and a clean check are
  near zero.
- **Nothing leaks.** Probability is conserved: on every day it is in exactly
  one situation, or has left the window.
- **The simulation agrees.** About 20,000 simulated openings, with applicants
  drawn by `simulate.simulate` and actions drawn from the policy, give
  averages within sampling error of the flows.
- **Directions.** Raising π_r raises rescissions of flagged applicants;
  raising β_B lowers group B's callbacks; with κ > 1 and π_r > 0, the audit's
  race gap is wider under R1 than R0.

**Run log.** Each run of `outcomes.py` appends to
`results/outcome_runs.txt`: a header (date and time, κ, β_B, π_r, τ), then
for each sector a table of the outputs by regime and a table of the
calibration numbers by regime next to their targets.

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
| Benefit load | — | BLS ECEC: total compensation ÷ wages by industry group, June 2026 for every sector **[Change #6]**. Retail trade: $27.07 ÷ $20.71 = 1.31 | National | Proxy |
| Average weekly hours | — | BLS Current Employment Statistics, average weekly hours of all employees by industry | National | Proxy |
| Pay per calendar day, including benefits | w | Hourly wage × benefit load × weekly hours ÷ 7 | — | Derived |
| Surplus per calendar day of a good worker | s | w(1 − ω)/ω | — | Derived |
| Job complexity | — | Hunter et al. 1990: low complexity gives perf_bad = 0.74, medium gives 0.59 | — | Derived |
| Monthly quit rate | λ_quit | BLS JOLTS industry tables (annual quits rate), national or Northeast-region columns. No NJ-by-industry series exists; use NJ total nonfarm as a state check | National or Northeast | Proxy |
| Monthly firing rate **[v4]** | λ_fire | BLS JOLTS annual Table 24, layoffs and discharges rate by industry. It includes layoffs, so it is an upper bound; Lundquist et al.'s 0.5% is the low sensitivity. **Not yet pulled** | National or Northeast | Proxy |
| Share of a vacancy's work covered by coworkers | c | None found. A parameter from 0 to 1; main runs use 0 | — | Gap |

JOLTS rates cover all workers, not only people without records. With about 8%
of workers having records, the bias in a "no record" baseline is about 1%, so
it is ignored.

Days are calendar days throughout, so vacant days, employed days, and the
365-day window all use the same unit. Output per worker-day is not needed,
because s comes from w and ω alone. Two cautions for ω: BEA value added
includes returns to capital, and it is an industry average rather than one
entry-level worker's contribution, so it is a rough stand-in.

**Sectors simulated.** Values pulled by `pull_sector_inputs.py` from the BLS
and BEA APIs (series codes are built from the codes in `config.py`). Wages and
ω are NJ; weekly hours, quit rates, firing rates, and time to fill are
national. Weekly hours, quit and firing rates, and openings and hires are the
means of the 12 monthly 2025 values (not seasonally adjusted). Time to fill
here is JOLTS openings ÷ hires for 2025, × 365/12 days: average calendar
months, which reproduce 30, 33, and 59 days. (The daily separation chance
uses the spec's λ/30 instead; the two conversions are kept separate.)

| Sector | Entry-level job | NJ median wage | Benefit load | Weekly hours | w per day | ω (NJ, 2025) | s per day | perf_bad | σ_bad | Quit rate (monthly) | Firing rate (monthly) **[v4]** | Time to fill |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Retail trade | Cashiers | $16.63 | 1.31 **[Change #6]** | 29.9 | $92.72 | 0.50 | $93.32 | 0.74 | 0.48 | 2.57% | 1.05% | 30 days |
| Accommodation and food services | Fast food and counter workers | $16.42 | 1.24 | 25.8 | $74.91 | 0.62 | $46.71 | 0.74 | 0.32 | 4.23% | 1.10% | 33 days |
| Health care and social assistance | Nursing assistants | $22.52 | 1.44 | 32.8 | $151.63 | 0.78 | $42.93 | 0.74 | −0.18 | 2.02% | 0.70% | 59 days |

σ_bad here is the fully ramped value, (perf_bad − ω)/(1 − ω), the third
column of the ramp table below. The firing rate λ_fire is the JOLTS layoffs
and discharges rate, the mean of the 12 monthly 2025 values (the annual Table
24 rate ÷ 12). It includes layoffs, so it is an upper bound on firings.

Benefit loads, all from ECEC June 2026 **[Change #6]**: retail from private
industry ($27.07 ÷ $20.71); leisure and hospitality from private industry
($21.33 ÷ $17.25); health care from civilian ($50.68 ÷ $35.26).

**Action item (Anya decided; ask Spurti):** **more sectors.** Consider adding sectors beyond these three
once the solver runs on them, as a sensitivity check (candidates: laborers in
transportation and warehousing, janitors in administrative and support
services, construction laborers). Each new sector is one entry in
`config.SECTORS` and needs an entry-level occupation, matching OEWS, CES,
JOLTS, ECEC, and BEA codes, and a job complexity (for perf_bad). Log any
added sector in "Changes from the PDF" at the end.

**Daily surplus by days on the job** **[v4]** (days of surplus, from
u(q, k) with ρ₁ = 0.65, ρ₂ = 0.79). Values are what `reward.py` gives with
unrounded ω (0.498, 0.616, 0.779); ω is shown rounded:

| Sector (ω) | Good worker: days 1–14 / 15–84 / after | Bad worker: days 1–14 / 15–84 / after | Ramp loss per hire (good worker) |
|---|---|---|---|
| Retail (0.50) | 0.30 / 0.58 / 1.00 | −0.03 / 0.17 / 0.48 | 39 days of surplus |
| Accommodation and food (0.62) | 0.09 / 0.45 / 1.00 | −0.35 / −0.08 / 0.32 | 51 days |
| Health care (0.78) | −0.59 / 0.05 / 1.00 | −1.35 / −0.88 / −0.18 | 89 days |

The ramp loss per hire is (1 − ρ₁)·14/(1 − ω) + (1 − ρ₂)·70/(1 − ω) =
19.6/(1 − ω).

In health care, ω (0.78) is above perf_bad, so a bad worker loses money every
day even when fully ramped: σ_bad is negative, so m_bad is raised to 1.5 for
this sector, the top of its 1.0–1.5 range (a placeholder with no source; other
sectors keep 1.0) **[Change #9]**, and overtime coverage also loses money, so c = 0. With the ramp, even a
good worker loses money for the first two weeks (−0.59). In accommodation and
food, a bad worker loses money until ramped. Part of the reason in health care
is that many providers are nonprofits with little operating surplus, so the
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
| Relative chance a record holder applies, by level | α_apply,r | **1.0 at every level (fixed)** **[Change #30]** | fitted to Weiss's offer shares as a sensitivity case **[Change #41]** | Applicants match NJ's population. Weiss's offer-stage shares are checks: his health-system workforce is far better educated, so far less likely to have a record, than entry-level applicants | Assumption |
| Record rate in group B ÷ group A | RR_g | **6.0 for felonies, 3.0 for misdemeanors** **[Change #12]** | felonies 1.2–6; misdemeanors 2.0–4.0; tested at NJ's low end, felony 4.0 and misdemeanors 2.0 **[Change #42]** | Felonies: Shannon et al. 2017, Table S9, NJ Black adults 23–29% vs. 7–8% overall, the same table as the 7.5% felony share. Low end 1.2: NLSY97 convictions by age 22, 18.5% Black vs. 15.7% white men (cited by Agan and Starr 2018). Misdemeanors: Shannon et al.'s 33% of Black adult men vs. about 13% of all men with a felony, since no source measures misdemeanors as a share of people. These gaps reflect differences in punishment, not behavior | Proxy |
| Share of good workers | P(q = good) | 0.5 | 0.3–0.7 | Centered so the interview has real sorting to do | Assumption |
| Quality independent of record and group | — | Yes | test a 0.1 correlation | Supported for screened felons by Lundquist et al. 2018 (felony waivers promoted faster) | Assumption |

**Splitting the population rate by group. [Change #2]** The NJ shares above
(7.5% felony, 4.65% minor, 10.35% serious misdemeanor) are the average over
both groups. For each record level r:

$$rate_A(r) = \frac{pop(r)}{(1 - \pi_B) + \pi_B \cdot RR_g(r)}, \qquad rate_B(r) = RR_g(r) \cdot rate_A(r)$$

With π_B = 0.128 and RR_g = 6 for felonies, group A's felony rate is about
4.6% and group B's about 27.4%, inside Table S9's 23–29%. With RR_g = 3 for
misdemeanors, group A's misdemeanor rate is about 11.9% and group B's 35.8%.
Any record: group A 16.5%, group B 63.3%. Each level is then weighted by
α_apply,r and renormalized within each group.

**Group A and RR_g.** Shannon et al.'s 33% vs. 13% compares Black men with
*all* men, a ratio of about 2.5; Black vs. non-Black is a bit higher. That
supports 3.0 for misdemeanors, within the 2.0–4.0 range. For felonies the
spec uses NJ's own counts (about 6; see "Checks before calibrating"). The
gap is likely much smaller among young applicants with a high school diploma
(Agan and Starr's footnote 43 and the NLSY97 figures above). The sensitivity
test uses New Jersey's own low end instead, felony 4.0 and misdemeanors 2.0
(Change #42): 1.2 comes from national NLSY97 convictions by age 22, not NJ.
Shannon et al.'s 23% for Black NJ adults against 8% overall gives about 4.

NJ law uses different names. Disorderly persons offenses (up to 6 months in
jail) and petty disorderly persons offenses (up to 30 days) are
misdemeanor-level, and indictable crimes are felony-level. The court data
combine the two misdemeanor-level types in one column; "Other criminal" and
ordinance violations are left out. The main limitation is treating charges as
people: one person can carry several charges, "added" includes remanded and
transferred charges, "resolved" includes dismissals, and the data cover one
year rather than everyone ever convicted.

**Checks before calibrating.**

- **NJ felony share: checked, matches.** Shannon et al. 2017, [Online
  Resource 1](https://static-content.springer.com/esm/art%3A10.1007%2Fs13524-017-0611-1/MediaObjects/13524_2017_611_MOESM1_ESM.pdf),
  Table S9 ("Adults with Felony Convictions 2010"), NJ row: 438,000–533,000
  adults, 7–8%. That is people currently supervised (100,000, 2%) plus people
  formerly supervised (337,000–432,000, 5–7%).
- **Larson's 2–3%: not a conflict.** It is Fig. 1 of Larson et al. 2022. It
  describes the Northeast as a region and counts only people *no longer*
  under supervision, not people currently supervised. The map prints no NJ
  number; read from its colors, NJ is about 5%, in line with Table S9's 5–7%
  formerly supervised.
- **NJ felony rate for Black adults: points to RR_g ≈ 6 for felonies.** The
  same Table S9 gives NJ's African American adults at 219,000–269,000, or
  23–29%. With the NJ average at 7–8%, the Black : non-Black felony ratio is
  about 6 (5.9–6.0 across the table's range), above the old RR_g = 3 and
  its 2.0–4.0 range, which gave group B a felony rate of 17.9%, below the
  table's 23–29%. **Decided (Spurti, Nov 30, 2026):** RR_g = 6 for felonies,
  3 for misdemeanors **[Change #12]**. In the code.
- α_apply is held fixed across regimes, even though the box may keep some
  record holders from applying; this is a stated limitation (Section 6),
  not yet tested.
- Group B's any-record rate is 63% (group A 16.5%). More than half of it
  (57%) is misdemeanors, where RR_g = 3 is applied without a source that
  measures shares of people. RR_g must be settled before κ is calibrated: κ
  is the exaggeration on top of the true gap, so a larger true gap means a
  smaller fitted κ.
- Once the model runs, rerun it with π_B = 0.5 and see how much the results
  move.

### ASK and the check

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Chance a record holder admits it when asked | h | **1.0: everyone answers truthfully** **[Change #20]** | 0.5 as a sensitivity test **[Changes #31, #42]** | Modeling lying adds little and complicates every belief (Spurti decided). 1.0 matches audit studies, including Agan and Starr's, and isolates the law's effect. No study measures how often applicants lie on the box, so h is tested, not fitted | Assumption |
| Chance the check finds a real conviction | δ | 0.64 | Beta(60, 34) | Lageson and Stewart 2024: 59 of 92, NJ | Strong |
| Chance the check flags someone with no record | φ | 0.03 | 0.01–0.05 **[Change #14]** **[Change #40]** | No study tested clean applicants; low end = strong identifiers, high end = name-only matching. Capped at 0.05 because Weiss et al. found 6.7% of offer recipients flagged in total: at φ above about 0.067, false alarms alone would exceed that (see Section 4). Lageson and Stewart 2024 (the source of δ) show that check errors are common among people with records: 60% of their NJ participants had a charge on a private report that was missing from the state record, and 32% had such a conviction, rising with the size of a person's own record. Everyone in that study had a record, so it cannot measure φ: a clean applicant can only be flagged by a mismatch with someone else, while "orphan" charges also include real out-of-state, municipal and sealed records. Extrapolating their rate to zero charges (0.13–0.21) leaves the data and contradicts Weiss's 6.7%. Tested at 0.05, the most Weiss's 6.7% allows (Change #42) | Gap |
| Days for the check | t_chk | 4 | 3–5 | Vendor data: full reports take 3–5 business days | Proxy |

### Resume and interview

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Strength of the resume signal | d_x | Tuned by sector; **0.31 until calibrated** (half of d) **[Change #4]** | 0 to d | Matches Agan and Starr's callback rate, 14.7% in NJ: the model's applicants are qualified applications **[Change #22]**. Fitting needs the solved policy | Calibrated |
| Number of resume groups | — | 20 **[Change #11]** | fixed | Equal-sized groups of applicants, 5% each, so rates move smoothly | Design |
| Interview validity | ρ | 0.30 | 0.19–0.42 | Sackett et al. 2022: unstructured 0.19, structured 0.42 | Proxy |
| Score separation, good vs. bad | d | 0.63 | 0.39–0.93 | From ρ with the formula below | Derived |

$$d = \frac{2\rho}{\sqrt{1 - \rho^2}}$$

### Time and offer acceptance **[v4]**

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Days from application to interview | t_int | **3 (fixed)** **[Change #32]** **[Change #39]** | 3–14 | t_int, t_off, and λ all move time to fill, which cannot tell them apart; λ now takes it (each sector's JOLTS vacant days per hire), and t_int is fixed. 3 is the fast end: home-care benchmarks put the interview within about 2–4 days of applying (Augusta, Q1 2026, via Home Health Care News), while CareerPlug's restaurant data put first contact at 3.5–6.5 days (2023–2024 data), so the interview itself is likely 5–7 days in food services and retail. No source found supports 14. Tested at 7 (Sensitivity tests, Change #42). SHRM's 39-day first fill is a check | Assumption |
| Days from interview to offer | t_off | 3 (fixed) **[Change #19]** | 1–7 | t_int and t_off both only add waiting time, so the time-to-fill targets cannot tell them apart; t_off stays at 3 and t_int is fitted | Assumption |
| Qualified applications per day while the job is open | λ | Tuned by sector; **0.5 until calibrated** (about the old one applicant every 2 days) **[Change #17]** | 0.2–40 | Matches each sector's JOLTS time to fill (vacant days per hire: 30, 33, 59 days) **[Change #32]**. Qualified applicants per hire (retail 17.4, restaurant and food service 27.2, health care 26.2; Change #22) is now a check | Calibrated |
| Chance an offered applicant starts | a | **0.56 until calibrated** **[Change #5]** | 0.5–0.9 | Calibrated to UTMB's 54.2% start-work rate for offer recipients without a record (Weiss et al. 2025). Starting work requires accepting, so a ≥ 0.542; 0.56 sits just above. With daily withdrawal removed, a covers all drop-off after the offer. Ashby Q1 2026's 82% (tech-heavy vendor data) is the high-end sensitivity | Calibrated |

**Random t_new: settled by the daily pile (Change #17).** The fixed 2-day
wait for the next applicant is replaced by a pile of Poisson(λ) applications
each day, λ fitted by sector. The wait for the next application is now
random: zero while the pile lasts, a vacant day when it is empty.

**CareerPlug's restaurant numbers disagree within the report:** its summary
tables give 2.4% applicant → interview and 25% interview → hire (166
applicants per hire, consistent: 1 ÷ (0.024 × 0.25) ≈ 167); its restaurant
page gives 2.6% and 41%. The spec uses the summary tables, whose three
numbers agree with each other in every sector.

**The model's applicants are qualified applications. [Change #22]**
CareerPlug counts every application, including obviously unqualified ones
(wrong place, no experience, unfinished forms), which is why its interview
rates (1.7–2.7%) are far below Agan and Starr's callback rate (14.7% in NJ)
for fictitious applicants who were all qualified. In the model every
applicant is a real candidate (half of them good workers), and no employer
reads 153 real candidates per hire: with CareerPlug's raw numbers as targets
the model topped out near 54 applicants per hire and a 4.5% interview rate
even at λ = 40 and d_x = d. So the model's applicants are the qualified
ones: the interview rate is fitted to Agan and Starr's 14.7%, and applicants
per hire are checked against 1 ÷ (14.7% × CareerPlug's interview → hire)
(fitted until Change #32), which is not affected by unqualified applications. The two sources then imply that about
88% (retail), 84% (restaurant and food service), and 82% (health care) of
CareerPlug's applications are unqualified.

### Hiring costs

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Cost of one interview | c_int | $66 | — | Tech-heavy vendor data: 1.05 interviewer hours (Greenhouse's 12.3 hours per hire ÷ 11.7 interviews per hire, from Ashby's 10.4% offer rate and 82% acceptance) × $43 an hour (BLS OEWS May 2025, HR specialists, New York–Newark–Jersey City) ÷ 0.685 (BLS ECEC, Northeast) | Derived |
| Price of one check | c_chk | $49 | $30–$95 | Lageson and Stewart's regulated check averaged $49.32; Checkr tiers $29.99–$94.99 | Proxy |
| Overtime premium for covering a vacancy | — | 1.5× | fixed | Fair Labor Standards Act | Strong |

There is no separate training cost: the cost of a new hire's low early output
is the ramp in the next table.

### Output, ramp-up, and retention **[v4]**

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Output of a bad worker ÷ a good one | perf_bad | Set by sector complexity: 0.74 low, 0.59 medium | — | Hunter, Schmidt and Judiesch 1990: output varies by 19% of the mean in low-complexity jobs, 32% in medium. Bottom ÷ top half = 0.85 ÷ 1.15 | Derived |
| Output of a new hire, days 1–14, relative to a settled worker | ρ₁ | 0.65 | 0.53–0.80 | EOPP employer survey: 52.7 on a 0–100 scale in the first two weeks (Bishop 1991; NBER WP 2782), ÷ 81.4, the rating at the time of the survey. The raw 0.53 is the low end | Derived |
| Output of a new hire, days 15 to K | ρ₂ | 0.79 | 0.65–0.90 | Same survey: 64.6 over weeks 3–12, ÷ 81.4. The raw 0.65 is the low end | Derived |
| Last ramp day | K | 84 | 42–340 | The end of the survey's second window (weeks 3–12). Training needs shrink quickly in low-skill jobs, so output steps to full after K. The survey shows 81 only after about 11 months, so this understates the ramp; test K = 340 with a straight line from ρ₂ to 1 | Design |
| Monthly quit rate, no record | λ_quit | Set by sector | 2.0–4.2% | BLS JOLTS 2025 by industry | Proxy |
| Monthly firing rate, no record | λ_fire | Set by sector; 0.5% is the low sensitivity | 0.5% up to the JOLTS rate | JOLTS annual Table 24 (layoffs and discharges); Lundquist et al. 2018: about 20% dismissed for poor performance in 4 years | Proxy |
| Quit multiplier, any record | m_quit | 0.84 | 0.76–0.93 | Minor, Persico and Weiss 2018, Table 5: Cox coefficient −0.178 (t = −3.47); 0.81 customer service, 0.85 sales | Proxy |
| Firing multiplier (minor / serious / felony) | m_fire,r | 1.21 / 1.21 / 0.94 | 1.18–1.24 / 1.18–1.24 / 0.89–1.00 | Lundquist et al. 2018, appendix model 1, military waivers | Proxy |
| Firing multiplier, bad worker | m_bad | 1.0; **1.5 in health care** **[Change #9]** | 1.0–1.5 | No source, so no difference by default; raised to the top of the range where ω > perf_bad (health care) | Assumption |
| Window | H | 365 days: the days every output counts, the first year of a new opening; the employer itself plans for the long run **[Change #23]** | 180–730 | Tested at 6 months and 2 years | Design |

**Why divide by 81.4.** The survey's 0–100 scale is measured against the
*maximum feasible* output, which nobody reaches: even settled workers score
about 81. Our "good worker = 1" is a typical settled worker, and ω already
reflects that worker's output. Using the raw 52.7 and 64.6 would count the
19-point shortfall twice.

### Employer behavior

| Parameter | Symbol | Value | Range | Source | Status |
|---|---|---|---|---|---|
| Record penalty (minor / serious / felony), in days | π_r | Tuned; **0 until calibrated** **[Change #8]** | — | Matches the start-work ratios by level in Section 4 | Calibrated |
| Employer's overestimate of group B's record rate, all levels | κ | Tuned; **1.0 until calibrated** (no bias; multiplies the odds, **[Change #7]**) **[Change #8]** | 1.0 to tuned | Matches the rise in Agan and Starr's callback gap from 7% (R0) to 43% (R1). Doleac and Hansen 2020 held out as a check. Sensitivity: felonies only | Calibrated |
| Group preference against group B, in days | β_B | Tuned; **0 until calibrated** **[Change #8]** | — | Matches Agan and Starr's 7% gap under R0, where the record is known, so it cannot come from κ | Calibrated |
| Logit scale of the later decisions (OFFER, HIRE, REJECT, RESCIND) | τ | 0.1 days (fixed) **[Change #8]** **[Change #18]** | 0.05–0.5 | Below the smallest cost (a check is 0.53 days in retail), so these deliberate choices are nearly strict but still smooth. Larger values cause random rescissions of clean applicants, which the start-work rate rules out | Assumption |
| How much managers' dislike varies at the cancel-or-keep choice after the check **[Change #26]** | σ | 0.2 | 0.1–0.4 | No study measures it. Each manager's dislike is m times the employer's, m logistic around 1 with scale σ, so P(keep) is a logit with scale σ × the dislike at stake in that state (never below τ). A clean check after a "no" has no dislike at stake, so those choices are unchanged; the benchmark (τ = 0) has no spread | Assumption |
| Logit scale of the resume screen (INTERVIEW or REJECT at the applied stage) | τ_screen | Tuned by sector; **0.1 days until calibrated** **[Change #18]** **[Change #36]** | 0.05–300 days | Matches Agan and Starr's record effect: applicants without a felony get 63% more callbacks (R0, box employers). With τ_screen = 0.1 a strict screener almost never calls back a known felon (the record effect came out between +205% and billions of percent). Fitted only in the joint polish, from three starts (Change #37) | Calibrated |

(d_x, also Calibrated, is listed under Resume and interview.)

**One set of tastes per sector. [Change #15]** π_r, β_B, and κ (and the other
Calibrated values: λ, d_x, a, and τ_screen) are fit separately in each
sector, each against the same published targets (time to fill uses each
sector's own JOLTS value). Differences between sectors then come from each
sector's economics (wages, ω, quit and firing rates), not from different
targets. This assumes the published behavior holds in every sector: Weiss et
al. studied one health system, and Agan and Starr studied retail and
restaurant chains. **Decided (Spurti, Nov 30, 2026).**

**Placeholders until calibration. [Change #8]** κ = 1.0, τ = 0.1 days, and
π_r = β_B = 0 are stand-ins so the solver can run before Section 4's
calibration. With κ = 1 the planning and evaluation runs use the same
beliefs, which makes the first solver runs easy to check. Replace all four
with calibrated values, one set per sector. **Agreed (Nov 30, 2026).**

---

## 4. Calibration

The model is believable only if, run under each real regime, it reproduces
these published numbers.

| Target | Value | Regime | Fits | Source |
|---|---|---|---|---|
| Offer recipients with a record | 1.9% minor misd., 4.2% serious misd., 0.6% felony | R2 | check **[Change #30]** (α_apply = 1) | Weiss et al. 2025, Table 1 |
| Start-work rate, offer recipients without a record | 54.2% (11,597 of 21,399) | R2 | baseline for the ratios below; also a **[Change #5]** | Weiss et al. 2025, Table 1 and Section 2 |
| Start-work ratio, record ÷ no record | 0.83 minor misd., 0.86 serious misd., 0.74 felony (0.81 any record) | R2 | π_r | Weiss et al. 2025, Table 7: −9.16, −7.77, −14.15 points (−10.51 any record) ÷ the 54.2% baseline. 95% intervals: 0.76–0.91, 0.79–0.92, 0.58–0.90, so the felony target gets less weight. (The raw Table 1 ratios are 0.79, 0.82, 0.62, and 0.79 for any record; the regression ratios control for hiring manager and timing, which the model does not have) |
| Race gap in callbacks | 7% under R0, rising to 43% under R1 | R0, R1 | β_B, then κ | Agan and Starr 2018: white callbacks ÷ Black callbacks − 1, at employers that had the box and removed it (balanced sample). See "Fitting β_B and κ" |
| Qualified applicants per hire **[Change #22]** | Retail 17.4, restaurant and food service 27.2, health care 26.2 | R1 | check **[Change #32]** | 1 ÷ (Agan and Starr's 14.7% × CareerPlug's interview → hire). CareerPlug 2025 Recruiting Metrics Report (2024 data, 60,000+ small businesses; health care clients largely home health) |
| Applicant → interview **[Change #22]** | 14.7% in every sector (11.7% overall, NJ and NYC, as a sensitivity) | R1 | d_x | Agan and Starr 2018, Section III.A: callbacks for qualified fictitious applicants at entry-level retail and restaurant chains |
| Interview → hire | Retail 39%, restaurant and food service 25%, health care 26% | R1 | matched by construction with the two rows above | CareerPlug 2025 (counted per interview, so unqualified applications do not affect it) |
| CareerPlug's raw funnel **[Change #22]** | Applicants per hire 153, 166, 139; applicant → interview 1.7%, 2.4%, 2.7% | — | not fitted; gives the implied unqualified share, 1 − (CareerPlug's interview rate ÷ 14.7%): 88%, 84%, 82% | CareerPlug 2025 (counts every application, including unqualified ones) |
| Time to fill, by sector **[Change #19]** | JOLTS openings ÷ hires: retail 30, accommodation and food 33, health care 59 days (Section 3), compared with vacant days per hire | R1 | λ **[Change #32]** (solved with d_x) | BLS JOLTS |
| Time to fill, application to acceptance, first fill | 39 days overall | any | check | SHRM 2026 |
| Callback advantage for no felony | +63% (5.2 points over 8.2%) | R0 | τ_screen **[Change #36]** | Agan and Starr 2018, box employers before the law |
| Employer's belief that an applicant has a record | About 87% for group B vs. 16% for group A | R1 | check on κ | Agan and Starr 2018, Section V.B (priors about felonies, backed out of their callback rates; a rough comparison) |
| Callback drop for a misdemeanor arrest | About −4 pts (a floor) | R0 | check | Uggen et al. 2014 |
| Hires with a record | 5.4% | R2 | check | Weiss et al. 2025, Table 1 |
| Employment of young, low-skilled Black men after BTB | −5.1% nationally, −7.4% in the Northeast; as group B hires per opening, −7% and about −10% (their footnote 35: 7% fewer hires ≈ 5% lower employment) | R0 → R1 | check **[Change #32]**: a measured effect of the law, the question itself | Doleac and Hansen 2020 |
| Change in offer recipients with a record when the box was removed | −0.53 pts, not significant (95% interval −2.27 to +1.21) | R0 → R2 | check (the point estimate) **[Change #32]** | Weiss et al. 2025, Table 3 |
| Cost of replacing a worker **[v4]** | Median about 16% of annual pay for jobs under $30,000 (20% under $50,000) | any | check | Boushey and Glynn 2012 (31 case studies). Compare with the model's cost per separation: ramp loss + vacant days + interviews + check, as a share of annual pay. Most case studies leave out lost productivity, so treat it as a rough range |

Ratios replace Weiss's absolute drops (−9.2, −7.8, −14.2 points), because
absolute points depend on UTMB's 54.2% baseline, and the acceptance rate a
cancels out of a ratio, since it multiplies both groups' start rates.

**Declines vs. rescissions.** Weiss et al. cannot tell a declined offer from a
rescinded one: their data show only who later started work, and they note
that non-acceptance is "a major reason" offer recipients do not start. The
model assumes everyone declines at the same rate 1 − a, record or not (the
decline happens before the check, so the employer does not know the record
yet). Only the *extra* shortfall for record holders is the employer
rescinding. For felonies: 40.0% start vs. 54.2%, so the employer rescinds
about 26% of accepted felony offers (1 − 0.74), not 60%. If record holders in
fact decline more often, π_r comes out too large; test this by letting
record holders accept at 0.9 × a.

**Weiss's employer is not an entry-level employer.** It is a whole health
system, including doctors and nurses; about half its employees have a
bachelor's degree or more, and record rates fall with education (9.8% of
high school graduates vs. 5.2% of college graduates). Entry-level applicants
probably carry records more often, so the offer-stage shares may be low for
this model.

**False alarms and the offer shares.** Weiss saw records the vendor check flagged:
6.7% of offer recipients in total. The model's flagged share is δp + φ(1 − p),
where p is the true share with a record. At φ = 0.03 that gives p ≈ 6.1%,
and about 4 in 10 flagged records are false alarms, which matters for
reading the offer-share checks (α_apply is no longer fitted, Change #30). At φ above about 0.067 the target cannot be met at all,
hence φ's range of 0.01–0.05 (Change #14).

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
stage, which depends on the resume signal; with 20 resume groups (Change #11)
callback rates vary smoothly. Agan and Starr's gap is white callbacks ÷
Black callbacks − 1 among employers that had the box before the law and
removed it (7% before, 43% after; 0.8 points over a Black base of 10.7%,
then 4.4 points over 10.4%). Their fictitious applicants were all young men
(21–22), half Black and half white, half with a felony (nonviolent property
or drug) and half with none, and otherwise matched. The model's version:
equal numbers of group A and B applicants, half with a felony and half with
none, the same resume groups, and h = 1. Under R0 the employer asks on the
application (Change #10) and knows each record, so the 7% gap must come from
β_B. Under R1 it cannot ask before the interview, so the rise to 43% fits κ.
Their "after" period pools NJ (R1) and NYC (no questions until a conditional
offer, so R2), but at the callback stage R1 and R2 look the same, since
neither allows ASK at application. Fit π_r first: with no record penalty the
employer barely cares about records, so κ has almost no effect. Then,
without changing either, check the drop in group B hires from R0 to R1
against Doleac and Hansen's 5.1%, or 7.4% for the Northeast, which includes
NJ. In the same R0 audit, τ_screen fits the record effect (+63%): how much
less often a known felon is called back (Changes #18, #36).

### How the calibration runs **[Change #19]**

`calibration.py` fits each sector separately (Change #15), against the same
published targets (time to fill and the CareerPlug funnel use each sector's
own values). Each Calibrated value is paired with the one target it moves
most, and the direction it moves it:

| Value | Target | Run | Raising the value |
|---|---|---|---|
| λ, qualified applications per day | Vacant days per hire vs. the sector's JOLTS time to fill **[Change #32]** | R1 | lowers it (solved together with d_x) |
| d_x, resume strength | Applicant → interview (14.7%) | R1 | lowers it |
| a, offer acceptance | Start-work rate, no record (54.2%) | R2 | raises it |
| π_r, one per level | Start-work ratio at that level | R2 | lowers it |
| β_B | Race gap under R0 (7%) | R0 audit (h = 1) | raises it |
| κ | Race gap under R1 (43%) | R1 audit (h = 1) | raises it |
| τ_screen **[Change #36]** | Record effect (+63%) | R0 audit (h = 1) | lowers it; fitted only in the joint polish (Change #37) |

Nine values, nine targets, in each sector. Fixed, not fitted: t_int = 3 and
t_off = 3 (Change #32), α_apply = 1 (Change #30), h = 1, τ = 0.1, φ = 0.03,
σ = 0.2, and every Strong, Proxy, Derived, Gap, or Assumption value in
Section 3. The R1 runs stand for "today": NJ's law. Action item (Anya decided; ask Spurti): the choice of
targets and checks (Change #32).

**The search.** Bisection, one value at a time, on its own target, holding
the others at their current values; then the next value; and around again
until every target is met (or found unreachable) or 10 rounds have passed;
if the rounds run out first, the round with the fewest open targets is kept
(ties go to the later round), not simply the last. λ and d_x move the same
two targets, so they are solved together: for each λ tried, d_x is bisected
to hit applicant → interview, and λ is bisected to hit vacant days per hire.
τ_screen is held at its starting value during the rounds (Change #37).
A target counts as met within 1% of its value or an absolute tolerance
(0.02 points for offer shares; 0.2 points for the start-work rate; 0.005 for
start-work ratios; 0.5 points for race gaps; 1 point for the record effect;
1 applicant per hire; 0.05 points for applicant → interview; 0.02 points for
Weiss's offer change; 0.2 points for the change in group B hires; 0.5 vacant
days per hire). Bounds: λ 0.2–40 a day; d_x 0 to d; a 0.542–1; π_r 0–300
days; β_B 0–100 days; κ 0.05–50; τ_screen 0.05–300 days. κ may fall below 1, which would mean employers *under*-state
group B's record rate relative to RR_g; that is reported, not forced up,
and contradicts Agan and Starr's backed-out priors.

**The joint polish. [Change #27]** If a target is still
missed after the rounds, the continuous values are solved together
(Levenberg-Marquardt, each residual in tolerances, a 1% finite-difference
step, at most 16 Jacobians a pass; 8 until Change #37). A value left at a bound with its own target
missed is frozen there only if it cannot reach that target on its own (an
out-of-reach target can drag other values to their bounds too); then the rest
are solved again, up to three passes. The polished fit is kept only if it
meets more targets than the rounds did. One value at a time can loop when the
values move each other's targets more than their own; with the cliffs smoothed
(Change #26) the joint solve settles it. Retail's audit fit looped for 10
rounds at 3 of 13 targets met.

**τ_screen and the polish from several starts. [Change #37]** τ_screen moves
nearly every target at once: a noisier screen shrinks both race gaps, raises
the callback rate toward a coin flip, and changes who reaches the offer. In
health care, raising it from 0.1 to 1 day cut the R1 race gap from 43% to 21%
and raised the callback rate from 14.6% to 25%. Fitted one value at a time it
undid the other values every round, so the rounds circled (health care
swung between 0 and 2 of 9 targets met for 10 rounds) and left the polish a
poor start. So the rounds fit the other eight values with τ_screen held, and
then the joint polish frees all nine, once from each start in
`CALIBRATION_POLISH_STARTS` (τ_screen 0.5, 1, and 2 days, around the
0.67–0.98 the first fits found; the first run used 0.3, 1, and 3). The
starts run in parallel processes (`CALIBRATION_START_WORKERS`). With 16
Jacobians a pass (8 left the start at 2 short), all three of health care's
starts meet all 9 targets at the same values (τ_screen 0.668–0.670, κ
1.088–1.099, d_x 0.288). A trial point where the long-run solve does not
settle measures as NaN, so the polish refuses that step, and a start that
fails outright is recorded and the others kept. The solution that
meets the most targets is kept (ties go to the smaller summed squared gap, in
tolerances), and every start's solution is saved and logged. **The starts
double as a test of uniqueness:** if they land on the same values, the fit is
pinned down; if they land on different values that meet the targets equally
well, the results are reported for each. In the first run, health care's
starts at 0.3 and 1 met all 9 targets with the same values to three digits
(τ_screen 0.670, κ 1.09); the start at 3 stalled at τ_screen's lower bound,
meeting none, which is a failed search, not a second solution. In retail
only the start at 3 succeeded (7 of 9; the two misses, time to fill and the
callback rate, were close), and the others stalled near τ_screen 0.2–0.4:
starting the other values from retail's old fit (λ at its cap of 40) left
the search no room. So the next fits start each sector from its best fit so
far, with τ_screen's three starts around it.

**A saved fit skips the rounds. [Change #38]** When a sector starts from a
saved fit (a start that gives all nine values), the rounds are skipped and
the joint polish runs straight from it, from the saved τ_screen as well as
the three usual starts (`CALIBRATION_SKIP_ROUNDS_FROM_SAVED`; False runs
the rounds anyway). The one-at-a-time rounds can walk off a point where the
values fit together: started from retail's 7-of-9 fit, the rounds moved it
and the polish then reached only 4 of 9, while polishing straight from that
fit reached 7 of 9 from two starts. A sector without a full saved fit (a new
sector, or a fit from scratch) still runs the rounds first. The results
record `rounds: 0` for a fit that skipped them.

**Food services has no exact fit.** Its best fits each meet 8 of 9 targets
but give up a different one: time to fill (30.6 days against 33.0), the
callback rate (about 19.6% against 14.7%), or the serious-misdemeanor
start-work ratio (1.00 against 0.86). Their values differ moderately (κ
1.57–1.75, τ_screen 0.74–0.95, felony penalty 32–42 days), and three starts
stall at the same 6-of-9 point. The policy results barely move across them
(R2's real first-year cost −$26 to −$38 per opening; group B hires −8% to
−11% under R1 and −28% to −30% under R2), so the conclusions hold even
though the values are only pinned to a range. The reported fit (the clean
run of Change #38) gives up time to fill: two of its four starts meet 8 of 9
at the same values (τ_screen 0.74, κ 1.69); the starts at 0.5 and 2 stall
at 4 and 6 of 9.

**Retail has no exact fit either.** In the clean run (Change #38) the start
at τ_screen 0.5 met 8 of 9 (τ_screen 1.11, κ 2.07, λ 8.1), missing only time
to fill (28.5 days against 29.8); the saved start and the start at 1 met 7
of 9 at nearby values (τ_screen 0.98–0.99, κ 2.04–2.05, λ 5.2–5.4), also
missing the callback rate (about 15.0% against 14.7%, inside Agan and
Starr's error); the start at 2 stalled at 5 of 9 (λ at its cap of 40). d_x
sits at its upper bound in all of them, so time to fill and the callback
rate trade against λ along a ridge. The policy results agree within about
10% (R2's real first-year cost $456–501 per opening, long run −$64 to −$70
a year; group B hires −15% to −16% under R1 and +9% to +11% under R2).
Before Change #38, retail's rounds moved it away from its best fit and every
start then stalled (best 4 of 9). Action item (Anya decided; ask Spurti).

**A target that cannot be met** within the bounds leaves its value at the
nearest bound and is reported as unreachable, with how far off it is. No
target is traded against another. The log's "at bound" marks a value pinned
at a bound with its target not met; a met value can sit on a bound (retail's
a = 0.542 does).

**Judging a fit against the studies' margins of error. [Change #25]** The
search aims each target within the tolerance above, but those tolerances are
far tighter than the studies' own uncertainty, so "missed" said little about
whether a fit disagrees with the data. Each fit is now also judged against the
study's margin of error: within 2 standard errors where the study reports one
(or its sample size gives one), otherwise within the tolerance. This only
judges a fit and never changes one; the errors are left out of the fit's
fingerprint.

| Target | Tolerance | Study's SE | Where the SE comes from |
|---|---|---|---|
| Start-work ratio, minor / serious / felony | 0.008 | 0.044 / 0.030 / 0.077 | Weiss Table 1, binomial: about 22,900 offers, 436 / 963 / 138 at each level |
| Offer share, minor / serious / felony | 0.0002–0.0004 | 0.0009 / 0.0013 / 0.0005 | Weiss Table 1, binomial |
| Start-work rate, no record | 0.0054 | 0.0034 | Weiss Table 1, 11,597 of 21,399 |
| Record effect | 0.01 | 0.146 | Agan and Starr Table III, col. 2: 5.2 (SE 1.2) points over 8.2% |
| Race gap, R1 / R0 | 0.005 | 0.125 / 0.131 | Table IV, col. 2: 4.4 (1.3) points over 10.4%; R0 uses the Box × White SE (1.4) over 10.7%, an approximation |
| Change in group B hires | 0.002 | 0.031 | Doleac and Hansen Table 2: −3.4 (1.49) points, scaled to the −7% target |
| Weiss's offer change | 0.0002 | 0.0089 | Weiss Table 3 |
| Applicant → interview | 0.0015 | 0.0044 | Agan and Starr: 14.7% of 6,401 NJ applications, binomial (ignores clustering, so if anything too small) |
| Applicants per hire, vacant days | as above | none | no published error, so judged by the tolerance |

In the PR #11 fits (before Change #28), re-judged this way, the main fits miss only time to fill (every sector),
retail's callback rate and its R0 race gap (just outside), and, in the two
`hiring_max` fits that did not settle, the minor-misdemeanor offer share. Of
the 72 sensitivity refits, leaving aside those same unreachable numbers, 9
are outside some study's margin, against 29 that missed a target by more than
3 tolerances. All 9 miss the serious-misdemeanor start-work ratio, about 3 to
3.7 standard errors low. The cost ranges are the same with the other 20
refits included.

**Why the search swings.** With τ = 0.1 the decision to rescind after a flagged
check is nearly all or nothing, so each start-work ratio is a cliff in its
penalty: flat, then a drop of about 50 tolerances within a day or two of π_r,
then flat again. Meeting Weiss puts π_r on the cliff's edge, where small moves
in other values tip it over. Bisection handles a cliff; a joint, gradient-based
solve misreads it (tried on the six worst refits: two settled, three stalled).
Weiss's numbers are averages over many hiring managers, so Change #26 lets the
dislike vary across managers at that choice (σ, in "Employer behavior"). With
σ = 0.2 the start-work ratio slides smoothly with π_r: across a sweep of π_r
in 4-day steps, no step moves it by more than 0.44 standard errors for
retail's felonies (1.3 for food's serious misdemeanors), where before it jumped
about 50 tolerances within a day or two.

**Speed.** Each step solves only the run its target needs (no benchmark or
value of asking). A solve takes about two seconds. The rounds take a few
minutes a sector; each polish start takes from a few minutes (health care) to
much longer (about 50 minutes for one food services start, where each solve
is slower). The three sectors run in parallel, and so do the three starts
within each sector.

**Results.** `results/calibration.json` holds, for each sector, the fitted
values, each target with the value reached, any misses, each polish start's
solution (Change #37), each check beside its published value, the date, and
a fingerprint of the inputs it was fitted with (a fit made with other inputs
is reported as stale). The fingerprint covers `config.py`, the model code,
and the *fitted* targets; a check's published value never changes a fit, so
it is left out. Each run is also saved to the run index (Change #35). Each run also appends a readable table to
`results/calibration_runs.txt`. `outcomes.py` runs each sector with its
fitted values when the file is current; `solver.py`'s run log keeps the
`config.py` placeholders (the outcome log carries the delay costs).

**Checks after fitting [Change #32]** (computed with the fitted values,
reported beside the published numbers, never fitted): Doleac and Hansen's
change in group B hires from R0 to R1 (−7%; Northeast −10%); Weiss's
−0.53-point change in offer recipients with a record from R0 to R2; Weiss's
offer shares by level (1.9%, 4.2%, 0.6%) and hires with a record (5.4%);
qualified applicants per hire (17.4, 27.2, 26.2); SHRM's 39-day first fill;
and the employer's belief that a group B applicant has a record against Agan
and Starr's 87%. Doleac and Hansen's and Weiss's changes are measured effects
of the law itself, the model's question, so fitting them would build the
answer in. The offer shares are checks because Weiss's workforce is far less
likely to have records than NJ's entry-level applicants (Change #30), so the
model's shares should come out higher.

**Reading Weiss's offer change.** Weiss et al. found no detectable change in
offer recipients with a record when UTMB removed the box (−0.53 points, 95%
interval −2.27 to +1.21). The model predicts a rise of several points from R0
to R2 (5–8 points in the first fits). Not matching it is expected, for two
reasons. The settings differ: one Texas health system with a well-educated
workforce that rarely has records, against NJ's entry-level applicants across
three sectors. And the model can only raise offers to record holders when the
early question goes, because earlier record information is only ever used to
screen them out; it assumes employers act on every box answer, and it leaves
out record holders who do not apply while the box is there. Weiss's null
result could mean real employers acted on the box much less than the model
assumes. So the comparison is a rough check, not a test. Box attention, fixed
at a few values and refit, is a later sensitivity (not among the six tests,
Change #42) that would test the
"acts on every answer" assumption (it cannot be fitted alongside τ_screen,
since both would take the +63%).

**Tests** (`test_calibration.py`): a recovery test (pick values, compute the
targets they produce on a short window, fit, and get the values back); an
unreachable target is reported, not hidden; each value moves its target
in the direction above; the pairing table matches this section; no check is
also a target; and the polish runs from every start, keeps the best, and
leaves τ_screen alone during the rounds.

### Box attention removed; one calibration **[Changes #28, #32, #36]**

Changes #24 and #25 added box attention ω (the chance a record answer asked
before the offer is acted on) and two calibration worlds (`audit`, fitted to
Agan and Starr, and `hiring_max`, fitted to the top of Weiss's interval).
Both are gone. Action item (Anya decided; ask Spurti).

- **Box attention (Change #28).** ω had no study behind it: it existed to let
  felony applicants get some callbacks while the screen stayed strict. With
  it gone, the +63% record effect needs another mechanism, and τ_screen
  takes it again (Change #36): screeners are imperfect, so some applicants
  with a felony still get called back even when the box is read. Unlike ω,
  τ_screen softens everything on the resume, not only the record.
- **One calibration world (Change #32).** `hiring_max` fitted κ to Doleac and
  Hansen's −7% and ω to Weiss's offer change. Those are the measured effects
  of the law, so they are now checks. There is one fit, in
  `results/calibration.json`; `results/calibration_hiring_max.json` and the
  world-specific sensitivity files are no longer made.
- **What the first fit without τ_screen showed (Dec 6, 2026).** With
  τ_screen = 0.1 every sector met its targets, but the checks failed: κ came
  out below 1 in every sector (0.13–0.60: the employer *under*-states group
  B's records, against Agan and Starr's 87%), and the record effect came out
  +205% (health care) to billions of percent (retail, food), meaning people
  with a felony were almost never called back with the box on the form.
  Fitting τ_screen to the +63% fixed both in health care (κ = 1.09, record
  effect 63%).

### Sensitivity tests **[Changes #24, #31, #39, #40, #41, #42, #43, #44, #45]**

`sensitivity.py` makes one change at a time, refits health care and food
services (starting from the current fit; Change #45), and records the delay costs (first year and long run,
R1 and R2 vs. R0), hires with a true record, the change in group B hires, and
which targets the refit met. There is one calibration world (Change #32).
Since Change #42 there are six tests, seven refits per sector (τ_screen fixed
at both ends is one test). Each case is saved to the run index as
`<setting>_<end>` (Change #35).

**Health care and food services only (Change #45).** The refits run in the
two sectors whose polish starts agree at the base fit (`SENSITIVITY_SECTORS`):
all four of health care's starts reach the same 9-of-9 fit, and two of food
services' reach the same 8-of-9 fit. Retail's best fit (8 of 9) is not
reproduced by a second start (two others meet 7 of 9 at λ 5.3 against 8.1),
so a change in a retail refit could not be told apart from landing on another
near-fit. Retail's base results are reported as a range across its near-fits
(Section 4) but not stress-tested. Each sector is fitted on its own, so
leaving retail out changes nothing in the other two.

**Refit settings (Change #45).** Every refit's joint polish starts from the
saved τ_screen and from it times 0.7 and 1.4 (`SENSITIVITY_START_FACTORS`):
τ_screen is searched on a log scale, so the starts sit evenly around each
sector's own fit (Change #42 used 0.5 and 1.0 in every sector). λ is capped
at 20 in a refit (`SENSITIVITY_MAX_APPLICANTS_PER_DAY`; 40 in the
calibration): the best fits are 1.3–8.1, and far starts stall at the cap,
where solves are slowest. Each row reports how many polish starts agree with
the best one (as many targets met, every value within 1% of its search range,
`SENSITIVITY_AGREE_TOLERANCE`); a food services case whose starts do not
agree is flagged rather than trusted.

**Progress and timing (Change #45).** Every fit, in the calibration and in
the refits, keeps its best values so far in a file under `results/progress/`
(`calibration/<sector>.json`, `sensitivity/<case>/<sector>.json`), rewritten
after every round and polish start and marked `"final": true` at the end
(written to a temporary file, then renamed, so a stopped run never leaves a
broken file). `python3 sensitivity.py` also rewrites
`results/sensitivity_partial.json` with the rows so far after every task.
The calibration's results record each fit's seconds and each polish start's;
each sensitivity row records the task's seconds, the fit's, each start's,
and the machine (platform, cores, polish start processes), since the same fit
takes very different times on a laptop, Sherlock or Modal. On Modal the
progress files live in the container and are lost with it; the finished rows
are kept (Change #44).

**Second tries (Change #43).** A refit that goes straight to the polish from
the base fit can get stuck when the case moves the fit far. So a refit that
meets fewer targets than the base fit did (counting the case's own extra or
dropped targets) is run again: the rounds first, starting from the current
fit, then the polish from the current fit's τ_screen and the starts around it
(Change #45). Of the two tries, the one meeting more targets is kept (the first
on a tie), and both counts are reported. The fixed-τ_screen cases run the
rounds already, so they get no second try. Second tries run only through
`modal_sensitivity.py --retry`; `python3 sensitivity.py` runs one try per
refit.

**Running on Modal (Change #44).** `modal_sensitivity.py` runs every task in
its own Modal container: 3 cores (one per polish start), 4 GiB, the same
numpy and pandas (2.3.1) as the laptop, one math thread per process, and a
4-hour limit per task. Each container checks the saved fit's fingerprint
itself. Run detached (`modal run --detach`), each container also stores its
row in a Modal Dict, so a stopped laptop loses nothing:

    modal run --detach modal_sensitivity.py            # every task
    modal run --detach modal_sensitivity.py --resume   # tasks with no row, or an error row
    modal run --detach modal_sensitivity.py --retry    # the second tries (Change #43)
    modal run modal_sensitivity.py --collect           # every row; the better of two tries
    python3 sensitivity.py --rows results/sensitivity_modal_rows.json   # save as main() does

A task that hits the 4-hour limit returns no row and is reported as not
finished. A container Modal takes back (preemption) restarts its task from
the start. `python3 sensitivity.py` still runs everything on the laptop, in a
process pool.

| Test | Value tested | Note |
|---|---|---|
| α_apply matched to Weiss **[Change #41]** | α_apply,r fitted at each level to Weiss's R2 offer shares (1.9% minor misd., 4.2% serious misd., 0.6% felony) | The base sets α_apply = 1, so applicants match NJ's population, and the record checks miss. This case fits α_apply,r to Weiss's offer shares (the pairing used before Change #30): first α_apply alone with the rest at the current fit, then everything together from there. It asks whether the results hold if applicants look like Weiss's health-system pool. The fit is in `calibration.py`'s optional pairings, outside SPEC, so the default fit and the saved fit's fingerprint are unchanged |
| τ_screen fixed, not fitted **[Change #39]** | 0.67 and 1.11 | The lowest (health care) and highest (retail) sector fits, so the pair brackets all three. τ_screen is held at the case's value in every sector and the other eight values are refit with the plain rounds (no polish starts); the +63% record effect becomes a check, reported as "record effect R0". Tests whether the results depend on fitting τ_screen |
| Days from application to interview t_int **[Change #39]** | 7 | 3, the fast end, is the base. 7 is about what CareerPlug's restaurant data suggest for food services and retail. A longer wait makes each interview use more of the opening's days, so employers can afford fewer and should be less picky; λ refits to keep time to fill |
| False-alarm rate φ **[Change #40]** | 0.05 | 0.03 is the base; 0.05 is the most Weiss's 6.7% flagged allows. φ matters most under R2, where the check is the only record information, and in the h < 1 case: a higher φ means more wrongful screen-outs |
| Truthful answers h **[Change #31]** | 0.5 | No data anchors it; 1.0 (everyone truthful) is the base. Below 1, a "no" no longer settles the record, so the check matters again under R0 and R1 |
| Group B ÷ group A record rate RR_g **[Change #12]** | felony 4.0, misdemeanors 2.0 | The low end of what New Jersey's numbers allow. Shannon et al.'s 23% for Black NJ adults vs. 8% overall gives a felony ratio of about 4 (29% vs. 7% gives about 7.7; 6.0 is the base). Misdemeanors 2.0 is the low end of their range (3.0 is the base) |

Every case also reports the R0 record effect, so a case that moves the
screen's strictness shows it. Results: `results/sensitivity.json` and a
readable table appended to `results/sensitivity_runs.txt`.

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

## 5. Worked example **[v4]**

One group B applicant under R1 (NJ), in an illustrative sector with ω = 0.6
and w = $120 a day, so s = $80. With the ramp (ρ₁ = 0.65, ρ₂ = 0.79, K = 84), a
good worker's daily surplus is 0.125 in days 1–14, 0.475 in days 15–84, and 1
after; a bad worker's (perf_bad = 0.74) is −0.30, −0.04, and 0.35. Suppose the
true chance of a record is 15% and the employer believes about 21% (κ = 1.5
on the odds: 0.176 × 1.5 = 0.265 → 20.9%) **[Change #7]**. The
applicant has no record and is a good worker. No coverage, so vacant days earn
0. For simplicity, the example skips the resume signal and β_B and follows the
path where the offer is accepted (the code uses a = 0.56 for that chance).

1. **Applied.** ASK is not allowed yet. Belief: 21% record, 50% good worker.
   The employer interviews: $66, or 0.8 days of surplus, plus 7 vacant days
   that earn nothing.
2. **Interviewed, score high.** A good worker scores high 43% of the time and
   a bad one 21%, so the belief in a good worker rises to 67%.
3. **ASK, answer no.** Everyone answers truthfully (h = 1), so the record
   belief drops to 0. **[Change #20]**
4. **OFFER, accepted.** The check costs $49, or 0.6 days, and the job stays
   vacant 7 more days (3 for the offer, 4 for the check). The check is clean,
   which tells the employer nothing new.
5. **HIRE.** The worker starts with 351 days left (365 − 7 − 7). At 2.5% a
   month (2.0% quits plus 0.5% firings), they last about 305 of those days
   before a first separation: about 14 days in the first ramp period, 67 in the
   second, and 223 once ramped. A good worker earns about 0.125 × 14 +
   0.475 × 67 + 1 × 223 ≈ 257 days of surplus over that stretch, and a bad
   worker about −0.30 × 14 − 0.04 × 67 + 0.35 × 223 ≈ 71. With 67% good, the
   expected total is 0.67 × 257 + 0.33 × 71 ≈ 195 days, plus the value of
   refilling the job after they leave. Net of the interview (0.8) and the check
   (0.6): about **+194 days, or roughly $15,500** at s = $80, with no record
   penalty, since the record is known to be clean. (Without the ramp, the
   same hire would net about +239 days.)

**What delaying ASK changes.** Under R0, a "yes" at step 1 lets the employer
reject before spending $66 and 7 vacant days on an interview. Under R2, step 3
moves after the offer, so the employer decides whether to offer while still
believing 21%. A group A applicant with the same score carries a lower
believed risk, so near the cutoff group B is rejected more often, which is the
Agan and Starr mechanism. And when a record first surfaces at the check, the
employer rescinds and loses the 14 days already spent.

---

## 6. Limitations **[Change #39]**

What the model leaves out or assumes without data, and where each is tested.

**Hiring process**
- **The rest of the pile is dropped at an interview (Change #33).** Real
  employers often interview several people from one batch. Dropping the rest
  makes each interview costlier (it gives up the other applicants), which may
  make employers pickier at the resume stage. It is partly offset because
  applications keep arriving while the employer is busy (a pile of λ × d after
  d busy days). Keeping the remaining pile would mean carrying its size through
  the interviewed and offered states. Not tested.
- **Days to interview t_int is fixed at 3, the fast end (Changes #32, #39).**
  Time to fill cannot separate t_int, t_off and λ, so one has to be fixed. The
  evidence suggests about 2–4 days in home care and 5–7 in food services and
  retail (Section 3). t_int sets how many interviews an opening can afford, so
  it changes the λ the fit needs and how picky employers can be. Tested at 7
  (Change #42).
- **One employer, one opening at a time.** Applicants an employer rejects do
  not go elsewhere in the model, and other employers' policies do not change
  who applies. The law is applied to this employer alone.

**Applicants**
- **α_apply is fixed across regimes (Change #30).** The box may keep some
  record holders from applying, which the model leaves out; Weiss's survival
  result after the offer supports one π_r, not one α_apply. Its level is
  tested by matching Weiss's offer shares (Change #41); a change across
  regimes is not tested.
- **Everyone answers ASK truthfully, h = 1 (Change #31).** No data anchors
  it. Tested at h = 0.5 (Change #42).
- **The check's errors on clean applicants are unmeasured (Change #40).**
  φ = 0.03 is bounded by Weiss's 6.7% flagged but not measured; Lageson and
  Stewart studied only people with records. Tested at 0.05, the most Weiss's
  6.7% allows (Change #42).
- **The check never makes a record look worse than it is.** A real record
  is found with chance δ and reported at its true level. Lageson and Stewart
  found private reports carrying charges missing from the state record, so a
  misdemeanor could show up alongside, or as, a felony. The model leaves this
  out, which may understate the check's harm to people with minor records.
  Not tested.
- **Charges stand in for people** in the NJ record shares (Section 3,
  Applicant pool): one person can carry several charges, and the court data
  cover one year.

**Employers**
- **π_r and β_B are pure tastes (the key assumption, Change #34).** The real
  delay cost leaves them out and the perceived cost includes them, so the
  gap between the two rests on this assumption.
- **τ_screen is fitted to a single audit number (Change #36),** Agan and
  Starr's +63% record effect. It also moves the callback rate and both race
  gaps. Tested by fixing it at 0.67 and 1.11 and treating the +63% as a check.
- **Box attention was removed (Change #28):** no study measured it.

**Targets and fit**
- **Targets are borrowed across sectors.** The race gaps, the record effect
  and the callback rate come from Agan and Starr's NJ and NYC audit of
  entry-level jobs, and the start-work ratios from Weiss's one Texas health
  system. All three sectors use them, so the sectors differ mainly through
  their own wages, turnover and time to fill.
- **Food services and retail have no exact fit.** Each meets 8 of 9 targets
  and misses time to fill (30.6 days against 33.0; 28.5 against 29.8), with
  d_x at its upper bound in retail. Their policy results barely move across
  the near-fits (Section 4).
- **Checks the model misses.** Weiss's offer change: the model gives +5 to +8
  points for record holders reaching the offer, R0 → R2, against −0.5 (partly
  structural, since UTMB also limited rescinding offers). Weiss's offer
  shares come out about twice the published ones (expected: UTMB's applicants
  are not NJ's population). Health care needs about 53–55 applicants per hire
  against CareerPlug's 26. The employer's belief that a group B applicant has
  a record comes out at 65–78% against the 87% used to set κ.

## Changes from the PDF

Places where this spec departs from, or fills a gap in, the PDF version. They
are marked **[Change #n]** above. Log future changes here.

| # | Parameter | PDF | Now | Why |
|---|-----------|-----|-----|-----|
| 1 | Share of applicants in group B, π_B (`SHARE_GROUP_B`) | 0.5 (matches the audit-study setup) | 0.128 | Group B = Black. NJ Black population share, NIH HDPulse (Census ACS). The NJ record rates are averages over NJ's real makeup, so splitting them by a 50/50 pool would give the wrong rate for each group. Proxy (adult population, not the entry-level applicant pool). |
| 2 | How the population record rate is split by group | Not stated | rate_A(r) = pop(r) / ((1 − π_B) + π_B · RR_g(r)), rate_B(r) = RR_g(r) · rate_A(r) | Keeps the overall applicant pool at the NJ rates cited, level by level. With π_B = 0.128 and RR_g = 6 for felonies (Change #12): group A felony ≈ 4.6%, group B ≈ 27.4%. |
| 3 | Relative chance a record holder applies, α_apply (`APPLY_RATE`) | Calibrated | 1.0 at every level for now | Not yet calibrated, so applicants match the NJ population. **Superseded by #30** (fixed at 1; Weiss's shares are checks). |
| 4 | Resume signal strength, d_x (`RESUME_SEPARATION`) | Calibrated to the 4.7% of applications that reach an interview; range 0 to d | 0.31 for now (half of d = 0.63) | Not yet calibrated; fitting it needs the solved policy. The target is now Agan and Starr's 14.7% NJ callback rate (Change #13). |
| 5 | Chance an offer is accepted, a (`OFFER_ACCEPT_RATE`) | Calibrated to UTMB's 54.2% start-work rate; range 0.5–0.9 | 0.56 for now | Starting work requires accepting, so a ≥ 0.542; 0.56 sits just above. Earlier code used Ashby's 0.82, the high end. |
| 6 | Benefit load period (`ECEC_QUARTER`) | Retail from March 2026 ($26.41 ÷ $20.27 = 1.30); the others from June 2026 | June 2026 for every sector. Retail = $27.07 ÷ $20.71 = 1.31, so w = $92.72 and s = $93.32 (PDF $92.42 and $93.02) | One quarter for all sectors. The PDF's March retail figures can't be reproduced: the BLS API's March 2026 private retail series gives $26.64 ÷ $20.41. |
| 7 | Employer's bias κ: what it multiplies | The rate: P_emp(r ∣ B) = κ · P(r ∣ B) for r ≠ none | The odds: each record level's weight × κ, then rescaled | The rate version gives beliefs above 100% once κ > 1 / (group B's any-record rate): 1 / 0.633 ≈ 1.58 with Change #12's ratios, which calibration to Agan and Starr's 7% → 43% gap could need (their backed-out employer prior for Black applicants is 87%). The odds version is valid for any κ and keeps the true mix of levels. Worked example: 22.5% → 21%, 5.5% → 5.0%. Decided (Anya and Spurti, Nov 30, 2026). |
| 8 | Employer behavior: κ, τ, π_r, β_B | Calibrated, no starting values | κ = 1.0, τ = 0.1 days, π_r = β_B = 0 until calibrated | Placeholders so the solver can run before calibration, which needs the solver. κ = 1 is no bias, the bottom of its range. τ = 0.1 is below the smallest cost in the model, so choices are nearly strict. Agreed (Nov 30, 2026); to be replaced by calibrated values, one set per sector (Change #15). |
| 9 | Firing multiplier for bad workers in health care, m_bad (`FIRE_MULTIPLIER_BAD_BY_SECTOR`) | "Raise m_bad" where ω > perf_bad; no value given (range 1.0–1.5) | 1.5 in health care; 1.0 in the other sectors | In health care ω (0.78) is above perf_bad (0.74), so a bad worker loses money every day even when fully ramped. 1.5 is the top of the range, a placeholder with no source. Spurti decided. |
| 10 | When the employer asks (ASK) | ASK is one of the actions in the logit choice, wherever the regime allows it | Where the regime allows ASK and it hasn't been asked, the employer asks (probability 1); the logit applies to the other actions | Asking is free, so with strict choices it is never worth less than acting without the answer (with noisy choices it can dip slightly below; Change #21). In the logit it was a coin flip whenever the answer changed nothing, so the R0 employer skipped asking about half the time, which blurred R0 toward R1 and made the cost of delaying ASK slightly negative. The law still sets *when* the employer may ask. Spurti agreed. |
| 11 | Number of resume groups (`RESUME_GROUPS`) | 5 | 20 (5% of applicants each) | The employer decides group by group, so with 5 groups callback rates and gaps moved in 20-point steps (raising β_B by one day moved the retail callback gap from 14% to 49%). With 20 groups they move smoothly, so calibration can hit targets like 7% and 43%. Solves take about 0.2 s instead of 0.07 s. Spurti agreed. |
| 12 | Record rate in group B ÷ group A, RR_g (`RECORD_RATE_RATIO_B_TO_A`) | 3.0 at every level (range 2.0–4.0) | 6.0 for felonies, 3.0 for misdemeanors | Shannon et al.'s Table S9, the source of the 7.5% NJ felony share, gives NJ Black adults at 23–29% with a felony: a Black : non-Black ratio of about 6. Using it keeps both felony numbers from one table. No source measures misdemeanors as a share of people, so 3.0 stays. Low-end sensitivity 1.2 (NLSY97 young men, via Agan and Starr). Group B's any-record rate goes from 54% to 63%. Spurti decided. |
| 13 | Calibration target for d_x | 4.7% of applications reach an interview (Ashby Q1 2026, tech-heavy) | Agan and Starr's 14.7% callback rate in NJ (11.7% overall as a sensitivity) | Same kind of jobs (entry-level retail and restaurant chains), same state, and the same "callback" definition as the race-gap targets that fit β_B and κ. Spurti agreed. |
| 14 | Range of the false-alarm rate φ (`CHECK_FALSE_ALARM_RATE`) | 0.01–0.08 | 0.01–0.05 (value still 0.03) | Weiss et al. found 6.7% of offer recipients flagged in total. Flagged = δp + φ(1 − p), so at φ above about 0.067 false alarms alone would exceed the target and α_apply could not be calibrated. Spurti agreed. |
| 15 | Calibration by sector | Not stated | Every Calibrated value (π_r, β_B, κ, α_apply, a, d_x, t_int, t_off) is fit separately in each sector against the same published targets | Lets each sector's tastes, in days of its own surplus, adjust to its economics so that behavior matches the targets. Assumes the published behavior holds in every sector. Spurti decided. |
| 16 | How outcomes are produced (`outcomes.py`) | A simulator runs fake applicants through the policy | Probability is pushed forward through the policy exactly ("Outcomes and value of asking"); a simulation of fake applicants is kept in the tests as a cross-check | Calibration reruns the outcomes thousands of times; exact numbers have no sampling noise, so a search over parameters behaves. The simulation checks the flows against an independent code path. Spurti agreed. |
| 17 | Arrival of applicants (`APPLICANTS_PER_DAY`) | t_new = 2 days between applicants (fixed) | A daily pile of Poisson(λ) applications, λ by sector; the employer reads them one at a time at no time cost, and an empty pile costs a vacant day | With one applicant every 2 days a rejection costs two empty days, so the employer interviewed about half its applicants and could not approach real screening rates (1.7–2.7% in CareerPlug's data). A pile makes tossing an application free while it lasts. Settles the random-t_new action item. Spurti asked for it. |
| 18 | Randomness of choices (`SCREEN_LOGIT_SCALE`) | One logit scale τ for every choice | τ_screen for the resume screen, calibrated; τ = 0.1 for later decisions | With τ = 0.1 a known felon is almost never called back (record effect in the thousands of percent vs. Agan and Starr's +63%); with one large τ, clean applicants' offers get rescinded at random (start-work rate 15% vs. 54.2%). Spurti agreed. |
| 19 | Calibration targets and method | d_x to 4.7% interviews (Ashby), later Agan and Starr's 14.7% callbacks (Change #13); t_int and t_off to time to fill; τ tuned with the others | λ and d_x to CareerPlug's applicants per hire and applicant → interview by sector; τ_screen to the +63% record effect; t_int (whole days) to JOLTS time to fill, t_off fixed at 3; Agan and Starr's callback level a check. One-value-at-a-time bisection by sector ("How the calibration runs") | 14.7% was unreachable (the model's floor was 31% even at d_x = d), and is not comparable with an every-application count anyway. t_int and t_off are not separately identified. Spurti agreed to the τ and t_int choices. **Partly superseded by #32** (λ to time to fill, t_int fixed at 3, applicants per hire a check). |
| 20 | Truthful answers, h (`ADMIT_RATE`) | 0.8: a record holder admits it 80% of the time | 1.0: everyone answers ASK truthfully, in every run including the audit | Spurti decided not to model lying: it adds little and complicates every belief, and it matches Agan and Starr's experiment. With h = 0.8 the employer distrusted a group B "no", which made the audit's R0 gap 45% with β_B = 0. Consequence: wherever the employer has asked, the check adds nothing to its decision, so wrongful screen-outs are near zero (what remains comes from the noise of later decisions; see Section 2). |
| 21 | Value of a noisy choice (`solver.settle`) | V = τ ln Σ e^{Q/τ} (the logit's expected maximum, which counts noise as value) | V = Σ P(a) Q(a), the average of what the noisy choice gets | With the daily pile, the log-sum-exp bonus accumulated over free draws: at τ_screen = 3 the employer valued starting over above any hire and never hired (R2, λ = 3, π_r = 20). Treating noise as mistakes matches the spec's purpose for it (employers do not all act alike) and keeps planning equal to evaluation when beliefs and tastes are true. Consequence: an average of noisy choices is not convex in Q, so the employer's own value of asking can be slightly negative at some states (at most about 0.03 days in the fitted retail runs); ASK is forced (Change #10), so behavior is unchanged, but the employer-view value of asking mixes the cost of noise with the value of the answer. Found while building; Spurti agreed (Dec 1, 2026). |
| 22 | What a model applicant is | — (Change #19 fitted CareerPlug's raw applicants per hire and interview rate) | A qualified application: applicant → interview fitted to Agan and Starr's 14.7%; qualified applicants per hire to 1 ÷ (14.7% × CareerPlug's interview → hire) | CareerPlug's raw numbers count unqualified applications; the model topped out near 54 applicants per hire and 4.5% interviewed even at λ = 40, d_x = d. The two sources together imply 82–88% of CareerPlug's applications are unqualified. Spurti agreed. |
| 23 | Planning horizon, and what is reported | J = V_new(H) with V(t ≤ 0) = 0: the employer's world ends with the 365-day window | The employer plans for the long run: it maximizes surplus per day, g, with values relative to a fresh opening (worth 0) and each day costing g. Outputs count the first 365 days of a new opening under that long-run policy; the long-run surplus per year, 365 g, is reported beside them | With the world ending at day 365, health care stopped hiring 86 days before the end and rescinded every offer made there. Planning one more year did not fix it: first-year results kept moving as the plan lengthened (retail: 2.4 interviews per hire planning one year ahead, 4.6 planning six), because a good worker stays for years, so how picky the employer is depended on an unsourced horizon. Spurti decided (Dec 1, 2026): plan for the long run, report the first year. |
| 24 | Box attention ω, τ_screen, and calibration worlds | τ_screen fitted to the +63% record effect; one calibration | ω, the chance a pre-offer record answer is acted on before the offer, takes the +63% (audit world) or Weiss's R0 → R2 offer change (hiring world, with κ fitted to Doleac and Hansen's −7% hires); τ_screen fixed at τ; sensitivity tests refit each world | A screen sloppy enough to give felony applicants Agan and Starr's callbacks was not picky enough for their 14.7% callback rate. Spurti agreed to ω, the fixed τ_screen, the two worlds and the sensitivity tests (Dec 1, 2026); the `hiring_max` run is Claude's ruling, for her review. **Superseded by #28, #32, #36.** |
| 25 | Judging fits; the point-estimate hiring world | Targets judged only by fixed tolerances; three worlds (`audit`, `hiring`, `hiring_max`) | Each fit is also judged against the study's own margin of error (2 standard errors, or the tolerance where none is published); judging never changes a fit. `hiring` is no longer fitted | The tolerances were 3 to 45 times tighter than the studies' standard errors, so most "misses" were inside the data's noise. Weiss's point estimate needs ω = 0, where every cost is $0 by construction, so fitting it adds nothing The margin-of-error judging stays; the worlds are gone (#32). |
| 26 | Managers' tastes at the cancel-or-keep choice; coworker coverage | One employer: after a flagged check it cancels almost everyone or almost no one (τ = 0.1); coverage read once, when `reward.py` loads | Each manager's dislike varies around the employer's (σ = 0.2, a logistic spread), so P(keep) is a logit with scale σ × the dislike at stake; coverage is read when a run starts | With one all-or-nothing manager, each start-work ratio was a cliff in its penalty, so matching Weiss meant balancing on the edge and the search swung; Weiss's averages come from many managers. A coverage set before a run never reached the model |
| 27 | The joint polish | One value at a time, in rounds, only | After the rounds, any missed target gets a joint Levenberg-Marquardt solve of the continuous values; values pinned at a bound with their own target out of reach are frozen and their targets reported unreachable; kept only if it meets more targets | With Change #26's smooth start-work ratios, one value at a time still looped in retail's audit fit (3 of 13 met for 10 rounds), while a joint solve from the same point met every Weiss and Agan and Starr target |
| 28 | Box attention ω (`BOX_ATTENTION`) | — (Change #24 added it) | Removed | No study measured it, and it made the R0 race gap unreachable. The record effect goes back to τ_screen (Change #36). Action item (Anya decided; ask Spurti) |
| 29 | ASK at the offered stage (`ASK_ALLOWED`) | Allowed in every regime | Never allowed. R2 never asks and learns records only from the check | The check runs at the offer anyway, and R2 is meant to be "no question before the offer, the check only". R0 and R1 are unchanged (they always ask earlier). Under R2, false alarms and missed records now matter. Action item (Anya decided; ask Spurti) |
| 30 | α_apply (`APPLY_RATE`) and Weiss's offer shares | Calibrated to Weiss's offer-stage shares (Change #3: 1.0 until then) | Fixed at 1.0: applicants match NJ's population; Weiss's shares and 5.4% become checks | Weiss's health-system workforce is far better educated, so far less likely to have records, than entry-level applicants. Lower values can be tested later as a sensitivity. Action item (Anya decided; ask Spurti) |
| 31 | Truthful answers h as a sensitivity | 0.5–1.0 as an optional sensitivity (Change #20) | h = 1 stays the base; h = 0.8 and 0.5 are sensitivity cases | No data anchors how often applicants lie, so h is tested rather than fitted. h = 1 isolates the law's effect; below 1 the check's false positives and negatives matter in every regime. Action item (Anya decided; ask Spurti) Partly superseded by Change #42: only h = 0.5 is run. |
| 32 | Targets and checks; one calibration world; t_int | Two worlds (Change #24); λ to applicants per hire; t_int fitted to time to fill; Doleac and Hansen and Weiss fitted in `hiring_max` | One world. Fitted: π_r to Weiss's ratios, β_B to the 7% R0 gap, κ to the 43% R1 gap, a to 54.2%, d_x to 14.7%, λ to JOLTS time to fill, τ_screen to +63% (Change #36). Fixed: t_int = t_off = 3, τ, φ, σ. Checks: Doleac and Hansen (−7%, Northeast −10%), Weiss's offer change, offer shares, 5.4%, applicants per hire, SHRM's 39 days, the 87% belief | Doleac and Hansen's and Weiss's changes are the law's measured effects, the question itself, so fitting them builds in the answer. t_int, t_off, and λ all only move time to fill; λ takes it. The old fits ran 50% too long to fill. Action item (Anya decided; ask Spurti) |
| 33 | Piles after busy days | Each restart starts with one day's pile (Change #17) | After d days busy with one applicant (an interview, an offer, a check) the next pile is Poisson(λ × d); the rest of a pile is dropped when an applicant goes to interview | Applications keep arriving while the employer interviews or waits on an offer. Claude's call; Anya agreed, to revisit if needed |
| 34 | Perceived delay cost | Only the real cost (J^eval) | Both the real cost and the cost the employer perceives (J^plan: its beliefs and tastes), first year and long run | π_r and β_B are pure tastes (the key assumption), so the real cost leaves them out; the perceived cost shows what the employer feels the law costs. Action item (Anya decided; ask Spurti) |
| 35 | Run index (`runs.py`) | One running log per script | Every run also saved to `results/runs/<time>_<type>_<label>/` with a row in `results/runs/index.csv` (commit, config hash, current or superseded) | Results could be overwritten and were hard to trace to the code and settings behind them. Action item (Anya decided; ask Spurti) |
| 36 | τ_screen | Fixed at τ = 0.1 (Change #24) | Fitted per sector to Agan and Starr's +63% record effect (bounds 0.05–300 days) | Without box attention and with τ_screen = 0.1, people with a felony got almost no callbacks with the box on the form (record effect +205% to billions of percent), which made R0 unrealistic and pushed κ below 1 in every sector. With τ_screen fitted, health care met all 9 targets with κ = 1.09. Action item (Anya decided; ask Spurti) |
| 37 | How τ_screen is fitted | One value at a time with the others (Change #19), polish only if targets were missed (Change #27) | The rounds fit the other eight values with τ_screen held; then the joint polish frees all nine from three starts (τ_screen 0.5, 1, 2 days; first run 0.3, 1, 3), in parallel, keeps the best, and saves every start's solution | τ_screen moves nearly every target, so the rounds circled (0–2 of 9 met for 10 rounds) and left the polish a bad start (5 of 9). From good starts the polish met all 9 in health care; two starts agreeing is evidence the fit is unique. Action item (Anya decided; ask Spurti) |
| 38 | Starting from a saved fit | The rounds always ran first, even from a saved fit (Change #37) | A start that gives all nine values skips the rounds; the polish runs from the saved τ_screen and the three usual starts (`CALIBRATION_SKIP_ROUNDS_FROM_SAVED`) | The rounds walked retail off its 7-of-9 fit (the polish then reached 4 of 9); polishing straight from it reached 7 of 9. New sectors still run the rounds. Action item (Anya decided; ask Spurti) |
| 39 | Limitations; t_int and τ_screen sensitivity cases | Limitations scattered through the text; no t_int case; τ_screen always fitted | A Limitations section (Section 6); sensitivity cases t_int = 7 and 14, and τ_screen fixed at 0.67 and 1.11 (the lowest and highest sector fits) with the other eight values refit and the +63% as a check; every case reports the R0 record effect | Raised in review (Spurti): t_int = 3 sits at the fast end without a stated reason, and the dropped pile and the fitted τ_screen are choices the results may depend on. A source search found about 2–4 days to interview in home care and 5–7 in food services and retail. Action item (Anya decided; ask Spurti) Partly superseded by Change #42: t_int = 14 is dropped. |
| 40 | False-alarm rate φ: source note and sensitivity cases | 0.03, range 0.01–0.05, Gap, no case | Same value and range; Lageson and Stewart 2024 cited as evidence of check errors among people with records (not a measure of φ); cases at 0.01, 0.05 and a 0.10 stress case | Their participants all had records, so extrapolating to clean applicants (0.13–0.21) goes outside the data, and any φ above about 0.067 contradicts Weiss's 6.7% flagged. The stress case covers cheap name-only checks. Action item (Anya decided; ask Spurti) Partly superseded by Change #42: only φ = 0.05 is run. |
| 41 | α_apply matched to Weiss: sensitivity case | No case ("lower values as a later sensitivity") | A case fitting α_apply,r at each level to Weiss's R2 offer shares, first alone with the rest at the current fit, then all values together from there. The pairing lives in `calibration.py`'s optional pairings, outside SPEC and config, so the default fit and the saved fit's fingerprint are unchanged | Raised by Anya 2026-12-06: with α_apply = 1 every record check misses. Action item (Spurti decided; ask Anya) |
| 42 | Sensitivity tests cut to six; the refits' polish starts | 24 cases (Changes #24, #31, #39, #40); every refit's polish started from 0.5, 1.0, 2.0 and the saved τ_screen | Six tests, seven refits per sector: α_apply to Weiss, τ_screen fixed at 0.67 and 1.11, t_int = 7, φ = 0.05, h = 0.5, RR_g at NJ's low end (felony 4.0 replaces 1.2, misdemeanors 2.0). The refits' polish starts from the saved τ_screen, 0.5 and 1.0; the calibration itself keeps 2.0 | Spurti's six-test list, 2026-12-06: the least-supported values and the modeling choices the results may depend on, and few enough to run. Anya agreed to NJ values for RR_g (1.2 is national, NLSY97). At the base fit the 2.0 start never won (retail 5/9 targets with λ at its cap of 40, food 6/9, health a tie) and was the slowest: a retail solve takes about 2.3 s at λ = 8.1 and 8.7 s at λ = 40. Action item (Spurti decided; ask Anya) |
| 43 | Second tries for refits short of the base fit | One try per refit; since Change #42 a refit with every value in its start goes straight to the polish from the base fit | A refit meeting fewer targets than the base fit (counting the case's own extra or dropped targets) is run again with the rounds first, from the current fit, then the polish from the current fit's τ_screen, 0.5 and 1.0 (`sensitivity.rounds_first_settings`); the try meeting more targets is kept, the first on a tie, and both counts are reported. Fixed-τ_screen cases already run the rounds, so they get none | Going straight to the polish gets stuck when a case moves the fit far: t_int = 7 left food at 2 of 9 targets and health at 3, while the fixed-τ_screen cases at 0.67, which run the rounds, met every target. Spurti decided 2026-12-06. Action item (Spurti decided; ask Anya) |
| 44 | Sensitivity tests on Modal | One process pool on the laptop (`python3 sensitivity.py`) | `modal_sensitivity.py`: every task in its own Modal container (3 cores, 4 GiB, numpy and pandas 2.3.1, one math thread per process, a 4-hour limit per task); detached runs store each row in a Modal Dict; `--resume`, `--retry` and `--collect`; `python3 sensitivity.py --rows` saves the rows as `main()` does. A task over the limit returns no row and is reported as not finished; a preempted container restarts its task | 21 refits of 20 minutes to over 4 hours each. On the laptop the disk filled mid-run (macOS swap) and the tasks in flight were lost. The containers check the saved fit's fingerprint themselves, and their base rows matched the laptop's to four decimals |
| 45 | Sensitivity sectors, refit starts, progress and timing | Refits in all three sectors; polish starts at the saved τ_screen, 0.5 and 1.0 (Change #42); λ capped at 40; no record of a fit until it ends, and no times | Refits in health care and food services only (`SENSITIVITY_SECTORS`); polish starts at the saved τ_screen times 0.7, 1 and 1.4; λ capped at 20 in refits; each row reports how many starts agree; every fit keeps its best so far in `results/progress/`, and the sensitivity rows so far go to `results/sensitivity_partial.json`; each fit and polish start records its seconds, each row the machine. The Modal image no longer uploads the API key files | Retail's best fit is not reproduced by a second start, so its refits could not be told apart from landing on another near-fit. Starts relative to each sector's own fit replace one set for all, and the cap keeps far starts out of the slowest solves. Long runs on shared machines need the best so far on disk and their times. Action item (Anya decided; ask Spurti) |

---

## Sources

- Agan, A., and S. Starr. 2018. Ban the Box, Criminal Records, and Racial
  Discrimination: A Field Experiment. *Quarterly Journal of Economics* 133(1).
- CareerPlug. 2025. Recruiting Metrics Report: Benchmark Data by Industry (2024 data, small businesses). **[Change #19]**
- Bishop, J. 1991. On-the-Job Training of New Hires. In D. Stern and J. Ritzen
  (eds.), *Market Failure in Training?* Springer, pp. 61–96. **[v4]**
- Boushey, H., and S. J. Glynn. 2012. There Are Significant Business Costs to
  Replacing Employees. Center for American Progress. **[v4]**
- Doleac, J., and B. Hansen. 2020. The Unintended Consequences of "Ban the
  Box": Statistical Discrimination and Employment Outcomes When Criminal
  Histories Are Hidden. *Journal of Labor Economics* 38(2).
- Hunter, J., F. Schmidt, and M. Judiesch. 1990. Individual Differences in
  Output Variability as a Function of Job Complexity. *Journal of Applied
  Psychology* 75(1).
- Lageson, S., and R. Stewart. 2024. Background-check accuracy study, New
  Jersey (replication data).
- Larson, R., S. Shannon, A. Sojourner, and C. Uggen. 2022. Felon History and
  Change in U.S. Employment Rates. *Social Science Research* 103, 102649.
- Lundquist, J., D. Pager, and E. Strader. 2018. Does a Criminal Past Predict
  Worker Performance? *Social Forces* 96(3).
- Minor, D., N. Persico, and D. Weiss. 2018. Criminal Background and Job
  Performance. *IZA Journal of Labor Policy* 7(8).
- NBER Working Paper No. 2782. The Determinants of Employee Productivity and
  Earnings (1982 EOPP employer survey). *Author list to be confirmed.* **[v4]**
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
- BLS JOLTS, 2025 annual quits rates and layoffs and discharges rates by
  industry (annual Tables 22 and 24).
- BLS OEWS, May 2025 wages (HR specialists, New York–Newark–Jersey City;
  sector entry-level occupations for NJ).
- Fair Labor Standards Act, 29 U.S.C. §207 (overtime at 1.5× pay).
- N.J.S.A. 34:6B-11 to -19, Opportunity to Compete Act.
- SHRM 2026 benchmarks (time to fill); Ashby Q1 2026 (offer and acceptance
  rates); Greenhouse (interview hours per hire); Checkr pricing; vendor data
  on check turnaround; BEA Regional Data, SAGDP2 and SAGDP4 (2025); BLS Current
  Employment Statistics (weekly hours by industry); NJDOL occupational wage
  statistics; Pinpoint time-to-fill by industry.
