# Ban-the-Box Hiring Model: Updated Spec

*Current as of Dec 5, 2026. Describes the code on branch `worlds` (PR #11, commit e6cd812).*

## How to read this

This is the whole model as it stands today, in one place. It replaces the need
to piece things together from SPEC.md's change log.

**The baseline** is the PDF we started from: "Ban-the-Box Hiring Model:
Question, Parameters, and POMDP" (Nov 29, 2026). Everything that differs from
that PDF is marked:

- **NEW**: not in the PDF.
- **CHANGED**: in the PDF, but different now.
- **REMOVED**: in the PDF, gone now.

Each mark comes with a plain reason. Some items carry a tag that says who
settled them:

- **v4**: Anya's Nov 30 rewrite, agreed by both of us.
- **#n**: the number in SPEC.md's "Changes from the PDF" table, if you want the
  long version.

Some changes were made more than once. For example, the callback target changed
three times. This doc shows only where each one ended up, and Section 8 lists
everything that was dropped along the way.

**Notation change.** SPEC.md and the code use ω for two different things: the
wage share and "box attention" (#24). This doc writes box attention as **θ**.
ω means only the wage share here. The code name, `BOX_ATTENTION`, is unchanged.

**Contents**

1. Every change at a glance
2. Question, scope, and outputs
3. The model
4. Parameters (current values)
5. Calibration
6. Current results, and which files are stale
7. Sensitivity tests
8. What was removed or replaced
9. Anya's review questions, answered
10. Decisions still open

---

## 1. Every change at a glance

### The model

| Topic | The PDF | Now | Why | Status |
|---|---|---|---|---|
| How applicants arrive | One new applicant every t_new = 2 days | **CHANGED.** Each day the job is open, a pile of Poisson(λ) qualified applications is waiting. The employer reads them one at a time at no time cost. An empty pile costs a vacant day. λ is fitted by sector (0.37–1.15 a day) | With one applicant every 2 days, every rejection cost two empty days. So the employer interviewed about half its applicants, far above real screening rates. With a pile, tossing an application is free while the pile lasts | #17, agreed |
| Applicant withdrawal | Each day of waiting, an applicant drops out with chance w = 0.8% | **REMOVED.** The only dropout is 1 − a, the chance an offered applicant does not start | Folded into a | v4 |
| Misconduct module | Optional: λ_mis, m_mis, C_mis | **REMOVED** | No sector besides retail had a loss figure | v4 |
| Daily surplus of a worker | +1 good, +σ_bad bad, every day | **CHANGED.** u(q, k): new hires produce less for their first weeks (ρ₁ = 0.65 for days 1–14, ρ₂ = 0.79 for days 15–84, then 1), but are paid in full. The employed state now tracks days on the job, k | New hires are less productive at first. This replaces a lump-sum training cost | v4 |
| Firing rate | 0.5% a month, every sector (Lundquist) | **CHANGED.** JOLTS layoffs and discharges by sector: retail 1.05%, food 1.10%, health 0.70%. 0.5% is the low sensitivity | A sector-specific source. It includes layoffs, so it is an upper bound | v4 |
| What the employer maximizes | Surplus over a 365-day window, after which the world ends (γ = 1) | **CHANGED.** The employer plans for the long run: it maximizes surplus per day, g. Outputs still count the first 365 days of a new opening, with the long-run 365 g reported beside them | When the world ended at day 365, health care stopped hiring 86 days before the end and rescinded every offer made there. Looking further ahead didn't fix it: results kept moving with the horizon (retail: 2.4 interviews per hire planning 1 year ahead, 4.6 planning 6 years) | #23, agreed |
| When ASK happens | ASK is one of the random (logit) choices | **CHANGED.** Wherever the law allows ASK and the employer hasn't asked yet, it asks with probability 1 | Asking is free. As a random choice it was a coin flip whenever the answer didn't matter, so the R0 employer skipped asking half the time and R0 blurred into R1 | #10, agreed; Anya's review: keep |
| Truthful answers, h | 0.8: a record holder admits it 80% of the time | **CHANGED.** h = 1: everyone answers truthfully | Modeling lies complicates every belief, and Agan and Starr's fictitious applicants were all truthful. With h = 0.8 the employer distrusted group B's "no", which created a 45% R0 race gap with no group preference at all. **Side effect:** the background check never changes a hiring decision (Section 9, item C1) | #20, Spurti decided; **Anya flagged** |
| Resume groups | 5 groups of applicants | **CHANGED.** 20 groups (5% each) | The employer decides group by group. With 5 groups, callback rates moved in 20-point jumps, so targets like a 7% gap couldn't be hit | #11, agreed; Anya's review: keep |
| Employer bias κ | Multiplies the *rate* of a record | **CHANGED.** Multiplies the *odds* of a record | With rates, any κ above about 1.58 pushes group B's believed record rate past 100% | #7, decided together |
| How often a box answer is used | Not in the PDF | **NEW: box attention θ.** When the employer asks before the offer, it acts on the answer with chance θ. Otherwise (1 − θ) the answer is skipped: the employer carries on as if it never asked, then asks again at the offer stage | With the one-knob screen, a felony applicant could only get callbacks from a sloppy screener, and a sloppy screener called back 16–34% of applicants instead of 14.7%. θ lets the screen stay careful while sometimes ignoring the box | #24, agreed |
| Randomness of choices | One logit scale τ, calibrated | **CHANGED.** τ = 0.1 days for every choice except ASK, fixed rather than fitted | Small enough that deliberate choices are nearly strict. A second, fitted scale for the resume screen (#18) was tried, then replaced by θ (#24) | #18 then #24, agreed |
| Managers differ at keep-or-cancel | Not in the PDF | **NEW: manager spread σ = 0.2.** After a flagged check, each manager's dislike of the record varies around the employer's (logistic, scale σ) | With one employer, the cancel decision was all or nothing. Each start-work ratio became a cliff in its penalty, and the tuner swung across it. Weiss's numbers average over many managers | #26, unsourced; Anya's review: keep |
| Value of a noisy choice | V = τ log Σ e^{Q/τ} (the "soft max") | **CHANGED.** V = Σ P(a) Q(a), the average of what the noisy choice gets | With a free pile of applications, the soft max counts each draw's noise as a bonus, and the bonus piles up. At a high screen noise the employer valued starting over above any hire and never hired | #21, agreed; Anya: "defensible" |
| Bad workers fired more, m_bad | 1.0, raise it where ω > perf_bad | **CHANGED.** 1.5 in health care, 1.0 elsewhere | In health care a bad worker loses money every day. 1.5 is the top of the range and has no source | #9, Spurti decided; **open** |

### Parameters

| Topic | The PDF | Now | Why | Status |
|---|---|---|---|---|
| Share of applicants in group B, π_B | 0.5 | **CHANGED.** 0.128 | NJ Black population share (Census ACS via NIH HDPulse). The NJ record rates are averages over NJ's real population mix, so a 50/50 pool would give each group the wrong rate. 0.5 is a test case | #1 |
| Splitting the record rate by group | Not stated | **NEW.** rate_A = pop ÷ ((1 − π_B) + π_B · RR_g), rate_B = RR_g · rate_A | Keeps the whole pool at the NJ rates | #2 |
| Group B ÷ group A record rate, RR_g | 3.0 at every level | **CHANGED.** 6.0 for felonies, 3.0 for misdemeanors | Shannon et al.'s Table S9, the same table as the 7.5% felony share, puts NJ Black adults at 23–29%. That is a ratio of about 6. Group B's any-record rate is now 63%, group A's 16.5% | #12 |
| False-alarm range, φ | 0.01–0.08 | **CHANGED.** 0.01–0.05 (value still 0.03) | Weiss found 6.7% of offer recipients flagged in total. Above φ ≈ 0.067, false alarms alone would exceed that | #14 |
| Offer acceptance, a | 0.82 (Ashby) | **CHANGED.** Fitted to UTMB's 54.2% start rate: 0.542–0.549 | With withdrawal removed, a covers all drop-off after the offer, and starting work requires accepting | v4, #5 |
| Benefit load | Retail from March 2026, others June | **CHANGED.** June 2026 for every sector (retail 1.31, so w = $92.72 and s = $93.32) | The PDF's March retail figure can't be reproduced from the BLS API | #6 |
| Days from interview to offer, t_off | Calibrated | **CHANGED.** Fixed at 3 | t_int and t_off both just add waiting time, so the data can't tell them apart | #19 |

### Calibration

| Topic | The PDF | Now | Why | Status |
|---|---|---|---|---|
| What a model applicant is | Any application | **CHANGED.** A qualified application | CareerPlug counts every application, including obviously unqualified ones. The model topped out near 54 applicants per hire even with the most applicants allowed. CareerPlug and Agan and Starr together imply 82–88% of CareerPlug's applications are unqualified | #22 |
| Target for resume strength d_x | 4.7% of applications reach an interview (Ashby, tech-heavy) | **CHANGED.** 14.7% of qualified applicants get a callback (Agan and Starr, NJ) | Same kind of jobs, same state, and the same "callback" definition as the race-gap targets. *Route:* 4.7% → 14.7% (#13) → CareerPlug's raw funnel (#19, because 14.7% was unreachable with one applicant at a time) → 14.7% again once applicants were defined as qualified (#22) | #13, #19, #22 |
| Target for applications per day λ | Not in the PDF (t_new was fixed) | **NEW.** Qualified applicants per hire = 1 ÷ (14.7% × CareerPlug's interview → hire): retail 17.4, food 27.2, health 26.2 | λ is new with the pile | #17, #22 |
| Target for t_int | SHRM's 39-day time to fill, first fill | **CHANGED.** Vacant days per hire vs. each sector's JOLTS openings ÷ hires (30, 33, 59 days). SHRM's 39 days is a check | A sector-specific number | #19 |
| Fits by sector | Not stated | **NEW.** Every fitted value is fit separately in each sector, against the same published targets | Lets each sector's tastes, measured in days of its own surplus, adjust to its economics. Assumes the published behavior holds in every sector | #15; **Anya flagged** |
| What the record effect (+63%) is for | A check | **CHANGED.** The target for θ in the audit world | θ is the knob that moves it | #24 |
| What Doleac and Hansen's −7% is for | A check | **CHANGED.** The target for κ in the `hiring_max` world; a check in the audit world | Section 5 | #24 |
| What Weiss's offer change is for | A check | **CHANGED.** The target for θ in `hiring_max`, at the top of its 95% interval (+1.21 points) | Section 5 | #24, proposed; **open** |
| Two calibration worlds | One calibration | **NEW.** "audit" and "hiring_max". The two fit the same values, except that θ and κ aim at different studies | Section 5 | #24, #25; **open** |
| How the fit searches | Not stated | **NEW.** One value at a time, by bisection, in rounds. If a target is still missed, a joint solve (Levenberg-Marquardt) moves every continuous value together, and is kept only if it meets more targets | One value at a time looped in retail. The joint solve fixed it. Each method wins somewhere, so both are kept | #19, #27; Anya: "fine" |
| How a fit is judged | Not stated | **NEW.** Each target is met within a tolerance, and is also judged against the study's own margin of error (2 standard errors). Judging never changes a fit | The tolerances were 3–45 times tighter than the studies' standard errors, so most "misses" were inside the data's noise | #25; Anya: "good" |

### Outputs and code

| Topic | The PDF | Now | Why | Status |
|---|---|---|---|---|
| How outcomes are computed | A simulator runs fake applicants through the policy | **CHANGED.** Probability is pushed forward through the policy exactly (`flows.py`). The simulator is kept as a test | Calibration reruns outcomes thousands of times, and exact numbers have no sampling noise | #16; Anya's review: keep |
| Outputs list | Includes misconduct discharges | **CHANGED.** Misconduct removed. Ramp-up loss added. Costs are reported for the first year and per year in the long run | Follows the v4 reward rewrite and long-run planning | v4, #23 |
| Real cost and employer's cost | "Results report output both with and without π_r and β_B" | **Only the real cost** (without π_r and β_B) is reported. The employer's own cost is computed internally but not printed | Never added. **This is a gap against the PDF** (Section 9, item W1) | **open** |
| Sensitivity tests | "Report results across the range" | **NEW.** `sensitivity.py` moves 8 assumptions to the ends of their ranges and refits each time | Section 7 | #24 |
| Knob explorer | — | **NEW.** `explorer.py`: a local page with a slider for every value. Each move re-runs the real model. It is a tool and does not change the model | For exploring | — |

---

## 2. Question, scope, and outputs

**Research question.** In New Jersey, how much does delaying when an employer
may ask about criminal history cost it in lost output, and how does the delay
change who gets hired? *(Same as the PDF.)*

**Scope.** *(Same as the PDF.)* One entry-level, hourly opening at an employer
covered by NJ's Opportunity to Compete Act (15+ employees). The employer keeps
the opening filled, refilling it when a worker quits or is fired. It always
follows the law, so fines are out of scope. The model runs separately for
retail, accommodation and food, and health care.

**Regimes.** *(Same as the PDF.)* The law only changes when the employer may
ask about a record (ASK). A background check runs after every accepted
conditional offer in all three regimes.

| Regime | ASK allowed | Real-world version |
|---|---|---|
| R0 Unrestricted | Any time, including on the application | NJ before March 2015; UTMB before September 2014 |
| R1 New Jersey | After the first interview | NJ Opportunity to Compete Act |
| R2 Strict | After a conditional offer | UTMB after September 2014 |

**Outputs, under each regime** (per opening, over its first 365 days):

| Output | Measured as | vs. PDF |
|---|---|---|
| Cost of delaying ASK | Real surplus under R0 minus R1 (or R2), in days of surplus and dollars. Also per year in the long run, 365 (g_R0 − g_R1) | **CHANGED** (#23): first year plus long run |
| Value of asking | How much the ASK answer is worth at each stage, from the employer's view and the true view | Same |
| Days to fill | Expected days to the first hire | Same |
| Vacant days per hire | Total vacant days ÷ hires, the number compared with JOLTS | **NEW** |
| Turnover | Quits, firings, refills | **CHANGED**: no misconduct (v4) |
| Ramp-up loss | Surplus lost while new hires ramp up | **NEW** (v4) |
| Hires with a record | Share of hires at each level, by true record and by what the check found | Same |
| Group gap | Offer rate of group A ÷ group B among good-quality applicants | Same |
| Legal exposure | Rescissions and rejections after a "yes", per 1,000 openings | Same |
| Wrongful screen-outs | Rescissions of people with no record after a false alarm, per 1,000 openings | Same definition, but now **0 by construction** (item C1) |
| Interviewer time | Interview hours per hire | Same |

**Not reported yet:** the cost of delaying ASK from the employer's own view
(with π_r and β_B). The PDF promised it. See item W1.

---

## 3. The model

### 3.1 States

**Hidden** *(same as the PDF)*: record level r (none, minor misdemeanor,
serious misdemeanor, felony; the most serious conviction) and quality q (good or
bad). Neither changes.

**Visible:**

- Group g ∈ {A, B}. **Group B is Black applicants. Group A is everyone else**,
  not only white applicants. **[CHANGED, #1]**
- Stage ∈ {applied, interviewed, offered, employed}.
- Resume signal x ∈ {1, …, **20**}. **[CHANGED, #11; PDF: 5]**
- Interview score y ∈ {not yet, low, medium, high}.
- ASK answer u ∈ {not asked, yes, no, **skipped**}. **[NEW: "skipped", #24]**
  The answer was given but not acted on (box attention, 3.4).
- Check result z ∈ {not run, clean, minor, serious, felony}.
- **Applications left in today's pile, n**, at the applied stage. **[NEW, #17]**
- **Days on the job, k**, once employed (up to K + 1 = 85, "fully ramped"). **[NEW, v4]**

Days left, t, is no longer part of the employer's planning (3.8). It is used
only to count the first 365 days.

Size: 1,920 hiring-stage situations (applied 120, interviewed 360, offered
1,440), with the applied stage repeated for each pile size n, plus 2 × 4 × 85
employed values. The PDF said "about a thousand"; an older explainer said 570.

### 3.2 Actions and the law

| Action | Allowed at | What happens | Days | vs. PDF |
|---|---|---|---|---|
| ASK | **Automatically**, at the first stage the law allows; once | Applicant says yes or no, truthfully | 0 | **CHANGED** (#10, #20) |
| INTERVIEW | Applied | Score y comes back | t_int | Same |
| OFFER | Interviewed | Accepted with chance a; if accepted, the check runs and z comes back. If declined, the job restarts | t_off, plus t_chk if accepted | Same |
| HIRE | Offered | Worker starts, k = 1 | 0 | Same |
| RESCIND | Offered | The job restarts with a fresh pile | **0** | **CHANGED** (#17; PDF: t_new) |
| REJECT | Applied | **Next application in today's pile**; if the pile is empty, wait for tomorrow's | **0, or 1 if the pile is empty** | **CHANGED** (#17) |
| REJECT | Interviewed | The job restarts with a fresh pile | **0** | **CHANGED** (#17) |
| (none) | Employed | Each day the worker may quit or be fired; then the job restarts | 1 | Same |

The law table is unchanged:

| Regime | ASK at applied | ASK at interviewed | ASK at offered |
|---|---|---|---|
| R0 | Yes | Yes | Yes |
| R1 | No | Yes | Yes |
| R2 | No | No | Yes |

**ASK is forced where allowed [#10].** So the regimes differ only in *when*
the employer learns: R0 at the application, R1 after the interview, R2 after
the offer.

**ASK at the offered stage is kept** (Anya decided; Spurti hasn't confirmed).
Under R2 it is the only ASK. Combined with h = 1, it means the employer always
knows the true record before any hire, in every regime. That makes the check
irrelevant to decisions. See item C1, which Anya flagged.

### 3.3 Observations

- **Resume:** x ~ N(±d_x/2, 1), + if good, cut into **20** equal groups (fixed
  cut points at the 5%, 10%, …, 95% quantiles of the applicant mix). **[CHANGED, #11]**
- **Interview:** y ~ N(±d/2, 1), cut at −0.5 and +0.5. *(Same.)*
- **ASK:** "yes" if and only if the applicant has a record (**h = 1**). **[CHANGED, #20; PDF h = 0.8]**
- **Check:** finds a real record with chance δ = 0.64 and reports its true
  level. It flags a clean applicant with chance φ = 0.03, reporting a level
  drawn from the pool's mix. *(Same.)*
- **No daily withdrawal.** **[REMOVED, v4]**

### 3.4 Box attention θ **[NEW, #24]**

When the employer asks before the offer (on the application under R0, after
the interview under R1), it acts on the answer with chance θ. With chance
1 − θ the answer is skipped: the employer goes on as if it never asked, and
cannot ask again until the offer, where it asks and runs the check as under
R2. There is one draw per applicant, and the employer knows which happened.
After the offer, every answer is acted on.

- **Asking before the offer:** Q(ASK) = θ Σ_u P(u) V(u) + (1 − θ) V(skipped).
- θ = 1 is the model without this feature. Under R2, θ changes nothing.
- The benchmark uses θ = 1.
- **What θ stands for:** screeners who don't act on the box every time. A real
  screener might skim past it, or the box might be on the form while hiring
  managers ignore it.
- **Fitted values:** θ ≈ 0.44–0.50 in retail and food, 0.78–0.93 in health care.

### 3.5 Reward, in days of a good worker's surplus **[CHANGED, v4]**

The unit is one day of a good, fully ramped worker's surplus, s dollars. Dollar
costs are divided by s.

| Event | Reward | In planning | In evaluation |
|---|---|---|---|
| Each employed day | u(q, k) = (ρ(k)·perf_q − ω) / (1 − ω) | ✓ | ✓ |
| Each vacant day | v = c(1 − 0.5ω/(1 − ω)); c = 0 in main runs, so v = 0 | ✓ | ✓ |
| INTERVIEW | −c_int / s | ✓ | ✓ |
| OFFER, if accepted | −c_chk / s | ✓ | ✓ |
| HIRE | −π_r (record penalty), −β_B for a group B hire | ✓ | **✗** |
| Quit, firing, reject, rescind, declined offer | The job restarts | ✓ | ✓ |

- s = w(1 − ω)/ω.
- perf_good = 1 and perf_bad = 0.74.
- ρ(k) = 0.65 for days 1–14, 0.79 for days 15–84, and 1 after day 84.
- Daily chance of a separation: (λ_quit · m_quit^[record] + λ_fire · m_fire,r ·
  m_bad^[bad]) / 30.

**Planning vs. evaluation.**

- **Planning** is what the employer maximizes, with its tastes (π_r, β_B) and
  its biased beliefs (κ).
- **Evaluation** scores what really happens: no π_r, no β_B, true rates. It
  follows the actions the employer chose.
- π_r and β_B are tastes, not money, so the **real cost** of delaying ASK leaves
  them out. *(This split is in the PDF. What's missing is printing the
  planning-side cost next to the real one; item W1.)*

### 3.6 What the employer believes **[CHANGED, #7]**

The employer is a Bayesian. Group A's prior is the truth. For group B, each
record level's weight is multiplied by κ, "no record" keeps its weight, and the
weights are rescaled to sum to 1. So κ multiplies the **odds** of having a
record, not the rate. The PDF scaled the rate, which passes 100% once κ > 1.58.

ASK and the check update the prior. With h = 1, a "yes" or "no" settles the
record exactly.

**Check against Agan and Starr's backed-out priors** (87% for Black applicants,
16% for white): the fitted employers believe 35–43% for group B in retail and
food, and 60–62% in health care. The fitted bias is much milder than their
estimate.

### 3.7 Choices

Every choice except ASK is a logit with scale **τ = 0.1 days**, fixed. The
benchmark uses strict best choices (τ = 0).

**[NEW, #26]** At the keep-or-cancel choice after a check that found a record,
each manager's dislike is m × the employer's, with m logistic around 1 at scale
σ = 0.2. So P(keep) is a logit with scale σ × (the dislike at stake), never
below τ. A clean check after a "no" has no dislike at stake, so it is
unaffected.

**[CHANGED, #21]** A state's value is the average of what the noisy choice
gets, V = Σ P(a) Q(a), not the soft max. Two consequences:

- Planning and evaluation now differ only in beliefs and tastes, and more
  noise always costs.
- The employer's own value of asking can dip slightly below zero at a few
  states (at most about 0.03 days), because its noise interacts with the
  answer. ASK is forced anyway, so this doesn't change behavior.

### 3.8 Planning for the long run **[CHANGED, #23]**

The employer maximizes long-run surplus per day, g. A fresh opening is worth 0,
every day costs g, and g is the number that makes a fresh opening's value
exactly 0 (found by bisection). The fully ramped worker's value is
(u − g)/λ̄. The equations are those of SPEC.md "Solving", without t.

**What is reported:** the first 365 days of a new opening, which starts empty,
with the employer following its long-run policy. The long-run 365 g is shown
beside it. They differ because the first year includes the first fill and the
first ramp-up.

### 3.9 How outcomes are computed **[CHANGED, #16]**

`flows.py` starts with probability 1 on an empty job and pushes it forward day
by day through the policy, using the true rates. Counting probability through
each arrow gives every output exactly. Two tests guard this: the flows' books
must equal the solver's value, and a 20,000-opening simulation must agree
within sampling error.

**The audit (Agan and Starr).** Fictitious applicants face the same policy:
half group A and half group B, and within each group half with a felony and
half with none. Only their callbacks count.

- **Race gap:** callbacks for group A ÷ callbacks for group B − 1.
- **Record effect:** callbacks with no record ÷ callbacks with a felony − 1,
  under R0.
- Under R0 the callback after asking is θ·P(interview | answer) +
  (1 − θ)·P(interview | skipped).

**Value of asking** at a not-asked state is Q(ASK) − V(without the answer). It
is reported per stage, from the employer's view and the true view.

---

## 4. Parameters (current values)

Status labels are as in the PDF: Strong, Proxy, Derived, Calibrated, Gap,
Assumption, Design.

### Sector inputs

| Sector | Job | NJ wage | Benefit load | Weekly hours | w / day | ω | s / day | perf_bad | Quit / month | Fire / month | JOLTS time to fill |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Retail | Cashiers | $16.63 | 1.31 **[#6]** | 29.9 | $92.72 | 0.50 | $93.32 | 0.74 | 2.57% | 1.05% **[v4]** | 30 days |
| Accommodation and food | Fast food and counter | $16.42 | 1.24 | 25.8 | $74.91 | 0.62 | $46.71 | 0.74 | 4.23% | 1.10% **[v4]** | 33 days |
| Health care | Nursing assistants | $22.52 | 1.44 | 32.8 | $151.63 | 0.78 | $42.93 | 0.74 | 2.02% | 0.70% **[v4]** | 59 days |

In health care ω > perf_bad, so a bad worker loses money every day, and even a
good worker loses money in their first two weeks (u = −0.59). This is why
m_bad = 1.5 there **[#9]** and c = 0.

### Fixed values

| Parameter | Symbol | Value | Range | vs. PDF |
|---|---|---|---|---|
| Group B share of applicants | π_B | 0.128 | test 0.5 | **CHANGED** (#1) |
| NJ adults with a felony / misdemeanor | — | 7.5% / 15% (split 31% minor, 69% serious) | 6–9% / 8–23% | Same |
| Record rate, group B ÷ group A | RR_g | felony 6.0, misdemeanors 3.0 | felony 1.2–6; misd. 2–4 | **CHANGED** (#12) |
| Share of good workers | P(good) | 0.5 | 0.3–0.7 | Same |
| Truthful answers | h | 1.0 | 0.5–1.0 optional | **CHANGED** (#20) |
| Check finds a real record | δ | 0.64 | Beta(60, 34) | Same |
| Check flags a clean applicant | φ | 0.03 | 0.01–0.05 | **CHANGED range** (#14) |
| Days for the check | t_chk | 4 | 3–5 | Same |
| Resume groups | — | 20 | fixed | **CHANGED** (#11) |
| Interview validity / separation | ρ / d | 0.30 / 0.63 | 0.19–0.42 | Same |
| Days from interview to offer | t_off | 3, fixed | 1–7 | **CHANGED**: no longer fitted (#19) |
| Interview cost / check price | c_int / c_chk | $66 / $49 | — / $30–95 | Same |
| Ramp: days 1–14 / 15–K / last ramp day | ρ₁ / ρ₂ / K | 0.65 / 0.79 / 84 | 0.53–0.80 / 0.65–0.90 / 42–340 | **NEW** (v4) |
| Quit multiplier, any record | m_quit | 0.84 | 0.76–0.93 | Same |
| Firing multiplier, minor / serious / felony | m_fire,r | 1.21 / 1.21 / 0.94 | — | Same |
| Firing multiplier, bad worker | m_bad | 1.5 health, 1.0 others | 1.0–1.5 | **CHANGED** (#9) |
| Coworker coverage | c | 0 | 0–1 | Same |
| Logit scale | τ | 0.1 days, every choice | 0.05–0.5 | **CHANGED**: fixed, not fitted |
| Manager spread at keep-or-cancel | σ | 0.2 | 0.1–0.4 | **NEW** (#26) |
| Days counted in outputs | H | 365 | 180–730 | **CHANGED** meaning (#23) |

### Fitted values, by sector and world

The audit world is written first, then `hiring_max`. Fits are from Dec 2, 2026
(`results/calibration.json`, `results/calibration_hiring_max.json`).

| Value | What it means | Retail | Food | Health |
|---|---|---|---|---|
| λ | Qualified applications per day | 0.72 / 0.58 | 1.15 / 1.15 | 0.37 / 0.37 |
| d_x | Resume strength (max d = 0.63) | **0.63 / 0.63 (at max)** | 0.61 / 0.61 | 0.62 / 0.63 |
| a | Offer acceptance | 0.549 / 0.542 | 0.542 / 0.542 | 0.542 / 0.542 |
| α_apply minor / serious / felony | See item W5 | 0.28 / 0.28 / 0.05; 0.31 / 0.30 / 0.06 | 0.28 / 0.28 / 0.05; 0.28 / 0.28 / 0.05 | 0.31 / 0.31 / 0.06; same |
| π_r minor / serious / felony (days) | Record penalty | 37 / 34 / 55; 40 / 38 / 61 | 35 / 32 / 50; 35 / 32 / 50 | 68 / 60 / 110; 65 / 56 / 110 |
| θ | Box attention | 0.44 / 0.44 | 0.50 / 0.45 | 0.93 / 0.78 |
| β_B (days) | Group preference | **0 / 0 (at bound)** | **0 / 0 (at bound)** | 2.3 / 0 |
| κ | Bias, on the odds | 1.99 / 2.20 | 1.68 / 1.78 | 4.69 / 4.32 |
| t_int (days) | Application to interview | **3 / 4 (3 is the minimum)** | **3 / 3** | **3 / 3** |

---

## 5. Calibration

### What each value is fitted to

| Value | Target | Regime | Source |
|---|---|---|---|
| λ and d_x, together | Qualified applicants per hire (17.4, 27.2, 26.2), and 14.7% applicant → interview | R1 | CareerPlug 2025 and Agan and Starr 2018 |
| a | Start-work rate without a record, 54.2% | R2 | Weiss et al. 2025 |
| α_apply,r | Offer recipients with a record: 1.9% minor, 4.2% serious, 0.6% felony | R2 | Weiss et al. 2025 |
| π_r | Start-work ratio, record ÷ none: 0.83, 0.86, 0.74 | R2 | Weiss et al. 2025, Table 7 |
| β_B | Race gap under R0, 7% | R0 audit | Agan and Starr 2018 |
| θ | **audit:** record effect +63% (R0 audit). **hiring_max:** Weiss's change in offer recipients with a record, R0 → R2, at the top of its 95% interval, +1.21 points | — | Agan and Starr; Weiss Table 3 |
| κ | **audit:** race gap under R1, 43% (R1 audit). **hiring_max:** Doleac and Hansen's drop in group B hires, R0 → R1, −7% | — | Agan and Starr; Doleac and Hansen 2020 |
| t_int | Vacant days per hire vs. JOLTS time to fill (30, 33, 59) | R1 | BLS JOLTS |

**Checks** (computed, not fitted): each world's other θ and κ targets, hires
with a record (5.4%), SHRM's 39-day first fill, and the employer's belief vs.
Agan and Starr's 87%. *Listed in SPEC.md but not computed yet:* Uggen's
misdemeanor-arrest callback drop and Boushey and Glynn's replacement cost.

### Why two worlds

The model can't make offers to record holders *fall* when the box goes away.
Acting on a record before the offer only ever moves offers away from record
holders, so the R0 → R2 change in offers is ≥ 0. It equals 0 only at θ = 0,
where the three regimes are identical. Weiss's point estimate (−0.53 points)
therefore forces θ = 0 and makes every cost $0. That world was dropped (#25),
since its answer is known without fitting it.

That leaves a bracket for the real hiring world. At one end is θ = 0, where
every cost is $0. At the other end is **`hiring_max`**, which uses the most box
attention Weiss's data allow. So `hiring_max` is an upper bound, and should be
presented that way. The audit world instead trusts Agan and Starr's experiment.

### How the search runs

1. **One value at a time, in rounds.** Bisection on each value's own target
   while holding the others. The first round searches the full bounds; later
   rounds search near the current value. λ and d_x are solved together. t_int
   takes the whole day that comes closest. This runs until every target is met
   or unreachable, or for 10 rounds, keeping the best round.
2. **The joint polish [#27].** If a target is still missed, all continuous
   values move together (Levenberg-Marquardt). A value stuck at a bound with an
   unreachable target is frozen. The polish is kept only if it meets more
   targets.
3. **Unreachable targets** are reported with how far off they are, never hidden
   or traded against other targets.

*(A "halfway step" damping of the rounds was tried on Dec 2 and taken out, so
it is not in the code. You may see it in the commit history.)*

### How the fits did

In the audit world, start-work, offer-share, record-effect and R1 race-gap
targets are met in every sector, and food and health hit the funnel too. The
`hiring_max` fits meet their Weiss and Doleac and Hansen targets in every
sector. The misses:

| Miss | Audit world | hiring_max | Within the study's error? |
|---|---|---|---|
| Vacant days per hire (JOLTS 30 / 33 / 59) | 48 / 42 / 92 | 51 / 42 / 92 | No (no published error); all three sectors, with t_int at its minimum |
| Retail applicant → interview (14.7%) | 20.5% | 22.5% | No; d_x is at its maximum |
| Retail applicants per hire (17.4) | 20.4 | met | No (judged by tolerance) |
| R0 race gap (7%) | retail 27.5%, food 24.1% (health met) | retail 38.3%, food 27.3%, health 10.3% | Yes, except retail in `hiring_max` |

**Untuned cross-checks.** 8 of the 12 land inside the study's margin (2
standard errors). The other 4 land just outside it, 2.1–2.3 standard errors
off.

- `hiring_max` predicts Agan and Starr: a record effect of 45–55% (they found
  63%) and an R1 race gap of 26–54% (they found 43%).
- The audit world predicts Doleac and Hansen: −6.6% and −6.3% in retail and
  food (−7% found), but −13.7% in health care, which misses.
- The audit world also gets Weiss's offer change slightly wrong in every sector
  (+1.3 to +1.5 points, where Weiss found −0.5). These are three of the four
  misses.

---

## 6. Current results, and which files are stale

These were recomputed on Dec 5 from the Dec 2 fits, and they match the numbers
in PR #11's description. They are the last two runs in
`results/outcome_runs.txt` (Dec 5, one for each world). The earlier runs in
that file used older fits.

**Cost of delaying ASK, first year, per opening (R1 / R2 vs. R0; minus means
the law raises real output):**

| | Audit world | hiring_max |
|---|---|---|
| Retail | +$19 / +$8 | −$37 / −$28 |
| Food | +$9 / +$5 | +$9 / +$5 |
| Health care | +$37 / +$81 | +$18 / +$55 |

- **Long run, per year:** between −$6 and +$6 in every case.
- The largest cost is $81, about 0.8% of a filled job's yearly surplus in
  health care.

**Who gets hired:**

- **Hires with a true record:** about 3% under R0, rising to about 4.4% under
  R2, in every sector.
- **Group B hires, R1 vs. R0:**
  - Retail −6.6% (audit), −7.0% (`hiring_max`).
  - Food −6.3% and −6.9%.
  - Health −13.7% and −7.2%.
- **Group B hires, R2 vs. R0:**
  - Retail −7.1% and −15.0%.
  - Food −7.9% and −7.6%.
  - Health −37.1% and −31.7%.

**Stale files:**

- `results/sensitivity_*.json` and `results/sensitivity_runs.txt`: from Dec 1,
  before #26. Many refits there met only 4–6 of 13 targets. The full rerun
  (86 refits, about 3–4 hours) is waiting on the decisions in Section 10.
- `CALIBRATION_PLAIN_ENGLISH.md`: still describes the two-scale screen (#18),
  which θ replaced.
- SPEC.md has stale passages that this doc corrects:
  - It says τ_screen is fitted to the +63% (lines 384–388, 931, 1034).
  - It still has the "placeholders" rows (#3, #4, #5, #8) and the "First
    results with the placeholders" section.
  - It says λ_fire is "not yet pulled".
  - It says the reward is "over the first H days".

---

## 7. Sensitivity tests **[NEW, #24]**

`sensitivity.py` moves one assumption at a time to each end of its range,
refits every sector starting from the world's own fit, and records the costs,
hires with a record, the change in group B hires, and which targets the refit
met. It runs in both worlds.

| Value | Low | High |
|---|---|---|
| Last ramp day K | 42 | 340 (straight-line ramp) |
| First-weeks output ρ₁ | 0.53 | 0.80 |
| Monthly quit rate (all sectors) | 2.0% | 4.2% |
| t_off | 1 | 7 |
| Check price | $30 | $95 |
| RR_g | felony 1.2, misd. 2.0 | felony 6.0, misd. 4.0 |
| Manager spread σ | 0.1 | 0.4 |
| m_bad, health care only | 1.0 | — |

---

## 8. What was removed or replaced

Things that are in the PDF, or that existed for a while during PR #11, and are
not in the model now.

| Gone | Replaced by | When |
|---|---|---|
| Misconduct module (λ_mis, m_mis, C_mis) | Nothing. Record holders' real costs are only the quit and firing multipliers | v4 |
| Daily withdrawal w | 1 − a | v4 |
| Fixed t_new = 2 days | Daily pile of Poisson(λ) applications | #17 |
| An employer whose world ends at day 365 | Long-run planning; the first year is reported | #23 |
| Soft-max value | Average of the noisy choice | #21 |
| h = 0.8 | h = 1 | #20 |
| ASK as a random choice | ASK forced where allowed | #10 |
| κ on the rate | κ on the odds | #7 |
| One τ, fitted | τ = 0.1, fixed | #18, #24 |
| τ_screen, a second fitted scale for the resume screen | Box attention θ | #18 added it, #24 removed it |
| 4.7% interview target (Ashby) | 14.7% callbacks among qualified applicants | #13, #22 |
| CareerPlug's raw funnel as targets | Qualified-applicant targets | #19 added them, #22 replaced them |
| t_int and t_off fitted to SHRM's 39 days | t_int fitted to JOLTS; t_off fixed; SHRM a check | #19 |
| The "hiring" world (Weiss's point estimate) | Dropped: it forces θ = 0 and every cost is $0 | #25 |
| Simulator as the output engine | Exact flows (the simulator is kept as a test) | #16 |
| π_B = 0.5, RR_g = 3 for felonies, a = 0.82, 5 resume groups, φ up to 0.08, March benefit load | Section 4 values | #1, #12, v4/#5, #11, #14, #6 |
| Placeholder values (κ = 1, π_r = β_B = 0, d_x = 0.31, α = 1, a = 0.56) | Fitted values (Section 4). They remain only as `config.py` defaults | #3, #4, #5, #8 |

---

## 9. Anya's review questions, answered

*"Correct" means the numbers back you up. Where something needs a decision, it
is in Section 10.*

### Conflicts with what we decided

**C1. Truthful answers make the check pointless.** Correct.

- With h = 1, ASK forced (#10), and ASK kept at the offered stage, the employer
  learns the true record before every hire, in every regime.
- Box attention doesn't change this. A skipped answer is asked again at the
  offer.
- So the check never changes a decision; it only costs $49 and 4 days.
- Wrongful screen-outs come out at **0.000 per 1,000 in every sector, world and
  regime** (Dec 5 run). A false alarm on someone known to be clean leaves the
  employer's belief at "no record".
- Nobody chose this combination on purpose. h = 1 (#20) was decided to avoid
  modeling lies, and its effect on the check wasn't weighed against the decision
  to keep ASK at the offer.
- Your three options are in Section 10, item 2.

**C2. V is no longer the soft max.** Correct (#21).

- The soft max adds a bonus for each noisy draw. With a free pile of
  applications, those bonuses add up.
- At a high screening noise, the employer's own value went from 232 to 448 days
  and it never hired.
- The average treats noise as mistakes, which is what we said noise is for.

**C3. explanations.md is out of date.** Correct, but that file isn't in the
repo, so we can't update it from here. Here is what it needs:

- The 2-day wait is now the daily pile (3.2).
- "570 states" is now 1,920 hiring-stage situations, plus the pile size and
  days on the job (3.1).
- The soft max is now the average (3.7).
- Add box attention (3.4) and the long-run employer (3.8).

**C4. The benchmark Action item still says "ask Spurti".** It is built.
`results/benchmark_policy.npz` is solved once per sector and regime, saved, and
re-solved automatically when its inputs change (`solver.load_or_solve_benchmark`).
The label was never cleared. It needs Spurti's OK, and then it can be closed.

**C5. ω means two things.** Correct. This doc uses θ for box attention.
SPEC.md and the code comments should be renamed to match once you agree. (σ has
a milder version of the same problem: the manager spread σ vs. σ_bad.)

### Where a decision may be wrong or something was missed

**W1. The headline result is mostly set by treating π_r as taste.** The
mechanism is right.

- Record holders cost the employer almost nothing in real terms. They quit less
  (× 0.84), felony holders are fired slightly less (× 0.94), and only
  misdemeanor holders are fired more (× 1.21).
- So the real cost of delaying ASK can only be about zero, or negative wherever
  the law stops taste-based rejections.
- Two corrections to the numbers you saw:
  1. The −$113 came from the stale Dec 1 log. On the final fits, `hiring_max`'s
     first-year costs are −$37 to +$55, and the long run is within ±$6 a year.
  2. The PDF itself said the results would report output "both with and without
     π_r and β_B". Only the real cost is printed now. Adding the employer's
     planning-side cost is a small code change.
- Whether any part of π_r is real (for example, negligent-hiring liability) is
  open: Section 10, item 1.

**W2.** Same as C1.

**W3. Retail and food miss the 7% R0 race gap.** Correct, and it is
structural.

- With θ ≈ 0.44–0.50, about half of R0 answers are skipped. On those, the
  employer falls back on its biased prior (κ ≈ 1.7–2.2).
- That gives a 24–38% gap with β_B at its floor of 0.
- It is inside 2 standard errors (±26 points) everywhere except retail in
  `hiring_max` (38%).
- One thing pulls the other way: the employer's belief check (35–43% vs. Agan
  and Starr's 87%) says κ is *too mild*. So the R0 miss suggests less
  statistical discrimination, and the belief check suggests more.
- A possible fix: when an answer is skipped, use the group-blind prior. Section
  10, item 3.

**W4. Time to fill is about 50% too long.** Correct: 48, 42 and 92 days
against 30, 33 and 59, with t_int at its 3-day minimum.

- Your two causes are the right ones: the slow pile (λ = 0.37–1.15 a day), or
  JOLTS openings ÷ hires not measuring the same thing as vacant days per hire.
- JOLTS counts openings posted at month's end ÷ hires that month, across all
  jobs, not the entry-level wait for one opening.
- Vacant days feed straight into the delay cost, so this matters. Section 10,
  item 4.

**W5. Every sector is fit to studies from other sectors.** Correct.

- Health care's fit is the most extreme: κ 4.3–4.7, felony penalty 110 days, θ
  0.78–0.93.
- α_apply (≈ 0.28 for misdemeanors, 0.05 for felonies) mostly absorbs the gap
  between Weiss's educated health-system workforce and NJ's adult population.
  It is held fixed across regimes, so its label matters for the
  counterfactuals.
- A more honest label: "everything that keeps record holders from reaching
  UTMB's offer stage, other than our employer's own screening".
- Section 10, item 5.

**W6. Retail's interview rate is stuck at 20–22%.** Correct: 20.5% (audit),
22.5% (`hiring_max`), with d_x at its maximum.

- Interviews are cheapest in retail relative to a worker's value: 0.71 days of
  surplus, against 1.4–1.5 in the other sectors. That is the likely reason the
  employer interviews freely.
- With d_x at the maximum, the resume can't get any more informative, so
  there's nothing left to make the employer pickier.
- This is reported as unreachable.

**W7. `hiring_max` needs a decision.** Agreed. It is an upper bound on box
attention, not "the" real hiring world. The honest bracket is θ = 0 ($0) up to
`hiring_max`. Section 10, item 6.

**W8. The logs are stale.** Correct on all three counts.

- The outcome log ended with a Dec 1 run. It now has a Dec 5 run on the final
  fits, which matches PR #11's description.
- The sensitivity files are from before #26.
- The employer's belief is far below 87%: 35–43% in retail and food, 60–62% in
  health care.

---

## 10. Decisions still open

Merged from PR #11's list and Anya's review. Items 1 and 2 decide what the
model says, so they come first.

1. **How to treat π_r.** Is it pure taste, or partly a real cost (for example,
   negligent-hiring liability)? Separately: should we report the employer's own
   cost next to the real one? The PDF said we would.
2. **Truthful answers vs. the check.** Pick one:
   - (a) keep h = 1 and drop ASK at the offered stage, which gives the check a
     role under R2;
   - (b) go back to h < 1;
   - (c) keep both and say the check doesn't matter.
3. **The R0 race-gap miss.** Accept it as within error, or change what a
   skipped answer does (for example, a group-blind prior)?
4. **Time to fill.** Fix the model, change the comparison, or report it as a
   known miss?
5. **Per-sector fits.** Keep them, or pool the targets and use sector data only
   where it exists? Also: rename α_apply's meaning.
6. **The two worlds.** Approve the audit world, and `hiring_max` as an upper
   bound?
7. **Smaller calls:**
   - m_bad = 1.5 in health care (no source).
   - σ = 0.2: you said "reasonable"; it is stress-tested at 0.1 and 0.4.
   - #25 and #27: you said "good" and "fine". If that's a yes, they are settled.
8. **Housekeeping, once 1–6 are settled:**
   - Rename box attention in SPEC.md and the code comments.
   - Rerun the outcomes (minutes) if the model changes, and the full
    sensitivity run (3–4 hours).
   - Update explanations.md and CALIBRATION_PLAIN_ENGLISH.md.
   - Close the benchmark Action item (built).
   - Close or drop "more sectors".
   - Fold this doc back into SPEC.md.
