# Calibration, in plain English

*A plain-language companion to SPEC.md: Changes #17–#20 and Section 4, "How the calibration runs." Written Nov 30, 2026.*

## The big picture

Right now the model's employer is a guess. We made up its settings: how much it dislikes hiring people with records, how biased it is, and so on. Calibration means turning those dials until the model's employer behaves like real employers did in the studies. Once it does, we can trust what it says about the laws.

## Change 1: applications come in piles

Before, one applicant showed up every two days. If the employer turned someone down, it sat with an empty job for two days waiting for the next one. So it said yes to almost everyone, interviewing about half its applicants. Real employers are pickier: in Agan & Starr's study, about 15 in 100 qualified applicants got a callback (see "Why qualified?" below for why we don't use CareerPlug's raw 2 in 100).

Now, every day the job is open, a pile of applications is waiting. Each sector has its own average pile size. The employer reads them one by one: interview this person, or toss it and grab the next. Tossing costs nothing while there's still paper in the pile. Only when the pile runs out does it wait a day for tomorrow's. That's how real screening works, and it lets the employer be picky.

One simplification: applications that come in while the employer is busy interviewing someone don't pile up for later. When the job opens back up, there's just one day's worth waiting. So the pile size we fit is an "effective" size, a bit smaller than reality.

## Change 2: two kinds of randomness

Real decisions are a bit random. Two employers looking at the same applicant don't always agree. The model has a setting for how random choices are.

The problem was that one setting can't fit everything:

- **Kept small, it makes screening too strict.** A person with a felony almost never gets a callback, while in Agan & Starr's study they got callbacks fairly often (people without records got 63% more).
- **Made big enough to fix that, it makes later decisions too random.** The employer starts pulling offers from clean applicants for no reason.

So now there are two settings:

- **A big one for skimming resumes,** which really is quick and noisy.
- **A small one for offers and hiring,** which are careful decisions.

## A fix found while building: randomness is mistakes, not a bonus

The usual math for random choices treats each bit of randomness as a little extra value, as if the noise were a perk. With a pile of free applications, that adds up: a noisy screener figured it was always better to toss the next application and "draw again" than to hire anyone, and it hired no one at all. Now the randomness counts as mistakes: a choice is worth what it actually gets on average. The employer still varies the same way, but noise can only cost it, never pay it.

## Change 3: everybody tells the truth

Before, the model assumed 20% of people with records lie when asked. That made the employer distrust a group B applicant's "no," which created a fake 45% race gap in the Agan & Starr audit. We decided not to model lying at all: everyone answers the record question truthfully, everywhere in the model. It's simpler, and it matches Agan & Starr's experiment.

One consequence to know: once the employer has asked, it knows the record exactly, so the background check adds nothing to its decision. The check still costs money and days, but a false alarm doesn't change the employer's mind about a clean applicant. So wrongful screen-outs are near zero, not exactly zero: a few clean applicants still lose offers to the employer's random slips, and, until the year-end fix, to health care's last weeks, when no one gets hired (first fit: 0.02, 0.16 and 3.8 per 1,000 openings in retail, food and health care). Switching lying back on later is one number in the settings.

## Change 4 (Dec 1): the employer thinks long-term

Before, the model's employer acted as if the job ended after one year. Near the end it stopped hiring, because a new hire couldn't earn back their training in the time left. In health care that dead stretch was the last 86 days. We first tried letting it plan two years ahead and counting only the first, but that just moved the problem: the further ahead the employer planned, the pickier it got, because a good worker stays for years. In retail it interviewed 2.4 people per hire when planning one year ahead and 4.6 when planning six, and the numbers kept changing.

Now the employer plans as if the job goes on forever, which is how real employers think about a permanent position. Every day it asks, "is this choice worth what an average day of this job brings me?" We still report one year: the first 365 days of a new opening, with the employer following that long-term thinking the whole time. Beside it we also show what a typical year looks like once things settle. The two differ a bit, because the first year starts with an empty job and includes training the first hire, which pays off later.

## Change 5 (Dec 1): screeners don't always act on the box

Change 2's big screening randomness had a side effect: a screener random enough to call back felony applicants as often as Agan & Starr saw wasn't picky enough to call back only 14.7% of applicants. The model called back 16–34%.

So screening is now careful again (the same small randomness as later decisions), and a new setting does the job instead: **how often the employer acts on a record answer it gets before the offer.** The rest of the time it skips past the answer, judges the applicant like anyone else, and only learns the record after the offer, as under the strict law. Under NJ's law the same goes for the question asked after the interview.

**Two worlds.** The new setting and the bias setting can be matched to two different kinds of evidence:

- **The audit world:** Agan & Starr's résumé experiment (the +63% and the 43% race gap), as before.
- **The real hiring world:** Weiss's hospital (offers to people with records barely moved when the box came off) and Doleac & Hansen (Black men's hiring fell about 7%).

One catch: the model can't make offers to people with records *fall* when the box goes, which is what Weiss's best guess says. Matching it would mean screeners never act on the box, and then the law costs nothing at all, which we know without running anything. So the real hiring world uses the top of Weiss's uncertainty range instead, the most attention his data allow, which gives an upper bound on the law's cost.

## How the calibration works

Each sector (retail, food, health care) gets its own settings, but they're all fitted to the same published numbers. Each setting gets matched to the one number it affects most:

- **How many applications come in per day:** matched to how many *qualified* applicants it takes to make one hire: about 17 in retail, 27 in food and 26 in health care.
- **How much a resume tells you:** matched to the share of qualified applicants who get an interview, Agan & Starr's 14.7%. These two are fitted together because they push on the same numbers.

Why "qualified"? CareerPlug's raw numbers (153 applicants per hire, about 2% interviewed) count every click-to-apply, including people who are obviously unqualified. In our model every applicant is a real candidate, and no employer reads 153 real candidates to make one hire, so the model could never get there. Agan & Starr's 14.7% callback rate is for qualified applicants, and CareerPlug's interview-to-hire rate (39%, 25%, 26%) isn't affected by junk applications. Combining them gives the qualified numbers above, and says about 82–88% of CareerPlug's applications are unqualified.
- **How often people accept offers:** matched to Weiss finding that 54.2% of people with no record actually started work.
- **How likely people with each kind of record are to apply:** matched to the share of offers that went to people with records (1.9%, 4.2% and 0.6%).
- **How much the employer dislikes each kind of record:** matched to how much less often record holders started work than everyone else (83%, 86% and 74% as often).
- **How often screeners act on the box:** matched to the +63% callback boost for having no felony (see Change 5).
- **The group penalty:** matched to Agan & Starr's 7% race gap when employers could ask on the application.
- **The bias:** matched to the 43% race gap after the law stopped them asking.
- **The interview wait:** matched in whole days to each sector's JOLTS time to fill (30, 33 and 59 days).

A few things stay fixed and don't get fitted:

- the offer wait (3 days);
- the randomness for later decisions;
- how often people admit records outside the audit;
- the false-alarm rate on background checks;
- everything else that comes straight from data.

## How it finds the values

It's like tuning a guitar. Tighten one string until it's in tune, move to the next, then come back around. Tuning one string nudges the others a little, so you keep cycling until everything is in tune, or give up after 10 rounds.

**Managers aren't all the same.** When a background check turns up a record, some managers cancel the offer and some shrug. Weiss's start rates are averages over many managers. The model used to have one all-or-nothing manager, so to match an average it had to sit exactly on the fence, and the slightest nudge tipped it over. Now each manager's dislike is a bit higher or lower than the average (by about 20%, an assumption we stress-test at 10% and 40%), so raising the average dislike lowers the start rate gently.

**How close is close enough?** Each study number comes with its own margin of error. Only about 140 people with felonies got offers in Weiss's data, for example, so their start rate is uncertain by about ±8 points. We call a fit consistent with a study when it lands within 2 standard errors of the study's number (or within our own tolerance, when the study doesn't give an error). The tuner still aims at the exact number; the margin only decides whether a near miss counts as disagreeing with the data.

Each setting is searched by "too high? go lower; too low? go higher," halving the range each time. Each setting has sensible limits, so a record penalty can't go over 300 days. Close enough counts as hit, like being within 1% of the target.

If a number can't be hit even at a setting's limit, the setting stays at the limit and the miss gets reported clearly. We never quietly trade one target off against another.

One honest flag: the bias might come out below 1. That would mean employers underestimate group B's records, which contradicts Agan & Starr's finding that employers wildly overestimate them. If that happens, it gets reported instead of forced.

## Speed and where results go

- **Speed:** each sector takes about 20 minutes, and the three run at the same time.
- **Results file:** everything gets saved in `results/calibration.json`, with the fitted values, what each target hit, any misses and the date. It also records the settings it was fitted with, so if someone changes the inputs later, it'll say the fit is out of date.
- **Readable summary:** each run adds a summary to `results/calibration_runs.txt`.
- **Outcome report:** it uses each sector's fitted values. The solver's own log keeps the old placeholder values, but the outcome report already shows the delay costs, so nothing is lost.

## Checks afterward

After fitting, we compare the model against numbers it wasn't fitted to:

- **The 5.4% of hires who have a record.**
- **Doleac & Hansen's drop in group B employment** after the law (−5.1%, or −7.4% in the Northeast).
- **The employer's belief about group B's records,** against Agan & Starr's 87%.
- **SHRM's 39-day time to fill.**
- **Weiss's tiny change in offers to record holders** when the box was removed.

These are the real test. Hitting the targets we tuned to proves nothing on its own.

## Tests

- **A "can it find its way back" test.** Pick some settings, see what numbers they produce, hand those numbers to the calibration and check it finds the original settings.
- **A test that impossible targets get reported.**
- **Direction checks for every setting.** Turning up the record penalty has to lower the start ratio, and so on.

## Caveats

- **CareerPlug is one company's data:** small businesses, one year.
- **Its restaurant numbers disagree with each other in two places in the report.** The summary table is used, because its numbers add up.
- **The pile simplification** described above.
