# Nine NEET-UG 2024 centres had more top scorers than random allotment allows, and all nine scored higher across the whole range of marks

In July 2024 the Supreme Court made the National Testing Agency (NTA) publish the marks of all 2,333,162 NEET-UG candidates, centre by centre. Tested against the rest of its own city, 9 of 4,656 centres have more candidates in the national top 1% than random allotment allows, and every one of them is also shifted at its 10th and 25th percentiles, which is what a stronger cohort allotted together produces. Only one, R.K. University Unit-1 in Rajkot, also has more top scorers than its own middle half predicts; the totals cannot say why. The method is exact tests under random allotment with a design-effect allowance and false discovery control, plus planted fake frauds to measure what the screen can catch, all registered before any marks were analysed.

![Twelve panels, each a flagged centre's marks against the rest of its city; the first nine sit to the right of their city at the bottom of the range as well as the top](results/figures/flag_profiles.png)

Each panel is one flagged centre (outline) against the rest of its city (grey), marks out of 720. The first nine are the registered flags. The last three, Jehanabad, Kondagaon and Moradabad, are flagged only by the tail-beyond-the-bulk test added after the first results. Made by `src/fairexams/validate.py`.

## The question

NEET-UG decides admission to every medical college in India. In 2024 the paper was photographed at a centre in Hazaribagh and shown to paying candidates there and in Patna. The court refused a re-test after comparing three cities' success rates with earlier years, and ordered the centre-wise release. It is the only one: by October 2026 NTA had published no centre-wise results for 2025, or for the June 2026 re-exam held after the May 2026 paper was cancelled over another leak. So this file is the one chance to ask how far public marks can go. Can they pick out a centre whose results are inconsistent with random allotment, and what size of fraud could they catch at all? Two smaller questions ride along: how concentrated top scores are across exam cities, and how many ranks a single question moves.

## The data

NTA's release of 20 July 2024 is one PDF per centre with each candidate's serial number and total marks; no names, roll numbers or subject marks. The pipeline reads a public CSV parse of those PDFs ([PardhavMaradani/neet-2024-center-marks](https://github.com/PardhavMaradani/neet-2024-center-marks), no licence) only after checking it against NTA's own files. The (serial, marks) pairs of 112 centres match exactly: 100 drawn at random plus every centre on the validation lists, 57,078 candidates. So do all 9 flagged centres. The file holds 4,750 centres and 566 exam-city names, 14 of them abroad.

The file reproduces every figure the Supreme Court cited in *Vanshika Yadav v. Union of India* (2024 INSC 568), exactly: Hazaribagh's 2,733 candidates with 126 at 577 marks or more and 58 at 622 or more, Patna's 48,643 candidates in 70 centres, Godhra's 2,484 in 2 centres. It also matches four of five other published figures, including the 61 candidates on 720 before the July 2024 revision of one physics question. The fifth is NTA's count of 571 cities; the release merges some names (Delhi and New Delhi), so it has fewer.

District development comes from the NFHS-5 district factsheets (IIPS and ICF, 2019-21), compiled by [jvargh7/nfhs5_factsheets](https://github.com/jvargh7/nfhs5_factsheets) (MIT). No raw data is committed: `make data` downloads it and records a checksum for every file. Everything in `results/` is an aggregate by centre, city, district or score; no file holds a candidate-level row.

## How it works

Candidates choose a city; NTA's software allots the centre within it. If allotment is random, each centre is a random draw from its city's candidates, and city-level differences (coaching hubs, wealth, language) cancel by design. The number of top-1% scorers (658 marks or more) at a centre then follows a hypergeometric distribution, and Fisher's exact test compares the centre with the rest of its city. The 94 cities with a single centre cannot be tested this way.

Real allotment may group candidates, for example by paper medium. The registered screen allows for that with the Kish design effect, 1 + (n - 1) rho, where rho is the intra-class correlation of top-1% status within cities. Discrete p-values become z-scores through the randomised probability integral transform, and Benjamini-Hochberg holds the false discovery rate at 0.05. The registered flag is a design-effect q-value of 0.05 or less.

To measure what the screen can catch, fake frauds were planted in the real data and the screen rerun, 400 times per cell, an idea borrowed from exoplanet surveys. A centre fraud gives some candidates at one centre marks drawn from the national top 1%. A city leak spreads them across a city's centres, as the 2024 leak did. A blind list of the centres in the 2024 court and CBI record was written down before the marks were opened, with a prediction: none of them would be flagged for excess, because the leak's beneficiaries were spread across centres by NTA and the Godhra plan never ran.

Four analyses were added after seeing results and are labelled as additions in [`DEVIATIONS.md`](DEVIATIONS.md). The most important is the tail beyond the bulk: a normal fit to a centre's middle half predicts its top-1% count, so a centre whose whole distribution is shifted is not flagged, while one with extra top scorers on top of its own bulk is. Another reruns the screen with 50 random seeds, because randomised p-values make borderline flags depend on the draw.

## What it found

Top scorers are spread almost as if by lottery. The intra-class correlation of top-1% status within cities is 0.0004, and the empirical null widens with centre size at a slope of 0.0005, close to it, as the registered model predicts. Average marks are different: their correlation is 0.018, so allotment groups stronger and weaker candidates far more than the top-scorer test alone would suggest.

The registered screen flags 9 centres as anomalous under random allotment: six in Haryana and three in Gujarat. All 9 are shifted at their 10th and 25th percentiles too, by a median of 27 marks. At Delhi Public School, Rewari, the median candidate scored 434 against 234 in the rest of the city. A boost to some candidates raises the top of a distribution; it does not move the bottom. Six of the 9 flags hold under all 50 seeds and the weakest holds 18% of the time.

Under the tail-beyond-the-bulk test, one of the 9 remains. R.K. University Unit-1 in Rajkot, the largest centre in the data with 1,968 candidates, has 93 top-1% scorers where random allotment within Rajkot predicts 38.2 and its own middle half predicts 34.7, under every seed. Its very top is not unusually extreme: 12.9% of its top-1% scorers reached 699 or more, against 10.1% nationally (p = 0.22). A strong sub-cohort allotted together and a boost to some candidates fit these totals equally well. Only item-level answer data, which NTA holds, can separate them, and no finding of misconduct is made about this or any centre.

The blind test passed as registered. None of the five named incident centres is flagged for excess or for deficit. Oasis School in Hazaribagh, where the paper was photographed, has 5 top scorers against 4.6 expected. Hazaribagh as a whole has 18 candidates in the national top 1%, so at most 18 of the roughly 125 beneficiaries the CBI counted there can have reached it.

That miss is what the detection limits predict. At 80% detection the screen needs about 10 boosted candidates at a centre under 250, 20 at centres of 250 to 749, and 40 at 750 or more. A leak spread across a city is a different matter: a within-city test compares each centre with a city that has been lifted too. Only a between-city funnel plot sees it, and only when it is large. Had Hazaribagh's 125 scored like the national top 1%, the funnel would have caught it in every simulation; had they scored like the top 10%, in none. A Patna-scale leak of about 30 candidates is invisible to every test here.

Serial numbers carry no seating information (pooled lag-1 z = 0.10 across 4,746 centres), so the registered pathway for that case applies and no room-level analysis is possible. Of the 25 states with ten or more testable centres, allotment is close to a lottery in 12 and strongly grouped in 9, and across the 12 states that offer a regional-language paper, the share of candidates taking one tracks the grouping (Spearman 0.69). NTA prints a separate booklet for each medium. That analysis was added after the first results and rests on state-level shares, so it is suggestive.

Top scores are concentrated. Ten cities hold 31% of the national top 1% with 14% of candidates; Sikar alone has 1,563. District development predicts mean marks (Spearman 0.48, interval 0.41 to 0.54) but barely predicts the top-1% share (0.18, interval 0.09 to 0.26). The registered prediction, a positive correlation with mean marks, the share above the median and the top-1% share, holds.

Ranks are finer than the measurement behind them. At 577 marks, the court's seat line near rank 108,000, one question answered right instead of wrong moves a candidate 6,006 places, and 1,428 candidates share a total of exactly 600.

## What it does not show

Totals only. Without item responses, a strong cohort and a boosted one look alike, and a leak spread across a city is invisible within it. A flag is a reason to review, never evidence of misconduct; centre names appear only because NTA published them by court order.

The design-effect allowance uses one national rho for top-1% status, while grouping is uneven across states, so the screen is noisier exactly where grouping is strongest.

District development describes the exam city's district, not where candidates live, and NFHS-5 predates the exam by three to five years. These are correlations between places, not people.

The registered confirmatory run on the 2026 re-exam could not happen, because no centre-wise release for it existed when the report was written. The work has not been peer reviewed.

## Run it

Needs `pdflatex` for the report and an internet connection.

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make all      # download, verify against NTA's PDFs, panels, every analysis, figures, explorer, report
make test     # unit tests
```

The same screen runs on any exam's centre-wise results: a CSV with one row per candidate and the columns `centre`, `city` and `marks`. It writes every centre's statistics, the flags, a funnel plot and a plain-language summary of what a flag does and does not mean. On a synthetic exam of 165,381 candidates with 30 boosted candidates planted at one centre, it flags that centre on both lists under every seed, while the exact test without the design effect would raise 13 alarms instead of 2.

```
PYTHONPATH=src .venv/bin/python -m fairexams.monitor --simulate --out monitor_demo
PYTHONPATH=src .venv/bin/python -m fairexams.monitor --input marks.csv --out monitor_out
```

## What is in here

```
PREREGISTRATION.md          every test, threshold and prediction, committed before the marks were analysed
DEVIATIONS.md               four additions and two corrections, dated, with reasons
DATA.md                     sources, licences, verification
validation/                 blind list of incident centres, the court's figures, NTA's published tables
src/fairexams/              the pipeline, one module per stage; monitor.py is the reusable screen
results/numbers.json        every number in the report
results/tables/, figures/   aggregate tables and figures
report/report.pdf           the 15-page report, "Do the Figures Speak?"
docs/index.html             offline explorer: every centre, city and state
tests/                      unit tests
```

Data credit: National Testing Agency (court-ordered release, 20 July 2024), parsed by PardhavMaradani; NFHS-5 (IIPS and ICF) via jvargh7/nfhs5_factsheets; Supreme Court of India, 2024 INSC 568. Code and derived aggregates are MIT licensed, by Sanjana Maini.
