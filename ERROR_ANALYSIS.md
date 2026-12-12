# Where the detectors made mistakes

With identical training rows, temporal validation produced lower future log-loss for LightGBM at both training dates. XGBoost favoured temporal validation at the first date and random validation at the second. Each comparison used five seeds and a 20-week evaluation window. [Two-date results](REPORT.md#57-matched-validation-at-two-training-dates)

## The cost of a frozen threshold

Each model learned from weeks 1–8 of Win64 and set its own alert threshold on the benign files of weeks 11–12, targeting a 1% false-positive rate. The table compares the first eight and last eight weeks of evaluation. Each cell is the average weekly rate over five seeds, scaled to a common denominator.

| Model | False alarms per 10,000 benign files, early → late | Misses per 10,000 malicious files, early → late |
|---|---:|---:|
| LightGBM | 181 → 331 | 148 → 280 |
| XGBoost | 176 → 325 | 158 → 284 |
| CatBoost | 182 → 326 | 161 → 279 |
| MLP | 155 → 227 | 195 → 356 |
| TabM | 181 → 279 | 138 → 281 |

MLP had the fewest late false alarms and the most late misses. LightGBM exceeded its calibration target in all 52 evaluation weeks after averaging the five seeds. The preferred trade-off depends on the prevalence of malicious files and the cost of each kind of mistake. [Reproduce the table](analysis/review.py)

## Does the choice of eight weeks drive the result?

We compared the first and last *k* weeks for every integer from 4 to 26. The longest setting splits the year in half. At each width the two windows are disjoint. Each cell gives the **change in false alarms per 10,000 benign files** at eight weeks (last minus first), followed by the number of widths at which the change was positive. Each model kept its own threshold calibrated to a 1% false-positive rate.

| Format | LightGBM | XGBoost | CatBoost | MLP | TabM |
|---|---:|---:|---:|---:|---:|
| Win64 | +149.9 (23/23) | +148.6 (23/23) | +143.0 (23/23) | +71.9 (23/23) | +98.7 (23/23) |
| Win32 | +138.2 (20/23) | +136.5 (19/23) | +121.2 (18/23) | +44.6 (16/23) | +60.2 (16/23) |
| .NET | +402.6 (23/23) | +396.7 (23/23) | +383.1 (23/23) | +308.9 (23/23) | +360.9 (23/23) |
| APK | +256.0 (22/23) | +235.4 (20/23) | +262.7 (23/23) | +330.2 (23/23) | +278.1 (23/23) |
| ELF | +1730.0 (23/23) | +1621.7 (23/23) | +1570.0 (23/23) | +1553.3 (23/23) | +1805.0 (23/23) |
| PDF | -90.8 (0/23) | -90.8 (0/23) | -38.3 (3/23) | -61.7 (3/23) | +2.5 (5/23) |

* **Win64.** All five models had more false alarms late in the year for every width. This also held within every training seed. LightGBM's difference fell from about +150 with eight-week windows to +81 when comparing the two halves of the year.
* **PDF.** Four of the five models went the other way at eight weeks. TabM's small positive change depended on the window choice. A summary pooled across formats would hide this exception.
* **Win32.** All five models had positive differences at eight weeks, but changing the width reversed the sign at least once for each model.

We give each week the same weight within a seed, then average the paired changes across five seeds for Win64 and three elsewhere. The 100 runs share one benchmark and the widths reuse weeks. These are exploratory sensitivity checks. The counts in parentheses measure consistency across choices of window, with no claim of statistical significance or steady week-by-week growth. The ELF cohort has only 500 benign calibration files. The 1% target there depends on roughly five files.

Run `python3 analysis/window_check.py --check --csv windows.csv` to verify the table and export all 690 comparisons with the early and late rates, paired seed ranges and seed counts. The script reads only the archived weekly records. [Analysis code](analysis/window_check.py)

## What happens if we update the threshold?

We replayed the five existing LightGBM runs on weeks 22–64. Each week, the updated policy sets the threshold to the 99th percentile of scores from benign files in four earlier weeks. We leave five complete weeks between that history and the decision. For week 22, the calibration history is weeks 13–16. Both policies score exactly the same future files with the same model weights.

| Policy | False alarms per 10,000 benign files | Misses per 10,000 malicious files |
|---|---:|---:|
| Keep the original threshold | 288 | 287 |
| Update weekly with delayed labels | 117 | 566 |

Updating the threshold traded about **171 fewer false alerts per 10,000 benign files** for **279 additional misses per 10,000 malicious files**. All five seeds showed both effects. The two columns have different denominators. To estimate a total deployment cost, each rate needs its population size and error cost. These 43-week averages cover a different period from the eight-week windows above.

This policy was specified after inspecting drift on this benchmark. The delay bounds the age of the files used for calibration. The release does not provide the date each individual label became available, so the replay assumes older benign labels could be used after that delay. An independent period with timestamped label availability is needed to test deployment performance. [Replay code](analysis/threshold_replay.py) · [All 215 seed-week records](results/report/threshold_replay.csv)

## How sensitive is the frozen threshold?

The strict 0.1% calibration target on Win64 depends on about ten of 10,000 benign files. We resampled these 10,000 files with replacement 2,000 times, using the same file indices across the five LightGBM seeds. In each draw we reset the thresholds, scored the original 52 future weeks, averaged the weekly rates for each seed and then averaged the seeds. The ranges are the central 95% of those paired means.

| Calibration FPR target | Observed future FPR | Calibration-only range | Observed future detection | Calibration-only range |
|---|---:|---:|---:|---:|
| 1% | 2.68% | 2.28–3.12% | 97.37% | 97.00–97.68% |
| 0.1% | 0.30% | 0.22–0.43% | 89.03% | 86.90–90.90% |

These ranges measure sensitivity to file sampling within the two observed calibration weeks. The calculation treats those files as exchangeable and holds the trained models and future files fixed. Temporal shifts, correlated files within campaigns, and model selection introduce other sources of uncertainty. [All five seeds and their paired mean](results/report/calibration_sensitivity.csv) · [Calculation](analysis/calibration.py)

## Checks that changed the interpretation

| Finding | Consequence for the results |
|---|---|
| An early Win64 comparison scored the challenge set across file types. | Restricting to Win64 files first seen after calibration left 756 files in the long-gap comparison. The original mixed-format ranking was discarded. |
| Random validation in the ordinary setup also changes the training files. | LightGBM’s random-minus-temporal log-loss difference changed from −0.0019 to +0.00295 when the two modes used identical training rows. Both matched XGBoost arms in the original 52-week comparison used CPU training. Both dates in the follow-up used CUDA. |
| Six benign Win64 test files have a UTC first-submission date one day before the start of their assigned dataset week. | The release’s week assignments were retained. All six stay inside the evaluation period under both splits. The discrepancy affects weekly attribution. |
| A 0.1% calibration target is poorly resolved on small cohorts. | With 500 benign ELF calibration files, even one false alarm represents 0.2 percentage points. Tables omit the strict operating point for ELF, APK and PDF. |
| One Win64 family contributes 5,557 of 260,000 malicious evaluation files. | Removing it moves TabM above XGBoost and CatBoost at the strict threshold. It was selected after examining model disagreements, so this is a sensitivity check on this cohort. |

The Win64 metadata checks can be repeated with `python analysis/check_index.py /path/to/index` after data preparation. The command checks retained SHA-256 identifiers across all three source indexes and compares UTC submission dates with assigned weeks. [Index check](analysis/check_index.py)

## What the evidence supports

The matched validation experiment holds training rows fixed within each date. Each validation sample influenced both hyperparameter selection and the stopping iteration. For XGBoost the direction changed on the second date at the same training volume and on the same GPU backend. Both windows belong to EMBER2024, and the five seeds share the same future files. A separately collected period would test generalisation beyond this benchmark.

For the two XGBoost finalists at each date, the direction also changed with the tree count fixed at 1,000. It persisted when both configurations used the temporal finalist's count and when both used the random finalist's count. The chosen configurations therefore account for a date-dependent difference even after controlling for ensemble size. Which individual hyperparameters or changes in the file population explain it remains open. [Crossed tree counts](REPORT.md#58-xgboost-with-controlled-tree-counts)

Every model had the same number of tuning trials on Win64. Trial runtime and search spaces differ. Reusing those settings on the other file types measures transfer from Win64. Format-specific tuning could change their ranking.

The weekly intervals resample blocks of four weeks after averaging seeds. Challenge intervals resample individual files, so shared campaigns can make them too narrow. The reported pairwise intervals are exploratory and unadjusted for the number of comparisons. The repository includes all training-run metrics and individual predictions for the five long-gap Win64 LightGBM seeds. Prediction-level replication for the other runs requires the study archives or retraining. [CPU verification instructions](README.md#check-the-numbers-on-a-laptop) · [Paired differences](results/report/results.md)
