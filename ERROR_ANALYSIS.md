# Where the detectors made mistakes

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

## What happens if we update the threshold?

We replayed the five existing LightGBM runs on weeks 22–64. Each week, the updated policy sets the threshold to the 99th percentile of scores from benign files in four earlier weeks. We leave five complete weeks between that history and the decision. For week 22, the calibration history is weeks 13–16. Both policies score exactly the same future files with the same model weights.

| Policy | False alarms per 10,000 benign files | Misses per 10,000 malicious files |
|---|---:|---:|
| Keep the original threshold | 288 | 287 |
| Update weekly with delayed labels | 117 | 566 |

Updating the threshold traded about **171 fewer false alerts per 10,000 benign files** for **279 additional misses per 10,000 malicious files**. All five seeds showed both effects. The two columns have different denominators. To estimate a total deployment cost, each rate needs its population size and error cost. These 43-week averages cover a different period from the eight-week windows above.

This policy was specified after inspecting drift on this benchmark. The delay bounds the age of the files used for calibration. The release does not provide the date each individual label became available, so the replay assumes older benign labels could be used after that delay. An independent period with timestamped label availability is needed to test deployment performance. [Replay code](analysis/threshold_replay.py) · [All 215 seed-week records](results/report/threshold_replay.csv)

## Checks that changed the interpretation

| Finding | Consequence for the results |
|---|---|
| An early Win64 comparison scored the challenge set across file types. | Restricting to Win64 files first seen after calibration left 756 files in the long-gap comparison. The original mixed-format ranking was discarded. |
| Random validation in the ordinary setup also changes the training files. | LightGBM’s random-minus-temporal log-loss difference changed from −0.0019 to +0.00295 when the two modes used identical training rows. Both matched XGBoost arms use CPU training. |
| Six benign Win64 test files have a UTC first-submission date one day before the start of their assigned dataset week. | The release’s week assignments were retained. All six stay inside the evaluation period under both splits. The discrepancy affects weekly attribution. |
| A 0.1% calibration target is poorly resolved on small cohorts. | With 500 benign ELF calibration files, even one false alarm represents 0.2 percentage points. Tables omit the strict operating point for ELF, APK and PDF. |
| One Win64 family contributes 5,557 of 260,000 malicious evaluation files. | Removing it moves TabM above XGBoost and CatBoost at the strict threshold. It was selected after examining model disagreements, so this is a sensitivity check on this cohort. |

The Win64 metadata checks can be repeated with `python analysis/check_index.py /path/to/index` after data preparation. The command checks retained SHA-256 identifiers across all three source indexes and compares UTC submission dates with assigned weeks. [Index check](analysis/check_index.py)

## What the evidence supports

The matched validation experiment isolates training-row composition for two models on one time split. The selected configuration includes hyperparameters and the early-stopping iteration. Both methods kept LightGBM ahead by mean future log-loss. The six formats share a benchmark, and the five seeds share the same future weeks. A second time origin with the same training volume would provide a stronger test of generalisation.

Every model had the same number of tuning trials on Win64. Trial runtime and search spaces differ. Reusing those settings on the other file types measures transfer from Win64. Format-specific tuning could change their ranking.

The weekly intervals resample blocks of four weeks after averaging seeds. Challenge intervals resample individual files, so shared campaigns can make them too narrow. The reported pairwise intervals are exploratory and unadjusted for the number of comparisons. A reviewer can inspect every training-run metric in the repository. Full prediction-level replication requires the local archives or a new training run. [Full report](REPORT.md) · [Paired differences](results/report/results.md)
