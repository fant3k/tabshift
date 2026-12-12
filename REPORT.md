# Tabular models under temporal drift: a time-aware benchmark on EMBER2024 malware

## Summary

We evaluated five tabular classifiers on six file formats in EMBER2024. The main experiment fits on eight weeks, uses four more for model selection and threshold calibration, then follows the frozen detector for 52 weeks. The original study includes 176 primary runs and five TabM sensitivity runs. The two-date comparison adds 30 runs. A subsequent XGBoost experiment crosses the finalists' tree counts using 20 refits.

* **Alert volume changed while ranking remained strong.** On Win64, LightGBM flagged 1.81% of benign files in the first eight evaluation weeks and 3.31% in the last eight. AUC moved from 0.9985 to 0.9958.
* **The effect of validation depended on the model and training date.** On two disjoint 20-week evaluation windows, temporal validation gave LightGBM lower future log-loss at both dates. XGBoost favoured temporal validation at the first date and random validation at the second. Both arms used the same training files within each date. [Two-date comparison](#57-matched-validation-at-two-training-dates)
* **Model rankings depended on the evaluation cohort.** On the 607 .NET challenge files, CatBoost detected 51.5%, TabM 42.0% and XGBoost 26.5% at thresholds calibrated to 1% false positives. Their realised weekly false-positive rates were 4.8%, 4.8% and 5.2%. On the Win64 challenge, XGBoost led CatBoost by 3.5 percentage points at the same nominal operating point.

The complete tables include sample counts, realised false-positive rates and paired intervals. On Win64 LightGBM, resampling the 10,000 benign calibration files at the strict threshold gave a realised FPR range of 0.22–0.43% and a detection range of 86.90–90.90% across the central 95% of draws of the five-seed mean. [Calibration sensitivity](ERROR_ANALYSIS.md#how-sensitive-is-the-frozen-threshold) · [Experiment tables](results/report/results.md)

## 1. Question

TabM proposes a parameter-efficient ensemble of neural networks for tabular data. TabReD examines how validation design affects model comparisons when deployment data arrive later than training data. TESSERACT investigates temporal bias in malware evaluation. We bring these questions together on EMBER2024 and track two quantities a frozen detector produces every week, detections and false alarms.

1. How do detection rate and false-alarm rate change as the gap between training and use grows from one week to a year?
2. Do current tabular neural networks (MLP, TabM) hold up as well as gradient-boosted trees (LightGBM, XGBoost, CatBoost) under that drift?
3. How well does each model catch *evasive* malware, files that commercial antivirus engines missed when they first appeared?
4. Does choosing hyperparameters on a random hold-out, instead of on later weeks, mislead model selection?

## 2. Data

EMBER2024 (Joyce et al., KDD 2025) describes 3.2 million files first seen on VirusTotal between
24 September 2023 and 14 December 2024, in 64 weekly batches. Each file is given as 2,568
static features computed by the dataset's own extractor (byte histograms, byte-entropy
histogram, strings, PE header, sections, imports, exports, data directories, Rich header,
Authenticode), and a benign or malicious label. The benchmark also ships a *challenge set*
of 6,315 malicious files that evaded antivirus detection at first submission.

| file type | files used | per week | evasive files | notes |
|---|---|---|---|---|
| Win64 | 639,993 | 10,000 | 814 | main study |
| Win32 | 640,000 | 10,000 | 3,225 | subsampled from 30,000 a week, label-balanced |
| .NET | 319,953 | 5,000 | 829 | |
| APK (Android) | 256,000 | 4,000 | 256 | |
| PDF | 64,000 | 1,000 | 805 | |
| ELF (Linux) | 31,989 | 500 | 386 | |

The benchmark samples roughly equal numbers of benign and malicious files per week. Each rate uses its own class as the denominator. Estimating the precision or alert volume of a deployed detector would also require its prevalence and population mix.

**Data checks.** Three findings shaped the pipeline:

* **Duplicate records** were observed throughout the downloaded Win64 release (64 of 64 weekly files). The two copies differ
  only in two metadata fields that are not features. The official vectorizer writes both, and
  the official training script validates on a random 10% of rows, so copies of training files
  land in its validation set. All experiments here keep one row per file.
* **SHA-256 overlap.** The retained Win64 training and test indexes and the separate challenge index have zero pairwise overlap by file hash. Six benign Win64 test dates fall one day before their assigned week in UTC. Both evaluation protocols still place all six in the test period.
* **Exact feature twins** (different files with identical feature vectors) are negligible: 3 of
  519,993 long-gap evaluation files, all benign, have a twin in the combined fit and validation weeks.

## 3. Protocol

The temporal protocol divides the 64 weeks into four consecutive blocks. Section 4 describes the random-validation controls.

| block | use | long-gap split | official split |
|---|---|---|---|
| fit | training | weeks 1–8 | weeks 1–44 |
| val | early stopping, hyperparameter selection | 9–10 | 45–48 |
| calib | fixing the alert thresholds | 11–12 | 49–52 |
| eval | scored week by week | 13–64 (up to 52 weeks later) | 53–64 (up to 12 weeks later) |

The official protocol uses the benchmark’s test boundary at week 52. Its model fits on 44 weeks. The long-gap protocol fits on eight weeks and measures up to a year after calibration. The two protocols differ in training volume and calendar period.

**Fixed thresholds.** A deployed detector turns a score into an alert with a threshold, and
false alarms are costly: at 1% false positives, a product scanning a million clean files a
day blocks 10,000 of them. Thresholds are therefore set on the benign files of the calib
weeks, at 1% and 0.1% false positives, and then frozen. On every later week two numbers are
reported at each threshold: the **detection rate** (TPR, share of malicious files above it)
and the **realised false-positive rate** (FPR, share of benign files above it). ROC AUC is
also reported, but it is threshold-free and, as shown below, hides most of what changes.

**Evasive files** are scored with the same frozen thresholds, only for the file type the model
was trained on, and only if first seen after the calib weeks.

**Uncertainty.** The main Win64 configurations use five seeds and the other file types use three. We average across the available seeds for each week or challenge file, then draw four-week moving blocks for weekly intervals or resample files for challenge-set intervals. Paired comparisons use the same weeks or files for both models. The 95% intervals are conditional on the observed seeds. Tables give the between-seed standard deviation separately. Files from a single campaign may be correlated.

## 4. Models and tuning

| model | family | implementation |
|---|---|---|
| LightGBM | gradient-boosted trees | `lightgbm` 4.7, CPU, native categorical handling of the 7 columns the benchmark marks categorical |
| XGBoost | gradient-boosted trees | `xgboost` 3.4, `hist` on GPU for the main runs, CPU for the original 52-week matched control, GPU for both 20-week windows |
| CatBoost | gradient-boosted (oblivious) trees | `catboost` 1.2, GPU |
| MLP | neural network | PyTorch, ReLU blocks with dropout |
| TabM | neural network, parameter-efficient ensemble of 32 MLPs | `tabm` 0.0.3 |

The neural networks receive each feature through a quantile transform to a normal
distribution, fitted on the fit weeks only, because many features are heavy-tailed counts
spanning six orders of magnitude; constant columns are dropped. Trees use raw values. All
models stop early on validation log-loss.

**Equal tuning budget.** Hyperparameters are chosen with Optuna's TPE sampler, with the same
number of trials for every model (25 on the long-gap split, 12 on the official split) and the
same objective, validation log-loss. Evaluation weeks are never used for tuning. For the
official split, tuning trains on the last 22 fit weeks (weeks 23–44) to keep the cost of a
trial manageable; final runs then train on all 44. Settings tuned on Win64 are reused for the
other file types.

**Sanity check of the TabM set-up** (`repro_tabm.py`). Before trusting a TabM result on new data,
the same code is run where the answer is known: higgs-small from the TabM paper, with the
authors' train/validation/test split and their tuned hyperparameters
(`paper/exp/tabm/higgs-small/0-evaluation/0.toml` in yandex-research/tabm), against their
published test accuracy over 15 seeds.

| variant | test accuracy |
|---|---|
| published (15 seeds) | 0.7394 ± 0.0017 |
| the authors' training loop, re-implemented here (2 seeds) | 0.7396 ± 0.0001 |
| this project's TabM code, authors' hyperparameters (2 seeds) | 0.7377 ± 0.0013 |
| this project's code with per-member batches and gradient clipping (2 seeds) | 0.7375 ± 0.0011 |

On higgs-small, the re-implemented author-style loop averaged 0.73955 accuracy across two seeds, compared with the published 15-seed mean of 0.73945. The main project loop averaged 0.73766. On EMBER Win64, we then changed two settings together in the project loop, per-member batches and gradient clipping. Across the same five seeds, mean weekly detection at the strict threshold was 86.33%, compared with 86.62% for the original loop. The realised false-positive rate rounded to 0.29% for both. This estimates the joint effect of the two settings in this experiment.

**Random versus temporal validation.** In the ordinary random hold-out, both the training and validation rows change. Training can include recent files from weeks 9–10. In the matched control, both modes fit on the same subset of weeks 1–8. For model selection, one uses weeks 9–10 and the other uses a fixed hold-out from weeks 1–8. All modes share calibration and evaluation data.

## 5. Results

The tables report means over seeds. Intervals use the resampling units in section 3. The full results contain every planned model, format and seed. [Tables and paired comparisons](results/report/results.md)

### 5.1 False alarms at a frozen threshold

![Win64 long-gap drift](results/report/drift_Win64_longgap.png)

| model (Win64, long gap) | ROC AUC, first → last 8 weeks | realised FPR at the 1% threshold | detection at the 0.1% threshold |
|---|---|---|---|
| LightGBM | 0.9985 → 0.9958 | 1.81% → 3.31% | 92.8% → 89.9% |
| XGBoost | 0.9985 → 0.9958 | 1.76% → 3.25% | 91.9% → 88.6% |
| CatBoost | 0.9983 → 0.9957 | 1.83% → 3.26% | 91.6% → 88.8% |
| MLP | 0.9978 → 0.9952 | 1.55% → 2.27% | 90.9% → 89.2% |
| TabM | 0.9984 → 0.9956 | 1.81% → 2.79% | 91.8% → 89.1% |

For LightGBM, the change in false alarms corresponds to about 181 versus 331 alerts per 10,000 benign files. The model still ranked most malicious files above benign ones, but a larger fraction of benign scores crossed the same alert threshold. Across all five models the late window had more false alarms than the early window.

On the official 12-week test horizon, LightGBM's realised false-positive rate was 0.80% in the first six weeks and 0.74% in the last six. AUC rounded to 0.9986 in both windows. This protocol uses more training data and a later calibration period, so the comparison alone cannot isolate the effect of model age. [Official-split drift figure](results/report/drift_Win64_official.png)

### 5.2 Model comparison on Win64

At the strict calibration threshold, the long-gap runs give mean weekly detection of 89.0% for LightGBM and 87.8% for XGBoost, each over five seeds. Realised future false-alarm rates were about 0.3% for both at the displayed precision. Section 5.3 examines how the mix of families affects the ranking.

### 5.3 Sensitivity of the Win64 ranking to family composition

![StrelaStealer by week](results/report/family_strelastealer_Win64_longgap.png)

Per-family detection at the 0.1% threshold (`analyze_families.py`) shows one large outlier.
StrelaStealer, an information stealer, arrives in large waves in the evaluation period (weeks
starting 10 and 17 March 2024, and again from mid-June to early July 2024). It has 312 files in
the training weeks and 5,557 in the evaluation weeks:

| model | StrelaStealer at the 1% threshold | at the 0.1% threshold | all malware at 0.1% | without StrelaStealer |
|---|---|---|---|---|
| LightGBM | 99.7% | 99.3% | 89.0% | 88.8% |
| XGBoost | 99.8% | 98.9% | 87.8% | 87.6% |
| CatBoost | 99.8% | 94.5% | 87.4% | 87.3% |
| MLP | 96.1% | 20.1% | 86.2% | 87.7% |
| TabM | 99.7% | 17.8% | 86.6% | 88.1% |

Excluding this family moves TabM ahead of XGBoost and CatBoost while leaving LightGBM first. The family was selected after examining the evaluation period. This is a sensitivity analysis of this cohort. Testing whether the same pattern recurs requires a separate period.

### 5.4 Other file types

Every model completed three long-gap runs on each of the five additional formats. The table shows the CatBoost results across formats. Detection and false alarms are means of weekly rates. Challenge detection uses only same-format malicious files first seen after calibration. Each model's threshold was set on benign calibration files with a 1% false-positive target.

| Format | Detection (%) | Realised false positives (%) | Challenge detection (%) | Challenge files |
|---|---:|---:|---:|---:|
| Win64 | 97.2 | 2.5 | 42.7 | 756 |
| Win32 | 89.4 | 1.9 | 3.7 | 1,637 |
| .NET | 95.8 | 4.8 | 51.5 | 607 |
| APK | 58.5 | 2.9 | 14.1 | 256 |
| ELF | 92.7 | 8.4 | 69.6 | 257 |
| PDF | 91.7 | 3.0 | 34.0 | 666 |

ELF has 500 benign calibration files, so one file represents 0.2 percentage points. We suppress the 0.1% operating point wherever fewer than five calibration false positives are expected at that target. This applies to ELF, PDF and APK. The retained 1% ELF threshold itself rests on about five files.

### 5.5 Challenge-set detection

On the 756 Win64 challenge files, XGBoost detected 46.2% and CatBoost 42.7% at thresholds calibrated to 1% false positives. The paired difference, CatBoost minus XGBoost, was −3.5 percentage points (95% file-bootstrap interval −5.2 to −1.7). On .NET, the direction reversed. Across 607 files the paired difference was +24.9 points (+21.5 to +28.3). TabM reached 42.0% on this same .NET cohort. The realised false-positive rates during .NET evaluation were 4.8% for CatBoost, 5.2% for XGBoost and 4.8% for TabM. These rates matter when interpreting detection at a common calibration target.

### 5.6 Random versus temporal validation

Win64 long-gap results below use identical training rows and five seeds per model. The interval is a paired four-week block bootstrap on the future evaluation period.

| Model | Future log-loss, temporal selection | Future log-loss, random selection | Random minus temporal, 95% interval |
|---|---:|---:|---:|
| LightGBM | 0.078580 | 0.081528 | +0.00295 [0.0022, 0.0036] |
| XGBoost | 0.079080 | 0.082786 | +0.00371 [0.0026, 0.0048] |

The sign holds for all five seeds for each model. Cai and Ye discuss the role of newer training examples under random splits. Our matched comparison removes that source of variation. [Cai and Ye, ICML 2025](https://proceedings.mlr.press/v267/cai25j.html) LightGBM has lower mean future log-loss in both columns. In the ordinary hold-out, random selection also changes the training rows and admits newer files. There, the LightGBM difference reverses sign (−0.0019), illustrating why the matched control matters.

### 5.7 Matched validation at two training dates

The follow-up repeats the matched validation comparison on Win64 with two training dates. Each origin uses eight weeks of history, two weeks for temporal validation, two for calibration and twenty for evaluation. The random and temporal arms within each origin use the same 60,000 training files. The random arm validates on the 20,000 files withheld from the fit weeks. The temporal arm validates on the next 20,000 files. Both arms use 25 Optuna trials and five final training seeds.

| Training origin | Fit history | Temporal validation | Calibration | Evaluation |
|---|---|---|---|---|
| 24 Sep 2023 | Weeks 1–8 | 9–10 | 11–12 | 13–32 |
| 5 May 2024 | Weeks 33–40 | 41–42 | 43–44 | 45–64 |

LightGBM reuses its original archived predictions at the first origin because fit, selection and calibration are identical. XGBoost is retrained on CUDA at both origins. The original XGBoost comparison above used CPU, so the new two-date comparison keeps the backend fixed across dates.

The primary measure is random-minus-temporal test log-loss, averaged equally across weeks and seeds. Positive differences favour temporal validation. Intervals resample four-week blocks of paired differences after averaging the five seeds. They describe uncertainty within each evaluation window. Detection at the 0.1% calibration target and realised false alarms at the 1% target are secondary outcomes.

The two evaluation windows contain disjoint files. The second window was part of the original study’s longer evaluation horizon, and both windows come from one benchmark. The comparison tests sensitivity to the training date within EMBER2024.

The two-date comparison uses 30 new runs and 10 archived LightGBM runs. The table reports random minus temporal for all differences. The 95% intervals are conditional on the observed training runs.

| Training origin | Model | Temporal log-loss | Random log-loss | Random − temporal (95% interval) | Seeds with temporal advantage | Δ TPR (pp) | Δ FPR (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | LightGBM | 0.06988 | 0.07199 | +0.00210 [+0.00065, +0.00352] | 5/5 | -0.31 | +0.03 |
| 1 | XGBoost | 0.06987 | 0.07260 | +0.00272 [+0.00138, +0.00400] | 5/5 | -0.61 | +0.05 |
| 2 | LightGBM | 0.06851 | 0.06959 | +0.00108 [+0.00085, +0.00156] | 4/5 | +0.32 | -0.03 |
| 2 | XGBoost | 0.07334 | 0.07060 | -0.00275 [-0.00388, -0.00220] | 0/5 | -0.22 | -0.11 |

LightGBM retained its temporal-validation advantage on the second date, with a smaller mean difference (+0.00108 versus +0.00210). XGBoost reversed direction on the same GPU backend. Temporal selection led by 0.00272 on the first date, and random selection led by 0.00275 on the second. The direction was consistent across all five XGBoost seeds within each date. The validation preference therefore depends on the model and training date in this benchmark. Small changes in detection and false alarms show why selection on log-loss and selection for a specific alert threshold can lead to different decisions.

The table can be regenerated from 800 released seed-week aggregates using `python analysis/second_origin.py` with NumPy installed. The export from predictions also verifies tuning budgets, run identities and aligned evaluation weeks. [Weekly aggregates](results/report/second_origin_weeks.csv)

### 5.8 Ablation: categorical handling in LightGBM

In the long-gap comparison the estimated difference in challenge detection (numeric minus native) is −2.0 percentage points [−3.3, −0.8]. On the official split the estimate is −0.5 [−2.4, +1.5]. The intervals resample files after averaging five native runs and three numeric runs.

### 5.8 XGBoost with controlled tree counts

Validation selected a configuration and a stopping iteration together. To separate their contributions for these finalists, we refit each date's two configurations with the same fit rows and five seeds. For each fit we scored three checkpoints on the same 20 future weeks. We used the temporal finalist's selected tree count for that seed, the random finalist's count, and a common reference of 1,000 trees. All counts were fixed before these refits. This retrospective comparison uses the evaluation windows already examined in section 5.7.

| Origin | XGBoost configuration | Temporal count | Random count | 1,000 trees |
|---|---|---:|---:|---:|
| 1 | temporal | 0.06987 | 0.07081 | 0.07093 |
| 1 | random | 0.07958 | 0.07260 | 0.07249 |
| 2 | temporal | 0.07334 | 0.07889 | 0.07614 |
| 2 | random | 0.07056 | 0.07060 | 0.06963 |

| Origin | Original diagonal Δ | Configuration contribution | Tree-count contribution | Δ at 1,000 trees |
|---|---:|---:|---:|---:|
| 1 | +0.00272 | +0.00575 | -0.00302 | +0.00156 |
| 2 | -0.00275 | -0.00554 | +0.00279 | -0.00651 |

The first table gives mean weekly log-loss. The second breaks the diagonal difference (random configuration and count minus temporal configuration and count) into two terms. The configuration term averages the configuration difference at each of the two selected counts. The count term averages the count difference within each configuration. The terms add to the observed diagonal difference before rounding. The fixed-count column compares both configurations at exactly 1,000 trees.

At exactly 1,000 trees, the temporal configuration won at the first origin (+0.00156 random minus temporal log-loss) and the random configuration won at the second (−0.00651). All five paired seeds agreed on the direction within each date. The configuration advantage also kept its direction at either finalist's selected count within each date. The two tree counts partly offset the configuration contribution at both dates. Across the 400 original configuration/count seed-weeks, the largest absolute discrepancy from the archived weekly loss was below 0.00000002.

These calculations hold the finalists fixed. Repeating the entire hyperparameter search with different hold-outs or testing another collection period could give different results. [Weekly losses](results/report/xgb_tree_counts.csv) · [Training and table calculation](analysis/xgb_tree_counts.py)

## 6. Mistakes found along the way

The [endpoint sensitivity analysis](ERROR_ANALYSIS.md#does-the-choice-of-eight-weeks-drive-the-result) compares 23 window widths across all six file formats. The direction of the Win64 change held across the full range, while PDF showed a different pattern.

The separate error analysis gives false alerts and misses at the same operating point. It also replays a delayed weekly threshold update on 43 future weeks. [Error analysis](ERROR_ANALYSIS.md)

* **Mixed file types in the evasive set.** A first round scored the Win64 models on all 6,315
  challenge files, of which only 814 are Win64; the rest are Win32, .NET, PDF, ELF and Android
  files. A large XGBoost-over-LightGBM advantage on evasive files seen in that round came from
  this mixture. Section 5.5 reports the corrected same-type paired comparison.
* **CPU oversubscription.** Running a CPU model next to GPU jobs that each started an
  all-cores thread pool made LightGBM about 17 times slower (778 s against 46 s for the same
  run) without changing its results. Every job now gets a fixed share of the 12 threads.

## 7. Limitations

* This is a retrospective study. A benign EMBER2024 label requires a rescan at least 30 days after first submission. Some calibration labels would still have been unavailable on the first evaluation date. The experiment measures temporal drift under retrospective labels. [EMBER2024 labelling methodology](https://arxiv.org/html/2506.05074v1#S2.SS4)

* One benchmark and 15 months of data. The two-date validation comparison uses two disjoint evaluation windows within the original dataset. A new collection period would test whether these patterns generalise.
* Features are fixed by the benchmark's extractor; models that read raw bytes are out of scope.
* The benchmark uses roughly balanced weeks. Precision in deployment depends on prevalence and on the mix of files within each class.
* Hyperparameters were tuned on Win64 and reused for other file types.
* The official-split evasive set is small (169 Win64 files after week 52), hence wide intervals.

## 8. Reproducing

We audited all 211 original and two-date prediction archives on macOS. The audit checks weekly, pooled evaluation and calibration ROC AUC against saved scores and labels. For models whose original float64 scores were archived as float32, it accounts for the possible ordering of opposite-class scores tied by rounding. Validation AUC has a range check because these archives omit validation predictions.

Five Win64 LightGBM prediction archives are public. The CPU demo verifies their checksums and rebuilds the threshold replay and calibration sensitivity tables. CI also checks installation, a small LightGBM training run and resumption on clean Ubuntu 24.04. The full original training used a resumed Ubuntu environment. A complete GPU study on a fresh Linux installation remains unverified. [Reproduction instructions](README.md)

## References

* Joyce, R. J., et al. EMBER2024: A Benchmark Dataset for Holistic Evaluation of Malware Classifiers. KDD 2025.
* Rubachev, I., Kartashev, N., Gorishniy, Y., Babenko, A. TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks. ICLR 2025.
* Gorishniy, Y., Kotelnikov, A., Babenko, A. TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling. ICLR 2025.
* Pendlebury, F., Pierazzi, F., Jordaney, R., Kinder, J., Cavallaro, L. TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time. USENIX Security 2019. [Conference paper](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury)
* Cai, H., Ye, H.-J. Understanding the Limits of Deep Tabular Methods with Temporal Shift. ICML 2025. [Conference paper](https://proceedings.mlr.press/v267/cai25j.html)
* Akiba, T., et al. Optuna: A Next-generation Hyperparameter Optimization Framework. KDD 2019.
