# TabShift

**How long does a malware detector keep its false-alarm budget?** On 52 future weeks of Win64 files, LightGBM’s ROC AUC moved from 0.9985 to 0.9958. With the alert threshold held fixed, false alarms rose from **181 to 331 per 10,000 benign files**. Both comparisons use the first and last eight evaluation weeks.

![Win64 weekly false alarms and ROC AUC for LightGBM, averaged over five seeds. Shaded windows mark the first and last eight weeks.](results/report/win64-alerts.png)

[Weekly chart data (CSV)](results/report/tabshift-win64.csv) · [Research report](REPORT.md) · [Error analysis](ERROR_ANALYSIS.md) · [All model comparisons](results/report/results.md)

**How much does the eight-week choice matter?** For Win64, all five models had more false alarms in the last window at every width from 4 to 26 weeks. On PDF files, four of five models had fewer false alarms at eight weeks. [Compare six formats and 23 window widths](ERROR_ANALYSIS.md#does-the-choice-of-eight-weeks-drive-the-result)

## What the experiments found

| Question | Evidence |
|---|---|
| What happened at the first training date? | Over the original 52-week horizon, with identical training rows, random selection increased future log-loss by **0.00295** for LightGBM and **0.00371** for XGBoost. The direction held in every paired seed. LightGBM ranked first under both selection rules. |
| Does the validation result hold on a second date? | Temporal validation still improved future log-loss for LightGBM (+0.00108 random minus temporal). XGBoost reversed direction (−0.00275). Both dates use nonoverlapping 20-week evaluation windows. [Two-date results](REPORT.md#57-matched-validation-at-two-training-dates) |
| Does the XGBoost reversal persist at the same tree count? | At exactly 1,000 trees, the temporal configuration won on the first date (+0.00156 random minus temporal log-loss), and the random configuration won on the second (−0.00651). All five seed pairs agreed within each date. [Controlled comparison](REPORT.md#58-xgboost-with-controlled-tree-counts) |
| Can updating the threshold recover the alert budget? | In an exploratory 43-week replay, updating LightGBM’s threshold with older benign scores reduced false alarms from **288 to 117** per 10,000 benign files. Misses rose from **287 to 566** per 10,000 malicious files. |
| Does the same model win across cohorts? | Among 607 .NET challenge files, CatBoost detected **51.5%** and XGBoost **26.5%**. Their realised future false-positive rates were **4.8%** and **5.2%**. On the 756-file Win64 challenge cohort, XGBoost led CatBoost by **3.5 percentage points**. |

## Check the numbers on a laptop

From the repository root, run the following with Python 3.10 or later. It reads the published records using the standard library and takes no training time.

```bash
python3 analysis/review.py
python3 analysis/win64_csv.py --check
python3 analysis/window_check.py --check
```

The output includes early and late false alarms and misses for all five models, paired validation differences and the threshold replay. Before summarizing the [215 replay rows](results/report/threshold_replay.csv), the [review script](analysis/review.py) checks the history dates, both class sizes and the limits on error counts. It cross-checks the frozen counts against the weekly records and verifies that the five seeds use the same cohorts. The [regression tests](tests/test_review_replay.py) deliberately change individual counts and dates to verify these checks.

The [chart data check](analysis/win64_csv.py) rebuilds the CSV from five Win64 LightGBM runs and compares it byte for byte. Evaluation weeks 1–52 correspond to dataset weeks 13–64. Each row averages the five seeds' false alarms per 10,000 benign files at the frozen 1% calibration target and their ROC AUC. The export rounds these means to six and eight decimal places, respectively. To save a fresh copy, run `python3 analysis/win64_csv.py --csv weekly.csv`. To verify that copy, run `python3 analysis/win64_csv.py --check weekly.csv`.

These checks use aggregates. To recompute the updated policy from individual scores, run the archive check below.

```bash
python -m pip install 'numpy>=2,<3'
python analysis/check_demo.py
```

The clone includes five compressed Win64 LightGBM prediction archives (about 9 MiB). This CPU check verifies their SHA-256 checksums, recomputes the AUCs, and regenerates the 215-row replay and the calibration sensitivity table. It also checks the two-date comparison against the published weekly records. The archives contain predicted scores and derived EMBER2024 labels and cohort indices. The dataset is by Joyce et al. and is distributed under Apache 2.0. [Prediction archives and checksums](results/final/Win64/preds/) · [Dataset license](results/final/Win64/EMBER2024-LICENSE.txt)

## Experiment design

The study uses **64 weekly batches and six file formats**. We compare five models across two families of methods. The tree ensembles are LightGBM, XGBoost and CatBoost. The neural models are MLP and TabM. The 176 primary runs include the validation controls and a LightGBM ablation. Five further runs test two TabM training settings together.

| Protocol | Fit | Select settings | Fix thresholds | Evaluate |
|---|---|---|---|---|
| Long gap | Weeks 1–8 | 9–10 | 11–12 | 13–64 |
| Benchmark test boundary | Weeks 1–44 | 45–48 | 49–52 | 53–64 |

Model selection used the same trial count per model on Win64. Five seeds cover the main Win64 configurations, and three cover each additional format. The report gives realised false-positive rates, paired differences, and uncertainty over weeks or challenge files. Labels are retrospective. Tuning on the other formats and evaluation on an independent collection period remain open.

## Train the original 181 runs

```bash
./reproduce.sh
```

The training machine ran Ubuntu with an RTX 3060 (12 GB), 32 GB RAM and 12 CPU threads. Allow about 70 GB disk space. Set `TABSHIFT_ROOT` to an absolute data directory, or use the default `work/` alongside the code. The script downloads the features, prepares the six formats, runs the queues and verifies the saved predictions. All 181 archived runs passed those checks. The release script still needs a complete training run on a fresh Linux installation.

CI installs the pinned feature extractor on a clean Ubuntu 24.04 runner, trains a real LightGBM model on a small synthetic cohort, validates its prediction archive, and checks that a second invocation resumes successfully. [Linux smoke test](tests/smoke_lightgbm.py)

With the study dependencies installed, run `python -m unittest discover -s tests -v` for the offline checks. To regenerate the delayed replay from saved predictions, run `python analysis/threshold_replay.py "$TABSHIFT_ROOT"`. To redraw the lead figure, run `python analysis/review.py --figure results/report/win64-alerts.png` with Matplotlib installed.

### Repeat the two-date comparison

With the main study data and results available, set `TABSHIFT_ROOT` to the study data directory and run:

```bash
bash queues/second_origin.sh lgbm
bash queues/second_origin.sh xgb
python audit.py --second-origin
python analysis/second_origin.py --predictions-root "$TABSHIFT_ROOT" --csv comparison.csv
```

The two model queues can run concurrently. The export uses the archived first-origin LightGBM runs and 30 additional runs. To recompute the table from the released weekly aggregates, run `python analysis/second_origin.py` with NumPy installed.

The XGBoost tree-count experiment reuses the selected configurations and stopping iterations from those two dates. To regenerate its table from published weekly losses, run `python analysis/xgb_tree_counts.py`. To repeat the 20 CUDA fits with the study environment and data, run `python analysis/xgb_tree_counts.py --train tree_counts.csv`. [Experiment design and results](REPORT.md#58-xgboost-with-controlled-tree-counts)

## Code and data

| Entry point | What to inspect |
|---|---|
| [Training and evaluation](run.py) | Time splits, early stopping, calibration and weekly scoring |
| [Tuning](tune.py) | Optuna search budgets and resumption |
| [Prediction audit](audit.py) | Run inventory, array integrity and cross-checks against recorded metrics |
| [Statistical comparisons](summarize.py) | Paired comparisons and four-week block bootstrap |
| [Threshold replay](analysis/threshold_replay.py) | Time-delayed calibration and weekly confusion counts |
| [Run records](results/final/) | Per-seed metrics for all six formats |

EMBER2024 supplies static feature records. New downloads pin revision `3d23efef7c0f0b702c5024400cfff4c3744a3832`. The original training run did not capture its download revision. Feature extraction pins the study’s version of `thrember`. [Dataset paper](https://arxiv.org/abs/2506.05074) · [Dataset release](https://huggingface.co/datasets/joyce8/EMBER2024)

The separate higgs-small check uses the authors’ split and experiment directory. The published comparison and two-seed replication are in section 4 of the report. [Reference TabM checkout](https://github.com/yandex-research/tabm/tree/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c)

```bash
python repro_tabm.py --data /path/to/higgs-small --exp /path/to/tabm/paper/exp/tabm/higgs-small --seeds 2 --variants lab,ours,ours_fixed
```
