# Results

### Win64, longgap split, matched_random validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 5 | 0.9961 [0.9953, 0.9967] | 97.4 [97.0, 97.7] | 2.6 [2.3, 2.9] | 88.5 [87.1, 89.6] | 0.3 [0.3, 0.4] | 45.1 [41.9, 48.4] | 9.6 [7.7, 11.6] | 88.5 ± 0.5 |
| XGBoost | 5 | 0.9960 [0.9953, 0.9967] | 97.2 [96.9, 97.5] | 2.6 [2.3, 3.0] | 88.8 [87.5, 89.8] | 0.3 [0.3, 0.4] | 45.3 [42.0, 48.6] | 9.5 [7.6, 11.5] | 88.8 ± 0.2 |

Evasive samples in this setting: 756.
Thresholds were fixed on 10000 benign calibration files.

#### Paired differences against XGBoost (Win64, longgap, matched_random)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | **+0.0001 [+0.0000, +0.0001]** | **-0.3 [-0.4, -0.2]** | -0.0 [-0.1, +0.0] | -0.2 [-1.7, +1.2] |

### Win64, longgap split, matched_temporal validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 5 | 0.9960 [0.9954, 0.9967] | 97.2 [96.9, 97.5] | 2.6 [2.3, 2.9] | 88.9 [87.6, 90.0] | 0.3 [0.3, 0.4] | 44.9 [41.3, 48.4] | 9.8 [7.8, 12.0] | 88.9 ± 0.2 |
| XGBoost | 5 | 0.9959 [0.9952, 0.9966] | 97.2 [96.8, 97.5] | 2.6 [2.3, 2.9] | 89.1 [87.9, 90.1] | 0.3 [0.3, 0.4] | 43.7 [40.4, 47.3] | 11.1 [9.0, 13.3] | 89.1 ± 0.3 |

Evasive samples in this setting: 756.
Thresholds were fixed on 10000 benign calibration files.

#### Paired differences against XGBoost (Win64, longgap, matched_temporal)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | **+0.0001 [+0.0001, +0.0002]** | **-0.2 [-0.3, -0.2]** | -0.0 [-0.0, +0.0] | **+1.2 [+0.1, +2.2]** |

### Win64, longgap split, random validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 5 | 0.9964 [0.9958, 0.9971] | 97.7 [97.4, 98.0] | 2.7 [2.4, 3.0] | 90.6 [89.5, 91.5] | 0.3 [0.3, 0.4] | 45.3 [42.0, 48.7] | 10.8 [8.9, 12.9] | 90.6 ± 0.9 |
| XGBoost | 5 | 0.9964 [0.9957, 0.9970] | 97.5 [97.2, 97.8] | 2.6 [2.3, 2.9] | 90.2 [88.9, 91.1] | 0.3 [0.3, 0.4] | 45.4 [41.9, 48.9] | 10.2 [8.3, 12.1] | 90.2 ± 1.1 |
| CatBoost | 5 | 0.9962 [0.9954, 0.9968] | 97.5 [97.2, 97.8] | 2.5 [2.3, 2.8] | 88.6 [87.2, 89.7] | 0.3 [0.2, 0.3] | 44.9 [41.5, 48.1] | 9.2 [7.3, 11.1] | 88.6 ± 0.7 |
| MLP | 5 | 0.9951 [0.9941, 0.9960] | 96.5 [95.9, 97.0] | 2.1 [1.9, 2.3] | 86.5 [83.3, 88.5] | 0.3 [0.3, 0.4] | 40.7 [37.5, 43.9] | 12.6 [10.4, 14.9] | 86.5 ± 1.3 |
| TabM | 5 | 0.9959 [0.9950, 0.9967] | 97.4 [97.0, 97.8] | 2.4 [2.2, 2.6] | 87.5 [84.6, 89.4] | 0.3 [0.3, 0.4] | 43.0 [39.7, 46.2] | 12.0 [10.0, 14.2] | 87.5 ± 1.2 |

Evasive samples in this setting: 756.
Thresholds were fixed on 10000 benign calibration files.

#### Paired differences against XGBoost (Win64, longgap, random)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | **+0.0001 [+0.0000, +0.0001]** | **+0.4 [+0.4, +0.5]** | **+0.1 [+0.0, +0.1]** | -0.1 [-1.2, +1.0] |
| CatBoost | **-0.0002 [-0.0003, -0.0002]** | **-1.6 [-2.0, -1.3]** | **-0.1 [-0.2, -0.1]** | -0.5 [-2.2, +1.2] |
| MLP | **-0.0013 [-0.0017, -0.0010]** | **-3.6 [-6.2, -2.2]** | **-0.6 [-0.7, -0.4]** | **-4.7 [-7.1, -2.2]** |
| TabM | **-0.0005 [-0.0007, -0.0004]** | **-2.6 [-5.0, -1.2]** | **-0.2 [-0.4, -0.1]** | **-2.4 [-4.7, -0.1]** |

### Win64, longgap split, temporal validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 5 | 0.9962 [0.9955, 0.9968] | 97.4 [97.0, 97.7] | 2.7 [2.4, 3.0] | 89.0 [87.8, 90.0] | 0.3 [0.3, 0.4] | 45.3 [42.0, 48.5] | 10.1 [8.2, 12.1] | 89.0 ± 0.3 |
| XGBoost | 5 | 0.9961 [0.9955, 0.9968] | 97.2 [96.9, 97.6] | 2.6 [2.3, 2.9] | 87.8 [86.4, 88.9] | 0.3 [0.2, 0.3] | 46.2 [42.9, 49.8] | 8.7 [6.9, 10.7] | 87.8 ± 0.7 |
| CatBoost | 5 | 0.9960 [0.9953, 0.9966] | 97.2 [96.9, 97.6] | 2.5 [2.2, 2.8] | 87.4 [86.0, 88.6] | 0.3 [0.2, 0.3] | 42.7 [39.4, 46.1] | 9.6 [7.7, 11.6] | 87.4 ± 0.4 |
| MLP | 5 | 0.9950 [0.9940, 0.9958] | 96.4 [95.8, 96.9] | 2.1 [1.9, 2.3] | 86.2 [83.1, 88.2] | 0.3 [0.3, 0.4] | 42.4 [39.1, 45.7] | 13.0 [10.8, 15.2] | 86.2 ± 0.7 |
| TabM | 5 | 0.9958 [0.9950, 0.9965] | 97.4 [97.0, 97.7] | 2.5 [2.2, 2.7] | 86.6 [83.5, 88.6] | 0.3 [0.2, 0.3] | 44.8 [41.4, 48.3] | 11.6 [9.4, 13.7] | 86.6 ± 0.5 |

Evasive samples in this setting: 756.
Thresholds were fixed on 10000 benign calibration files.

#### Paired differences against XGBoost (Win64, longgap, temporal)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | **+0.0001 [+0.0000, +0.0001]** | **+1.2 [+1.1, +1.4]** | **+0.1 [+0.1, +0.1]** | -1.0 [-2.2, +0.3] |
| CatBoost | **-0.0002 [-0.0003, -0.0001]** | **-0.4 [-0.7, -0.1]** | **-0.1 [-0.1, -0.0]** | **-3.5 [-5.2, -1.7]** |
| MLP | **-0.0011 [-0.0015, -0.0009]** | **-1.6 [-4.2, -0.1]** | **-0.5 [-0.7, -0.3]** | **-3.8 [-6.2, -1.5]** |
| TabM | **-0.0003 [-0.0006, -0.0002]** | -1.2 [-3.6, +0.3] | -0.1 [-0.2, +0.0] | -1.4 [-3.8, +0.8] |

### Win64, official split, temporal validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 5 | 0.9986 [0.9985, 0.9987] | 97.4 [97.1, 97.7] | 0.8 [0.7, 0.9] | 91.1 [89.8, 92.7] | 0.1 [0.1, 0.1] | 37.2 [30.5, 44.1] | 4.7 [2.1, 7.7] | 91.1 ± 0.3 |
| XGBoost | 5 | 0.9986 [0.9985, 0.9987] | 97.3 [97.0, 97.7] | 0.8 [0.7, 0.9] | 90.8 [89.1, 92.4] | 0.1 [0.1, 0.1] | 37.8 [31.4, 45.2] | 4.7 [1.9, 8.0] | 90.8 ± 0.2 |
| CatBoost | 5 | 0.9982 [0.9981, 0.9984] | 96.7 [96.4, 97.1] | 0.8 [0.7, 0.9] | 90.0 [88.5, 91.8] | 0.1 [0.1, 0.1] | 36.2 [29.3, 43.1] | 7.0 [4.0, 10.7] | 90.0 ± 0.5 |
| MLP | 5 | 0.9977 [0.9975, 0.9981] | 96.5 [96.0, 97.0] | 0.8 [0.7, 0.9] | 88.4 [86.3, 90.6] | 0.1 [0.1, 0.1] | 35.5 [29.2, 41.9] | 4.1 [1.8, 7.1] | 88.4 ± 0.6 |
| TabM | 5 | 0.9981 [0.9980, 0.9983] | 96.7 [96.3, 97.2] | 0.8 [0.7, 0.9] | 90.1 [88.5, 91.8] | 0.1 [0.1, 0.1] | 31.0 [24.6, 37.8] | 3.9 [1.4, 6.7] | 90.1 ± 0.5 |

Evasive samples in this setting: 169.
Thresholds were fixed on 20000 benign calibration files.

#### Paired differences against XGBoost (Win64, official, temporal)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | **+0.0000 [+0.0000, +0.0001]** | **+0.3 [+0.3, +0.4]** | +0.0 [-0.0, +0.0] | -0.6 [-2.6, +1.2] |
| CatBoost | **-0.0003 [-0.0004, -0.0003]** | **-0.8 [-1.0, -0.6]** | +0.0 [-0.0, +0.0] | -1.5 [-4.7, +1.8] |
| MLP | **-0.0008 [-0.0010, -0.0006]** | **-2.4 [-2.8, -1.8]** | +0.1 [-0.0, +0.1] | -2.2 [-7.5, +3.1] |
| TabM | **-0.0004 [-0.0005, -0.0004]** | **-0.7 [-0.8, -0.5]** | +0.0 [-0.0, +0.1] | **-6.7 [-11.6, -1.9]** |

### APK, longgap split, temporal validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 3 | 0.9418 [0.9285, 0.9541] | 62.3 [59.0, 65.5] | 3.0 [2.2, 3.9] | n/a | n/a | 15.0 [10.9, 19.0] | n/a | n/a |
| XGBoost | 3 | 0.9411 [0.9274, 0.9542] | 62.7 [59.6, 65.7] | 2.9 [2.1, 3.9] | n/a | n/a | 18.4 [13.9, 23.3] | n/a | n/a |
| CatBoost | 3 | 0.9385 [0.9258, 0.9504] | 58.5 [55.8, 61.1] | 2.9 [2.1, 3.9] | n/a | n/a | 14.1 [10.2, 18.1] | n/a | n/a |
| MLP | 3 | 0.9365 [0.9224, 0.9486] | 60.3 [57.0, 63.2] | 3.2 [2.4, 4.2] | n/a | n/a | 19.3 [14.7, 24.0] | n/a | n/a |
| TabM | 3 | 0.9418 [0.9284, 0.9537] | 65.3 [61.9, 68.2] | 3.2 [2.4, 4.2] | n/a | n/a | 21.7 [16.9, 26.6] | n/a | n/a |

Evasive samples in this setting: 256.
Thresholds were fixed on 4000 benign calibration files (too few for a 0.1% threshold; the 1% threshold rests on about 40 files above it).

#### Paired differences against XGBoost (APK, longgap, temporal)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | +0.0007 [-0.0001, +0.0016] | n/a | **+0.1 [+0.0, +0.1]** | **-3.4 [-5.3, -1.6]** |
| CatBoost | **-0.0026 [-0.0036, -0.0015]** | n/a | +0.0 [-0.1, +0.1] | **-4.3 [-6.8, -1.8]** |
| MLP | **-0.0046 [-0.0067, -0.0032]** | n/a | **+0.3 [+0.1, +0.6]** | +0.9 [-2.2, +4.2] |
| TabM | +0.0007 [-0.0004, +0.0016] | n/a | **+0.3 [+0.2, +0.4]** | **+3.4 [+0.7, +6.4]** |

### Dot_Net, longgap split, temporal validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 3 | 0.9902 [0.9861, 0.9930] | 95.3 [93.8, 96.6] | 5.4 [4.2, 7.0] | 90.4 [88.9, 91.7] | 2.1 [1.5, 3.0] | 23.6 [20.3, 27.0] | 13.3 [10.8, 16.1] | 90.4 ± 0.4 |
| XGBoost | 3 | 0.9906 [0.9869, 0.9934] | 95.3 [93.8, 96.5] | 5.2 [4.0, 6.8] | 88.8 [87.4, 90.0] | 1.7 [1.2, 2.4] | 26.5 [23.2, 29.8] | 12.4 [9.9, 14.9] | 88.8 ± 0.3 |
| CatBoost | 3 | 0.9914 [0.9882, 0.9937] | 95.8 [94.9, 96.7] | 4.8 [3.7, 6.3] | 90.4 [88.9, 91.7] | 2.0 [1.4, 2.8] | 51.5 [48.0, 55.0] | 14.2 [11.5, 17.0] | 90.4 ± 0.6 |
| MLP | 3 | 0.9899 [0.9863, 0.9925] | 94.4 [93.1, 95.4] | 4.3 [3.3, 5.6] | 82.7 [80.7, 84.5] | 1.1 [0.7, 1.5] | 31.7 [28.3, 35.1] | 7.9 [5.8, 10.0] | 82.7 ± 0.9 |
| TabM | 3 | 0.9916 [0.9882, 0.9939] | 95.6 [94.5, 96.6] | 4.8 [3.6, 6.2] | 87.7 [86.2, 89.3] | 1.3 [0.9, 1.9] | 42.0 [38.3, 45.7] | 10.3 [7.9, 12.7] | 87.7 ± 0.6 |

Evasive samples in this setting: 607.
Thresholds were fixed on 5000 benign calibration files.

#### Paired differences against XGBoost (Dot_Net, longgap, temporal)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | **-0.0005 [-0.0008, -0.0002]** | **+1.6 [+1.4, +1.8]** | **+0.2 [+0.1, +0.2]** | **-3.0 [-4.3, -1.8]** |
| CatBoost | **+0.0008 [+0.0004, +0.0014]** | **+1.5 [+1.3, +1.9]** | **-0.4 [-0.5, -0.3]** | **+24.9 [+21.5, +28.3]** |
| MLP | **-0.0007 [-0.0010, -0.0004]** | **-6.1 [-6.7, -5.5]** | **-1.0 [-1.3, -0.7]** | **+5.2 [+2.4, +8.1]** |
| TabM | **+0.0009 [+0.0006, +0.0014]** | **-1.1 [-1.3, -0.7]** | **-0.5 [-0.6, -0.3]** | **+15.4 [+12.5, +18.6]** |

### ELF, longgap split, temporal validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 3 | 0.9696 [0.9562, 0.9803] | 94.4 [92.5, 96.0] | 10.2 [6.8, 13.7] | n/a | n/a | 75.9 [70.7, 80.9] | n/a | n/a |
| XGBoost | 3 | 0.9671 [0.9524, 0.9792] | 92.9 [90.7, 94.9] | 10.3 [6.9, 13.8] | n/a | n/a | 72.9 [67.4, 78.0] | n/a | n/a |
| CatBoost | 3 | 0.9686 [0.9548, 0.9800] | 92.7 [90.4, 94.7] | 8.4 [5.2, 11.3] | n/a | n/a | 69.6 [64.3, 75.2] | n/a | n/a |
| MLP | 3 | 0.9706 [0.9571, 0.9811] | 94.5 [92.9, 96.0] | 10.4 [7.4, 13.9] | n/a | n/a | 73.0 [67.7, 78.0] | n/a | n/a |
| TabM | 3 | 0.9706 [0.9565, 0.9815] | 94.7 [92.7, 96.2] | 12.0 [8.4, 15.7] | n/a | n/a | 75.5 [70.4, 80.3] | n/a | n/a |

Evasive samples in this setting: 257.
Thresholds were fixed on 500 benign calibration files (too few for a 0.1% threshold; the 1% threshold rests on about 5 files above it).

#### Paired differences against XGBoost (ELF, longgap, temporal)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | **+0.0024 [+0.0014, +0.0037]** | n/a | -0.0 [-0.3, +0.3] | **+3.0 [+0.6, +5.6]** |
| CatBoost | **+0.0015 [+0.0003, +0.0025]** | n/a | **-1.9 [-2.5, -1.4]** | **-3.2 [-5.7, -0.8]** |
| MLP | **+0.0034 [+0.0018, +0.0054]** | n/a | +0.2 [-0.3, +0.7] | +0.1 [-3.5, +3.4] |
| TabM | **+0.0035 [+0.0021, +0.0049]** | n/a | **+1.7 [+1.3, +2.2]** | +2.6 [-0.6, +5.7] |

### PDF, longgap split, temporal validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 3 | 0.9892 [0.9850, 0.9926] | 91.2 [87.0, 94.2] | 2.5 [1.7, 3.4] | n/a | n/a | 30.7 [27.4, 33.8] | n/a | n/a |
| XGBoost | 3 | 0.9870 [0.9825, 0.9906] | 90.6 [87.5, 93.2] | 2.7 [1.8, 3.8] | n/a | n/a | 31.5 [28.3, 34.7] | n/a | n/a |
| CatBoost | 3 | 0.9891 [0.9851, 0.9923] | 91.7 [87.2, 94.8] | 3.0 [2.3, 3.9] | n/a | n/a | 34.0 [30.7, 37.5] | n/a | n/a |
| MLP | 3 | 0.9877 [0.9834, 0.9910] | 92.8 [91.5, 94.0] | 2.4 [1.7, 3.4] | n/a | n/a | 24.1 [21.0, 27.4] | n/a | n/a |
| TabM | 3 | 0.9904 [0.9867, 0.9935] | 93.5 [91.4, 95.3] | 2.6 [1.9, 3.6] | n/a | n/a | 35.4 [32.0, 38.8] | n/a | n/a |

Evasive samples in this setting: 666.
Thresholds were fixed on 1000 benign calibration files (too few for a 0.1% threshold; the 1% threshold rests on about 10 files above it).

#### Paired differences against XGBoost (PDF, longgap, temporal)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | **+0.0023 [+0.0008, +0.0041]** | n/a | -0.2 [-0.4, +0.0] | -0.8 [-3.0, +1.4] |
| CatBoost | **+0.0022 [+0.0003, +0.0044]** | n/a | **+0.3 [+0.0, +0.6]** | **+2.6 [+0.2, +4.8]** |
| MLP | +0.0007 [-0.0010, +0.0026] | n/a | -0.3 [-0.5, +0.0] | **-7.4 [-9.8, -4.9]** |
| TabM | **+0.0035 [+0.0017, +0.0060]** | n/a | -0.1 [-0.4, +0.3] | **+4.0 [+1.6, +6.5]** |

### Win32, longgap split, temporal validation

Per-week metrics averaged over evaluation weeks; 95% block-bootstrap intervals over weeks. Evasive: own-type challenge samples first seen after calibration; 95% bootstrap over samples. Seed spread is mean ± sd over seeds.

| model | seeds | ROC AUC | TPR @1% thr | realised FPR @1% thr | TPR @0.1% thr | realised FPR @0.1% thr | evasive TPR @1% | evasive TPR @0.1% | TPR @0.1%, seed spread |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | 3 | 0.9898 [0.9878, 0.9917] | 89.9 [88.6, 91.4] | 2.0 [1.7, 2.4] | 80.3 [77.7, 83.0] | 0.4 [0.4, 0.5] | 4.3 [3.4, 5.2] | 0.9 [0.5, 1.4] | 80.3 ± 0.5 |
| XGBoost | 3 | 0.9902 [0.9882, 0.9919] | 89.9 [88.6, 91.4] | 1.9 [1.6, 2.2] | 80.7 [78.1, 83.2] | 0.3 [0.3, 0.4] | 4.4 [3.5, 5.4] | 1.2 [0.7, 1.7] | 80.7 ± 0.3 |
| CatBoost | 3 | 0.9890 [0.9870, 0.9910] | 89.4 [88.0, 90.9] | 1.9 [1.6, 2.3] | 81.1 [78.7, 83.7] | 0.5 [0.4, 0.6] | 3.7 [2.9, 4.6] | 1.0 [0.6, 1.4] | 81.1 ± 0.7 |
| MLP | 3 | 0.9868 [0.9839, 0.9893] | 86.7 [84.9, 88.6] | 1.6 [1.4, 1.9] | 76.5 [73.5, 79.5] | 0.3 [0.3, 0.4] | 3.9 [3.0, 4.8] | 0.8 [0.4, 1.2] | 76.5 ± 0.2 |
| TabM | 3 | 0.9880 [0.9852, 0.9904] | 87.2 [85.3, 89.0] | 1.7 [1.5, 2.0] | 80.2 [77.6, 82.9] | 0.4 [0.4, 0.5] | 3.2 [2.4, 4.0] | 1.0 [0.6, 1.4] | 80.2 ± 0.3 |

Evasive samples in this setting: 1637.
Thresholds were fixed on 10000 benign calibration files.

#### Paired differences against XGBoost (Win32, longgap, temporal)

Difference = model minus reference, in percentage points (AUC in absolute units). Bold: the 95% interval excludes zero.

| model | Δ ROC AUC | Δ TPR @0.1% thr | Δ realised FPR @1% thr | Δ evasive TPR @1% |
|---|---|---|---|---|
| LightGBM | **-0.0003 [-0.0005, -0.0002]** | **-0.4 [-0.5, -0.2]** | **+0.1 [+0.1, +0.1]** | -0.1 [-0.6, +0.4] |
| CatBoost | **-0.0011 [-0.0014, -0.0009]** | **+0.4 [+0.3, +0.6]** | +0.0 [-0.0, +0.1] | **-0.7 [-1.2, -0.2]** |
| MLP | **-0.0033 [-0.0044, -0.0025]** | **-4.2 [-4.8, -3.7]** | **-0.3 [-0.5, -0.1]** | -0.5 [-1.3, +0.2] |
| TabM | **-0.0022 [-0.0031, -0.0015]** | **-0.5 [-0.6, -0.3]** | **-0.2 [-0.3, -0.0]** | **-1.2 [-1.8, -0.6]** |

### Drift: first 8 versus last 8 evaluation weeks (Win64, longgap, temporal validation)

| model | ROC AUC early → late | realised FPR @1% thr early → late | TPR @0.1% thr early → late |
|---|---|---|---|
| LightGBM | 0.9985 → 0.9958 | 1.81 → 3.31 | 92.82 → 89.89 |
| XGBoost | 0.9985 → 0.9958 | 1.76 → 3.25 | 91.90 → 88.64 |
| CatBoost | 0.9983 → 0.9957 | 1.83 → 3.26 | 91.63 → 88.78 |
| MLP | 0.9978 → 0.9952 | 1.55 → 2.27 | 90.91 → 89.19 |
| TabM | 0.9984 → 0.9956 | 1.81 → 2.79 | 91.82 → 89.12 |

### Drift: first 6 versus last 6 evaluation weeks (Win64, official, temporal validation)

| model | ROC AUC early → late | realised FPR @1% thr early → late | TPR @0.1% thr early → late |
|---|---|---|---|
| LightGBM | 0.9986 → 0.9986 | 0.80 → 0.74 | 90.00 → 92.23 |
| XGBoost | 0.9985 → 0.9986 | 0.81 → 0.73 | 89.61 → 91.95 |
| CatBoost | 0.9982 → 0.9983 | 0.79 → 0.74 | 88.71 → 91.29 |
| MLP | 0.9975 → 0.9979 | 0.84 → 0.82 | 86.79 → 90.02 |
| TabM | 0.9981 → 0.9982 | 0.80 → 0.80 | 88.94 → 91.28 |

### Random versus temporal validation (Win64, long-gap split)

temporal/random: the model trains on weeks 1-8 (temporal) or on weeks 1-10 minus a random hold-out (random). matched_*: both train on the same rows (weeks 1-8 minus a fixed hold-out) and differ only in the validation set.

Validation log-loss is what model selection sees; evaluation log-loss is what the model actually achieves on later weeks. Optimism = evaluation minus validation.

| model | validation | val log-loss | eval log-loss | optimism | TPR @0.1% thr | realised FPR @1% thr | evasive TPR @1% |
|---|---|---|---|---|---|---|---|
| LightGBM | temporal | 0.0406 | 0.0781 | +0.0374 | 89.0 | 2.68 | 45.3 |
| XGBoost | temporal | 0.0412 | 0.0766 | +0.0354 | 87.8 | 2.59 | 46.2 |
| CatBoost | temporal | 0.0427 | 0.0769 | +0.0342 | 87.4 | 2.54 | 42.7 |
| MLP | temporal | 0.0504 | 0.0892 | +0.0388 | 86.2 | 2.10 | 42.4 |
| TabM | temporal | 0.0424 | 0.0796 | +0.0372 | 86.6 | 2.49 | 44.8 |
| LightGBM | random | 0.0325 | 0.0762 | +0.0437 | 90.6 | 2.72 | 45.3 |
| XGBoost | random | 0.0336 | 0.0763 | +0.0427 | 90.2 | 2.64 | 45.4 |
| CatBoost | random | 0.0352 | 0.0746 | +0.0394 | 88.6 | 2.53 | 44.9 |
| MLP | random | 0.0463 | 0.0902 | +0.0439 | 86.5 | 2.08 | 40.7 |
| TabM | random | 0.0363 | 0.0821 | +0.0458 | 87.5 | 2.42 | 43.0 |
| LightGBM | matched_temporal | 0.0428 | 0.0786 | +0.0358 | 88.9 | 2.59 | 44.9 |
| XGBoost | matched_temporal | 0.0429 | 0.0791 | +0.0362 | 89.1 | 2.59 | 43.7 |
| LightGBM | matched_random | 0.0351 | 0.0815 | +0.0464 | 88.5 | 2.62 | 45.1 |
| XGBoost | matched_random | 0.0355 | 0.0828 | +0.0473 | 88.8 | 2.65 | 45.3 |

temporal validation ranks models as LightGBM < XGBoost < TabM < CatBoost < MLP; on later weeks the order is XGBoost < CatBoost < LightGBM < TabM < MLP (lower log-loss first).

random validation ranks models as LightGBM < XGBoost < CatBoost < TabM < MLP; on later weeks the order is CatBoost < LightGBM < XGBoost < TabM < MLP (lower log-loss first).

matched_temporal validation ranks models as LightGBM < XGBoost; on later weeks the order is LightGBM < XGBoost (lower log-loss first).

matched_random validation ranks models as LightGBM < XGBoost; on later weeks the order is LightGBM < XGBoost (lower log-loss first).

#### Effect of the validation mode on later weeks (paired over evaluation weeks)

Δ = (random-validation model) − (temporal-validation model). Positive Δ log-loss means the random hold-out picked a worse model for the future. In the unmatched pair the random mode also trains on the two most recent weeks; the matched pair removes that difference. Bold: 95% interval excludes zero.

| model | pair | Δ eval log-loss | Δ TPR @0.1% thr (pp) | Δ realised FPR @1% thr (pp) |
|---|---|---|---|---|
| LightGBM | unmatched | **-0.0019 [-0.0030, -0.0004]** | **+1.6 [+1.5, +1.7]** | +0.0 [-0.0, +0.1] |
| LightGBM | matched data | **+0.0029 [+0.0022, +0.0036]** | **-0.4 [-0.5, -0.3]** | **+0.0 [+0.0, +0.1]** |
| XGBoost | unmatched | -0.0002 [-0.0014, +0.0013] | **+2.3 [+2.2, +2.6]** | **+0.0 [+0.0, +0.1]** |
| XGBoost | matched data | **+0.0037 [+0.0026, +0.0048]** | **-0.4 [-0.4, -0.3]** | **+0.1 [+0.0, +0.1]** |
| CatBoost | unmatched | **-0.0023 [-0.0032, -0.0009]** | **+1.1 [+1.0, +1.3]** | -0.0 [-0.0, +0.0] |
| MLP | unmatched | +0.0010 [-0.0002, +0.0028] | **+0.3 [+0.1, +0.5]** | -0.0 [-0.1, +0.0] |
| TabM | unmatched | **+0.0025 [+0.0011, +0.0042]** | **+0.9 [+0.8, +1.0]** | **-0.1 [-0.1, -0.0]** |

### Ablation: LightGBM without native categorical handling (Win64)

| split | variant | seeds | TPR @0.1% thr | evasive TPR @1% | Δ evasive vs native, 95% CI |
|---|---|---|---|---|---|
| longgap | native categorical | 5 | 89.0 | 45.3 [41.9, 48.6] |  |
| longgap | plain numeric | 3 | 88.5 | 43.3 [39.9, 46.5] | **-2.0 [-3.3, -0.8]** |
| official | native categorical | 5 | 91.1 | 37.2 [30.6, 44.3] |  |
| official | plain numeric | 3 | 91.1 | 36.7 [30.2, 44.0] | -0.5 [-2.4, +1.5] |

### TabM training sensitivity on Win64

Both variants use the same seeds: 0, 1, 2, 3, 4.

| Training variant | Mean weekly detection at the strict threshold | Realised false-alarm rate |
|---|---:|---:|
| Original | 86.62% | 0.29% |
| Per-member batches with gradient clipping | 86.33% | 0.29% |
