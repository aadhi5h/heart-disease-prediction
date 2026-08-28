# Project Report - Heart Disease Prediction Using Logistic Regression

## 1. Objective

Build a binary classifier that predicts whether a patient has heart disease
from clinical attributes, and understand which attributes drive that
prediction.

## 2. Dataset

Started with the single Cleveland file (303 patients), then merged in three
more UCI Heart Disease sources - Hungarian, Switzerland, VA - to get 920
patients total, since more data generally helps a model generalize better.

| Source | Patients |
|---|---|
| Cleveland | 303 |
| Hungarian | 294 |
| VA | 200 |
| Switzerland | 123 |
| **Total** | **920** |

All 4 files use the same 14-column format, no header row, missing values
marked `?`. The 5-class severity target (`num`, 0-4) was collapsed into a
binary `target`: `0` = no disease, `1` = disease (any severity).

## 3. Data Quality Issues Found and Fixed

**Missing values.** After merging, missing-value counts per column:

| Column | Missing | % |
|---|---|---|
| slope | 309 | 34% |
| ca | 611 | 66% |
| thal | 486 | 53% |
| trestbps | 60 | 7% |
| chol | 202 (after fix, see below) | 22% |
| fbs | 90 | 10% |
| thalach | 55 | 6% |
| exang | 55 | 6% |
| oldpeak | 62 | 7% |
| restecg | 2 | <1% |

`ca` and `thal` are missing in over half the merged rows - mostly because
Switzerland and VA barely recorded them. Imputing two-thirds of a column
isn't meaningful preprocessing, it's fabricating data, so both columns were
**dropped** rather than imputed. `slope` at 34% missing is still imputed
(mode), since that's a defensible fraction to fill in.

**Hidden missing values disguised as zeros.** EDA's outlier check flagged
183 "outlier" `chol` values via the IQR method - far too many to be real
extreme cholesterol readings. Investigating by source:

| Source | `chol = 0` rows |
|---|---|
| Switzerland | 123 / 123 (100%) |
| VA | 49 / 200 |
| Cleveland, Hungarian | 0 |

Cholesterol cannot physically be zero in a living patient - this is a
recording placeholder for "not measured," specific to how those two sources
encoded missing data (instead of using `?` like the others). Left as literal
zeros, these values would have dragged the median/mean cholesterol down and
corrupted both the correlation analysis and the imputation for every other
row. Fixed by converting `chol == 0` (and a single stray `trestbps == 0` in
VA) to real missing values before imputation. This is why the reported
`chol` missing count is 202, not the original 30 - the fix surfaced 172
previously-hidden missing values.

## 4. Exploratory Data Analysis

- **Class balance:** 509 disease-positive (55.3%), 411 disease-negative
  (44.7%) - close enough to balanced that no resampling was needed.
- **Correlation with target** (after the `chol`/`trestbps` fix):

  | Feature | Correlation |
  |---|---|
  | thal | 0.499 |
  | cp | 0.472 |
  | exang | 0.464 |
  | ca | 0.456 |
  | oldpeak | 0.386 |
  | slope | 0.337 |
  | sex | 0.307 |
  | age | 0.283 |
  | fbs | 0.143 |
  | chol | 0.118 |
  | trestbps | 0.117 |
  | restecg | 0.064 |
  | thalach | -0.395 |

  `thal`, `cp`, `exang`, and `ca` are the strongest raw correlates -
  consistent with `ca` and `thal` being dropped only for sparsity, not
  because they're unimportant; the model simply can't use them reliably
  when two-thirds of the values would be guessed.

- **Outliers (IQR method), after the zero-fix:** `trestbps` 27, `chol` 23,
  `oldpeak` 16, `thalach` 2, `age` 0. All within a plausible range for a
  clinical dataset this size - no further trimming applied.

## 5. Preprocessing

1. Drop `ca`, `thal` (too sparse across merged sources).
2. Convert placeholder zeros in `chol`/`trestbps` to `NaN`.
3. Impute: median for numeric columns, mode for categorical columns.
4. One-hot encode categoricals (`cp`, `restecg`, `slope`, `sex`, `fbs`,
   `exang`), dropping the first level of each to avoid redundancy.
5. Standardize all resulting features (`StandardScaler`, fit on train only).
6. Stratified 80/20 train/test split (736 train / 184 test), preserving the
   55/45 class balance in both.

## 6. Model

Logistic Regression, hyperparameter `C` tuned via 5-fold cross-validated
grid search over `C ∈ {0.001, 0.01, 0.1, 1, 10, 100}` and
`solver ∈ {liblinear, lbfgs}`, scored on ROC-AUC.

**Best result:** `C=0.01, solver=lbfgs`, CV ROC-AUC 0.874.

A small `C` won, meaning stronger regularization generalized better than a
model that fit the training data more tightly - expected, given the dataset
merges 4 sources with somewhat different measurement conventions, which adds
noise a less-regularized model would overfit to.

## 7. Test Set Results

| Metric | Score | What it means here |
|---|---|---|
| Accuracy | 0.788 | Gets 79% of test patients right overall. |
| Precision | 0.779 | Of patients predicted "disease," 78% actually have it. |
| Recall | 0.863 | Of patients who actually have disease, the model catches 86% of them. |
| F1-Score | 0.819 | Balanced precision/recall summary. |
| ROC-AUC | 0.897 | Strong separation between the two classes across all thresholds. |

Recall (0.863) is meaningfully higher than precision (0.779). In a medical
screening context that's the right failure mode to lean toward: missing an
actual heart disease case (false negative) is more costly than flagging a
healthy patient for a closer look (false positive) that a doctor can rule out
with further tests.

Confusion matrix, ROC curve, and correlation heatmap are saved in
`outputs/05_confusion_matrix.png`, `outputs/06_roc_curve.png`, and
`outputs/02_correlation_heatmap.png`.

## 8. Coefficient Interpretation

Ranked by absolute standardized coefficient (full list in
`outputs/07_feature_coefficients.png`):

| Feature | Coefficient | Direction |
|---|---|---|
| cp_4.0 (asymptomatic chest pain) | +0.337 | higher risk |
| exang_1.0 (exercise-induced angina) | +0.309 | higher risk |
| sex_1.0 (male) | +0.309 | higher risk |
| cp_2.0 (atypical angina) | -0.294 | lower risk |
| oldpeak (ST depression) | +0.290 | higher risk |
| thalach (max heart rate) | -0.251 | lower risk |
| age | +0.230 | higher risk |
| slope_2.0 (flat ST slope) | +0.118 | higher risk |
| chol | +0.105 | higher risk |

**Reading this clinically:** asymptomatic chest pain (`cp_4.0`) sounds
counterintuitive - no pain - but it's a known pattern in this dataset:
patients with "atypical" or "typical" angina (clear pain symptoms) are
often *lower* risk than "asymptomatic" patients, because symptomatic cases
get caught and treated earlier, while asymptomatic disease progresses
undetected. Exercise-induced angina, ST depression under exercise (`oldpeak`),
male sex, and age all pushing toward higher risk match standard clinical
risk factors for coronary artery disease. Higher maximum heart rate
achieved during exercise (`thalach`) correlating with *lower* risk also
matches medical literature - it reflects better cardiovascular fitness and
a heart that isn't already compromised.

## 9. What Was Left Out and Why

- **`ca`, `thal`** - dropped due to being missing in 53-66% of the merged
  dataset. Imputing values for that much of a column would mean mostly
  fabricating the two features that (per the correlation table) are
  actually the strongest predictors - a real limitation of merging in
  Switzerland and VA, worth calling out explicitly in a viva.
- **Non-Logistic-Regression models** - not explored; scope was
  Logistic Regression only, per the assignment.
- **Report & viva presentation** - this document covers process and
  results; presenting/defending it is separate.

## 10. Summary

Merging 4 UCI sources gave 3x more training data than Cleveland alone, but
introduced two real data-quality problems that had to be caught before
trusting any result: a large sparsity gap in `ca`/`thal` from the
non-Cleveland sources, and a silent zero-as-missing encoding in `chol`
specific to Switzerland/VA. After fixing both, the model reaches 0.897
ROC-AUC and 0.863 recall on real-world merged data - with feature
importances that line up with known cardiology risk factors, which is the
best available sanity check that the model learned something real rather
than an artifact of the merge.