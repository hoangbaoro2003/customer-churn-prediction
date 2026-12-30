# SMOTENC model comparison

## Purpose and method

This controlled experiment checks whether resampling improves the four project classifiers. It uses the same synthetic 20,000-customer data and stratified 80/20 split. It does not overwrite the existing dashboard model.

- 16,000 training rows: stratified five-fold cross-validation.
- Imputation, scaling, ordinal encoding, SMOTENC, one-hot encoding and model fit run inside each fold. Validation folds retain their natural class distribution.
- SMOTENC preserves categorical values; ordinary interpolation across one-hot categories can generate invalid fractional categories.
- Champion selection uses mean CV ROC-AUC and the project's predeclared simplicity tie-break.
- Threshold maximizes F1 on the selected model's training OOF probabilities.
- Only that selected model is refit and scored on the 4,000-row held-out test set.

Run from the project root: `python -m src.smote_comparison`.

Configuration used: seed 42; 5 stratified folds; 20% holdout; SMOTENC `sampling_strategy=auto`, `k_neighbors=5`. Classifier parameters came from `config.yaml`: Logistic Regression `C=0.5, max_iter=2000`; XGBoost `n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=10`; LightGBM `n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=10, cat_smooth=20, min_data_per_group=100`; CatBoost `iterations=400, learning_rate=0.05, depth=4, l2_leaf_reg=10`.

## Cross-validation results

| Model | Mean ROC-AUC (SD) | Mean PR-AUC | OOF precision | OOF recall | OOF F1 | OOF accuracy | Threshold | OOF Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6644 (0.0058) | 0.4836 | 0.4022 | 0.8312 | 0.5421 | 0.5269 | 0.350 | 0.2268 |
| XGBoost | 0.6620 (0.0069) | 0.4787 | 0.4109 | 0.7987 | 0.5427 | 0.5465 | 0.385 | 0.2255 |
| LightGBM | 0.6610 (0.0070) | 0.4758 | 0.4106 | 0.7980 | 0.5422 | 0.5461 | 0.380 | 0.2246 |
| CatBoost | 0.6599 (0.0060) | 0.4748 | 0.4077 | 0.8059 | 0.5414 | 0.5401 | 0.350 | 0.2200 |

Logistic Regression remains the selected model under the predeclared CV rule. Model-family scores remain close; SMOTENC did not uncover a stronger model on these features.

## Held-out test result for the CV-selected model

Champion: **Logistic Regression**. OOF-selected threshold: **0.350**.

| Metric | Test |
|---|---:|
| ROC-AUC | 0.6575 |
| PR-AUC / Average Precision | 0.4660 |
| Precision | 0.4012 |
| Recall | 0.8301 |
| F1 | 0.5410 |
| Accuracy | 0.5253 |
| Brier | 0.2284 |
| Expected calibration error | 0.1282 |

Confusion matrix (rows: actual; columns: predicted):

| | Predicted stay | Predicted churn |
|---|---:|---:|
| Actual stay | 982 | 1,670 |
| Actual churn | 229 | 1,119 |

## Decision

Keep the existing unweighted Logistic Regression for the dashboard. On the same split, its existing test ROC-AUC was 0.6616, PR-AUC 0.4733, Brier 0.2078 and ECE 0.0150. SMOTENC produced 0.6575, 0.4660, 0.2284 and 0.1282, respectively. F1 and recall at the selected operating points are similar, but the resampled model's probabilities are much less calibrated. The dashboard uses probabilities for ranking and illustrative retention economics, so this SMOTENC model is not a safe replacement without a separate calibration design and validation.

The CV metrics also did not favor resampling. The larger opportunity is better signal: timestamped usage, support, payment-failure and satisfaction history. This is still a synthetic, single-snapshot dataset.

## Artifacts

- `reports/smote_cv_comparison.csv`: four-model CV and OOF comparison.
- `reports/smote_test_metrics.json`: selected-model test metrics and confusion matrix.
- `data/processed/smote_oof_predictions.csv`: OOF probabilities for each classifier.
- `data/processed/smote_test_predictions.csv`: selected-model held-out predictions.
- `models/smote_churn_model.joblib`: separate experimental pipeline; the dashboard does not load it.

The test set has now been used for this comparison. Future development should reserve a new time-based holdout or external dataset for the final unbiased estimate.
