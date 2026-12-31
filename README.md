# Synthetic EMG classification

A reproducibility study on 1,000 synthetic feature rows representing uterine EMG measurements. The data contain no patient observations. Results describe performance on this synthetic dataset.

## Evaluation correction

The original notebook upsampled the positive class by sampling rows with replacement, then split the expanded dataset. Re-running its split finds **208 of 432 test rows with identical features in training**. That invalidates the notebook's original holdout estimate. The cleaned CSV and notebook remain available as historical inputs.

The supported evaluation splits the 1,000 raw rows first, keeps the original prevalence, and fits imputation and scaling on training data through scikit-learn pipelines. It rejects exact duplicate feature rows before splitting. The fixed holdout contains 200 rows, including 40 positive examples.

| Model | Balanced accuracy | ROC AUC | Average precision | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| Majority class | 0.500 | 0.500 | 0.200 | 0.000 | 1.000 |
| Logistic regression | 0.781 | 0.895 | 0.787 | 0.575 | 0.988 |
| Random forest | 0.806 | 0.896 | 0.822 | 0.625 | 0.988 |

[Average precision](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.average_precision_score.html) summarises precision across recall levels for the positive class. The constant-score majority model matches the holdout's positive prevalence of 0.200. Compare these scores at the reported prevalence because the baseline changes with the class balance.

The random forest identified 25 of the 40 positive test examples and missed 15. The experiment uses a single synthetic data source and one holdout. Generalisation to real measurements is unknown.

## Probability error on the synthetic holdouts

The [Brier score](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.brier_score_loss.html) measures the mean squared error of positive-class probabilities against the binary labels. Lower is better. Each split has a constant forecast fitted to the positive rate in the training rows, reported separately from the majority classifier.

On the fixed holdout, the forest scored **0.0756**, logistic regression **0.0828**, the training-prevalence forecast **0.1600**, and the majority classifier **0.2000**. Across the ten alternate splits, the forest scored lower than logistic regression on eight. The forest ranged from 0.0708 to 0.1032 and logistic regression from 0.0720 to 0.1066. These scores describe probability error on the synthetic data. They do not establish calibration on real measurements.

The fixed holdout also reports Brier scores grouped by feature completeness before imputation. The same fitted models score both groups.

| Holdout rows | Rows | Positive rows | Logistic | Random forest | Training prevalence forecast |
|---|---:|---:|---:|---:|---:|
| Complete features | 184 | 36 | 0.0849 | 0.0813 | 0.1574 |
| At least one missing feature | 16 | 4 | 0.0586 | 0.0093 | 0.1900 |

The 16-row group is a descriptive check of this synthetic holdout. Its lower error does not establish robustness to missing measurements elsewhere. The JSON reports an empty group's score as `null`.

## Sensitivity to a missing feature

With `--feature-masking`, the fitted logistic regression and random forest score 184 complete test rows using the original values. The audit then re-scores those rows once per feature, setting that feature to missing in every row. Each model keeps its training-set imputer. The report gives the masked Brier score and its change from the complete-row score for each feature.

Masking `Sample_Entropy` produced the largest Brier score increase for both models. Logistic regression rose from **0.0849 to 0.1129**, and random forest rose from **0.0813 to 0.1168**. This measures sensitivity to losing a single feature on one synthetic holdout.

## Uncertainty on the fixed synthetic holdout

The evaluation reports 95% Wilson score intervals with the positive and negative test counts for each model.

| Model | Sensitivity with 95% interval | Specificity with 95% interval |
|---|---:|---:|
| Majority class | 0.000 [0.000, 0.088] | 1.000 [0.977, 1.000] |
| Logistic regression | 0.575 [0.422, 0.715] | 0.988 [0.956, 0.997] |
| Random forest | 0.625 [0.470, 0.758] | 0.988 [0.956, 0.997] |

The random forest minus logistic regression ROC AUC difference is **0.0010**, with a 95% paired bootstrap interval of **[-0.0614, 0.0527]**. This comparison does not establish an AUC advantage for random forest on the fixed holdout.

The random forest minus logistic regression Brier score difference is **−0.0072**, with a 95% paired bootstrap interval of **[−0.0207, 0.0060]**. A negative difference means lower probability error for the forest. The interval includes zero.

Both comparisons resample test rows jointly for the two models, separately within the 40 positive and 160 negative rows. They use 2,000 replicates, seed 42 and the 2.5th and 97.5th percentiles. These intervals assume independent test rows and condition on the fitted models and observed class counts. They exclude variation from retraining, different train/test splits, the synthetic data generation process and real-world distribution shifts.

[Wilson interval reference](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) · [Paired bootstrap reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)

## Sensitivity to the train/test split

With `--split-stability`, the evaluation repeats the stratified 80/20 split with seeds 0 through 9. Both models use the same rows within each run. Each pipeline is refitted on its own 800 training rows, including imputation and any scaling, and scored on 200 held-out rows, 40 of them positive. The forest's model seed stays at 42 so the experiment varies the split seed.

Random forest ranked higher by ROC AUC on 6 splits and logistic regression on 4. The paired AUC difference (forest minus logistic) ranged from **−0.0435 to +0.0302**, with a median of **+0.0061**. Sensitivity at each model's default decision rule ranged from 0.450 to 0.650 for random forest and 0.350 to 0.725 for logistic regression.

Random forest ranked higher by average precision on 7 of the 10 splits. Its average precision ranged from 0.695 to 0.840. Logistic regression ranged from 0.677 to 0.847. Each split had a positive prevalence of 0.200.

The splits reuse rows from the same synthetic dataset. The observed ranges are descriptive, and the ten comparisons do not provide ten independent estimates. The JSON records every split separately from the original seed-42 holdout.

## Reproduce

```bash
python -m pip install -r requirements-evaluation.txt
python evaluate.py --audit-legacy preterm_birth_dataset_cleaned.csv --split-stability --feature-masking | diff -u evaluation.json -
python -m unittest test_evaluate -v
```

`data_sha256` identifies the exact CSV bytes used for evaluation. The fixed and alternate splits each record `train_rows_sha256` and `test_rows_sha256`. Under `sorted-csv-row-indices-v1`, the first parsed data row after the header has position 0. Each hash uses the partition's row positions in numeric order, joined by commas and encoded in ASCII with no trailing newline. Compare the split hashes alongside `data_sha256` to verify that the same CSV rows went into each partition. These hashes describe membership regardless of row order within a partition.

[Recorded results and input hash](evaluation.json) · [Original exploratory notebook](Model.ipynb)
