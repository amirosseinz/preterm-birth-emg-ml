"""Evaluate synthetic EMG tabular features with a held-out raw-data split."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
STABILITY_SEEDS = tuple(range(10))
SPLIT_MEMBERSHIP_FORMAT = "sorted-csv-row-indices-v1"


def load_samples(path):
    data = pd.read_csv(path).reset_index(drop=True)
    if data["Target"].isna().any() or set(data["Target"]) != {0, 1}:
        raise ValueError("Target must contain both binary labels with no missing values.")
    features = data.drop(columns="Target").apply(pd.to_numeric)
    if features.duplicated().any():
        raise ValueError("Repeated feature rows must be resolved before splitting.")
    return features, data["Target"].astype(int)


def legacy_audit(path):
    """Describe the overlap in the archived notebook's pre-resampled split."""
    data = pd.read_csv(path)
    train, test = train_test_split(data, test_size=0.30, random_state=SEED, stratify=data["Target"])
    train_rows = set(train.drop(columns="Target").itertuples(index=False, name=None))
    test_rows = test.drop(columns="Target").itertuples(index=False, name=None)
    return {
        "processed_rows": len(data),
        "test_rows": len(test),
        "test_rows_matching_a_training_feature_row": sum(row in train_rows for row in test_rows),
    }


def wilson_interval(successes, trials):
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    if type(successes) is not int or type(trials) is not int or trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Binomial counts require 0 <= successes <= trials and trials > 0.")
    z = NormalDist().inv_cdf(0.975)
    proportion = successes / trials
    denominator = 1 + z * z / trials
    centre = (proportion + z * z / (2 * trials)) / denominator
    variance = proportion * (1 - proportion) / trials + z * z / (4 * trials * trials)
    radius = z * np.sqrt(variance) / denominator
    return [float(max(0, centre - radius)), float(min(1, centre + radius))]


def paired_auc_interval(labels, reference, candidate, n_resamples=2000, seed=SEED):
    """Bootstrap the AUC difference while preserving paired rows and class counts."""
    return _paired_metric_interval(labels, reference, candidate, roc_auc_score, n_resamples, seed)


def paired_brier_interval(labels, reference, candidate, n_resamples=2000, seed=SEED):
    """Bootstrap candidate minus reference Brier score on the same rows."""
    return _paired_metric_interval(labels, reference, candidate, brier_score_loss, n_resamples, seed)


def _paired_metric_interval(labels, reference, candidate, metric, n_resamples, seed):
    labels, reference, candidate = (np.asarray(values) for values in (labels, reference, candidate))
    if labels.ndim != 1 or reference.shape != labels.shape or candidate.shape != labels.shape:
        raise ValueError("Labels and both score arrays must have the same one-dimensional shape.")
    if set(labels) != {0, 1} or not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("Both label classes and finite prediction scores are required.")
    if type(n_resamples) is not int or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer.")
    observed = metric(labels, candidate) - metric(labels, reference)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_resamples):
        indices = np.concatenate((
            rng.choice(positive, len(positive)), rng.choice(negative, len(negative)),
        ))
        differences.append(
            metric(labels[indices], candidate[indices])
            - metric(labels[indices], reference[indices])
        )
    return {
        "difference": float(observed),
        "confidence_interval": np.quantile(differences, [0.025, 0.975]).tolist(),
        "confidence_level": 0.95,
        "method": "stratified paired percentile bootstrap",
        "n_resamples": n_resamples,
        "seed": seed,
    }


def split_samples(features, labels, seed):
    return train_test_split(
        features, labels, test_size=0.20, stratify=labels, random_state=seed,
    )


def row_membership_sha256(indices):
    """Fingerprint the zero-based CSV row positions in a partition."""
    payload = ",".join(map(str, sorted(indices))).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def make_models():
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"), RandomForestClassifier(random_state=SEED),
        ),
    }


def prevalence_baseline(y_train, y_test):
    """Score a constant forecast fitted only to the training labels."""
    probability = float(y_train.mean())
    return {
        "positive_probability": probability,
        "brier_score": float(brier_score_loss(y_test, np.full(len(y_test), probability))),
    }


def holdout_by_missingness(x_test, y_test, forecasts):
    """Group held-out forecasts by whether a row needed imputation."""
    missing = x_test.isna().any(axis=1).to_numpy()
    report = {}
    for name, mask in (("complete_features", ~missing), ("missing_features", missing)):
        labels = y_test[mask]
        report[name] = {
            "rows": len(labels),
            "positive_rows": int(labels.sum()),
            "brier_scores": {
                model: float(brier_score_loss(labels, probabilities[mask], pos_label=1)) if len(labels) else None
                for model, probabilities in forecasts.items()
            },
        }
    return report


def feature_masking_audit(models, x_test, y_test):
    """Re-score complete holdout rows with one feature missing at a time."""
    complete = x_test.dropna()
    labels = y_test.loc[complete.index]
    report = {
        "rows": len(labels),
        "positive_rows": int(labels.sum()),
        "complete_brier_scores": {},
        "by_masked_feature": {},
    }
    if labels.empty:
        return report

    def scores(features):
        return {
            name: float(brier_score_loss(labels, model.predict_proba(features)[:, 1], pos_label=1))
            for name, model in models.items()
        }

    baseline = scores(complete)
    report["complete_brier_scores"] = baseline
    for feature in complete:
        masked = complete.assign(**{feature: np.nan})
        report["by_masked_feature"][feature] = {
            name: {"brier_score": score, "change_from_complete": score - baseline[name]}
            for name, score in scores(masked).items()
        }
    return report


def split_stability(features, labels):
    """Describe how the two learned models vary across fixed alternate holdouts."""
    runs = []
    for seed in STABILITY_SEEDS:
        x_train, x_test, y_train, y_test = split_samples(features, labels, seed)
        models = make_models()
        run = {
            "split_seed": seed,
            "train_rows": len(y_train),
            "test_rows": len(y_test),
            "train_rows_sha256": row_membership_sha256(x_train.index),
            "test_rows_sha256": row_membership_sha256(x_test.index),
            "test_positive": int(y_test.sum()),
            "test_positive_prevalence": float(y_test.mean()),
            "prevalence_baseline": prevalence_baseline(y_train, y_test),
        }
        for name in ("logistic", "random_forest"):
            model = models[name].fit(x_train, y_train)
            probabilities = model.predict_proba(x_test)[:, 1]
            run[name] = {
                "roc_auc": float(roc_auc_score(y_test, probabilities)),
                "average_precision": float(average_precision_score(y_test, probabilities)),
                "brier_score": float(brier_score_loss(y_test, probabilities)),
                "sensitivity": float(recall_score(y_test, model.predict(x_test))),
            }
        run["auc_difference"] = run["random_forest"]["roc_auc"] - run["logistic"]["roc_auc"]
        runs.append(run)
    differences = [run["auc_difference"] for run in runs]
    return {
        "method": "stratified 80/20 holdouts with refitting",
        "random_forest_seed": SEED,
        "runs": runs,
        "auc_difference_summary": {
            "min": min(differences),
            "median": float(np.median(differences)),
            "max": max(differences),
            "random_forest_higher": sum(difference > 0 for difference in differences),
            "logistic_higher": sum(difference < 0 for difference in differences),
            "equal": sum(difference == 0 for difference in differences),
        },
    }


def evaluate(path, legacy_path=None, *, include_split_stability=False, include_feature_masking=False):
    data_bytes = path.read_bytes()
    features, labels = load_samples(BytesIO(data_bytes))
    x_train, x_test, y_train, y_test = split_samples(features, labels, SEED)
    scores = {}
    test_scores = {}
    models = make_models()
    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]
        test_scores[name] = probabilities
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        tn, fp, fn, tp = (int(x) for x in matrix.ravel())
        scores[name] = {
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "average_precision": float(average_precision_score(y_test, probabilities)),
            "brier_score": float(brier_score_loss(y_test, probabilities)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "confusion_matrix": matrix.tolist(),
            "binomial_confidence": {
                "method": "Wilson score",
                "confidence_level": 0.95,
                "sensitivity": {"successes": tp, "trials": tp + fn,
                                "interval": wilson_interval(tp, tp + fn)},
                "specificity": {"successes": tn, "trials": tn + fp,
                                "interval": wilson_interval(tn, tn + fp)},
            },
        }
    baseline = prevalence_baseline(y_train, y_test)
    forecasts = {**test_scores, "training_prevalence": np.full(len(y_test), baseline["positive_probability"])}
    result = {
        "data_sha256": hashlib.sha256(data_bytes).hexdigest(),
        "seed": SEED,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "split_membership_format": SPLIT_MEMBERSHIP_FORMAT,
        "train_rows_sha256": row_membership_sha256(x_train.index),
        "test_rows_sha256": row_membership_sha256(x_test.index),
        "test_positive": int(y_test.sum()),
        "test_positive_prevalence": float(y_test.mean()),
        "prevalence_baseline": baseline,
        "missing_feature_values": int(features.isna().sum().sum()),
        "models": scores,
        "holdout_by_missingness": holdout_by_missingness(x_test, y_test, forecasts),
        "paired_auc_comparison": {
            "reference": "logistic",
            "candidate": "random_forest",
            **paired_auc_interval(y_test, test_scores["logistic"], test_scores["random_forest"]),
        },
        "paired_brier_comparison": {
            "reference": "logistic",
            "candidate": "random_forest",
            **paired_brier_interval(y_test, test_scores["logistic"], test_scores["random_forest"]),
        },
    }
    if legacy_path is not None:
        result["legacy_split_audit"] = legacy_audit(legacy_path)
    if include_split_stability:
        result["split_stability"] = split_stability(features, labels)
    if include_feature_masking:
        learned_models = {name: models[name] for name in ("logistic", "random_forest")}
        result["feature_masking"] = feature_masking_audit(learned_models, x_test, y_test)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "preterm_birth_dataset.csv")
    parser.add_argument("--audit-legacy", type=Path, help="Optional archived pre-resampled CSV")
    parser.add_argument("--split-stability", action="store_true",
                        help="Refit logistic regression and random forest on ten alternate splits")
    parser.add_argument("--feature-masking", action="store_true",
                        help="Compare probability error after masking one feature at a time on the fixed holdout")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.data, args.audit_legacy, include_split_stability=args.split_stability,
                      include_feature_masking=args.feature_masking)
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
