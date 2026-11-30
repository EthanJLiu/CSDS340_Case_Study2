"""Evaluate a standalone activity classifier using the seven original CSVs.

Default: reproduce the already disclosed chronological Train_1 holdout.
Use --test-dataset with another CSV folder to train on all of Train_1 instead.
This local evaluator is not an official leaderboard result.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
SENSOR_NAMES = ("Acc_x", "Acc_y", "Acc_z", "Gyr_x", "Gyr_y", "Gyr_z")
ACTIVITY_LABELS = (1, 2, 3, 4)
ACTIVITY_NAMES = ("Resting", "Walking", "Running", "Car")


def load_dataset(path=ROOT / "Train_1"):
    """Load X:(n,60,6), y:(n,) from six sensor CSVs and labels_<suffix>.csv."""
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset must be a folder containing seven CSV files: {path}")
    label_files = sorted(path.glob("labels_*.csv"))
    if len(label_files) != 1:
        raise ValueError(f"{path} must contain exactly one labels_*.csv file.")
    suffix = label_files[0].name[len("labels"):]
    sensor_files = [path / f"{name}{suffix}" for name in SENSOR_NAMES]
    missing = [file.name for file in sensor_files if not file.is_file()]
    if missing:
        raise FileNotFoundError(f"{path} is missing sensor CSVs: {', '.join(missing)}.")
    channels = [np.loadtxt(file, delimiter=",", dtype=np.float64, ndmin=2)
                for file in sensor_files]
    if any(channel.shape != channels[0].shape for channel in channels):
        raise ValueError("All six sensor CSVs must have the same number of rows and columns.")
    data = np.stack(channels, axis=2)
    labels = np.loadtxt(label_files[0], delimiter=",", ndmin=1)
    if data.ndim != 3 or data.shape[1:] != (60, 6) or len(data) == 0:
        raise ValueError("X must have nonempty shape (n_windows, 60, 6).")
    if not np.isfinite(data).all():
        raise ValueError("X contains NaN or infinite sensor readings.")
    if labels.ndim != 1 or len(labels) != len(data):
        raise ValueError("y must be a one-dimensional vector matching the number of windows.")
    if not (np.issubdtype(labels.dtype, np.integer) or np.issubdtype(labels.dtype, np.floating)) or not np.isfinite(labels).all():
        raise ValueError("y must contain finite integer activity labels.")
    if not np.isin(labels, ACTIVITY_LABELS).all():
        raise ValueError("y must contain only integer activity labels 1, 2, 3, and 4.")
    return data, labels.astype(np.int64, copy=False)


def load_predictor(path=ROOT / "Classify_activity.py"):
    """Import only the specified file and return its predict_test callable."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Classifier file does not exist: {path}")
    module_name = "activity_classifier_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import Python classifier: {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
        raise
    predictor = getattr(module, "predict_test", None)
    if not callable(predictor):
        raise ValueError("Classifier must define callable predict_test(train_data, train_labels, test_data).")
    return predictor


def evaluate_dataset(dataset=ROOT / "Train_1",
                     classifier=ROOT / "Classify_activity.py",
                     train_size=3512, test_dataset=None):
    """Train once, validate predictions, and return a JSON-serializable report.

    With test_dataset=None, the training prefix and test suffix keep their
    original order. Otherwise all of dataset trains the classifier and the
    supplied second dataset is evaluated. No test labels reach predict_test.
    """
    data, labels = load_dataset(dataset)
    if test_dataset is None:
        if isinstance(train_size, bool) or not isinstance(train_size, (int, np.integer)):
            raise ValueError("train_size must be an integer.")
        if not 0 < train_size < len(labels):
            raise ValueError(f"train_size must lie between 1 and {len(labels)-1}.")
        training, training_labels = data[:train_size], labels[:train_size]
        testing, truth = data[train_size:], labels[train_size:]
        row_indices = np.arange(train_size, len(labels))
        evaluation_type = "chronological_holdout"
        note = (
            "Local chronological holdout with no row shuffling. The default "
            "Train_1 suffix was previously disclosed and is descriptive, not "
            "a fresh untouched test or an official leaderboard result."
        )
    else:
        training, training_labels = data, labels
        testing, truth = load_dataset(test_dataset)
        row_indices = np.arange(len(truth))
        evaluation_type = "separate_labeled_dataset"
        note = (
            "Local evaluation on the supplied separate labeled dataset, using "
            "all windows in the training dataset. This is not an official leaderboard result."
        )
    predictor = load_predictor(classifier)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        predicted = np.asarray(predictor(training, training_labels, testing))
    elapsed = time.perf_counter() - start
    if predicted.ndim != 1 or predicted.shape != truth.shape:
        raise ValueError(f"predict_test must return shape {truth.shape}; got {predicted.shape}.")
    if not (np.issubdtype(predicted.dtype, np.integer) or np.issubdtype(predicted.dtype, np.floating)) or not np.isfinite(predicted).all():
        raise ValueError("Predictions must contain finite integer activity labels.")
    if not np.isin(predicted, ACTIVITY_LABELS).all():
        raise ValueError("Predictions must contain only integer labels 1, 2, 3, and 4.")
    predicted = predicted.astype(np.int64, copy=False)
    return {
        "classifier": str(Path(classifier).expanduser().resolve()),
        "dataset": str(Path(dataset).expanduser().resolve()),
        "test_dataset": str(Path(test_dataset).expanduser().resolve()) if test_dataset is not None else None,
        "evaluation_type": evaluation_type,
        "note": note,
        "n_train": int(len(training_labels)),
        "n_test": int(len(truth)),
        "micro_f1": float(f1_score(truth, predicted, average="micro")),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "metric_definition": "Macro F1 follows the course evaluator's observed/predicted class union; the class report always lists all four activities.",
        "classification_report": classification_report(
            truth, predicted, labels=ACTIVITY_LABELS, target_names=ACTIVITY_NAMES,
            output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=ACTIVITY_LABELS).tolist(),
        "errors": int(np.count_nonzero(truth != predicted)),
        "elapsed_seconds": float(elapsed),
        "row_indices": row_indices.tolist(),
        "truth": truth.tolist(),
        "predictions": predicted.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "Train_1",
                        help="Folder containing six sensor CSVs and one labels_*.csv.")
    parser.add_argument("--classifier", type=Path, default=ROOT / "Classify_activity.py")
    parser.add_argument("--train-size", type=int, default=3512)
    parser.add_argument("--test-dataset", type=Path,
                        help="Optional seven-CSV test folder; trains on all windows in --dataset.")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--json", type=Path, help="Optional destination for the full JSON report.")
    args = parser.parse_args()
    report = evaluate_dataset(args.dataset, args.classifier, args.train_size, args.test_dataset)
    print(report["note"])
    print(f"Training windows: {report['n_train']}; evaluation windows: {report['n_test']}")
    print(f"Micro F1: {report['micro_f1']:.6f}")
    print(f"Macro F1: {report['macro_f1']:.6f}")
    print(f"Errors: {report['errors']}; training and prediction: {report['elapsed_seconds']:.2f} seconds")
    print(classification_report(report["truth"], report["predictions"],
                                labels=ACTIVITY_LABELS, target_names=ACTIVITY_NAMES,
                                digits=4, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; labels 1,2,3,4):")
    print(np.asarray(report["confusion_matrix"]))
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.plot:
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        for axis, values, title in zip(axes, [report["truth"], report["predictions"]],
                                       ["Observed activity", "Predicted activity"]):
            axis.scatter(report["row_indices"], values, s=5)
            axis.set(title=title, ylabel="Activity", yticks=ACTIVITY_LABELS,
                     yticklabels=ACTIVITY_NAMES)
        axes[-1].set_xlabel("Ordered evaluation window index")
        figure.tight_layout()
        plt.show()
    return report


if __name__ == "__main__":
    main()
